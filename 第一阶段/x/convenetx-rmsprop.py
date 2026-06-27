import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import time
import pandas as pd
import warnings

warnings.filterwarnings('ignore')

# ======================== 1. ConvNeXt 模型定义（完整集成） ========================
from timm.models.layers import trunc_normal_, DropPath
from timm.models.registry import register_model
import torch.nn.functional as F


class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


class Block(nn.Module):
    r""" ConvNeXt Block. There are two equivalent implementations:
    (1) DwConv -> LayerNorm (channels_first) -> 1x1 Conv -> GELU -> 1x1 Conv; all in (N, C, H, W)
    (2) DwConv -> Permute to (N, H, W, C); LayerNorm (channels_last) -> Linear -> GELU -> Linear; Permute back
    We use (2) as we find it slightly faster in PyTorch

    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
    """

    def __init__(self, dim, drop_path=0., layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)  # depthwise conv
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)),
                                  requires_grad=True) if layer_scale_init_value > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x


class ConvNeXt(nn.Module):
    r""" ConvNeXt
        A PyTorch impl of : `A ConvNet for the 2020s`  -
          https://arxiv.org/pdf/2201.03545.pdf

    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
    """

    def __init__(self, in_chans=3, num_classes=1000,
                 depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], drop_path_rate=0.,
                 layer_scale_init_value=1e-6, head_init_scale=1.,
                 ):
        super().__init__()

        self.downsample_layers = nn.ModuleList()  # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first")
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()  # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[Block(dim=dims[i], drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)  # final norm layer
        self.head = nn.Linear(dims[-1], num_classes)

        self.apply(self._init_weights)
        self.head.weight.data.mul_(head_init_scale)
        self.head.bias.data.mul_(head_init_scale)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            trunc_normal_(m.weight, std=.02)
            nn.init.constant_(m.bias, 0)

    def forward_features(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        return self.norm(x.mean([-2, -1]))  # global average pooling, (N, C, H, W) -> (N, C)

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x


@register_model
def convnext_tiny(pretrained=False, num_classes=1000, **kwargs):
    model = ConvNeXt(depths=[3, 3, 9, 3], dims=[96, 192, 384, 768], num_classes=num_classes, **kwargs)
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="https://dl.fbaipublicfiles.com/convnext/convnext_tiny_1k_224_ema.pth",
            map_location="cpu", check_hash=True
        )
        state_dict = checkpoint["model"]
        del state_dict["head.weight"]
        del state_dict["head.bias"]
        model.load_state_dict(state_dict, strict=False)
        print("✅ 加载ConvNeXt-Tiny预训练权重（分类头未加载，已重新初始化）")
    return model


@register_model
def convnext_small(pretrained=False, num_classes=1000, **kwargs):
    model = ConvNeXt(depths=[3, 3, 27, 3], dims=[96, 192, 384, 768], num_classes=num_classes, **kwargs)
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="https://dl.fbaipublicfiles.com/convnext/convnext_small_1k_224_ema.pth",
            map_location="cpu"
        )
        state_dict = checkpoint["model"]
        del state_dict["head.weight"]
        del state_dict["head.bias"]
        model.load_state_dict(state_dict, strict=False)
        print("✅ 加载ConvNeXt-Small预训练权重（分类头未加载，已重新初始化）")
    return model


# ======================== 2. 训练配置（已按你的要求修改） ========================
# 数据路径（替换为你的实际路径）
train_dir = r"D:\项目\训练集"
val_dir = r"D:\项目\验证集"
test_dir = r"D:\项目\测试集"

# 训练参数（核心修改处）
batch_size = 32  # ConvNeXt-Small显存占用高，8G显存建议设为8，12G+可设为16
epochs = 20
lr = 0.0001  # 按你的要求调整为0.0001
weight_decay = 5e-5  # 为ConvNeXt-Small适配的权重衰减值（0.00005）
drop_path_rate = 0.2  # Small变体建议稍高的随机深度率
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_variant = "small"  # 切换为small变体
num_classes = 2  # 二分类（无损伤/有损伤）

# 输出文件路径
metrics_excel_path = "convnext_small_hurricane_metrics.xlsx"
softmax_excel_path = "convnext_small_hurricane_softmax.xlsx"
best_model_path = f"convnext_{model_variant}_hurricane_best.pth"

# ======================== 3. 数据预处理（适配ConvNeXt） ========================
# 训练集数据增强（提升泛化能力）
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 验证/测试集仅做基础预处理
val_test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 加载数据集
train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(root=val_dir, transform=val_test_transform)
test_dataset = datasets.ImageFolder(root=test_dir, transform=val_test_transform)

# 数据加载器
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

# 类别映射
class_names = {v: k for k, v in train_dataset.class_to_idx.items()}
# 适配你的标签名称（0=无损伤，1=有损伤）
class_names = {0: "无损伤", 1: "有损伤"}
print(f"📊 数据集信息：")
print(f"训练集数量: {len(train_dataset)} | 验证集数量: {len(val_dataset)} | 测试集数量: {len(test_dataset)}")
print(f"类别映射: {train_dataset.class_to_idx} | 类别名称: {class_names}")
print(f"💻 使用设备: {device} | 模型变体: ConvNeXt-{model_variant}")

# ======================== 4. 初始化模型、损失函数、优化器 ========================
# 加载ConvNeXt模型（带预训练权重）
if model_variant == "tiny":
    model = convnext_tiny(pretrained=True, num_classes=num_classes, drop_path_rate=drop_path_rate)
elif model_variant == "small":
    model = convnext_small(pretrained=True, num_classes=num_classes, drop_path_rate=drop_path_rate)
else:
    raise ValueError("仅支持tiny/small变体")
model = model.to(device)

# 损失函数（二分类交叉熵）
criterion = nn.CrossEntropyLoss()

# ========== 核心修改：优化器替换为RMSprop，保持学习率0.0001 ==========
optimizer = optim.RMSprop(
    model.parameters(),
    lr=lr,                # 保持学习率0.0001不变
    weight_decay=weight_decay,  # 保留权重衰减
    alpha=0.99,           # RMSprop默认稳定系数，防止梯度震荡
    eps=1e-08             # 防止分母为0，提升数值稳定性
)

# 学习率调度器（余弦退火，提升训练效果）
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

# ======================== 5. 训练&验证循环 ========================
best_val_acc = 0.0
train_loss_history = []
train_acc_history = []
val_acc_history = []
epoch_time_history = []

total_train_start = time.time()
print("\n🚀 开始训练ConvNeXt-Small模型（优化器：RMSprop）...")

for epoch in range(epochs):
    # 训练阶段
    model.train()
    running_loss = 0.0
    train_correct = 0
    train_total = 0
    epoch_start = time.time()

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        # 前向传播
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # 反向传播+优化
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
        optimizer.step()

        # 统计损失和准确率
        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (preds == labels).sum().item()

    # 计算训练集指标
    epoch_loss = running_loss / len(train_dataset)
    epoch_train_acc = train_correct / train_total
    train_loss_history.append(epoch_loss)
    train_acc_history.append(epoch_train_acc)

    # 更新学习率
    scheduler.step()

    # 验证阶段
    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            val_total += labels.size(0)
            val_correct += (preds == labels).sum().item()
    val_acc = val_correct / val_total
    val_acc_history.append(val_acc)

    # 保存最佳模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_acc': best_val_acc,
        }, best_model_path)
        print(f"⭐ 保存最佳模型 | 验证准确率: {best_val_acc:.4f}")

    # 打印epoch信息
    epoch_time = time.time() - epoch_start
    epoch_time_history.append(epoch_time)
    print(
        f"Epoch [{epoch + 1}/{epochs}] | 训练损失: {epoch_loss:.4f} | 训练准确率: {epoch_train_acc:.4f} "
        f"| 验证准确率: {val_acc:.4f} | 耗时: {epoch_time:.2f}s | 当前学习率: {scheduler.get_last_lr()[0]:.6f}"
    )

# 训练总耗时
total_train_time = time.time() - total_train_start
total_train_time_min = total_train_time / 60
print(f"\n🏁 训练完成 | 总耗时: {total_train_time:.2f}秒 ({total_train_time_min:.2f}分钟)")
print(f"📈 最佳验证准确率: {best_val_acc:.4f}")

# ======================== 6. 测试阶段（评估最终性能） ========================
print("\n📝 开始测试模型...")
# 加载最佳模型
checkpoint = torch.load(best_model_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

test_correct = 0
test_total = 0
TP = TN = FP = FN = 0
softmax_records = []

with torch.no_grad():
    for batch_idx, (inputs, labels) in enumerate(test_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        softmax_probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)

        # 统计测试集准确率
        test_total += labels.size(0)
        test_correct += (preds == labels).sum().item()

        # 统计TP/TN/FP/FN和Softmax输出
        for i in range(len(labels)):
            true_label = labels[i].item()
            pred_label = preds[i].item()
            sample_idx = batch_idx * batch_size + i

            # 记录Softmax信息
            if sample_idx < len(test_dataset):
                img_path, _ = test_dataset.samples[sample_idx]
                softmax_records.append({
                    "样本路径": img_path,
                    "真实标签": true_label,
                    "真实标签名称": class_names.get(true_label, str(true_label)),
                    "预测标签": pred_label,
                    "预测标签名称": class_names.get(pred_label, str(pred_label)),
                    "无损伤概率": round(softmax_probs[i][0].item(), 6),
                    "有损伤概率": round(softmax_probs[i][1].item(), 6)
                })

            # 统计混淆矩阵
            if true_label == 1 and pred_label == 1:
                TP += 1
            elif true_label == 0 and pred_label == 0:
                TN += 1
            elif true_label == 0 and pred_label == 1:
                FP += 1
            elif true_label == 1 and pred_label == 0:
                FN += 1

# 计算测试集指标
test_acc = test_correct / test_total
precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

print(f"\n📊 测试集结果：")
print(f"测试集准确率: {test_acc:.4f}")
print(f"混淆矩阵 | TP:{TP} TN:{TN} FP:{FP} FN:{FN}")
print(f"精确率(Precision): {precision:.4f} | 召回率(Recall): {recall:.4f} | F1分数: {f1:.4f}")

# ======================== 7. 保存指标到Excel ========================
print("\n💾 保存训练指标到Excel...")
# 汇总表（补充优化器类型）
metrics_data = {
    "指标名称": [
        "总训练时间(秒)", "总训练时间(分钟)", "平均每轮耗时(秒)",
        "最佳验证准确率", "测试集准确率",
        "TP(真阳性)", "TN(真阴性)", "FP(假阳性)", "FN(假阴性)",
        "精确率(Precision)", "召回率(Recall)", "F1分数",
        "训练集样本数", "验证集样本数", "测试集样本数",
        "训练轮数", "批次大小", "初始学习率", "权重衰减", "模型变体", "优化器类型"
    ],
    "数值": [
        round(total_train_time, 2), round(total_train_time_min, 2),
        round(sum(epoch_time_history) / len(epoch_time_history), 2),
        round(best_val_acc, 4), round(test_acc, 4),
        TP, TN, FP, FN,
        round(precision, 4), round(recall, 4), round(f1, 4),
        len(train_dataset), len(val_dataset), len(test_dataset),
        epochs, batch_size, lr, weight_decay, f"ConvNeXt-{model_variant}", "RMSprop"
    ],
    "备注": [
        "所有epoch总耗时", "转换为分钟", "各epoch平均耗时",
        "训练过程中最佳验证集准确率", "测试集最终准确率",
        "真实有损伤+预测有损伤", "真实无损伤+预测无损伤", "真实无损伤+预测有损伤", "真实有损伤+预测无损伤",
        "Precision=TP/(TP+FP)", "Recall=TP/(TP+FN)", "F1=2*(P*R)/(P+R)",
        "训练集样本总数", "验证集样本总数", "测试集样本总数",
        "训练迭代轮数", "每个批次的样本数", "RMSprop初始学习率", "权重衰减值（防止过拟合）",
        f"ConvNeXt-{model_variant}预训练", "alpha=0.99, eps=1e-08"
    ]
}
metrics_df = pd.DataFrame(metrics_data)

# 每epoch明细
epoch_records = []
for i in range(epochs):
    epoch_records.append({
        "epoch": i + 1,
        "train_loss": float(train_loss_history[i]),
        "train_acc": float(train_acc_history[i]),
        "val_acc": float(val_acc_history[i]),
        "epoch_time_sec": float(epoch_time_history[i]),
        "learning_rate": float(scheduler.get_lr()[0] if i < len(scheduler.get_lr()) else scheduler.get_last_lr()[0])
    })
epoch_df = pd.DataFrame(epoch_records)

# 保存到Excel
with pd.ExcelWriter(metrics_excel_path, engine="openpyxl") as writer:
    metrics_df.to_excel(writer, index=False, sheet_name="summary")
    epoch_df.to_excel(writer, index=False, sheet_name="per_epoch")

# 保存Softmax输出
softmax_df = pd.DataFrame(softmax_records)
softmax_df.to_excel(softmax_excel_path, index=False, engine="openpyxl")

print(f"✅ 指标文件保存路径: {os.path.abspath(metrics_excel_path)}")
print(f"✅ Softmax输出保存路径: {os.path.abspath(softmax_excel_path)}")
print(f"✅ 最佳模型保存路径: {os.path.abspath(best_model_path)}")


# ======================== 8. 单张图像预测函数（可选） ========================
def predict_single_image(img_path):
    """预测单张图像的类别"""
    model.eval()
    # 加载并预处理图像
    img = datasets.folder.default_loader(img_path)
    img = val_test_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        prob = torch.softmax(output, dim=1)
        pred = torch.argmax(prob, dim=1).item()

    print(f"\n🔍 单张图像预测结果：")
    print(f"图像路径: {img_path}")
    print(f"预测类别: {class_names[pred]} | 置信度: {prob[0][pred]:.4f}")
    print(f"无损伤概率: {prob[0][0]:.4f} | 有损伤概率: {prob[0][1]:.4f}")

# 示例：预测测试集第一张图像（取消注释运行）
# if len(test_dataset) > 0:
#     test_img_path, _ = test_dataset.samples[0]
#     predict_single_image(test_img_path)