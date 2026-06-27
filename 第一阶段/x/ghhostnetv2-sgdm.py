import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import time
import pandas as pd
from datetime import datetime
import math
import torch.nn.functional as F
import gc

# -------------------------- 1. 基础配置 --------------------------
# 数据集路径（保持你原有的路径）
train_dir = r"D:\项目\训练集"
val_dir = r"D:\项目\验证集"
test_dir = r"D:\项目\测试集"

# 训练参数（可根据需要调整）
batch_size = 32
epochs = 20
lr = 1e-4 # GhostNetV2轻量级，建议用小学习率
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
print(f"训练集路径: {train_dir}")
print(f"验证集路径: {val_dir}")
print(f"测试集路径: {test_dir}")

# 保存路径（适配GhostNetV2）
metrics_excel_path = "ghostnetv2_hurricane_training_metrics.xlsx"   # 指标汇总 + 每epoch明细
softmax_excel_path = "ghostnetv2_hurricane_softmax_output.xlsx"     # Softmax输出
best_model_path = "ghostnetv2_hurricane_best.pth"                  # 保存模型路径

# -------------------------- 2. 数据预处理（保持你原有的配置） --------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # GhostNetV2标准输入尺寸
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dataset = datasets.ImageFolder(root=train_dir, transform=transform)
val_dataset = datasets.ImageFolder(root=val_dir, transform=transform)
test_dataset = datasets.ImageFolder(root=test_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"\n数据集总数量: {len(train_dataset) + len(val_dataset) + len(test_dataset)}")
print(f"训练集数量: {len(train_dataset)}")
print(f"验证集数量: {len(val_dataset)}")
print(f"测试集数量: {len(test_dataset)}")
print(f"类别映射: {train_dataset.class_to_idx}")

# 类别名称映射（你的二分类）
class_names = {0: "无损伤", 1: "有损伤"}

# -------------------------- 3. 你论文中使用的GhostNetV2完整实现（适配二分类） --------------------------
def _make_divisible(v, divisor, min_value=None):
    """保证通道数被指定数整除（你论文中的实现）"""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

def hard_sigmoid(x, inplace: bool = False):
    if inplace:
        return x.add_(3.).clamp_(0., 6.).div_(6.)
    else:
        return F.relu6(x + 3.) / 6.

class SqueezeExcite(nn.Module):
    def __init__(self, in_chs, se_ratio=0.25, reduced_base_chs=None,
                 act_layer=nn.ReLU, gate_fn=hard_sigmoid, divisor=4, **_):
        super(SqueezeExcite, self).__init__()
        self.gate_fn = gate_fn
        reduced_chs = _make_divisible((reduced_base_chs or in_chs) * se_ratio, divisor)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_reduce = nn.Conv2d(in_chs, reduced_chs, 1, bias=True)
        self.act1 = act_layer(inplace=True)
        self.conv_expand = nn.Conv2d(reduced_chs, in_chs, 1, bias=True)

    def forward(self, x):
        x_se = self.avg_pool(x)
        x_se = self.conv_reduce(x_se)
        x_se = self.act1(x_se)
        x_se = self.conv_expand(x_se)
        x = x * self.gate_fn(x_se)
        return x

class ConvBnAct(nn.Module):
    def __init__(self, in_chs, out_chs, kernel_size,
                 stride=1, act_layer=nn.ReLU):
        super(ConvBnAct, self).__init__()
        self.conv = nn.Conv2d(in_chs, out_chs, kernel_size, stride, kernel_size // 2, bias=False)
        self.bn1 = nn.BatchNorm2d(out_chs)
        self.act1 = act_layer(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn1(x)
        x = self.act1(x)
        return x

class GhostModuleV2(nn.Module):
    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1, relu=True, mode=None):
        super(GhostModuleV2, self).__init__()
        self.mode = mode
        self.gate_fn = nn.Sigmoid()

        if self.mode in ['original']:
            self.oup = oup
            init_channels = math.ceil(oup / ratio)
            new_channels = init_channels * (ratio - 1)
            self.primary_conv = nn.Sequential(
                nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size // 2, bias=False),
                nn.BatchNorm2d(init_channels),
                nn.ReLU(inplace=True) if relu else nn.Sequential(),
            )
            self.cheap_operation = nn.Sequential(
                nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels, bias=False),
                nn.BatchNorm2d(new_channels),
                nn.ReLU(inplace=True) if relu else nn.Sequential(),
            )
        elif self.mode in ['attn']:
            self.oup = oup
            init_channels = math.ceil(oup / ratio)
            new_channels = init_channels * (ratio - 1)
            self.primary_conv = nn.Sequential(
                nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size // 2, bias=False),
                nn.BatchNorm2d(init_channels),
                nn.ReLU(inplace=True) if relu else nn.Sequential(),
            )
            self.cheap_operation = nn.Sequential(
                nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size // 2, groups=init_channels, bias=False),
                nn.BatchNorm2d(new_channels),
                nn.ReLU(inplace=True) if relu else nn.Sequential(),
            )
            self.short_conv = nn.Sequential(
                nn.Conv2d(inp, oup, kernel_size, stride, kernel_size // 2, bias=False),
                nn.BatchNorm2d(oup),
                nn.Conv2d(oup, oup, kernel_size=(1, 5), stride=1, padding=(0, 2), groups=oup, bias=False),
                nn.BatchNorm2d(oup),
                nn.Conv2d(oup, oup, kernel_size=(5, 1), stride=1, padding=(2, 0), groups=oup, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x):
        if self.mode in ['original']:
            x1 = self.primary_conv(x)
            x2 = self.cheap_operation(x1)
            out = torch.cat([x1, x2], dim=1)
            return out[:, :self.oup, :, :]
        elif self.mode in ['attn']:
            res = self.short_conv(F.avg_pool2d(x, kernel_size=2, stride=2))
            x1 = self.primary_conv(x)
            x2 = self.cheap_operation(x1)
            out = torch.cat([x1, x2], dim=1)
            return out[:, :self.oup, :, :] * F.interpolate(self.gate_fn(res), size=(out.shape[-2], out.shape[-1]),
                                                           mode='nearest')

class GhostBottleneckV2(nn.Module):
    def __init__(self, in_chs, mid_chs, out_chs, dw_kernel_size=3,
                 stride=1, act_layer=nn.ReLU, se_ratio=0., layer_id=None):
        super(GhostBottleneckV2, self).__init__()
        has_se = se_ratio is not None and se_ratio > 0.
        self.stride = stride

        # 分层切换Original/Attn模式（你论文中的逻辑）
        if layer_id <= 1:
            self.ghost1 = GhostModuleV2(in_chs, mid_chs, relu=True, mode='original')
        else:
            self.ghost1 = GhostModuleV2(in_chs, mid_chs, relu=True, mode='attn')

        # Depth-wise convolution
        if self.stride > 1:
            self.conv_dw = nn.Conv2d(mid_chs, mid_chs, dw_kernel_size, stride=stride,
                                     padding=(dw_kernel_size - 1) // 2, groups=mid_chs, bias=False)
            self.bn_dw = nn.BatchNorm2d(mid_chs)

        # Squeeze-and-excitation
        if has_se:
            self.se = SqueezeExcite(mid_chs, se_ratio=se_ratio)
        else:
            self.se = None

        self.ghost2 = GhostModuleV2(mid_chs, out_chs, relu=False, mode='original')

        # shortcut
        if (in_chs == out_chs and self.stride == 1):
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_chs, in_chs, dw_kernel_size, stride=stride,
                          padding=(dw_kernel_size - 1) // 2, groups=in_chs, bias=False),
                nn.BatchNorm2d(in_chs),
                nn.Conv2d(in_chs, out_chs, 1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_chs),
            )

    def forward(self, x):
        residual = x
        x = self.ghost1(x)
        if self.stride > 1:
            x = self.conv_dw(x)
            x = self.bn_dw(x)
        if self.se is not None:
            x = self.se(x)
        x = self.ghost2(x)
        x += self.shortcut(residual)
        return x

class GhostNetV2(nn.Module):
    def __init__(self, cfgs, num_classes=2, width=1.0, dropout=0.2):
        super(GhostNetV2, self).__init__()
        self.cfgs = cfgs
        self.dropout = dropout

        # 初始卷积层
        output_channel = _make_divisible(16 * width, 4)
        self.conv_stem = nn.Conv2d(3, output_channel, 3, 2, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(output_channel)
        self.act1 = nn.ReLU(inplace=True)
        input_channel = output_channel

        # 构建主干网络（分层ID控制）
        stages = []
        layer_id = 0
        for cfg in self.cfgs:
            layers = []
            for k, exp_size, c, se_ratio, s in cfg:
                output_channel = _make_divisible(c * width, 4)
                hidden_channel = _make_divisible(exp_size * width, 4)
                layers.append(GhostBottleneckV2(input_channel, hidden_channel, output_channel, k, s,
                                            se_ratio=se_ratio, layer_id=layer_id))
                input_channel = output_channel
                layer_id += 1
            stages.append(nn.Sequential(*layers))

        output_channel = _make_divisible(exp_size * width, 4)
        stages.append(nn.Sequential(ConvBnAct(input_channel, output_channel, 1)))
        input_channel = output_channel

        self.blocks = nn.Sequential(*stages)

        # 分类头（适配二分类）
        output_channel = 1280
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv_head = nn.Conv2d(input_channel, output_channel, 1, 1, 0, bias=True)
        self.act2 = nn.ReLU(inplace=True)
        self.classifier = nn.Linear(output_channel, num_classes)

    def forward(self, x):
        x = self.conv_stem(x)
        x = self.bn1(x)
        x = self.act1(x)
        x = self.blocks(x)
        x = self.global_pool(x)
        x = self.conv_head(x)
        x = self.act2(x)
        x = x.view(x.size(0), -1)
        if self.dropout > 0.:
            x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.classifier(x)
        return x

def ghostnetv2(num_classes=2, width=1.0, dropout=0.2):
    """生成GhostNetV2模型（适配二分类）"""
    cfgs = [
        # k, t, c, SE, s
        [[3, 16, 16, 0, 1]],
        [[3, 48, 24, 0, 2]],
        [[3, 72, 24, 0, 1]],
        [[5, 72, 40, 0.25, 2]],
        [[5, 120, 40, 0.25, 1]],
        [[3, 240, 80, 0, 2]],
        [[3, 200, 80, 0, 1],
         [3, 184, 80, 0, 1],
         [3, 184, 80, 0, 1],
         [3, 480, 112, 0.25, 1],
         [3, 672, 112, 0.25, 1]
         ],
        [[5, 672, 160, 0.25, 2]],
        [[5, 960, 160, 0, 1],
         [5, 960, 160, 0.25, 1],
         [5, 960, 160, 0, 1],
         [5, 960, 160, 0.25, 1]
         ]
    ]
    return GhostNetV2(cfgs, num_classes=num_classes, width=width, dropout=dropout)

# -------------------------- 4. 初始化模型（适配二分类） --------------------------
model = ghostnetv2(num_classes=2, width=1.0, dropout=0.2)  # 二分类num_classes=2
model = model.to(device)

# 损失函数 & 优化器（★ 核心修改：替换为SGDM）
criterion = nn.CrossEntropyLoss()
# ★ 修改：Adam → SGDM（带动量的SGD），学习率保持1e-4，momentum=0.9是经典配置
optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)

# -------------------------- 5. 训练&验证循环（完全保留你原有的逻辑） --------------------------
best_val_acc = 0.0
train_loss_history = []
train_acc_history = []
val_acc_history = []
epoch_time_history = []

total_train_start = time.time()
print("\n===== 开始训练GhostNetV2 =====")

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    train_correct = 0
    train_total = 0
    epoch_start = time.time()

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

        _, preds = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (preds == labels).sum().item()

    epoch_loss = running_loss / len(train_dataset)
    epoch_train_acc = train_correct / train_total

    train_loss_history.append(epoch_loss)
    train_acc_history.append(epoch_train_acc)

    epoch_time = time.time() - epoch_start
    epoch_time_history.append(epoch_time)

    # ---------- 验证 ----------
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

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), best_model_path)
        print(f"★ 保存最佳模型（验证准确率: {best_val_acc:.4f}）")

    print(
        f"Epoch [{epoch + 1}/{epochs}] | 训练损失: {epoch_loss:.4f} | 训练准确率: {epoch_train_acc:.4f} "
        f"| 验证准确率: {val_acc:.4f} | 耗时: {epoch_time:.2f}s"
    )

total_train_time = time.time() - total_train_start
total_train_time_min = total_train_time / 60

# -------------------------- 6. 测试阶段（完全保留你原有的逻辑） --------------------------
print("\n===== 测试阶段 =====")
model.load_state_dict(torch.load(best_model_path, map_location=device))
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

        test_total += labels.size(0)
        test_correct += (preds == labels).sum().item()

        for i in range(len(labels)):
            true_label = labels[i].item()
            pred_label = preds[i].item()

            sample_idx = batch_idx * batch_size + i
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

            if true_label == 1 and pred_label == 1:
                TP += 1
            elif true_label == 0 and pred_label == 0:
                TN += 1
            elif true_label == 0 and pred_label == 1:
                FP += 1
            elif true_label == 1 and pred_label == 0:
                FN += 1

test_acc = test_correct / test_total
precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

print(f"测试集准确率: {test_acc:.4f}")
print(f"TP:{TP} TN:{TN} FP:{FP} FN:{FN}")
print(f"Precision:{precision:.4f} Recall:{recall:.4f} F1:{f1:.4f}")

# -------------------------- 7. 保存指标到Excel（补充优化器信息） --------------------------
metrics_data = {
    "指标名称": [
        "总训练时间(秒)", "总训练时间(分钟)", "平均每轮耗时(秒)",
        "最佳验证准确率", "测试集准确率",
        "TP(真阳性)", "TN(真阴性)", "FP(假阳性)", "FN(假阴性)",
        "精确率(Precision)", "召回率(Recall)", "F1分数",
        "训练集样本数", "验证集样本数", "测试集样本数",
        "训练轮数", "批次大小", "学习率", "优化器",
        "模型"
    ],
    "数值": [
        round(total_train_time, 2), round(total_train_time_min, 2),
        round(sum(epoch_time_history) / len(epoch_time_history), 2),
        round(best_val_acc, 4), round(test_acc, 4),
        TP, TN, FP, FN,
        round(precision, 4), round(recall, 4), round(f1, 4),
        len(train_dataset), len(val_dataset), len(test_dataset),
        epochs, batch_size, lr, "SGDM (momentum=0.9)",
        "GhostNetV2"
    ],
    "备注": [
        "所有epoch总耗时", "转换为分钟", "各epoch平均耗时",
        "训练过程中最佳验证集准确率", "测试集最终准确率",
        "真实有损伤+预测有损伤", "真实无损伤+预测无损伤", "真实无损伤+预测有损伤", "真实有损伤+预测无损伤",
        "Precision=TP/(TP+FP)", "Recall=TP/(TP+FN)", "F1=2*(P*R)/(P+R)",
        "训练集样本总数", "验证集样本总数", "测试集样本总数",
        "训练迭代轮数", "每个批次的样本数", "优化器学习率", "SGD with momentum=0.9",
        "使用的网络结构"
    ]
}
metrics_df = pd.DataFrame(metrics_data)

epoch_records = []
for i in range(epochs):
    epoch_records.append({
        "epoch": i + 1,
        "train_loss": float(train_loss_history[i]),
        "train_acc": float(train_acc_history[i]),
        "val_acc": float(val_acc_history[i]),
        "epoch_time_sec": float(epoch_time_history[i]),
    })
epoch_df = pd.DataFrame(epoch_records)

with pd.ExcelWriter(metrics_excel_path, engine="openpyxl") as writer:
    metrics_df.to_excel(writer, index=False, sheet_name="summary")
    epoch_df.to_excel(writer, index=False, sheet_name="per_epoch")

print(f"✅ 指标汇总+每epoch明细已保存到: {os.path.abspath(metrics_excel_path)}")

# -------------------------- 8. 保存Softmax输出到Excel（完全保留你原有的逻辑） --------------------------
softmax_df = pd.DataFrame(softmax_records)
softmax_df.to_excel(softmax_excel_path, index=False, engine="openpyxl")
print(f"✅ Softmax输出已保存到: {os.path.abspath(softmax_excel_path)}")

# 垃圾回收（适配GhostNetV2轻量级特性）
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()