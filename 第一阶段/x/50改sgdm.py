import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import os
import time
import pandas as pd
import torch.nn.functional as F

# =========================================================
# 0. 定义即插即用模块：ConvModulation
# =========================================================
class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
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

class ConvModulation(nn.Module):
    """轻量级卷积调制模块，适配二分类任务"""
    def __init__(self, dim, kernel_size=11):
        super().__init__()
        self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_first")
        self.att = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        )
        self.v = nn.Conv2d(dim, dim, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        identity = x  # 残差连接
        x = self.norm(x)
        x = self.att(x) * self.v(x)  # 核心卷积调制
        x = self.proj(x)
        return x + identity

# -------------------------- 1. 基础配置（完全还原你的二分类路径） --------------------------
train_dir = r"D:\项目\训练集"
val_dir = r"D:\项目\验证集"
test_dir = r"D:\项目\测试集"

batch_size = 32
epochs = 20
lr = 1e-2  # SGDM 学习率通常比 Adam 大 10~100 倍，这里用 0.01
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
print(f"训练集路径: {train_dir}")
print(f"验证集路径: {val_dir}")
print(f"测试集路径: {test_dir}")

# 文件名加_convmod区分，避免覆盖你原始纯ResNet50的结果
metrics_excel_path = "hurricane_training_metrics_resnet50_convmod_sgdm.xlsx"
softmax_excel_path = "hurricane_softmax_output_resnet50_convmod_sgdm.xlsx"
best_model_path = "resnet50_hurricane_best_convmod_sgdm.pth"

# -------------------------- 2. 数据预处理（完全和你原始代码一致） --------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # ResNet50 标准输入尺寸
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

class_names = {0: "无损伤", 1: "有损伤"}  # 严格保持二分类

# -------------------------- 3. 加载ResNet50 + 插入ConvModulation模块 --------------------------
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

# 全量微调：不冻结任何参数，和你原始代码一致
for param in model.parameters():
    param.requires_grad = True

# 修改分类头：严格保持2分类，和你原始代码一致
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)

# 【核心改动】插入ConvModulation模块到layer4和avgpool之间，不改动原有前向逻辑
backbone_out_channels = 2048  # ResNet50 layer4输出通道固定为2048
model.layer4 = nn.Sequential(
    model.layer4,  # 保留原有的layer4完整结构
    ConvModulation(dim=backbone_out_channels, kernel_size=11)  # 插入调制模块
)

model = model.to(device)
print("✅ 已成功插入ConvModulation模块，保持二分类任务不变！")

# -------------------------- 4. 损失函数 & 优化器 (已改为 SGDM) --------------------------
criterion = nn.CrossEntropyLoss()
# ==============================================================================
# 🟢 已修改为 SGDM (SGD + momentum) 优化器
# ==============================================================================
optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)

# -------------------------- 5. 训练&验证循环（和你原始代码100%一致，无任何修改） --------------------------
best_val_acc = 0.0
train_loss_history = []
train_acc_history = []
val_acc_history = []
epoch_time_history = []

total_train_start = time.time()
print("\n===== 开始训练（ResNet50+ConvMod 二分类全量微调） =====")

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

    # 验证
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

# -------------------------- 6. 测试阶段（完全还原你二分类的TP/TN/FP/FN计算逻辑） --------------------------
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

            # 二分类混淆矩阵统计，和你原始代码完全一致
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
print(f"\n训练耗时：总计 {total_train_time:.2f} 秒")
print(f"平均每轮耗时: {sum(epoch_time_history) / len(epoch_time_history):.2f} 秒")

# -------------------------- 7. 保存指标到Excel（完全还原你原始的表格结构） --------------------------
print("\n===== 保存指标到Excel（summary + per_epoch） =====")

metrics_data = {
    "指标名称": [
        "总训练时间(秒)", "平均每轮耗时(秒)",
        "最佳验证准确率", "测试集准确率",
        "TP(真阳性)", "TN(真阴性)", "FP(假阳性)", "FN(假阴性)",
        "精确率(Precision)", "召回率(Recall)", "F1分数",
        "训练集样本数", "验证集样本数", "测试集样本数",
        "训练轮数", "批次大小", "学习率",
        "模型"
    ],
    "数值": [
        round(total_train_time, 2),
        round(sum(epoch_time_history) / len(epoch_time_history), 2),
        round(best_val_acc, 4), round(test_acc, 4),
        TP, TN, FP, FN,
        round(precision, 4), round(recall, 4), round(f1, 4),
        len(train_dataset), len(val_dataset), len(test_dataset),
        epochs, batch_size, lr,
        "ResNet50_ConvMod_SGDM"
    ],
    "备注": [
        "所有epoch总耗时", "各epoch平均耗时",
        "训练过程中最佳验证集准确率", "测试集最终准确率",
        "真实有损伤+预测有损伤", "真实无损伤+预测无损伤", "真实无损伤+预测有损伤", "真实有损伤+预测无损伤",
        "Precision=TP/(TP+FP)", "Recall=TP/(TP+FN)", "F1=2*(P*R)/(P+R)",
        "训练集样本总数", "验证集样本总数", "测试集样本总数",
        "训练迭代轮数", "每个批次的样本数", "优化器学习率",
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

# -------------------------- 8. 保存Softmax输出到Excel（和你原始代码完全一致） --------------------------
print("\n===== 保存Softmax输出到Excel =====")
softmax_df = pd.DataFrame(softmax_records)
softmax_df.to_excel(softmax_excel_path, index=False, engine="openpyxl")
print(f"✅ Softmax输出已保存到: {os.path.abspath(softmax_excel_path)}")

# -------------------------- 9. 训练完成 --------------------------
print("\n===== 训练完成 =====")
print(f"最佳验证准确率: {best_val_acc:.4f}")
print(f"最终训练损失: {train_loss_history[-1]:.4f}")
print(f"最终训练准确率: {train_acc_history[-1]:.4f}")
print(f"最终验证准确率: {val_acc_history[-1]:.4f}")
print(f"测试集准确率: {test_acc:.4f}")
print(f"最佳模型保存路径: {best_model_path}")
print(f"指标Excel路径: {os.path.abspath(metrics_excel_path)}")
print(f"Softmax Excel路径: {os.path.abspath(softmax_excel_path)}")

# -------------------------- 可选：测试单张图像（完全还原你原始的函数） --------------------------
def predict_single_image(img_path):
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    img = datasets.folder.default_loader(img_path)
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img)
        prob = torch.softmax(output, dim=1)
        pred = torch.argmax(prob, dim=1).item()
    print(f"\n单张图像预测结果:")
    print(f"图像路径: {img_path}")
    print(f"预测类别: {class_names.get(pred, str(pred))} (置信度: {prob[0][pred]:.4f})")

# 示例：
# test_img_path, _ = test_dataset.samples[0]
# predict_single_image(test_img_path)