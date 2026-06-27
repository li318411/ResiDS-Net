import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import time
import pandas as pd
from datetime import datetime

# -------------------------- 1. 基础配置 --------------------------
train_dir = r"D:\项目\训练集"
val_dir = r"D:\项目\验证集"
test_dir = r"D:\项目\测试集"

batch_size = 32
epochs = 20
lr = 1e-4  # 使用小学习率来微调
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
print(f"训练集路径: {train_dir}")
print(f"验证集路径: {val_dir}")
print(f"测试集路径: {test_dir}")

metrics_excel_path = "hurricane_training_metrics.xlsx"  # 指标汇总 + 每epoch明细
softmax_excel_path = "hurricane_softmax_output.xlsx"  # Softmax输出
best_model_path = "cspdarknet53_hurricane_best.pth"  # 保存模型路径

# -------------------------- 2. 数据预处理（不加增强） --------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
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

# 类别名称映射（按你的二分类）
class_names = {0: "无损伤", 1: "有损伤"}


# -------------------------- 3. 标准CSPDarknet53实现（适配二分类） --------------------------
class CSPDarkResidualBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        reduced_channels = in_channels // 2
        self.conv_path = nn.Sequential(
            nn.Conv2d(in_channels, reduced_channels, 1, padding=0, bias=False),
            nn.BatchNorm2d(reduced_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(reduced_channels, in_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.LeakyReLU(0.1, inplace=True)
        )

    def forward(self, x):
        return x + self.conv_path(x)  # 残差连接


class CSPLayer(nn.Module):
    def __init__(self, block, in_channels, num_blocks):
        super().__init__()
        self.split_channels = in_channels // 2
        # 路径2：经过num_blocks个残差块
        self.res_blocks = self.make_layer(block, self.split_channels, num_blocks)
        # 融合卷积：拼接后通道数=in_channels，压缩回in_channels
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.LeakyReLU(0.1, inplace=True)
        )

    def forward(self, x):
        # 拆分通道为两部分
        x1, x2 = torch.split(x, [self.split_channels, self.split_channels], dim=1)
        # x2走残差块，x1直接保留
        x2 = self.res_blocks(x2)
        # 拼接+融合
        out = torch.cat([x1, x2], dim=1)
        out = self.fusion_conv(out)
        return out

    def make_layer(self, block, in_channels, num_blocks):
        layers = [block(in_channels) for _ in range(num_blocks)]
        return nn.Sequential(*layers)


class CSPDarknet53(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # 主干网络：标准通道+残差块配置
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True)
        )

        # 阶段1: 32 → 64 (1个残差块)
        self.stage1 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),
            CSPLayer(CSPDarkResidualBlock, 64, num_blocks=1)
        )

        # 阶段2: 64 → 128 (2个残差块)
        self.stage2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),
            CSPLayer(CSPDarkResidualBlock, 128, num_blocks=2)
        )

        # 阶段3: 128 → 256 (8个残差块)
        self.stage3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.1, inplace=True),
            CSPLayer(CSPDarkResidualBlock, 256, num_blocks=8)
        )

        # 阶段4: 256 → 512 (8个残差块)
        self.stage4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.1, inplace=True),
            CSPLayer(CSPDarkResidualBlock, 512, num_blocks=8)
        )

        # 阶段5: 512 → 1024 (4个残差块)
        self.stage5 = nn.Sequential(
            nn.Conv2d(512, 1024, 3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(1024),
            nn.LeakyReLU(0.1, inplace=True),
            CSPLayer(CSPDarkResidualBlock, 1024, num_blocks=4)
        )

        # 分类头：全局平均池化 + 全连接
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.stage5(x)

        x = self.avg_pool(x)
        x = torch.flatten(x, 1)  # 展平: [B, 1024, 1, 1] → [B, 1024]
        x = self.fc(x)
        return x


# 生成模型的函数
def cspdarknet53(num_classes):
    return CSPDarknet53(num_classes)


# -------------------------- 4. 损失函数 & 优化器 --------------------------
model = cspdarknet53(num_classes=2)  # 二分类：num_classes=2
model = model.to(device)

criterion = nn.CrossEntropyLoss()
# ========== 关键修改：替换为SGDM优化器 ==========
# momentum=0.9是SGDM的经典配置，能加速收敛并减少震荡
optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)

# -------------------------- 5. 训练&验证循环 --------------------------
best_val_acc = 0.0
train_loss_history = []
train_acc_history = []
val_acc_history = []
epoch_time_history = []

total_train_start = time.time()
print("\n===== 开始训练 =====")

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

# -------------------------- 6. 测试阶段 --------------------------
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

# -------------------------- 7. 保存指标到Excel --------------------------
metrics_data = {
    "指标名称": [
        "总训练时间(秒)", "总训练时间(分钟)", "平均每轮耗时(秒)",
        "最佳验证准确率", "测试集准确率",
        "TP(真阳性)", "TN(真阴性)", "FP(假阳性)", "FN(假阴性)",
        "精确率(Precision)", "召回率(Recall)", "F1分数",
        "训练集样本数", "验证集样本数", "测试集样本数",
        "训练轮数", "批次大小", "学习率",
        "模型", "优化器"  # 新增优化器标注
    ],
    "数值": [
        round(total_train_time, 2), round(total_train_time_min, 2),
        round(sum(epoch_time_history) / len(epoch_time_history), 2),
        round(best_val_acc, 4), round(test_acc, 4),
        TP, TN, FP, FN,
        round(precision, 4), round(recall, 4), round(f1, 4),
        len(train_dataset), len(val_dataset), len(test_dataset),
        epochs, batch_size, lr,
        "CSPDarknet53", "SGDM (momentum=0.9)"  # 新增优化器标注
    ],
    "备注": [
        "所有epoch总耗时", "转换为分钟", "各epoch平均耗时",
        "训练过程中最佳验证集准确率", "测试集最终准确率",
        "真实有损伤+预测有损伤", "真实无损伤+预测无损伤", "真实无损伤+预测有损伤", "真实有损伤+预测无损伤",
        "Precision=TP/(TP+FP)", "Recall=TP/(TP+FN)", "F1=2*(P*R)/(P+R)",
        "训练集样本总数", "验证集样本总数", "测试集样本总数",
        "训练迭代轮数", "每个批次的样本数", "优化器学习率",
        "使用的网络结构", "SGD with momentum"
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

# -------------------------- 8. 保存Softmax输出到Excel --------------------------
softmax_df = pd.DataFrame(softmax_records)
softmax_df.to_excel(softmax_excel_path, index=False, engine="openpyxl")
print(f"✅ Softmax输出已保存到: {os.path.abspath(softmax_excel_path)}")