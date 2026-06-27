import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import os
import time
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support
import torch.nn.functional as F

# =========================================================
# 0. 定义即插即用模块：ConvModulation (来自 Conv2Former)
# =========================================================

class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first. """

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


class ConvModulation(nn.Module):
    """
    轻量级卷积调制模块 (仅空间部分)
    作用在 ResNet 的 Stage 4 输出上，精炼特征
    """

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
        x = self.att(x) * self.v(x)  # 核心调制操作
        x = self.proj(x)
        return x + identity


# -------------------------- 1. 基础配置 --------------------------
train_dir = r"D:\项目\sci数据集\train"
val_dir = r"D:\项目\sci数据集\val"
test_dir = r"D:\项目\sci数据集\test"

batch_size = 32
epochs = 20
lr = 1e-4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 修改一下文件名，以示区别
metrics_excel_path = "resnet50_convmod_4class_training_metrics.xlsx"
softmax_excel_path = "resnet50_convmod_4class_softmax_output.xlsx"
best_model_path = "resnet50_convmod_4class_best.pth"

# -------------------------- 2. 数据预处理 --------------------------
# 注意：如果你去掉了 Resize，请确保你的数据集图片本身就是 224x224 左右，
# 或者这里由于去掉了Resize可能会报错。如果报错，请取消下面 Resize 的注释。
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # 建议加上，保证输入尺寸一致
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
print(f"类别映射: {train_dataset.class_to_idx}")
class_names = {0: "无损伤", 1: "轻微损伤", 2: "严重损伤", 3: "完全摧毁"}

# -------------------------- 3. 加载ResNet50并插入模块 --------------------------
# 使用torchvision自带的ResNet50
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

# 修改最后的全连接层，从1000类改为4类
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 4)

# =========================================================
# 3.5 【关键改动】在这里插入我们的 ConvModulation 模块
# =========================================================
# 我们把模块插在 ResNet 的 layer4 和 avgpool 之间
# ResNet50 layer4 输出的通道数是 2048
backbone_out_channels = 2048

# 构建一个新的 Sequential，包含原来的 layer4 和我们的模块
# 这里使用 nn.Sequential 把它们包起来
model.layer4 = nn.Sequential(
    model.layer4,  # 保留原有的 layer4
    ConvModulation(dim=backbone_out_channels, kernel_size=11)  # 插入我们的模块
)
# =========================================================

model = model.to(device)
print("✅ 已成功插入 ConvModulation 模块到 ResNet Layer4 之后!")

# -------------------------- 4. 损失函数 & 优化器 --------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)

# -------------------------- 5. 训练&验证循环 (保持不变) --------------------------
best_val_acc = 0.0
train_loss_history = []
train_acc_history = []
val_acc_history = []
epoch_time_history = []

total_train_start = time.time()
print("\n===== 开始训练（ResNet50 + ConvMod 4分类） =====")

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

# -------------------------- 6. 测试阶段（保持不变） --------------------------
print("\n===== 测试阶段 =====")
model.load_state_dict(torch.load(best_model_path, map_location=device))
model.eval()

test_correct = 0
test_total = 0
all_labels = []
all_preds = []
softmax_records = []

with torch.no_grad():
    for batch_idx, (inputs, labels) in enumerate(test_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        softmax_probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)

        test_total += labels.size(0)
        test_correct += (preds == labels).sum().item()

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

        for i in range(len(labels)):
            true_label = labels[i].item()
            pred_label = preds[i].item()
            sample_idx = batch_idx * batch_size + i

            if sample_idx < len(test_dataset):
                img_path, _ = test_dataset.samples[sample_idx]
                prob_dict = {
                    "样本路径": img_path,
                    "真实标签": true_label,
                    "真实标签名称": class_names.get(true_label, str(true_label)),
                    "预测标签": pred_label,
                    "预测标签名称": class_names.get(pred_label, str(pred_label))
                }
                for cls_idx in range(4):
                    prob_dict[f"{class_names[cls_idx]}_概率"] = round(softmax_probs[i][cls_idx].item(), 6)

                softmax_records.append(prob_dict)

test_acc = test_correct / test_total
precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro')

print(f"\n📊 测试集结果：")
print(f"测试集准确率: {test_acc:.4f}")
print(f"宏精确率(Macro Precision): {precision:.4f}")
print(f"宏召回率(Macro Recall): {recall:.4f}")
print(f"宏F1分数(Macro F1): {f1:.4f}")

# -------------------------- 7. 保存指标到Excel --------------------------
print("\n💾 保存指标...")
metrics_data = {
    "指标名称": [
        "总训练时间(秒)", "平均每轮耗时(秒)", "最佳验证准确率", "测试集准确率",
        "宏精确率", "宏召回率", "宏F1分数",
        "训练集样本数", "验证集样本数", "测试集样本数", "训练轮数", "批次大小", "模型"
    ],
    "数值": [
        round(total_train_time, 2), round(sum(epoch_time_history) / len(epoch_time_history), 2),
        round(best_val_acc, 4), round(test_acc, 4),
        round(precision, 4), round(recall, 4), round(f1, 4),
        len(train_dataset), len(val_dataset), len(test_dataset), epochs, batch_size, "ResNet50_ConvMod"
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
        "epoch_time_sec": float(epoch_time_history[i])
    })
epoch_df = pd.DataFrame(epoch_records)

with pd.ExcelWriter(metrics_excel_path, engine="openpyxl") as writer:
    metrics_df.to_excel(writer, index=False, sheet_name="summary")
    epoch_df.to_excel(writer, index=False, sheet_name="per_epoch")

print(f"✅ 指标已保存: {os.path.abspath(metrics_excel_path)}")

# -------------------------- 8. 保存Softmax --------------------------
softmax_df = pd.DataFrame(softmax_records)
softmax_df.to_excel(softmax_excel_path, index=False, engine="openpyxl")
print(f"✅ Softmax已保存: {os.path.abspath(softmax_excel_path)}")