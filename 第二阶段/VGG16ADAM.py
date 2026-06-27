import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import os
import time
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

# -------------------------- 1. 基础配置 --------------------------
train_dir = r"D:\项目\sci数据集\train"
val_dir = r"D:\项目\sci数据集\val"
test_dir = r"D:\项目\sci数据集\test"

batch_size = 32
epochs = 20
lr = 1e-4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

metrics_excel_path = "hurricane_4class_training_metrics.xlsx"
softmax_excel_path = "hurricane_4class_softmax_output.xlsx"

# -------------------------- 2. 数据预处理（去掉Resize，保留Normalize） --------------------------
transform = transforms.Compose([
    # transforms.Resize((224, 224)),  # [修改1] 注释掉Resize，因为已经是224x224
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
print(f"训练集: {len(train_dataset)}")
print(f"验证集: {len(val_dataset)}")
print(f"测试集: {len(test_dataset)}")
print(f"类别映射: {train_dataset.class_to_idx}")

# [修改2] 更新为4个类别名称
class_names = {0: "无损伤", 1: "轻微损伤", 2: "严重损伤", 3: "完全摧毁"}

# -------------------------- 3. 加载VGG16并适配4分类 --------------------------
model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)  # 更新写法避免警告

num_ftrs = model.classifier[6].in_features
model.classifier[6] = nn.Linear(num_ftrs, 4)  # [修改3] 输出改为4
model = model.to(device)

# -------------------------- 4. 定义损失函数和优化器 --------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

# -------------------------- 5. 训练&验证循环 --------------------------
best_val_acc = 0.0
train_loss_history = []
train_acc_history = []
val_acc_history = []
epoch_time_history = []

total_train_start = time.time()
print("\n===== 开始训练（4分类） =====")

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
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, preds = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (preds == labels).sum().item()

    scheduler.step()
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
        torch.save(model.state_dict(), "vgg16_4class_best.pth")
        print(f"★ 保存最佳模型（验证准确率: {best_val_acc:.4f}）")

    print(
        f"Epoch [{epoch + 1}/{epochs}] | 训练损失: {epoch_loss:.4f} | 训练准确率: {epoch_train_acc:.4f} "
        f"| 验证准确率: {val_acc:.4f} | 耗时: {epoch_time:.2f}s"
    )

total_train_time = time.time() - total_train_start
# [修改4] 删除 total_train_time_min 计算

# -------------------------- 6. 测试阶段（4分类评估） --------------------------
print("\n===== 测试阶段 =====")
model.load_state_dict(torch.load("vgg16_4class_best.pth", map_location=device))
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

        # 收集用于sklearn计算指标
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())

        # [修改5] 记录4个类别的Softmax
        for i in range(len(labels)):
            true_label = labels[i].item()
            pred_label = preds[i].item()
            sample_idx = batch_idx * batch_size + i

            if sample_idx < len(test_dataset):
                img_path, _ = test_dataset.samples[sample_idx]
                # 构建4个概率的字典
                prob_dict = {
                    "样本路径": img_path,
                    "真实标签": true_label,
                    "真实标签名称": class_names.get(true_label, str(true_label)),
                    "预测标签": pred_label,
                    "预测标签名称": class_names.get(pred_label, str(pred_label))
                }
                # 动态添加4个类别的概率列
                for cls_idx in range(4):
                    prob_dict[f"{class_names[cls_idx]}_概率"] = round(softmax_probs[i][cls_idx].item(), 6)

                softmax_records.append(prob_dict)

test_acc = test_correct / test_total
# [修改6] 使用sklearn计算多分类指标 (Macro平均)
precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro')

print(f"测试集准确率: {test_acc:.4f}")
print(f"宏精确率(Macro Precision): {precision:.4f}")
print(f"宏召回率(Macro Recall): {recall:.4f}")
print(f"宏F1分数(Macro F1): {f1:.4f}")
print(f"\n训练耗时：总计 {total_train_time:.2f} 秒")  # [修改7] 只显示秒

# -------------------------- 7. 保存指标到Excel --------------------------
print("\n===== 保存指标 =====")
# 汇总表（简化，去掉分钟，适配4分类）
metrics_data = {
    "指标名称": [
        "总训练时间(秒)", "平均每轮耗时(秒)", "最佳验证准确率", "测试集准确率",
        "宏精确率", "宏召回率", "宏F1分数",
        "训练集样本数", "验证集样本数", "测试集样本数", "训练轮数", "批次大小"
    ],
    "数值": [
        round(total_train_time, 2), round(sum(epoch_time_history) / len(epoch_time_history), 2),
        round(best_val_acc, 4), round(test_acc, 4),
        round(precision, 4), round(recall, 4), round(f1, 4),
        len(train_dataset), len(val_dataset), len(test_dataset), epochs, batch_size
    ]
}
metrics_df = pd.DataFrame(metrics_data)

# Epoch明细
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