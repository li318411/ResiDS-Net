import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import os
import time
import pandas as pd
from datetime import datetime

# -------------------------- 1. 基础配置（可根据显卡调整） --------------------------
train_dir = r"D:\项目\训练集"
val_dir = r"D:\项目\验证集"
test_dir = r"D:\项目\测试集"

batch_size = 32
epochs = 20
# 全参数训练时学习率要更小，避免破坏预训练权重
lr = 1e-4  # 保持学习率0.0001不变

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
print(f"训练集路径: {train_dir}")
print(f"验证集路径: {val_dir}")
print(f"测试集路径: {test_dir}")

metrics_excel_path = "hurricane_training_metrics.xlsx"  # 指标汇总 + 每epoch明细
softmax_excel_path = "hurricane_softmax_output.xlsx"  # Softmax输出

# -------------------------- 2. 数据预处理（适配VGG16） --------------------------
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

# 这里假设你的文件夹名是 0/1 或 no_damage/damage 等，映射以 ImageFolder 为准
# 你输出 softmax 的列也会按这个 idx 对应
class_names = {0: "无损伤", 1: "有损伤"}

# -------------------------- 3. 加载VGG16并适配二分类 --------------------------
model = models.vgg16(pretrained=True)

# ========== 关键修改1：移除特征层参数冻结 ==========
# 原代码中这两行被删除/注释，让所有参数都参与训练
# for param in model.features.parameters():
#     param.requires_grad = False

num_ftrs = model.classifier[6].in_features
model.classifier[6] = nn.Linear(num_ftrs, 2)
model = model.to(device)

# -------------------------- 4. 定义损失函数和优化器 --------------------------
criterion = nn.CrossEntropyLoss()
# ========== 核心修改：优化器改为RMSprop，学习率保持1e-4 ==========
# 原代码：optimizer = optim.Adam(model.parameters(), lr=lr)
optimizer = optim.RMSprop(
    model.parameters(),
    lr=lr,  # 保持学习率0.0001
    alpha=0.99,  # RMSprop默认alpha值，增强稳定性
    eps=1e-08,  # 防止分母为0
    weight_decay=0  # 如需权重衰减可添加，默认0
)
# 添加学习率调度器（可选，全参数训练时用调度器效果更好）
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

# -------------------------- 5. 训练&验证循环（记录每epoch） --------------------------
best_val_acc = 0.0
train_loss_history = []
train_acc_history = []
val_acc_history = []
epoch_time_history = []

total_train_start = time.time()
print("\n===== 开始训练（全参数训练） =====")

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

        # ========== 可选优化：添加梯度裁剪，防止全参数训练时梯度爆炸 ==========
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

        _, preds = torch.max(outputs, 1)
        train_total += labels.size(0)
        train_correct += (preds == labels).sum().item()

    # ========== 关键修改3：更新学习率调度器 ==========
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
        torch.save(model.state_dict(), "vgg16_hurricane_best.pth")
        print(f"★ 保存最佳模型（验证准确率: {best_val_acc:.4f}）")

    print(
        f"Epoch [{epoch + 1}/{epochs}] | 训练损失: {epoch_loss:.4f} | 训练准确率: {epoch_train_acc:.4f} "
        f"| 验证准确率: {val_acc:.4f} | 耗时: {epoch_time:.2f}s | 当前学习率: {scheduler.get_last_lr()[0]:.6f}"
    )

total_train_time = time.time() - total_train_start
total_train_time_min = total_train_time / 60

# -------------------------- 6. 测试阶段（评估+Softmax输出） --------------------------
print("\n===== 测试阶段 =====")
model.load_state_dict(torch.load("vgg16_hurricane_best.pth", map_location=device))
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
print(f"\n训练耗时：总计 {total_train_time:.2f} 秒（{total_train_time_min:.2f} 分钟）")
print(f"平均每轮耗时: {sum(epoch_time_history) / len(epoch_time_history):.2f} 秒")

# -------------------------- 7. 保存指标到Excel（summary + per_epoch） --------------------------
print("\n===== 保存指标到Excel（summary + per_epoch） =====")

# 汇总表（summary）
metrics_data = {
    "指标名称": [
        "总训练时间(秒)", "总训练时间(分钟)", "平均每轮耗时(秒)",
        "最佳验证准确率", "测试集准确率",
        "TP(真阳性)", "TN(真阴性)", "FP(假阳性)", "FN(假阴性)",
        "精确率(Precision)", "召回率(Recall)", "F1分数",
        "训练集样本数", "验证集样本数", "测试集样本数",
        "训练轮数", "批次大小", "初始学习率", "训练模式", "优化器类型"
    ],
    "数值": [
        round(total_train_time, 2), round(total_train_time_min, 2),
        round(sum(epoch_time_history) / len(epoch_time_history), 2),
        round(best_val_acc, 4), round(test_acc, 4),
        TP, TN, FP, FN,
        round(precision, 4), round(recall, 4), round(f1, 4),
        len(train_dataset), len(val_dataset), len(test_dataset),
        epochs, batch_size, lr, "全参数训练", "RMSprop"
    ],
    "备注": [
        "所有epoch总耗时", "转换为分钟", "各epoch平均耗时",
        "训练过程中最佳验证集准确率", "测试集最终准确率",
        "真实有损伤+预测有损伤", "真实无损伤+预测无损伤", "真实无损伤+预测有损伤", "真实有损伤+预测无损伤",
        "Precision=TP/(TP+FP)", "Recall=TP/(TP+FN)", "F1=2*(P*R)/(P+R)",
        "训练集样本总数", "验证集样本总数", "测试集样本总数",
        "训练迭代轮数", "每个批次的样本数", "RMSprop初始学习率", "VGG16所有参数参与训练", "alpha=0.99, eps=1e-08"
    ]
}
metrics_df = pd.DataFrame(metrics_data)

# 每个 epoch 的明细（per_epoch）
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

# 一次性写入同一个Excel的两个sheet，避免覆盖
with pd.ExcelWriter(metrics_excel_path, engine="openpyxl") as writer:
    metrics_df.to_excel(writer, index=False, sheet_name="summary")
    epoch_df.to_excel(writer, index=False, sheet_name="per_epoch")

print(f"✅ 指标汇总+每epoch明细已保存到: {os.path.abspath(metrics_excel_path)}")

# -------------------------- 8. 保存Softmax输出到Excel --------------------------
print("\n===== 保存Softmax输出到Excel =====")
softmax_df = pd.DataFrame(softmax_records)
softmax_df.to_excel(softmax_excel_path, index=False, engine="openpyxl")
print(f"✅ Softmax输出已保存到: {os.path.abspath(softmax_excel_path)}")

# -------------------------- 9. 训练完成：打印最终结果 --------------------------
print("\n===== 训练完成 =====")
print(f"最佳验证准确率: {best_val_acc:.4f}")
print(f"最终训练损失: {train_loss_history[-1]:.4f}")
print(f"最终训练准确率: {train_acc_history[-1]:.4f}")
print(f"最终验证准确率: {val_acc_history[-1]:.4f}")
print(f"测试集准确率: {test_acc:.4f}")
print(f"最佳模型保存路径: vgg16_hurricane_best.pth")
print(f"指标Excel路径: {os.path.abspath(metrics_excel_path)}")
print(f"Softmax Excel路径: {os.path.abspath(softmax_excel_path)}")


# -------------------------- 可选：测试单张图像 --------------------------
def predict_single_image(img_path):
    """预测单张图像的类别"""
    model.load_state_dict(torch.load("vgg16_hurricane_best.pth", map_location=device))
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

# 示例：预测测试集中第一张图像（取消注释可运行）
# test_img_path, test_label = test_dataset.samples[0]
# predict_single_image(test_img_path)