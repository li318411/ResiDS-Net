import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models.inception import Inception_V3_Weights  # 新增：导入权重枚举类
import os
import time
import pandas as pd

# -------------------------- 1. 基础配置 --------------------------
train_dir = r"D:\项目\训练集"
val_dir = r"D:\项目\验证集"
test_dir = r"D:\项目\测试集"

batch_size = 32
epochs = 20
lr = 1e-4
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")
print(f"训练集路径: {train_dir}")
print(f"验证集路径: {val_dir}")
print(f"测试集路径: {test_dir}")

metrics_excel_path = "hurricane_training_metrics_inceptionv3.xlsx"
softmax_excel_path = "hurricane_softmax_output_inceptionv3.xlsx"
best_model_path = "inceptionv3_hurricane_best_fullfinetune.pth"

# -------------------------- 2. 数据预处理 --------------------------
transform = transforms.Compose([
    transforms.Resize((299, 299)),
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

class_names = {0: "无损伤", 1: "有损伤"}

# -------------------------- 3. 加载InceptionV3（修复核心错误） --------------------------
# ★ 关键修复：
# 1. 用weights替代pretrained（适配新版本torchvision）
# 2. 移除init_weights参数（预训练模式下自动设为False，无需手动传）
# 3. 保留aux_logits=True（辅助分类器）
model = models.inception_v3(
    weights=Inception_V3_Weights.IMAGENET1K_V1,  # 替代pretrained=True
    aux_logits=True  # 保留辅助分类器，移除init_weights参数
)

# 全量微调：不冻结任何参数
for param in model.parameters():
    param.requires_grad = True

# 修改分类头：主分类器+辅助分类器
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 2)
aux_num_ftrs = model.AuxLogits.fc.in_features
model.AuxLogits.fc = nn.Linear(aux_num_ftrs, 2)

model = model.to(device)

# -------------------------- 4. 损失函数 & 优化器 --------------------------
criterion = nn.CrossEntropyLoss()
# ★ 修改：Adam → RMSprop，学习率保持1e-4，使用RMSprop经典默认参数
optimizer = optim.RMSprop(model.parameters(), lr=lr, alpha=0.99, eps=1e-08, weight_decay=0)

# -------------------------- 5. 训练&验证循环 --------------------------
best_val_acc = 0.0
train_loss_history = []
train_acc_history = []
val_acc_history = []
epoch_time_history = []

total_train_start = time.time()
print("\n===== 开始训练（InceptionV3 全量微调） =====")

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    train_correct = 0
    train_total = 0
    epoch_start = time.time()

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs, aux_outputs = model(inputs)
        loss = criterion(outputs, labels) + 0.4 * criterion(aux_outputs, labels)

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
            if isinstance(outputs, tuple):
                outputs = outputs[0]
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
        if isinstance(outputs, tuple):
            outputs = outputs[0]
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

# -------------------------- 7. 保存指标到Excel --------------------------
print("\n===== 保存指标到Excel（summary + per_epoch） =====")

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
        epochs, batch_size, lr, "RMSprop (alpha=0.99)",
        "InceptionV3_full_finetune"
    ],
    "备注": [
        "所有epoch总耗时", "转换为分钟", "各epoch平均耗时",
        "训练过程中最佳验证集准确率", "测试集最终准确率",
        "真实有损伤+预测有损伤", "真实无损伤+预测无损伤", "真实无损伤+预测有损伤", "真实有损伤+预测无损伤",
        "Precision=TP/(TP+FP)", "Recall=TP/(TP+FN)", "F1=2*(P*R)/(P+R)",
        "训练集样本总数", "验证集样本总数", "测试集样本总数",
        "训练迭代轮数", "每个批次的样本数", "优化器学习率", "RMSprop (alpha=0.99, eps=1e-08)",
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

# -------------------------- 8. 保存Softmax输出到Excel --------------------------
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


# -------------------------- 可选：测试单张图像 --------------------------
def predict_single_image(img_path):
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()
    img = datasets.folder.default_loader(img_path)
    img = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(img)
        if isinstance(output, tuple):
            output = output[0]
        prob = torch.softmax(output, dim=1)
        pred = torch.argmax(prob, dim=1).item()
    print(f"\n单张图像预测结果:")
    print(f"图像路径: {img_path}")
    print(f"预测类别: {class_names.get(pred, str(pred))} (置信度: {prob[0][pred]:.4f})")

# 示例：
# test_img_path, _ = test_dataset.samples[0]
# predict_single_image(test_img_path)