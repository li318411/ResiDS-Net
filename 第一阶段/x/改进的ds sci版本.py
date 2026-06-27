import pandas as pd
import numpy as np
import time
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
# ====================== 新增：SCI可视化所需库 ======================
from sklearn.metrics import (precision_score, f1_score, recall_score,
                             accuracy_score, confusion_matrix, roc_curve, auc)
from sklearn.exceptions import UndefinedMetricWarning
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

# ====================== 核心修改：全局学术字体设置 ======================
plt.rcParams['font.family'] = 'Times New Roman'  # 强制Times New Roman
plt.rcParams['font.size'] = 14  # 全局字号14
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)  # 屏蔽除零警告


# ==============================================================================
#          DS融合函数（保持原有逻辑不变）
# ==============================================================================

def improved_ds_fusion_patent(probs, labels=None, epsilon_method='label'):
    n_samples, n_cols = probs.shape
    n_sources = 3
    n_classes = 2
    n_bpa_elements = 3

    if n_cols != n_sources * n_classes:
        raise ValueError(f"输入概率列数应为 {n_sources * n_classes}，实际为 {n_cols}")

    p_sources = [probs[:, i * n_classes: (i + 1) * n_classes] for i in range(n_sources)]
    single_source_decisions = np.zeros((n_samples, n_sources), dtype=int)
    for i in range(n_sources):
        single_source_decisions[:, i] = np.argmax(p_sources[i], axis=1)

    m_sources = []
    for i in range(n_sources):
        p = p_sources[i]
        if labels is not None and epsilon_method == 'label':
            label_onehot = np.zeros_like(p)
            label_onehot[np.arange(n_samples), labels] = 1.0
            epsilon = np.mean(np.abs(p - label_onehot), axis=1, keepdims=True)
        elif epsilon_method == 'entropy':
            entropy = -np.sum(p * np.log(p + 1e-12), axis=1, keepdims=True) / np.log(n_classes)
            epsilon = entropy
        else:
            epsilon = np.zeros((n_samples, 1))
        m_single = p / (1 + epsilon)
        m_theta = epsilon / (1 + epsilon)
        m_full = np.concatenate([m_single, m_theta], axis=1)
        m_sources.append(m_full)

    weights = np.zeros((n_samples, n_sources))
    for s in range(n_samples):
        m1, m2, m3 = m_sources[0][s], m_sources[1][s], m_sources[2][s]

        def calc_sim(ma, mb): return np.sum(ma * mb) / n_bpa_elements

        sim12, sim13, sim23 = calc_sim(m1, m2), calc_sim(m1, m3), calc_sim(m2, m3)
        sup1, sup2, sup3 = sim12 + sim13, sim12 + sim23, sim13 + sim23
        total_sup = sup1 + sup2 + sup3 + 1e-10
        weights[s] = [sup1 / total_sup, sup2 / total_sup, sup3 / total_sup]

    fused_bpa = np.zeros((n_samples, n_bpa_elements))
    for s in range(n_samples):
        m1_w = weights[s, 0] * m_sources[0][s]
        m2_w = weights[s, 1] * m_sources[1][s]
        m3_w = weights[s, 2] * m_sources[2][s]

        def fuse_two(ma, mb):
            m_a = ma[0] * mb[0] + ma[0] * mb[2] + ma[2] * mb[0]
            m_b = ma[1] * mb[1] + ma[1] * mb[2] + ma[2] * mb[1]
            m_theta = ma[2] * mb[2]
            total = m_a + m_b + m_theta + 1e-10
            return np.array([m_a / total, m_b / total, m_theta / total])

        fused_bpa[s] = fuse_two(fuse_two(m1_w, m2_w), m3_w)

    fused_probs = np.zeros((n_samples, n_classes))
    for s in range(n_samples):
        m_a, m_b, m_theta = fused_bpa[s]
        total_single = m_a + m_b + 1e-10
        p_a = m_a + m_theta * (m_a / total_single)
        p_b = m_b + m_theta * (m_b / total_single)
        total_p = p_a + p_b + 1e-10
        fused_probs[s] = [p_a / total_p, p_b / total_p]
    decisions = np.argmax(fused_probs, axis=1)
    return fused_probs, decisions, single_source_decisions


# ==============================================================================
#          新增：SCI论文级可视化函数（混淆矩阵+ROC曲线）
# ==============================================================================

def plot_confusion_matrix(cm, save_path, title='Confusion Matrix', labels=['无损伤', '有损伤']):
    """
    绘制混淆矩阵热力图（Times New Roman字体，300 DPI）
    """
    plt.figure(figsize=(8, 6))

    # 绘制热力图
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=labels, yticklabels=labels,
                annot_kws={'fontsize': 14, 'fontfamily': 'Times New Roman'})

    # 设置标题和轴标签（强制字体）
    plt.title(title, fontsize=14, pad=20, fontfamily='Times New Roman')
    plt.xlabel('Predicted Label', fontsize=14, fontfamily='Times New Roman')
    plt.ylabel('True Label', fontsize=14, fontfamily='Times New Roman')
    plt.xticks(fontsize=14, fontfamily='Times New Roman')
    plt.yticks(fontsize=14, fontfamily='Times New Roman')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 混淆矩阵已保存至：{save_path}")


def plot_roc_curve(y_true, y_score, save_path, title='ROC Curve'):
    """
    绘制ROC曲线并计算AUC值（Times New Roman字体，300 DPI）
    """
    # 计算ROC参数
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    auc_value = auc(fpr, tpr)

    # 绘制曲线
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc_value:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])

    # 设置字体
    plt.xlabel('False Positive Rate (FPR)', fontsize=14, fontfamily='Times New Roman')
    plt.ylabel('True Positive Rate (TPR)', fontsize=14, fontfamily='Times New Roman')
    plt.title(title, fontsize=14, pad=20, fontfamily='Times New Roman')
    plt.legend(loc="lower right", fontsize=14, prop={'family': 'Times New Roman'})
    plt.xticks(fontsize=14, fontfamily='Times New Roman')
    plt.yticks(fontsize=14, fontfamily='Times New Roman')

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ ROC曲线已保存至：{save_path}")
    return auc_value


# ==============================================================================
#          主程序
# ==============================================================================

if __name__ == "__main__":
    # ====================== 配置路径（请根据实际情况修改） ======================
    input_file = r"D:\项目\scids两分类融合\merged_probabilities_for_DS-sgdm.xlsx"
    output_file = r"D:\项目\scids两分类融合\fused_results_with_improved_DS-sgdm.xlsx"
    cm_img_path = r"D:\项目\scids两分类融合\confusion_matrix-sgdm.png"  # 新增：混淆矩阵保存路径
    roc_img_path = r"D:\项目\scids两分类融合\roc_curve-sgdm.png"  # 新增：ROC曲线保存路径

    # 1. 读取数据
    try:
        merged = pd.read_excel(input_file)
        print(f"成功读取文件：{input_file}，共 {len(merged)} 个样本")
    except Exception as e:
        print(f"❌ 读取文件失败：{e}")
        exit(1)

    # 2. 定义列名
    prob_cols = [
        'ResNet50_ConvMod_prob_no', 'ResNet50_ConvMod_prob_damage',
        'InceptionV3_prob_no', 'InceptionV3_prob_damage',
        'DenseNet121_prob_no', 'DenseNet121_prob_damage'
    ]
    label_col = '真实标签'

    # 3. 数据提取
    missing_cols = [col for col in prob_cols if col not in merged.columns]
    if missing_cols:
        print(f"❌ Excel中缺少以下必要列：{missing_cols}")
        exit(1)
    probs = merged[prob_cols].values.astype(np.float64)
    labels = merged[label_col].values.astype(int) if label_col in merged.columns else None

    # 4. 执行DS融合（并计时）
    print("\n开始执行专利改进DS证据理论融合...")
    start_time = time.time()

    fused_probs, decisions, single_source_decisions = improved_ds_fusion_patent(
        probs, labels=labels, epsilon_method='label'
    )

    end_time = time.time()
    fusion_time = end_time - start_time
    print(f"✅ 融合完成，耗时：{fusion_time:.4f} 秒")

    # 5. 保存预测结果到DataFrame
    merged['ResNet50_pred'] = single_source_decisions[:, 0]
    merged['InceptionV3_pred'] = single_source_decisions[:, 1]
    merged['DenseNet121_pred'] = single_source_decisions[:, 2]
    merged['fused_prob_no'] = fused_probs[:, 0]
    merged['fused_prob_damage'] = fused_probs[:, 1]
    merged['fused_pred_label'] = decisions
    merged['fused_pred_name'] = np.where(decisions == 0, '无损伤', '有损伤')

    # 初始化变量
    metrics_dict = {}
    cm = None
    auc_value = None

    if labels is not None:
        merged['has_single_wrong'] = (
                (merged['ResNet50_pred'] != labels) |
                (merged['InceptionV3_pred'] != labels) |
                (merged['DenseNet121_pred'] != labels)
        )
        merged['corrected_error'] = (
                merged['has_single_wrong'] & (merged['fused_pred_label'] == labels)
        )

        # ====================== 新增：计算完整SCI指标 ======================
        acc = accuracy_score(labels, decisions)
        precision = precision_score(labels, decisions, pos_label=1, zero_division=0)
        recall = recall_score(labels, decisions, pos_label=1, zero_division=0)  # 新增：Recall
        f1 = f1_score(labels, decisions, pos_label=1, zero_division=0)
        cm = confusion_matrix(labels, decisions)  # 新增：混淆矩阵

        # 新增：绘制可视化图
        print("\n开始生成SCI可视化图表...")
        plot_confusion_matrix(
            cm=cm,
            save_path=cm_img_path,
            title='Improved DS Evidence Theory - Confusion Matrix',
            labels=['No Damage', 'Damage']
        )
        auc_value = plot_roc_curve(
            y_true=labels,
            y_score=fused_probs[:, 1],  # 使用“有损伤”类的概率
            save_path=roc_img_path,
            title='Improved DS Evidence Theory - ROC Curve'
        )

        # 构建完整指标字典（含AUC和Recall）
        metrics_dict = {
            '指标名称': ['准确率 (Accuracy)', '精确率 (Precision)', '召回率 (Recall)',
                         'F1分数 (F1-Score)', 'AUC值', '融合耗时 (秒)'],
            '数值': [acc, precision, recall, f1, auc_value, fusion_time]
        }

        # 控制台打印（含新增指标）
        print("\n" + "=" * 50)
        print("📊 DS融合模型完整性能指标（SCI版）")
        print("=" * 50)
        print(f"准确率 (Accuracy):  {acc:.4f}")
        print(f"精确率 (Precision): {precision:.4f}")
        print(f"召回率 (Recall):    {recall:.4f}")
        print(f"F1分数 (F1-Score):  {f1:.4f}")
        print(f"AUC值:             {auc_value:.4f}")
        print(f"融合耗时:           {fusion_time:.4f} 秒")
        print("=" * 50)

    # ==========================================================================
    # 6. 保存Excel（包含三个Sheet：详细数据 + 指标汇总 + 混淆矩阵）
    # ==========================================================================
    print(f"\n正在保存结果到：{output_file} ...")

    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # Sheet 1: 详细预测数据
        merged.to_excel(writer, index=False, sheet_name='详细预测结果')

        # Sheet 2: 指标汇总
        if metrics_dict:
            metrics_df = pd.DataFrame(metrics_dict)
            metrics_df.to_excel(writer, index=False, sheet_name='指标汇总')

        # Sheet 3: 混淆矩阵（新增）
        if cm is not None:
            cm_df = pd.DataFrame(
                cm,
                columns=['预测_无损伤', '预测_有损伤'],
                index=['真实_无损伤', '真实_有损伤']
            )
            cm_df.to_excel(writer, sheet_name='混淆矩阵')

    # ==========================================================================
    # 7. 双色标色（保持原有逻辑）
    # ==========================================================================
    if labels is not None:
        print("正在对样本进行双色标色处理...")
        wb = load_workbook(output_file)
        ws = wb['详细预测结果']

        header_row = list(ws.iter_rows(min_row=1, max_row=1, values_only=True))[0]
        col_idx = {col: idx + 1 for idx, col in enumerate(header_row)}

        real_label_col = col_idx.get('真实标签')
        fused_pred_col = col_idx.get('fused_pred_label')
        corrected_col = col_idx.get('corrected_error')

        if real_label_col and fused_pred_col:
            red_font = Font(color="FF0000", bold=True)
            red_fill = PatternFill(start_color="FFFFCCCC", end_color="FFFFCCCC", fill_type="solid")
            blue_font = Font(color="0000FF", bold=True)
            blue_fill = PatternFill(start_color="CCE5FF", end_color="CCE5FF", fill_type="solid")

            for row in range(2, ws.max_row + 1):
                real_val = ws.cell(row=row, column=real_label_col).value
                pred_val = ws.cell(row=row, column=fused_pred_col).value
                corrected_val = ws.cell(row=row, column=corrected_col).value if corrected_col else False

                if real_val is not None and pred_val is not None:
                    if real_val != pred_val:
                        for col in range(1, ws.max_column + 1):
                            cell = ws.cell(row=row, column=col)
                            cell.font = red_font
                            cell.fill = red_fill
                    elif corrected_val:
                        for col in range(1, ws.max_column + 1):
                            cell = ws.cell(row=row, column=col)
                            cell.font = blue_font
                            cell.fill = blue_fill

        wb.save(output_file)
        print("✅ 双色标色完成")

    print("\n🎉 所有处理完成！")
    print(f"📁 Excel结果文件：{output_file}")
    if labels is not None:
        print(f"🖼️  可视化图表：")
        print(f"   - 混淆矩阵：{cm_img_path}")
        print(f"   - ROC曲线： {roc_img_path}")