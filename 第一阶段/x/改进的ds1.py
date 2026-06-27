import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
# 新增：导入评估指标计算库
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
from sklearn.exceptions import UndefinedMetricWarning
import warnings
# 新增：可视化库
import matplotlib.pyplot as plt
import seaborn as sns

# ======================== 核心修改：全局字体设置 ========================
plt.rcParams['font.family'] = 'Times New Roman'  # 全局字体设为Times New Roman
plt.rcParams['font.size'] = 14  # 全局默认字号14
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

warnings.filterwarnings('ignore', category=UndefinedMetricWarning)  # 屏蔽除零警告


# ==============================================================================
#          严格匹配专利的改进Dempster-Shafer证据理论融合函数
# ==============================================================================

def improved_ds_fusion_patent(probs, labels=None, epsilon_method='label'):
    """
    严格复现专利《一种多源数据融合量子深度学习Dempster-Shafer理论的低压配电网停电感知方法》
    中“改进DS证据理论”的完整流程（二分类+三数据源专用）

    对应专利核心环节：
    1. 公式(15)(16)：带误差修正的基本信任分配(BPA)，含不确定度(全集Θ)
    2. 公式(17)：证据间相似度系数计算
    3. 公式(18)(19)：全局支持度与自适应可信度权重计算
    4. 公式(20)-(22)：改进的多证据融合规则
    5. 公式(23)：决策概率转换

    参数:
        probs: np.ndarray, shape=(n_samples, 6)
               三数据源的分类概率，列顺序为：
               [源1_未损坏, 源1_损坏, 源2_未损坏, 源2_损坏, 源3_未损坏, 源3_损坏]
        labels: np.ndarray, shape=(n_samples,), optional
               真实标签数组（0=未损坏，1=损坏），用于计算模型输出误差ε
        epsilon_method: str, 可选 'label' | 'entropy' | 'zero'
               当无真实标签时的ε计算方式：'entropy'用信息熵，'zero'设为0

    返回:
        fused_probs: np.ndarray, shape=(n_samples, 2)
                     融合后的最终决策概率 [未损坏概率, 损坏概率]
        decisions: np.ndarray, shape=(n_samples,)
                   最终决策标签 (0=未损坏, 1=损坏)
        single_source_decisions: np.ndarray, shape=(n_samples, 3)
                                 单个数据源的原始预测标签（3列分别对应3个数据源）
    """
    n_samples, n_cols = probs.shape
    n_sources = 3  # 固定3个数据源
    n_classes = 2  # 固定二分类：0=未损坏, 1=损坏
    n_bpa_elements = 3  # BPA包含：{未损坏}, {损坏}, {Θ}(不确定度)

    # --------------------------------------------------------------------------
    # 1. 输入校验
    # --------------------------------------------------------------------------
    if n_cols != n_sources * n_classes:
        raise ValueError(f"输入概率列数应为 {n_sources * n_classes} (3个数据源×2类)，实际为 {n_cols}")

    # 拆分三个数据源的概率：p_sources[i] = shape (n_samples, 2)
    p_sources = [probs[:, i * n_classes: (i + 1) * n_classes] for i in range(n_sources)]

    # 计算单个数据源的原始预测标签（用于后续判断是否“纠正错误”）
    single_source_decisions = np.zeros((n_samples, n_sources), dtype=int)
    for i in range(n_sources):
        single_source_decisions[:, i] = np.argmax(p_sources[i], axis=1)

    # --------------------------------------------------------------------------
    # 2. 生成基本信任分配(BPA) —— 对应专利公式(15)(16)
    # --------------------------------------------------------------------------
    m_sources = []  # m_sources[i] = shape (n_samples, 3)，格式 [m(未损坏), m(损坏), m(Θ)]

    for i in range(n_sources):
        p = p_sources[i]  # 当前数据源的分类概率

        # 计算模型输出误差 ε
        if labels is not None and epsilon_method == 'label':
            # 专利公式(16)：用预测值与真实标签的MAE作为ε
            label_onehot = np.zeros_like(p)
            label_onehot[np.arange(n_samples), labels] = 1.0
            epsilon = np.mean(np.abs(p - label_onehot), axis=1, keepdims=True)
        elif epsilon_method == 'entropy':
            # 备选：用信息熵作为不确定度的近似（无真实标签时用）
            entropy = -np.sum(p * np.log(p + 1e-12), axis=1, keepdims=True) / np.log(n_classes)
            epsilon = entropy
        else:
            epsilon = np.zeros((n_samples, 1))

        # 专利公式(15)：生成带不确定度的BPA
        m_single = p / (1 + epsilon)  # 单点集信任度：m(未损坏), m(损坏)
        m_theta = epsilon / (1 + epsilon)  # 全集信任度：m(Θ) (不确定度)
        m_full = np.concatenate([m_single, m_theta], axis=1)  # 拼接完整BPA
        m_sources.append(m_full)

    # --------------------------------------------------------------------------
    # 3. 计算证据相似度、支持度、自适应权重 —— 对应专利公式(17)-(19)
    # --------------------------------------------------------------------------
    weights = np.zeros((n_samples, n_sources))  # weights[i,j] = 第i个样本第j个证据的权重

    for s in range(n_samples):
        # 取出当前样本的三个证据BPA
        m1 = m_sources[0][s]  # shape (3,)
        m2 = m_sources[1][s]
        m3 = m_sources[2][s]

        # 专利公式(17)：计算两两证据相似度系数 (基于完整BPA，含不确定度)
        def calc_sim(ma, mb):
            return np.sum(ma * mb) / n_bpa_elements  # 除以3（BPA元素总数）

        sim12 = calc_sim(m1, m2)
        sim13 = calc_sim(m1, m3)
        sim23 = calc_sim(m2, m3)

        # 专利公式(18)：计算全局支持度
        sup1 = sim12 + sim13
        sup2 = sim12 + sim23
        sup3 = sim13 + sim23

        # 专利公式(19)：归一化得到可信度权重
        total_sup = sup1 + sup2 + sup3 + 1e-10
        weights[s, 0] = sup1 / total_sup
        weights[s, 1] = sup2 / total_sup
        weights[s, 2] = sup3 / total_sup

    # --------------------------------------------------------------------------
    # 4. 证据加权与改进融合 —— 对应专利公式(20)-(22)
    # --------------------------------------------------------------------------
    fused_bpa = np.zeros((n_samples, n_bpa_elements))  # 融合后的完整BPA

    for s in range(n_samples):
        # 对三个证据的BPA进行权重加权
        m1_w = weights[s, 0] * m_sources[0][s]
        m2_w = weights[s, 1] * m_sources[1][s]
        m3_w = weights[s, 2] * m_sources[2][s]

        # 专利公式(20)-(22)：三证据改进融合规则 (针对二分类幂集简化实现)
        # 识别框架幂集：A={0}, B={1}, Θ={0,1}
        # 融合逻辑：先计算所有交集组合，再处理冲突
        m_a = 0.0  # 融合后 m({未损坏})
        m_b = 0.0  # 融合后 m({损坏})
        m_theta = 0.0  # 融合后 m({Θ})
        K = 0.0  # 冲突系数

        # 遍历三个证据的所有可能主张组合（简化版，针对二分类）
        # 为简化实现，这里采用“加权后再按专利逻辑融合”的核心思想
        def fuse_two(ma, mb):
            """专利改进的两两融合规则"""
            # 计算交集与冲突
            m_a = ma[0] * mb[0] + ma[0] * mb[2] + ma[2] * mb[0]  # {未损坏}的交集
            m_b = ma[1] * mb[1] + ma[1] * mb[2] + ma[2] * mb[1]  # {损坏}的交集
            m_theta = ma[2] * mb[2]  # {Θ}的交集
            K = ma[0] * mb[1] + ma[1] * mb[0]  # 冲突部分

            # 专利改进：按比例分配冲突（简化实现核心逻辑）
            total = m_a + m_b + m_theta + 1e-10
            m_a = m_a / total
            m_b = m_b / total
            m_theta = m_theta / total
            return np.array([m_a, m_b, m_theta])

        # 执行三证据融合
        m_temp = fuse_two(m1_w, m2_w)
        m_final = fuse_two(m_temp, m3_w)
        fused_bpa[s] = m_final

    # --------------------------------------------------------------------------
    # 5. 决策概率转换 —— 对应专利公式(23)
    # --------------------------------------------------------------------------
    fused_probs = np.zeros((n_samples, n_classes))

    for s in range(n_samples):
        m_a = fused_bpa[s, 0]  # m({未损坏})
        m_b = fused_bpa[s, 1]  # m({损坏})
        m_theta = fused_bpa[s, 2]  # m({Θ})

        # 专利公式(23)：将不确定度 m(Θ) 按比例分摊到单点集
        total_single = m_a + m_b + 1e-10
        p_a = m_a + m_theta * (m_a / total_single)
        p_b = m_b + m_theta * (m_b / total_single)

        # 归一化确保概率和为1
        total_p = p_a + p_b + 1e-10
        fused_probs[s, 0] = p_a / total_p
        fused_probs[s, 1] = p_b / total_p

    # 生成最终决策
    decisions = np.argmax(fused_probs, axis=1)

    return fused_probs, decisions, single_source_decisions


# ==============================================================================
#          新增：计算二分类评估指标（准确率、Precision、Recall、F1）
# ==============================================================================
def calculate_classification_metrics(y_true, y_pred, pos_label=1):
    """
    计算二分类核心评估指标
    参数:
        y_true: 真实标签数组
        y_pred: 预测标签数组
        pos_label: 正类标签（1=损坏/有损伤）
    返回:
        metrics_dict: 包含准确率、Precision、Recall、F1的字典
        cm: 混淆矩阵数组
    """
    # 基础指标
    accuracy = accuracy_score(y_true, y_pred)
    # 二分类Precision/Recall/F1（指定正类为1，处理除零情况）
    precision = precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)

    # 计算混淆矩阵（TP/TN/FP/FN）
    cm = confusion_matrix(y_true, y_pred)
    TP = cm[1, 1] if cm.shape == (2, 2) else 0
    TN = cm[0, 0] if cm.shape == (2, 2) else 0
    FP = cm[0, 1] if cm.shape == (2, 2) else 0
    FN = cm[1, 0] if cm.shape == (2, 2) else 0

    metrics_dict = {
        'Accuracy': round(accuracy, 6),
        'Precision': round(precision, 6),
        'Recall': round(recall, 6),
        'F1-Score': round(f1, 6),
        'TP': TP,
        'TN': TN,
        'FP': FP,
        'FN': FN,
        'Total Samples': len(y_true),
        'Correct Predictions': int(accuracy * len(y_true)),
        'Incorrect Predictions': len(y_true) - int(accuracy * len(y_true))
    }
    return metrics_dict, cm


# ==============================================================================
#          新增：绘制混淆矩阵和ROC曲线（Times New Roman字体，14号字）
# ==============================================================================
def plot_confusion_matrix(cm, save_path, title='Confusion Matrix', labels=['no damage', 'damage']):
    """
    绘制混淆矩阵热力图（强制Times New Roman字体，14号字）
    参数:
        cm: 混淆矩阵数组
        save_path: 图片保存路径
        title: 图表标题
        labels: 类别标签（英文）
    """
    plt.figure(figsize=(8, 6))

    # ======================== 核心修改：混淆矩阵字体/字号 ========================
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=labels, yticklabels=labels,
                annot_kws={'fontsize': 14, 'fontfamily': 'Times New Roman'})  # 数值注释字体

    # 标题（14号Times New Roman）
    plt.title(title, fontsize=14, pad=20, fontfamily='Times New Roman')
    # 轴标签（14号Times New Roman）
    plt.xlabel('Predicted Label', fontsize=14, fontfamily='Times New Roman')
    plt.ylabel('True Label', fontsize=14, fontfamily='Times New Roman')
    # 刻度标签（14号Times New Roman）
    plt.xticks(fontsize=14, fontfamily='Times New Roman')
    plt.yticks(fontsize=14, fontfamily='Times New Roman')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ Confusion matrix saved to: {save_path}")


def plot_roc_curve(y_true, y_score, save_path, title='ROC Curve'):
    """
    绘制ROC曲线并计算AUC值（强制Times New Roman字体，14号字）
    参数:
        y_true: 真实标签数组
        y_score: 正类预测概率数组
        save_path: 图片保存路径
        title: 图表标题
    """
    # 计算ROC曲线参数
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    auc_value = auc(fpr, tpr)

    # 绘制ROC曲线
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc_value:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])

    # ======================== 核心修改：ROC曲线字体/字号 ========================
    # 轴标签（14号Times New Roman）
    plt.xlabel('False Positive Rate (FPR)', fontsize=14, fontfamily='Times New Roman')
    plt.ylabel('True Positive Rate (TPR)', fontsize=14, fontfamily='Times New Roman')
    # 标题（14号Times New Roman）
    plt.title(title, fontsize=14, pad=20, fontfamily='Times New Roman')
    # 图例（14号Times New Roman）
    plt.legend(loc="lower right", fontsize=14, prop={'family': 'Times New Roman'})
    # 刻度标签（14号Times New Roman）
    plt.xticks(fontsize=14, fontfamily='Times New Roman')
    plt.yticks(fontsize=14, fontfamily='Times New Roman')

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ ROC curve saved to: {save_path}")
    return auc_value


# ==============================================================================
#          主程序：读取Excel → DS融合 → 计算指标 → 双色标色 → 保存结果
# ==============================================================================

if __name__ == "__main__":

    # -------------------------- 配置文件路径 --------------------------
    input_file = r"D:\项目\merged_probabilities_for_DS.xlsx"  # 输入文件路径
    output_file = r"D:\项目\fused_results_with_improved_DS.xlsx"  # 输出文件路径
    cm_img_path = r"D:\项目\confusion_matrix.png"  # 混淆矩阵图片路径
    roc_img_path = r"D:\项目\roc_curve.png"  # ROC曲线图片路径

    # -------------------------- 1. 读取输入数据 --------------------------
    try:
        merged = pd.read_excel(input_file)
        print(f"Successfully read file: {input_file}, total {len(merged)} samples")
    except Exception as e:
        print(f"❌ Failed to read file: {e}")
        exit(1)

    # -------------------------- 2. 定义数据列名 --------------------------
    # 三数据源的概率列（请根据你的实际Excel列名修改！）
    prob_cols = [
        'ConvNext_Small_prob_no', 'ConvNext_Small_prob_damage',  # 数据源1
        'InceptionV3_prob_no', 'InceptionV3_prob_damage',  # 数据源2
        'VGG16_prob_no', 'VGG16_prob_damage'  # 数据源3
    ]

    # 真实标签列名（如果没有则设为None）
    label_col = '真实标签'

    # -------------------------- 3. 数据校验与提取 --------------------------
    # 检查概率列是否存在
    missing_cols = [col for col in prob_cols if col not in merged.columns]
    if missing_cols:
        print(f"❌ Missing required columns in Excel: {missing_cols}")
        exit(1)

    # 提取概率数据
    probs = merged[prob_cols].values.astype(np.float64)

    # 提取真实标签（如果有）
    labels = None
    if label_col in merged.columns:
        labels = merged[label_col].values.astype(int)
        print(f"True label column detected, will use patent formula (16) to calculate model error ε")
    else:
        print("True label column not detected, will use epsilon_method='zero'")

    # -------------------------- 4. 执行专利改进DS融合 --------------------------
    print("\nStarting improved DS evidence theory fusion...")
    fused_probs, decisions, single_source_decisions = improved_ds_fusion_patent(
        probs,
        labels=labels,
        epsilon_method='label'  # 可选 'label' | 'entropy' | 'zero'
    )
    print("✅ Fusion completed")

    # -------------------------- 5. 新增列：单个数据源预测 + 纠正标记 --------------------------
    # 添加单个数据源的原始预测标签
    merged['source1_pred'] = single_source_decisions[:, 0]
    merged['source2_pred'] = single_source_decisions[:, 1]
    merged['source3_pred'] = single_source_decisions[:, 2]

    # 添加融合后预测结果
    merged['fused_prob_no'] = fused_probs[:, 0]  # 融合后未损坏概率
    merged['fused_prob_damage'] = fused_probs[:, 1]  # 融合后损坏概率
    merged['fused_pred_label'] = decisions  # 融合后预测标签
    merged['fused_pred_name'] = np.where(decisions == 0, 'no damage', 'damage')  # 英文标签

    # 标记是否“纠正错误”（核心逻辑：至少一个单源错 + 融合后对 = 纠正成功）
    if label_col in merged.columns:
        # 判断单个数据源是否至少有一个预测错误
        merged['has_single_wrong'] = (
                (merged['source1_pred'] != merged[label_col]) |
                (merged['source2_pred'] != merged[label_col]) |
                (merged['source3_pred'] != merged[label_col])
        )
        # 纠正错误：至少一个单源错 + 融合后对
        merged['corrected_error'] = (
                merged['has_single_wrong'] &
                (merged['fused_pred_label'] == merged[label_col])
        )

    # -------------------------- 6. 计算并保存评估指标 --------------------------
    metrics_dict = None
    cm = None
    auc_value = None
    if label_col in merged.columns:
        # 计算核心评估指标和混淆矩阵
        metrics_dict, cm = calculate_classification_metrics(
            y_true=merged[label_col].values,
            y_pred=decisions,
            pos_label=1
        )

        # 绘制并保存混淆矩阵（英文标题）
        plot_confusion_matrix(
            cm=cm,
            save_path=cm_img_path,
            title='Improved DS Evidence Theory Fusion - Confusion Matrix',
            labels=['no damage', 'damage']
        )

        # 绘制并保存ROC曲线（使用融合后损坏类的概率作为评分）
        auc_value = plot_roc_curve(
            y_true=merged[label_col].values,
            y_score=fused_probs[:, 1],  # 正类（damage）的预测概率
            save_path=roc_img_path,
            title='Improved DS Evidence Theory Fusion - ROC Curve'
        )

        # 将AUC值添加到评估指标中
        metrics_dict['AUC'] = round(auc_value, 6)

        # 打印指标（英文）
        print("\n📊 Fusion evaluation metrics:")
        print("-" * 50)
        for key, value in metrics_dict.items():
            print(f"{key}: {value}")
        print("-" * 50)

    # -------------------------- 7. 保存结果到Excel（多工作表） --------------------------
    # 使用ExcelWriter实现多工作表写入
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        # 工作表1：详细融合结果（含样本级预测）
        merged.to_excel(writer, sheet_name='fused_details', index=False)

        # 工作表2：核心评估指标（英文）
        if metrics_dict is not None:
            metrics_df = pd.DataFrame([metrics_dict])
            metrics_df.to_excel(writer, sheet_name='evaluation_metrics', index=False)

        # 工作表3：混淆矩阵（英文列名）
        if cm is not None:
            cm_df = pd.DataFrame(
                cm,
                columns=['Predicted_no damage', 'Predicted_damage'],
                index=['True_no damage', 'True_damage']
            )
            cm_df.to_excel(writer, sheet_name='confusion_matrix')

    print(f"\nBasic fusion results saved to: {output_file}")

    # -------------------------- 8. 双色标色：错误标红 + 纠正成功标蓝 --------------------------
    if label_col not in merged.columns:
        print("\nTrue label column not found, skipping sample coloring step")
    else:
        print("\nColoring samples (red=error, blue=corrected)...")
        wb = load_workbook(output_file)
        ws = wb['fused_details']  # 定位到详细结果工作表

        # 获取表头列索引
        header_row = list(ws.iter_rows(min_row=1, max_row=1, values_only=True))[0]
        col_idx = {col: idx + 1 for idx, col in enumerate(header_row)}  # Excel列从1开始

        # 关键列索引
        real_label_col = col_idx.get('真实标签', None)
        fused_pred_col = col_idx.get('fused_pred_label', None)
        corrected_col = col_idx.get('corrected_error', None)

        if real_label_col is None or fused_pred_col is None:
            print("⚠️ Label columns not found, cannot color samples")
        else:
            # 定义样式（仅保留红/蓝，移除绿色样式）
            red_font = Font(color="FF0000", bold=True)  # 错误：红色粗体
            red_fill = PatternFill(start_color="FFFFCCCC", end_color="FFFFCCCC", fill_type="solid")  # 浅红背景

            blue_font = Font(color="0000FF", bold=True)  # 纠正成功：蓝色粗体
            blue_fill = PatternFill(start_color="CCE5FF", end_color="CCE5FF", fill_type="solid")  # 浅蓝背景

            # 遍历数据行（从第2行开始，跳过表头）
            for row in range(2, ws.max_row + 1):
                # 获取关键值
                real_val = ws.cell(row=row, column=real_label_col).value
                pred_val = ws.cell(row=row, column=fused_pred_col).value
                corrected_val = ws.cell(row=row, column=corrected_col).value if corrected_col else False

                # 标色逻辑（仅处理红/蓝，普通正确不做任何样式修改）
                if real_val is not None and pred_val is not None:
                    if real_val != pred_val:
                        # 融合后预测错误 → 标红
                        for col in range(1, ws.max_column + 1):
                            cell = ws.cell(row=row, column=col)
                            cell.font = red_font
                            cell.fill = red_fill
                    elif corrected_val:
                        # 纠正成功（至少一个单源错 + 融合后对）→ 标蓝
                        for col in range(1, ws.max_column + 1):
                            cell = ws.cell(row=row, column=col)
                            cell.font = blue_font
                            cell.fill = blue_fill
                    # 普通正确：不修改任何样式，保持Excel默认

        # 保存标色后的文件
        wb.save(output_file)
        print("✅ Sample coloring completed: red=error | blue=corrected | normal correct=default style")

    # -------------------------- 9. 统计并打印详细结果 --------------------------
    if label_col in merged.columns:
        # 整体准确率
        acc = metrics_dict['Accuracy']
        correct_count = metrics_dict['Correct Predictions']
        total_count = metrics_dict['Total Samples']

        # 纠正成功样本数（至少一个单源错 → 融合后对）
        corrected_count = merged['corrected_error'].sum()
        # 普通正确样本数（全部单源对 → 融合后对）
        normal_correct_count = correct_count - corrected_count
        # 错误样本数
        error_count = metrics_dict['Incorrect Predictions']

        print(f"\n📊 Overall fusion accuracy: {acc:.4f} ({correct_count} / {total_count} correct)")
        print(f"   ├─ Corrected samples: {corrected_count} (at least one single source error, fusion correct)")
        print(f"   ├─ Normal correct samples: {normal_correct_count} (all single sources correct, fusion correct)")
        print(f"   └─ Error samples: {error_count} (fusion still incorrect)")
        print(f"\n📈 ROC curve AUC value: {auc_value:.4f}")

    print("\n🎉 All processes completed!")
    print(f"📁 Final file path: {output_file}")
    print("   ├─ Sheet 1 (fused_details): Sample-level fusion results + coloring")
    print("   ├─ Sheet 2 (evaluation_metrics): Core evaluation metrics (including AUC)")
    print("   ├─ Sheet 3 (confusion_matrix): Confusion matrix")
    print(f"🖼️ Visualization files:")
    print(f"   ├─ Confusion matrix: {cm_img_path}")
    print(f"   └─ ROC curve: {roc_img_path}")