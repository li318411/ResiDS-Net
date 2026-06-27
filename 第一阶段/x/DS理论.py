import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill

# ────────────────────────────────────────────────
#               改进的DS融合函数（保持不变）
# ────────────────────────────────────────────────

def improved_ds_fusion(probs, labels=None, epsilon_method='zero'):
    """
    实现改进的Dempster-Shafer证据理论融合（二分类版本）
    """
    n_samples, n_cols = probs.shape
    n_sources = 3
    n_classes = 2

    if n_cols != n_sources * n_classes:
        raise ValueError("输入概率应为 (n_samples, 6)")

    p_sources = [probs[:, i*2:(i+1)*2] for i in range(n_sources)]

    m_sources = []
    for i in range(n_sources):
        p = p_sources[i]
        if labels is not None:
            label_onehot = np.zeros_like(p)
            label_onehot[np.arange(n_samples), labels] = 1.0
            epsilon = np.mean(np.abs(p - label_onehot), axis=1, keepdims=True)
        elif epsilon_method == 'entropy':
            entropy = -np.sum(p * np.log(p + 1e-12), axis=1, keepdims=True) / np.log(n_classes)
            epsilon = entropy
        else:
            epsilon = np.zeros((n_samples, 1))

        m = p / (1 + epsilon)
        m_sum = np.sum(m, axis=1, keepdims=True)
        m = m / np.maximum(m_sum, 1e-10)
        m_sources.append(m)

    fused = np.zeros((n_samples, n_classes))

    def ds_combine_two(m_a, m_b):
        K = m_a[:, 0] * m_b[:, 1] + m_a[:, 1] * m_b[:, 0]
        norm = np.maximum(1 - K, 1e-10)
        m_new = np.zeros_like(m_a)
        m_new[:, 0] = (m_a[:, 0] * m_b[:, 0]) / norm
        m_new[:, 1] = (m_a[:, 1] * m_b[:, 1]) / norm
        return m_new

    for s in range(n_samples):
        m1 = m_sources[0][s:s+1]
        m2 = m_sources[1][s:s+1]
        m3 = m_sources[2][s:s+1]

        K = n_classes
        sim12 = np.sum(m1 * m2) / K
        sim13 = np.sum(m1 * m3) / K
        sim23 = np.sum(m2 * m3) / K

        sup1 = sim12 + sim13
        sup2 = sim12 + sim23
        sup3 = sim13 + sim23

        total_sup = sup1 + sup2 + sup3 + 1e-10
        w = np.array([sup1, sup2, sup3]) / total_sup

        m1_w = w[0] * m1
        m2_w = w[1] * m2
        m3_w = w[2] * m3

        m_temp = ds_combine_two(m1_w, m2_w)
        m_fused = ds_combine_two(m_temp, m3_w)

        fused[s] = m_fused[0]

    fused_sum = np.sum(fused, axis=1, keepdims=True)
    fused = fused / np.maximum(fused_sum, 1e-10)

    decisions = np.argmax(fused, axis=1)

    return fused, decisions


# ────────────────────────────────────────────────
#                  主程序：融合 + 错误标红 + 保存
# ────────────────────────────────────────────────

if __name__ == "__main__":

    input_file = r"D:\项目\merged_probabilities_for_DS.xlsx"
    output_file = r"D:\项目\fused_results_with_improved_DS.xlsx"

    try:
        merged = pd.read_excel(input_file)
    except Exception as e:
        print(f"读取文件失败：{e}")
        exit(1)

    prob_cols = [
        'ConvNext_Small_prob_no', 'ConvNext_Small_prob_damage',
        'InceptionV3_prob_no',    'InceptionV3_prob_damage',
        'VGG16_prob_no',          'VGG16_prob_damage'
    ]

    missing = [c for c in prob_cols if c not in merged.columns]
    if missing:
        print("缺少以下列：", missing)
        exit(1)

    probs = merged[prob_cols].values.astype(np.float64)

    label_col = '真实标签'
    labels = None
    if label_col in merged.columns:
        labels = merged[label_col].values.astype(int)

    print("开始融合...")
    fused_probs, decisions = improved_ds_fusion(
        probs,
        labels=labels,
        epsilon_method='zero'  # 可改为 'entropy'
    )

    # 添加融合结果列
    merged['fused_prob_no']     = fused_probs[:, 0]
    merged['fused_prob_damage'] = fused_probs[:, 1]
    merged['fused_pred_label']  = decisions
    merged['fused_pred_name']   = np.where(decisions == 0, '无损伤', '有损伤')

    # 保存基础数据（不带格式）
    merged.to_excel(output_file, index=False)
    print(f"基础数据已保存到：{output_file}")

    # ──────────────── 使用 openpyxl 设置错误行标红 ────────────────
    if label_col not in merged.columns:
        print("没有找到 '真实标签' 列，无法标记错误样本。")
    else:
        wb = load_workbook(output_file)
        ws = wb.active

        # 找到各列的索引（从1开始计数）
        header_row = list(ws.iter_rows(min_row=1, max_row=1, values_only=True))[0]
        col_idx = {col: idx+1 for idx, col in enumerate(header_row)}

        real_label_col = col_idx.get('真实标签', None)
        pred_label_col = col_idx.get('fused_pred_label', None)

        if real_label_col is None or pred_label_col is None:
            print("未找到 '真实标签' 或 'fused_pred_label' 列，无法标记。")
        else:
            red_font = Font(color="FF0000", bold=True)          # 红色粗体
            red_fill = PatternFill(start_color="FFFFCCCC", end_color="FFFFCCCC", fill_type="solid")  # 浅红色背景

            # 从第2行开始（跳过表头）
            for row in range(2, ws.max_row + 1):
                real = ws.cell(row=row, column=real_label_col).value
                pred = ws.cell(row=row, column=pred_label_col).value

                if real is not None and pred is not None and real != pred:
                    # 该行预测错误 → 整行相关列标红（或只标关键列）
                    for col_letter in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L']:  # 根据你的列数调整
                        cell = ws[f'{col_letter}{row}']
                        cell.font = red_font
                        # 可选：加背景色
                        # cell.fill = red_fill

                    # 或者只标预测标签和真实标签两列
                    ws.cell(row=row, column=real_label_col).font = red_font
                    ws.cell(row=row, column=pred_label_col).font = red_font

        wb.save(output_file)
        print(f"已完成标红处理，最终文件保存到：{output_file}")

    # 统计准确率
    if label_col in merged.columns:
        acc = np.mean(decisions == merged[label_col].values)
        print(f"融合后准确率：{acc:.4f} ({int(acc * len(merged))} / {len(merged)} 正确)")