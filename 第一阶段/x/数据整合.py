import pandas as pd
import numpy as np

# ===================== 你只需要在这里修改文件路径 =====================
files = {
    'ResNet50_ConvMod': r"D:\项目\resnet50改\sgdm\hurricane_softmax_output_resnet50_convmod_sgdm.xlsx",
    'InceptionV3':    r"D:\项目\Inceptionv3结果\sgdm\hurricane_softmax_output_inceptionv3.xlsx",
    'DenseNet121':    r"D:\项目\densenet121结果\sgdm\hurricane_softmax_output_densenet121_sgdm.xlsx"
}

# 读取每个文件，只保留关键列，并为概率列添加模型前缀
dfs = {}
for model_name, filepath in files.items():
    try:
        df = pd.read_excel(filepath)
    except FileNotFoundError:
        print(f"错误：文件未找到 → {filepath}")
        continue
    except Exception as e:
        print(f"读取文件失败 {filepath}：{e}")
        continue

    # 确保需要的列都存在（二分类固定列）
    required_cols = ['样本路径', '真实标签', '真实标签名称', '无损伤概率', '有损伤概率']
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        print(f"警告：文件 {model_name} 缺少列：{missing}")
        continue

    df = df[required_cols].copy()

    # 重命名概率列，带上模型名称
    df = df.rename(columns={
        '无损伤概率': f'{model_name}_prob_no',
        '有损伤概率': f'{model_name}_prob_damage'
    })

    dfs[model_name] = df

# 检查是否成功读取了所有文件
if len(dfs) < 3:
    print(f"只成功读取了 {len(dfs)} 个文件，无法继续合并。")
else:
    # 以样本路径 + 标签信息作为合并键（outer 合并，保留所有样本）
    merged = dfs['ResNet50_ConvMod']
    for model_name in ['InceptionV3', 'DenseNet121']:
        merged = merged.merge(
            dfs[model_name],
            on=['样本路径', '真实标签', '真实标签名称'],
            how='outer'
        )

    # 处理可能的缺失值（二分类用0.5填充）
    merged.fillna(0.5, inplace=True)

    # ===================== 修正：概率和检查列（正确对应3个模型） =====================
    merged['sum_check_ResNet50_ConvMod'] = merged['ResNet50_ConvMod_prob_no'] + merged['ResNet50_ConvMod_prob_damage']
    merged['sum_check_InceptionV3'] = merged['InceptionV3_prob_no'] + merged['InceptionV3_prob_damage']
    merged['sum_check_DenseNet121'] = merged['DenseNet121_prob_no'] + merged['DenseNet121_prob_damage']

    # 保存结果
    output_file = r"D:\项目\scids两分类融合\merged_probabilities_for_DS-sgdm.xlsx"
    merged.to_excel(output_file, index=False)

    print(f"合并完成，已保存到：{output_file}")
    print(f"总样本数：{len(merged)}")

    # 显示前5行预览
    print("\n前 5 行预览：")
    print(merged.head().to_string())

    # ===================== 修正：DS证据输入（正确对应3个模型） =====================
    if not merged.empty:
        row = merged.iloc[0]
        sample_path = row['样本路径']
        evidences = {
            'ResNet50_ConvMod': [float(row['ResNet50_ConvMod_prob_no']), float(row['ResNet50_ConvMod_prob_damage'])],
            'InceptionV3': [float(row['InceptionV3_prob_no']), float(row['InceptionV3_prob_damage'])],
            'DenseNet121': [float(row['DenseNet121_prob_no']), float(row['DenseNet121_prob_damage'])]
        }

        print(f"\n示例样本证据 ({sample_path}):")
        print(evidences)
    else:
        print("合并后的 DataFrame 为空，请检查文件内容或合并键是否匹配。")