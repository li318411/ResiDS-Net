import pandas as pd
import numpy as np

# -------------------------- 1. 核心调整：四分类模型与文件路径（你后续只需改这里的路径） --------------------------
# 键：模型名称（自定义，便于区分）；值：四分类模型的Softmax输出Excel路径
files = {
    'ResNet50_ConvMod': r"D:\项目sci\resnet50改\adam\resnet50_convmod_4class_softmax_output.xlsx",
    'InceptionV3':      r"D:\项目sci\Inception\adam\inceptionv3_4class_softmax_output.xlsx",
    'DenseNet121':      r"D:\项目sci\Inception\adam\inceptionv3_4class_softmax_output.xlsx"
}

# -------------------------- 2. 核心调整：四分类专属配置 --------------------------
# 四分类的类别名称（需与你Excel中的概率列名完全一致！）
four_class_names = ["无损伤", "轻微损伤", "严重损伤", "完全摧毁"]
# 四分类需保留的关键列：公共列 + 4个类别概率列
required_cols = [
    '样本路径', '真实标签', '真实标签名称'  # 公共列（每个Excel都必须有这三列）
] + [f"{cls}_概率" for cls in four_class_names]  # 四分类概率列（自动生成：无损伤概率、轻微损伤概率...）

# -------------------------- 3. 读取并预处理每个四分类模型的Excel --------------------------
dfs = {}
for model_name, filepath in files.items():
    try:
        # 读取Excel文件
        df = pd.read_excel(filepath)
        print(f"✅ 成功读取 {model_name} 的文件：{filepath}")
    except FileNotFoundError:
        print(f"❌ 错误：{model_name} 的文件未找到 → {filepath}")
        continue
    except Exception as e:
        print(f"❌ 读取 {model_name} 失败：{str(e)}")
        continue

    # 检查是否缺少必要列
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"⚠️ 警告：{model_name} 缺少必要列 → {missing_cols}")
        continue

    # 只保留关键列，避免冗余数据
    df_clean = df[required_cols].copy()

    # 重命名概率列：给每个概率列加上模型前缀（避免合并时列名冲突）
    rename_mapping = {}
    for cls in four_class_names:
        original_col = f"{cls}_概率"
        new_col = f"{model_name}_prob_{cls}"  # 新列名示例：ResNet50_ConvMod_prob_无损伤
        rename_mapping[original_col] = new_col
    df_renamed = df_clean.rename(columns=rename_mapping)

    # 存储预处理后的DataFrame
    dfs[model_name] = df_renamed
    print(f"✅ {model_name} 预处理完成，保留 {len(df_renamed)} 条样本")

# -------------------------- 4. 合并所有模型的概率数据 --------------------------
if len(dfs) < 2:
    print(f"\n❌ 仅成功读取 {len(dfs)} 个模型文件，无法完成合并（至少需要2个）")
else:
    # 以第一个模型的DataFrame为基础，按「样本路径+真实标签+真实标签名称」合并其他模型
    merged_df = dfs[list(dfs.keys())[0]].copy()

    # 循环合并剩余模型
    for model_name in list(dfs.keys())[1:]:
        merged_df = merged_df.merge(
            dfs[model_name],
            on=['样本路径', '真实标签', '真实标签名称'],  # 合并键（确保样本唯一匹配）
            how='outer'  # 外连接：保留所有模型的样本，避免丢失
        )

    # -------------------------- 5. 处理缺失值（四分类专属逻辑） --------------------------
    # 四分类中性概率为 1/4 = 0.25（比二分类的0.5更合理），也可改为 np.nan 保留缺失状态
    missing_value = 0.25
    merged_df.fillna(missing_value, inplace=True)
    print(f"\n✅ 缺失值已用 {missing_value} 填充（四分类中性概率）")

    # -------------------------- 6. 验证概率和（调试用，四分类专属） --------------------------
    # 每个模型的4个概率和应接近1（ Softmax 输出特性），用于检查数据合理性
    for model_name in dfs.keys():
        prob_cols = [f"{model_name}_prob_{cls}" for cls in four_class_names]
        merged_df[f"{model_name}_sum_check"] = merged_df[prob_cols].sum(axis=1)

    # -------------------------- 7. 保存合并结果 --------------------------
    output_file = r"D:\项目\四分类_模型概率合并结果.xlsx"  # 你可修改保存路径
    merged_df.to_excel(output_file, index=False)
    print(f"\n✅ 合并完成！结果已保存到：{output_file}")
    print(f"📊 合并后总样本数：{len(merged_df)}")

    # -------------------------- 8. 预览合并结果 --------------------------
    print("\n📋 前3行数据预览：")
    # 只显示关键列（公共列 + 每个模型的1个概率列示例），避免输出过长
    preview_cols = ['样本路径', '真实标签', '真实标签名称']
    for model_name in dfs.keys():
        preview_cols.append(f"{model_name}_prob_无损伤")  # 仅预览「无损伤」概率列
        preview_cols.append(f"{model_name}_sum_check")     # 预览概率和检查列
    print(merged_df[preview_cols].head(3).to_string())

    # -------------------------- 9. 生成DS证据（四分类专属格式） --------------------------
    if not merged_df.empty:
        # 取第一行样本作为DS证据示例
        sample = merged_df.iloc[0]
        ds_evidences = {}  # DS证据格式：{模型名: [类别1概率, 类别2概率, 类别3概率, 类别4概率]}

        for model_name in dfs.keys():
            # 按固定类别顺序提取每个模型的四分类概率
            model_prob = [
                float(sample[f"{model_name}_prob_无损伤"]),
                float(sample[f"{model_name}_prob_轻微损伤"]),
                float(sample[f"{model_name}_prob_严重损伤"]),
                float(sample[f"{model_name}_prob_完全摧毁"])
            ]
            ds_evidences[model_name] = model_prob

        print(f"\n🔍 示例样本DS证据（{sample['样本路径']}）：")
        for model, prob_list in ds_evidences.items():
            print(f"  {model}: {prob_list}")  # 输出格式：模型名: [无损伤概率, 轻微损伤概率, 严重损伤概率, 完全摧毁概率]
    else:
        print("\n❌ 合并后数据为空，请检查原始文件的列名或样本匹配度")