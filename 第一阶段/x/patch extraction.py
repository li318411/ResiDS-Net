import json
import os
import rasterio
import numpy as np
from PIL import Image

def create_hurricane_dataset(dataset_dir, output_dir):
    # 1. 定义路径和二分类文件夹
    images_dir = os.path.join(dataset_dir, 'images')
    labels_dir = os.path.join(dataset_dir, 'labels')

    no_damage_dir = os.path.join(output_dir, '0_no_damage')  # 灾前+灾后无损伤
    damaged_dir = os.path.join(output_dir, '1_damaged')      # 灾后有损伤
    os.makedirs(no_damage_dir, exist_ok=True)
    os.makedirs(damaged_dir, exist_ok=True)

    # 2. 只处理4个飓风数据
    hurricane_keywords = ["harvey", "matthew", "florence", "michael"]

    # 3. 统计数量（新增pre的统计）
    count = {
        "no_damage_pre": 0,    # 灾前图数量
        "no_damage_post": 0,   # 灾后无损伤
        "damaged_post": 0      # 灾后有损伤
    }

    # ====================== 第一步：处理灾前图（pre） ======================
    print("===== 处理灾前（pre_disaster）飓风图像（直接归为无损伤） =====")
    for img_file in os.listdir(images_dir):
        # 筛选：灾前图 + 飓风 + tif格式
        if not (img_file.endswith('_pre_disaster.tif') and any(kw in img_file.lower() for kw in hurricane_keywords)):
            continue

        img_path = os.path.join(images_dir, img_file)
        try:
            # 读取TIFF并转换为PNG（和post逻辑一致）
            with rasterio.open(img_path) as src:
                image = src.read().transpose(1, 2, 0)
                if image.dtype != np.uint8:
                    image = ((image - image.min()) / (image.max() - image.min() + 1e-6) * 255).astype(np.uint8)
                if image.shape[-1] > 3:
                    image = image[:, :, :3]

            # 灾前图直接保存到无损伤文件夹
            save_filename = img_file.replace('.tif', '.png')
            save_path = os.path.join(no_damage_dir, save_filename)
            Image.fromarray(image).save(save_path)

            count["no_damage_pre"] += 1
            print(f"已处理: {img_file} → 0_no_damage (灾前图)")

        except Exception as e:
            print(f"错误处理 {img_file}: {str(e)}")

    # ====================== 第二步：处理灾后图（post） ======================
    print("\n===== 处理灾后（post_disaster）飓风图像 =====")
    for img_file in os.listdir(images_dir):
        # 筛选：灾后图 + 飓风 + tif格式
        if not (img_file.endswith('_post_disaster.tif') and any(kw in img_file.lower() for kw in hurricane_keywords)):
            continue

        # 匹配标注文件
        label_file = img_file.replace('.tif', '.json')
        img_path = os.path.join(images_dir, img_file)
        label_path = os.path.join(labels_dir, label_file)

        # 跳过无标注的灾后图
        if not os.path.exists(label_path):
            print(f"跳过: {img_file} - 无对应JSON标注")
            continue

        try:
            # 读取TIFF并转换为PNG
            with rasterio.open(img_path) as src:
                image = src.read().transpose(1, 2, 0)
                if image.dtype != np.uint8:
                    image = ((image - image.min()) / (image.max() - image.min() + 1e-6) * 255).astype(np.uint8)
                if image.shape[-1] > 3:
                    image = image[:, :, :3]

            # 解析标注，仅判断是否有损坏建筑
            with open(label_path, 'r', encoding='utf-8') as f:
                label_data = json.load(f)

            features = label_data.get("features", [])
            buildings = []
            if isinstance(features, dict):
                buildings = features.get("xy", [])
            elif isinstance(features, list):
                buildings = features

            # 仅判断是否有损坏（不统计各类数量）
            has_damaged = False
            for feature in buildings:
                if not isinstance(feature, dict):
                    continue
                properties = feature.get("properties", {})
                damage = properties.get("damage", properties.get("subtype", "no-damage")).lower()
                # 只要不是no-damage，就判定为有损坏
                if damage in ["minor-damage", "major-damage", "destroyed"]:
                    has_damaged = True
                    break  # 找到一个就停止遍历，提升效率

            # 无有效建筑标注则跳过
            if len(buildings) == 0:
                print(f"跳过: {img_file} - 无有效建筑标注")
                continue

            # 保存逻辑（简化输出，不打印各类数量）
            save_filename = img_file.replace('.tif', '.png')
            if has_damaged:
                save_path = os.path.join(damaged_dir, save_filename)
                count["damaged_post"] += 1
                print(f"已处理: {img_file} → 1_damaged (灾后有损伤)")
            else:
                save_path = os.path.join(no_damage_dir, save_filename)
                count["no_damage_post"] += 1
                print(f"已处理: {img_file} → 0_no_damage (灾后无损伤)")

            Image.fromarray(image).save(save_path)

        except Exception as e:
            print(f"错误处理 {img_file}: {str(e)}")

    # ====================== 最终统计（简化清晰） ======================
    print("\n===== 数据集制作完成 ======")
    print(f"📊 数据统计：")
    print(f"  - 灾前无损伤图像: {count['no_damage_pre']} 张")
    print(f"  - 灾后无损伤图像: {count['no_damage_post']} 张")
    print(f"  - 灾后有损伤图像: {count['damaged_post']} 张")
    print(f"  - 总图像数量: {count['no_damage_pre'] + count['no_damage_post'] + count['damaged_post']} 张")
    print(f"\n📁 数据集路径: {output_dir}")
    print(f"  - 无损伤（灾前+灾后）: {no_damage_dir}")
    print(f"  - 有损伤（仅灾后）: {damaged_dir}")

# 自定义路径（和你的数据一致）
dataset_dir = r"D:\BaiduNetdiskDownload\test"
output_dir = r"D:\BaiduNetdiskDownload\测试集"

# 执行代码
create_hurricane_dataset(dataset_dir, output_dir)