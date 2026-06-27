import json
import os
import rasterio
import numpy as np
from PIL import Image
from shapely import wkt


def crop_buildings_from_wkt_limit(dataset_dir, output_dir, margin_pixels=30, target_size=(224, 224),
                                  max_per_class=1000):
    """
    :param max_per_class: 每个类别最多保存的图片数量
    """
    # 1. 路径定义
    images_dir = os.path.join(dataset_dir, 'images')
    labels_dir = os.path.join(dataset_dir, 'labels')

    class_dirs = {
        "no-damage": os.path.join(output_dir, '0_no_damage'),
        "minor-damage": os.path.join(output_dir, '1_minor_damage'),
        "major-damage": os.path.join(output_dir, '2_major_damage'),
        "destroyed": os.path.join(output_dir, '3_destroyed')
    }
    for d in class_dirs.values():
        os.makedirs(d, exist_ok=True)

    hurricane_keywords = ["harvey", "matthew", "florence", "michael"]
    count = {k: 0 for k in class_dirs.keys()}
    count["error"] = 0
    count["skipped_full"] = 0  # 统计因类别存满而跳过的数量

    all_img_files = [
        f for f in os.listdir(images_dir)
        if f.endswith('.tif') and any(kw in f.lower() for kw in hurricane_keywords)
    ]
    print(f"共找到 {len(all_img_files)} 张影像，开始处理（每类限制 {max_per_class} 张）...\n")

    for img_file in all_img_files:
        # 【优化】提前检查：如果所有类别都满了，直接结束程序
        if all(count[cls] >= max_per_class for cls in class_dirs.keys()):
            print("\n🎉 所有类别均已达到数量上限，提前结束处理！")
            break

        label_file = img_file.replace('.tif', '.json')
        img_path = os.path.join(images_dir, img_file)
        label_path = os.path.join(labels_dir, label_file)

        if not os.path.exists(label_path):
            continue

        try:
            # 1. 读取原图
            with rasterio.open(img_path) as src:
                image = src.read().transpose(1, 2, 0)
                img_height, img_width = image.shape[:2]

                if image.dtype != np.uint8:
                    image = ((image - image.min()) / (image.max() - image.min() + 1e-6) * 255).astype(np.uint8)
                if image.shape[-1] > 3:
                    image = image[:, :, :3]

            pil_img = Image.fromarray(image)

            # 2. 解析JSON
            with open(label_path, 'r', encoding='utf-8') as f:
                label_data = json.load(f)

            # 获取建筑列表
            features = label_data.get("features", {})
            buildings = []
            if isinstance(features, dict) and "xy" in features:
                buildings = features["xy"]
            elif isinstance(features, list):
                buildings = features

            # 3. 遍历处理
            for idx, feature in enumerate(buildings):
                if not isinstance(feature, dict):
                    continue

                # --- A. 获取标签 ---
                properties = feature.get("properties", {})
                damage = properties.get("subtype", properties.get("damage", "no-damage")).lower()
                if damage not in class_dirs:
                    damage = "no-damage"

                # --- [核心修改] 检查该类别是否已满 ---
                if count[damage] >= max_per_class:
                    count["skipped_full"] += 1
                    continue

                # --- B. 解析 WKT 坐标 ---
                wkt_str = feature.get("wkt", "")
                if not wkt_str:
                    count["error"] += 1
                    continue

                try:
                    geom = wkt.loads(wkt_str)
                    bounds = geom.bounds
                    x_min, y_min, x_max, y_max = map(int, bounds)
                except Exception as e:
                    count["error"] += 1
                    continue

                # --- C. 裁剪逻辑 ---
                x_min -= margin_pixels
                y_min -= margin_pixels
                x_max += margin_pixels
                y_max += margin_pixels

                x_min, y_min = max(0, x_min), max(0, y_min)
                x_max, y_max = min(img_width, x_max), min(img_height, y_max)

                if x_max <= x_min or y_max <= y_min:
                    count["error"] += 1
                    continue

                # --- D. 保存 ---
                try:
                    building_crop = pil_img.crop((x_min, y_min, x_max, y_max))
                    building_crop.thumbnail(target_size, Image.Resampling.LANCZOS)
                    final_img = Image.new('RGB', target_size, (0, 0, 0))
                    paste_x = (target_size[0] - building_crop.width) // 2
                    paste_y = (target_size[1] - building_crop.height) // 2
                    final_img.paste(building_crop, (paste_x, paste_y))

                    save_name = f"{img_file.replace('.tif', '')}_b_{idx}.png"
                    final_img.save(os.path.join(class_dirs[damage], save_name))
                    count[damage] += 1

                    # 可选：每存满100张打印一次进度
                    if count[damage] % 100 == 0:
                        print(f"  >> [{damage}] 已收集 {count[damage]}/{max_per_class}")

                except Exception as e:
                    count["error"] += 1
                    continue

            print(f"已处理: {img_file}")

        except Exception as e:
            print(f"错误处理 {img_file}: {str(e)}")

    # 统计
    print("\n" + "=" * 60)
    print("✅ 处理完成！")
    print(f"📊 最终统计：")
    print(f"  0. 无损伤 (no-damage):   {count['no-damage']}/{max_per_class}")
    print(f"  1. 轻微损 (minor-damage): {count['minor-damage']}/{max_per_class}")
    print(f"  2. 严重损 (major-damage): {count['major-damage']}/{max_per_class}")
    print(f"  3. 摧毁   (destroyed):    {count['destroyed']}/{max_per_class}")
    print(f"  因类别满跳过: {count['skipped_full']} 个")
    print(f"  出错/过滤: {count['error']} 个")
    print(f"📁 保存路径: {output_dir}")
    print("=" * 60)


# 运行
dataset_dir = r"D:\BaiduNetdiskDownload\hold"
output_dir = r"D:\BaiduNetdiskDownload\验证集"
crop_buildings_from_wkt_limit(dataset_dir, output_dir, max_per_class=3000)