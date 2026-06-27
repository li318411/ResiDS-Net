import json
import os
import rasterio
import numpy as np
from PIL import Image
from shapely import wkt


def process_single_folder(src_folder, output_folder, set_name,
                          max_per_class=None, margin_pixels=30, target_size=(224, 224)):
    """
    处理单个官方文件夹（tier1, hold 或 test）
    """
    images_dir = os.path.join(src_folder, 'images')
    labels_dir = os.path.join(src_folder, 'labels')

    # 创建输出分类文件夹
    class_dirs = {
        "no-damage": os.path.join(output_folder, '0_no_damage'),
        "minor-damage": os.path.join(output_folder, '1_minor_damage'),
        "major-damage": os.path.join(output_folder, '2_major_damage'),
        "destroyed": os.path.join(output_folder, '3_destroyed')
    }
    for d in class_dirs.values():
        os.makedirs(d, exist_ok=True)

    # 统计
    class_names = list(class_dirs.keys())
    count = {k: 0 for k in class_names}
    count["error"] = 0

    # 筛选飓风文件
    hurricane_keywords = ["harvey", "matthew", "florence", "michael"]

    if not os.path.exists(images_dir):
        print(f"[警告] 路径不存在: {images_dir}")
        return count

    all_files = [f for f in os.listdir(images_dir)
                 if f.endswith('.tif') and any(kw in f.lower() for kw in hurricane_keywords)]

    print(f"\n===== 处理 {set_name} =====")
    print(f"找到 {len(all_files)} 张飓风影像")

    for img_file in all_files:
        # 检查是否所有类别都已满
        if max_per_class is not None and all(count[cls] >= max_per_class for cls in class_names):
            print(f"  >> 所有类别已满，提前停止。")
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
                img_h, img_w = image.shape[:2]
                if image.dtype != np.uint8:
                    image = ((image - image.min()) / (image.max() - image.min() + 1e-6) * 255).astype(np.uint8)
                if image.shape[-1] > 3:
                    image = image[:, :, :3]
            pil_img = Image.fromarray(image)

            # 2. 解析 JSON
            with open(label_path, 'r', encoding='utf-8') as f:
                label_data = json.load(f)

            # 获取建筑列表
            features = label_data.get("features", {})
            buildings = []
            if isinstance(features, dict) and "xy" in features:
                buildings = features["xy"]
            elif isinstance(features, list):
                buildings = features

            # 3. 遍历裁剪
            for idx, feature in enumerate(buildings):
                if not isinstance(feature, dict):
                    continue

                # 获取标签
                props = feature.get("properties", {})
                damage = props.get("subtype", props.get("damage", "no-damage")).lower()
                if damage not in class_dirs:
                    damage = "no-damage"

                # 检查数量限制
                if max_per_class is not None and count[damage] >= max_per_class:
                    continue

                # 解析 WKT
                wkt_str = feature.get("wkt", "")
                if not wkt_str:
                    count["error"] += 1
                    continue

                try:
                    geom = wkt.loads(wkt_str)
                    x_min, y_min, x_max, y_max = map(int, geom.bounds)
                except:
                    count["error"] += 1
                    continue

                # 裁剪带背景
                x_min -= margin_pixels
                y_min -= margin_pixels
                x_max += margin_pixels
                y_max += margin_pixels
                x_min, y_min = max(0, x_min), max(0, y_min)
                x_max, y_max = min(img_w, x_max), min(img_h, y_max)

                if x_max <= x_min or y_max <= y_min:
                    count["error"] += 1
                    continue

                # 保存
                try:
                    crop = pil_img.crop((x_min, y_min, x_max, y_max))
                    crop.thumbnail(target_size, Image.Resampling.LANCZOS)
                    final_img = Image.new('RGB', target_size, (0, 0, 0))
                    px = (target_size[0] - crop.width) // 2
                    py = (target_size[1] - crop.height) // 2
                    final_img.paste(crop, (px, py))

                    save_name = f"{img_file.replace('.tif', '')}_{idx}.png"
                    final_img.save(os.path.join(class_dirs[damage], save_name))
                    count[damage] += 1
                except:
                    count["error"] += 1
                    continue

        except Exception as e:
            print(f"  错误处理 {img_file}: {e}")

    # 打印统计
    print(f"  完成 {set_name}:")
    for cls in class_names:
        print(f"    - {cls}: {count[cls]}")
    return count


# ================= 主程序入口 =================

# 1. 定义你的原始数据根目录（包含 tier1, hold, test 的那个文件夹）
root_data_dir = r"D:\BaiduNetdiskDownload"

# 2. 定义你想保存的输出根目录
final_output_dir = r"D:\BaiduNetdiskDownload\建筑损伤分类数据集2"

# 3. 定义三个官方文件夹的名字（根据你的实际文件夹名修改）
# 格式：(官方文件夹名, 输出子文件夹名, 每类最大数量)
folders_to_process = [
    ("tier1", "train", 700),  # 官方训练集 -> 我们的训练集，每类700
    ("hold", "val", 100),  # 官方验证集 -> 我们的验证集，每类100
    ("test", "test", 200)  # 官方测试集 -> 我们的测试集，每类200
]

print("开始处理，请确保路径正确...")

for src_name, dst_name, max_count in folders_to_process:
    src_path = os.path.join(root_data_dir, src_name)
    dst_path = os.path.join(final_output_dir, dst_name)

    if os.path.exists(src_path):
        process_single_folder(src_path, dst_path, dst_name, max_per_class=max_count)
    else:
        print(f"\n[跳过] 文件夹不存在: {src_path}")

print("\n" + "=" * 60)
print("✅ 全部处理结束！")
print(f"数据集保存在: {final_output_dir}")
print("=" * 60)