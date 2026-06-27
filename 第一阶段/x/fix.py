import os
import numpy as np
import rasterio
from PIL import Image

# -------------------------- 配置你的路径 --------------------------
raw_tiff_path = r"D:\BaiduNetdiskDownload\test\images"  # 原始TIFF文件夹
bad_png_path = r"D:\BaiduNetdiskDownload\测试集"  # 有黑色的PNG文件夹
fixed_png_path = r"D:\BaiduNetdiskDownload\测试集1"  # 修复后保存路径

# 创建修复后的文件夹
for cls in ["0_no_damage", "1_damaged"]:
    os.makedirs(os.path.join(fixed_png_path, cls), exist_ok=True)

# 批量修复所有黑色PNG
for cls in ["0_no_damage", "1_damaged"]:
    # 遍历有问题的PNG文件
    for png_file in os.listdir(os.path.join(bad_png_path, cls)):
        if not png_file.endswith(".png"):
            continue

        # 找到对应的原始TIFF文件
        tiff_file = png_file.replace(".png", ".tif")
        tiff_full_path = os.path.join(raw_tiff_path, tiff_file)
        if not os.path.exists(tiff_full_path):
            print(f"跳过：{tiff_file} 不存在")
            continue

        try:
            # 1. 读取原始TIFF（避免PNG的黑色问题）
            with rasterio.open(tiff_full_path) as src:
                img = src.read().transpose(1, 2, 0)  # 转成(H,W,C)
                # 2. 16位转8位（保留影像细节）
                if img.dtype != np.uint8:
                    img = ((img - img.min()) / (img.max() - img.min() + 1e-6) * 255).astype(np.uint8)
                # 3. 只保留RGB 3通道
                if img.shape[-1] > 3:
                    img = img[:, :, :3]

                # 4. 核心：裁剪黑色无效区域（只留非全黑的行/列）
                # 找非黑行（RGB总和>0）
                non_black_rows = np.any(img.sum(axis=2) > 0, axis=1)
                # 找非黑列
                non_black_cols = np.any(img.sum(axis=2) > 0, axis=0)
                # 裁剪掉全黑区域
                img_clean = img[non_black_rows, :, :][:, non_black_cols, :]

            # 5. 保存修复后的PNG
            save_path = os.path.join(fixed_png_path, cls, png_file)
            Image.fromarray(img_clean).save(save_path)
            print(f"修复完成：{png_file} → 裁剪后尺寸：{img_clean.shape[:2]}")

        except Exception as e:
            print(f"修复失败 {png_file}：{str(e)}")

print(f"\n✅ 所有正常PNG已保存到：{fixed_png_path}")

