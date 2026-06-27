import os
import numpy as np
import rasterio
from PIL import Image


def move_hold_pre_to_val_nodamage(hold_root_dir, target_dir):
    """
    适配XBD标准结构：从hold/images里找pre文件，处理后移到验证集无损伤文件夹
    hold_root_dir: hold根目录（D:\BaiduNetdiskDownload\hold）
    target_dir: 验证集无损伤文件夹
    """
    # 1. 自动定位hold的images子文件夹（XBD标准结构）
    hold_images_dir = os.path.join(hold_root_dir, "images")
    if not os.path.exists(hold_images_dir):
        print(f"❌ 未找到hold/images文件夹！路径：{hold_images_dir}")
        print("   请确认hold文件夹结构是：hold/images（tif） + hold/labels（json）")
        return

    # 2. 创建目标文件夹
    os.makedirs(target_dir, exist_ok=True)

    # 3. 统计变量
    processed_count = 0
    skipped_count = 0

    # 4. 先打印hold/images里的所有文件（排查）
    print(f"===== 排查hold/images内容 =====")
    all_tif_files = [f for f in os.listdir(hold_images_dir) if f.lower().endswith('.tif')]
    print(f"hold/images下共有 {len(all_tif_files)} 个TIFF文件：")
    for idx, f in enumerate(all_tif_files[:5]):  # 打印前5个，避免刷屏
        print(f"{idx + 1}. {f}")
    if len(all_tif_files) > 5:
        print(f"... 还有 {len(all_tif_files) - 5} 个文件未显示")
    print("==============================\n")

    # 5. 遍历hold/images里的所有TIFF，筛选pre文件
    print(f"开始处理hold/images里的pre图像...")
    for file_name in os.listdir(hold_images_dir):
        lower_name = file_name.lower()
        # 只筛选：pre_disaster + tif格式 + 飓风数据（可选，和之前的数据集一致）
        if not ("_pre_disaster" in lower_name and lower_name.endswith('.tif')):
            skipped_count += 1
            continue

        # 拼接完整路径
        src_file_path = os.path.join(hold_images_dir, file_name)
        try:
            # 读取并处理TIFF（解决黑边+格式转换，和之前的数据集处理逻辑一致）
            with rasterio.open(src_file_path) as src:
                img = src.read().transpose(1, 2, 0)
                # 16位转8位（和之前制作数据集的逻辑完全一致）
                if img.dtype != np.uint8:
                    img = ((img - img.min()) / (img.max() - img.min() + 1e-6) * 255).astype(np.uint8)
                # 保留3通道
                if img.shape[-1] > 3:
                    img = img[:, :, :3]
                # 裁剪黑边（和之前修复PNG的逻辑一致）
                non_black_rows = np.any(img.sum(axis=2) > 0, axis=1)
                non_black_cols = np.any(img.sum(axis=2) > 0, axis=0)
                img_clean = img[non_black_rows, :, :][:, non_black_cols, :]

            # 保存为PNG（和之前的命名规则一致）
            save_file_name = file_name.replace('.tif', '.png')
            save_path = os.path.join(target_dir, save_file_name)
            Image.fromarray(img_clean).save(save_path)

            processed_count += 1
            print(f"✅ 处理完成：{file_name} → {save_file_name} (裁剪后尺寸：{img_clean.shape[:2]})")

        except Exception as e:
            print(f"❌ 处理失败 {file_name}：{str(e)}")
            skipped_count += 1

    # 6. 输出最终统计（和之前的代码风格一致）
    print("\n===== 处理完成 =====")
    print(f"✅ 成功处理的pre图像数量：{processed_count}")
    print(f"➖ 跳过的非pre图像数量：{skipped_count}")
    print(f"📁 所有pre图像已保存到：{target_dir}")


# -------------------------- 配置路径（和你之前的路径完全一致） --------------------------
hold_root_folder = r"D:\BaiduNetdiskDownload\test"  # hold根目录
target_folder = r"D:\BaiduNetdiskDownload\test1\0_no_damaged"  # 验证集无损伤文件夹

# 执行迁移（和之前的调用逻辑一致）
move_hold_pre_to_val_nodamage(hold_root_folder, target_folder)

