import os

# ===================== 配置区域 =====================
# 标签文件夹路径（已修改）
FOLDER_PATH = r"D:\项目\sci数据集\hold\labels"
# 保留关键词（包含该词的json文件不删除）
KEY_WORD = "hurricane"
# 仅处理json文件（已修改）
FILE_FORMATS = (".json",)
# ====================================================

# 检查文件夹是否存在
if not os.path.isdir(FOLDER_PATH):
    print(f"❌ 错误：文件夹不存在 -> {FOLDER_PATH}")
else:
    # 第一步：收集并打印待删除文件
    delete_files = []
    print("=" * 60)
    print("📂 待删除文件列表（文件名不含 hurricane）")
    print("=" * 60)

    for file_name in os.listdir(FOLDER_PATH):
        file_path = os.path.join(FOLDER_PATH, file_name)
        # 跳过文件夹，只处理文件
        if not os.path.isfile(file_path):
            continue
        # 只处理json文件
        if not file_name.lower().endswith(FILE_FORMATS):
            continue
        # 筛选不含关键词的文件
        if KEY_WORD not in file_name:
            print(f"🗑️ {file_name}")
            delete_files.append(file_path)

    print("=" * 60)
    print(f"✅ 共找到 {len(delete_files)} 个待删除文件")

    # 第二步：确认是否删除
    if len(delete_files) == 0:
        print("🎉 没有需要删除的文件！")
    else:
        confirm = input("\n⚠️ 确认删除以上文件？输入 y 确认，其他键取消：")
        if confirm.lower() == "y":
            # 执行删除
            success = 0
            fail = 0
            for file_path in delete_files:
                try:
                    os.remove(file_path)
                    success += 1
                except:
                    fail += 1
            print("\n" + "=" * 60)
            print(f"✅ 删除完成！成功：{success} 个 | 失败：{fail} 个")
        else:
            print("🚫 已取消删除操作")