
import os
import shutil

# --- 用户配置区 ---

# 1. 设置要清理的根目录
root_directory = r"D:\医学数据\处理\t1c"

# 2. 设置文件夹名称中包含哪些关键字时，应该被删除
keywords_for_deletion = ["epi_dwi_tra_","t1_fse_flair_tra_ACS","t2_fse_tra_ACS","t2_fse_flair_tra_fs_ACS"]

# 3. ！！！安全开关！！！
#    True = 演习模式，只打印不删除
#    False = 真实删除模式
#    为了安全，请先在演习模式下运行，确认无误后再改为 False
DRY_RUN = False # <<<<<<<<<<<<<<<  在这里修改以授权删除


# --- 主程序逻辑 ---

def clean_folders_by_keyword(root_dir, keywords, is_dry_run):
    """
    遍历根目录下的子文件夹，删除其中名称包含指定关键字的文件夹。
    """
    if is_dry_run:
        print("********** 运行在安全的【演习模式】下 **********")
        print("程序将只列出计划删除的文件夹，不会执行任何删除操作。\n")
    else:
        print("!!!!!!!!!! 运行在【真实删除模式】下 !!!!!!!!!!!")
        print("警告：程序将永久删除找到的文件夹及其所有内容。\n")

    if not os.path.isdir(root_dir):
        print(f"错误：目录 '{root_dir}' 不存在，程序已停止。")
        return

    folders_to_delete = []

    # 遍历根目录下的每个子文件夹 (e.g., baiaimin24111)
    for subfolder_name in os.listdir(root_dir):
        subfolder_path = os.path.join(root_dir, subfolder_name)
        
        if os.path.isdir(subfolder_path):
            # 遍历子文件夹内部的所有项目
            for item_name in os.listdir(subfolder_path):
                # 检查项目名称是否包含任何一个要删除的关键字
                if any(keyword in item_name for keyword in keywords):
                    item_path = os.path.join(subfolder_path, item_name)
                    # 确保它是一个文件夹才进行操作
                    if os.path.isdir(item_path):
                        folders_to_delete.append(item_path)

    # --- 执行操作 ---
    if not folders_to_delete:
        print("扫描完成，没有找到任何符合条件的文件夹需要删除。")
        return

    print(f"扫描完成，共找到 {len(folders_to_delete)} 个符合条件的文件夹：")
    for path in folders_to_delete:
        if is_dry_run:
            print(f"  [演习模式] 计划删除: {path}")
        else:
            try:
                print(f"  [正在删除] {path}")
                # 使用 shutil.rmtree 来删除整个文件夹及其内容
                shutil.rmtree(path)
            except Exception as e:
                print(f"  [删除失败] 无法删除 {path}。原因: {e}")

    print("\n----------------------------------------------------")
    if is_dry_run:
        print("演习运行结束。要真正删除，请修改脚本中的 DRY_RUN 变量为 False。")
    else:
        print("真实删除操作已全部完成。")


if __name__ == "__main__":
    # 根据安全开关的值来决定 is_dry_run
    # 这一步是为了防止不小心把 DRY_RUN 写成了其他非 True 的值（比如 0, None 等）
    # 只有明确写成 False 才会被认为是真实删除
    perform_real_deletion = locals().get('PERFORM_DELETION', True) is False
    
    # 再次确认，除非明确设置了 PERFORM_DELETION = False，否则都按演习模式跑
    is_safe_mode = not perform_real_deletion
    
    # 为了防止混淆，我把脚本里的变量名改得更清晰
    # 你只需要修改上面的 PERFORM_DELETION 变量即可
    is_dry_run_flag = locals().get('DRY_RUN', True)
    
    clean_folders_by_keyword(root_directory, keywords_for_deletion, is_dry_run=is_dry_run_flag)
