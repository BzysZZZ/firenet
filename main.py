import os
import shutil

if __name__ == '__main__':
    # === 配置路径 ===
    source_dir = r"F:\DWSLNet-main\result\crf\resnet"
    target_dir = r"F:\val\resnet50"
    current_dir = r"F:\val\ours"

    # === 创建目标文件夹（如不存在） ===
    os.makedirs(target_dir, exist_ok=True)

    # === 遍历当前文件夹下所有 PNG 文件 ===
    for filename in os.listdir(current_dir):
        if filename.lower().endswith(".png"):
            name, ext = os.path.splitext(filename)
            src_name = f"{name}_resnet{ext}"  # 在源文件夹中查找带_resnet的文件

            src_path = os.path.join(source_dir, src_name)
            dst_path = os.path.join(target_dir, filename)  # 复制过去后文件名不变

            if os.path.exists(src_path):
                shutil.copy(src_path, dst_path)
                print(f"✅ 复制成功: {src_path} → {dst_path}")
            else:
                print(f"⚠️ 未找到源文件: {src_path}")

    print("\n所有文件处理完成！")
