import random

def select_label0(
    train_file="train_mul_re.txt",
    val_file="val_mul_re.txt",
    label0_file="label_0.txt",
    output_file="selected_label0.txt",
    target_num=2158
):
    # 读取 train 和 val 中已有的编号（只要 locXX_XXXXXX）
    def read_ids(file):
        ids = set()
        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2 and parts[1] == "0":
                    ids.add(parts[0])
        return ids

    existing_ids = read_ids(train_file) | read_ids(val_file)
    print(f"已有 0 标签样本数: {len(existing_ids)}")

    # 读取 label_0.txt 中的候选样本
    candidates = []
    with open(label0_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2 and parts[1] == "0":
                if parts[0] not in existing_ids:  # 排除已有的
                    candidates.append(parts[0])

    print(f"候选样本数（去重后）: {len(candidates)}")

    # 优先 loc21
    loc21_items = [x for x in candidates if x.startswith("loc21_")]
    other_items = [x for x in candidates if not x.startswith("loc21_")]

    print(f"候选 loc21 数量: {len(loc21_items)}")

    # 选择 2158 项
    selected = []
    if len(loc21_items) >= target_num:
        selected = random.sample(loc21_items, target_num)
    else:
        selected = loc21_items
        remain = target_num - len(loc21_items)
        if remain > 0:
            selected += random.sample(other_items, min(remain, len(other_items)))

    random.shuffle(selected)
    # 写入文件
    with open(output_file, "w", encoding="utf-8") as f:
        for sid in selected:
            f.write(f"{sid} 0\n")

    print(f"最终选择 {len(selected)} 项，已写入 {output_file}")

if __name__ == '__main__':
    select_label0()
