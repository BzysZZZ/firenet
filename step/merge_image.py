import os
import math
import argparse
import glob
import numpy as np
import torch
import rasterio
from PIL import Image, ImageDraw, ImageFont

import voc12.datasetloader


def make_rgb():
    dataset = voc12.datasetloader.MultiTemporalDataset(
        "C:/Users/dell/Desktop/files2.txt",
        mode=10
    )

    save_dir = "F:/val/visual/rgb_png"
    os.makedirs(save_dir, exist_ok=True)

    for pack in dataset:
        img_name = pack["name"]
        img_name = voc12.datasetloader.mapper_path_to_img_dict_based(img_name)
        img = pack["raw_img"]

        if torch.is_tensor(img):
            img = img.cpu().numpy()

        R = img[4 - 1]
        G = img[3 - 1]
        B = img[2 - 1]

        def norm_to_uint8(x):
            x = x.astype(np.float32)
            x = (x - x.min()) / (x.max() - x.min() + 1e-6)
            x = (x * 255).clip(0, 255)
            return x.astype(np.uint8)

        R = norm_to_uint8(R)
        G = norm_to_uint8(G)
        B = norm_to_uint8(B)

        rgb = np.stack([R, G, B], axis=-1)
        save_path = os.path.join(save_dir, f"{img_name}.png")
        Image.fromarray(rgb).save(save_path)
        print("Saved:", save_path)


# 修改日志：
# 2026-03-19
# 1. 保留旧版 concat_rows_1x5 的实现思路，并整体注释。
# 2. 旧版逻辑默认各模型目录下直接保存 {img_name}.png。
# 3. 新版逻辑保持 rgb 和 label 的读取方式不变。
# 4. 新版模型结果路径先改为按 model_name 动态拼接。
# 5. 同日进一步修正：不再假设 img_name 前缀固定为 008，
#    改为在 {infer_root}/{model_name} 下匹配所有以 _{img_name} 结尾的样本目录，
#    并读取其中的 pred_mask.png。
# 6. 后续只需要调整 model_name_list，即可适配不同模型结果目录。
#
# def concat_rows_1x5(img_name_list,
#                     rgb_dir="F:/val/visual/rgb_png",
#                     label_dir="F:/val/label",
#                     cam_dir="F:/val/visual/CAM",
#                     gradCAMpp_dir="F:/val/visual/gradCAMpp",
#                     layer_dir="F:/val/visual/layercam",
#                     DWSL_dir="F:/val/visual/DWSL",
#                     ours_dir="F:/val/visual/ours",
#                     save_path="F:/val/visual/concat/all_concat.png",
#                     placeholder_text="MISSING",
#                     pad=0):
#     cols = 7
#     dir_list = [rgb_dir, label_dir, cam_dir, gradCAMpp_dir, layer_dir, DWSL_dir, ours_dir]
#
#     all_images = []
#     widths = []
#     heights = []
#
#     for name in img_name_list:
#         row_imgs = []
#         for d in dir_list:
#             p = os.path.join(d, f"{name}.png")
#             if os.path.exists(p):
#                 try:
#                     im = Image.open(p).convert("RGB")
#                     row_imgs.append(im)
#                     widths.append(im.width)
#                     heights.append(im.height)
#                 except Exception:
#                     row_imgs.append(None)
#             else:
#                 row_imgs.append(None)
#         all_images.append(row_imgs)
#
#     if len(widths) == 0:
#         raise ValueError("没有找到任何有效图片，请检查路径和文件名")
#
#     target_w = min(widths)
#     target_h = min(heights)
#
#     def make_placeholder(w, h, text=placeholder_text):
#         im = Image.new("RGB", (w, h), (200, 200, 200))
#         draw = ImageDraw.Draw(im)
#         try:
#             font = ImageFont.truetype("arial.ttf", size=max(12, w // 15))
#         except Exception:
#             font = ImageFont.load_default()
#
#         bbox = draw.textbbox((0, 0), text, font=font)
#         tw = bbox[2] - bbox[0]
#         th = bbox[3] - bbox[1]
#         draw.text(((w - tw) / 2, (h - th) / 2), text, fill=(80, 80, 80), font=font)
#         return im
#
#     placeholder = make_placeholder(target_w, target_h)
#     rows = len(img_name_list)
#     full_w = cols * target_w + (cols - 1) * pad
#     label_h = max(60, target_h // 4)
#     full_h = rows * target_h + (rows - 1) * pad + label_h
#     big_img = Image.new("RGB", (full_w, full_h), (255, 255, 255))
#
#     for r, row in enumerate(all_images):
#         for c, im in enumerate(row):
#             if im is None:
#                 small = placeholder
#             else:
#                 small = im.resize((target_w, target_h), Image.BILINEAR)
#             x = c * (target_w + pad)
#             y = r * (target_h + pad)
#             big_img.paste(small, (x, y))
#
#     draw = ImageDraw.Draw(big_img)
#     try:
#         font = ImageFont.truetype("arial.ttf", size=max(18, target_h // 10))
#     except Exception:
#         font = ImageFont.load_default()
#
#     for c in range(7):
#         text = f"({c + 1})"
#         col_x = c * (target_w + pad) + target_w // 2
#         text_y = rows * target_h + (rows - 1) * pad + (label_h // 4)
#         bbox = draw.textbbox((0, 0), text, font=font)
#         tw = bbox[2] - bbox[0]
#         draw.text((col_x - tw // 2, text_y), text, fill=(0, 0, 0), font=font)
#
#     os.makedirs(os.path.dirname(save_path), exist_ok=True)
#     big_img.save(save_path)
#     print("Saved:", save_path)


def build_model_result_path(infer_root, model_name, img_name,
                            result_file="pred_mask.png"):
    model_dir = os.path.join(infer_root, model_name)
    if not os.path.isdir(model_dir):
        return None

    matched_dirs = []
    suffix = f"_{img_name}"

    for entry in os.listdir(model_dir):
        entry_path = os.path.join(model_dir, entry)
        if os.path.isdir(entry_path) and entry.endswith(suffix):
            matched_dirs.append(entry_path)

    if not matched_dirs:
        return None

    matched_dirs.sort()
    return os.path.join(matched_dirs[0], result_file)


def concat_rows_1x5(img_name_list,
                    rgb_dir="F:/val/visual/rgb_png",
                    label_dir="F:/val/label",
                    infer_root="E:/DWSLNet-main/voc12/infer_results",
                    model_name_list=None,
                    save_path="F:/val/visual/concat/all_concat.png",
                    placeholder_text="MISSING",
                    pad=0,
                    result_file="pred_mask.png"):
    if model_name_list is None:
        model_name_list = ["resnet50", "gradCAMpp", "layercam", "DWSL", "ours"]

    cols = 2 + len(model_name_list)
    all_images = []
    widths = []
    heights = []

    for name in img_name_list:
        row_imgs = []

        fixed_paths = [
            os.path.join(rgb_dir, f"{name}.png"),
            os.path.join(label_dir, f"{name}.png"),
        ]

        for p in fixed_paths:
            if os.path.exists(p):
                try:
                    im = Image.open(p).convert("RGB")
                    row_imgs.append(im)
                    widths.append(im.width)
                    heights.append(im.height)
                except Exception:
                    row_imgs.append(None)
            else:
                row_imgs.append(None)

        for model_name in model_name_list:
            p = build_model_result_path(
                infer_root=infer_root,
                model_name=model_name,
                img_name=name,
                result_file=result_file
            )
            if p is not None and os.path.exists(p):
                try:
                    im = Image.open(p).convert("RGB")
                    row_imgs.append(im)
                    widths.append(im.width)
                    heights.append(im.height)
                except Exception:
                    row_imgs.append(None)
            else:
                row_imgs.append(None)

        all_images.append(row_imgs)

    if len(widths) == 0:
        raise ValueError("没有找到任何有效图片，请检查路径和文件名")

    target_w = min(widths)
    target_h = min(heights)

    def make_placeholder(w, h, text=placeholder_text):
        im = Image.new("RGB", (w, h), (200, 200, 200))
        draw = ImageDraw.Draw(im)
        try:
            font = ImageFont.truetype("arial.ttf", size=max(12, w // 15))
        except Exception:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        draw.text(((w - tw) / 2, (h - th) / 2),
                  text, fill=(80, 80, 80), font=font)
        return im

    placeholder = make_placeholder(target_w, target_h)

    rows = len(img_name_list)
    full_w = cols * target_w + (cols - 1) * pad
    label_h = max(60, target_h // 4)
    full_h = rows * target_h + (rows - 1) * pad + label_h
    big_img = Image.new("RGB", (full_w, full_h), (255, 255, 255))

    for r, row in enumerate(all_images):
        for c, im in enumerate(row):
            if im is None:
                small = placeholder
            else:
                small = im.resize((target_w, target_h), Image.BILINEAR)

            x = c * (target_w + pad)
            y = r * (target_h + pad)
            big_img.paste(small, (x, y))

    draw = ImageDraw.Draw(big_img)

    try:
        font = ImageFont.truetype("arial.ttf", size=max(18, target_h // 10))
    except Exception:
        font = ImageFont.load_default()

    for c in range(cols):
        text = f"({c + 1})"
        col_x = c * (target_w + pad) + target_w // 2
        text_y = rows * target_h + (rows - 1) * pad + (label_h // 4)

        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]

        draw.text(
            (col_x - tw // 2, text_y),
            text,
            fill=(0, 0, 0),
            font=font
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    big_img.save(save_path)
    print("Saved:", save_path)


def concat_rows_5(img_name_list,
                  rgb_dir="F:/val/visual/rgb_png",
                  label_dir="F:/val/label",
                  cls_dir="F:/val/visual/cls",
                  diff_dir="F:/val/visual/diff",
                  ours_dir="F:/val/visual/ours",
                  save_path="F:/val/visual/concat/xiaorong_concat.png",
                  placeholder_text="MISSING",
                  pad=0):
    cols = 5
    dir_list = [rgb_dir, label_dir, cls_dir, diff_dir, ours_dir]

    all_images = []
    widths = []
    heights = []

    for name in img_name_list:
        row_imgs = []
        for d in dir_list:
            p = os.path.join(d, f"{name}.png")
            if os.path.exists(p):
                try:
                    im = Image.open(p).convert("RGB")
                    row_imgs.append(im)
                    widths.append(im.width)
                    heights.append(im.height)
                except Exception:
                    row_imgs.append(None)
            else:
                row_imgs.append(None)
        all_images.append(row_imgs)

    if len(widths) == 0:
        raise ValueError("没有找到任何有效图片，请检查路径和文件名")

    target_w = min(widths)
    target_h = min(heights)

    def make_placeholder(w, h, text=placeholder_text):
        im = Image.new("RGB", (w, h), (200, 200, 200))
        draw = ImageDraw.Draw(im)
        try:
            font = ImageFont.truetype("arial.ttf", size=max(12, w // 15))
        except Exception:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]

        draw.text(((w - tw) / 2, (h - th) / 2),
                  text, fill=(80, 80, 80), font=font)
        return im

    placeholder = make_placeholder(target_w, target_h)

    rows = len(img_name_list)
    full_w = cols * target_w + (cols - 1) * pad
    label_h = max(60, target_h // 4)
    full_h = rows * target_h + (rows - 1) * pad + label_h
    big_img = Image.new("RGB", (full_w, full_h), (255, 255, 255))

    for r, row in enumerate(all_images):
        for c, im in enumerate(row):
            if im is None:
                small = placeholder
            else:
                small = im.resize((target_w, target_h), Image.BILINEAR)

            x = c * (target_w + pad)
            y = r * (target_h + pad)
            big_img.paste(small, (x, y))

    draw = ImageDraw.Draw(big_img)

    try:
        font = ImageFont.truetype("arial.ttf", size=max(18, target_h // 10))
    except Exception:
        font = ImageFont.load_default()

    for c in range(cols):
        text = f"({c + 1})"
        col_x = c * (target_w + pad) + target_w // 2
        text_y = rows * target_h + (rows - 1) * pad + (label_h // 4)

        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]

        draw.text(
            (col_x - tw // 2, text_y),
            text,
            fill=(0, 0, 0),
            font=font
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    big_img.save(save_path)
    print("Saved:", save_path)


def convert_tif_folder_to_blue_png(input_folder, output_folder):
    """
    批量将 input_folder 下所有 .tif 文件
    转换为蓝色前景 + 白色背景的 PNG 格式，
    并保存到 output_folder。
    """
    os.makedirs(output_folder, exist_ok=True)
    tif_files = [f for f in os.listdir(input_folder) if f.lower().endswith(".tif")]

    for tif_name in tif_files:
        tif_path = os.path.join(input_folder, tif_name)

        with rasterio.open(tif_path) as src:
            mask = src.read(1)

        mask = (mask > 0).astype(np.uint8)

        h, w = mask.shape
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :] = [255, 255, 255]
        rgb[mask == 1] = [0, 0, 255]

        png_name = os.path.splitext(tif_name)[0] + ".png"
        png_path = os.path.join(output_folder, png_name)
        Image.fromarray(rgb).save(png_path)

        print(f"Converted: {tif_name} -> {png_name}")

    print("All tif files converted successfully!")


def load_name_list_from_txt(name_list_path):
    names = []
    with open(name_list_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            token = line.split()[0]
            token = os.path.basename(token)
            stem, ext = os.path.splitext(token)
            if ext:
                token = stem
            names.append(token)
    return names


def find_image_path_by_name(image_dir, name):
    if image_dir is None or not os.path.isdir(image_dir):
        return None

    candidates = [
        os.path.join(image_dir, f"{name}.png"),
        os.path.join(image_dir, f"{name}.jpg"),
        os.path.join(image_dir, f"{name}.jpeg"),
        os.path.join(image_dir, f"{name}.bmp"),
        os.path.join(image_dir, f"{name}.tif"),
        os.path.join(image_dir, f"{name}.tiff"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p

    wildcard = os.path.join(image_dir, f"{name}.*")
    matched = sorted(glob.glob(wildcard))
    return matched[0] if matched else None


def concat_rows_custom(img_name_list,
                       columns,
                       save_path,
                       placeholder_text="MISSING",
                       pad=4):
    if not img_name_list:
        raise ValueError("img_name_list is empty.")
    if not columns:
        raise ValueError("columns is empty.")

    cols = len(columns)
    all_images = []
    widths = []
    heights = []

    for name in img_name_list:
        row_imgs = []
        for _, image_dir in columns:
            p = find_image_path_by_name(image_dir, name)
            if p is not None and os.path.exists(p):
                try:
                    im = Image.open(p).convert("RGB")
                    row_imgs.append(im)
                    widths.append(im.width)
                    heights.append(im.height)
                except Exception:
                    row_imgs.append(None)
            else:
                row_imgs.append(None)
        all_images.append(row_imgs)

    if len(widths) == 0:
        raise ValueError("No valid image found in all columns. Please check names and directories.")

    target_w = min(widths)
    target_h = min(heights)

    def make_placeholder(w, h, text=placeholder_text):
        im = Image.new("RGB", (w, h), (200, 200, 200))
        draw = ImageDraw.Draw(im)
        try:
            font = ImageFont.truetype("arial.ttf", size=max(12, w // 15))
        except Exception:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(((w - tw) / 2, (h - th) / 2), text, fill=(80, 80, 80), font=font)
        return im

    placeholder = make_placeholder(target_w, target_h)

    rows = len(img_name_list)
    title_h = max(56, target_h // 5)
    full_w = cols * target_w + (cols - 1) * pad
    full_h = title_h + rows * target_h + (rows - 1) * pad
    big_img = Image.new("RGB", (full_w, full_h), (255, 255, 255))

    draw = ImageDraw.Draw(big_img)
    try:
        title_font = ImageFont.truetype("arial.ttf", size=max(16, target_h // 10))
    except Exception:
        title_font = ImageFont.load_default()

    for c, (col_label, _) in enumerate(columns):
        text = f"({c + 1}) {col_label}"
        col_x = c * (target_w + pad) + target_w // 2
        bbox = draw.textbbox((0, 0), text, font=title_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text((col_x - tw // 2, (title_h - th) // 2), text, fill=(0, 0, 0), font=title_font)

    for r, row in enumerate(all_images):
        for c, im in enumerate(row):
            small = placeholder if im is None else im.resize((target_w, target_h), Image.BILINEAR)
            x = c * (target_w + pad)
            y = title_h + r * (target_h + pad)
            big_img.paste(small, (x, y))

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    big_img.save(save_path)
    print("Saved:", save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Concatenate CAM/ablation results by a given filename list.")
    parser.add_argument("--name-list", type=str, default=None, help="Txt path with one filename per line.")
    parser.add_argument("--cam-dirs", nargs="+", default=None, help="Directories of ablation CAM results.")
    parser.add_argument("--cam-labels", nargs="*", default=None, help="Optional labels for CAM columns.")
    parser.add_argument("--rgb-dir", type=str, default=None, help="Optional RGB directory.")
    parser.add_argument("--label-dir", type=str, default=None, help="Optional GT label directory.")
    parser.add_argument("--save-path", type=str, default="F:/val/visual/concat/ablation_cam_concat.png")
    parser.add_argument("--pad", type=int, default=4)
    parser.add_argument("--placeholder-text", type=str, default="MISSING")
    args = parser.parse_args()

    if args.name_list and args.cam_dirs:
        names = load_name_list_from_txt(args.name_list)
        if len(names) == 0:
            raise ValueError(f"No valid names in list file: {args.name_list}")

        columns = []
        if args.rgb_dir:
            columns.append(("RGB", args.rgb_dir))
        if args.label_dir:
            columns.append(("Label", args.label_dir))

        cam_labels = args.cam_labels if args.cam_labels else []
        for i, cam_dir in enumerate(args.cam_dirs):
            if i < len(cam_labels):
                label = cam_labels[i]
            else:
                label = os.path.basename(os.path.normpath(cam_dir)) or f"cam_{i + 1}"
            columns.append((label, cam_dir))

        concat_rows_custom(
            img_name_list=names,
            columns=columns,
            save_path=args.save_path,
            placeholder_text=args.placeholder_text,
            pad=args.pad
        )
    else:
        names = [
            "loc8_000086", "loc7_000319", "loc4_000255", "loc4_000183",
            "loc4_000126", "loc21_001139", "loc1_000071", "loc1_000004"
        ]

        concat_rows_1x5(
            names,
            rgb_dir="F:/val/visual/rgb_png",
            label_dir="F:/val/label",
            infer_root="E:/DWSLNet-main/voc12/infer_results",
            model_name_list=["resnet50", "gradCAMpp", "layercam", "DWSL", "ours_pure"],
            save_path="F:/val/visual/concat/ablation.png",
            pad=4
        )
