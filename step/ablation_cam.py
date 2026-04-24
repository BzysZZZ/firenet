import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader

from net.FDN2 import FDN_net
import voc12.datasetloader

DEFAULT_VIS_NAMES = [
    "loc7_000319", "loc4_000255", "loc4_000183",
    "loc4_000126", "loc21_001139", "loc1_000004"
]

VISUAL_EXPERIMENT_LIST = [
    {
        "display_name": "cls_only",
        "checkpoint_name": "fdn_cls_only",
        "fallback_checkpoints": ["fdn_step3_phy"],
        "config": {
            "use_mean_cam": True,
            "use_phy": True,
            "use_cls_loss": True,
            "use_cam_loss": False,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    },
    {
        "display_name": "full",
        "checkpoint_name": "fdn_full",
        "fallback_checkpoints": ["fdn_step4_full"],
        "config": {
            "use_mean_cam": True,
            "use_phy": True,
            "use_cls_loss": True,
            "use_cam_loss": True,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    },
    {
        "display_name": "cam_only",
        "checkpoint_name": "fdn_cam_only",
        "fallback_checkpoints": [],
        "config": {
            "use_mean_cam": True,
            "use_phy": True,
            "use_cls_loss": False,
            "use_cam_loss": True,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    },
    {
        "display_name": "no_mean_cam",
        "checkpoint_name": "fdn_no_mean_cam",
        "fallback_checkpoints": [],
        "config": {
            "use_mean_cam": False,
            "use_phy": True,
            "use_cls_loss": True,
            "use_cam_loss": True,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    },
    {
        "display_name": "no_phy",
        "checkpoint_name": "fdn_no_phy",
        "fallback_checkpoints": [],
        "config": {
            "use_mean_cam": True,
            "use_phy": False,
            "use_cls_loss": True,
            "use_cam_loss": True,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    },
    {
        "display_name": "swir_nbr",
        "checkpoint_name": "fdn_swir_nbr",
        "fallback_checkpoints": ["fdn_step5_swir_nbr"],
        "config": {
            "use_mean_cam": True,
            "use_phy": True,
            "use_cls_loss": True,
            "use_cam_loss": True,
            "use_indices": ["swir", "nbr"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    },
]


EXPERIMENT_LIST = [
    {
        "display_name": "step1_base_cam",
        "checkpoint_name": "fdn_step1_base",
        "fallback_checkpoints": [],
        "config": {
            "use_mean_cam": False,
            "use_phy": False,
            "use_cls_loss": True,
            "use_cam_loss": False,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    },
    {
        "display_name": "step2_add_mean_cam",
        "checkpoint_name": "fdn_step2_mean_cam",
        "fallback_checkpoints": [],
        "config": {
            "use_mean_cam": True,
            "use_phy": False,
            "use_cls_loss": True,
            "use_cam_loss": False,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    },
    {
        "display_name": "step3_add_phy_indices",
        "checkpoint_name": "fdn_step3_phy",
        "fallback_checkpoints": ["fdn_cls_only"],
        "config": {
            "use_mean_cam": True,
            "use_phy": True,
            "use_cls_loss": True,
            "use_cam_loss": False,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    },
    {
        "display_name": "step4_add_cam_loss",
        "checkpoint_name": "fdn_step4_full",
        "fallback_checkpoints": ["fdn_full"],
        "config": {
            "use_mean_cam": True,
            "use_phy": True,
            "use_cls_loss": True,
            "use_cam_loss": True,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    },
    {
        "display_name": "step5_core_indices",
        "checkpoint_name": "fdn_step5_swir_nbr",
        "fallback_checkpoints": ["fdn_swir_nbr"],
        "config": {
            "use_mean_cam": True,
            "use_phy": True,
            "use_cls_loss": True,
            "use_cam_loss": True,
            "use_indices": ["swir", "nbr"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    },
]


def resolve_eval_list_path():
    candidates = [
        Path("E:/DWSLNet-main/voc12/files2.txt"),
        Path("E:/DWSLNet-main/voc12/file2.txt"),
        Path("files2.txt"),
        Path("file2.txt"),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    raise FileNotFoundError("Cannot find files2.txt or file2.txt.")


def load_binary_mask(mask_path):
    image = Image.open(mask_path).convert("RGB")
    mask = np.asarray(image, dtype=np.uint8)

    # 标签图为白色背景、蓝色前景。
    # 用颜色规则提取蓝色区域，避免把白底误当成前景。
    r = mask[:, :, 0].astype(np.int16)
    g = mask[:, :, 1].astype(np.int16)
    b = mask[:, :, 2].astype(np.int16)

    blue_mask = (b > 120) & (b > r + 20) & (b > g + 20)
    return blue_mask.astype(np.uint8)


def validate_gt_mask(mask, mask_path):
    positive_pixels = int(mask.sum())
    if positive_pixels == 0:
        print(f"Warning: no blue foreground detected in label: {mask_path}")


def normalize_cam(cam):
    cam = np.asarray(cam, dtype=np.float32)
    cam_min = float(cam.min())
    cam_max = float(cam.max())
    if cam_max - cam_min < 1e-8:
        return np.zeros_like(cam, dtype=np.float32)
    return (cam - cam_min) / (cam_max - cam_min)


def multispectral_to_rgb(raw_img_tensor):
    raw_img = raw_img_tensor.detach().cpu().numpy()
    if raw_img.ndim == 4:
        raw_img = raw_img[0]

    r = raw_img[4 - 1]
    g = raw_img[3 - 1]
    b = raw_img[2 - 1]

    def norm_to_uint8(x):
        x = x.astype(np.float32)
        x = (x - x.min()) / (x.max() - x.min() + 1e-6)
        x = (x * 255).clip(0, 255)
        return x.astype(np.uint8)

    return np.stack([norm_to_uint8(r), norm_to_uint8(g), norm_to_uint8(b)], axis=-1)


def render_cam_heatmap(cam):
    cam = normalize_cam(cam)
    heatmap = np.stack(
        [
            np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0.0, 1.0),
            np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0.0, 1.0),
            np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0.0, 1.0),
        ],
        axis=-1,
    ).astype(np.float32)
    return np.clip(heatmap, 0.0, 1.0)


def cam_heatmap_uint8(cam):
    return (render_cam_heatmap(cam) * 255.0).astype(np.uint8)


def overlay_cam_on_rgb(rgb_uint8, cam, alpha=0.45):
    rgb = rgb_uint8.astype(np.float32) / 255.0
    heatmap = render_cam_heatmap(cam)
    overlay = (1.0 - alpha) * rgb + alpha * heatmap
    return np.clip(overlay * 255.0, 0, 255).astype(np.uint8)


def otsu_binarize(cam):
    cam = normalize_cam(cam)
    cam_uint8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
    hist = np.bincount(cam_uint8.ravel(), minlength=256).astype(np.float64)
    total = cam_uint8.size
    prob = hist / max(total, 1)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]
    sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega) + 1e-12)
    threshold = int(np.argmax(sigma_b))
    binary = (cam_uint8 > threshold).astype(np.uint8) * 255
    return (binary > 0).astype(np.uint8)


def calc_metrics(gt, pred):
    gt = gt.flatten().astype(np.uint8)
    pred = pred.flatten().astype(np.uint8)
    cm = confusion_matrix(gt, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total = tn + fp + fn + tp

    oa = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou_bg = tn / (tn + fp + fn) if (tn + fp + fn) > 0 else 0.0
    iou_fire = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    miou = (iou_bg + iou_fire) / 2.0
    freq_bg = (tn + fn) / total if total > 0 else 0.0
    freq_fire = (tp + fp) / total if total > 0 else 0.0
    fwiou = freq_bg * iou_bg + freq_fire * iou_fire
    kappa = cohen_kappa_score(gt, pred) if len(np.unique(gt)) > 1 else np.nan

    return {
        "OA": oa,
        "Kappa": kappa,
        "mIoU": miou,
        "FWIoU": fwiou,
        "IoU_bg": iou_bg,
        "IoU_fire": iou_fire,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }


def build_models(device, experiment_list=None):
    if experiment_list is None:
        experiment_list = EXPERIMENT_LIST
    loaded_models = []
    missing_models = []
    for experiment in experiment_list:
        experiment_name = experiment["display_name"]
        checkpoint_name = experiment["checkpoint_name"]
        fallback_checkpoints = experiment.get("fallback_checkpoints", [])
        config = experiment["config"]
        checkpoint_candidates = [checkpoint_name] + fallback_checkpoints
        checkpoint_path = None
        for candidate in checkpoint_candidates:
            candidate_path = Path(f"E:/DWSLNet-main/sess/{candidate}_best_f1.pth")
            if candidate_path.exists():
                checkpoint_path = candidate_path
                break

        if checkpoint_path is None:
            tried_paths = [f"E:/DWSLNet-main/sess/{name}_best_f1.pth" for name in checkpoint_candidates]
            missing_models.append((experiment_name, tried_paths))
            print(f"[MISSING] {experiment_name}")
            for p in tried_paths:
                print(f"  - {p}")
            continue

        print(f"[FOUND] {experiment_name}: {checkpoint_path}")
        model = FDN_net(ablation_config=config)
        state_dict = torch.load(str(checkpoint_path), map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        model.eval()
        loaded_models.append((experiment_name, model))

    if not loaded_models:
        raise FileNotFoundError("No ablation checkpoints were found.")
    print(f"Loaded {len(loaded_models)}/{len(experiment_list)} experiments.")
    if missing_models:
        print("Missing checkpoints summary:")
        for exp_name, tried_paths in missing_models:
            print(f"- {exp_name}")
            for p in tried_paths:
                print(f"  {p}")
    return loaded_models


def summarize_confusion(detail_df):
    summary_rows = []
    for experiment_name, group in detail_df.groupby("Experiment"):
        tn = int(group["TN"].sum())
        fp = int(group["FP"].sum())
        fn = int(group["FN"].sum())
        tp = int(group["TP"].sum())
        total = tn + fp + fn + tp

        oa = (tp + tn) / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        iou_bg = tn / (tn + fp + fn) if (tn + fp + fn) > 0 else 0.0
        iou_fire = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        miou = (iou_bg + iou_fire) / 2.0
        freq_bg = (tn + fn) / total if total > 0 else 0.0
        freq_fire = (tp + fp) / total if total > 0 else 0.0
        fwiou = freq_bg * iou_bg + freq_fire * iou_fire

        gt_all = []
        pred_all = []
        for _, row in group.iterrows():
            gt_all.append(np.repeat([0, 0, 1, 1], [row["TN"], row["FP"], row["FN"], row["TP"]]))
            pred_all.append(np.repeat([0, 1, 0, 1], [row["TN"], row["FP"], row["FN"], row["TP"]]))
        gt_cat = np.concatenate(gt_all) if gt_all else np.array([], dtype=np.uint8)
        pred_cat = np.concatenate(pred_all) if pred_all else np.array([], dtype=np.uint8)
        kappa = cohen_kappa_score(gt_cat, pred_cat) if gt_cat.size > 0 and len(np.unique(gt_cat)) > 1 else np.nan

        summary_rows.append(
            {
                "Experiment": experiment_name,
                "Count": len(group),
                "OA": oa,
                "Kappa": kappa,
                "mIoU": miou,
                "FWIoU": fwiou,
                "IoU_bg": iou_bg,
                "IoU_fire": iou_fire,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(by="F1", ascending=False).reset_index(drop=True)
    return summary_df


def visualize_ablation_cam_collage(
    eval_list_path=None,
    names=None,
    save_path="ablation_cam_collage.png",
    label_dir="F:/val/label",
    alpha=0.45,
    pad=4,
):
    if eval_list_path is None:
        eval_list_path = resolve_eval_list_path()
    if names is None:
        names = list(DEFAULT_VIS_NAMES)

    target_names = [str(x).strip() for x in names if str(x).strip()]
    if not target_names:
        raise ValueError("names is empty.")

    target_set = set(target_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_models = build_models(device, experiment_list=VISUAL_EXPERIMENT_LIST)

    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF(eval_list_path)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    sample_dict = {}
    with torch.no_grad():
        for pack in dataloader:
            img_path = pack["name"][0]
            img_name = voc12.datasetloader.mapper_path_to_img_dict_based(img_path)
            if img_name is None or img_name not in target_set:
                continue
            if img_name in sample_dict:
                continue
            sample_dict[img_name] = {
                "img": pack["img"].to(device),
                "raw_img": pack["raw_img"].to(device),
            }
            if len(sample_dict) >= len(target_set):
                break

    columns = [("RGB", None), ("Label", None)] + [(exp_name, model) for exp_name, model in loaded_models]
    rows_data = []

    for name in target_names:
        sample = sample_dict.get(name)
        if sample is None:
            rows_data.append((name, None, None, []))
            continue

        img = sample["img"]
        raw_img = sample["raw_img"]
        rgb = multispectral_to_rgb(raw_img)
        gt_path = Path(label_dir) / f"{name}.png"
        label_img = None
        if gt_path.exists():
            try:
                label_img = np.asarray(Image.open(gt_path).convert("RGB"), dtype=np.uint8)
            except Exception:
                label_img = None

        overlay_list = []
        for exp_name, model in loaded_models:
            outputs = model(img, raw_img)
            guided_cam = outputs[5][0, 0].detach().cpu().numpy()
            if exp_name == "no_phy":
                guided_cam = 1.0 - guided_cam
            if guided_cam.shape != rgb.shape[:2]:
                guided_cam = np.asarray(
                    Image.fromarray(guided_cam.astype(np.float32), mode="F").resize(
                        (rgb.shape[1], rgb.shape[0]),
                        resample=Image.BILINEAR,
                    ),
                    dtype=np.float32,
                )
            binary_mask = otsu_binarize(guided_cam)
            binary_img = np.stack([binary_mask * 255] * 3, axis=-1).astype(np.uint8)
            overlay_list.append((exp_name, binary_img))

        rows_data.append((name, rgb, label_img, overlay_list))

    valid_images = []
    for _, rgb, label_img, overlays in rows_data:
        if rgb is not None:
            valid_images.append(rgb)
        if label_img is not None:
            valid_images.append(label_img)
        for _, im in overlays:
            if im is not None:
                valid_images.append(im)
    if not valid_images:
        raise RuntimeError("No target samples found in eval list for visualization.")

    target_h = min(im.shape[0] for im in valid_images)
    target_w = min(im.shape[1] for im in valid_images)
    bottom_h = max(56, target_h // 5)
    rows = len(rows_data)
    cols = len(columns)
    full_w = cols * target_w + (cols - 1) * pad
    full_h = rows * target_h + (rows - 1) * pad + bottom_h

    canvas = Image.new("RGB", (full_w, full_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    try:
        number_font = ImageFont.truetype("arial.ttf", size=max(16, target_h // 10))
    except Exception:
        number_font = ImageFont.load_default()

    def make_placeholder(w, h, text="MISSING"):
        im = Image.new("RGB", (w, h), (225, 225, 225))
        d = ImageDraw.Draw(im)
        try:
            f = ImageFont.truetype("arial.ttf", size=max(14, w // 12))
        except Exception:
            f = ImageFont.load_default()
        bbox = d.textbbox((0, 0), text, font=f)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        d.text(((w - tw) // 2, (h - th) // 2), text, fill=(80, 80, 80), font=f)
        return im

    placeholder = make_placeholder(target_w, target_h)

    for r, (_, rgb, label_img, overlays) in enumerate(rows_data):
        y = r * (target_h + pad)

        panel_imgs = []
        panel_imgs.append(rgb if rgb is not None else None)
        panel_imgs.append(label_img if label_img is not None else None)
        panel_imgs.extend([im for _, im in overlays])

        while len(panel_imgs) < cols:
            panel_imgs.append(None)

        for c, im in enumerate(panel_imgs):
            x = c * (target_w + pad)
            if im is None:
                tile = placeholder
            else:
                tile = Image.fromarray(im).resize((target_w, target_h), Image.BILINEAR)
            canvas.paste(tile, (x, y))

    y_num = rows * target_h + (rows - 1) * pad + max(6, bottom_h // 4)
    for c in range(cols):
        text = f"({c + 1})"
        col_x = c * (target_w + pad) + target_w // 2
        bbox = draw.textbbox((0, 0), text, font=number_font)
        tw = bbox[2] - bbox[0]
        draw.text((col_x - tw // 2, y_num), text, fill=(0, 0, 0), font=number_font)

    save_path = Path(save_path)
    if save_path.parent:
        save_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(save_path))
    print(f"Saved collage to: {save_path}")
    missing = [name for name in target_names if name not in sample_dict]
    if missing:
        print("Missing names in eval list:", ", ".join(missing))


def evaluate_ablation_guided_cam(
    eval_list_path=None,
    label_dir="F:/val/label",
    detail_csv_path="ablation_cam_otsu_detail.csv",
    summary_csv_path="ablation_cam_otsu_summary.csv",
):
    if eval_list_path is None:
        eval_list_path = resolve_eval_list_path()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded_models = build_models(device)
    dataset = voc12.datasetloader.MultispectralClassificationDatasetMSF(eval_list_path)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    detail_rows = []

    with torch.no_grad():
        for idx, pack in enumerate(dataloader, start=1):
            img = pack["img"].to(device)
            raw_img = pack["raw_img"].to(device)
            img_path = pack["name"][0]
            img_name = voc12.datasetloader.mapper_path_to_img_dict_based(img_path)

            if img_name is None:
                print(f"Skip sample because image id cannot be mapped: {img_path}")
                continue

            gt_path = Path(label_dir) / f"{img_name}.png"
            if not gt_path.exists():
                print(f"Skip {img_name}, gt label not found: {gt_path}")
                continue

            gt_mask = load_binary_mask(str(gt_path))
            validate_gt_mask(gt_mask, gt_path)

            for experiment_name, model in loaded_models:
                outputs = model(img, raw_img)
                guided_cam = outputs[5][0, 0].detach().cpu().numpy()

                if guided_cam.shape != gt_mask.shape:
                    guided_cam = np.asarray(
                        Image.fromarray(guided_cam.astype(np.float32), mode="F").resize(
                            (gt_mask.shape[1], gt_mask.shape[0]),
                            resample=Image.BILINEAR,
                        ),
                        dtype=np.float32,
                    )

                pred_mask = otsu_binarize(guided_cam)
                metrics = calc_metrics(gt_mask, pred_mask)
                detail_rows.append(
                    {
                        "Experiment": experiment_name,
                        "Filename": img_name,
                        **metrics,
                    }
                )

            if idx % 20 == 0:
                print(f"Processed {idx}/{len(dataset)} samples")

    if not detail_rows:
        raise RuntimeError("No samples were evaluated.")

    detail_df = pd.DataFrame(detail_rows)
    summary_df = summarize_confusion(detail_df)

    detail_df.to_csv(detail_csv_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")

    print("\n=== Summary Metrics ===")
    print(summary_df.to_string(index=False))
    print(f"\nDetail CSV saved to: {detail_csv_path}")
    print(f"Summary CSV saved to: {summary_csv_path}")

    return detail_df, summary_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["eval", "visualize"], default="visualize")
    parser.add_argument("--eval-list", type=str, default=None)
    parser.add_argument("--label-dir", type=str, default="F:/val/label")
    parser.add_argument("--detail-csv", type=str, default="ablation_cam_otsu_detail.csv")
    parser.add_argument("--summary-csv", type=str, default="ablation_cam_otsu_summary.csv")
    parser.add_argument("--save-path", type=str, default="ablation_binary_collage.png")
    parser.add_argument("--alpha", type=float, default=0.45)
    parser.add_argument("--pad", type=int, default=4)
    parser.add_argument("--names", nargs="*", default=None)
    args = parser.parse_args()

    if args.mode == "eval":
        evaluate_ablation_guided_cam(
            eval_list_path=args.eval_list,
            label_dir=args.label_dir,
            detail_csv_path=args.detail_csv,
            summary_csv_path=args.summary_csv,
        )
    else:
        visualize_ablation_cam_collage(
            eval_list_path=args.eval_list,
            names=args.names if args.names else DEFAULT_VIS_NAMES,
            save_path=args.save_path,
            label_dir=args.label_dir,
            alpha=args.alpha,
            pad=args.pad,
        )
