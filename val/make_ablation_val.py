import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torch.utils.data import DataLoader

from net.FDN2 import FDN_net
import voc12.datasetloader


EXPERIMENT_LIST = [
    (
        "fdn_full",
        {
            "use_mean_cam": True,
            "use_phy": True,
            "use_cls_loss": True,
            "use_cam_loss": True,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    ),
    (
        "fdn_no_phy",
        {
            "use_mean_cam": True,
            "use_phy": False,
            "use_cls_loss": True,
            "use_cam_loss": True,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    ),
    (
        "fdn_no_mean_cam",
        {
            "use_mean_cam": False,
            "use_phy": True,
            "use_cls_loss": True,
            "use_cam_loss": True,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    ),
    (
        "fdn_cls_only",
        {
            "use_mean_cam": True,
            "use_phy": True,
            "use_cls_loss": True,
            "use_cam_loss": False,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    ),
    (
        "fdn_cam_only",
        {
            "use_mean_cam": True,
            "use_phy": True,
            "use_cls_loss": False,
            "use_cam_loss": True,
            "use_indices": ["swir", "ndvi", "nbr", "afri"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    ),
    (
        "fdn_swir_nbr",
        {
            "use_mean_cam": True,
            "use_phy": True,
            "use_cls_loss": True,
            "use_cam_loss": True,
            "use_indices": ["swir", "nbr"],
            "cls_loss_weight": 1.0,
            "cam_loss_weight": 1.0,
        },
    ),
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


def build_models(device):
    loaded_models = []
    for experiment_name, config in EXPERIMENT_LIST:
        checkpoint_path = Path(f"E:/DWSLNet-main/sess/{experiment_name}_best_f1.pth")
        if not checkpoint_path.exists():
            print(f"Skip {experiment_name}, checkpoint not found: {checkpoint_path}")
            continue

        model = FDN_net(ablation_config=config)
        state_dict = torch.load(str(checkpoint_path), map_location="cpu")
        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        model.eval()
        loaded_models.append((experiment_name, model))

    if not loaded_models:
        raise FileNotFoundError("No ablation checkpoints were found.")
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
    evaluate_ablation_guided_cam()
