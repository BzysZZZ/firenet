import os
import numpy as np
import rasterio
import cv2
from sklearn.metrics import confusion_matrix, cohen_kappa_score
import pandas as pd


def read_image(path):
    """读取tif或png文件并返回numpy数组"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".tif":
        with rasterio.open(path) as src:
            img = src.read(1)
    else:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img.ndim == 3:  # RGB 转灰度
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def normalize_labels(arr):
    """将标签标准化为0/1形式"""
    if np.max(arr) > 1:
        arr = (arr > 0).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)
    return arr


def calc_metrics(gt, pred):
    """计算指标"""
    gt = gt.flatten()
    pred = pred.flatten()
    cm = confusion_matrix(gt, pred, labels=[0, 1])

    TN, FP, FN, TP = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    total = TN + FP + FN + TP

    OA = (TP + TN) / total if total > 0 else 0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # IoU计算
    iou_bg = TN / (TN + FP + FN) if (TN + FP + FN) > 0 else 0
    iou_fire = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0
    mIoU = (iou_bg + iou_fire) / 2

    # FWIoU计算: 根据真实标签的频率加权
    freq_bg = (TN + FN) / total if total > 0 else 0  # 背景类频率
    freq_fire = (TP + FP) / total if total > 0 else 0  # 火灾类频率
    fwIoU = freq_bg * iou_bg + freq_fire * iou_fire

    kappa = cohen_kappa_score(gt, pred) if len(np.unique(gt)) > 1 else np.nan

    return OA, kappa, mIoU, fwIoU, iou_bg, iou_fire, precision, recall, f1, cm


def evaluate_folders(gt_dir, pred_dir, save_path=None):
    """批量评估文件夹"""
    results = []
    gt_files = [f for f in os.listdir(gt_dir) if f.lower().endswith((".tif", ".png"))]

    matched = 0
    missing = []

    for fname in gt_files:
        name, _ = os.path.splitext(fname)
        pred_path_tif = os.path.join(pred_dir, name + ".tif")
        pred_path_png = os.path.join(pred_dir, name + ".png")

        if os.path.exists(pred_path_tif):
            pred_path = pred_path_tif
        elif os.path.exists(pred_path_png):
            pred_path = pred_path_png
        else:
            missing.append(fname)
            continue

        gt_path = os.path.join(gt_dir, fname)
        gt = read_image(gt_path)
        pred = read_image(pred_path)

        if gt.shape != pred.shape:
            print(f"⚠️ Shape mismatch: {fname}, gt={gt.shape}, pred={pred.shape}")
            continue

        gt = normalize_labels(gt)
        pred = normalize_labels(pred)

        OA, kappa, mIoU, fwIoU, iou_bg, iou_fire, precision, recall, f1, cm = calc_metrics(gt, pred)
        results.append([fname, OA, kappa, mIoU, fwIoU, iou_bg, iou_fire, precision, recall, f1])
        matched += 1

    # 转DataFrame
    df = pd.DataFrame(results, columns=[
        "Filename", "OA", "Kappa", "mIoU", "FWIoU",
        "IoU_bg", "IoU_fire", "Precision", "Recall", "F1"
    ])

    # 计算平均
    mean_row = ["Average"] + df.mean(numeric_only=True).tolist()
    df.loc[len(df)] = mean_row

    print(f"\n=== Evaluation Summary ===")
    print(f"Matched pairs: {matched}")
    print(f"Missing predictions: {len(missing)}")
    if missing:
        print(f"Examples: {missing[:5]}")
    print("\nAverage metrics:")
    print(df.tail(1))

    # 保存结果
    if save_path:
        df.to_csv(save_path, index=False, encoding="utf-8-sig")
        print(f"\n✅ Results saved to: {save_path}")

    return df


if __name__ == "__main__":
    # ==== 修改这里 ====
    gt_dir = r"E:/label"
    pred_dir_DWSL = r"F:/val/DWSL"
    save_path_DWSL = r"F:/val/DWSL_result.csv"

    pred_dir_our = r"F:/val/ours_pure"
    save_path_our = r"F:/val/ours_result.csv"

    pred_dir_layer = r"F:/val/layercam"
    save_path_layer = r"F:/val/layer_result.csv"

    pred_dir_resnet = r"F:/val/resnet50"
    save_path_res = r"F:/val/res_result.csv"

    pred_dir_gradCAMpp = r"F:/val/gradpp"
    save_path_pp = r"F:/val/gradpp_result.csv"

    pred_dir_cls=r"F:/val/cls"
    save_path_cls=r"F:/val/cls_result.csv"

    pred_dir_diff=r"F:/val/diff"
    save_path_diff=r"F:/val/diff_result.csv"

    # evaluate_folders(gt_dir, pred_dir_DWSL, save_path_DWSL)
    # evaluate_folders(gt_dir, pred_dir_our, save_path_our)
    # evaluate_folders(gt_dir, pred_dir_layer, save_path_layer)
    # evaluate_folders(gt_dir, pred_dir_resnet, save_path_res)
    # evaluate_folders(gt_dir, pred_dir_gradCAMpp, save_path_pp)

    evaluate_folders(gt_dir, pred_dir_cls, save_path_cls)
    evaluate_folders(gt_dir, pred_dir_diff, save_path_diff)