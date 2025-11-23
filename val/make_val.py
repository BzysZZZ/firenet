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
    iou_bg = TN / (TN + FP + FN) if (TN + FP + FN) > 0 else 0
    iou_fire = TP / (TP + FP + FN) if (TP + FP + FN) > 0 else 0
    mIoU = (iou_bg + iou_fire) / 2
    kappa = cohen_kappa_score(gt, pred) if len(np.unique(gt)) > 1 else np.nan

    return OA, kappa, mIoU, iou_bg, iou_fire, precision, recall, f1, cm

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

        OA, kappa, mIoU, iou_bg, iou_fire, precision, recall, f1, cm = calc_metrics(gt, pred)
        results.append([fname, OA, kappa, mIoU, iou_bg, iou_fire, precision, recall, f1])
        matched += 1

    # 转DataFrame
    df = pd.DataFrame(results, columns=[
        "Filename", "OA", "Kappa", "mIoU",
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
    pred_dir = r"F:/val/ours"
    save_path = r"C:/Users/Public/fire_eval_results.csv"

    evaluate_folders(gt_dir, pred_dir, save_path)
