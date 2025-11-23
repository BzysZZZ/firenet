import os
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, cohen_kappa_score
from glob import glob
import matplotlib.pyplot as plt

gt_dir = r"E:/ttlabel/"      # ground truth (.tif)
pred_dir = r"E:/ttlabel_png"       # predictions (.png)

def load_mask(path):
    """读取 mask 为 numpy uint8，自动二值化（阈值128）"""
    img = Image.open(path).convert("L")
    arr = np.array(img)
    if arr.max() > 1:
        arr = (arr > 128).astype(np.uint8)
    else:
        arr = arr.astype(np.uint8)
    return arr

def find_pred_for_gt(gt_fname, pred_dir):
    name_base = os.path.splitext(gt_fname)[0]
    candidate = os.path.join(pred_dir, name_base + ".png")
    if os.path.exists(candidate):
        return candidate
    matches = glob(os.path.join(pred_dir, f"{name_base}*.png"))
    if matches:
        return matches[0]
    return None

def evaluate_segmentation(gt_dir, pred_dir, visualize_cm=False):
    all_gt_flat = []
    all_pred_flat = []
    missing = []

    gt_files = sorted([f for f in os.listdir(gt_dir) if f.lower().endswith(('.tif', '.tiff', '.png', '.jpg'))])
    print(f"Found {len(gt_files)} GT files in {gt_dir}")

    for fname in gt_files:
        gt_path = os.path.join(gt_dir, fname)
        pred_path = find_pred_for_gt(fname, pred_dir)
        if pred_path is None:
            missing.append(fname)
            print(f"Warning: prediction not found for {fname}")
            continue

        gt = load_mask(gt_path)
        pred = load_mask(pred_path)

        if gt.shape != pred.shape:
            pred = np.array(Image.fromarray(pred).resize(gt.shape[::-1], Image.NEAREST))
            print(f"Info: resized pred for {fname} from {pred.shape} to {gt.shape}")

        all_gt_flat.append(gt.flatten())
        all_pred_flat.append(pred.flatten())

    if len(all_gt_flat) == 0:
        print("No matched pairs found. Exiting.")
        return

    y_true = np.concatenate(all_gt_flat)
    y_pred = np.concatenate(all_pred_flat)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    total = cm.sum()
    oa = np.diag(cm).sum() / total if total > 0 else 0.0
    kappa = cohen_kappa_score(y_true, y_pred)

    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.diag(cm) / (cm.sum(axis=0) + 1e-12)
        recall = np.diag(cm) / (cm.sum(axis=1) + 1e-12)

    iou0 = cm[0,0] / (cm[0,0] + cm[0,1] + cm[1,0] + 1e-12)
    iou1 = cm[1,1] / (cm[1,1] + cm[1,0] + cm[0,1] + 1e-12)
    miou = (iou0 + iou1) / 2.0

    # 🔹 火灾专属指标
    TP_fire = cm[1,1]
    FP_fire = cm[0,1]
    FN_fire = cm[1,0]
    fire_precision = TP_fire / (TP_fire + FP_fire + 1e-12)
    fire_recall = TP_fire / (TP_fire + FN_fire + 1e-12)
    fire_f1 = 2 * fire_precision * fire_recall / (fire_precision + fire_recall + 1e-12)
    fire_iou = TP_fire / (TP_fire + FP_fire + FN_fire + 1e-12)

    print("\n=== Evaluation Results ===")
    print(f"Matched pairs: {len(all_gt_flat)}")
    print(f"Missing predictions: {len(missing)} (example: {missing[:10]})")
    print(f"OA: {oa:.4f}")
    print(f"Kappa: {kappa:.4f}")
    print(f"mIoU: {miou:.4f}\n")

    print("Per-class metrics:")
    print(f"Class 0 (background): P={precision[0]:.4f}, R={recall[0]:.4f}, IoU={iou0:.4f}")
    print(f"Class 1 (fire)      : P={precision[1]:.4f}, R={recall[1]:.4f}, IoU={iou1:.4f}")

    print("\n🔥 Fire-specific metrics:")
    print(f"Fire Precision: {fire_precision:.4f}")
    print(f"Fire Recall   : {fire_recall:.4f}")
    print(f"Fire F1      : {fire_f1:.4f}")
    print(f"Fire IoU     : {fire_iou:.4f}")

    print("\nConfusion matrix:\n", cm)

    total_pixels = y_true.size
    ratio1 = (y_true == 1).sum() / total_pixels
    ratio0 = (y_true == 0).sum() / total_pixels
    print(f"\nPixel ratio: background {ratio0:.4f}, fire {ratio1:.4f}")

    if visualize_cm:
        plt.figure(figsize=(4,4))
        plt.imshow(cm, cmap='Blues')
        plt.title("Confusion Matrix")
        plt.colorbar()
        plt.xticks([0,1], ['bg','fire'])
        plt.yticks([0,1], ['bg','fire'])
        for i in range(2):
            for j in range(2):
                plt.text(j, i, int(cm[i,j]), ha='center', va='center')
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    evaluate_segmentation(gt_dir, pred_dir, visualize_cm=True)
