import argparse
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision.models import ResNet50_Weights, resnet50

from voc12.datasetloader import MultispectralClassificationDatasetMSF, mapper_path_to_img_dict_based


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gap2d(x):
    return F.adaptive_avg_pool2d(x, 1)


def adapt_first_conv(conv, in_channels):
    if conv.in_channels == in_channels:
        return conv

    new_conv = nn.Conv2d(
        in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=False,
    )

    with torch.no_grad():
        if in_channels < conv.in_channels:
            weight = conv.weight[:, :in_channels].clone()
            scale = conv.in_channels / float(in_channels)
            new_conv.weight.copy_(weight * scale)
        else:
            new_conv.weight[:, :conv.in_channels].copy_(conv.weight)
            extra = in_channels - conv.in_channels
            mean_weight = conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight[:, conv.in_channels:].copy_(mean_weight.repeat(1, extra, 1, 1))
    return new_conv


class ResNet50FeatureExtractor(nn.Module):
    def __init__(self, in_channels=10, pretrained=True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        backbone.conv1 = adapt_first_conv(backbone.conv1, in_channels)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return {"layer1": f1, "layer2": f2, "layer3": f3, "layer4": f4}


class CAMClassifierBase(nn.Module):
    def __init__(self, in_channels=10, pretrained=True):
        super().__init__()
        self.backbone = ResNet50FeatureExtractor(in_channels=in_channels, pretrained=pretrained)
        self.classifier = nn.Conv2d(2048, 1, kernel_size=1, bias=False)

    def forward(self, x):
        features = self.backbone(x)
        feat4 = features["layer4"]
        logits_map = self.classifier(gap2d(feat4))
        logits = logits_map.view(logits_map.size(0), -1)
        return logits, features

    def compute_plain_cam(self, features, size):
        feat4 = features["layer4"]
        cam = F.conv2d(feat4, self.classifier.weight)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)
        return normalize_cam_tensor(cam)


class GradCAMResNet50(CAMClassifierBase):
    def generate_cam(self, x):
        self.zero_grad(set_to_none=True)
        logits, features = self.forward(x)
        feat4 = features["layer4"]
        feat4.retain_grad()

        score = logits[:, 0].sum()
        score.backward(retain_graph=True)

        grads = feat4.grad
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * feat4).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return normalize_cam_tensor(cam), logits.detach()


class GradCAMPlusPlusResNet50(CAMClassifierBase):
    def generate_cam(self, x):
        self.zero_grad(set_to_none=True)
        logits, features = self.forward(x)
        feat4 = features["layer4"]
        feat4.retain_grad()

        score = logits[:, 0].sum()
        score.backward(retain_graph=True)

        grads = feat4.grad
        score_factor = torch.exp(logits[:, 0]).view(-1, 1, 1, 1)
        grad_2 = grads.pow(2)
        grad_3 = grads.pow(3)

        denom = 2.0 * grad_2 + (feat4 * grad_3).sum(dim=(2, 3), keepdim=True)
        alpha = grad_2 / (denom + 1e-8)
        positive_grad = F.relu(score_factor * grads)
        weights = (alpha * positive_grad).sum(dim=(2, 3), keepdim=True)

        cam = F.relu((weights * feat4).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return normalize_cam_tensor(cam), logits.detach()


class LayerCAMResNet50(CAMClassifierBase):
    def generate_cam(self, x):
        self.zero_grad(set_to_none=True)
        logits, features = self.forward(x)

        target_layers = [features["layer2"], features["layer3"], features["layer4"]]
        for feat in target_layers:
            feat.retain_grad()

        score = logits[:, 0].sum()
        score.backward(retain_graph=True)

        cam_list = []
        for feat in target_layers:
            grad = feat.grad
            cam = F.relu(grad) * feat
            cam = cam.sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
            cam_list.append(normalize_cam_tensor(cam))

        cam = torch.stack(cam_list, dim=0).mean(dim=0)
        return normalize_cam_tensor(cam), logits.detach()


class IRNetResNet50(CAMClassifierBase):
    def __init__(self, in_channels=10, pretrained=True):
        super().__init__(in_channels=in_channels, pretrained=pretrained)
        self.affinity_head = nn.Sequential(
            nn.Conv2d(1024, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 4, kernel_size=1, bias=True),
        )

    def forward(self, x):
        logits, features = super().forward(x)
        affinity_logits = self.affinity_head(features["layer3"])
        return logits, features, affinity_logits

    def generate_cam(self, x):
        logits, features, affinity_logits = self.forward(x)
        base_cam = self.compute_plain_cam(features, x.shape[-2:])
        affinity = torch.sigmoid(
            F.interpolate(affinity_logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        )
        refined_cam = refine_cam_with_affinity(base_cam, affinity, steps=6)
        return normalize_cam_tensor(refined_cam), logits.detach()


def normalize_cam_tensor(cam):
    cam_min = cam.amin(dim=(2, 3), keepdim=True)
    cam_max = cam.amax(dim=(2, 3), keepdim=True)
    return (cam - cam_min) / (cam_max - cam_min + 1e-8)


def shift_tensor(x, direction):
    if direction == "right":
        shifted = F.pad(x[:, :, :, 1:], (0, 1, 0, 0), mode="replicate")
    elif direction == "left":
        shifted = F.pad(x[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
    elif direction == "down":
        shifted = F.pad(x[:, :, 1:, :], (0, 0, 0, 1), mode="replicate")
    else:
        shifted = F.pad(x[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")
    return shifted


def refine_cam_with_affinity(cam, affinity, steps=6):
    refined = cam
    directions = ["right", "left", "down", "up"]
    for _ in range(steps):
        agg = refined.clone()
        weight = torch.ones_like(refined)
        for idx, direction in enumerate(directions):
            nei = shift_tensor(refined, direction)
            aff = affinity[:, idx:idx + 1]
            agg = agg + aff * nei
            weight = weight + aff
        refined = agg / (weight + 1e-8)
    return refined


def bce_dice_loss(logits, labels):
    labels = labels.float().view(-1, 1)
    bce = F.binary_cross_entropy_with_logits(logits, labels)
    probs = torch.sigmoid(logits)
    inter = (probs * labels).sum()
    denom = probs.sum() + labels.sum()
    dice = 1.0 - (2.0 * inter + 1e-6) / (denom + 1e-6)
    return 0.5 * bce + 0.5 * dice


def irnet_affinity_loss(cam, affinity):
    fg = (cam > 0.7).float()
    bg = (cam < 0.2).float()
    directions = ["right", "left", "down", "up"]

    losses = []
    for idx, direction in enumerate(directions):
        fg_nei = shift_tensor(fg, direction)
        bg_nei = shift_tensor(bg, direction)
        same = ((fg * fg_nei) + (bg * bg_nei)).clamp(max=1.0)
        diff = ((fg * bg_nei) + (bg * fg_nei)).clamp(max=1.0)
        valid = (same + diff).clamp(max=1.0)
        target = same

        pred = affinity[:, idx:idx + 1]
        loss = F.binary_cross_entropy(pred, target, reduction="none")
        loss = (loss * valid).sum() / (valid.sum() + 1e-8)
        losses.append(loss)
    return sum(losses) / len(losses)


@dataclass
class TrainConfig:
    name: str
    epochs: int
    batch_size: int
    lr: float
    in_channels: int
    num_workers: int
    pretrained: bool
    train_list: str
    val_list: str
    eval_list: str
    label_dir: str
    output_dir: str


def build_dataloaders(cfg):
    train_dataset = MultispectralClassificationDatasetMSF(cfg.train_list, mode=cfg.in_channels)
    val_dataset = MultispectralClassificationDatasetMSF(cfg.val_list, mode=cfg.in_channels)
    eval_dataset = MultispectralClassificationDatasetMSF(cfg.eval_list, mode=cfg.in_channels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return train_loader, val_loader, eval_loader


def build_model(name, in_channels, pretrained):
    if name == "gradcam":
        return GradCAMResNet50(in_channels=in_channels, pretrained=pretrained)
    if name == "gradcampp":
        return GradCAMPlusPlusResNet50(in_channels=in_channels, pretrained=pretrained)
    if name == "layercam":
        return LayerCAMResNet50(in_channels=in_channels, pretrained=pretrained)
    if name == "irnet":
        return IRNetResNet50(in_channels=in_channels, pretrained=pretrained)
    raise ValueError(f"Unsupported model: {name}")


def train_one_epoch(model, loader, optimizer, device, model_name):
    model.train()
    running_loss = 0.0

    for pack in loader:
        img = pack["img"].to(device)
        label = pack["label"].to(device).float().view(-1, 1)

        optimizer.zero_grad()
        if model_name == "irnet":
            logits, features, affinity_logits = model(img)
            cls_loss = bce_dice_loss(logits, label)
            cam = model.compute_plain_cam(features, img.shape[-2:]).detach()
            affinity = torch.sigmoid(
                F.interpolate(affinity_logits, size=img.shape[-2:], mode="bilinear", align_corners=False)
            )
            aux_loss = irnet_affinity_loss(cam, affinity)
            loss = cls_loss + 0.3 * aux_loss
        else:
            logits, _ = model(img)
            loss = bce_dice_loss(logits, label)

        loss.backward()
        optimizer.step()
        running_loss += loss.item() * img.size(0)

    return running_loss / max(len(loader.dataset), 1)


@torch.no_grad()
def validate_classifier(model, loader, device, model_name):
    model.eval()
    total_loss = 0.0
    probs_all = []
    labels_all = []

    for pack in loader:
        img = pack["img"].to(device)
        label = pack["label"].to(device).float().view(-1, 1)

        if model_name == "irnet":
            logits, features, affinity_logits = model(img)
            cls_loss = bce_dice_loss(logits, label)
            cam = model.compute_plain_cam(features, img.shape[-2:]).detach()
            affinity = torch.sigmoid(
                F.interpolate(affinity_logits, size=img.shape[-2:], mode="bilinear", align_corners=False)
            )
            loss = cls_loss + 0.3 * irnet_affinity_loss(cam, affinity)
        else:
            logits, _ = model(img)
            loss = bce_dice_loss(logits, label)

        total_loss += loss.item() * img.size(0)
        probs_all.append(torch.sigmoid(logits).cpu())
        labels_all.append(label.cpu())

    probs = torch.cat(probs_all, dim=0)
    labels = torch.cat(labels_all, dim=0)
    preds = (probs >= 0.5).float()
    acc = (preds.eq(labels)).float().mean().item()
    return total_loss / max(len(loader.dataset), 1), acc


def normalize_cam_np(cam):
    cam = np.asarray(cam, dtype=np.float32)
    cam_min = float(cam.min())
    cam_max = float(cam.max())
    if cam_max - cam_min < 1e-8:
        return np.zeros_like(cam, dtype=np.float32)
    return (cam - cam_min) / (cam_max - cam_min)


def otsu_binarize(cam):
    cam = normalize_cam_np(cam)
    cam_uint8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
    hist = np.bincount(cam_uint8.ravel(), minlength=256).astype(np.float64)
    prob = hist / max(cam_uint8.size, 1)
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]
    sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega) + 1e-12)
    threshold = int(np.argmax(sigma_b))
    return (cam_uint8 > threshold).astype(np.uint8)


def resolve_img_name(name_or_path):
    img_name = mapper_path_to_img_dict_based(name_or_path)
    if img_name:
        return img_name
    return Path(str(name_or_path)).stem


def render_cam_heatmap(cam, cmap_name="jet"):
    cam = normalize_cam_np(cam)
    if cmap_name != "jet":
        raise ValueError(f"Unsupported cmap: {cmap_name}")

    # Lightweight jet colormap to avoid requiring matplotlib at runtime.
    heatmap = np.stack(
        [
            np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0.0, 1.0),
            np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0.0, 1.0),
            np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0.0, 1.0),
        ],
        axis=-1,
    ).astype(np.float32)
    return np.clip(heatmap, 0.0, 1.0)


def save_cam_visualizations(model, loader, device, visual_dir, model_name, alpha=0.45):
    model.eval()
    output_dir = Path(visual_dir) / model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for pack in loader:
        img = pack["img"].to(device)
        img_path = pack["name"][0]
        img_name = resolve_img_name(img_path)

        cam, _ = model.generate_cam(img)
        cam_np = cam[0, 0].detach().cpu().numpy()
        heatmap = render_cam_heatmap(cam_np)

        save_path = output_dir / f"{img_name}.png"
        Image.fromarray((heatmap * 255.0).astype(np.uint8)).save(save_path)
        saved += 1

    print(f"[{model_name}] saved {saved} heatmaps to: {output_dir}")
    return output_dir


def load_blue_mask(mask_path):
    image = Image.open(mask_path).convert("RGB")
    mask = np.asarray(image, dtype=np.uint8)
    r = mask[:, :, 0].astype(np.int16)
    g = mask[:, :, 1].astype(np.int16)
    b = mask[:, :, 2].astype(np.int16)
    return ((b > 120) & (b > r + 20) & (b > g + 20)).astype(np.uint8)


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
    fwiou = ((tn + fn) / total) * iou_bg + ((tp + fp) / total) * iou_fire if total > 0 else 0.0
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


def evaluate_cam(model, loader, device, label_dir, model_name, summary_path):
    model.eval()
    rows = []

    for pack in loader:
        img = pack["img"].to(device)
        img_path = pack["name"][0]
        img_name = mapper_path_to_img_dict_based(img_path)
        gt_path = Path(label_dir) / f"{img_name}.png"
        if not gt_path.exists():
            continue

        cam, _ = model.generate_cam(img)
        cam_np = cam[0, 0].detach().cpu().numpy()
        pred_mask = otsu_binarize(cam_np)
        gt_mask = load_blue_mask(str(gt_path))

        if pred_mask.shape != gt_mask.shape:
            pred_mask = np.asarray(
                Image.fromarray(pred_mask.astype(np.uint8) * 255).resize(
                    (gt_mask.shape[1], gt_mask.shape[0]),
                    resample=Image.BILINEAR,
                ),
                dtype=np.uint8,
            )
            pred_mask = (pred_mask > 0).astype(np.uint8)

        rows.append({"Filename": img_name, **calc_metrics(gt_mask, pred_mask)})

    detail_df = pd.DataFrame(rows)
    metric_cols = ["OA", "Kappa", "mIoU", "FWIoU", "IoU_bg", "IoU_fire", "Precision", "Recall", "F1"]
    summary = {col: detail_df[col].mean() for col in metric_cols}
    summary["Model"] = model_name
    summary_df = pd.DataFrame([summary])
    detail_df.to_csv(summary_path.with_name(summary_path.stem + "_detail.csv"), index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    return summary_df


def train_and_evaluate_single_model(cfg, model_name, device):
    train_loader, val_loader, eval_loader = build_dataloaders(cfg)
    model = build_model(model_name, cfg.in_channels, cfg.pretrained).to(device)
    optimizer = Adam(model.parameters(), lr=cfg.lr)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"{model_name}_best.pth"

    best_acc = -1.0
    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, model_name)
        val_loss, val_acc = validate_classifier(model, val_loader, device, model_name)
        print(
            f"[{model_name}] epoch {epoch:03d}/{cfg.epochs:03d} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    summary_path = output_dir / f"{model_name}_summary.csv"
    summary_df = evaluate_cam(model, eval_loader, device, cfg.label_dir, model_name, summary_path)
    print(summary_df.to_string(index=False))
    return summary_df


def load_model_checkpoint_for_visualization(cfg, model_name, device):
    ckpt_path = Path(cfg.output_dir) / f"{model_name}_best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = build_model(model_name, cfg.in_channels, cfg.pretrained).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    return model


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate the GradCAM++ baseline.")
    parser.add_argument("--train-list", default="E:/DWSLNet-main/voc12/train_mul_re.txt")
    parser.add_argument("--val-list", default="E:/DWSLNet-main/voc12/val_mul_re.txt")
    parser.add_argument("--eval-list", default="E:/DWSLNet-main/voc12/files2.txt")
    parser.add_argument("--label-dir", default="F:/val/label")
    parser.add_argument("--output-dir", default="baseline_cam_outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--in-channels", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--visual-dir", default="F:/val/new")
    parser.add_argument("--save-visualizations", action="store_true")
    parser.add_argument("--visualize-only", action="store_true")
    parser.add_argument("--overlay-alpha", type=float, default=0.45)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    cfg = TrainConfig(
        name="cam_baselines",
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        in_channels=args.in_channels,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
        train_list=args.train_list,
        val_list=args.val_list,
        eval_list=args.eval_list,
        label_dir=args.label_dir,
        output_dir=args.output_dir,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = "gradcampp"

    print("\n" + "=" * 60)
    print(f"Start training {model_name}")
    print("=" * 60)
    summary_df = train_and_evaluate_single_model(cfg, model_name, device)

    if args.save_visualizations:
        _, _, eval_loader = build_dataloaders(cfg)
        model = load_model_checkpoint_for_visualization(cfg, model_name, device)
        save_cam_visualizations(
            model=model,
            loader=eval_loader,
            device=device,
            visual_dir=args.visual_dir,
            model_name=model_name,
            alpha=args.overlay_alpha,
        )

    final_path = Path(cfg.output_dir) / f"{model_name}_summary.csv"
    print("\n=== Final Summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved final summary to: {final_path}")


if __name__ == "__main__":
    main()
