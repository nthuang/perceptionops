from pathlib import Path
import random

import matplotlib.pyplot as plt
import torch

from train_seg import BDDDrivableDataset, SimpleUNet

CHECKPOINT_PATH = "checkpoints/best_seg_model.pth"
SAVE_DIR = Path("seg_eval_outputs")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (256, 512)
SPLIT = "val"
NUM_VIS_SAMPLES = 20
SEED = 42

CLASS_NAMES = {
    0: "background",
    1: "direct",
    2: "alternative",
}

CLASS_COLORS = {
    0: [0, 0, 0],
    1: [0, 255, 0],
    2: [255, 255, 0],
}


def colorize_mask(mask: torch.Tensor) -> torch.Tensor:
    h, w = mask.shape
    color_mask = torch.zeros((h, w, 3), dtype=torch.uint8)

    for class_id, color in CLASS_COLORS.items():
        color_mask[mask == class_id] = torch.tensor(color, dtype=torch.uint8)

    return color_mask


def make_overlay(image: torch.Tensor, mask: torch.Tensor, alpha: float = 0.4) -> torch.Tensor:
    image_uint8 = (image.clamp(0, 1) * 255).to(torch.uint8).permute(1, 2, 0).cpu()
    color_mask = colorize_mask(mask.cpu())

    overlay = (
        (1.0 - alpha) * image_uint8.float() + alpha * color_mask.float()
    ).clamp(0, 255).to(torch.uint8)

    return overlay


def update_confusion_matrix(
    confusion: torch.Tensor,
    true_mask: torch.Tensor,
    pred_mask: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    true_flat = true_mask.view(-1).to(torch.int64)
    pred_flat = pred_mask.view(-1).to(torch.int64)

    valid = (true_flat >= 0) & (true_flat < num_classes)
    true_flat = true_flat[valid]
    pred_flat = pred_flat[valid]

    indices = true_flat * num_classes + pred_flat
    counts = torch.bincount(indices, minlength=num_classes * num_classes)
    confusion += counts.reshape(num_classes, num_classes)

    return confusion


def compute_metrics(confusion: torch.Tensor) -> tuple[float, list[float], float, list[int], list[int]]:
    confusion = confusion.to(torch.float64)

    correct = confusion.diag().sum().item()
    total = confusion.sum().item()
    pixel_acc = correct / total if total > 0 else 0.0

    class_ious = []
    gt_pixels = confusion.sum(dim=1).to(torch.int64).tolist()
    pred_pixels = confusion.sum(dim=0).to(torch.int64).tolist()

    for class_id in range(confusion.shape[0]):
        tp = confusion[class_id, class_id].item()
        fp = confusion[:, class_id].sum().item() - tp
        fn = confusion[class_id, :].sum().item() - tp
        denom = tp + fp + fn
        iou = tp / denom if denom > 0 else float("nan")
        class_ious.append(iou)

    valid_ious = [iou for iou in class_ious if iou == iou]
    mean_iou = sum(valid_ious) / len(valid_ious) if valid_ious else float("nan")

    return pixel_acc, class_ious, mean_iou, gt_pixels, pred_pixels


def save_visualization(
    image: torch.Tensor,
    true_mask: torch.Tensor,
    pred_mask: torch.Tensor,
    sample_id: str,
) -> None:
    image_np = image.permute(1, 2, 0).cpu().numpy()
    true_mask_np = colorize_mask(true_mask.cpu()).numpy()
    pred_mask_np = colorize_mask(pred_mask.cpu()).numpy()
    overlay_np = make_overlay(image.cpu(), pred_mask.cpu()).numpy()

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    axes[0].imshow(image_np)
    axes[0].set_title("Image")
    axes[0].axis("off")

    axes[1].imshow(true_mask_np)
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(pred_mask_np)
    axes[2].set_title("Prediction")
    axes[2].axis("off")

    axes[3].imshow(overlay_np)
    axes[3].set_title("Overlay")
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(SAVE_DIR / f"{sample_id}.png", bbox_inches="tight")
    plt.close(fig)


def print_summary(
    pixel_acc: float,
    class_ious: list[float],
    mean_iou: float,
    gt_pixels: list[int],
    pred_pixels: list[int],
) -> None:
    header = (
        f"{'class':<15}"
        f"{'gt_pixels':>14}"
        f"{'pred_pixels':>14}"
        f"{'iou':>12}"
    )
    print("\nSegmentation summary")
    print(header)
    print("-" * len(header))

    for class_id in sorted(CLASS_NAMES):
        class_name = CLASS_NAMES[class_id]
        iou = class_ious[class_id]
        iou_str = f"{iou:.4f}" if iou == iou else "nan"

        print(
            f"{class_name:<15}"
            f"{gt_pixels[class_id]:>14}"
            f"{pred_pixels[class_id]:>14}"
            f"{iou_str:>12}"
        )

    print("-" * len(header))
    print(f"pixel_acc: {pixel_acc:.4f}")
    print(f"mean_iou:  {mean_iou:.4f}")


def main() -> None:
    torch.manual_seed(SEED)
    random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    dataset = BDDDrivableDataset(split=SPLIT, image_size=IMAGE_SIZE)

    model = SimpleUNet(num_classes=3).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    num_classes = 3
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    vis_indices = set(random.sample(range(len(dataset)), k=min(NUM_VIS_SAMPLES, len(dataset))))

    with torch.no_grad():
        for idx in range(len(dataset)):
            image, true_mask = dataset[idx]

            logits = model(image.unsqueeze(0).to(device))
            pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu()

            confusion = update_confusion_matrix(
                confusion=confusion,
                true_mask=true_mask.cpu(),
                pred_mask=pred_mask,
                num_classes=num_classes,
            )

            if idx in vis_indices:
                sample_id = dataset.label_files[idx].stem
                save_visualization(image, true_mask, pred_mask, sample_id)
                print(f"saved: {SAVE_DIR / f'{sample_id}.png'}")

    pixel_acc, class_ious, mean_iou, gt_pixels, pred_pixels = compute_metrics(confusion)
    print_summary(pixel_acc, class_ious, mean_iou, gt_pixels, pred_pixels)


if __name__ == "__main__":
    main()