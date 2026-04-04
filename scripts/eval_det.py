from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

from scripts.train_det import BDDDetectionDataset, NUM_CLASSES, get_model

CHECKPOINT_PATH = "checkpoints/best_det_model.pth"
SAVE_DIR = Path("det_eval_outputs")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (320, 320)   # match training
SPLIT = "val"
NUM_SAMPLES = 50          # set to None to evaluate full val set
SCORE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.50

ID_TO_CATEGORY = {
    1: "bike",
    2: "bus",
    3: "car",
    4: "motor",
    5: "person",
    6: "rider",
    7: "traffic light",
    8: "traffic sign",
    9: "train",
    10: "truck",
}


def compute_iou(box_a: torch.Tensor, box_b: torch.Tensor) -> float:
    ax1, ay1, ax2, ay2 = box_a.tolist()
    bx1, by1, bx2, by2 = box_b.tolist()

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    if union <= 0.0:
        return 0.0
    return inter_area / union


def filter_predictions(prediction: dict[str, torch.Tensor], score_threshold: float) -> dict[str, torch.Tensor]:
    boxes = prediction["boxes"].detach().cpu()
    labels = prediction["labels"].detach().cpu()
    scores = prediction["scores"].detach().cpu()

    keep = scores >= score_threshold
    return {
        "boxes": boxes[keep],
        "labels": labels[keep],
        "scores": scores[keep],
    }


def match_predictions_to_gt(
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    pred_boxes: torch.Tensor,
    pred_labels: torch.Tensor,
    pred_scores: torch.Tensor,
    iou_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    matches: list[tuple[int, int]] = []
    used_gt: set[int] = set()
    used_pred: set[int] = set()

    pred_order = torch.argsort(pred_scores, descending=True).tolist()

    for pred_idx in pred_order:
        pred_box = pred_boxes[pred_idx]
        pred_label = int(pred_labels[pred_idx].item())

        best_gt_idx = -1
        best_iou = 0.0

        for gt_idx in range(len(gt_boxes)):
            if gt_idx in used_gt:
                continue
            if int(gt_labels[gt_idx].item()) != pred_label:
                continue

            iou = compute_iou(pred_box, gt_boxes[gt_idx])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx != -1:
            used_gt.add(best_gt_idx)
            used_pred.add(pred_idx)
            matches.append((best_gt_idx, pred_idx))

    unmatched_gt = [idx for idx in range(len(gt_boxes)) if idx not in used_gt]
    unmatched_pred = [idx for idx in range(len(pred_boxes)) if idx not in used_pred]
    return matches, unmatched_gt, unmatched_pred


def draw_boxes(
    ax: plt.Axes,
    image_np,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor | None,
    title: str,
) -> None:
    ax.imshow(image_np)
    ax.axis("off")
    ax.set_title(title)

    for idx, (box, label) in enumerate(zip(boxes, labels)):
        x1, y1, x2, y2 = box.tolist()
        width = x2 - x1
        height = y2 - y1

        rect = patches.Rectangle(
            (x1, y1),
            width,
            height,
            fill=False,
            linewidth=2,
        )
        ax.add_patch(rect)

        class_id = int(label.item())
        class_name = ID_TO_CATEGORY.get(class_id, f"class_{class_id}")
        text = class_name if scores is None else f"{class_name}: {float(scores[idx]):.2f}"

        ax.text(
            x1,
            y1,
            text,
            fontsize=8,
            bbox=dict(facecolor="white", alpha=0.7),
        )


def save_comparison_image(
    image: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    pred_boxes: torch.Tensor,
    pred_labels: torch.Tensor,
    pred_scores: torch.Tensor,
    sample_id: str,
) -> None:
    image_np = image.permute(1, 2, 0).cpu().numpy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    draw_boxes(axes[0], image_np, gt_boxes, gt_labels, None, f"Ground Truth - {sample_id}")
    draw_boxes(axes[1], image_np, pred_boxes, pred_labels, pred_scores, f"Prediction - {sample_id}")

    plt.tight_layout()
    plt.savefig(SAVE_DIR / f"{sample_id}.png", bbox_inches="tight")
    plt.close(fig)


def print_summary(stats: dict[int, dict[str, int]]) -> None:
    header = (
        f"{'class':<15}"
        f"{'gt':>8}"
        f"{'pred':>8}"
        f"{'matched':>10}"
        f"{'missed':>10}"
        f"{'fp':>8}"
    )
    print("\nPer-class summary")
    print(header)
    print("-" * len(header))

    totals = defaultdict(int)

    for class_id in sorted(ID_TO_CATEGORY):
        class_name = ID_TO_CATEGORY[class_id]
        row = stats[class_id]

        totals["gt"] += row["gt"]
        totals["pred"] += row["pred"]
        totals["matched"] += row["matched"]
        totals["missed"] += row["missed"]
        totals["fp"] += row["fp"]

        print(
            f"{class_name:<15}"
            f"{row['gt']:>8}"
            f"{row['pred']:>8}"
            f"{row['matched']:>10}"
            f"{row['missed']:>10}"
            f"{row['fp']:>8}"
        )

    print("-" * len(header))
    print(
        f"{'TOTAL':<15}"
        f"{totals['gt']:>8}"
        f"{totals['pred']:>8}"
        f"{totals['matched']:>10}"
        f"{totals['missed']:>10}"
        f"{totals['fp']:>8}"
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    dataset = BDDDetectionDataset(split=SPLIT, image_size=IMAGE_SIZE)

    model = get_model(NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.eval()

    limit = len(dataset) if NUM_SAMPLES is None else min(NUM_SAMPLES, len(dataset))

    stats: dict[int, dict[str, int]] = {
        class_id: {"gt": 0, "pred": 0, "matched": 0, "missed": 0, "fp": 0}
        for class_id in ID_TO_CATEGORY
    }

    with torch.no_grad():
        for idx in range(limit):
            image, target = dataset[idx]
            sample_id = target["image_id"]

            gt_boxes = target["boxes"].detach().cpu()
            gt_labels = target["labels"].detach().cpu()

            raw_prediction = model([image.to(device)])[0]
            prediction = filter_predictions(raw_prediction, SCORE_THRESHOLD)

            pred_boxes = prediction["boxes"]
            pred_labels = prediction["labels"]
            pred_scores = prediction["scores"]

            matches, unmatched_gt, unmatched_pred = match_predictions_to_gt(
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                pred_boxes=pred_boxes,
                pred_labels=pred_labels,
                pred_scores=pred_scores,
                iou_threshold=IOU_THRESHOLD,
            )

            for label in gt_labels.tolist():
                if int(label) in stats:
                    stats[int(label)]["gt"] += 1

            for label in pred_labels.tolist():
                if int(label) in stats:
                    stats[int(label)]["pred"] += 1

            for gt_idx, _ in matches:
                class_id = int(gt_labels[gt_idx].item())
                if class_id in stats:
                    stats[class_id]["matched"] += 1

            for gt_idx in unmatched_gt:
                class_id = int(gt_labels[gt_idx].item())
                if class_id in stats:
                    stats[class_id]["missed"] += 1

            for pred_idx in unmatched_pred:
                class_id = int(pred_labels[pred_idx].item())
                if class_id in stats:
                    stats[class_id]["fp"] += 1

            save_comparison_image(
                image=image,
                gt_boxes=gt_boxes,
                gt_labels=gt_labels,
                pred_boxes=pred_boxes,
                pred_labels=pred_labels,
                pred_scores=pred_scores,
                sample_id=sample_id,
            )

            print(
                f"saved: {SAVE_DIR / f'{sample_id}.png'} | "
                f"gt={len(gt_boxes)} pred={len(pred_boxes)} "
                f"matched={len(matches)} missed={len(unmatched_gt)} fp={len(unmatched_pred)}"
            )

    print_summary(stats)


if __name__ == "__main__":
    main()