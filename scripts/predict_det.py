from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

from app.config import DETECTION_ID_TO_CATEGORY, DETECTION_IMAGE_SIZE
from scripts.train_det import BDDDetectionDataset

SAVE_DIR = Path("det_predictions")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

NUM_SAMPLES = 10


def save_detection_image(image: torch.Tensor, target: dict, sample_id: str) -> None:
    image_np = image.permute(1, 2, 0).cpu().numpy()
    boxes = target["boxes"].detach().cpu()
    labels = target["labels"].detach().cpu()

    fig, ax = plt.subplots(1, figsize=(12, 7))
    ax.imshow(image_np)
    ax.axis("off")
    ax.set_title(sample_id)

    for box, label in zip(boxes, labels):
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
        class_name = DETECTION_ID_TO_CATEGORY.get(class_id, f"class_{class_id}")

        ax.text(
            x1,
            y1,
            class_name,
            fontsize=8,
            bbox=dict(facecolor="white", alpha=0.7),
        )

    plt.tight_layout()
    plt.savefig(SAVE_DIR / f"{sample_id}.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    dataset = BDDDetectionDataset(split="train", image_size=DETECTION_IMAGE_SIZE)
    num_samples = min(NUM_SAMPLES, len(dataset))

    for i in range(num_samples):
        image, target = dataset[i]
        sample_id = target["image_id"]

        save_detection_image(image, target, sample_id)
        print(f"saved: {SAVE_DIR / f'{sample_id}.png'}")


if __name__ == "__main__":
    main()