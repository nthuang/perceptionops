from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch

from app.config import (
    DEFAULT_SCORE_THRESHOLD,
    DET_CHECKPOINT_PATH,
    DETECTION_ID_TO_CATEGORY,
    DETECTION_IMAGE_SIZE,
)
from app.modeling import NUM_CLASSES, get_detection_model
from scripts.train_det import BDDDetectionDataset

SAVE_DIR = Path("det_model_predictions")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

SCORE_THRESHOLD = DEFAULT_SCORE_THRESHOLD
NUM_SAMPLES = 10


def save_prediction_image(image: torch.Tensor, prediction: dict, sample_id: str) -> None:
    image_np = image.permute(1, 2, 0).cpu().numpy()

    boxes = prediction["boxes"].detach().cpu()
    labels = prediction["labels"].detach().cpu()
    scores = prediction["scores"].detach().cpu()

    keep = scores >= SCORE_THRESHOLD
    boxes = boxes[keep]
    labels = labels[keep]
    scores = scores[keep]

    fig, ax = plt.subplots(1, figsize=(12, 7))
    ax.imshow(image_np)
    ax.axis("off")
    ax.set_title(sample_id)

    for box, label, score in zip(boxes, labels, scores):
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
            f"{class_name}: {score:.2f}",
            fontsize=8,
            bbox=dict(facecolor="white", alpha=0.7),
        )

    plt.tight_layout()
    plt.savefig(SAVE_DIR / f"{sample_id}.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    dataset = BDDDetectionDataset(split="val", image_size=DETECTION_IMAGE_SIZE)

    model = get_detection_model(NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(DET_CHECKPOINT_PATH, map_location=device))
    model.eval()

    num_samples = min(NUM_SAMPLES, len(dataset))

    with torch.no_grad():
        for i in range(num_samples):
            image, target = dataset[i]
            sample_id = target["image_id"]

            prediction = model([image.to(device)])[0]

            save_prediction_image(image, prediction, sample_id)
            print(f"saved: {SAVE_DIR / f'{sample_id}.png'}")


if __name__ == "__main__":
    main()