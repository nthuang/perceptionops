from pathlib import Path

import matplotlib.pyplot as plt
import torch

from app.config import SEG_CHECKPOINT_PATH, SEGMENTATION_IMAGE_SIZE
from app.modeling import SimpleUNet
from scripts.train_seg import BDDDrivableDataset

SAVE_DIR = Path("seg_predictions")
SAVE_DIR.mkdir(parents=True, exist_ok=True)

NUM_SAMPLES = 5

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


def save_prediction(image: torch.Tensor, true_mask: torch.Tensor, pred_mask: torch.Tensor, sample_id: str) -> None:
    image_np = image.permute(1, 2, 0).cpu().numpy()
    true_mask_color = colorize_mask(true_mask.cpu()).numpy()
    pred_mask_color = colorize_mask(pred_mask.cpu()).numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(image_np)
    axes[0].set_title("Image")
    axes[0].axis("off")

    axes[1].imshow(true_mask_color)
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    axes[2].imshow(pred_mask_color)
    axes[2].set_title("Prediction")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(SAVE_DIR / f"{sample_id}.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    dataset = BDDDrivableDataset(split="val", image_size=SEGMENTATION_IMAGE_SIZE)

    model = SimpleUNet(num_classes=3).to(device)
    model.load_state_dict(torch.load(SEG_CHECKPOINT_PATH, map_location=device))
    model.eval()

    num_samples = min(NUM_SAMPLES, len(dataset))

    with torch.no_grad():
        for i in range(num_samples):
            image, true_mask = dataset[i]

            logits = model(image.unsqueeze(0).to(device))
            pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu()

            sample_id = dataset.label_files[i].stem
            save_prediction(image, true_mask, pred_mask, sample_id)

            print("true unique:", torch.unique(true_mask))
            print("pred unique:", torch.unique(pred_mask))
            print(f"saved: {SAVE_DIR / f'{sample_id}.png'}")


if __name__ == "__main__":
    main()