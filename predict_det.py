from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from train_det import BDDDetectionDataset


ID_TO_CATEGORY = {
    0: "bike",
    1: "bus",
    2: "car",
    3: "motor",
    4: "person",
    5: "rider",
    6: "traffic light",
    7: "traffic sign",
    8: "train",
    9: "truck",
}

SAVE_DIR = Path("det_predictions")
SAVE_DIR.mkdir(exist_ok=True)

def save_detection_image(image, target, sample_id):
    image_np = image.permute(1, 2, 0).cpu().numpy()
    boxes = target["boxes"]
    labels = target["labels"]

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

        class_name = ID_TO_CATEGORY[int(label.item())]
        ax.text(
            x1,
            y1,
            class_name,
            fontsize=8,
            bbox=dict(facecolor="white", alpha=0.7),
        )

    plt.tight_layout()
    plt.savefig(SAVE_DIR / f"{sample_id}.png", bbox_inches="tight")
    plt.close()


def main():
    dataset = BDDDetectionDataset(split="train", image_size=(360, 640))

    num_samples = 5

    for i in range(num_samples):
        image, target = dataset[i]
        sample_id = target["image_id"]

        save_detection_image(image, target, sample_id)
        print(f"saved: {SAVE_DIR / f'{sample_id}.png'}")


if __name__ == "__main__":
    main()