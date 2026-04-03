from pathlib import Path
import torch
import matplotlib.pyplot as plt

from train_seg import BDDDrivableDataset, SimpleUNet

SAVE_DIR = Path("seg_predictions")
SAVE_DIR.mkdir(exist_ok=True)

def colorize_mask(mask):
    colors = {
        0: [0,0,0],
        1: [0, 255, 0],
        2: [255, 255, 0]
    }

    h, w = mask.shape
    color_mask = torch.zeros((h,w,3), dtype=torch.uint8)

    for class_id, color in colors.items():
        color_mask[mask == class_id] = torch.tensor(color, dtype=torch.uint8)

    return color_mask.numpy()

def save_prediction(image, true_mask, pred_mask, sample_id):
    image_np = image.permute(1,2,0).cpu().numpy()
    true_mask_color = colorize_mask(true_mask.cpu())
    pred_mask_color = colorize_mask(pred_mask.cpu())

    fig, axes = plt.subplots(1, 3, figsize=(15,5))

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
    plt.savefig(SAVE_DIR / f"{sample_id}.png")
    plt.close()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    dataset = BDDDrivableDataset(split="val", image_size=(256, 512))

    model = SimpleUNet(num_classes=3).to(device)
    model.load_state_dict(torch.load("checkpoints/best_seg_model.pth", map_location=device))
    model.eval()

    num_samples = 5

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