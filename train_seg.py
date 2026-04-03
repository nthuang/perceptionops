from bdd_dataset import BDDMultiTaskDataset
from torch.utils.data import DataLoader
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Subset

class BDDDrivableDataset(BDDMultiTaskDataset):
    def __init__(self, split="train", image_size=(360, 640)):
        super().__init__(split)
        self.image_size = image_size

    def __getitem__(self, idx):
        image, target = super().__getitem__(idx)
        mask = target["mask"]

        if self.image_size is not None:
            image = F.interpolate(
                image.unsqueeze(0),
                size=self.image_size,
                mode="bilinear",
                align_corners=False
            ).squeeze(0)

            mask = F.interpolate(
                mask.unsqueeze(0).unsqueeze(0).float(),
                size=self.image_size,
                mode="nearest",
            ).squeeze(0).squeeze(0).long()
        
        return image, mask
    
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)
    
class SimpleUNet(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        self.enc1 = ConvBlock(3, 32)
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = ConvBlock(32, 64)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(64, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(64, 32)

        self.classifier = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        b = self.bottleneck(p2)

        u2 = self.up2(b)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))

        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, e1], dim=1))

        return self.classifier(d1)
    
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        logits = model(images)          # [B, 3, H, W]
        loss = criterion(logits, masks) # masks: [B, H, W]

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def compute_iou(preds, masks, num_classes=3):
    ious = []

    for class_id in range(num_classes):
        pred_class = (preds == class_id)
        true_class = (masks == class_id)

        intersection = (pred_class & true_class).sum().item()
        union = (pred_class | true_class).sum().item()

        if union == 0:
            iou = float("nan")
        else:
            iou = intersection / union

        ious.append(iou)

    return ious


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device, num_classes=3):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_pixels = 0

    iou_sums = [0.0] * num_classes
    iou_counts = [0] * num_classes

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += loss.item()

        preds = torch.argmax(logits, dim=1)

        total_correct += (preds == masks).sum().item()
        total_pixels += masks.numel()

        batch_ious = compute_iou(preds, masks, num_classes=num_classes)

        for class_id, iou in enumerate(batch_ious):
            if not torch.isnan(torch.tensor(iou)):
                iou_sums[class_id] += iou
                iou_counts[class_id] += 1

    avg_loss = total_loss / len(loader)
    pixel_acc = total_correct / total_pixels

    class_ious = []
    for class_id in range(num_classes):
        if iou_counts[class_id] == 0:
            class_ious.append(float("nan"))
        else:
            class_ious.append(iou_sums[class_id] / iou_counts[class_id])
    valid_ious = [iou for iou in class_ious if iou == iou]
    mean_iou = sum(valid_ious) / len(valid_ious) if valid_ious else float("nan")

    return avg_loss, pixel_acc, class_ious, mean_iou


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_dataset = BDDDrivableDataset(split="train", image_size=(256, 512))
    val_dataset = BDDDrivableDataset(split="val", image_size=(256, 512))

    train_dataset = Subset(train_dataset, list(range(3000)))
    val_dataset = Subset(val_dataset, list(range(500)))

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = SimpleUNet(num_classes=3).to(device)
    class_weights = torch.tensor([1.0, 4.0, 10.0], device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    epochs = 10
    best_mean_iou = -1.0

    Path("checkpoints").mkdir(exist_ok=True)

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc, class_ious, mean_iou = validate_one_epoch(model, val_loader, criterion, device, num_classes=3)

        print(
            f"epoch {epoch + 1}/{epochs} | "
            f"train_loss: {train_loss:.4f} | "
            f"val_loss: {val_loss:.4f} | "
            f"val_pixel_acc: {val_acc:.4f} | "
            f"iou_bg: {class_ious[0]:.4f} | "
            f"iou_direct: {class_ious[1]:.4f} | "
            f"iou_alt: {class_ious[2]:.4f} | "
            f"mean_iou: {mean_iou:.4f}"
        )
        
        if mean_iou > best_mean_iou:
            best_mean_iou = mean_iou
            torch.save(model.state_dict(), "checkpoints/best_seg_model.pth")
            print("saved best model")


if __name__ == "__main__":
    main()
    