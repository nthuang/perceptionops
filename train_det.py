from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_320_fpn,
    FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
)

from bdd_dataset import BDDMultiTaskDataset


NUM_FOREGROUND_CLASSES = 10
NUM_CLASSES = NUM_FOREGROUND_CLASSES + 1  # +1 for background


class BDDDetectionDataset(BDDMultiTaskDataset):
    def __init__(self, split="train", image_size=(320, 320)):
        super().__init__(split)
        self.image_size = image_size

    def __getitem__(self, idx):
        image, target = super().__getitem__(idx)

        boxes = target["boxes"].clone()
        labels = target["labels"].clone()
        image_id = target["image_id"]

        original_h, original_w = image.shape[1], image.shape[2]

        if self.image_size is not None:
            new_h, new_w = self.image_size

            image = F.interpolate(
                image.unsqueeze(0),
                size=self.image_size,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

            scale_x = new_w / original_w
            scale_y = new_h / original_h

            if boxes.numel() > 0:
                boxes[:, [0, 2]] *= scale_x
                boxes[:, [1, 3]] *= scale_y

        if boxes.numel() > 0:
            h, w = image.shape[1], image.shape[2]

            boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
            boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)

            valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])

            boxes = boxes[valid]
            labels = labels[valid]

        labels = labels + 1

        area = (
            (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            if boxes.numel() > 0
            else torch.zeros((0,), dtype=torch.float32)
        )

        detection_target = {
            "boxes": boxes.to(torch.float32),
            "labels": labels.to(torch.int64),
            "image_id": torch.tensor([idx], dtype=torch.int64),
            "area": area.to(torch.float32),
            "iscrowd": torch.zeros((labels.shape[0],), dtype=torch.int64),
        }

        return image, detection_target


def collate_fn(batch):
    return tuple(zip(*batch))


def get_model(num_classes=NUM_CLASSES):
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )
    return model


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [
            {k: v.to(device) for k, v in t.items()}
            for t in targets
        ]

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate_one_epoch(model, loader, device):
    model.train()
    total_loss = 0.0

    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [
            {k: v.to(device) for k, v in t.items()}
            for t in targets
        ]

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        total_loss += loss.item()

    return total_loss / len(loader)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_dataset = BDDDetectionDataset(split="train", image_size=(320, 320))
    val_dataset = BDDDetectionDataset(split="val", image_size=(320, 320))

    # Start small on CPU
    train_dataset = Subset(train_dataset, list(range(1000)))
    val_dataset = Subset(val_dataset, list(range(200)))

    train_loader = DataLoader(
        train_dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    model = get_model(NUM_CLASSES).to(device)

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005,
    )

    epochs = 5
    best_val_loss = float("inf")

    Path("checkpoints").mkdir(exist_ok=True)

    for epoch in range(epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_loss = validate_one_epoch(model, val_loader, device)

        print(
            f"epoch {epoch + 1}/{epochs} | "
            f"train_loss: {train_loss:.4f} | "
            f"val_loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "checkpoints/best_det_model.pth")
            print("saved best model")


if __name__ == "__main__":
    main()