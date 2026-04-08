# scripts/train_det.py
from pathlib import Path
import os

import mlflow
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from app.modeling import NUM_CLASSES, get_detection_model
from scripts.bdd_dataset import BDDMultiTaskDataset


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
            "image_id": image_id,
            "area": area.to(torch.float32),
            "iscrowd": torch.zeros((labels.shape[0],), dtype=torch.int64),
        }
        return image, detection_target


def collate_fn(batch):
    return tuple(zip(*batch))


def move_targets_to_device(targets, device):
    return [
        {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()}
        for t in targets
    ]


def aggregate_loss_dict(loss_dict):
    return {name: value.item() for name, value in loss_dict.items()}


def mean_metric_dict(metric_sums, count):
    if count == 0:
        return {k: 0.0 for k in metric_sums}
    return {k: v / count for k, v in metric_sums.items()}


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    loss_sums = {}

    for images, targets in loader:
        images = [img.to(device, non_blocking=(device.type == "cuda")) for img in images]
        targets = move_targets_to_device(targets, device)

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        batch_losses = aggregate_loss_dict(loss_dict)
        for name, value in batch_losses.items():
            loss_sums[name] = loss_sums.get(name, 0.0) + value

    avg_loss = total_loss / len(loader)
    avg_loss_components = mean_metric_dict(loss_sums, len(loader))
    return avg_loss, avg_loss_components


@torch.no_grad()
def validate_one_epoch(model, loader, device):
    # torchvision detection models only return a loss dict in train mode
    model.train()
    total_loss = 0.0
    loss_sums = {}

    for images, targets in loader:
        images = [img.to(device, non_blocking=(device.type == "cuda")) for img in images]
        targets = move_targets_to_device(targets, device)

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        total_loss += loss.item()

        batch_losses = aggregate_loss_dict(loss_dict)
        for name, value in batch_losses.items():
            loss_sums[name] = loss_sums.get(name, 0.0) + value

    avg_loss = total_loss / len(loader)
    avg_loss_components = mean_metric_dict(loss_sums, len(loader))
    return avg_loss, avg_loss_components


def load_best_model(checkpoint_path):
    best_model = get_detection_model(NUM_CLASSES)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    best_model.load_state_dict(state_dict)
    best_model.eval()
    return best_model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "bdd-object-detection")
    run_name = os.getenv("MLFLOW_RUN_NAME", "fasterrcnn-mobilenetv3-320-baseline")

    image_size = (320, 320)
    batch_size = 1
    learning_rate = 0.005
    momentum = 0.9
    weight_decay = 0.0005
    epochs = 8
    train_subset_size = 1500
    val_subset_size = 300

    train_dataset = BDDDetectionDataset(split="train", image_size=image_size)
    val_dataset = BDDDetectionDataset(split="val", image_size=image_size)

    train_indices = list(range(min(train_subset_size, len(train_dataset))))
    val_indices = list(range(min(val_subset_size, len(val_dataset))))

    train_dataset = Subset(train_dataset, train_indices)
    val_dataset = Subset(val_dataset, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_fn,
    )

    model = get_detection_model(NUM_CLASSES).to(device)

    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    best_val_loss = float("inf")
    best_epoch = -1

    checkpoints_dir = Path("models/checkpoints")
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    best_checkpoint_path = checkpoints_dir / "best_det_model.pth"

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(
            {
                "task": "object_detection",
                "dataset": "BDD100K",
                "model_family": "FasterRCNN",
                "backbone": "MobileNetV3 320 FPN",
                "script": "scripts/train_det.py",
            }
        )

        mlflow.log_params(
            {
                "image_height": image_size[0],
                "image_width": image_size[1],
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "momentum": momentum,
                "weight_decay": weight_decay,
                "epochs": epochs,
                "num_classes": NUM_CLASSES,
                "optimizer": "SGD",
                "train_subset_size": len(train_dataset),
                "val_subset_size": len(val_dataset),
                "device": device.type,
            }
        )

        for epoch in range(epochs):
            train_loss, train_loss_components = train_one_epoch(
                model, train_loader, optimizer, device
            )
            val_loss, val_loss_components = validate_one_epoch(model, val_loader, device)

            step = epoch + 1

            metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
            }

            for name, value in train_loss_components.items():
                metrics[f"train_{name}"] = value

            for name, value in val_loss_components.items():
                metrics[f"val_{name}"] = value

            mlflow.log_metrics(metrics, step=step)

            print(
                f"epoch {step}/{epochs} | "
                f"train_loss: {train_loss:.4f} | "
                f"val_loss: {val_loss:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = step
                torch.save(model.state_dict(), best_checkpoint_path)
                mlflow.log_metric("best_val_loss_so_far", best_val_loss, step=step)
                print("saved best model")

        mlflow.log_metric("best_val_loss", best_val_loss)
        mlflow.log_metric("best_epoch", best_epoch)

        if best_checkpoint_path.exists():
            mlflow.log_artifact(str(best_checkpoint_path), artifact_path="checkpoints")
            best_model = load_best_model(best_checkpoint_path)
            mlflow.pytorch.log_model(
                best_model,
                name="best_model",
                params={
                    "num_classes": NUM_CLASSES,
                    "image_height": image_size[0],
                    "image_width": image_size[1],
                },
            )


if __name__ == "__main__":
    main()