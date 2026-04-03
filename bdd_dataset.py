from pathlib import Path
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

CATEGORY_TO_ID = {
    'bike': 0,
    'bus': 1,
    'car': 2,
    'motor': 3,
    'person': 4,
    'rider': 5,
    'traffic light': 6,
    'traffic sign': 7,
    'train': 8,
    'truck': 9,
}

class BDDMultiTaskDataset(Dataset):
    def __init__(self, split="train"):
        self.split = split
        self.image_dir = Path(f"data/100K_images/100k/{split}")
        self.mask_dir = Path(f"data/drivable_area/labels/{split}")
        self.label_dir = Path(f"data/100k/{split}")
        self.label_files = sorted(self.label_dir.glob("*.json"))

    def __len__(self):
        return len(self.label_files)
    
    def __getitem__(self, idx):
        label_path = self.label_files[idx] 
        with open(label_path, "r") as f:
            data = json.load(f)

        id = data["name"]
        image_path = self.image_dir / f"{id}.jpg"
        mask_path = self.mask_dir / f"{id}_drivable_id.png"

        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        objects = data["frames"][0]["objects"]

        boxes = []
        labels = []

        for obj in objects:
            if "box2d" not in obj:
                continue

            category = obj["category"]
            if category not in CATEGORY_TO_ID:
                continue

            b = obj["box2d"]
            boxes.append([b["x1"], b["y1"], b["x2"], b["y2"]])
            labels.append(CATEGORY_TO_ID[category])
        
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
        mask = torch.tensor(mask, dtype=torch.long)
        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.long)

        target = {
            "boxes": boxes,
            "labels": labels,
            "mask": mask,
            "image_id": id,
        }

        return image, target
    
def collate_fn(batch):
    return tuple(zip(*batch))
    
if __name__ == "__main__":
    dataset = BDDMultiTaskDataset(split="train")
    loader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)

    images, targets = next(iter(loader))

    print(len(images))
    print(images[0].shape)
    print(targets[0]["boxes"].shape)
    print(targets[0]["mask"].shape)
    print(targets[0]["labels"])
    print(torch.unique(targets[0]["mask"]))
    print(targets[0]["image_id"])
