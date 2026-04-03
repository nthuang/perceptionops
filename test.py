import json
from pathlib import Path
import cv2
import numpy as np

id = "0a0a0b1a-7c39d841"

image = Path(f"data/100K_images/100k/train/{id}.jpg")
drivablearea = Path(f"data/drivable_area/labels/train/{id}_drivable_id.png")
label = Path(f"data/100k/train/{id}.json")

print("image exists:", image.exists(), image)
print("drivable area exists:", drivablearea.exists(), drivablearea)
print("label exists:", label.exists(), label)

with open(label, "r") as f:
    data = json.load(f)

image = cv2.imread(str(image))
mask = cv2.imread(str(drivablearea), cv2.IMREAD_GRAYSCALE)

print("json keys:", data.keys())
print("sample name:", data["name"])
print("image shape:", None if image is None else image.shape)
print("mask shape:", None if mask is None else mask.shape)
print("mask unique values:", None if mask is None else np.unique(mask))

objects = data["frames"][0]["objects"]
boxes = [obj for obj in objects if "box2d" in obj]

print("num detection boxes:", len(boxes))

for obj in boxes[:5]:
    print(obj["category"], obj["box2d"])