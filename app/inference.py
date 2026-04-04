from __future__ import annotations

from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from app.config import (
    DEFAULT_SCORE_THRESHOLD,
    DET_CHECKPOINT_PATH,
    DETECTION_ID_TO_CATEGORY,
    DETECTION_IMAGE_SIZE,
    SEG_CHECKPOINT_PATH,
    SEGMENTATION_COLORS,
    SEGMENTATION_ID_TO_CATEGORY,
    SEGMENTATION_IMAGE_SIZE,
)
from app.modeling import NUM_CLASSES as DET_NUM_CLASSES
from app.modeling import SimpleUNet, get_detection_model

NUM_SEG_CLASSES = 3

ImageInput: TypeAlias = str | Path | Image.Image | np.ndarray | torch.Tensor


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def get_model_device(model: torch.nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration as exc:
        raise ValueError("Model has no parameters to infer device from.") from exc


def resolve_inference_device(
    model: torch.nn.Module | None,
    device: str | torch.device | None,
) -> torch.device:
    if model is not None:
        return get_model_device(model)
    return resolve_device(device)


def load_rgb_pil_image(image: ImageInput) -> Image.Image:
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if isinstance(image, np.ndarray):
        array = image

        if array.ndim == 2:
            array = np.stack([array] * 3, axis=-1)

        if array.ndim != 3:
            raise ValueError(f"Expected HWC numpy image, got shape={array.shape}")

        if array.shape[2] == 1:
            array = np.repeat(array, 3, axis=2)

        if array.shape[2] != 3:
            raise ValueError(f"Expected 3 channels, got shape={array.shape}")

        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)

        return Image.fromarray(array).convert("RGB")

    if torch.is_tensor(image):
        tensor = image.detach().cpu()

        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).repeat(3, 1, 1)
        elif tensor.ndim == 3 and tensor.shape[0] in (1, 3):
            if tensor.shape[0] == 1:
                tensor = tensor.repeat(3, 1, 1)
            tensor = tensor.permute(1, 2, 0)
        elif tensor.ndim == 3 and tensor.shape[-1] == 3:
            pass
        else:
            raise ValueError(f"Unsupported tensor image shape: {tuple(tensor.shape)}")

        if tensor.dtype.is_floating_point:
            tensor = (tensor.clamp(0, 1) * 255).to(torch.uint8)
        else:
            tensor = tensor.clamp(0, 255).to(torch.uint8)

        return Image.fromarray(tensor.numpy()).convert("RGB")

    raise TypeError(f"Unsupported image type: {type(image)!r}")


def image_to_tensor(image: ImageInput) -> torch.Tensor:
    pil_image = load_rgb_pil_image(image)
    np_image = np.asarray(pil_image, dtype=np.float32) / 255.0
    return torch.from_numpy(np_image).permute(2, 0, 1).contiguous()


def resize_image_tensor(image_tensor: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(
        image_tensor.unsqueeze(0),
        size=size,
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)


def resize_mask_tensor(mask_tensor: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(
        mask_tensor.unsqueeze(0).unsqueeze(0).float(),
        size=size,
        mode="nearest",
    ).squeeze(0).squeeze(0).long()


def tensor_image_to_numpy(image_tensor: torch.Tensor) -> np.ndarray:
    image = image_tensor.detach().cpu().clamp(0, 1)
    return (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def colorize_mask(mask: torch.Tensor) -> np.ndarray:
    mask_cpu = mask.detach().cpu()
    h, w = mask_cpu.shape
    color_mask = torch.zeros((h, w, 3), dtype=torch.uint8)

    for class_id, color in SEGMENTATION_COLORS.items():
        color_mask[mask_cpu == class_id] = torch.tensor(color, dtype=torch.uint8)

    return color_mask.numpy()


def create_overlay(
    image_tensor: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 0.4,
) -> np.ndarray:
    image_np = tensor_image_to_numpy(image_tensor).astype(np.float32)
    color_mask = colorize_mask(mask).astype(np.float32)
    overlay = (1.0 - alpha) * image_np + alpha * color_mask
    return np.clip(overlay, 0, 255).astype(np.uint8)


def scale_boxes_to_original_size(
    boxes: torch.Tensor,
    resized_size: tuple[int, int],
    original_size: tuple[int, int],
) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes

    resized_h, resized_w = resized_size
    original_h, original_w = original_size

    scaled_boxes = boxes.clone()
    scaled_boxes[:, [0, 2]] *= original_w / resized_w
    scaled_boxes[:, [1, 3]] *= original_h / resized_h
    return scaled_boxes


def load_detection_model(
    checkpoint_path: str | Path = DET_CHECKPOINT_PATH,
    device: str | torch.device | None = None,
) -> tuple[torch.nn.Module, torch.device]:
    resolved_device = resolve_device(device)
    model = get_detection_model(DET_NUM_CLASSES).to(resolved_device)
    state_dict = torch.load(checkpoint_path, map_location=resolved_device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, resolved_device


def load_segmentation_model(
    checkpoint_path: str | Path = SEG_CHECKPOINT_PATH,
    device: str | torch.device | None = None,
) -> tuple[torch.nn.Module, torch.device]:
    resolved_device = resolve_device(device)
    model = SimpleUNet(num_classes=NUM_SEG_CLASSES).to(resolved_device)
    state_dict = torch.load(checkpoint_path, map_location=resolved_device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, resolved_device


@torch.no_grad()
def predict_detection(
    image: ImageInput,
    model: torch.nn.Module | None = None,
    device: str | torch.device | None = None,
    checkpoint_path: str | Path = DET_CHECKPOINT_PATH,
    image_size: tuple[int, int] = DETECTION_IMAGE_SIZE,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
) -> dict[str, Any]:
    if model is None:
        model, resolved_device = load_detection_model(checkpoint_path, device)
    else:
        resolved_device = resolve_inference_device(model, device)

    original_image_tensor = image_to_tensor(image)
    original_h, original_w = original_image_tensor.shape[1], original_image_tensor.shape[2]
    resized_image_tensor = resize_image_tensor(original_image_tensor, image_size)

    prediction = model([resized_image_tensor.to(resolved_device)])[0]

    boxes = prediction["boxes"].detach().cpu()
    labels = prediction["labels"].detach().cpu()
    scores = prediction["scores"].detach().cpu()

    keep = scores >= score_threshold
    boxes = boxes[keep]
    labels = labels[keep]
    scores = scores[keep]

    boxes = scale_boxes_to_original_size(boxes, image_size, (original_h, original_w))

    label_ids = [int(label.item()) for label in labels]
    label_names = [
        DETECTION_ID_TO_CATEGORY.get(label_id, f"class_{label_id}")
        for label_id in label_ids
    ]

    return {
        "image_size": {"height": original_h, "width": original_w},
        "boxes": boxes.tolist(),
        "labels": label_ids,
        "label_names": label_names,
        "scores": [float(score.item()) for score in scores],
        "score_threshold": score_threshold,
    }


@torch.no_grad()
def predict_segmentation(
    image: ImageInput,
    model: torch.nn.Module | None = None,
    device: str | torch.device | None = None,
    checkpoint_path: str | Path = SEG_CHECKPOINT_PATH,
    image_size: tuple[int, int] = SEGMENTATION_IMAGE_SIZE,
    return_visuals: bool = True,
) -> dict[str, Any]:
    if model is None:
        model, resolved_device = load_segmentation_model(checkpoint_path, device)
    else:
        resolved_device = resolve_inference_device(model, device)

    original_image_tensor = image_to_tensor(image)
    original_h, original_w = original_image_tensor.shape[1], original_image_tensor.shape[2]
    resized_image_tensor = resize_image_tensor(original_image_tensor, image_size)

    logits = model(resized_image_tensor.unsqueeze(0).to(resolved_device))
    resized_pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu()
    original_size_mask = resize_mask_tensor(resized_pred_mask, (original_h, original_w))

    class_ids = list(SEGMENTATION_ID_TO_CATEGORY.keys())
    class_names = [SEGMENTATION_ID_TO_CATEGORY[class_id] for class_id in class_ids]

    result: dict[str, Any] = {
        "image_size": {"height": original_h, "width": original_w},
        "mask": original_size_mask.numpy().astype(np.uint8),
        "class_ids": class_ids,
        "class_names": class_names,
    }

    if return_visuals:
        result["color_mask"] = colorize_mask(original_size_mask)
        result["overlay"] = create_overlay(original_image_tensor, original_size_mask)

    return result


class PerceptionInference:
    def __init__(
        self,
        detection_checkpoint_path: str | Path = DET_CHECKPOINT_PATH,
        segmentation_checkpoint_path: str | Path = SEG_CHECKPOINT_PATH,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.detection_model, _ = load_detection_model(
            checkpoint_path=detection_checkpoint_path,
            device=self.device,
        )
        self.segmentation_model, _ = load_segmentation_model(
            checkpoint_path=segmentation_checkpoint_path,
            device=self.device,
        )

    def predict_det(
        self,
        image: ImageInput,
        score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    ) -> dict[str, Any]:
        return predict_detection(
            image=image,
            model=self.detection_model,
            device=self.device,
            score_threshold=score_threshold,
        )

    def predict_seg(
        self,
        image: ImageInput,
        return_visuals: bool = True,
    ) -> dict[str, Any]:
        return predict_segmentation(
            image=image,
            model=self.segmentation_model,
            device=self.device,
            return_visuals=return_visuals,
        )


if __name__ == "__main__":
    print("Run from repo root with:")
    print("python -m app.inference")