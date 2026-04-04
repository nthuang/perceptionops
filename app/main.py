from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, Response
from PIL import Image

from app.config import DEFAULT_SCORE_THRESHOLD
from app.inference import PerceptionInference


def _ensure_image_content_type(upload: UploadFile) -> None:
    if upload.content_type is None or not upload.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")


async def _read_upload_as_pil(upload: UploadFile) -> Image.Image:
    _ensure_image_content_type(upload)

    data = await upload.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Failed to decode image.") from exc


def _png_bytes_from_array(image_array: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image_array).save(buffer, format="PNG")
    return buffer.getvalue()


def _file_payload(upload: UploadFile) -> dict[str, Any]:
    return {
        "filename": upload.filename,
        "content_type": upload.content_type,
    }


def _build_segmentation_summary(result: dict[str, Any]) -> dict[str, Any]:
    mask = np.array(result["mask"], dtype=np.uint8)
    total_pixels = int(mask.size)

    classes = []
    for class_id, class_name in zip(result["class_ids"], result["class_names"]):
        pixel_count = int((mask == class_id).sum())
        pixel_ratio = float(pixel_count / total_pixels) if total_pixels > 0 else 0.0

        classes.append(
            {
                "class_id": int(class_id),
                "class_name": class_name,
                "pixel_count": pixel_count,
                "pixel_ratio": pixel_ratio,
            }
        )

    return {
        "image_size": result["image_size"],
        "total_pixels": total_pixels,
        "classes": classes,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.perception = PerceptionInference()
    yield
    app.state.perception = None


app = FastAPI(
    title="PerceptionOps API",
    version="0.1.0",
    description="Road-scene perception API for BDD100K detection and drivable-area segmentation.",
    lifespan=lifespan,
)


@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "name": "PerceptionOps API",
        "version": "0.1.0",
        "endpoints": {
            "health": "/health",
            "detection": "/predict/detection",
            "segmentation": "/predict/segmentation",
            "segmentation_summary": "/predict/segmentation/summary",
            "segmentation_overlay_png": "/predict/segmentation/overlay",
            "segmentation_mask_png": "/predict/segmentation/mask",
        },
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/favicon.ico")
async def favicon() -> Response:
    return Response(status_code=204)


@app.post("/predict/detection")
async def predict_detection(
    file: UploadFile = File(...),
    score_threshold: float = Form(DEFAULT_SCORE_THRESHOLD),
) -> JSONResponse:
    if not 0.0 <= score_threshold <= 1.0:
        raise HTTPException(status_code=400, detail="score_threshold must be between 0.0 and 1.0.")

    image = await _read_upload_as_pil(file)
    result = app.state.perception.predict_det(image=image, score_threshold=score_threshold)

    return JSONResponse(
        content={
            **_file_payload(file),
            **result,
        }
    )


@app.post("/predict/segmentation")
async def predict_segmentation(
    file: UploadFile = File(...),
    include_mask: bool = Form(False),
) -> JSONResponse:
    image = await _read_upload_as_pil(file)
    result = app.state.perception.predict_seg(image=image, return_visuals=False)

    response: dict[str, Any] = {
        **_file_payload(file),
        "image_size": result["image_size"],
        "class_ids": result["class_ids"],
        "class_names": result["class_names"],
    }

    if include_mask:
        response["mask"] = result["mask"].tolist()

    return JSONResponse(content=response)


@app.post("/predict/segmentation/summary")
async def predict_segmentation_summary(file: UploadFile = File(...)) -> JSONResponse:
    image = await _read_upload_as_pil(file)
    result = app.state.perception.predict_seg(image=image, return_visuals=False)

    return JSONResponse(
        content={
            **_file_payload(file),
            **_build_segmentation_summary(result),
        }
    )


@app.post("/predict/segmentation/overlay")
async def predict_segmentation_overlay(file: UploadFile = File(...)) -> Response:
    image = await _read_upload_as_pil(file)
    result = app.state.perception.predict_seg(image=image, return_visuals=True)
    overlay_png = _png_bytes_from_array(result["overlay"])

    return Response(
        content=overlay_png,
        media_type="image/png",
        headers={"Content-Disposition": 'inline; filename="segmentation_overlay.png"'},
    )


@app.post("/predict/segmentation/mask")
async def predict_segmentation_mask(file: UploadFile = File(...)) -> Response:
    image = await _read_upload_as_pil(file)
    result = app.state.perception.predict_seg(image=image, return_visuals=True)
    mask_png = _png_bytes_from_array(result["color_mask"])

    return Response(
        content=mask_png,
        media_type="image/png",
        headers={"Content-Disposition": 'inline; filename="segmentation_mask.png"'},
    )