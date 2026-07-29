"""推理接口（Python ONNX Runtime 后端）。"""

import base64
import io

from fastapi import APIRouter, HTTPException
from PIL import Image

from app.schemas.predict import PredictRequest, PredictResponse
from app.services.inference_service import get_inference_service

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest) -> PredictResponse:
    """接 PNG dataURL → PIL Image → ONNX Runtime 推理 → 返回 LaTeX（数字）。"""
    # 1. 解码 dataURL（格式 "data:image/png;base64,...."）
    try:
        header, b64 = req.image.split(",", 1)
    except ValueError as e:
        raise HTTPException(status_code=400, detail="image 必须是 dataURL 格式") from e
    try:
        image_bytes = base64.b64decode(b64)
    except Exception as e:
        raise HTTPException(status_code=400, detail="image base64 解码失败") from e

    # 2. 解码 PNG
    try:
        pil_image = Image.open(io.BytesIO(image_bytes))
    except Exception as e:
        raise HTTPException(status_code=400, detail="image PNG 解码失败") from e

    # 3. 推理
    try:
        service = get_inference_service()
        latex, confidence, _probs = service.predict(pil_image)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"推理失败: {e}") from e

    return PredictResponse(latex=latex, confidence=confidence, source="onnx-runtime")