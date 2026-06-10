"""推理接口（Python TF 模型，调试用） - 当前为 stub。"""

from fastapi import APIRouter

from app.schemas.predict import PredictRequest, PredictResponse

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest) -> PredictResponse:
    """
    Python TF 模型推理（debug 模式用）。
    当前为 stub - 等 Phase 1 模型训练完成后接入。
    """
    # TODO: Phase 1 完成后接入真实模型
    # 1. 解码 image dataURL → numpy
    # 2. 预处理：resize / 归一化
    # 3. model.predict()
    # 4. decode 为 LaTeX
    return PredictResponse(
        latex=r"\text{[Python 模型未就位]}",
        confidence=0.0,
        source="python-stub",
    )
