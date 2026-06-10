"""推理相关 schema。"""

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """推理请求。"""

    image: str = Field(..., description="PNG dataURL，base64 编码")


class PredictResponse(BaseModel):
    """推理响应。"""

    latex: str = Field(..., description="识别出的 LaTeX 字符串")
    confidence: float = Field(..., description="置信度 0-1")
    source: str = Field(default="python", description="推理来源标识")
