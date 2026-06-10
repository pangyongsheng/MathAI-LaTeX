"""标注相关 schema。"""

from datetime import datetime

from pydantic import BaseModel, Field


class AnnotateRequest(BaseModel):
    """标注提交请求。"""

    id: str = Field(..., description="公式 ID，对应 prompts.yaml")
    label: str = Field(..., description="LaTeX 公式字符串")
    image: str = Field(..., description="PNG dataURL，base64 编码")


class AnnotateResponse(BaseModel):
    """标注提交响应。"""

    ok: bool
    id: str = Field(..., description="本条标注的 UUID（唯一）")
    formula_id: str = Field(..., description="公式 ID（对应 prompts.yaml）")
    path: str = Field(..., description="图片相对路径")
    saved_at: datetime
