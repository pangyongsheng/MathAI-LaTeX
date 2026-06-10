"""标注接口 - 接收前端标注数据并保存。"""

from fastapi import APIRouter, HTTPException

from app.schemas.annotate import AnnotateRequest, AnnotateResponse
from app.services.annotation_service import save_annotation

router = APIRouter(tags=["annotate"])


@router.post("/annotate", response_model=AnnotateResponse)
async def annotate(req: AnnotateRequest) -> AnnotateResponse:
    """
    保存一条标注（每条用 UUID 唯一标识，不覆盖）。
    - 图片: dataURL → 解码为 PNG → 存到 data/annotations/images/{uuid}.png
    - 记录: 追加到 data/annotations/labels.jsonl
    """
    try:
        # 前端发的 `id` 字段是 formula_id（公式本身在 prompts.yaml 里的 id）
        # 服务端内部用 UUID 重新生成 sample_id
        result = save_annotation(req.id, req.label, req.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"保存失败: {e!s}")

    return AnnotateResponse(**result)
