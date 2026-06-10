"""健康检查接口。"""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check() -> dict:
    """返回服务状态。"""
    return {"status": "ok", "service": "mathai-latex-backend"}
