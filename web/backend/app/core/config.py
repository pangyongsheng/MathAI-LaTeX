"""后端配置（从环境变量 / .env 文件读取）。"""

from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """应用配置 - 单一来源。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # 应用元信息
    app_name: str = "mathai-latex-backend"
    app_version: str = "0.1.0"
    app_env: str = "development"
    app_description: str = "手写数学公式识别 - 后端 API"

    # 服务
    backend_host: str = "127.0.0.1"
    backend_port: int = 8000

    # CORS - 允许的来源（逗号分隔字符串）
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    # 日志
    log_level: str = "INFO"

    # 模型与数据路径（相对于项目根）
    model_dir: str = "outputs/checkpoints"
    data_dir: str = "data"

    @property
    def cors_origins_list(self) -> List[str]:
        """把逗号分隔的字符串转成列表。"""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """获取配置单例。"""
    return Settings()
