"""
Agnes Image API 配置模块

从环境变量加载配置，支持 .env 文件。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Settings:
    """应用配置"""

    # Agnes API 配置
    AGNES_API_KEY: str = field(
        default_factory=lambda: os.getenv("AGNES_API_KEY", "")
    )
    AGNES_API_BASE_URL: str = field(
        default_factory=lambda: os.getenv(
            "AGNES_API_BASE_URL",
            "https://apihub.agnes-ai.com/v1",
        )
    )
    AGNES_MODEL: str = field(
        default_factory=lambda: os.getenv(
            "AGNES_MODEL",
            "agnes-image-2.0-flash",
        )
    )

    # HTTP 客户端配置
    HTTP_TIMEOUT: int = field(
        default_factory=lambda: int(os.getenv("HTTP_TIMEOUT", "120"))
    )
    MAX_RETRIES: int = field(
        default_factory=lambda: int(os.getenv("MAX_RETRIES", "3"))
    )

    # MCP 服务器配置
    SERVER_NAME: str = "timeverse-agnes-imggen"
    SERVER_VERSION: str = "0.1.0"

    # 本地开发
    DEBUG: bool = field(
        default_factory=lambda: os.getenv("DEBUG", "false").lower() == "true"
    )

    @property
    def is_configured(self) -> bool:
        """检查 API Key 是否已配置"""
        return bool(self.AGNES_API_KEY)

    def validate(self) -> None:
        """验证配置是否完整"""
        if not self.AGNES_API_KEY:
            raise ValueError(
                "AGNES_API_KEY 环境变量未设置。"
                "请设置 AGNES_API_KEY 或创建 .env 文件。"
            )


# 全局配置实例
settings = Settings()


def get_settings() -> Settings:
    """获取全局配置实例"""
    return settings
