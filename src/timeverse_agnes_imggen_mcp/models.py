"""
Agnes Image API 的 Pydantic 数据模型定义
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── 请求模型 ─────────────────────────────────────────────


class AgnesModel(str, Enum):
    """支持的 Agnes 图片生成模型"""
    FLASH_2_0 = "agnes-image-2.0-flash"
    FLASH_2_1 = "agnes-image-2.1-flash"


class ImageSize(str, Enum):
    """支持的图片尺寸"""
    SQUARE = "1024x1024"
    LANDSCAPE = "1280x720"
    PORTRAIT = "720x1280"
    WIDESCREEN = "1920x1080"


class ImageQuality(str, Enum):
    """图片质量"""
    STANDARD = "standard"
    HD = "hd"


class ImageGenerationRequest(BaseModel):
    """文生图 / 图生图请求体"""
    model: str = Field(
        default=AgnesModel.FLASH_2_0.value,
        description="模型名称，可选：agnes-image-2.0-flash（默认）、agnes-image-2.1-flash",
    )
    prompt: str = Field(
        ...,
        description="文本描述，用于生成图片的内容描述",
        max_length=4000,
    )
    negative_prompt: Optional[str] = Field(
        default=None,
        description="负面提示词，描述不希望出现的内容",
        max_length=1000,
    )
    image_url: Optional[str] = Field(
        default=None,
        description="参考图片 URL，用于图生图模式",
    )
    image_weight: Optional[float] = Field(
        default=None,
        description="参考图片影响权重 0.0-2.0，默认 1.0",
        ge=0.0,
        le=2.0,
    )
    size: Optional[str] = Field(
        default=None,
        description="图片尺寸，默认 1024x1024",
    )
    quality: Optional[str] = Field(
        default=None,
        description="图片质量：standard 或 hd",
    )
    n: Optional[int] = Field(
        default=1,
        description="生成图片数量 1-4",
        ge=1,
        le=4,
    )
    prompt_enhance: Optional[bool] = Field(
        default=None,
        description="是否启用提示词增强",
    )
    seed: Optional[int] = Field(
        default=None,
        description="随机种子，用于复现结果",
        ge=0,
        le=9999999999,
    )


# ── 响应模型 ─────────────────────────────────────────────


class ImageObject(BaseModel):
    """单张图片信息"""
    url: str = Field(..., description="图片 URL")
    revised_prompt: Optional[str] = Field(
        default=None,
        description="优化后的提示词（如果启用了 prompt_enhance）",
    )


class GenerationUsage(BaseModel):
    """用量信息"""
    prompt_tokens: int = Field(default=0, description="提示词消耗 token 数")
    total_tokens: int = Field(default=0, description="总消耗 token 数")


class ImageGenerationResponse(BaseModel):
    """图片生成响应"""
    created: int = Field(..., description="创建时间戳")
    data: list[ImageObject] = Field(..., description="生成的图片列表")
    usage: Optional[GenerationUsage] = Field(default=None, description="用量信息")


# ── 错误模型 ─────────────────────────────────────────────


class ImageAPIError(BaseModel):
    """API 错误响应"""
    error: dict = Field(..., description="错误详情")
    """
    错误结构示例:
    {
        "code": "invalid_api_key",
        "message": "Invalid API key provided.",
        "type": "authentication_error"
    }
    """
