"""
Agnes Image 2.0 Flash API 客户端
封装与 Agnes API 的 HTTP 通信
"""

from __future__ import annotations

import os
import time
import logging
from typing import Optional
from urllib.parse import urljoin

import httpx

from .config import get_settings
from .models import (
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageAPIError,
)

logger = logging.getLogger(__name__)

# ── 常量 ─────────────────────────────────────────────────

DEFAULT_BASE_URL = "https://apihub.agnes-ai.com/v1/"
DEFAULT_TIMEOUT_SECONDS = 120.0


# ── 自定义异常 ────────────────────────────────────────────


class AgnesAPIError(Exception):
    """Agnes API 调用异常"""

    def __init__(
        self,
        message: str,
        status_code: Optional[int] = None,
        api_error: Optional[ImageAPIError] = None,
    ):
        self.message = message
        self.status_code = status_code
        self.api_error = api_error
        super().__init__(self.message)

    def __str__(self) -> str:
        parts = [f"AgnesAPIError: {self.message}"]
        if self.status_code is not None:
            parts.append(f"[HTTP {self.status_code}]")
        if self.api_error:
            err = self.api_error.error
            parts.append(
                f"code={err.get('code', 'N/A')}, "
                f"type={err.get('type', 'N/A')}"
            )
        return " | ".join(parts)


class AgnesAuthError(AgnesAPIError):
    """认证错误（API Key 无效）"""
    pass


class AgnesRateLimitError(AgnesAPIError):
    """请求频率限制"""
    pass


# ── 客户端 ────────────────────────────────────────────────


class AgnesImageClient:
    """
    Agnes Image 2.0 Flash API 客户端

    支持文生图、图生图、多图合成等功能。
    使用 API Key 进行认证（Bearer Token）。
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
    ):
        """
        初始化客户端

        Args:
            api_key: Agnes API Key，默认从环境变量 AGNES_API_KEY 读取
            base_url: API 基础地址
            timeout: HTTP 请求超时时间（秒）
        """
        settings = get_settings()
        self.api_key = api_key or settings.agnes_api_key or os.getenv("AGNES_API_KEY")

        if not self.api_key:
            raise ValueError(
                "API Key 未设置。请通过参数 api_key 传入，"
                "或设置 AGNES_API_KEY 环境变量。"
            )

        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = timeout

        # HTTP 客户端（自动重试 1 次）
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout),
            headers=self._build_headers(),
            transport=httpx.HTTPTransport(retries=1),
        )

    def _build_headers(self) -> dict:
        """构建请求头"""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "timeverse-agnes-imggen-mcp/0.1.0",
        }

    # ── 公共方法 ───────────────────────────────────────────

    def generate_image(
        self,
        prompt: str,
        *,
        negative_prompt: Optional[str] = None,
        image_url: Optional[str] = None,
        image_weight: Optional[float] = None,
        size: Optional[str] = None,
        quality: Optional[str] = None,
        n: int = 1,
        prompt_enhance: Optional[bool] = None,
        seed: Optional[int] = None,
        model: str = "agnes-image-2.0-flash",
    ) -> ImageGenerationResponse:
        """
        生成图片（文生图 / 图生图）

        Args:
            prompt: 图片描述文本
            negative_prompt: 负面提示词
            image_url: 参考图片 URL（图生图模式）
            image_weight: 参考图片权重 0.0-2.0
            size: 图片尺寸，如 "1024x1024"
            quality: 图片质量 "standard" 或 "hd"
            n: 生成数量 1-4
            prompt_enhance: 是否启用提示词增强
            seed: 随机种子
            model: 模型名称

        Returns:
            ImageGenerationResponse 对象

        Raises:
            AgnesAuthError: API Key 无效
            AgnesRateLimitError: 请求频率超限
            AgnesAPIError: 其他 API 错误
        """
        request = ImageGenerationRequest(
            model=model,
            prompt=prompt,
            negative_prompt=negative_prompt,
            image_url=image_url,
            image_weight=image_weight,
            size=size,
            quality=quality,
            n=n,
            prompt_enhance=prompt_enhance,
            seed=seed,
        )

        return self._call_api(request)

    def generate_from_image(
        self,
        prompt: str,
        image_url: str,
        *,
        model: str = "agnes-image-2.0-flash",
        image_weight: Optional[float] = None,
        size: Optional[str] = None,
        quality: Optional[str] = None,
        n: int = 1,
        prompt_enhance: Optional[bool] = None,
        seed: Optional[int] = None,
    ) -> ImageGenerationResponse:
        """
        图生图：基于参考图片生成新图片

        Args:
            prompt: 图片描述文本
            image_url: 参考图片 URL
            model: 模型名称，可选 agnes-image-2.0-flash 或 agnes-image-2.1-flash
            image_weight: 参考图片权重 0.0-2.0
            size: 图片尺寸
            quality: 图片质量
            n: 生成数量
            prompt_enhance: 是否启用提示词增强
            seed: 随机种子

        Returns:
            ImageGenerationResponse 对象
        """
        return self.generate_image(
            prompt=prompt,
            model=model,
            image_url=image_url,
            image_weight=image_weight,
            size=size,
            quality=quality,
            n=n,
            prompt_enhance=prompt_enhance,
            seed=seed,
        )

    # ── 内部方法 ───────────────────────────────────────────

    def _call_api(self, request: ImageGenerationRequest) -> ImageGenerationResponse:
        """
        调用 Agnes Image API

        Args:
            request: 图片生成请求

        Returns:
            图片生成响应

        Raises:
            AgnesAuthError: 认证失败
            AgnesRateLimitError: 频率限制
            AgnesAPIError: 其他错误
        """
        endpoint = "images/generations"
        url = urljoin(self.base_url, endpoint)

        payload = request.model_dump(exclude_none=True)

        logger.debug(
            "Calling Agnes API: %s | prompt=%s... | n=%d",
            url,
            request.prompt[:50],
            request.n,
        )

        try:
            response = self._client.post(endpoint, json=payload)
        except httpx.TimeoutException as exc:
            raise AgnesAPIError(
                message=f"请求超时（{self.timeout}s）",
                status_code=None,
            ) from exc
        except httpx.HTTPError as exc:
            raise AgnesAPIError(
                message=f"HTTP 请求失败: {exc}",
                status_code=None,
            ) from exc

        # ── 错误处理 ──
        if response.status_code == 401:
            err = self._parse_error(response)
            raise AgnesAuthError(
                message="API Key 无效或未授权",
                status_code=401,
                api_error=err,
            )
        elif response.status_code == 429:
            err = self._parse_error(response)
            raise AgnesRateLimitError(
                message="请求频率超限，请稍后重试",
                status_code=429,
                api_error=err,
            )
        elif response.status_code >= 400:
            err = self._parse_error(response)
            raise AgnesAPIError(
                message=f"API 返回错误: {response.status_code}",
                status_code=response.status_code,
                api_error=err,
            )

        # ── 成功响应 ──
        data = response.json()
        return ImageGenerationResponse(**data)

    @staticmethod
    def _parse_error(response: httpx.Response) -> Optional[ImageAPIError]:
        """解析错误响应"""
        try:
            data = response.json()
            if "error" in data:
                return ImageAPIError(error=data["error"])
        except Exception:
            pass
        return None

    def close(self) -> None:
        """关闭 HTTP 客户端"""
        self._client.close()

    def __enter__(self) -> AgnesImageClient:
        return self

    def __exit__(self, *args) -> None:
        self.close()
