"""
数据模型单元测试
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from timeverse_agnes_imggen_mcp.models import (
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageObject,
    ImageAPIError,
    GenerationUsage,
)


class TestImageGenerationRequest:
    """测试图片生成请求模型"""

    def test_minimal_request(self):
        """测试最小请求（只有必填字段）"""
        req = ImageGenerationRequest(prompt="一只猫")
        assert req.prompt == "一只猫"
        assert req.model == "agnes-image-2.0-flash"
        assert req.n == 1
        assert req.image_url is None

    def test_full_request(self):
        """测试完整请求（所有字段）"""
        req = ImageGenerationRequest(
            prompt="一只猫",
            model="agnes-image-2.0-flash",
            negative_prompt="模糊的，丑陋的",
            size="1024x1024",
            quality="hd",
            n=4,
            prompt_enhance=True,
            seed=12345,
        )
        assert req.prompt == "一只猫"
        assert req.n == 4
        assert req.size == "1024x1024"
        assert req.quality == "hd"
        assert req.seed == 12345

    def test_missing_prompt(self):
        """测试缺少必填字段 prompt"""
        with pytest.raises(ValidationError):
            ImageGenerationRequest()

    def test_invalid_n_range(self):
        """测试 n 超出范围"""
        with pytest.raises(ValidationError):
            ImageGenerationRequest(prompt="cat", n=5)
        with pytest.raises(ValidationError):
            ImageGenerationRequest(prompt="cat", n=0)

    def test_image_weight_range(self):
        """测试 image_weight 范围"""
        req = ImageGenerationRequest(prompt="cat", image_weight=1.0)
        assert req.image_weight == 1.0

        with pytest.raises(ValidationError):
            ImageGenerationRequest(prompt="cat", image_weight=-0.1)
        with pytest.raises(ValidationError):
            ImageGenerationRequest(prompt="cat", image_weight=2.1)

    def test_seed_range(self):
        """测试 seed 范围"""
        req = ImageGenerationRequest(prompt="cat", seed=0)
        assert req.seed == 0

        req = ImageGenerationRequest(prompt="cat", seed=9999999999)
        assert req.seed == 9999999999

        with pytest.raises(ValidationError):
            ImageGenerationRequest(prompt="cat", seed=-1)
        with pytest.raises(ValidationError):
            ImageGenerationRequest(prompt="cat", seed=10000000000)

    def test_serialization_excludes_none(self):
        """测试序列化时排除 None 字段"""
        req = ImageGenerationRequest(prompt="cat")
        data = req.model_dump(exclude_none=True)
        assert "prompt" in data
        assert "negative_prompt" not in data
        assert "seed" not in data
        assert "model" in data  # 默认值不为 None


class TestImageObject:
    """测试图片对象模型"""

    def test_required_url(self):
        """测试必填字段 url"""
        obj = ImageObject(url="https://example.com/image.png")
        assert obj.url == "https://example.com/image.png"
        assert obj.revised_prompt is None

    def test_revised_prompt(self):
        """测试 revised_prompt 字段"""
        obj = ImageObject(url="https://example.com/image.png", revised_prompt="a cat")
        assert obj.revised_prompt == "a cat"


class TestGenerationUsage:
    """测试用量信息模型"""

    def test_default_values(self):
        usage = GenerationUsage()
        assert usage.prompt_tokens == 0
        assert usage.total_tokens == 0

    def test_full_usage(self):
        usage = GenerationUsage(prompt_tokens=100, total_tokens=500)
        assert usage.prompt_tokens == 100
        assert usage.total_tokens == 500


class TestImageGenerationResponse:
    """测试图片生成响应模型"""

    def test_minimal_response(self):
        """测试最小响应"""
        data = [
            {"url": "https://example.com/img1.png"},
            {"url": "https://example.com/img2.png"},
        ]
        response = ImageGenerationResponse(created=1234567890, data=data)
        assert response.created == 1234567890
        assert len(response.data) == 2
        assert response.data[0].url == "https://example.com/img1.png"
        assert response.usage is None

    def test_response_with_usage(self):
        """测试带用量信息的响应"""
        data = [{"url": "https://example.com/img1.png"}]
        usage = {"prompt_tokens": 50, "total_tokens": 200}
        response = ImageGenerationResponse(
            created=1234567890,
            data=data,
            usage=usage,
        )
        assert response.usage is not None
        assert response.usage.total_tokens == 200


class TestImageAPIError:
    """测试 API 错误模型"""

    def test_error_response(self):
        """测试错误响应"""
        err = ImageAPIError(
            error={
                "code": "invalid_api_key",
                "message": "Invalid API key provided.",
                "type": "authentication_error",
            }
        )
        assert err.error["code"] == "invalid_api_key"
        assert err.error["type"] == "authentication_error"
