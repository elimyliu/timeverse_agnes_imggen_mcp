"""
测试 Agnes Image API 客户端
"""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest
import httpx

from timeverse_agnes_imggen_mcp.agnes_client import (
    AgnesImageClient,
    AgnesAPIError,
    AgnesAuthError,
    AgnesRateLimitError,
)
from timeverse_agnes_imggen_mcp.models import (
    ImageGenerationRequest,
    ImageGenerationResponse,
    ImageObject,
    GenerationUsage,
)


# ── Fixtures ───────────────────────────────────────────────


@pytest.fixture
def mock_api_key() -> str:
    """模拟 API Key"""
    return "test-api-key-12345"


@pytest.fixture
def client(mock_api_key: str) -> AgnesImageClient:
    """创建一个测试客户端"""
    return AgnesImageClient(
        api_key=mock_api_key,
        base_url="https://apihub.agnes-ai.com/v1/",
        timeout=30,
    )


# ── 初始化测试 ───────────────────────────────────────────


def test_init_with_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    """测试通过环境变量初始化"""
    monkeypatch.setenv("AGNES_API_KEY", "env-key-67890")
    client = AgnesImageClient()
    assert client.api_key == "env-key-67890"


def test_init_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """测试未设置 API Key 时抛出异常"""
    monkeypatch.delenv("AGNES_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API Key 未设置"):
        AgnesImageClient(api_key=None)


def test_init_custom_url(mock_api_key: str) -> None:
    """测试自定义 URL"""
    client = AgnesImageClient(
        api_key=mock_api_key,
        base_url="https://custom-api.example.com/v1/",
    )
    assert "custom-api.example.com" in client.base_url


# ── 请求构建测试 ─────────────────────────────────────────


def test_build_headers(client: AgnesImageClient) -> None:
    """测试请求头构建"""
    headers = client._build_headers()
    assert headers["Authorization"] == "Bearer test-api-key-12345"
    assert headers["Content-Type"] == "application/json"
    assert "User-Agent" in headers


@patch("timeverse_agnes_imggen_mcp.agnes_client.AgnesImageClient._call_api")
def test_generate_image_with_defaults(mock_call: MagicMock, client: AgnesImageClient) -> None:
    """测试文生图默认参数"""
    mock_call.return_value = ImageGenerationResponse(
        created=1700000000,
        data=[ImageObject(url="https://example.com/image.png")],
    )

    response = client.generate_image(prompt="a cute cat")

    # 验证调用参数
    call_args = mock_call.call_args[0][0]
    assert isinstance(call_args, ImageGenerationRequest)
    assert call_args.prompt == "a cute cat"
    assert call_args.model == "agnes-image-2.0-flash"
    assert call_args.n == 1

    # 验证响应
    assert len(response.data) == 1
    assert response.data[0].url == "https://example.com/image.png"


@patch("timeverse_agnes_imggen_mcp.agnes_client.AgnesImageClient._call_api")
def test_generate_image_custom_params(mock_call: MagicMock, client: AgnesImageClient) -> None:
    """测试文生图自定义参数"""
    mock_call.return_value = ImageGenerationResponse(
        created=1700000000,
        data=[ImageObject(url="https://example.com/img.png")],
    )

    response = client.generate_image(
        prompt="beautiful landscape",
        negative_prompt="ugly, blurry",
        size="1920x1080",
        quality="hd",
        n=2,
        prompt_enhance=True,
        seed=42,
    )

    call_args = mock_call.call_args[0][0]
    assert call_args.prompt == "beautiful landscape"
    assert call_args.negative_prompt == "ugly, blurry"
    assert call_args.size == "1920x1080"
    assert call_args.quality == "hd"
    assert call_args.n == 2
    assert call_args.prompt_enhance is True
    assert call_args.seed == 42


@patch("timeverse_agnes_imggen_mcp.agnes_client.AgnesImageClient._call_api")
def test_generate_from_image(mock_call: MagicMock, client: AgnesImageClient) -> None:
    """测试图生图"""
    mock_call.return_value = ImageGenerationResponse(
        created=1700000000,
        data=[ImageObject(url="https://example.com/new.png")],
    )

    response = client.generate_from_image(
        prompt="make it oil painting style",
        image_url="https://example.com/ref.png",
        image_weight=1.5,
    )

    call_args = mock_call.call_args[0][0]
    assert call_args.prompt == "make it oil painting style"
    assert call_args.image_url == "https://example.com/ref.png"
    assert call_args.image_weight == 1.5


# ── 错误处理测试 ─────────────────────────────────────────


def test_parse_error_with_error_field(client: AgnesImageClient) -> None:
    """测试错误响应解析"""
    response = MagicMock(spec=httpx.Response)
    response.json.return_value = {
        "error": {
            "code": "invalid_api_key",
            "message": "Invalid API key provided.",
            "type": "authentication_error",
        }
    }

    error = client._parse_error(response)
    assert error is not None
    assert error.error["code"] == "invalid_api_key"
    assert error.error["type"] == "authentication_error"


def test_parse_error_invalid_json(client: AgnesImageClient) -> None:
    """测试解析无效 JSON"""
    response = MagicMock(spec=httpx.Response)
    response.json.side_effect = ValueError("Invalid JSON")

    error = client._parse_error(response)
    assert error is None


@patch("timeverse_agnes_imggen_mcp.agnes_client.AgnesImageClient._client")
def test_http_401_auth_error(mock_client: MagicMock, client: AgnesImageClient) -> None:
    """测试 401 认证错误"""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 401
    mock_response.json.return_value = {
        "error": {"code": "invalid_api_key", "message": "Invalid API key", "type": "auth_error"}
    }
    mock_client.post.return_value = mock_response

    with pytest.raises(AgnesAuthError, match="API Key 无效"):
        client._call_api(ImageGenerationRequest(prompt="test"))


@patch("timeverse_agnes_imggen_mcp.agnes_client.AgnesImageClient._client")
def test_http_429_rate_limit(mock_client: MagicMock, client: AgnesImageClient) -> None:
    """测试 429 频率限制"""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 429
    mock_response.json.return_value = {
        "error": {"code": "rate_limit_exceeded", "message": "Too many requests", "type": "rate_limit"}
    }
    mock_client.post.return_value = mock_response

    with pytest.raises(AgnesRateLimitError, match="请求频率超限"):
        client._call_api(ImageGenerationRequest(prompt="test"))


@patch("timeverse_agnes_imggen_mcp.agnes_client.AgnesImageClient._client")
def test_http_500_server_error(mock_client: MagicMock, client: AgnesImageClient) -> None:
    """测试 500 服务端错误"""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 500
    mock_response.json.return_value = {
        "error": {"code": "server_error", "message": "Internal server error", "type": "server_error"}
    }
    mock_client.post.return_value = mock_response

    with pytest.raises(AgnesAPIError, match="API 返回错误"):
        client._call_api(ImageGenerationRequest(prompt="test"))


# ── 成功响应解析测试 ────────────────────────────────────


@patch("timeverse_agnes_imggen_mcp.agnes_client.AgnesImageClient._client")
def test_success_response(mock_client: MagicMock, client: AgnesImageClient) -> None:
    """测试成功响应解析"""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "created": 1700000000,
        "data": [
            {"url": "https://example.com/img1.png", "revised_prompt": "A beautiful cat in a garden"},
        ],
        "usage": {
            "prompt_tokens": 100,
            "total_tokens": 500,
        },
    }
    mock_client.post.return_value = mock_response

    response = client._call_api(ImageGenerationRequest(prompt="a cat"))

    assert response.created == 1700000000
    assert len(response.data) == 1
    assert response.data[0].url == "https://example.com/img1.png"
    assert response.data[0].revised_prompt == "A beautiful cat in a garden"
    assert response.usage is not None
    assert response.usage.prompt_tokens == 100
    assert response.usage.total_tokens == 500


@patch("timeverse_agnes_imggen_mcp.agnes_client.AgnesImageClient._client")
def test_success_response_no_usage(mock_client: MagicMock, client: AgnesImageClient) -> None:
    """测试无用量信息的响应"""
    mock_response = MagicMock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "created": 1700000000,
        "data": [
            {"url": "https://example.com/img1.png"},
            {"url": "https://example.com/img2.png"},
        ],
    }
    mock_client.post.return_value = mock_response

    response = client._call_api(ImageGenerationRequest(prompt="two cats", n=2))

    assert len(response.data) == 2
    assert response.usage is None


# ── 上下文管理器测试 ─────────────────────────────────────


def test_context_manager(mock_api_key: str) -> None:
    """测试上下文管理器"""
    with AgnesImageClient(api_key=mock_api_key) as client:
        assert client.api_key == mock_api_key


def test_close(mock_api_key: str) -> None:
    """测试手动关闭"""
    client = AgnesImageClient(api_key=mock_api_key)
    client.close()
    # 再次关闭不应该报错
    client.close()
