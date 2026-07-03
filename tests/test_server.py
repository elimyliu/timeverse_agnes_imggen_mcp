"""
MCP Server 处理器单元测试

直接测试 server.py 中的 _handle_* 顶层函数（这些是真正干活的 handler），
不依赖 MCP Server 内部装饰器/闭包结构。
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from timeverse_agnes_imggen_mcp.server import (
    _build_image_response,
    _handle_generate_from_image,
    _handle_generate_image,
    _handle_ping,
)


# ── Fixtures ───────────────────────────────────────────────


@pytest.fixture
def mock_client() -> MagicMock:
    """模拟 AgnesImageClient"""
    client = MagicMock()
    # 默认 generate_image 返回一个成功的响应
    client.generate_image.return_value = _build_mock_response(
        data=[
            {"url": "https://example.com/image1.png", "revised_prompt": None},
            {"url": "https://example.com/image2.png", "revised_prompt": "优化的描述"},
        ],
        created=1700000000,
        with_usage=True,
    )
    client.generate_from_image.return_value = _build_mock_response(
        data=[{"url": "https://example.com/image.png", "revised_prompt": None}],
        created=1700000000,
        with_usage=False,
    )
    return client


def _build_mock_response(data: list[dict], created: int, with_usage: bool) -> MagicMock:
    """构造一个 mock 的 ImageGenerationResponse"""
    resp = MagicMock()
    resp.data = [MagicMock(**item) for item in data]
    resp.created = created
    if with_usage:
        resp.usage = MagicMock(prompt_tokens=50, total_tokens=100)
    else:
        resp.usage = None
    return resp


# ── ping 测试 ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_handle_ping_success(mock_client: MagicMock) -> None:
    """测试 ping 成功"""
    result = await _handle_ping(mock_client)

    assert len(result) == 1
    assert result[0].type == "text"
    assert "运行正常" in result[0].text
    assert "连接正常" in result[0].text


@pytest.mark.asyncio
async def test_handle_ping_api_error(mock_client: MagicMock) -> None:
    """测试 ping 时 API 异常"""
    mock_client.generate_image.side_effect = Exception("网络错误")

    result = await _handle_ping(mock_client)

    assert len(result) == 1
    assert result[0].type == "text"
    assert "连接异常" in result[0].text
    assert "网络错误" in result[0].text


# ── generate_image 测试 ────────────────────────────────────


@pytest.mark.asyncio
async def test_handle_generate_image_success(mock_client: MagicMock) -> None:
    """测试文生图成功"""
    result = await _handle_generate_image(mock_client, {
        "prompt": "一只可爱的小猫",
        "n": 2,
        "size": "1024x1024",
    })

    # 验证 client.generate_image 被正确调用
    mock_client.generate_image.assert_called_once_with(
        model="agnes-image-2.0-flash",
        prompt="一只可爱的小猫",
        negative_prompt=None,
        size="1024x1024",
        quality=None,
        n=2,
        prompt_enhance=None,
        seed=None,
    )

    # 验证响应：1 个 text 摘要 + 2 张图 = 3 个 content
    assert len(result) == 3
    assert result[0].type == "text"
    assert "生成成功" in result[0].text
    assert "生成数量: 2" in result[0].text


@pytest.mark.asyncio
async def test_handle_generate_image_with_all_params(mock_client: MagicMock) -> None:
    """测试文生图全参数"""
    await _handle_generate_image(mock_client, {
        "model": "agnes-image-2.1-flash",
        "prompt": "a cat",
        "negative_prompt": "ugly",
        "size": "1920x1080",
        "quality": "hd",
        "n": 3,
        "prompt_enhance": True,
        "seed": 42,
    })

    call_kwargs = mock_client.generate_image.call_args.kwargs
    assert call_kwargs["model"] == "agnes-image-2.1-flash"
    assert call_kwargs["prompt"] == "a cat"
    assert call_kwargs["negative_prompt"] == "ugly"
    assert call_kwargs["size"] == "1920x1080"
    assert call_kwargs["quality"] == "hd"
    assert call_kwargs["n"] == 3
    assert call_kwargs["prompt_enhance"] is True
    assert call_kwargs["seed"] == 42


@pytest.mark.asyncio
async def test_handle_generate_image_error(mock_client: MagicMock) -> None:
    """测试文生图失败 - 错误应转为 TextContent 而不是抛异常"""
    mock_client.generate_image.side_effect = Exception("API Key 无效")

    result = await _handle_generate_image(mock_client, {"prompt": "测试"})

    assert len(result) == 1
    assert result[0].type == "text"
    assert "失败" in result[0].text
    assert "API Key 无效" in result[0].text


# ── generate_image_from_image 测试 ─────────────────────────


@pytest.mark.asyncio
async def test_handle_generate_from_image_success(mock_client: MagicMock) -> None:
    """测试图生图成功"""
    result = await _handle_generate_from_image(mock_client, {
        "prompt": "把图片改成油画风格",
        "image_url": "https://example.com/input.jpg",
        "image_weight": 0.8,
    })

    mock_client.generate_from_image.assert_called_once_with(
        model="agnes-image-2.0-flash",
        prompt="把图片改成油画风格",
        image_url="https://example.com/input.jpg",
        image_weight=0.8,
        size=None,
        n=1,
        seed=None,
    )

    assert len(result) == 2  # 1 个摘要 + 1 张图
    assert result[0].type == "text"
    assert "成功" in result[0].text


@pytest.mark.asyncio
async def test_handle_generate_from_image_missing_params(mock_client: MagicMock) -> None:
    """测试图生图缺少必填参数 image_url - 应优雅降级返回错误文本"""
    result = await _handle_generate_from_image(mock_client, {
        "prompt": "测试",
        # 缺少 image_url
    })

    # handler 内置 try/except，应返回错误 TextContent 而不是抛 KeyError
    assert len(result) == 1
    assert result[0].type == "text"
    assert "失败" in result[0].text
    assert "image_url" in result[0].text


@pytest.mark.asyncio
async def test_handle_generate_from_image_error(mock_client: MagicMock) -> None:
    """测试图生图失败"""
    mock_client.generate_from_image.side_effect = Exception("图片下载失败")

    result = await _handle_generate_from_image(mock_client, {
        "prompt": "测试",
        "image_url": "https://example.com/ref.png",
    })

    assert len(result) == 1
    assert result[0].type == "text"
    assert "失败" in result[0].text


# ── _build_image_response 测试 ─────────────────────────────


def test_build_image_response_basic() -> None:
    """测试响应构建 - 基础场景"""
    resp = _build_mock_response(
        data=[{"url": "https://example.com/img.png", "revised_prompt": None}],
        created=1700000000,
        with_usage=False,
    )

    result = _build_image_response(resp, "a cat")

    assert len(result) == 2  # 1 摘要 + 1 图
    assert result[0].type == "text"
    assert "生成成功" in result[0].text
    assert result[1].type == "text"
    assert "https://example.com/img.png" in result[1].text


def test_build_image_response_with_revised_prompt() -> None:
    """测试响应构建 - 包含优化提示词"""
    resp = _build_mock_response(
        data=[{"url": "https://example.com/img.png", "revised_prompt": "A beautiful cat in a garden"}],
        created=1700000000,
        with_usage=False,
    )

    result = _build_image_response(resp, "a cat")

    # 找到包含 revised_prompt 的 content
    revised_content = [r for r in result if "优化后的提示词" in r.text]
    assert len(revised_content) == 1
    assert "A beautiful cat in a garden" in revised_content[0].text


def test_build_image_response_with_usage() -> None:
    """测试响应构建 - 包含用量信息"""
    resp = _build_mock_response(
        data=[{"url": "https://example.com/img.png", "revised_prompt": None}],
        created=1700000000,
        with_usage=True,
    )

    result = _build_image_response(resp, "a cat")

    # 摘要中应包含 token 消耗
    assert "Token 消耗" in result[0].text
    assert "prompt: 50" in result[0].text
    assert "100" in result[0].text
