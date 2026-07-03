"""
MCP Server 处理器单元测试

直接测试 server.py 中的 _handle_* 顶层函数（这些是真正干活的 handler），
不依赖 MCP Server 内部装饰器/闭包结构。
"""

from __future__ import annotations

import base64
from unittest.mock import MagicMock, patch

import pytest

from timeverse_agnes_imggen_mcp.server import (
    _build_image_response,
    _detect_mime,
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
    # URL 也应内联到 summary 中（防止只显示第一个 TextContent 的客户端丢失 URL）
    assert "https://example.com/img.png" in result[0].text
    assert "图片 1 URL" in result[0].text


def test_build_image_response_url_inlined_in_summary() -> None:
    """测试 URL 内联到 summary 中（修复 MCP 客户端只显示第一个 TextContent 的问题）"""
    resp = _build_mock_response(
        data=[
            {"url": "https://example.com/a.png", "revised_prompt": None},
            {"url": "https://example.com/b.jpg", "revised_prompt": None},
        ],
        created=1700000000,
        with_usage=False,
    )

    result = _build_image_response(resp, "two cats", response_format="url")

    # 第一条（summary）必须包含两张图的 URL
    summary = result[0].text
    assert "https://example.com/a.png" in summary
    assert "https://example.com/b.jpg" in summary
    assert "图片 1 URL" in summary
    assert "图片 2 URL" in summary


def test_build_image_response_empty_data() -> None:
    """测试空 data 时的边界情况（防御性）"""
    resp = _build_mock_response(
        data=[],
        created=1700000000,
        with_usage=False,
    )

    result = _build_image_response(resp, "no images")

    # summary 应说明 0 张
    assert "生成数量: 0 张" in result[0].text
    # 不应有"图片 N URL" 行
    assert "图片 1 URL" not in result[0].text
    # total length 至少 1 (summary 自身)
    assert len(result) >= 1


def test_build_image_response_empty_url_fallback() -> None:
    """测试空 url 字段（API 返回异常）"""
    # 构造一个 data 项 url 为空字符串的响应
    from timeverse_agnes_imggen_mcp.models import (
        ImageGenerationResponse,
        ImageObject,
        GenerationUsage,
    )

    resp = ImageGenerationResponse(
        created=1700000000,
        data=[ImageObject(url="", revised_prompt=None)],
        usage=GenerationUsage(prompt_tokens=0, total_tokens=0),
    )

    result = _build_image_response(resp, "weird response")

    # 应有"无 URL"提示
    assert "无 URL" in result[0].text


# ── response_format 参数测试 ─────────────────────────────


def test_build_image_response_default_url() -> None:
    """测试默认 response_format=url：所有图片都是 TextContent"""
    resp = _build_mock_response(
        data=[{"url": "https://example.com/img.png", "revised_prompt": None}],
        created=1700000000,
        with_usage=False,
    )

    # 不传 response_format
    result = _build_image_response(resp, "a cat")

    # 摘要里应显示 url
    assert "url" in result[0].text
    # 全是 TextContent，没有 ImageContent
    from mcp.types import ImageContent, TextContent
    for r in result:
        assert isinstance(r, TextContent)
        assert not isinstance(r, ImageContent)


def test_build_image_response_explicit_url() -> None:
    """测试显式 response_format=url"""
    resp = _build_mock_response(
        data=[{"url": "https://example.com/img.png", "revised_prompt": None}],
        created=1700000000,
        with_usage=False,
    )

    result = _build_image_response(resp, "a cat", response_format="url")

    from mcp.types import ImageContent, TextContent
    for r in result:
        assert isinstance(r, TextContent)
        assert not isinstance(r, ImageContent)


def test_build_image_response_b64_json_success() -> None:
    """测试 response_format=b64_json：下载成功 → ImageContent"""
    from mcp.types import ImageContent

    # 模拟 1x1 PNG 字节
    fake_png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" + b"\x00" * 100

    resp = _build_mock_response(
        data=[{"url": "https://example.com/img.png", "revised_prompt": None}],
        created=1700000000,
        with_usage=False,
    )

    mock_http_resp = MagicMock()
    mock_http_resp.content = fake_png
    mock_http_resp.headers = {"content-type": "image/png"}
    mock_http_resp.raise_for_status = MagicMock()

    with patch("timeverse_agnes_imggen_mcp.server.httpx.Client") as MockClient:
        mock_client_instance = MagicMock()
        mock_client_instance.get.return_value = mock_http_resp
        mock_client_instance.__enter__ = MagicMock(return_value=mock_client_instance)
        mock_client_instance.__exit__ = MagicMock(return_value=False)
        MockClient.return_value = mock_client_instance

        result = _build_image_response(resp, "a cat", response_format="b64_json")

    # 摘要里应显示 b64_json
    assert "b64_json" in result[0].text

    # 找到 ImageContent
    images = [r for r in result if isinstance(r, ImageContent)]
    assert len(images) == 1
    img = images[0]
    assert img.type == "image"
    assert img.mimeType == "image/png"
    # 验证 base64 编码正确
    assert base64.b64decode(img.data) == fake_png


def test_build_image_response_b64_json_download_failure() -> None:
    """测试 b64_json 模式下载失败 → 降级为 URL TextContent"""
    from mcp.types import ImageContent, TextContent

    resp = _build_mock_response(
        data=[{"url": "https://example.com/img.png", "revised_prompt": None}],
        created=1700000000,
        with_usage=False,
    )

    with patch("timeverse_agnes_imggen_mcp.server.httpx.Client") as MockClient:
        mock_client_instance = MagicMock()
        mock_client_instance.get.side_effect = Exception("网络超时")
        mock_client_instance.__enter__ = MagicMock(return_value=mock_client_instance)
        mock_client_instance.__exit__ = MagicMock(return_value=False)
        MockClient.return_value = mock_client_instance

        result = _build_image_response(resp, "a cat", response_format="b64_json")

    # 降级后无 ImageContent
    images = [r for r in result if isinstance(r, ImageContent)]
    assert len(images) == 0

    # 应有 TextContent 包含降级提示
    fallback_texts = [r for r in result if isinstance(r, TextContent) and "下载失败" in r.text]
    assert len(fallback_texts) == 1
    assert "https://example.com/img.png" in fallback_texts[0].text


def test_build_image_response_invalid_format_fallback() -> None:
    """测试非法 response_format → 回退到 url"""
    from mcp.types import ImageContent, TextContent

    resp = _build_mock_response(
        data=[{"url": "https://example.com/img.png", "revised_prompt": None}],
        created=1700000000,
        with_usage=False,
    )

    result = _build_image_response(resp, "a cat", response_format="weird_format")

    # 回退后全是 TextContent
    for r in result:
        assert not isinstance(r, ImageContent)
    # 摘要里显示 url（已回退）
    assert "url" in result[0].text


def test_build_image_response_b64_json_multiple_images() -> None:
    """测试 b64_json 多张图片：每张都独立下载"""
    from mcp.types import ImageContent

    resp = _build_mock_response(
        data=[
            {"url": "https://example.com/a.png", "revised_prompt": None},
            {"url": "https://example.com/b.jpg", "revised_prompt": None},
        ],
        created=1700000000,
        with_usage=False,
    )

    def fake_get(url, *args, **kwargs):
        m = MagicMock()
        m.content = f"FAKE_{url}".encode()
        m.headers = {"content-type": "image/png" if ".png" in url else "image/jpeg"}
        m.raise_for_status = MagicMock()
        return m

    with patch("timeverse_agnes_imggen_mcp.server.httpx.Client") as MockClient:
        mock_client_instance = MagicMock()
        mock_client_instance.get.side_effect = fake_get
        mock_client_instance.__enter__ = MagicMock(return_value=mock_client_instance)
        mock_client_instance.__exit__ = MagicMock(return_value=False)
        MockClient.return_value = mock_client_instance

        result = _build_image_response(resp, "two cats", response_format="b64_json")

    images = [r for r in result if isinstance(r, ImageContent)]
    assert len(images) == 2
    # 第 1 张是 png
    assert images[0].mimeType == "image/png"
    assert base64.b64decode(images[0].data) == b"FAKE_https://example.com/a.png"
    # 第 2 张是 jpeg
    assert images[1].mimeType == "image/jpeg"
    assert base64.b64decode(images[1].data) == b"FAKE_https://example.com/b.jpg"


# ── _detect_mime 单元测试 ────────────────────────────────


def test_detect_mime_from_content_type() -> None:
    """Content-Type 优先"""
    assert _detect_mime("https://x.com/img", "image/png") == "image/png"
    assert _detect_mime("https://x.com/img", "image/jpeg; charset=utf-8") == "image/jpeg"
    assert _detect_mime("https://x.com/img", "image/webp") == "image/webp"


def test_detect_mime_from_url_extension() -> None:
    """URL 后缀推断"""
    assert _detect_mime("https://x.com/a.png", "") == "image/png"
    assert _detect_mime("https://x.com/a.JPG", "") == "image/jpeg"
    assert _detect_mime("https://x.com/a.jpeg?token=abc", "") == "image/jpeg"
    assert _detect_mime("https://x.com/path/to/img.webp#frag", "") == "image/webp"


def test_detect_mime_default_png() -> None:
    """无法识别 → 默认 image/png"""
    assert _detect_mime("https://x.com/noext", "") == "image/png"
    assert _detect_mime("https://x.com/img.xyz", "text/html") == "image/png"  # 非法 content-type 也回退


# ── handler 端到端测试（验证参数透传） ───────────────────


@pytest.mark.asyncio
async def test_handle_generate_image_passes_response_format(mock_client: MagicMock) -> None:
    """测试 handler 把 response_format 透传给 _build_image_response"""
    # 通过观察 _build_image_response 的行为来验证（间接）
    with patch(
        "timeverse_agnes_imggen_mcp.server._build_image_response",
        return_value=[__import__("mcp.types", fromlist=["TextContent"]).TextContent(type="text", text="ok")],
    ) as mock_build:
        await _handle_generate_image(mock_client, {
            "prompt": "test",
            "response_format": "b64_json",
        })

        # _build_image_response 应被以 b64_json 调用
        _, kwargs = mock_build.call_args
        # 第 3 个位置参数是 response_format
        args, _ = mock_build.call_args
        assert args[2] == "b64_json"


@pytest.mark.asyncio
async def test_handle_generate_image_no_response_format(mock_client: MagicMock) -> None:
    """测试 handler 不传 response_format 时 → 默认 None（_build_image_response 自己回退到 url）"""
    with patch(
        "timeverse_agnes_imggen_mcp.server._build_image_response",
        return_value=[__import__("mcp.types", fromlist=["TextContent"]).TextContent(type="text", text="ok")],
    ) as mock_build:
        await _handle_generate_image(mock_client, {"prompt": "test"})

        args, _ = mock_build.call_args
        assert args[2] is None
