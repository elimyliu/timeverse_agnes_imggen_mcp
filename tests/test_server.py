"""
MCP Server 测试

测试 MCP Server 的 Tool 列表注册和调用处理。
"""

from __future__ import annotations

import pytest
from unittest.mock import patch, MagicMock

from timeverse_agnes_imggen_mcp.server import create_app
from timeverse_agnes_imggen_mcp.config import Settings


@pytest.fixture
def settings():
    """测试用配置"""
    return Settings(
        AGNES_API_KEY="test-key",
        AGNES_API_BASE_URL="https://apihub.agnes-ai.com/v1",
        AGNES_MODEL="agnes-image-2.0-flash",
        HTTP_TIMEOUT=30,
    )


@pytest.fixture
def app(settings):
    """创建 MCP Server 实例"""
    return create_app(settings)


@pytest.mark.asyncio
async def test_list_tools(app):
    """测试 Tool 列表注册"""
    tools = await app.list_tools()

    # 验证所有 Tool 已注册
    tool_names = [t.name for t in tools]
    assert "generate_image" in tool_names
    assert "generate_image_from_image" in tool_names
    assert "ping" in tool_names

    # 验证 Tool 数量
    assert len(tools) == 3

    # 验证 generate_image 的输入 schema
    gen_tool = next(t for t in tools if t.name == "generate_image")
    assert "prompt" in gen_tool.inputSchema["required"]
    assert "prompt" in gen_tool.inputSchema["properties"]
    assert gen_tool.inputSchema["properties"]["prompt"]["type"] == "string"

    # 验证 generate_image_from_image 的输入 schema
    img_tool = next(t for t in tools if t.name == "generate_image_from_image")
    assert "prompt" in img_tool.inputSchema["required"]
    assert "image_url" in img_tool.inputSchema["required"]
    assert img_tool.inputSchema["properties"]["image_url"]["type"] == "string"


@pytest.mark.asyncio
async def test_call_ping(app):
    """测试 ping Tool"""
    result = await app.call_tool("ping", {})

    assert len(result) == 1
    assert result[0].type == "text"
    assert "MCP Server" in result[0].text


@pytest.mark.asyncio
async def test_call_unknown_tool(app):
    """测试调用未知 Tool"""
    with pytest.raises(ValueError, match="未知的 Tool 名称"):
        await app.call_tool("unknown_tool", {})


@pytest.mark.asyncio
async def test_generate_image_success(app):
    """测试文生图成功场景"""
    mock_response = MagicMock()
    mock_response.data = [
        MagicMock(url="https://example.com/image1.png", revised_prompt=None),
        MagicMock(url="https://example.com/image2.png", revised_prompt="优化的描述"),
    ]
    mock_response.created = 1700000000
    mock_response.usage = MagicMock(prompt_tokens=50, total_tokens=100)
    mock_response.usage.prompt_tokens = 50
    mock_response.usage.total_tokens = 100

    with patch.object(
        app._client, "generate_image", return_value=mock_response
    ) as mock_gen:
        result = await app.call_tool("generate_image", {
            "prompt": "一只可爱的小猫",
            "n": 2,
            "size": "1024x1024",
        })

        mock_gen.assert_called_once()
        assert mock_gen.call_args[1]["prompt"] == "一只可爱的小猫"
        assert mock_gen.call_args[1]["n"] == 2
        assert mock_gen.call_args[1]["size"] == "1024x1024"

        # 验证响应包含文本信息和图片信息
        assert len(result) > 1
        assert result[0].type == "text"
        assert "生成成功" in result[0].text


@pytest.mark.asyncio
async def test_generate_image_error(app):
    """测试文生图失败场景"""
    with patch.object(
        app._client,
        "generate_image",
        side_effect=Exception("API Key 无效"),
    ):
        result = await app.call_tool("generate_image", {
            "prompt": "测试",
        })

        assert len(result) == 1
        assert result[0].type == "text"
        assert "失败" in result[0].text or "错误" in result[0].text


@pytest.mark.asyncio
async def test_generate_from_image_success(app):
    """测试图生图成功场景"""
    mock_response = MagicMock()
    mock_response.data = [
        MagicMock(url="https://example.com/image.png", revised_prompt=None),
    ]
    mock_response.created = 1700000000
    mock_response.usage = None

    with patch.object(
        app._client, "generate_from_image", return_value=mock_response
    ) as mock_gen:
        result = await app.call_tool("generate_image_from_image", {
            "prompt": "把图片改成油画风格",
            "image_url": "https://example.com/input.jpg",
            "image_weight": 0.8,
        })

        mock_gen.assert_called_once()
        assert mock_gen.call_args[1]["prompt"] == "把图片改成油画风格"
        assert mock_gen.call_args[1]["image_url"] == "https://example.com/input.jpg"
        assert mock_gen.call_args[1]["image_weight"] == 0.8

        assert len(result) > 1
        assert result[0].type == "text"
        assert "成功" in result[0].text


@pytest.mark.asyncio
async def test_generate_from_image_missing_params(app):
    """测试图生图缺少必填参数"""
    with pytest.raises(KeyError):
        await app.call_tool("generate_image_from_image", {
            "prompt": "测试",  # 缺少 image_url
        })
