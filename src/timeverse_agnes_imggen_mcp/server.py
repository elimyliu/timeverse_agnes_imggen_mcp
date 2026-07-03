"""
Agnes Image 2.0 Flash MCP Server
==================================

基于 Model Context Protocol (MCP) 标准的图片生成服务。
提供文生图、图生图等 MCP Tool，供 AI 客户端（如 Claude）调用。
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import sys
from typing import Optional

import httpx
import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

from .agnes_client import AgnesImageClient
from .config import Settings, get_settings

logger = logging.getLogger(__name__)

# ── 响应格式常量 ──────────────────────────────────────────

VALID_RESPONSE_FORMATS = ("url", "b64_json")
DEFAULT_RESPONSE_FORMAT = "url"

# URL 后缀 → MIME type 映射
_EXT_TO_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}


def create_app(settings: Optional[Settings] = None) -> Server:
    """
    创建 MCP Server 应用实例

    Args:
        settings: 应用配置（可选，默认从环境变量加载）

    Returns:
        配置好的 MCP Server 实例
    """
    if settings is None:
        settings = get_settings()

    # 创建 MCP Server
    app = Server(settings.SERVER_NAME)

    # 初始化 API 客户端
    client = AgnesImageClient(
        api_key=settings.AGNES_API_KEY,
        base_url=settings.AGNES_API_BASE_URL,
        timeout=settings.HTTP_TIMEOUT,
    )

    # ── 注册 Tool 列表 ────────────────────────────────────

    @app.list_tools()
    async def list_tools() -> list[types.Tool]:
        """列出所有可用的 MCP Tool"""
        return [
            types.Tool(
                name="generate_image",
                description="文生图：根据文本描述生成一张或多张图片。支持中英文提示词。",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "model": {
                            "type": "string",
                            "description": "模型名称。agnes-image-2.1-flash（最新推荐）或 agnes-image-2.0-flash（默认）。2.1 速度更快、质量更高",
                            "enum": ["agnes-image-2.0-flash", "agnes-image-2.1-flash"],
                        },
                        "prompt": {
                            "type": "string",
                            "description": "图片描述文本，支持中英文。例如：'一只可爱的柴犬在樱花树下睡觉'",
                        },
                        "negative_prompt": {
                            "type": "string",
                            "description": "负面提示词，描述不希望出现的内容（可选）",
                        },
                        "size": {
                            "type": "string",
                            "description": "图片尺寸。可选：1024x1024（默认）、1280x720、720x1280、1920x1080",
                            "enum": ["1024x1024", "1280x720", "720x1280", "1920x1080"],
                        },
                        "quality": {
                            "type": "string",
                            "description": "图片质量。standard（标准）或 hd（高清）",
                            "enum": ["standard", "hd"],
                        },
                        "n": {
                            "type": "integer",
                            "description": "生成图片数量，1-4 张，默认为 1",
                            "minimum": 1,
                            "maximum": 4,
                        },
                        "prompt_enhance": {
                            "type": "boolean",
                            "description": "是否启用提示词增强（让 AI 优化你的描述）",
                        },
                        "seed": {
                            "type": "integer",
                            "description": "随机种子，用于复现相同的生成结果",
                            "minimum": 0,
                            "maximum": 9999999999,
                        },
                        "response_format": {
                            "type": "string",
                            "enum": ["url", "b64_json"],
                            "default": "url",
                            "description": (
                                "返回图片的格式。url（默认）：返回图片 URL，体积小，"
                                "客户端需自行下载。b64_json：直接返回 base64 编码的"
                                "图片二进制（MCP ImageContent），客户端无需再下载，"
                                "但响应体较大（1-3MB/张）。"
                            ),
                        },
                    },
                    "required": ["prompt"],
                },
            ),
            types.Tool(
                name="generate_image_from_image",
                description="图生图：基于参考图片生成新图片。提供一张图片 URL 和文本描述，生成融合后的新图片。",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "model": {
                            "type": "string",
                            "description": "模型名称。agnes-image-2.1-flash（最新推荐）或 agnes-image-2.0-flash（默认）",
                            "enum": ["agnes-image-2.0-flash", "agnes-image-2.1-flash"],
                        },
                        "prompt": {
                            "type": "string",
                            "description": "图片描述文本，描述对参考图片的修改方向",
                        },
                        "image_url": {
                            "type": "string",
                            "description": "参考图片的 URL 地址",
                        },
                        "image_weight": {
                            "type": "number",
                            "description": "参考图片的影响权重 0.0-2.0。0.0 表示完全不参考，2.0 表示最大参考。默认 1.0",
                            "minimum": 0.0,
                            "maximum": 2.0,
                        },
                        "size": {
                            "type": "string",
                            "description": "图片尺寸。可选：1024x1024（默认）、1280x720、720x1280、1920x1080",
                            "enum": ["1024x1024", "1280x720", "720x1280", "1920x1080"],
                        },
                        "n": {
                            "type": "integer",
                            "description": "生成图片数量，1-4 张，默认为 1",
                            "minimum": 1,
                            "maximum": 4,
                        },
                        "seed": {
                            "type": "integer",
                            "description": "随机种子，用于复现相同的生成结果",
                            "minimum": 0,
                            "maximum": 9999999999,
                        },
                        "response_format": {
                            "type": "string",
                            "enum": ["url", "b64_json"],
                            "default": "url",
                            "description": (
                                "返回图片的格式。url（默认）：返回图片 URL，体积小，"
                                "客户端需自行下载。b64_json：直接返回 base64 编码的"
                                "图片二进制（MCP ImageContent），客户端无需再下载，"
                                "但响应体较大（1-3MB/张）。"
                            ),
                        },
                    },
                    "required": ["prompt", "image_url"],
                },
            ),
            types.Tool(
                name="ping",
                description="健康检查：检查 MCP Server 和 Agnes API 是否正常运行",
                inputSchema={
                    "type": "object",
                    "properties": {},
                },
            ),
        ]

    # ── 注册 Tool 调用处理 ────────────────────────────────

    @app.call_tool()
    async def call_tool(
        name: str,
        arguments: dict,
    ) -> list[types.TextContent | types.ImageContent]:
        """处理 MCP Tool 调用"""

        if name == "ping":
            return await _handle_ping(client)

        elif name == "generate_image":
            return await _handle_generate_image(client, arguments)

        elif name == "generate_image_from_image":
            return await _handle_generate_from_image(client, arguments)

        else:
            raise ValueError(f"未知的 Tool 名称: {name}")

    return app


# ── Tool 处理函数 ─────────────────────────────────────────


async def _handle_ping(client: AgnesImageClient) -> list[types.TextContent]:
    """处理健康检查请求"""
    try:
        # 简单调用 API 检查连通性
        _ = client.generate_image(
            prompt="ping",
            n=1,
        )
        return [
            types.TextContent(
                type="text",
                text="✅ MCP Server 运行正常 | Agnes API 连接正常",
            )
        ]
    except Exception as e:
        return [
            types.TextContent(
                type="text",
                text=f"⚠️ MCP Server 运行正常，但 Agnes API 连接异常: {e}",
            )
        ]


async def _handle_generate_image(
    client: AgnesImageClient,
    args: dict,
) -> list[types.TextContent | types.ImageContent]:
    """处理文生图请求"""
    try:
        response = client.generate_image(
            model=args.get("model", "agnes-image-2.0-flash"),
            prompt=args["prompt"],
            negative_prompt=args.get("negative_prompt"),
            size=args.get("size"),
            quality=args.get("quality"),
            n=args.get("n", 1),
            prompt_enhance=args.get("prompt_enhance"),
            seed=args.get("seed"),
        )

        return _build_image_response(response, args["prompt"], args.get("response_format"))

    except Exception as e:
        logger.error("文生图失败: %s", e)
        return [
            types.TextContent(
                type="text",
                text=f"❌ 图片生成失败: {e}",
            )
        ]


async def _handle_generate_from_image(
    client: AgnesImageClient,
    args: dict,
) -> list[types.TextContent | types.ImageContent]:
    """处理图生图请求"""
    try:
        response = client.generate_from_image(
            model=args.get("model", "agnes-image-2.0-flash"),
            prompt=args["prompt"],
            image_url=args["image_url"],
            image_weight=args.get("image_weight"),
            size=args.get("size"),
            n=args.get("n", 1),
            seed=args.get("seed"),
        )

        return _build_image_response(response, args["prompt"], args.get("response_format"))

    except Exception as e:
        logger.error("图生图失败: %s", e)
        return [
            types.TextContent(
                type="text",
                text=f"❌ 图生图失败: {e}",
            )
        ]


def _build_image_response(
    response,
    prompt: str,
    response_format: Optional[str] = None,
) -> list[types.TextContent | types.ImageContent]:
    """
    构建图片生成响应

    Args:
        response: Agnes API 响应
        prompt: 原始提示词
        response_format: url (默认) 或 b64_json

    Returns:
        MCP content 列表。response_format=url 时全部是 TextContent；
        b64_json 时每张图用 ImageContent 返回。
    """
    fmt = (response_format or DEFAULT_RESPONSE_FORMAT).lower()
    if fmt not in VALID_RESPONSE_FORMATS:
        logger.warning("未知的 response_format=%r，回退到 url", response_format)
        fmt = DEFAULT_RESPONSE_FORMAT

    result: list[types.TextContent | types.ImageContent] = []

    # 文本摘要 —— 把图片 URL 也放进来，因为不少 MCP 客户端
    # 只显示第一个 TextContent，单独的 per-image TextContent 会被隐藏
    summary_lines = [
        f"✅ 图片生成成功！",
        f"📝 提示词: {prompt[:100]}{'...' if len(prompt) > 100 else ''}",
        f"🖼️ 生成数量: {len(response.data)} 张",
        f"📦 返回格式: {fmt}",
        f"⏱️ 生成时间: {response.created}",
    ]

    if response.usage:
        summary_lines.append(
            f"📊 Token 消耗: {response.usage.total_tokens} "
            f"(prompt: {response.usage.prompt_tokens})"
        )

    # 把每张图的 URL 内联到 summary，确保始终可见
    for i, img in enumerate(response.data):
        if img.url:
            summary_lines.append(f"\n🖼️ 图片 {i + 1} URL: {img.url}")
        else:
            summary_lines.append(f"\n🖼️ 图片 {i + 1}（⚠️ 无 URL）")

    summary = "\n".join(summary_lines)
    result.append(types.TextContent(type="text", text=summary))

    # 图片
    for i, img in enumerate(response.data):
        if fmt == "b64_json":
            # 尝试下载并编码为 base64
            fetched = _try_fetch_image_as_base64(img.url)
            if fetched is not None:
                b64_data, mime = fetched
                result.append(
                    types.ImageContent(
                        type="image",
                        data=b64_data,
                        mimeType=mime,
                    )
                )
                # 保留 URL 作为附属信息（方便调试）
                result.append(
                    types.TextContent(
                        type="text",
                        text=f"🖼️ 图片 {i + 1} 源 URL: {img.url} ({mime})",
                    )
                )
            else:
                # 下载失败 → 降级为 URL 文本
                logger.warning("下载图片失败，降级为 URL 文本: %s", img.url)
                result.append(
                    types.TextContent(
                        type="text",
                        text=(
                            f"🖼️ 图片 {i + 1}（⚠️ 下载失败，仅返回 URL）: {img.url}"
                        ),
                    )
                )
        else:
            # url 格式：原行为（作为 TextContent 副本保留，
            # 避免某些客户端只展示第一个 TextContent 时丢失 URL）
            img_info = f"🖼️ 图片 {i + 1}: {img.url}"
            if img.revised_prompt:
                img_info += f"\n   ✨ 优化后的提示词: {img.revised_prompt[:200]}"
            result.append(types.TextContent(type="text", text=img_info))

    return result


def _try_fetch_image_as_base64(url: str) -> Optional[tuple[str, str]]:
    """
    下载图片并编码为 base64

    Returns:
        (base64_str, mime_type) 或 None（失败时）
    """
    try:
        with httpx.Client(timeout=60.0) as http:
            resp = http.get(url)
            resp.raise_for_status()
            data = resp.content
            mime = _detect_mime(url, resp.headers.get("content-type", ""))
    except Exception as e:
        logger.error("下载图片失败: url=%s err=%s", url, e)
        return None

    b64 = base64.b64encode(data).decode("ascii")
    return b64, mime


def _detect_mime(url: str, content_type: str) -> str:
    """
    推断图片 MIME 类型

    优先级：Content-Type header > URL 后缀 > 默认 image/png
    """
    if content_type:
        # 可能是 "image/png; charset=..."，只取主类型
        primary = content_type.split(";", 1)[0].strip().lower()
        if primary.startswith("image/"):
            return primary

    # 从 URL 后缀推断
    m = re.search(r"\.(png|jpg|jpeg|webp|gif|bmp)(?:\?|#|$)", url, re.IGNORECASE)
    if m:
        ext = "." + m.group(1).lower()
        if ext in _EXT_TO_MIME:
            return _EXT_TO_MIME[ext]

    return "image/png"


# ── 入口 ──────────────────────────────────────────────────


async def _async_main() -> None:
    """MCP Server 异步入口（供 asyncio.run 调用）"""
    settings = get_settings()

    # 配置日志
    log_level = logging.DEBUG if settings.DEBUG else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    logger.info(
        "Starting %s v%s",
        settings.SERVER_NAME,
        settings.SERVER_VERSION,
    )

    if not settings.is_configured:
        logger.warning(
            "AGNES_API_KEY 未设置！请设置环境变量或在 .env 文件中配置。"
        )

    app = create_app(settings)

    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream=read_stream,
            write_stream=write_stream,
            initialization_options=app.create_initialization_options(),
            raise_exceptions=settings.DEBUG,
        )


def main() -> None:
    """MCP Server 同步入口（console_script 入口）"""
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
