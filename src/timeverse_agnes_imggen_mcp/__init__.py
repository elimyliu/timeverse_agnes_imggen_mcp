"""
timeverse-agnes-imggen-mcp
~~~~~~~~~~~~~~~~~~~~~~~~~~

Agnes Image 2.0 Flash MCP Server
基于 Model Context Protocol (MCP) 标准的图片生成服务。

Agnes Image 2.0 Flash 是一款高性能的图片生成模型，
支持文生图、图生图、多图合成等功能。
"""

__version__ = "0.1.0"
__author__ = "TimeVerse Studio"

from . import server
from . import agnes_client
from . import config

__all__ = ["server", "agnes_client", "config"]
