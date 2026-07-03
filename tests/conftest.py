"""
pytest 配置和共享 fixtures
"""

from __future__ import annotations

import os
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest

from timeverse_agnes_imggen_mcp.config import Settings


@pytest.fixture(autouse=True)
def mock_env_vars() -> Generator[None, None, None]:
    """自动设置测试环境变量"""
    old_key = os.environ.get("AGNES_API_KEY")
    os.environ["AGNES_API_KEY"] = "test-api-key-mocked"
    yield
    if old_key:
        os.environ["AGNES_API_KEY"] = old_key
    else:
        del os.environ["AGNES_API_KEY"]


@pytest.fixture
def test_settings() -> Settings:
    """测试用配置实例"""
    return Settings(
        AGNES_API_KEY="test-api-key",
        AGNES_API_BASE_URL="https://apihub.agnes-ai.com/v1",
        AGNES_MODEL="agnes-image-2.0-flash",
        HTTP_TIMEOUT=30,
        MAX_RETRIES=1,
    )


@pytest.fixture
def mock_response_data() -> dict:
    """模拟 API 成功响应数据"""
    return {
        "created": 1700000000,
        "data": [
            {
                "url": "https://apihub.agnes-ai.com/generated/1.png",
                "revised_prompt": "一只可爱的柴犬在樱花树下睡觉",
            }
        ],
        "usage": {
            "prompt_tokens": 50,
            "total_tokens": 150,
        },
    }


@pytest.fixture
def mock_http_response(mock_response_data: dict) -> MagicMock:
    """模拟 HTTP 响应对象"""
    mock = MagicMock()
    mock.status_code = 200
    mock.json.return_value = mock_response_data
    return mock


@pytest.fixture
def mock_error_response() -> MagicMock:
    """模拟 API 错误响应"""
    mock = MagicMock()
    mock.status_code = 401
    mock.json.return_value = {
        "error": {
            "code": "invalid_api_key",
            "message": "Invalid API key provided.",
            "type": "authentication_error",
        }
    }
    return mock
