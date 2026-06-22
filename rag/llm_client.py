"""
DeepSeek LLM 调用封装（OpenAI 兼容协议）
- API key 从环境变量 DEEPSEEK_API_KEY 读取，或显式传入
- 默认 base_url = https://api.deepseek.com
- 默认 model = deepseek-chat
"""

from __future__ import annotations

import os
from typing import List, Optional


DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"


class DeepSeekClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        timeout: float = 60.0,
    ):
        # 延迟 import，避免没装 openai 时直接 ImportError
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "需要 openai 包：pip install 'openai>=1.0'"
            ) from e

        api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError(
                "DeepSeek API key 未提供：通过 --api_key 参数 "
                "或环境变量 DEEPSEEK_API_KEY 设置"
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )
        self.model = model

    def chat(
        self,
        messages: List[dict],
        temperature: float = 0.6,
        max_tokens: int = 1024,
    ) -> str:
        """messages: [{"role":"system"|"user"|"assistant","content":"..."}]"""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False,
        )
        return resp.choices[0].message.content or ""
