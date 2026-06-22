"""
测试 DeepSeek API 各模型是否可用。

用法：
    python test_deepseek_api.py
"""

import os

from openai import OpenAI

API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
BASE_URL = "https://api.deepseek.com"

MODELS = ["deepseek-v4-pro", "deepseek-v4-flash", "deepseek-chat"]


def test_model(model_name: str, timeout: float = 60.0):
    if not API_KEY:
        raise RuntimeError("Please set DEEPSEEK_API_KEY before running this test.")

    print(f"测试 {model_name} ... ", end="", flush=True)
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=timeout)
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": "你好，回复一个字就行"}],
            max_tokens=10,
        )
        content = resp.choices[0].message.content
        print(f"✅ 成功 -> \"{content}\"")
        return True
    except Exception as e:
        print(f"❌ 失败 -> {type(e).__name__}: {str(e)[:100]}")
        return False


if __name__ == "__main__":
    print("=" * 50)
    print("DeepSeek API 连通性测试")
    print(f"base_url: {BASE_URL}")
    print(f"api_key: {API_KEY[:10]}..." if API_KEY else "api_key: <not set>")
    print("=" * 50)
    print()

    for model in MODELS:
        test_model(model)
    print()
    print("测试完毕。")
