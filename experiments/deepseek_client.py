import os
from openai import AsyncOpenAI
from experiments.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
)

_client = AsyncOpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
)

async def deepseek_complete(
    prompt: str,
    system_prompt: str | None = None,
    history_messages: list | None = None,
    **kwargs,
) -> str:
    """
    给 LightRAG 使用的 LLM 函数。
    作用：
    1. 实体抽取
    2. 关系抽取
    3. 查询回答
    """

    if history_messages is None:
        history_messages = []

    messages = []

    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt
        })

    messages.extend(history_messages)

    messages.append({
        "role": "user",
        "content": prompt
    })

    response = await _client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=messages,
        temperature=kwargs.get("temperature", 0),
        max_tokens=kwargs.get("max_tokens", 4096),
    )

    return response.choices[0].message.content