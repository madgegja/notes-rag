"""Optional: feed top-k chunks to a local LLM via OpenAI-compatible endpoint."""

from __future__ import annotations

import httpx

from .searcher import Hit

DEFAULT_BASE_URL = "http://172.24.0.1:4000/v1"
DEFAULT_MODEL = "darwin"

_PROMPT = """다음은 사용자 노트에서 검색된 발췌입니다. 이를 근거로 질문에 한국어로 간결히 답변하세요. \
근거가 부족하면 "노트에서 충분한 근거를 찾지 못했습니다"라고 말하세요. 발췌 외의 지식을 추가하지 마세요.

[발췌]
{context}

[질문]
{question}

[답변]
"""


def format_context(hits: list[Hit], max_chars: int = 6000) -> str:
    parts = []
    used = 0
    for i, h in enumerate(hits, start=1):
        block = f"({i}) [{h.chunk.source} · {h.chunk.heading}]\n{h.chunk.text}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n\n".join(parts)


def ask(
    question: str,
    hits: list[Hit],
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 1024,
    temperature: float = 0.2,
    timeout: float = 120.0,
) -> str:
    context = format_context(hits)
    prompt = _PROMPT.format(context=context, question=question)
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(endpoint, json=payload)
        resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()
