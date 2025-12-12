from __future__ import annotations
from openai import OpenAI
from .config import config
import json


def getLlmClient() -> OpenAI:
    config.validate()
    return OpenAI(api_key=config.OPENAI_API_KEY)

def callLlmJson(systemPrompt: str, userPrompt: str):
    client = getLlmClient()
    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": systemPrompt},
            {"role": "user", "content": userPrompt},
        ],
        temperature=config.OPENAI_TEMPERATURE_JSON,
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("Empty response from LLM")
    return json.loads(content)

def callLlmText(systemPrompt: str, userPrompt: str, temperature: float = None) -> str:
    client = getLlmClient()
    if temperature is None:
        temperature = config.OPENAI_TEMPERATURE_TEXT
    response = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        messages=[
            {"role": "system", "content": systemPrompt},
            {"role": "user", "content": userPrompt},
        ],
        temperature=temperature,
    )

    return response.choices[0].message.content or ""


























    