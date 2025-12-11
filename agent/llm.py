import json
import os
from openai import OpenAI


def getLlmClient() -> OpenAI:
    apiKey = os.getenv("OPENAI_API_KEY")
    if not apiKey:
        raise RuntimeError("OPENAI_API_KEY не установлен")
    return OpenAI(api_key=apiKey)


def callLlmJson(systemPrompt: str, userPrompt: str):
    client = getLlmClient()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": systemPrompt},
            {"role": "user", "content": userPrompt},
        ],
        temperature=0,
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("Empty response from LLM")
    return json.loads(content)


def callLlmText(systemPrompt: str, userPrompt: str, temperature: float = 0.2) -> str:
    client = getLlmClient()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": systemPrompt},
            {"role": "user", "content": userPrompt},
        ],
        temperature=temperature,
    )

    return response.choices[0].message.content or ""
