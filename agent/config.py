from __future__ import annotations
from pathlib import Path
from typing import Optional
import yaml


def loadConfig(configPath: str = "config.yaml") -> dict:
    configFile = Path(__file__).parent.parent / configPath
    if not configFile.exists():
        raise FileNotFoundError(f"Конфиг файл {configFile} не найден")
    with open(configFile, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class Config:
    def __init__(self, configData: Optional[dict] = None):
        if configData is None:
            configData = loadConfig()
        
        openaiConfig = configData.get("openai", {})
        tavilyConfig = configData.get("tavily", {})
        
        self.OPENAI_API_KEY: str = openaiConfig.get("apiKey", "")
        self.OPENAI_MODEL: str = openaiConfig.get("model", "gpt-4o-mini")
        self.OPENAI_TEMPERATURE_JSON: float = float(openaiConfig.get("temperatureJson", 0))
        self.OPENAI_TEMPERATURE_TEXT: float = float(openaiConfig.get("temperatureText", 0.2))
        self.TAVILY_API_KEY: Optional[str] = tavilyConfig.get("apiKey")

    def validate(self) -> None:
        if not self.OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY не установлен в конфигурации")

config = Config()




