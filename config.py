import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    bot_token: str
    hh_client_id: str
    hh_client_secret: str
    hh_user_agent: str
    ollama_url: str
    ollama_model: str
    telegram_proxy: str | None
    allowed_user_ids: frozenset[int]


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Не задана переменная {name} в .env (см. .env.example)")
    return value


def _user_ids(name: str) -> frozenset[int]:
    raw = os.getenv(name, "")
    ids: list[int] = []
    for part in raw.replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        if not part.isdigit():
            raise RuntimeError(f"{name}: «{part}» не похоже на Telegram user id")
        ids.append(int(part))
    return frozenset(ids)


def load_settings() -> Settings:
    load_dotenv()
    return Settings(
        bot_token=_required("BOT_TOKEN"),
        hh_client_id=_required("HH_CLIENT_ID"),
        hh_client_secret=_required("HH_CLIENT_SECRET"),
        hh_user_agent=_required("HH_USER_AGENT"),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen3:8b"),
        telegram_proxy=os.getenv("TELEGRAM_PROXY", "").strip() or None,
        allowed_user_ids=_user_ids("ALLOWED_USER_IDS"),
    )
