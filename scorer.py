import asyncio
import json
import logging
import re
from dataclasses import dataclass

import aiohttp

log = logging.getLogger(__name__)

LEVEL_NAMES = {
    "junior": "junior — без опыта / стажёр",
    "middle": "middle — специалист, 1–3 года",
    "senior": "senior — старший, 3–6 лет",
    "lead": "lead — ведущий / руководитель",
}

MAX_RESUME_CHARS = 3000
MAX_FIELD_CHARS = 1500


class LLMUnavailable(Exception):
    """Ollama недоступна или вернула ошибку. Дальше оценивать бессмысленно."""


@dataclass
class Score:
    score: int
    reason: str
    error: bool = False


def _build_prompt(vacancy: dict, resume: str, level: str) -> str:
    return f"""Ты — опытный HR-специалист и рекрутер. Оцени, насколько эта вакансия подходит кандидату.

Уровень, который ищет кандидат: {LEVEL_NAMES.get(level, level)}.
Если вакансия требует заметно более высокий уровень, чем ищет кандидат, ставь оценку не выше 30.
Если вакансия не относится к сфере деятельности кандидата, ставь 0.

Резюме кандидата:
{resume[:MAX_RESUME_CHARS]}

Вакансия:
Название: {vacancy['name']}
Компания: {vacancy['employer']}
Требования: {vacancy['requirement'][:MAX_FIELD_CHARS]}
Обязанности: {vacancy['responsibility'][:MAX_FIELD_CHARS]}

Оцени релевантность по шкале от 0 до 100.
Кратко (1–2 предложения) объясни причину оценки.
Ответь строго JSON без пояснений в формате: {{"score": <целое число>, "reason": "<текст>"}}"""


def _parse_response(text: str) -> Score:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise ValueError("в ответе модели нет JSON")
        data = json.loads(match.group(0))

    if not isinstance(data, dict):
        raise ValueError("JSON не является объектом")

    try:
        score = int(float(data.get("score", 0)))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(100, score))

    reason = str(data.get("reason") or "Нет объяснения").strip()
    return Score(score=score, reason=reason)


async def score_vacancy(
    session: aiohttp.ClientSession,
    *,
    url: str,
    model: str,
    vacancy: dict,
    resume: str,
    level: str,
) -> Score:
    payload = {
        "model": model,
        "prompt": _build_prompt(vacancy, resume, level),
        "stream": False,
        "format": "json",
        "think": False,  # отключает режим размышлений у qwen3
        "options": {"temperature": 0.2},
    }

    try:
        async with session.post(
            url, json=payload, timeout=aiohttp.ClientTimeout(total=300)
        ) as resp:
            if resp.status != 200:
                body = await resp.text()
                raise LLMUnavailable(f"Ollama ответила {resp.status}: {body[:200]}")
            result = await resp.json()
    except aiohttp.ClientError as e:
        raise LLMUnavailable(f"Ollama недоступна: {e}") from e
    except asyncio.TimeoutError as e:
        raise LLMUnavailable("Ollama не ответила вовремя") from e

    try:
        return _parse_response(result.get("response", ""))
    except ValueError as e:
        log.warning("Некорректный ответ LLM для вакансии %s: %s", vacancy["id"], e)
        return Score(score=0, reason="Не удалось разобрать ответ модели", error=True)