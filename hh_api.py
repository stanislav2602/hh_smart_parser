import asyncio
import html
import logging
import re
import time
from collections.abc import Sequence

import aiohttp

log = logging.getLogger(__name__)

API_URL = "https://api.hh.ru"
TOKEN_URL = "https://hh.ru/oauth/token"

# hh.ru принимает одно значение experience за запрос.
# Для senior запрашиваем оба соседних диапазона и склеиваем выдачу.
EXPERIENCE_BY_LEVEL = {
    "junior": ["noExperience"],
    "middle": ["between1And3"],
    "senior": ["between3And6", "moreThan6"],
    "lead": ["moreThan6"],
}

# Короткие и разговорные названия, которых нет в справочнике hh.
AREA_ALIASES = {
    "питер": "санкт-петербург",
    "спб": "санкт-петербург",
    "петербург": "санкт-петербург",
    "мск": "москва",
    "екб": "екатеринбург",
    "нск": "новосибирск",
    "нижний": "нижний новгород",
    "нн": "нижний новгород",
    "ростов": "ростов-на-дону",
    "рф": "россия",
}

MIN_AREA_QUERY = 3


class HHError(Exception):
    """Ошибка при обращении к hh.ru, текст можно показать пользователю."""


def _clean_html(text: str | None) -> str:
    """Убирает теги подсветки (<highlighttext>) и HTML-сущности из сниппетов."""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _norm(text: str) -> str:
    return text.lower().replace("ё", "е").strip()


def _area_query(query: str) -> str | None:
    """Нормализует запрос региона. None — строка слишком короткая для поиска."""
    raw = _norm(query)
    if not raw:
        return None
    canonical = AREA_ALIASES.get(raw, raw)
    if raw not in AREA_ALIASES and len(canonical) < MIN_AREA_QUERY:
        return None
    return canonical


def _area_matches(name: str, query: str) -> bool:
    """Совпадение по целому имени или по началу слова, чтобы «омск» не цеплял «томск»."""
    if name == query or name.startswith(query):
        return True
    tokens = re.split(r"[^a-zа-я0-9]+", name)
    return any(token.startswith(query) for token in tokens if token)


def match_areas(
    areas: list[tuple[str, dict]],
    query: str,
    limit: int = 10,
) -> list[dict]:
    q = _area_query(query)
    if not q:
        return []
    matched = [(norm, area) for norm, area in areas if _area_matches(norm, q)]
    # Точное имя, затем имя с начала строки, затем города раньше регионов.
    matched.sort(key=lambda na: (
        na[0] != q,
        not na[0].startswith(q),
        na[1]["is_region"],
    ))
    return [area for _, area in matched[:limit]]


class HHClient:
    def __init__(self, client_id: str, client_secret: str, user_agent: str):
        self._client_id = client_id
        self._client_secret = client_secret
        self._user_agent = user_agent
        self._session: aiohttp.ClientSession | None = None
        self._token: str | None = None
        self._token_expires_at = 0.0
        self._token_lock = asyncio.Lock()
        self._areas: list[tuple[str, dict]] | None = None
        self._areas_lock = asyncio.Lock()

    async def start(self) -> None:
        self._session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30),
            headers={
                "User-Agent": self._user_agent,
                "HH-User-Agent": self._user_agent,
            },
        )

    async def close(self) -> None:
        if self._session:
            await self._session.close()

    # Токен приложения (client_credentials)

    async def _get_app_token(self) -> str | None:
        if time.time() < self._token_expires_at:
            return self._token

        async with self._token_lock:
            if time.time() < self._token_expires_at:
                return self._token

            data = {
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
            }
            try:
                async with self._session.post(TOKEN_URL, data=data) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        log.warning("Токен приложения hh не получен (%s): %s", resp.status, body[:200])
                        self._token = None
                        # Не долбим hh при каждом запросе, повтор через 5 минут
                        self._token_expires_at = time.time() + 300
                        return None
                    payload = await resp.json()
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                log.warning("Сеть недоступна при получении токена hh: %s", e)
                return None

            self._token = payload["access_token"]
            expires_in = int(payload.get("expires_in", 3600))
            self._token_expires_at = time.time() + max(expires_in - 60, 60)
            log.info("Получен токен приложения hh")
            return self._token

    # Базовый GET

    async def _get(self, path: str, params: dict | None = None):
        if self._session is None:
            raise HHError("клиент hh.ru не запущен")

        last_error: HHError | None = None
        for attempt in range(3):
            token = await self._get_app_token()
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            retry_delay: float | None = None
            try:
                async with self._session.get(
                    f"{API_URL}{path}", params=params, headers=headers
                ) as resp:
                    if resp.status == 401 and attempt == 0:
                        self._token_expires_at = 0.0
                        continue
                    if resp.status == 429 and attempt < 2:
                        retry_delay = _retry_delay(resp.headers.get("Retry-After"))
                    elif resp.status != 200:
                        body = await resp.text()
                        last_error = HHError(f"hh.ru ответил {resp.status}: {body[:200]}")
                        break
                    else:
                        return await resp.json()
            except aiohttp.ClientError as e:
                raise HHError(f"нет связи с hh.ru: {e}") from e
            except asyncio.TimeoutError as e:
                raise HHError("hh.ru не ответил вовремя") from e

            if retry_delay is not None:
                log.info("hh.ru ограничил запросы, пауза %.1f с", retry_delay)
                await asyncio.sleep(retry_delay)

        raise last_error or HHError("hh.ru временно ограничил запросы")

    # Поиск вакансий

    async def search_vacancies(
        self,
        *,
        text: str,
        area: int,
        remote: bool,
        experience: str | Sequence[str] | None = None,
        salary: int | None = None,
        per_page: int = 20,
    ) -> list[dict]:
        per_page = min(max(per_page, 1), 100)
        levels = _experience_values(experience)
        per_bucket = max(1, per_page // len(levels))

        seen: set[str] = set()
        result: list[dict] = []
        for level in levels:
            if len(result) >= per_page:
                break
            items = await self._search_page(
                text=text,
                area=area,
                remote=remote,
                experience=level,
                salary=salary,
                per_page=min(per_bucket, per_page - len(result)),
            )
            for item in items:
                if item["id"] in seen:
                    continue
                seen.add(item["id"])
                result.append(item)
                if len(result) >= per_page:
                    break
        return result

    async def _search_page(
        self,
        *,
        text: str,
        area: int,
        remote: bool,
        experience: str | None,
        salary: int | None,
        per_page: int,
    ) -> list[dict]:
        params: dict = {
            "text": text,
            "area": area,
            "order_by": "publication_time",
            "per_page": per_page,
            "page": 0,
        }
        if remote:
            params["schedule"] = "remote"
        if experience:
            params["experience"] = experience
        if salary:
            params["salary"] = salary
            params["currency"] = "RUR"
            params["only_with_salary"] = True

        data = await self._get("/vacancies", params)
        return [self._normalize_vacancy(item) for item in data.get("items", [])]

    async def enrich_vacancy(self, vacancy: dict) -> dict:
        """Подмешивает полное описание. При ошибке остаётся карточка из поиска."""
        vacancy_id = vacancy.get("id")
        if not vacancy_id:
            return vacancy
        try:
            data = await self._get(f"/vacancies/{vacancy_id}")
        except HHError as e:
            log.info("Вакансия %s без полного описания: %s", vacancy_id, e)
            return vacancy

        full = self._normalize_vacancy(data)
        skills = [
            skill["name"]
            for skill in data.get("key_skills") or []
            if isinstance(skill, dict) and skill.get("name")
        ]
        full["description"] = _clean_html(data.get("description"))
        full["skills"] = skills
        if not full["requirement"]:
            full["requirement"] = vacancy.get("requirement") or ""
        if not full["responsibility"]:
            full["responsibility"] = vacancy.get("responsibility") or ""
        if full["salary"] is None:
            full["salary"] = vacancy.get("salary")
        return full

    @staticmethod
    def _normalize_vacancy(item: dict) -> dict:
        snippet = item.get("snippet") or {}
        salary = item.get("salary")
        vacancy_id = str(item.get("id", ""))
        return {
            "id": vacancy_id,
            "name": item.get("name") or "Без названия",
            "employer": (item.get("employer") or {}).get("name") or "Не указан",
            "url": item.get("alternate_url") or f"https://hh.ru/vacancy/{vacancy_id}",
            "requirement": _clean_html(snippet.get("requirement")),
            "responsibility": _clean_html(snippet.get("responsibility")),
            "description": "",
            "skills": [],
            "salary": {
                "from": salary.get("from"),
                "to": salary.get("to"),
                "currency": salary.get("currency"),
            } if salary else None,
        }

    # Регионы

    async def find_areas(self, query: str, limit: int = 10) -> list[dict]:
        if _area_query(query) is None:
            return []
        if self._areas is None:
            async with self._areas_lock:
                if self._areas is None:
                    tree = await self._get("/areas")
                    self._areas = self._flatten_russia(tree)
        return match_areas(self._areas, query, limit)

    @staticmethod
    def _flatten_russia(tree: list) -> list[tuple[str, dict]]:
        result: list[tuple[str, dict]] = []

        def walk(node: dict) -> None:
            children = node.get("areas") or []
            result.append((
                _norm(node["name"]),
                {
                    "id": int(node["id"]),
                    "name": node["name"],
                    "is_region": bool(children),
                },
            ))
            for child in children:
                walk(child)

        for country in tree:
            if country.get("name") == "Россия":
                walk(country)
                break
        return result


def _experience_values(experience: str | Sequence[str] | None) -> list[str | None]:
    if experience is None:
        return [None]
    if isinstance(experience, str):
        return [experience]
    values = [item for item in experience if item]
    return values or [None]


def _retry_delay(header: str | None) -> float:
    try:
        delay = float(header) if header else 2.0
    except ValueError:
        delay = 2.0
    return min(max(delay, 0.5), 15.0)
