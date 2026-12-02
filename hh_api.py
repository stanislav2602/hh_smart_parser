import asyncio
import html
import logging
import re
import time

import aiohttp

log = logging.getLogger(__name__)

API_URL = "https://api.hh.ru"
TOKEN_URL = "https://hh.ru/oauth/token"

# hh.ru принимает одно значение experience за запрос
EXPERIENCE_BY_LEVEL = {
    "junior": "noExperience",
    "middle": "between1And3",
    "senior": "between3And6",
    "lead": "moreThan6",
}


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
        token = await self._get_app_token()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            async with self._session.get(f"{API_URL}{path}", params=params, headers=headers) as resp:
                if resp.status == 401:
                    # Токен мог протухнуть, при следующем запросе возьмём новый
                    self._token_expires_at = 0.0
                if resp.status != 200:
                    body = await resp.text()
                    raise HHError(f"hh.ru ответил {resp.status}: {body[:200]}")
                return await resp.json()
        except aiohttp.ClientError as e:
            raise HHError(f"нет связи с hh.ru: {e}") from e
        except asyncio.TimeoutError as e:
            raise HHError("hh.ru не ответил вовремя") from e

    # Поиск вакансий

    async def search_vacancies(
        self,
        *,
        text: str,
        area: int,
        remote: bool,
        experience: str | None = None,
        salary: int | None = None,
        per_page: int = 20,
    ) -> list[dict]:
        params: dict = {
            "text": text,
            "area": area,
            "order_by": "publication_time",
            "per_page": min(per_page, 100),
            "page": 0,
        }
        if remote:
            params["schedule"] = "remote"
        if experience:
            params["experience"] = experience
        if salary:
            params["salary"] = salary

        data = await self._get("/vacancies", params)
        return [self._normalize_vacancy(item) for item in data.get("items", [])]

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
            "salary": {
                "from": salary.get("from"),
                "to": salary.get("to"),
                "currency": salary.get("currency"),
            } if salary else None,
        }

    # Регионы

    async def find_areas(self, query: str, limit: int = 10) -> list[dict]:
        if self._areas is None:
            async with self._areas_lock:
                if self._areas is None:
                    tree = await self._get("/areas")
                    self._areas = self._flatten_russia(tree)

        q = _norm(query)
        matched = [(norm, area) for norm, area in self._areas if q in norm]
        # Точное совпадение первым, затем города, потом регионы
        matched.sort(key=lambda na: (na[0] != q, na[1]["is_region"]))
        return [area for _, area in matched[:limit]]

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