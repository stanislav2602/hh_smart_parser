import asyncio
import contextlib
import html
import logging

import aiohttp
from aiogram import BaseMiddleware, Bot, Dispatcher, F, Router, types
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.utils.keyboard import InlineKeyboardBuilder

from config import Settings, load_settings
from hh_api import EXPERIENCE_BY_LEVEL, HHClient, HHError, _area_query
from scorer import (
    LLMUnavailable,
    MAX_RESUME_CHARS,
    THRESHOLDS,
    Score,
    check_ollama,
    score_vacancy,
)

log = logging.getLogger(__name__)
router = Router()

MAX_SALARY = 10_000_000
CURRENCY_SYMBOLS = {"RUR": "₽", "RUB": "₽", "USD": "$", "EUR": "€", "KZT": "₸", "BYR": "Br"}
_searches: dict[int, asyncio.Task] = {}


class SearchForm(StatesGroup):
    keywords = State()
    city_input = State()
    resume = State()
    salary = State()
    work_format = State()
    level = State()
    threshold = State()


class AllowlistMiddleware(BaseMiddleware):
    def __init__(self, allowed: frozenset[int]):
        self._allowed = allowed

    async def __call__(self, handler, event, data):
        if not self._allowed:
            return await handler(event, data)
        user = data.get("event_from_user")
        if user is not None and user.id in self._allowed:
            return await handler(event, data)
        if isinstance(event, types.Message):
            await event.answer("Этот бот закрыт для посторонних.")
        elif isinstance(event, types.CallbackQuery):
            await event.answer("Этот бот закрыт для посторонних.", show_alert=True)
        return None


def cancel_user_search(user_id: int) -> bool:
    task = _searches.pop(user_id, None)
    if task and not task.done():
        task.cancel()
        return True
    return False


# --- Клавиатуры ---

def _kb(rows: list[tuple[str, str]], width: int):
    builder = InlineKeyboardBuilder()
    for text, callback in rows:
        builder.button(text=text, callback_data=callback)
    builder.adjust(width)
    return builder.as_markup()


def format_kb():
    return _kb([
        ("🏠 Только удалёнка", "format:remote"),
        ("🏢 Любой формат (офис/гибрид)", "format:any"),
    ], 1)


def level_kb():
    return _kb([
        ("Без опыта / Стажёр", "lvl:junior"),
        ("Специалист (1–3 года)", "lvl:middle"),
        ("Старший (от 3 лет)", "lvl:senior"),
        ("Ведущий / Руководитель", "lvl:lead"),
    ], 2)


def threshold_kb():
    return _kb([
        ("Строгий (60+)", "thresh:60"),
        ("Средний (40+)", "thresh:40"),
        ("Лояльный (20+)", "thresh:20"),
    ], 3)


# --- Форматирование ---

def parse_salary(text: str) -> int | None:
    raw = text.replace(" ", "").replace("\u00a0", "").replace("_", "").replace("₽", "")
    try:
        salary = int(raw)
    except ValueError:
        return None
    if not 0 <= salary <= MAX_SALARY:
        return None
    return salary


def format_salary(salary: dict | None) -> str:
    if not salary:
        return "не указана"
    parts = []
    if salary.get("from"):
        parts.append(f"от {salary['from']:,}".replace(",", " "))
    if salary.get("to"):
        parts.append(f"до {salary['to']:,}".replace(",", " "))
    if not parts:
        return "не указана"
    code = salary.get("currency") or ""
    return f"{' '.join(parts)} {CURRENCY_SYMBOLS.get(code, code)}".strip()


def format_vacancy(vac: dict, score: Score) -> str:
    esc = html.escape
    return (
        f"💼 <b>{esc(vac['name'])}</b>\n"
        f"🏢 {esc(vac['employer'])}\n"
        f"💰 {esc(format_salary(vac['salary']))}\n"
        f"🤖 <b>Оценка:</b> {score.score}/100\n"
        f"📝 {esc(score.reason)}\n"
        f"🔗 <a href=\"{esc(vac['url'])}\">Открыть на hh.ru</a>"
    )


async def safe_edit(message: types.Message, text: str) -> None:
    """Обновляет сообщение статуса, не роняя поиск при ошибке Telegram."""
    try:
        await message.edit_text(text)
    except TelegramAPIError as e:
        log.debug("Не удалось обновить статус: %s", e)


# --- Команды ---

@router.message(Command("start"))
async def cmd_start(msg: types.Message):
    await msg.answer(
        "Привет! Я ищу вакансии на hh.ru и оцениваю их под твоё резюме "
        "с помощью локальной нейросети.\n\n"
        "/search — настроить фильтры и запустить поиск\n"
        "/cancel — отменить анкету или остановить уже идущий поиск"
    )


@router.message(Command("cancel"))
async def cmd_cancel(msg: types.Message, state: FSMContext):
    await state.clear()
    stopped = cancel_user_search(msg.from_user.id)
    if stopped:
        await msg.answer("Поиск остановлен. Нажми /search, чтобы начать заново.")
        return
    await msg.answer("Поиск отменён. Нажми /search, чтобы начать заново.")


@router.message(Command("search"))
async def cmd_search(msg: types.Message, state: FSMContext):
    cancel_user_search(msg.from_user.id)
    await state.clear()
    await msg.answer(
        "🔍 Введи ключевые слова, до двух через запятую "
        "(например: <code>Python, Django</code>):",
        parse_mode="HTML",
    )
    await state.set_state(SearchForm.keywords)


# --- Шаги анкеты ---

@router.message(SearchForm.keywords, F.text)
async def on_keywords(msg: types.Message, state: FSMContext):
    parts = [p.strip() for p in msg.text.split(",") if p.strip()]
    if not parts:
        await msg.answer("Ключевые слова не могут быть пустыми.")
        return

    note = ""
    if len(parts) > 2:
        note = f"\n⚠️ Беру только первые два: {html.escape(', '.join(parts[:2]))}"
    parts = parts[:2]
    text = " OR ".join(parts) if len(parts) > 1 else parts[0]

    await state.update_data(keywords=text[:200])
    await msg.answer(
        "📍 Напиши город или область "
        "(например: <code>Москва</code>, <code>Питер</code>).\n"
        "Для поиска по всей стране напиши <code>Россия</code>." + note,
        parse_mode="HTML",
    )
    await state.set_state(SearchForm.city_input)


@router.message(SearchForm.city_input, F.text)
async def on_city(msg: types.Message, state: FSMContext, hh: HHClient):
    query = msg.text.strip()
    if _area_query(query) is None:
        await msg.answer("Напиши название подлиннее: «Питер», «Казань» или «Россия».")
        return
    try:
        areas = await hh.find_areas(query)
    except HHError as e:
        await msg.answer(f"Не удалось загрузить список городов: {e}")
        return

    if not areas:
        await msg.answer(
            "Ничего не найдено. Попробуй написать иначе, например «Питер» или «Ленинградская».\n"
            "Для поиска по всей стране напиши «Россия»."
        )
        return

    await state.update_data(city_options={str(a["id"]): a for a in areas})
    rows = [
        (f"{'🗺' if a['is_region'] else '🏙'} {a['name']}", f"city:{a['id']}")
        for a in areas
    ]
    await msg.answer(
        "Выбери подходящий вариант.\n"
        "Чтобы искать по всей стране, выбери «Россия».",
        reply_markup=_kb(rows, 2),
    )


@router.callback_query(SearchForm.city_input, F.data.startswith("city:"))
async def on_city_chosen(call: types.CallbackQuery, state: FSMContext):
    data = await state.get_data()
    area = (data.get("city_options") or {}).get(call.data.split(":", 1)[1])
    if not area:
        await call.answer("Список устарел, введи город заново", show_alert=True)
        return

    await state.update_data(area=area["id"], area_name=area["name"], city_options=None)
    await call.message.edit_text(
        f"📍 Регион: {html.escape(area['name'])}\n\n"
        "📝 Кратко опиши опыт и навыки (или вставь кусок резюме):",
        parse_mode="HTML",
    )
    await state.set_state(SearchForm.resume)
    await call.answer()


@router.message(SearchForm.resume, F.text)
async def on_resume(msg: types.Message, state: FSMContext):
    resume = msg.text.strip()
    if len(resume) < 20:
        await msg.answer("Опиши опыт подробнее, хотя бы пару предложений.")
        return

    await state.update_data(resume=resume[:MAX_RESUME_CHARS])
    await msg.answer(
        "💰 Введи минимальную зарплату в рублях (или <code>0</code>, если не важно):",
        parse_mode="HTML",
    )
    await state.set_state(SearchForm.salary)


@router.message(SearchForm.salary, F.text)
async def on_salary(msg: types.Message, state: FSMContext):
    salary = parse_salary(msg.text)
    limit = f"{MAX_SALARY:,}".replace(",", " ")
    if salary is None:
        await msg.answer(
            f"Введи число от 0 до {limit}, например <code>100000</code>.",
            parse_mode="HTML",
        )
        return

    await state.update_data(salary=salary or None)
    await msg.answer("💼 Какой формат работы тебе интересен?", reply_markup=format_kb())
    await state.set_state(SearchForm.work_format)


@router.callback_query(SearchForm.work_format, F.data.startswith("format:"))
async def on_format(call: types.CallbackQuery, state: FSMContext):
    remote = call.data == "format:remote"
    await state.update_data(remote=remote)
    await call.message.edit_text("🎓 Какой уровень специалиста ищем?", reply_markup=level_kb())
    await state.set_state(SearchForm.level)
    await call.answer()


@router.callback_query(SearchForm.level, F.data.startswith("lvl:"))
async def on_level(call: types.CallbackQuery, state: FSMContext):
    level = call.data.split(":", 1)[1]
    if level not in EXPERIENCE_BY_LEVEL:
        await call.answer("Неизвестный уровень", show_alert=True)
        return

    await state.update_data(level=level)
    await call.message.edit_text(
        "🎯 Насколько строго оценивать совпадение?", reply_markup=threshold_kb()
    )
    await state.set_state(SearchForm.threshold)
    await call.answer()


# --- Основной поиск ---

@router.callback_query(SearchForm.threshold, F.data.startswith("thresh:"))
async def on_threshold(
    call: types.CallbackQuery,
    state: FSMContext,
    hh: HHClient,
    http: aiohttp.ClientSession,
    settings: Settings,
    llm: asyncio.Semaphore,
):
    raw = call.data.split(":", 1)[1]
    if raw not in {str(item) for item in THRESHOLDS}:
        await call.answer("Неизвестный порог. Нажми /search.", show_alert=True)
        return
    threshold = int(raw)
    data = await state.get_data()
    needed = ("keywords", "area", "remote", "level", "resume")
    if any(key not in data for key in needed):
        await state.clear()
        await call.answer("Анкета устарела. Нажми /search.", show_alert=True)
        return

    await state.clear()
    await call.answer()
    user_id = call.from_user.id
    cancel_user_search(user_id)
    status = await call.message.edit_text(
        f"🔄 Ищу вакансии (порог {threshold}%)…\n/cancel — остановить"
    )
    task = asyncio.create_task(
        _run_search(
            message=status,
            user_id=user_id,
            data=data,
            threshold=threshold,
            hh=hh,
            http=http,
            settings=settings,
            llm=llm,
        ),
        name=f"search-{user_id}",
    )
    _searches[user_id] = task


async def _run_search(
    *,
    message: types.Message,
    user_id: int,
    data: dict,
    threshold: int,
    hh: HHClient,
    http: aiohttp.ClientSession,
    settings: Settings,
    llm: asyncio.Semaphore,
) -> None:
    try:
        await _search_and_score(
            message=message,
            data=data,
            threshold=threshold,
            hh=hh,
            http=http,
            settings=settings,
            llm=llm,
        )
    except asyncio.CancelledError:
        with contextlib.suppress(TelegramAPIError, asyncio.CancelledError):
            await message.edit_text("Поиск остановлен. /search — начать заново.")
        raise
    except Exception:
        log.exception("Поиск пользователя %s завершился ошибкой", user_id)
        await safe_edit(message, "❌ Поиск прервался из-за внутренней ошибки. Попробуй /search.")
    finally:
        if _searches.get(user_id) is asyncio.current_task():
            _searches.pop(user_id, None)


async def _search_and_score(
    *,
    message: types.Message,
    data: dict,
    threshold: int,
    hh: HHClient,
    http: aiohttp.ClientSession,
    settings: Settings,
    llm: asyncio.Semaphore,
) -> None:
    try:
        vacancies = await hh.search_vacancies(
            text=data["keywords"],
            area=data["area"],
            remote=data["remote"],
            experience=EXPERIENCE_BY_LEVEL[data["level"]],
            salary=data.get("salary"),
            per_page=20,
        )
    except HHError as e:
        await safe_edit(message, f"❌ Ошибка hh.ru: {e}")
        return

    if not vacancies:
        await safe_edit(
            message,
            "По этим фильтрам вакансий не найдено. "
            "Попробуй изменить запрос или регион (/search).",
        )
        return

    total = len(vacancies)
    found = 0
    failed = 0

    for i, vac in enumerate(vacancies, 1):
        await safe_edit(
            message,
            f"🤖 Оцениваю вакансии: {i}/{total}, подходящих пока: {found}\n"
            "/cancel — остановить",
        )
        vac = await hh.enrich_vacancy(vac)

        try:
            async with llm:
                score = await score_vacancy(
                    http,
                    url=settings.ollama_url,
                    model=settings.ollama_model,
                    vacancy=vac,
                    resume=data["resume"],
                    level=data["level"],
                    salary_text=format_salary(vac["salary"]),
                )
        except LLMUnavailable as e:
            await safe_edit(
                message,
                f"❌ Нейросеть недоступна: {e}\n"
                "Проверь, что Ollama запущена и модель скачана.",
            )
            return

        if score.error:
            failed += 1
            continue

        if score.score >= threshold:
            found += 1
            try:
                await message.answer(
                    format_vacancy(vac, score),
                    parse_mode="HTML",
                    link_preview_options=types.LinkPreviewOptions(is_disabled=True),
                )
            except TelegramAPIError as e:
                log.warning("Не удалось отправить вакансию %s: %s", vac["id"], e)
            await asyncio.sleep(0.4)

    summary = f"Готово: подходящих {found} из {total}."
    if failed:
        summary += f"\n⚠️ Не удалось разобрать ответ модели для {failed} вакансий."
    if found == 0:
        summary += (
            f"\nНи одна вакансия не прошла порог {threshold}%. "
            "Попробуй «Лояльный» или другой запрос."
        )
    summary += "\n\n/search — новый поиск."
    await message.answer(summary)


# --- Прочие сообщения ---

@router.message(SearchForm.work_format)
@router.message(SearchForm.level)
@router.message(SearchForm.threshold)
async def on_expected_button(msg: types.Message):
    await msg.answer("Здесь нужен выбор кнопкой под сообщением выше. Отмена: /cancel.")


@router.message(StateFilter(SearchForm.keywords, SearchForm.city_input,
                             SearchForm.resume, SearchForm.salary))
async def on_unexpected_input(msg: types.Message):
    await msg.answer("Нужен текстовый ответ. Отмена: /cancel.")


@router.callback_query()
async def on_stale_callback(call: types.CallbackQuery):
    await call.answer("Эта кнопка больше не активна. Нажми /search.", show_alert=True)


# --- Запуск ---

async def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    settings = load_settings()

    tg_session = (
        AiohttpSession(proxy=settings.telegram_proxy)
        if settings.telegram_proxy
        else AiohttpSession()
    )
    bot = Bot(token=settings.bot_token, session=tg_session)

    hh = HHClient(settings.hh_client_id, settings.hh_client_secret, settings.hh_user_agent)
    await hh.start()
    http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300))

    warning = await check_ollama(http, settings.ollama_url, settings.ollama_model)
    if warning:
        log.warning("Проверка Ollama: %s", warning)
    else:
        log.info("Ollama готова, модель %s", settings.ollama_model)

    allow = AllowlistMiddleware(settings.allowed_user_ids)
    router.message.middleware(allow)
    router.callback_query.middleware(allow)

    dp = Dispatcher()
    dp.include_router(router)
    dp["settings"] = settings
    dp["hh"] = hh
    dp["http"] = http
    dp["llm"] = asyncio.Semaphore(1)

    try:
        log.info("Бот запущен")
        await dp.start_polling(bot)
    finally:
        for task in list(_searches.values()):
            task.cancel()
        await hh.close()
        await http.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
