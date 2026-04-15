"""Novel metadata enrichment via sonovel search API + detail page scraping.

Fetches genre, synopsis, cover image, word count, and completion status,
then auto-translates genre/synopsis via NIM LLM.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Novel

logger = logging.getLogger(__name__)


def _parse_word_count(raw: object) -> int:
    """Parse Chinese word count strings like '770万字', '1044.23万字' to int."""
    s = str(raw or "").strip()
    if not s:
        return 0
    m = re.match(r"([\d.]+)\s*万", s)
    if m:
        return int(float(m.group(1)) * 10_000)
    # Try plain integer
    digits = re.sub(r"[^\d]", "", s)
    return int(digits) if digits else 0


# Common CN webnovel genre translations — covers ~30 standard categories
_GENRE_LOOKUP: dict[str, str] = {
    # --- Qidian primary categories ---
    "玄幻": "Xuanhuan",
    "奇幻": "Fantasy",
    "武侠": "Wuxia",
    "仙侠": "Xianxia",
    "都市": "Urban",
    "现实": "Realistic",
    "军事": "Military",
    "历史": "Historical",
    "游戏": "Gaming",
    "体育": "Sports",
    "科幻": "Sci-Fi",
    "悬疑": "Mystery",
    "灵异": "Supernatural",
    "轻小说": "Light Novel",
    "言情": "Romance",
    "古代言情": "Historical Romance",
    "现代言情": "Modern Romance",
    "浪漫青春": "Young Adult Romance",
    "幻想言情": "Fantasy Romance",
    "耽美": "BL",
    "百合": "GL",
    "同人": "Fan Fiction",
    "短篇": "Short Story",
    "诗歌散文": "Poetry & Prose",
    "二次元": "ACG",
    "恐怖": "Horror",
    "冒险": "Adventure",
    "修真": "Cultivation",
    "末世": "Post-Apocalyptic",
    "穿越": "Transmigration",
    "重生": "Rebirth",
    "系统": "System",
    "网游": "VRMMO",
    "竞技": "Competitive",
    "职场": "Workplace",
    "官场": "Political",
    "校园": "Campus",
    "架空": "Alternate History",
    "权谋": "Court Intrigue",
    "宫斗": "Palace Intrigue",
    "种田": "Farming/Slice of Life",
    # --- QQ Reading categories ---
    "修仙": "Cultivation",
    "异世": "Isekai",
    "神秘": "Mystery",
    "生存": "Survival",
    "异能": "Superpower",
    "异术": "Occult",
    "高武": "Martial Arts",
    "东方玄幻": "Xuanhuan",
    "古典": "Classical",
    "宅斗": "Estate Intrigue",
    "豪门": "Elite Romance",
    "幻修": "Fantasy Cultivation",
    "穿梭": "Dimension-Hopping",
    "幻想": "Fantasy",
    # --- Compound categories (Qidian/sonovel) ---
    "仙侠奇缘": "Xianxia",
    "玄幻奇幻": "Xuanhuan",
    "都市生活": "Urban",
    "女生耽美": "BL",
}

SONOVEL_BASE = "http://localhost:7765"


async def search_sonovel(title: str) -> dict | None:
    """Search sonovel aggregated API for a novel by title.

    Returns dict with keys: category, status, wordCount, detailURL, author, title
    or None if not found.
    """
    url = f"{SONOVEL_BASE}/search/aggregated"
    params = {"kw": title}

    async with httpx.AsyncClient(timeout=15) as client:
        try:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("Sonovel search failed for %r: %s", title, exc)
            return None

    data = resp.json()
    books = data if isinstance(data, list) else data.get("data", data.get("books", []))
    if not books:
        logger.info("No sonovel results for %r", title)
        return None

    # Find best match — prefer exact title match
    best = None
    for book in books:
        book_title = book.get("title", book.get("name", ""))
        if book_title == title:
            best = book
            break
    if best is None:
        best = books[0]

    detail_url = best.get("detailURL", best.get("detail_url", best.get("url", "")))
    return {
        "title": best.get("title", best.get("name", "")),
        "author": best.get("author", ""),
        "category": best.get("category", best.get("genre", "")),
        "status": best.get("status", ""),
        "wordCount": best.get("wordCount", best.get("word_count", 0)),
        "detailURL": detail_url,
    }


async def scrape_detail_page(url: str) -> dict:
    """Scrape a sonovel detail page for og:image and intro text.

    Returns dict with keys: cover_url, synopsis.
    """
    result = {"cover_url": "", "synopsis": ""}
    if not url:
        return result

    # Ensure URL is absolute
    if url.startswith("/"):
        url = f"{SONOVEL_BASE}{url}"

    async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
        try:
            resp = await client.get(url)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("Failed to scrape detail page %s: %s", url, exc)
            return result

    soup = BeautifulSoup(resp.text, "html.parser")

    # Extract og:image
    og_image = soup.find("meta", property="og:image")
    if og_image and og_image.get("content"):
        result["cover_url"] = og_image["content"]

    # Extract synopsis — try og:description first, then common intro selectors
    og_desc = soup.find("meta", property="og:description")
    if og_desc and og_desc.get("content"):
        result["synopsis"] = og_desc["content"].strip()
    else:
        for selector in [".intro", ".book-intro", ".description", "[class*=intro]"]:
            intro = soup.select_one(selector)
            if intro:
                text = intro.get_text(strip=True)
                if len(text) > 20:
                    result["synopsis"] = text
                    break

    return result


async def download_cover(url: str, novel_id: int) -> str:
    """Download cover image and save to data/covers/<novel_id>.jpg.

    Returns the local file path, or empty string on failure.
    """
    if not url:
        return ""

    covers_dir = Path("data/covers")
    covers_dir.mkdir(parents=True, exist_ok=True)

    # Determine extension from URL
    ext = ".jpg"
    url_lower = url.lower()
    if ".png" in url_lower:
        ext = ".png"
    elif ".webp" in url_lower:
        ext = ".webp"

    local_path = covers_dir / f"{novel_id}{ext}"

    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        try:
            resp = await client.get(url)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("Failed to download cover from %s: %s", url, exc)
            return ""

    local_path.write_bytes(resp.content)
    logger.info("Saved cover to %s (%d bytes)", local_path, len(resp.content))
    return str(local_path)


def translate_genre(genre_zh: str) -> str:
    """Translate a Chinese genre string using static lookup + fallback."""
    if not genre_zh:
        return ""

    # Try direct lookup
    if genre_zh in _GENRE_LOOKUP:
        return _GENRE_LOOKUP[genre_zh]

    # Try splitting on common separators and translating each part
    parts = re.split(r"[/|,、，]", genre_zh)
    translated_parts = []
    for part in parts:
        part = part.strip()
        if part in _GENRE_LOOKUP:
            translated_parts.append(_GENRE_LOOKUP[part])
        elif part:
            translated_parts.append(part)

    return " / ".join(translated_parts) if translated_parts else genre_zh


def _resolve_provider_config(provider_name: str | None = None):
    """Resolve an APIProviderConfig for LLM calls."""
    from src.core.config import get_config

    config = get_config()
    if not provider_name:
        provider_name = (
            config.translation.routing.context_provider
            or config.translation.routing.fallback
            or config.translation.routing.default
        )
    provider = config.api.get(provider_name)
    if not provider:
        raise ValueError(f"Unknown LLM provider: {provider_name}")
    return provider


async def _llm_chat(
    provider_cfg,
    messages: list[dict[str, str]],
    temperature: float = 0.3,
    max_tokens: int = 1000,
) -> str:
    """One-shot LLM chat completion using openai SDK against a provider config."""
    import openai

    from src.modules.llm.openai_compat import _normalize_base_url

    base_url = _normalize_base_url(provider_cfg.base_url)
    api_key = (provider_cfg.api_key or "").strip() or "local"

    client = openai.AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=60.0)
    try:
        response = await client.chat.completions.create(
            model=provider_cfg.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return (response.choices[0].message.content or "").strip()
    finally:
        await client.close()


def _clean_synopsis(text: str) -> str:
    """Strip common boilerplate from scraped synopses before translation."""
    # Remove site attribution prefixes like "XX小说由YY提供精彩免费全文阅读:"
    text = re.sub(r"^.*?(?:提供|呈现)(?:精彩)?(?:免费)?(?:全文)?阅读[：:]\s*", "", text)
    # Remove trailing promo for other books: "======新书《...》...请多多支持~"
    text = re.sub(r"={2,}.*$", "", text, flags=re.DOTALL)
    # Remove URLs
    text = re.sub(r"https?://\S+", "", text)
    # Remove "新书《...》请多多支持" even without ===
    text = re.sub(r"新书《[^》]+》.*$", "", text, flags=re.DOTALL)
    return text.strip()


async def translate_synopsis_llm(
    synopsis_zh: str,
    title: str,
    *,
    provider_name: str | None = None,
) -> str:
    """Translate a Chinese synopsis to English via LLM."""
    if not synopsis_zh or len(synopsis_zh.strip()) < 10:
        return ""

    synopsis_zh = _clean_synopsis(synopsis_zh)
    if len(synopsis_zh) < 10:
        return ""

    provider_cfg = _resolve_provider_config(provider_name)

    system_msg = (
        "You are a professional Chinese-to-English translator specializing in web novel descriptions. "
        "Translate the following novel synopsis naturally and fluently. "
        "Keep character names in their romanized/translated forms. "
        "IMPORTANT: Strip any boilerplate before translating — remove site attributions "
        "(e.g. '由XX小说提供', '免费阅读'), promotional text for other books (e.g. '新书《...》'), "
        "URLs, and reader solicitations (e.g. '请多多支持'). Translate ONLY the actual synopsis content. "
        "Output ONLY the English translation as plain text — no labels, no 'Title:', no 'Synopsis:', "
        "no markdown headers, no prefixes. Just the translated text."
    )
    user_msg = f"Novel title: {title}\n\nSynopsis:\n{synopsis_zh}"

    try:
        translated = await _llm_chat(
            provider_cfg,
            [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            temperature=0.3,
            max_tokens=1000,
        )
        logger.info("Translated synopsis (%d chars → %d chars)", len(synopsis_zh), len(translated))
        return translated
    except Exception as exc:
        logger.warning("Synopsis translation failed: %s", exc)
        return ""


async def translate_author_title_llm(
    author_zh: str,
    title_zh: str,
    *,
    provider_name: str | None = None,
) -> dict[str, str]:
    """Romanize Chinese author name and translate novel title to English via LLM.

    Returns dict with keys 'author' (romanized) and 'title' (English).
    """
    if not author_zh and not title_zh:
        return {"author": "", "title": ""}

    provider_cfg = _resolve_provider_config(provider_name)

    system_msg = (
        "You are a Chinese-to-English translator for web novel metadata. "
        "Given a Chinese author name and novel title, output a JSON object with two keys:\n"
        '"author": the author name romanized in pinyin (capitalize each word, e.g. "Yun Ji")\n'
        '"title": the novel title translated to English (natural, concise)\n'
        "Output ONLY the JSON object, no markdown fences, no explanation."
    )
    user_msg = f"Author: {author_zh}\nTitle: {title_zh}"

    try:
        raw = await _llm_chat(
            provider_cfg,
            [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
            temperature=0.2,
            max_tokens=200,
        )
        cleaned = raw.strip()
        # Strip thinking model reasoning tags (e.g. DeepSeek <think>...</think>)
        if "</think>" in cleaned:
            cleaned = cleaned.split("</think>", 1)[-1].strip()
        # Strip markdown fences
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        result = json.loads(cleaned)
        return {
            "author": str(result.get("author", "")).strip(),
            "title": str(result.get("title", "")).strip(),
        }
    except Exception as exc:
        logger.warning("Author/title translation failed: %s", exc)
        return {"author": "", "title": ""}


async def translate_genre_llm(
    genre_zh: str,
    *,
    provider_name: str | None = None,
) -> str:
    """Translate genre via LLM as fallback when static lookup doesn't fully resolve."""
    if not genre_zh:
        return ""

    # Try static first
    static = translate_genre(genre_zh)
    # If static resolved everything (no CJK remaining), use it
    if static and not re.search(r"[\u4e00-\u9fff]", static):
        return static

    provider_cfg = _resolve_provider_config(provider_name)

    try:
        return await _llm_chat(
            provider_cfg,
            [
                {"role": "system", "content": "Translate the following Chinese novel genre/category to English. Output ONLY the English translation."},
                {"role": "user", "content": genre_zh},
            ],
            temperature=0.1,
            max_tokens=100,
        )
    except Exception as exc:
        logger.warning("Genre LLM translation failed: %s", exc)
        return static


async def enrich_novel(
    novel_id: int,
    session_factory: async_sessionmaker[AsyncSession],
    *,
    force: bool = False,
    skip_translate: bool = False,
    skip_cover: bool = False,
) -> bool:
    """Orchestrate novel metadata enrichment: search → scrape → download → translate → update DB.

    Returns True if enrichment was performed, False if skipped.
    """
    async with session_factory() as session:
        novel = await session.get(Novel, novel_id)
        if novel is None:
            logger.error("Novel %d not found", novel_id)
            return False

        # Skip if already enriched (unless forced)
        if not force and novel.genre_original:
            logger.info("Novel %d already enriched, skipping (use --force to re-enrich)", novel_id)
            return False

        title = novel.original_title or novel.title
        logger.info("Enriching novel %d: %s", novel_id, title)

    # Search sonovel
    search_result = await search_sonovel(title)
    if search_result is None:
        logger.warning("No sonovel results for novel %d (%s)", novel_id, title)
        return False

    category = search_result.get("category", "")
    status = search_result.get("status", "")
    word_count = search_result.get("wordCount", 0)
    detail_url = search_result.get("detailURL", "")

    logger.info(
        "Sonovel match: category=%s, status=%s, wordCount=%s, detailURL=%s",
        category, status, word_count, detail_url,
    )

    # Scrape detail page for cover + synopsis
    detail = await scrape_detail_page(detail_url)
    cover_url = detail.get("cover_url", "")
    synopsis_zh = detail.get("synopsis", "")

    # Download cover
    cover_local = ""
    if not skip_cover and cover_url:
        cover_local = await download_cover(cover_url, novel_id)

    # Translate genre + synopsis
    genre_en = ""
    synopsis_en = ""
    author_title: dict[str, str] = {}
    if not skip_translate:
        genre_en = await translate_genre_llm(category)
        synopsis_en = await translate_synopsis_llm(synopsis_zh, title)
        author_title = await translate_author_title_llm(
            search_result.get("author", ""),
            title,
        )

    # Update DB
    async with session_factory() as session:
        novel = await session.get(Novel, novel_id)
        if novel is None:
            return False

        novel.genre_original = category
        novel.genre_translated = genre_en
        novel.synopsis_original = synopsis_zh
        novel.synopsis_translated = synopsis_en
        novel.cover_url = cover_url
        if cover_local:
            novel.cover_local_path = cover_local
        novel.word_count = _parse_word_count(word_count)
        novel.completion_status = status
        if search_result.get("author") and not novel.author:
            novel.author = search_result["author"]
        if author_title.get("author"):
            novel.author_romanized = author_title["author"]
        if author_title.get("title"):
            novel.title = author_title["title"]

        await session.commit()

    logger.info("Enrichment complete for novel %d", novel_id)
    return True
