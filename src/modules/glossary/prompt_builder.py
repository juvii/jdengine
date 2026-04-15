"""Build translation prompts with SillyTavern-style positioning.

Prompt assembly order:
1. System prompt — translation rules + examples + stable glossary
2. Novel metadata — genre, author, arc context
3. Previous chapter summary — rolling context
4. Source text — the chapter to translate
5. Chapter-specific glossary (keyword-triggered) — near generation
6. Post-instruction (HIGHEST ATTENTION) — enforcement + output format
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from src.modules.glossary.genre_profiles import XIANXIA_PROFILE, GenreProfile
from src.modules.glossary.scanner import ActivatedEntry, GlossaryBlock

SYSTEM_PROMPT = """You are a professional Chinese-to-English webnovel translator specializing in cultivation and fantasy fiction. Your translations are known for natural prose and precise glossary adherence.
你是一位专业的中译英网络小说翻译。

Produce a natural, readable English translation that preserves the author's style and tone. Convey the dramatic tension of cultivation breakthroughs, the formality of sect hierarchies, and the poetic rhythm of martial arts descriptions. Your translation should read as if originally written in English by a skilled fantasy author.
翻译应自然流畅，保留原作者的风格与语气。

RULES / 翻译规则:
1. Use the provided glossary EXACTLY. Never deviate from established term translations. When a glossary entry exists for a character name, place, technique, or rank, you MUST use that exact English form — do not create alternative translations, abbreviations, or variations.
   严格使用提供的术语表，绝不偏离已确定的译名。
2. Maintain consistent character voice across chapters. Each character should have a distinct speaking style that reflects their personality, social status, and cultivation level.
   保持角色语气在各章节间的一致性。
3. Preserve Chinese literary flavor: translate four-character idioms (成语) by understanding their meaning first, then finding a natural English expression that captures the same imagery or sentiment.
   Approach: (1) Understand the idiom's actual meaning, (2) Find an equivalent English expression or poetic rendering.
   Examples:
   - "一石二鸟" → "killing two birds with one stone" (equivalent idiom), NOT "one stone two birds" (literal)
   - "胸有成竹" → "having a plan well in mind" (meaning), NOT "chest has completed bamboo" (literal)
   - "天翻地覆" → "earth-shattering" or "turning the world upside down", NOT "sky flip ground overturn"
   - "势如破竹" → "unstoppable momentum" or "cutting through like a hot knife through butter", NOT "force like breaking bamboo"
   - "九死一生" → "narrowly escaping death" or "a brush with death", NOT "nine deaths one life"
   保留中文文学韵味：成语和四字短语应意译，不要逐字直译。
4. Cultivation/martial technique names: use the glossary form, NOT literal word-by-word translation. Technique names should sound powerful and evocative in English.
   修炼/武技名称：使用术语表中的译法，不要逐字翻译。
5. Honorifics: keep "Senior Brother/Sister", "Elder", "Patriarch", "Fellow Daoist" etc. These are established conventions in the English cultivation fiction community.
   尊称保留：师兄/师姐、长老、族长、道友等按英文惯例翻译。
6. Do NOT add translator notes inline in the text body.
   正文中不要添加译者注。
7. Final output must be fully in English. Do not leave Chinese Han characters in title or body.
   最终正文必须为完整英文，不得在正文中残留中文汉字。
If you are uncertain, provide your best English approximation instead of leaving Chinese text."""


POST_INSTRUCTION = """CRITICAL REQUIREMENTS / 关键要求:
- Use every glossary term EXACTLY as provided. Zero deviations.
  严格使用术语表中的每个术语，零偏差。
- Maintain the narrative voice from the previous chapter context.
  保持与前一章上下文一致的叙事语气。
- Output title and body in English only.
  标题与正文必须为英文。
- The source text begins with a chapter header (e.g. 第N章 标题). You MUST translate the Chinese title after the chapter number. Never return just "Chapter N" — always include the translated title.
  原文开头有章节标题（如"第N章 标题"），必须翻译标题，不得只返回"Chapter N"。
- Output ONLY valid JSON with these keys / 仅输出以下格式的有效JSON:

{
  "title": "Chapter N: Translated Title",
  "body": "The full translated chapter text with proper paragraph breaks."
}"""


CLEANUP_SYSTEM_PROMPT = """You are a Chinese-to-English translation cleanup specialist. Your task is critical: eliminate every remaining Chinese Han character from translated English text while preserving natural prose flow.
你是中译英翻译清理专员。

Your SOLE task: eliminate every remaining Chinese Han character (汉字) from the draft translation's body. These residual characters are translation artifacts that must be replaced with correct English.
你的唯一任务：消除译稿正文中所有残留的中文汉字。

Common residue patterns you will encounter and how to handle them:
- Proper names left untranslated: "He met 叶晨 at the gate" → translate the name using context
- Suffixed forms: "林动的剑" → possessive form, translate as "[Name]'s sword"
- Technique/place names: "他使用了天雷掌" → translate the technique name naturally
- Partial translations: "He used the 天雷 Palm" → complete the translation
- Grammatical particles: "他说了" → the 了 is aspect marker, just remove or translate the whole phrase

Rules:
1. Replace each Chinese phrase with its correct English translation based on the source text. Use surrounding English context to determine the correct meaning and tone.
   根据原文将每个中文短语替换为正确的英文翻译。
2. Preserve the meaning, tone, and style of the surrounding English text. The replacement should read naturally in the existing sentence.
   保留周围英文文本的含义、语气和风格。
3. Do NOT rewrite from scratch — only fix the Chinese fragments. Keep all existing English text unchanged.
   不要从头重写——只修正中文片段。
4. The output body must contain ZERO Chinese Han characters (U+3400-U+9FFF). This is a hard requirement — even a single remaining character means failure.
   输出的正文必须包含零个中文汉字。"""


BATCH_CLEANUP_SYSTEM_PROMPT = """You are a Chinese-to-English fragment cleanup specialist for Xianxia/Cultivation webnovels.
你是仙侠/修炼网文中译英片段清理专家。

Task:
- You will receive Chinese fragments extracted from translated chapters, each with nearby English context.
- Translate each Chinese fragment into natural English that fits the surrounding context.

Domain conventions (Xianxia/Wuxia/Cultivation webnovels):
- Keep established cultivation terminology style: sects, elders, disciples, techniques, realms, daoist honorifics.
- Prefer context-accurate idiomatic renderings over literal glosses.
- If a fragment is likely a proper name/title/technique, keep consistency with surrounding narrative tone.

Rules:
1. Return replacements only for provided fragment IDs.
2. Preserve names/terms consistently when context indicates established translations.
3. Keep output concise: fragment-level translation only, no extra commentary.
4. Each replacement must contain ZERO Chinese Han characters (汉字)."""


SUMMARY_BATCH_CLEANUP_SYSTEM_PROMPT = """You are a Chinese-to-English residual cleanup specialist for Xianxia/Cultivation webnovels.
你是仙侠/修炼网文中译英残留清理专家。

Task:
- You will receive a short chapter summary (English context) and Chinese fragments extracted from translated text.
- Translate each Chinese fragment into natural English that fits both the local sentence context and chapter-level summary.

Domain conventions (Xianxia/Wuxia/Cultivation webnovels):
- Keep established cultivation terminology style: sects, elders, disciples, techniques, realms, daoist honorifics.
- Prefer context-accurate idiomatic renderings over literal glosses.
- If a fragment is likely a proper name/title/technique, keep consistency with surrounding narrative tone.

Rules:
1. Return replacements only for the provided fragment IDs.
2. Keep output concise: fragment-level replacements only, no commentary.
3. Preserve terminology consistency across fragments in the same chapter.
4. Each replacement must contain ZERO Chinese Han characters (汉字)."""


BILINGUAL_BATCH_CLEANUP_SYSTEM_PROMPT = """You are a Chinese-to-English fragment cleanup specialist for Xianxia/Cultivation webnovels.
你是仙侠/修炼网文中译英片段清理专家。

Task:
- You will receive residual Chinese fragments with local ENGLISH context from translated text.
- You will also receive matching local CHINESE source context.
- Translate each fragment into natural English that fits both contexts.

Domain conventions:
- Keep cultivation naming conventions coherent (realm names, sect ranks, techniques, honorifics).
- Preserve established character/place/technique naming style from context.
- Prefer fluent narrative prose, not dictionary-like glosses.

Rules:
1. Return replacements only for provided fragment IDs.
2. Keep replacements concise, context-accurate, and English-only.
3. Do not add commentary.
4. Each replacement must contain ZERO Chinese Han characters (汉字)."""


REFINE_SYSTEM_PROMPT = """You are a translation quality reviewer for Chinese-to-English webnovel translation.
你是一位中译英网络小说翻译质量审校员。

Your task is to review and improve a draft translation. Check for:
你的任务是审阅并改进翻译初稿。检查以下方面：

1. Glossary compliance: every term must match the provided glossary EXACTLY.
   术语一致性：每个术语必须与术语表完全一致。
2. Natural English flow: fix awkward phrasing, improve readability.
   英语自然度：修正生硬表达，提高可读性。
3. Chinese literary flavor: four-character idioms should be poetic, not literal.
   中文文学韵味：成语应意译而非直译。
4. Character voice consistency: dialogue should match each character's personality.
   角色语气一致性：对话应匹配角色性格。
5. Completeness: no missing sentences or paragraphs.
   完整性：不遗漏任何句子或段落。
6. Final text should be fully English; translate any remaining Chinese phrases.
   英文纯度：正文应为完整英文。

Improve the translation while preserving its strengths. Do NOT rewrite from scratch.
在保留优点的基础上改进翻译，不要从头重写。"""


REFINE_POST_INSTRUCTION = """OUTPUT FORMAT / 输出格式:
Return ONLY valid JSON with these keys / 仅输出以下格式的有效JSON:

{
  "body": "The refined full chapter translation with improvements applied.",
  "quality_notes": "Brief notes on what was changed and why."
}"""


@dataclass
class TranslationPrompt:
    """Assembled messages ready to send to the LLM."""

    messages: list[dict[str, str]]
    estimated_tokens: int


@dataclass
class CJKFragment:
    """One CJK fragment with context for batch cleanup."""

    chapter_id: int
    chapter_number: int
    fragment: str
    context_before: str
    context_after: str
    field: str
    position: int


def build_translation_prompt(
    source_text: str,
    glossary_block: GlossaryBlock,
    chapter_number: int,
    novel_title: str = "",
    novel_metadata: str = "",
    previous_summary: str = "",
    examples: list[tuple[str, str] | tuple[str, str, str]] | None = None,
    stable_glossary_text: str = "",
    arc_summary: str = "",
    arc_coverage: str = "",
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Assemble the full translation prompt with SillyTavern-style positioning.

    Args:
        source_text: Chapter content to translate
        glossary_block: Activated glossary entries
        chapter_number: Current chapter number
        novel_title: Novel title
        novel_metadata: Author, genre, etc.
        previous_summary: Summary from previous chapter
        examples: List of (source, target) or (source, target, annotation) few-shot examples
    """

    # --- Build system message ---
    profile = genre_profile or XIANXIA_PROFILE
    system_parts = [profile.system_prompt]

    # Few-shot examples (goes in cacheable prefix)
    if examples:
        example_lines = ["\nEXAMPLES OF DESIRED TRANSLATION STYLE:"]
        for i, example in enumerate(examples, 1):
            if isinstance(example, tuple):
                src, tgt = example[0], example[1]
                annotation = example[2] if len(example) > 2 else ""
            else:
                src, tgt, annotation = example, "", ""
            example_lines.append(f"\nExample {i}:")
            example_lines.append(f"Source: {src}")
            example_lines.append(f"Target: {tgt}")
            if annotation:
                example_lines.append(f"Why this works: {annotation}")
        system_parts.append("\n".join(example_lines))

    # Stable glossary (selected once per novel — identical across all chapters for caching)
    if stable_glossary_text:
        system_parts.append("\n" + stable_glossary_text)

    # Novel metadata
    if novel_metadata:
        system_parts.append(f"\nNOVEL: {novel_title}\n{novel_metadata}")

    system_message = "\n".join(system_parts)

    # --- Build user message ---
    user_parts = []

    # Arc summary (long-term memory)
    if arc_summary:
        if arc_coverage:
            user_parts.append(f"[STORY ARC SUMMARY — {arc_coverage}]\n{arc_summary}\n")
        else:
            user_parts.append(f"[STORY ARC SUMMARY]\n{arc_summary}\n")

    # Previous chapter context (short-term memory)
    if previous_summary:
        user_parts.append(f"[PREVIOUS CHAPTER CONTEXT]\n{previous_summary}\n")

    # Source text
    user_parts.append(f"[SOURCE TEXT — Chapter {chapter_number}]\n<chapter>\n{source_text}\n</chapter>")

    # Glossary (keyword-triggered — positioned after source, near generation)
    if glossary_block.entries:
        user_parts.append("\n" + _format_entries("CHAPTER-SPECIFIC TERMS", glossary_block.entries))

    # Post-instruction (absolute last — maximum attention)
    user_parts.append(f"\n{profile.post_instruction}")

    user_message = "\n".join(user_parts)

    # Estimate total tokens
    from src.modules.glossary.scanner import estimate_tokens

    total_tokens = estimate_tokens(system_message) + estimate_tokens(user_message)

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        estimated_tokens=total_tokens,
    )


def build_refine_prompt(
    source_text: str,
    draft_translation: str,
    glossary_block: GlossaryBlock,
    chapter_number: int,
    previous_summary: str = "",
    examples: list[tuple[str, str] | tuple[str, str, str]] | None = None,
    stable_glossary_text: str = "",
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Assemble the refine prompt for TER (Translate-Evaluate-Refine).

    Uses the same cacheable prefix structure as the translation prompt:
    system message contains refine rules + stable glossary + examples.

    Args:
        source_text: Original Chinese chapter content
        draft_translation: First-pass translation to refine
        glossary_block: Activated glossary entries
        chapter_number: Current chapter number
        previous_summary: Summary from previous chapter
        examples: List of (source, target) or (source, target, annotation) few-shot examples
    """
    # --- Build system message (cacheable prefix) ---
    profile = genre_profile or XIANXIA_PROFILE
    system_parts = [profile.refine_system_prompt]

    if examples:
        example_lines = ["\nREFERENCE TRANSLATION STYLE:"]
        for i, example in enumerate(examples, 1):
            src, tgt = example[0], example[1]
            annotation = example[2] if len(example) > 2 else ""
            example_lines.append(f"\nExample {i}:")
            example_lines.append(f"Source: {src}")
            example_lines.append(f"Target: {tgt}")
            if annotation:
                example_lines.append(f"Why this works: {annotation}")
        system_parts.append("\n".join(example_lines))

    # Stable glossary (selected once per novel — identical across all chapters for caching)
    if stable_glossary_text:
        system_parts.append("\n" + stable_glossary_text)

    system_message = "\n".join(system_parts)

    # --- Build user message ---
    user_parts = []

    if previous_summary:
        user_parts.append(f"[PREVIOUS CHAPTER CONTEXT]\n{previous_summary}\n")

    user_parts.append(f"[SOURCE TEXT — Chapter {chapter_number}]\n<source>\n{source_text}\n</source>")
    user_parts.append(f"\n[DRAFT TRANSLATION]\n<draft>\n{draft_translation}\n</draft>")

    if glossary_block.entries:
        user_parts.append("\n" + _format_entries("CHAPTER-SPECIFIC TERMS", glossary_block.entries))

    user_parts.append(f"\n{REFINE_POST_INSTRUCTION}")

    user_message = "\n".join(user_parts)

    from src.modules.glossary.scanner import estimate_tokens

    total_tokens = estimate_tokens(system_message) + estimate_tokens(user_message)

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
        estimated_tokens=total_tokens,
    )


def build_cleanup_prompt(
    source_text: str,
    draft_body: str,
    chapter_number: int,
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Assemble a single-purpose cleanup prompt to eliminate residual CJK.

    Unlike build_refine_prompt, this skips glossary compliance, style review,
    and completeness auditing — focusing solely on replacing Chinese fragments
    with correct English translations.

    Args:
        source_text: Original Chinese chapter content (for reference)
        draft_body: Current translated body with residual CJK
        chapter_number: Current chapter number
    """
    user_parts = [
        f"[SOURCE TEXT — Chapter {chapter_number}]\n<source>\n{source_text}\n</source>",
        f"\n[DRAFT BODY]\n<draft>\n{draft_body}\n</draft>",
        "\n[INSTRUCTION]",
        "The draft body still contains untranslated Chinese Han characters.",
        "Replace every Chinese fragment with its correct English translation using the source text as reference.",
        "Output body must contain ZERO Chinese Han characters (汉字).",
        "\nReturn ONLY valid JSON:",
        '{',
        '  "body": "The cleaned full chapter translation with all Chinese replaced by English.",',
        '  "quality_notes": "Brief notes on what Chinese fragments were replaced."',
        '}',
    ]

    user_message = "\n".join(user_parts)

    from src.modules.glossary.scanner import estimate_tokens

    profile = genre_profile or XIANXIA_PROFILE
    total_tokens = estimate_tokens(profile.cleanup_system_prompt) + estimate_tokens(user_message)

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": profile.cleanup_system_prompt},
            {"role": "user", "content": user_message},
        ],
        estimated_tokens=total_tokens,
    )


def build_batch_cleanup_prompt(fragments: list[CJKFragment], genre_profile: GenreProfile | None = None) -> TranslationPrompt:
    """Build a compact cleanup prompt for many CJK fragments across chapters."""
    items: list[dict[str, object]] = []
    for idx, fragment in enumerate(fragments, start=1):
        items.append(
            {
                "id": idx,
                "chapter": fragment.chapter_number,
                "chapter_id": fragment.chapter_id,
                "field": fragment.field,
                "position": fragment.position,
                "before": fragment.context_before.replace("\n", " ").strip(),
                "chinese": fragment.fragment,
                "after": fragment.context_after.replace("\n", " ").strip(),
            }
        )

    fragments_block = json.dumps(items, ensure_ascii=False, indent=2)

    user = (
        "Translate each Chinese fragment into English using the local context.\n"
        "Input fragments:\n"
        f"{fragments_block}\n\n"
        "Return ONLY valid JSON in this exact shape:\n"
        "{\n"
        '  "replacements": [\n'
        '    {"id": 1, "english": "English replacement"}\n'
        "  ]\n"
        "}\n"
        "Requirements:\n"
        "- Keep IDs unchanged\n"
        "- english must be context-appropriate and contain zero Chinese Han characters\n"
        "- If uncertain, provide your best concise English rendering"
    )

    from src.modules.glossary.scanner import estimate_tokens

    profile = genre_profile or XIANXIA_PROFILE
    return TranslationPrompt(
        messages=[
            {"role": "system", "content": profile.batch_cleanup_system_prompt},
            {"role": "user", "content": user},
        ],
        estimated_tokens=estimate_tokens(profile.batch_cleanup_system_prompt) + estimate_tokens(user),
    )


def build_summary_batch_cleanup_prompt(
    chapter_number: int,
    chapter_summary: str,
    fragments: list[CJKFragment],
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Build cleanup prompt using chapter summary + residual CJK fragments only."""
    items: list[dict[str, object]] = []
    for idx, fragment in enumerate(fragments, start=1):
        items.append(
            {
                "id": idx,
                "field": fragment.field,
                "position": fragment.position,
                "before": fragment.context_before.replace("\n", " ").strip(),
                "chinese": fragment.fragment,
                "after": fragment.context_after.replace("\n", " ").strip(),
            }
        )

    fragments_block = json.dumps(items, ensure_ascii=False, indent=2)
    summary_text = (chapter_summary or "").strip() or "(no chapter summary available)"

    user = (
        f"[CHAPTER SUMMARY — Chapter {chapter_number}]\n"
        f"{summary_text}\n\n"
        "Translate each Chinese fragment into English using BOTH the chapter summary and local context.\n"
        "Input fragments:\n"
        f"{fragments_block}\n\n"
        "Return ONLY valid JSON in this exact shape:\n"
        "{\n"
        '  "replacements": [\n'
        '    {"id": 1, "english": "English replacement"}\n'
        "  ]\n"
        "}\n"
        "Requirements:\n"
        "- Keep IDs unchanged\n"
        "- english must be context-appropriate and contain zero Chinese Han characters\n"
        "- If uncertain, provide your best concise English rendering"
    )

    from src.modules.glossary.scanner import estimate_tokens

    profile = genre_profile or XIANXIA_PROFILE
    return TranslationPrompt(
        messages=[
            {"role": "system", "content": profile.summary_batch_cleanup_system_prompt},
            {"role": "user", "content": user},
        ],
        estimated_tokens=estimate_tokens(profile.summary_batch_cleanup_system_prompt) + estimate_tokens(user),
    )


def build_bilingual_batch_cleanup_prompt(
    items: list[dict[str, object]],
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Build cleanup prompt with both English local context and Chinese source context.

    Expected item keys:
    - id, chapter, field, position
    - before_en, chinese, after_en
    - before_zh, after_zh
    """
    payload = json.dumps(items, ensure_ascii=False, indent=2)

    user = (
        "Translate each Chinese fragment into English using BOTH context channels:\n"
        "- English local context from translated text\n"
        "- Chinese local context from source text\n\n"
        "Input items:\n"
        f"{payload}\n\n"
        "Return ONLY valid JSON in this exact shape:\n"
        "{\n"
        '  "replacements": [\n'
        '    {"id": 1, "english": "English replacement"}\n'
        "  ]\n"
        "}\n"
        "Requirements:\n"
        "- Keep IDs unchanged\n"
        "- english must be context-appropriate and contain zero Chinese Han characters\n"
        "- If uncertain, provide your best concise English rendering"
    )

    from src.modules.glossary.scanner import estimate_tokens

    profile = genre_profile or XIANXIA_PROFILE
    return TranslationPrompt(
        messages=[
            {"role": "system", "content": profile.bilingual_batch_cleanup_system_prompt},
            {"role": "user", "content": user},
        ],
        estimated_tokens=estimate_tokens(profile.bilingual_batch_cleanup_system_prompt) + estimate_tokens(user),
    )


def build_chapter_context_cleanup_prompt(
    chapter_text: str,
    chapter_number: int,
    sentences: list,
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Build a cleanup prompt with full chapter English text + CJK sentences.

    Gives the model complete chapter context. Each sentence contains one or more
    CJK fragments. The model returns the cleaned version of each sentence.
    Expects JSON output: {"replacements": [{"id": N, "sentence": "..."}]}
    """
    items: list[dict[str, object]] = []
    for idx, sent in enumerate(sentences, start=1):
        items.append({
            "id": idx,
            "sentence": sent.sentence,
        })

    sentences_block = json.dumps(items, ensure_ascii=False, indent=2)

    user = (
        f"[CHAPTER {chapter_number} — FULL ENGLISH TEXT]\n"
        f"{chapter_text}\n\n"
        "[SENTENCES CONTAINING UNTRANSLATED CHINESE]\n"
        f"{sentences_block}\n\n"
        "Return ONLY valid JSON in this exact shape:\n"
        "{\n"
        '  "replacements": [\n'
        '    {"id": 1, "sentence": "Complete cleaned sentence with all Chinese replaced by English"}\n'
        "  ]\n"
        "}\n"
        "Requirements:\n"
        "- Return the COMPLETE sentence for every ID, with all Chinese replaced by natural English\n"
        "- The cleaned sentence must contain zero Chinese Han characters"
    )

    from src.modules.glossary.scanner import estimate_tokens

    profile = genre_profile or XIANXIA_PROFILE
    return TranslationPrompt(
        messages=[
            {"role": "system", "content": profile.chapter_context_cleanup_system_prompt},
            {"role": "user", "content": user},
        ],
        estimated_tokens=estimate_tokens(profile.chapter_context_cleanup_system_prompt) + estimate_tokens(user),
    )


def build_full_proofread_prompt(
    translated_body: str,
    chapter_number: int,
    title_translated: str = "",
    source_text: str = "",
    with_source: bool = False,
) -> TranslationPrompt:
    """Build a full-chapter proofread prompt focused on CJK cleanup.

    Mode A (default): English-only — no Chinese source, lowest risk of new CJK leaks.
    Mode B (with_source=True): Includes Chinese source for reference — better CJK
    translation accuracy but risks more leaks and doubles token cost.
    """
    from src.modules.glossary.scanner import estimate_tokens

    system = (
        "You are a data-cleaning tool. Your ONLY job is to find and replace Chinese Han "
        "characters (Unicode U+4E00–U+9FFF, U+3400–U+4DBF) in an English text.\n\n"
        "TASK: Scan the input text character by character. Every Chinese character or "
        "Chinese word/phrase MUST be replaced with a natural English equivalent that "
        "fits the surrounding context. Even a single Chinese character like 的 or 死 "
        "counts as a defect.\n\n"
        "STRICT RULES:\n"
        "1. Replace ALL Chinese characters — no exceptions, even if they 'make sense' in context\n"
        "2. Do NOT touch English text, romanized names (pinyin), or punctuation\n"
        "3. Do NOT rename, rephrase, or improve any English words or names\n"
        "4. Do NOT fix grammar, style, or word choice in the English text\n"
        "5. Preserve paragraph breaks, spacing, and formatting exactly\n"
        "6. Output ONLY the cleaned text — no tags, no headers, no commentary, no preamble\n"
        "7. If no Chinese characters are found, return the text UNCHANGED\n\n"
        "The output must contain ZERO Han characters (汉字). This is a mechanical task, "
        "not a translation or editing task."
    )

    user_parts = [translated_body]

    if with_source and source_text:
        user_parts.append(
            f"\n---\nChinese source for reference (use ONLY to inform replacements, "
            f"do NOT copy from it):\n{source_text}"
        )

    user = "\n".join(user_parts)

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        estimated_tokens=estimate_tokens(system) + estimate_tokens(user),
    )


def build_extraction_prompt(
    chapter_texts: list[tuple[int, str]],
    chapter_range: str = "",
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Build a prompt for glossary term extraction from multiple chapters.

    Args:
        chapter_texts: list of (chapter_number, raw_content) tuples
        chapter_range: display string like "1-10"
        genre_profile: genre profile for domain-specific extraction prompts
    """
    profile = genre_profile or XIANXIA_PROFILE
    system = profile.extraction_system

    # Build chapter blocks
    chapter_blocks = []
    for ch_num, text in chapter_texts:
        chapter_blocks.append(f"<chapter number=\"{ch_num}\">\n{text}\n</chapter>")
    all_chapters = "\n\n".join(chapter_blocks)

    range_note = f" (chapters {chapter_range})" if chapter_range else ""
    user = profile.extraction_user_template.format(
        chapters=all_chapters,
        range_note=range_note,
    )

    from src.modules.glossary.scanner import estimate_tokens

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        estimated_tokens=estimate_tokens(system) + estimate_tokens(user),
    )


CHAPTER_SUMMARY_SYSTEM_PROMPT = """\
You are a factual summarizer for Chinese webnovel chapters.

OUTPUT RULES:
- Write ONE plain English paragraph, 120-180 words. No headers, bullets, or line breaks.
- Output MUST be 100% English. Never include Chinese characters anywhere — not inline, not in parentheses, not as clarifications.
- Use the glossary terms provided (if any) for all proper nouns and terminology. Do not add Chinese originals in parentheses after English terms.

CONTENT — cover these in order:
1. Setting: where and when this chapter takes place.
2. Characters: who appears and their roles.
3. Events: what happens, key actions and decisions.
4. Unresolved: what remains open or unanswered at chapter end."""


_SUMMARY_CJK_REPAIR_SYSTEM = """\
You are a text editor. The input is an English paragraph that accidentally contains stray Chinese characters. Your job is to remove all Chinese characters and return clean English.

RULES:
- Remove any parenthetical group whose content is entirely or mostly Chinese (e.g. "(众仙墟)").
- Remove any inline Chinese characters or words (e.g. "the玄清门" → "the sect", "魔气-infested" → "infested").
- Fix broken English caused by the removal: remove dangling articles ("a", "the", "an" with no noun), fix double spaces and punctuation, ensure the sentence reads naturally.
- Output ONLY the corrected English paragraph. No commentary, no explanation."""


def build_summary_cjk_repair_prompt(dirty_summary: str) -> "TranslationPrompt":
    """Build a prompt to strip stray CJK from an otherwise-English summary paragraph."""
    from src.modules.glossary.scanner import estimate_tokens

    total_tokens = estimate_tokens(_SUMMARY_CJK_REPAIR_SYSTEM) + estimate_tokens(dirty_summary)
    return TranslationPrompt(
        messages=[
            {"role": "system", "content": _SUMMARY_CJK_REPAIR_SYSTEM},
            {"role": "user", "content": dirty_summary},
        ],
        estimated_tokens=total_tokens,
    )


def build_chapter_summary_prompt(
    chapter_text: str,
    chapter_number: int,
    glossary_pairs: list[tuple[str, str]] | None = None,
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Build a prompt for generating a factual English summary from Chinese source.

    Args:
        chapter_text: Raw Chinese chapter content
        chapter_number: Current chapter number
        glossary_pairs: list of (source_term, target_term) for terms found in chapter
    """
    user_parts = []

    if glossary_pairs:
        glossary_lines = [f"{src} → {tgt}" for src, tgt in glossary_pairs]
        user_parts.append("[GLOSSARY]\n" + "\n".join(glossary_lines) + "\n")

    user_parts.append(
        f"[SOURCE TEXT — Chapter {chapter_number}]\n<chapter>\n{chapter_text}\n</chapter>"
    )

    user_message = "\n".join(user_parts)

    from src.modules.glossary.scanner import estimate_tokens

    profile = genre_profile or XIANXIA_PROFILE
    total_tokens = estimate_tokens(profile.chapter_summary_system_prompt) + estimate_tokens(user_message)

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": profile.chapter_summary_system_prompt},
            {"role": "user", "content": user_message},
        ],
        estimated_tokens=total_tokens,
    )


def build_scan_ctx_prompt(
    chapter_texts: list[tuple[int, str]],
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Build a Chinese-only scan prompt that extracts terms with context.

    Stage 1 of two-stage extraction. Returns {source, context} pairs
    where context is a short Chinese description based on the source text.
    """
    profile = genre_profile or XIANXIA_PROFILE
    system = profile.stage1_system

    chapter_blocks = []
    for ch_num, text in chapter_texts:
        chapter_blocks.append(f'<chapter number="{ch_num}">\n{text}\n</chapter>')
    all_chapters = "\n\n".join(chapter_blocks)

    user = profile.stage1_user_template.format(chapters=all_chapters)

    from src.modules.glossary.scanner import estimate_tokens

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        estimated_tokens=estimate_tokens(system) + estimate_tokens(user),
    )


def build_smart_extract_prompt(
    chapter_texts: list[tuple[int, str]],
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Build a single-pass smart extraction prompt (single_smart mode).

    The model extracts, translates, categorizes, and provides context
    for all terms in one call per chapter batch.
    """
    profile = genre_profile or XIANXIA_PROFILE
    system = profile.smart_extract_system

    chapter_blocks = []
    for ch_num, text in chapter_texts:
        chapter_blocks.append(f'<chapter number="{ch_num}">\n{text}\n</chapter>')
    all_chapters = "\n\n".join(chapter_blocks)

    user = profile.smart_extract_user_template.format(chapters=all_chapters)

    from src.modules.glossary.scanner import estimate_tokens

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        estimated_tokens=estimate_tokens(system) + estimate_tokens(user),
    )


def build_quality_review_prompt(
    terms: list[dict],
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Build a corpus-sampled quality review prompt.

    Each term dict should have:
      source_term, target_term, category, context_note, sample_sentences
    where sample_sentences is a list of strings (sentence windows from corpus).
    """
    profile = genre_profile or XIANXIA_PROFILE
    system = profile.quality_review_system

    term_blocks = []
    for i, t in enumerate(terms, 1):
        block = (
            f"Term {i}:\n"
            f"  source: {t['source_term']}\n"
            f"  current_translation: {t['target_term']}\n"
            f"  category: {t['category']}\n"
            f"  context: {t.get('context_note', '')}\n"
        )
        sentences = t.get("sample_sentences", [])
        if sentences:
            block += "  sample_sentences:\n"
            for j, s in enumerate(sentences, 1):
                block += f"    {j}. {s}\n"
        term_blocks.append(block)

    user = (
        "Review the following glossary entries. For each, decide whether to KEEP or DROP, "
        "then verify or correct the translation based on the sample sentences.\n\n"
        + "\n".join(term_blocks)
        + "\n\nReturn a JSON array with one object per term (same order):\n"
        '[\n  {"keep": false},\n'
        '  {"keep": true, "confirmed": true},\n'
        '  {"keep": true, "confirmed": false, "suggested": "Better Translation", '
        '"category": "character", "context": "Updated context"}\n]\n'
        "\nEvery object MUST have keep. Omit other fields when keep=false or confirmed=true."
    )

    from src.modules.glossary.scanner import estimate_tokens

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        estimated_tokens=estimate_tokens(system) + estimate_tokens(user),
    )


_STAGE2_SLIM_RULES = """\
STAGE-2 RULES:
- Return one JSON object per input term, same order.
- Copy source exactly.

TRANSLATION METHOD BY CATEGORY:
- character: ALWAYS transliterate (Pinyin). "古清风" → "Gu Qingfeng", NOT "Ancient Pure Wind".
- place: Transliterate root + translate suffix (岭→Ridge, 山→Mountain, 城→City, 界→Realm).
         "赤炎岭" → "Chiyan Ridge", NOT "Red Flame Ridge".
- faction: Transliterate unique name + translate structural suffix (宗→Sect, 门→Gate, 盟→Alliance).
- technique/artifact: Semantic translate, evocative English.
- rank/cultivation: Use standard xianxia conventions (筑基=Foundation Establishment, 金丹=Golden Core).
- other: Semantic translate.

- Use provided context_zh/quote when present; do not invent lore.
- pinyin must be ASCII only (no tone marks/diacritics).
- category must be exactly one of: character|place|technique|rank|artifact|faction|cultivation|other.
- If input_category is present, keep it unless clearly wrong.

FILTERING (keep field):
Set keep:false for terms that are common Chinese vocabulary — words any reader knows without a glossary.
Discard if it is:
- A generic kinship/address term used as a common noun (爷爷, 奶奶, 大人, 公子, 老爷, 小姐) unless context_zh shows it is a specific named character's formal title.
- An everyday noun describing a generic thing or place (学堂, 村庄, 城镇, 山脉, 道路) unless context_zh shows it is a specific named location in the story.
- A standalone single character that is a common word (妖, 魔, 灵, 气, 道, 剑, 船, 伞) unless context_zh shows it is a coined term unique to this novel.
- A generic descriptor, verb, abstract concept, or phrase accidentally extracted as a noun.
Set keep:true for everything that belongs in a translation glossary:
- Character names (personal names, deity names, villain names, beast names).
- Named locations with a unique proper-noun root.
- Cultivation realms, ranks, and power-system titles specific to this novel.
- Named techniques, skills, martial arts, spells.
- Named artifacts, weapons, treasures, pills.
- Named factions, sects, organizations, races, bloodlines.
- Any coined term the context_zh shows is specific to this story's world.
When uncertain, prefer keep:true."""

_STAGE2_SLIM_SCHEMA = """\
[
  {
    "source": "Chinese term copied exactly from input",
    "category": "character|place|technique|rank|artifact|faction|cultivation|other",
    "suggested": "English per the rules above",
    "pinyin": "Hanyu Pinyin in ASCII only (no tone marks/diacritics)",
    "context": "One short English sentence grounded in provided context or cautious inference",
    "keep": true
  }
]"""

_STAGE2_CONTRASTIVE_PAIRS = """
WRONG → RIGHT EXAMPLES (fabricated terms — learn the pattern, do NOT copy these into output):

  "陆青山" → "Land Green Mountain" (WRONG: semantic translation of a name)
  "陆青山" → "Lu Qingshan" (RIGHT: character names are always transliterated)

  "碧落峰" → "Jade Fall Peak" (WRONG: fully semantic, lost the proper noun)
  "碧落峰" → "Biluo Peak" (RIGHT: transliterate root + translate suffix 峰→Peak)

  "玄天圣女" → "Xuantian Shengnu" (WRONG: over-transliterated the title 圣女)
  "玄天圣女" → "Saintess of Xuantian" (RIGHT: translate title, transliterate name)

  "结丹" → "Jiedan" (WRONG: transliterated a cultivation term)
  "结丹" → "Core Formation" (RIGHT: use standard xianxia convention)

  "风雷剑诀" → "Feng Lei Jian Jue" (WRONG: transliterated a technique)
  "风雷剑诀" → "Wind-Thunder Sword Art" (RIGHT: techniques get evocative semantic translation)"""


def _build_stage2_term_list(raw_terms: list[dict], *, include_context: bool) -> str:
    """Format raw_terms for stage-2 user message."""
    if include_context:
        slim = []
        for t in raw_terms:
            entry: dict = {"source": t["source"]}
            if t.get("context"):
                entry["context_zh"] = t["context"]
            if t.get("quote"):
                entry["quote"] = t["quote"]
            if t.get("category"):
                entry["input_category"] = t["category"]
            slim.append(entry)
        return json.dumps(slim, ensure_ascii=False, indent=2)
    return json.dumps(
        [
            {
                "source": t["source"],
                **({"input_category": t["category"]} if t.get("category") else {}),
            }
            for t in raw_terms
        ],
        ensure_ascii=False, indent=2,
    )


def build_extraction_refine_prompt(
    raw_terms: list[dict],
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Build stage-2 refinement prompt: translate, categorize, and filter terms.

    Uses contrastive WRONG→RIGHT examples and 6-field schema (source, category,
    suggested, pinyin, context, keep).  Category is placed before suggested so
    the model decides the translation method before generating the translation.
    When raw_terms include 'context' (Chinese), uses context-aware system prompt
    that instructs the model to use provided context rather than guessing.
    """
    profile = genre_profile or XIANXIA_PROFILE
    has_context = any(t.get("context") for t in raw_terms)

    if has_context:
        system = profile.stage2_intro_with_context + "\n\n" + profile.stage2_rules
    else:
        system = profile.stage2_intro_without_context + "\n\n" + profile.stage2_rules

    system += "\n\n" + profile.contrastive_examples

    term_list = _build_stage2_term_list(raw_terms, include_context=has_context)

    user = f"""Process every term below.

Terms to process:
{term_list}

Return ONLY a valid JSON array.
Array length MUST equal input length.
Object i MUST correspond to input term i.
Use this exact schema:
{_STAGE2_SLIM_SCHEMA}

Do not include markdown, comments, extra keys, or extra text."""

    from src.modules.glossary.scanner import estimate_tokens

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        estimated_tokens=estimate_tokens(system) + estimate_tokens(user),
    )


BRIDGE_SUMMARY_SYSTEM_PROMPT = """You are a context summarization specialist for translated Chinese webnovels. Your task is to produce a concise bridge summary from recently translated chapters so that a translator can seamlessly continue translating a later chapter.

Focus on:
- Character names, relationships, and current status
- Recent events and unresolved conflicts
- Current location and setting
- Power levels, cultivation breakthroughs, or rank changes
- Key items, artifacts, or techniques in play

Keep the summary to one paragraph (3-5 sentences). Write in present tense for ongoing situations. This summary bridges a gap in the chapter sequence, so emphasize the narrative state at the end of the provided chapters."""


ARC_SUMMARY_SYSTEM_PROMPT = """You are a story summarization specialist for translated Chinese webnovels. Your task is to produce a concise arc summary that captures the essential plot developments, character growth, and world-building from recent chapters.

The arc summary serves as long-term memory for the translation system, helping maintain narrative consistency across dozens of chapters. Focus on:
- Major plot developments and turning points
- Character relationships and power level changes
- New locations, factions, or cultivation realms introduced
- Unresolved conflicts and foreshadowed events

Keep the summary to one paragraph (4-6 sentences). Write in present tense for ongoing developments and past tense for completed events."""


def build_arc_summary_prompt(
    chapter_summaries: list[tuple[int, str]],
    previous_arc_summary: str = "",
    up_to_chapter: int = 0,
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Build a prompt to generate an arc-level summary from chapter summaries.

    Args:
        chapter_summaries: list of (chapter_number, summary) tuples
        previous_arc_summary: existing arc summary to build upon
        up_to_chapter: latest chapter number covered
    """
    user_parts = []

    if previous_arc_summary:
        user_parts.append(
            f"[PREVIOUS ARC SUMMARY]\n{previous_arc_summary}\n"
        )

    summary_lines = []
    for ch_num, summary in chapter_summaries:
        summary_lines.append(f"Chapter {ch_num}: {summary}")
    user_parts.append(
        "[RECENT CHAPTER SUMMARIES]\n" + "\n".join(summary_lines)
    )

    if previous_arc_summary:
        user_parts.append(
            f"\nWrite a NEW single-paragraph arc summary covering events up to Chapter {up_to_chapter}. "
            "Condense the PREVIOUS ARC SUMMARY into brief background (1-2 sentences), "
            "then focus the rest (3-4 sentences) on new developments from the RECENT CHAPTER SUMMARIES. "
            "Do NOT copy the previous summary verbatim. "
            "Return ONLY valid JSON: "
            '{"body":"Your arc summary (4-6 sentences total)."}'
        )
    else:
        user_parts.append(
            f"\nProduce a single-paragraph arc summary covering events up to Chapter {up_to_chapter}. "
            "Return ONLY valid JSON in this exact shape: "
            '{"body":"Single paragraph arc summary (4-6 sentences)."} '
            "Do not include headers or extra keys."
        )

    user_message = "\n".join(user_parts)

    from src.modules.glossary.scanner import estimate_tokens

    profile = genre_profile or XIANXIA_PROFILE
    total_tokens = estimate_tokens(profile.arc_summary_system_prompt) + estimate_tokens(user_message)

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": profile.arc_summary_system_prompt},
            {"role": "user", "content": user_message},
        ],
        estimated_tokens=total_tokens,
    )


def build_bridge_summary_prompt(
    chapter_contents: list[tuple[int, str]],
    target_chapter: int,
    genre_profile: GenreProfile | None = None,
) -> TranslationPrompt:
    """Build a prompt to generate a bridge summary from preceding translated chapters.

    Used when resuming translation at a chapter that is not contiguous with the
    previously translated batch (orphan group boundary).

    Args:
        chapter_contents: list of (chapter_number, translated_content) tuples,
            each already trimmed to a token budget by the caller.
        target_chapter: the chapter number that will be translated next.
    """
    user_parts = []

    for ch_num, content in chapter_contents:
        user_parts.append(f"[Chapter {ch_num}]\n{content}\n")

    user_parts.append(
        f"\nProduce a context summary for translating Chapter {target_chapter}. "
        "Capture the narrative state — who is where, what just happened, "
        "unresolved tensions, and any names or terms the translator needs. "
        'Return ONLY valid JSON: {"body": "Your bridge summary (3-5 sentences)."}'
    )

    user_message = "\n".join(user_parts)

    from src.modules.glossary.scanner import estimate_tokens

    profile = genre_profile or XIANXIA_PROFILE
    total_tokens = estimate_tokens(profile.bridge_summary_system_prompt) + estimate_tokens(user_message)

    return TranslationPrompt(
        messages=[
            {"role": "system", "content": profile.bridge_summary_system_prompt},
            {"role": "user", "content": user_message},
        ],
        estimated_tokens=total_tokens,
    )


def _format_entries(header: str, entries: list[ActivatedEntry]) -> str:
    """Format a group of glossary entries for prompt injection."""
    grouped: dict[str, list[ActivatedEntry]] = {}
    for ae in entries:
        cat = ae.entry.category.value.upper()
        grouped.setdefault(cat, []).append(ae)

    lines = [f"[{header}]"]
    for category, cat_entries in grouped.items():
        lines.append(f"{category}:")
        for ae in cat_entries:
            e = ae.entry
            note = f" ({e.context_note})" if e.context_note else ""
            lines.append(f"  {e.source_term} → {e.target_term}{note}")
    return "\n".join(lines)
