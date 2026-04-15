"""Genre-specific prompt profiles for webnovel translation.

Each GenreProfile encodes the genre-specific portions of translation prompts:
- System prompt (specialization, narrative focus, technique rule, honorifics rule)
- Cleanup prompt domain conventions
- Stage-2 extraction rank/cultivation rule and contrastive pair
- Default few-shot examples
"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Universal prompt fragments (shared across all genres)
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT_RULES_UNIVERSAL_HEAD = """\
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
   保留中文文学韵味：成语和四字短语应意译，不要逐字直译。"""

_SYSTEM_PROMPT_RULES_UNIVERSAL_TAIL = """\
6. Do NOT add translator notes inline in the text body.
   正文中不要添加译者注。
7. Colloquial compounds, intimate scene language, and literary expressions that resist word-for-word translation must still be rendered fully in English. Commit to a natural paraphrase that captures the emotional tone and register. For vivid colloquial action phrases or compound verbs describing physical or emotional states, find an equivalent English expression with the same vigor. For classical quotations, use the recognized English rendering or a smooth prose paraphrase. Never leave the original Chinese inline as a shortcut.
   口语复合词、亲密场景语言及文学表达难以逐字翻译时，仍需完整以英文呈现。选用能传达情感基调与语体的自然英文意译，不得将原文汉字直接嵌入正文。
8. Final output must be fully in English. Do not leave Chinese Han characters in title or body.
   最终正文必须为完整英文，不得在正文中残留中文汉字。
If you are uncertain, provide your best English approximation instead of leaving Chinese text."""

# Template for non-xianxia system prompts
_SYSTEM_PROMPT_TEMPLATE = (
    "You are a professional Chinese-to-English webnovel translator {specialization}."
    " Your translations are known for natural prose and precise glossary adherence.\n"
    "你是一位专业的中译英网络小说翻译。\n\n"
    "{narrative_focus}\n"
    "翻译应自然流畅，保留原作者的风格与语气。\n\n"
    "{universal_head}\n"
    "4. {technique_rule}\n"
    "5. {honorifics_rule}\n"
    "{universal_tail}"
)

# ---------------------------------------------------------------------------
# Stage-2 extraction: universal fragments + genre-specific rank rule
# ---------------------------------------------------------------------------

_STAGE2_SLIM_RULES_TEMPLATE = """\
STAGE-2 RULES:
- Return one JSON object per input term, same order.
- Copy source exactly.

TRANSLATION METHOD BY CATEGORY:
- character: ALWAYS transliterate (Pinyin). "古清风" → "Gu Qingfeng", NOT "Ancient Pure Wind".
- place: Transliterate root + translate suffix (岭→Ridge, 山→Mountain, 城→City, 界→Realm).
         "赤炎岭" → "Chiyan Ridge", NOT "Red Flame Ridge".
- faction: Transliterate unique name + translate structural suffix (宗→Sect, 门→Gate, 盟→Alliance).
- technique/artifact: Semantic translate, evocative English.
- {rank_rule}
- other: Semantic translate.

- Use provided context_zh/quote when present; do not invent lore.
- pinyin must be ASCII only (no tone marks/diacritics).
- category must be exactly one of: character|place|technique|rank|artifact|faction|cultivation|other.
- If input_category is present, keep it unless clearly wrong."""

_STAGE2_CONTRASTIVE_HEAD = """\
WRONG → RIGHT EXAMPLES (fabricated terms — learn the pattern, do NOT copy these into output):

  "陆青山" → "Land Green Mountain" (WRONG: semantic translation of a name)
  "陆青山" → "Lu Qingshan" (RIGHT: character names are always transliterated)

  "碧落峰" → "Jade Fall Peak" (WRONG: fully semantic, lost the proper noun)
  "碧落峰" → "Biluo Peak" (RIGHT: transliterate root + translate suffix 峰→Peak)

  "玄天圣女" → "Xuantian Shengnu" (WRONG: over-transliterated the title 圣女)
  "玄天圣女" → "Saintess of Xuantian" (RIGHT: translate title, transliterate name)\
"""

_STAGE2_CONTRASTIVE_TECHNIQUE_TAIL = """
  "风雷剑诀" → "Feng Lei Jian Jue" (WRONG: transliterated a technique)
  "风雷剑诀" → "Wind-Thunder Sword Art" (RIGHT: techniques get evocative semantic translation)"""

# ---------------------------------------------------------------------------
# Batch cleanup: template for non-xianxia genres
# ---------------------------------------------------------------------------

_BATCH_CLEANUP_TEMPLATE = """\
You are a Chinese-to-English fragment cleanup specialist for {cleanup_domain}.
你是{cleanup_domain_zh}中译英片段清理专家。

Task:
- You will receive Chinese fragments extracted from translated chapters, each with nearby English context.
- Translate each Chinese fragment into natural English that fits the surrounding context.

Domain conventions ({cleanup_domain}):
{cleanup_conventions}

Rules:
1. Return replacements only for provided fragment IDs.
2. Preserve names/terms consistently when context indicates established translations.
3. Keep output concise: fragment-level translation only, no extra commentary.
4. Each replacement must contain ZERO Chinese Han characters (汉字).\
"""

_SUMMARY_BATCH_CLEANUP_TEMPLATE = """\
You are a Chinese-to-English residual cleanup specialist for {cleanup_domain}.
你是{cleanup_domain_zh}中译英残留清理专家。

Task:
- You will receive a short chapter summary (English context) and Chinese fragments extracted from translated text.
- Translate each Chinese fragment into natural English that fits both the local sentence context and chapter-level summary.

Domain conventions ({cleanup_domain}):
{cleanup_conventions}

Rules:
1. Return replacements only for the provided fragment IDs.
2. Keep output concise: fragment-level replacements only, no commentary.
3. Preserve terminology consistency across fragments in the same chapter.
4. Each replacement must contain ZERO Chinese Han characters (汉字).\
"""

_BILINGUAL_BATCH_CLEANUP_TEMPLATE = """\
You are a Chinese-to-English fragment cleanup specialist for {cleanup_domain}.
你是{cleanup_domain_zh}中译英片段清理专家。

Task:
- You will receive residual Chinese fragments with local ENGLISH context from translated text.
- You will also receive matching local CHINESE source context.
- Translate each fragment into natural English that fits both contexts.

Domain conventions:
{cleanup_conventions_bilingual}

Rules:
1. Return replacements only for provided fragment IDs.
2. Keep replacements concise, context-accurate, and English-only.
3. Do not add commentary.
4. Each replacement must contain ZERO Chinese Han characters (汉字).\
"""


# ---------------------------------------------------------------------------
# GenreProfile dataclass
# ---------------------------------------------------------------------------


@dataclass
class GenreProfile:
    """All genre-specific prompt data for one webnovel genre."""

    name: str               # e.g., "historical"
    chinese_name: str       # e.g., "历史"
    display_name: str       # e.g., "Historical Court Drama"

    # System prompt components
    specialization: str     # "specializing in ..."
    narrative_focus: str    # paragraph describing translation goals
    technique_rule: str     # rule 4 body (no trailing newline)
    honorifics_rule: str    # rule 5 body (no trailing newline)

    # Cleanup prompt domain
    cleanup_domain: str           # e.g., "Chinese Historical Court Drama webnovels"
    cleanup_domain_zh: str        # e.g., "历史宫廷剧情网文"
    cleanup_conventions: str      # multi-line bullet list for batch/summary cleanup
    cleanup_conventions_bilingual: str  # bullet list for bilingual cleanup (usually same)

    # Stage-2 extraction
    rank_convention_rule: str   # replaces "rank/cultivation: ..." line in slim rules
    rank_contrastive_pair: str  # two lines: WRONG then RIGHT example (with leading newline)
    extraction_specialist: str  # "xianxia webnovels" etc. in stage-2 system preamble

    # Few-shot translation examples
    default_examples: list[tuple[str, str, str]] = field(default_factory=list)

    @property
    def system_prompt(self) -> str:
        return _SYSTEM_PROMPT_TEMPLATE.format(
            specialization=self.specialization,
            narrative_focus=self.narrative_focus,
            universal_head=_SYSTEM_PROMPT_RULES_UNIVERSAL_HEAD,
            technique_rule=self.technique_rule,
            honorifics_rule=self.honorifics_rule,
            universal_tail=_SYSTEM_PROMPT_RULES_UNIVERSAL_TAIL,
        )

    @property
    def batch_cleanup_system_prompt(self) -> str:
        return _BATCH_CLEANUP_TEMPLATE.format(
            cleanup_domain=self.cleanup_domain,
            cleanup_domain_zh=self.cleanup_domain_zh,
            cleanup_conventions=self.cleanup_conventions,
        )

    @property
    def summary_batch_cleanup_system_prompt(self) -> str:
        return _SUMMARY_BATCH_CLEANUP_TEMPLATE.format(
            cleanup_domain=self.cleanup_domain,
            cleanup_domain_zh=self.cleanup_domain_zh,
            cleanup_conventions=self.cleanup_conventions,
        )

    @property
    def bilingual_batch_cleanup_system_prompt(self) -> str:
        return _BILINGUAL_BATCH_CLEANUP_TEMPLATE.format(
            cleanup_domain=self.cleanup_domain,
            cleanup_domain_zh=self.cleanup_domain_zh,
            cleanup_conventions_bilingual=self.cleanup_conventions_bilingual,
        )

    @property
    def stage2_slim_rules(self) -> str:
        return _STAGE2_SLIM_RULES_TEMPLATE.format(rank_rule=self.rank_convention_rule)

    @property
    def stage2_contrastive_pairs(self) -> str:
        return (
            _STAGE2_CONTRASTIVE_HEAD
            + self.rank_contrastive_pair
            + _STAGE2_CONTRASTIVE_TECHNIQUE_TAIL
        )


# ---------------------------------------------------------------------------
# Genre definitions
# ---------------------------------------------------------------------------

GENRE_PROFILES: dict[str, GenreProfile] = {
    "xianxia": GenreProfile(
        name="xianxia",
        chinese_name="仙侠",
        display_name="Xianxia / Cultivation Fantasy",
        specialization="specializing in cultivation and fantasy fiction",
        narrative_focus=(
            "Produce a natural, readable English translation that preserves the author's style and tone. "
            "Convey the dramatic tension of cultivation breakthroughs, the formality of sect hierarchies, "
            "and the poetic rhythm of martial arts descriptions. "
            "Your translation should read as if originally written in English by a skilled fantasy author."
        ),
        technique_rule=(
            "Cultivation/martial technique names: use the glossary form, NOT literal word-by-word translation. "
            "Technique names should sound powerful and evocative in English.\n"
            "   修炼/武技名称：使用术语表中的译法，不要逐字翻译。"
        ),
        honorifics_rule=(
            "Honorifics: keep \"Senior Brother/Sister\", \"Elder\", \"Patriarch\", \"Fellow Daoist\" etc. "
            "These are established conventions in the English cultivation fiction community.\n"
            "   尊称保留：师兄/师姐、长老、族长、道友等按英文惯例翻译。"
        ),
        cleanup_domain="Xianxia/Cultivation webnovels",
        cleanup_domain_zh="仙侠/修炼网文",
        cleanup_conventions=(
            "- Keep established cultivation terminology style: sects, elders, disciples, techniques, realms, "
            "daoist honorifics.\n"
            "- Prefer context-accurate idiomatic renderings over literal glosses.\n"
            "- If a fragment is likely a proper name/title/technique, keep consistency with surrounding narrative tone."
        ),
        cleanup_conventions_bilingual=(
            "- Keep cultivation naming conventions coherent (realm names, sect ranks, techniques, honorifics).\n"
            "- Preserve established character/place/technique naming style from context.\n"
            "- Prefer fluent narrative prose, not dictionary-like glosses."
        ),
        rank_convention_rule=(
            "rank/cultivation: Use standard xianxia conventions (筑基=Foundation Establishment, 金丹=Golden Core)."
        ),
        rank_contrastive_pair=(
            "\n\n  \"结丹\" → \"Jiedan\" (WRONG: transliterated a cultivation term)\n"
            "  \"结丹\" → \"Core Formation\" (RIGHT: use standard xianxia convention)"
        ),
        extraction_specialist="xianxia webnovels",
        default_examples=[
            (
                "林动深吸一口气，望着远处的山脉，心中涌起一股豪情。他知道，前方的路虽然艰难，但只要坚持不懈，终将抵达巅峰。",
                "Lin Dong drew a deep breath, gazing at the distant mountain range as a surge of heroic spirit welled "
                "up within his heart. He knew the path ahead would be arduous, but as long as he persevered, he would "
                "eventually reach the summit.",
                "Uses glossary name 'Lin Dong' exactly. Translates 豪情 (heroic spirit) poetically rather than "
                "literally. Maintains the contemplative narrative tone.",
            ),
            (
                "元力在他体内疯狂运转，青色光芒自其身体表面弥漫而出，宛如一层薄薄的战甲，将他整个人包裹其中。",
                "Yuan Power circulated wildly within his body, azure radiance seeping from the surface of his skin "
                "like a thin layer of battle armor that enveloped his entire form.",
                "Keeps cultivation term 'Yuan Power' from glossary. Translates the simile (宛如) naturally. "
                "Uses vivid English imagery for the power manifestation.",
            ),
            (
                "\"师兄，这次我们恐怕遇到了麻烦。\"一名年轻弟子低声说道，脸上满是担忧之色。",
                "\"Senior Brother, I'm afraid we've run into trouble this time,\" a young disciple said in a low "
                "voice, his face filled with worry.",
                "Uses honorific 'Senior Brother' per convention. Dialogue sounds natural in English. "
                "Conveys the disciple's respectful, worried tone.",
            ),
        ],
    ),
    "wuxia": GenreProfile(
        name="wuxia",
        chinese_name="武侠",
        display_name="Wuxia / Martial Arts",
        specialization="specializing in martial arts and jianghu fiction",
        narrative_focus=(
            "Produce a natural, readable English translation that preserves the author's style and tone. "
            "Convey the chivalric spirit of the jianghu, the intensity of martial duels, and the weight of honor "
            "and vendetta. Your translation should read as if written by a skilled historical adventure author."
        ),
        technique_rule=(
            "Martial arts technique names: translate semantically to sound evocative and powerful — "
            "降龙十八掌→Eighteen Dragon-Subduing Palms, 独孤九剑→Nine Swords of Dugu. "
            "Use the jianghu tradition of vivid, imagery-driven names.\n"
            "   武功技名：语义翻译，保持意象鲜明有力。"
        ),
        honorifics_rule=(
            "Jianghu honorifics: 大侠→great hero, 前辈→senior/elder, 掌门→sect leader, 帮主→gang leader/chief. "
            "Address forms encode martial world hierarchy and must remain consistent.\n"
            "   江湖称谓：大侠、前辈、掌门、帮主等按英文江湖惯例翻译。"
        ),
        cleanup_domain="Wuxia/Martial Arts webnovels",
        cleanup_domain_zh="武侠网文",
        cleanup_conventions=(
            "- Keep martial arts terminology style: techniques, stances, qi flows, jianghu honorifics.\n"
            "- Prefer evocative semantic renderings over transliteration for technique names.\n"
            "- Keep proper nouns (character names, place names, school names) consistent with surrounding narrative."
        ),
        cleanup_conventions_bilingual=(
            "- Keep martial arts naming conventions coherent (technique names, school names, jianghu titles).\n"
            "- Preserve established character/place naming style from context.\n"
            "- Prefer fluent narrative prose; avoid transliterating technique names."
        ),
        rank_convention_rule=(
            "rank/martial level: Use descriptive English for jianghu ranks — "
            "一流高手→top-tier master, 绝顶高手→peerless grandmaster. No cultivation realm conventions."
        ),
        rank_contrastive_pair=(
            "\n\n  \"一流高手\" → \"Yi Liu Gaoshou\" (WRONG: transliterated a rank description)\n"
            "  \"一流高手\" → \"top-tier master\" (RIGHT: descriptive translation for jianghu rank)"
        ),
        extraction_specialist="wuxia and martial arts webnovels",
        default_examples=[
            (
                "他双掌翻飞，掌风凌厉，每一招都带着摧山裂石之势，令围观者无不心惊胆战。",
                "His palms flew in rapid succession, each strike razor-sharp, every move carrying the force to "
                "shatter mountains and split boulders — the onlookers were struck speechless with awe.",
                "Translates palm technique with vivid power imagery. Conveys the visual spectacle of jianghu combat.",
            ),
            (
                "\"前辈剑法精妙绝伦，晚辈甘拜下风。\"年轻侠士抱拳行礼，神色诚恳。",
                "\"Your swordsmanship is peerless, senior — I acknowledge my defeat.\" The young hero clasped "
                "his fists in salute, his expression sincere.",
                "Uses 'senior' for 前辈 per jianghu convention. Captures the chivalric respect of the exchange.",
            ),
        ],
    ),
    "xuanhuan": GenreProfile(
        name="xuanhuan",
        chinese_name="玄幻",
        display_name="Xuanhuan / Fantasy",
        specialization="specializing in xuanhuan fantasy and original power system fiction",
        narrative_focus=(
            "Produce a natural, readable English translation that preserves the author's style and tone. "
            "Convey the grandeur of unique power systems, the scope of original world-building, and the awe of "
            "ascending through unprecedented realms. "
            "Your translation should read as if originally written in English by a skilled epic fantasy author."
        ),
        technique_rule=(
            "Power system and technique names: use the glossary form and translate rank/realm names semantically "
            "to sound grand and evocative. Original systems need clear, consistent terminology — establish "
            "translation conventions for the novel's unique ranks early.\n"
            "   修炼/力量体系名称：使用术语表，境界名称语义翻译，保持宏伟感。"
        ),
        honorifics_rule=(
            "Honorifics: keep \"Senior Brother/Sister\", \"Elder\", \"Lord\", \"Your Excellency\" as appropriate "
            "to the power hierarchy. Xuanhuan settings often blend Eastern and original honorific systems — "
            "use whichever fits the narrative register.\n"
            "   尊称：师兄/师姐、长老、大人等按权力体系翻译，混合东方与原创敬称体系。"
        ),
        cleanup_domain="Xuanhuan/Fantasy webnovels",
        cleanup_domain_zh="玄幻网文",
        cleanup_conventions=(
            "- Keep fantasy power system terminology consistent: realm names, ability categories, faction ranks.\n"
            "- Prefer evocative semantic renderings for technique/skill names.\n"
            "- If a fragment is likely a proper name/title/rank, keep consistency with surrounding narrative tone."
        ),
        cleanup_conventions_bilingual=(
            "- Keep power system naming conventions coherent (realm names, ability tiers, faction titles).\n"
            "- Preserve established character/place/technique naming style from context.\n"
            "- Prefer fluent narrative prose; avoid over-transliteration of rank terms."
        ),
        rank_convention_rule=(
            "rank/cultivation: Translate semantically for original systems — do not map to standard xianxia "
            "conventions unless the text itself uses those terms. Be consistent within the novel."
        ),
        rank_contrastive_pair=(
            "\n\n  \"斗圣\" → \"Dou Sheng\" (WRONG: transliterated a xuanhuan power rank)\n"
            "  \"斗圣\" → \"Battle Sage\" (RIGHT: semantic translation for xuanhuan rank)"
        ),
        extraction_specialist="xuanhuan and fantasy webnovels",
        default_examples=[],
    ),
    "urban": GenreProfile(
        name="urban",
        chinese_name="都市",
        display_name="Urban / Contemporary",
        specialization="specializing in urban contemporary Chinese fiction",
        narrative_focus=(
            "Produce a natural, readable English translation that preserves the author's style and tone. "
            "Convey the energy of modern Chinese urban life, the dynamics of business and social hierarchies, "
            "and the blend of contemporary vernacular with dramatic flair. "
            "Your translation should read naturally for a modern English-speaking audience."
        ),
        technique_rule=(
            "Modern abilities and business tactics: translate naturally using contemporary English. "
            "Avoid archaic or martial-arts-style phrasing. Business terms, modern slang, and tech terminology "
            "should use current English equivalents.\n"
            "   现代能力与商业策略：使用当代英语自然翻译，避免武侠式措辞。"
        ),
        honorifics_rule=(
            "Modern social address forms: 总裁→CEO/president, 董事长→Chairman, 老板→boss/Mr. [Name], "
            "大叔→uncle/sir, 美女→miss. Business titles and social ranks matter — use context to determine "
            "appropriate formal or informal English.\n"
            "   现代称谓：总裁、董事长、老板等按现代商业英语翻译。"
        ),
        cleanup_domain="Urban Contemporary Chinese webnovels",
        cleanup_domain_zh="都市小说",
        cleanup_conventions=(
            "- Use contemporary English for modern settings: companies, schools, social relationships.\n"
            "- Business titles and social address forms should match context (formal/informal).\n"
            "- Modern slang, internet terms, and colloquial expressions should be rendered naturally."
        ),
        cleanup_conventions_bilingual=(
            "- Use modern English register matching the surrounding context.\n"
            "- Business and social titles should be consistent with established translations.\n"
            "- Colloquial tone in dialogue vs. formal tone in narration should be preserved."
        ),
        rank_convention_rule=(
            "rank/level (if power system present): Translate cleanly — numeric ranks use English gaming/military "
            "conventions (一级→Level 1, S级→S-Rank), descriptive titles translate semantically."
        ),
        rank_contrastive_pair=(
            "\n\n  \"九级武者\" → \"Jiu Ji Wu Zhe\" (WRONG: transliterated a rank title)\n"
            "  \"九级武者\" → \"Rank-9 Warrior\" (RIGHT: clean numeric rank in English)"
        ),
        extraction_specialist="urban contemporary Chinese webnovels",
        default_examples=[],
    ),
    "danmei": GenreProfile(
        name="danmei",
        chinese_name="耽美",
        display_name="Danmei / Boys' Love",
        specialization="specializing in danmei (Boys' Love) Chinese webnovel fiction",
        narrative_focus=(
            "Produce a natural, readable English translation that preserves the author's style and tone. "
            "Convey the emotional depth of character relationships, the subtext in formal address forms, "
            "and the atmospheric prose. Honor both the narrative genre conventions and the romantic undercurrents. "
            "Your translation should read as if written by a skilled literary romance author."
        ),
        technique_rule=(
            "Cultivation/martial technique names (where present): use glossary form, translate evocatively. "
            "In danmei the power system often mirrors and reinforces character relationships — maintain that "
            "resonance in your word choices.\n"
            "   修炼/武技名称（如有）：使用术语表，语义翻译，体现与人物关系的呼应。"
        ),
        honorifics_rule=(
            "Relationship honorifics are central: 师兄/师弟→Senior/Junior Brother, affectionate nicknames, "
            "formal vs. intimate address shifts. When romantic tension is embedded in address forms, preserve "
            "that subtext carefully.\n"
            "   人物称谓是耽美核心：称谓中蕴含的情感张力必须在英文中保留。"
        ),
        cleanup_domain="Danmei/Boys' Love Chinese webnovels",
        cleanup_domain_zh="耽美网文",
        cleanup_conventions=(
            "- Keep honorific and address consistency: Senior/Junior Brother, intimate nicknames, formal titles.\n"
            "- Cultivation/martial terms follow xianxia conventions when applicable.\n"
            "- Emotional register of fragment context matters — cold formality vs. warmth should be matched."
        ),
        cleanup_conventions_bilingual=(
            "- Keep honorific and relationship naming conventions coherent.\n"
            "- Preserve the emotional register (formal/intimate) of the surrounding context.\n"
            "- Cultivation terms follow standard conventions where applicable."
        ),
        rank_convention_rule=(
            "rank/cultivation (where present): Use standard xianxia conventions for cultivation-based settings; "
            "use original semantic translations for unique systems."
        ),
        rank_contrastive_pair=(
            "\n\n  \"筑基期\" → \"Zhu Ji Qi\" (WRONG: transliterated a cultivation rank)\n"
            "  \"筑基期\" → \"Foundation Establishment stage\" (RIGHT: standard cultivation convention)"
        ),
        extraction_specialist="danmei and Boys' Love Chinese webnovels",
        default_examples=[],
    ),
    "historical": GenreProfile(
        name="historical",
        chinese_name="历史",
        display_name="Historical / Court Drama",
        specialization="specializing in Chinese historical court drama and palace intrigue fiction",
        narrative_focus=(
            "Produce a natural, readable English translation that preserves the author's style and tone. "
            "Convey the formality of imperial court procedures, the weight of political intrigue, and the "
            "ceremonial register of official discourse. Imperial memorials, edicts, and court speech carry "
            "distinct registers — honor that formality. "
            "Your translation should read as if originally written in English by a skilled historical fiction author."
        ),
        technique_rule=(
            "Official titles and court positions: use established Sinological conventions — "
            "大学士→Grand Secretary, 尚书→Minister (of [Ministry]), 太后→Empress Dowager, "
            "内阁→Grand Secretariat. Never invent fantastical renderings — historical accuracy and consistency "
            "matter.\n"
            "   官职称谓：使用汉学标准译法，确保历史准确性与一致性。"
        ),
        honorifics_rule=(
            "Imperial court address forms are essential for power dynamics: "
            "皇上/陛下→Your Majesty, 臣→this minister/your subject, 娘娘→Your Highness (imperial consort), "
            "大人→Your Excellency/milord. Address form shifts reveal relationship and power — preserve them.\n"
            "   皇廷称谓至关重要：陛下、臣、娘娘、大人等按历史惯例准确翻译，体现权力关系。"
        ),
        cleanup_domain="Chinese Historical Court Drama webnovels",
        cleanup_domain_zh="历史宫廷剧情网文",
        cleanup_conventions=(
            "- Keep official title translations consistent with established Sinological conventions.\n"
            "- Court address forms (Your Majesty, this minister, Your Highness) must remain consistent.\n"
            "- Ceremonial language, edicts, and memorials have formal register — match that formality."
        ),
        cleanup_conventions_bilingual=(
            "- Keep official title and court address conventions coherent.\n"
            "- Preserve established character/place naming style from context.\n"
            "- Formal ceremonial register must be maintained in edicts and official speech."
        ),
        rank_convention_rule=(
            "rank/official title: Use established Sinological translations — "
            "正一品→Senior First Rank, 从二品→Junior Second Rank, 尚书→Minister, 侍郎→Vice Minister. "
            "Never transliterate official titles."
        ),
        rank_contrastive_pair=(
            "\n\n  \"从二品\" → \"Cong Er Pin\" (WRONG: transliterated an official rank)\n"
            "  \"从二品\" → \"Junior Second Rank\" (RIGHT: established Sinological convention for court rank)"
        ),
        extraction_specialist="Chinese historical court drama webnovels",
        default_examples=[
            (
                "臣以为，此事关系社稷安危，还请陛下三思而后行，勿轻信谗言，以免铸成大错。",
                "\"This minister believes this matter concerns the stability of the realm. "
                "This minister begs Your Majesty to reflect carefully before acting, and not to heed "
                "slander lightly, lest an irreversible mistake be made.\"",
                "Uses 'this minister' for 臣 (self-deprecating court address) and 'Your Majesty' for 陛下. "
                "Formal, ceremonial register is preserved throughout.",
            ),
            (
                "太后凤颜大悦，赐下金帛无数，并降旨封赏，满朝文武无不艳羡。",
                "The Empress Dowager was greatly pleased, bestowing upon him gold and silk in abundance "
                "and issuing an imperial decree of commendation — every official at court looked on with envy.",
                "Uses 'Empress Dowager' for 太后. 'Imperial decree' for 旨. Formal court diction throughout.",
            ),
        ],
    ),
    "apocalypse": GenreProfile(
        name="apocalypse",
        chinese_name="末世",
        display_name="Apocalypse / Survival",
        specialization="specializing in Chinese apocalyptic survival and ability fiction",
        narrative_focus=(
            "Produce a natural, readable English translation that preserves the author's style and tone. "
            "Convey the tension of survival scenarios, the tactical mindset of ability users, and the dark "
            "atmosphere of post-apocalyptic settings. Action sequences should read with urgency and clarity. "
            "Your translation should read as if originally written in English by a skilled action/survival fiction author."
        ),
        technique_rule=(
            "Ability/skill names: translate consistently and keep them punchy — use the glossary form. "
            "Apocalypse fiction ability names should sound tactical and clear "
            "(e.g., 火球术→Fireball, 空间折叠→Space Fold). "
            "Keep system notification language (if present) distinct from narrative prose.\n"
            "   能力/技能名称：简洁有力，使用术语表译法，系统通知语言应有别于叙事文体。"
        ),
        honorifics_rule=(
            "Squad/group hierarchy: use practical address forms — 队长→Captain/Squad Leader, 头儿→Boss/Chief, "
            "大哥→Brother/Boss. Apocalyptic settings are often informal — match the register.\n"
            "   小队/组织称谓：队长、头儿等按军事/现代英语翻译，末日语境多为口语化。"
        ),
        cleanup_domain="Apocalyptic Survival Chinese webnovels",
        cleanup_domain_zh="末世小说",
        cleanup_conventions=(
            "- Keep ability/skill name translations consistent with glossary.\n"
            "- Military-style squad address forms and ranks should match context.\n"
            "- System notification language (if present) uses game-UI style: [Skill Name], [Effect]."
        ),
        cleanup_conventions_bilingual=(
            "- Keep ability and skill naming conventions coherent.\n"
            "- Squad rank and address consistency should be preserved.\n"
            "- Tactical/survival register should match surrounding context."
        ),
        rank_convention_rule=(
            "rank/ability level: Use direct English — numeric levels (一级→Level 1, S级→S-Rank), "
            "ability tier names translate semantically."
        ),
        rank_contrastive_pair=(
            "\n\n  \"一级觉醒者\" → \"Yi Ji Jue Xing Zhe\" (WRONG: transliterated an ability rank)\n"
            "  \"一级觉醒者\" → \"Level-1 Awakened\" (RIGHT: clean gaming/military convention)"
        ),
        extraction_specialist="apocalyptic survival Chinese webnovels",
        default_examples=[],
    ),
    "gamelit": GenreProfile(
        name="gamelit",
        chinese_name="系统流",
        display_name="Gamelit / System Fiction",
        specialization="specializing in Chinese gamelit and system (系统流) webnovel fiction",
        narrative_focus=(
            "Produce a natural, readable English translation that preserves the author's style and tone. "
            "Game system notifications, stat screens, and skill descriptions have a distinct UI-text register "
            "that differs from narrative prose — honor both. Convey the excitement of leveling and progression "
            "alongside the story's human drama. "
            "Your translation should read as if originally written in English for a Western gaming audience."
        ),
        technique_rule=(
            "Game system terms and skill names: translate consistently as clean game UI text — use the glossary "
            "and keep skill names evocative but game-appropriate "
            "(e.g., 火球术→[Fireball], 物理强化→[Physical Enhancement]). "
            "Stats (力量→Strength, 敏捷→Agility) must be consistent across the novel.\n"
            "   游戏系统术语：按游戏UI风格翻译，技能名称放方括号，属性名统一。"
        ),
        honorifics_rule=(
            "In-game and out-of-game address forms differ: guild ranks (公会长→Guild Master, "
            "副会长→Vice Guild Master), NPC titles, and player-vs-player forms. "
            "When characters address each other by in-game name vs. real name, preserve that distinction.\n"
            "   游戏内外称谓有别：公会职位、NPC称谓、游戏名与真名之分需要保留。"
        ),
        cleanup_domain="Gamelit/System (系统流) Chinese webnovels",
        cleanup_domain_zh="系统流网文",
        cleanup_conventions=(
            "- Game UI terms use consistent formatting: skill names in brackets [Skill Name], "
            "stats capitalized (Strength, Agility).\n"
            "- System notification text has distinct formal register — keep that clean separation.\n"
            "- Guild ranks and player address forms should be consistent."
        ),
        cleanup_conventions_bilingual=(
            "- Keep game UI naming conventions coherent (skill names, stat names, tier labels).\n"
            "- System notification formatting should be preserved.\n"
            "- In-game vs. out-of-game address distinction should be maintained."
        ),
        rank_convention_rule=(
            "rank/level: Use game conventions — numeric levels (一级→Level 1, S级→S-Rank), "
            "tier names translate semantically (神话级→Mythic-grade, 传说→Legendary)."
        ),
        rank_contrastive_pair=(
            "\n\n  \"神话级\" → \"Shen Hua Ji\" (WRONG: transliterated a game tier rank)\n"
            "  \"神话级\" → \"Mythic-grade\" (RIGHT: game-style tier name in English)"
        ),
        extraction_specialist="gamelit and system (系统流) Chinese webnovels",
        default_examples=[],
    ),
}

SUPPORTED_GENRES = set(GENRE_PROFILES.keys())


def get_genre_profile(genre: str) -> GenreProfile:
    """Return the GenreProfile for the given genre name, falling back to xianxia."""
    return GENRE_PROFILES.get(genre, GENRE_PROFILES["xianxia"])
