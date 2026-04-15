# JDEngine

A local Chinese-to-English webnovel translation engine powered by LLMs. Full pipeline from raw Chinese text to polished English output — with automatic glossary extraction, context-aware translation, multi-phase quality assurance, and optional desktop GUI.

Built for [jdnovels.com](https://jdnovels.com), where you can read the translated novels.

## What It Does

JDEngine takes a Chinese webnovel (hundreds of chapters of raw text) and produces consistent, high-quality English translations by orchestrating multiple LLM calls with shared context:

1. **Import** — Ingest from local files or scrape via [so-novel](https://github.com/freeok/so-novel)
2. **Extract** — Two-stage glossary extraction: broad term discovery, then translation refinement
3. **Summarize** — Generate chapter and arc-level summaries for translation context
4. **Translate** — Parallel translation with tiered provider cascade and automatic failover
5. **Postprocess** — Multi-phase QA: issue detection, deterministic fixes, LLM-powered cleanup, readiness gating
6. **Export** — Output to Markdown or EPUB, with optional Payload CMS sync

## Key Features

- **Glossary system** — Automatic extraction of character names, cultivation terms, locations, and artifacts. Keyword-activated per-chapter with stickiness windows and recursive context activation. Token-budget-aware trimming for prompt efficiency.
- **Prompt architecture tuned for prefix caching** — Stable glossary in the system message for cache hits across chapters; chapter-specific context in the user message. Significant cost savings on long novels.
- **Provider-agnostic LLM layer** — OpenAI-compatible connector supporting DeepSeek, Ollama, vLLM, OpenRouter, NVIDIA NIM, Qwen DashScope, Gemini, LongCat, and others. Per-provider rate limiting (RPM + TPM), sampling overrides, and streaming.
- **Tiered cascade routing** — Different LLM providers for different roles (translation, extraction, cleanup, summarization). Automatic failover across provider tiers.
- **Parallel translation with sequential warm-up** — First N chapters translated sequentially to build context, then parallel workers with configurable concurrency and 50/50 load balancing across top-tier providers.
- **Multi-phase postprocessing** — Automated scan for issues (ratio anomalies, residual CJK, JSON artifacts, title mismatches), deterministic code fixes, LLM re-translation for broken chapters, fragment-level CJK cleanup, and strict/lenient readiness gating.
- **Genre-aware prompting** — 8 genre profiles (xianxia, xuanhuan, urban, romance, etc.) that tune translation style, terminology, and examples.
- **Desktop GUI** — PySide6 + qasync with dashboard, glossary editor, chapter viewer, and postprocess panel.
- **Cooperative shutdown** — Clean pause/resume without losing work in progress.

## Architecture

```
main.py                          CLI entrypoint + command dispatch
src/
  core/
    config.py                    YAML config with env var expansion
    database.py                  SQLite (WAL mode) + additive migrations
    models.py                    SQLAlchemy async ORM models
    events.py                    Pub/sub event bus
  engine/
    pipeline.py                  Translation orchestrator
    workers.py                   Translation + extraction workers
    rate_limit.py                Dual RPM/TPM rate limiter
  modules/
    glossary/
      scanner.py                 Keyword activation + budget trimming
      prompt_builder.py          Prompt assembly (translation, extraction, summary, cleanup)
      genre_profiles.py          Genre detection + style profiles
    ingest/
      local_files.py             Chapter splitting from raw text
      so_novel.py                Web scraper integration
      export.py                  Markdown + EPUB export
      sync.py                    Payload CMS sync
    llm/
      openai_compat.py           OpenAI-compatible provider connector
      response_sanitizer.py      Defensive JSON parsing
    postprocess/
      analyzer.py                Issue detection
      engine.py                  QA pipeline orchestrator
      title_tools.py             Title normalization
  ui/                            PySide6 desktop GUI
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pip install -e ".[ui]"    # optional: desktop GUI
```

Copy `.env.example` to `.env` and fill in your API keys. Edit `config/config.yaml` to configure providers and translation settings.

## Usage

```bash
# Import a novel from a local text file
jdengine import novel.txt --title "My Novel"

# Or run the full pipeline end-to-end
jdengine run novel.txt --title "My Novel" --output ./output

# Individual steps
jdengine extract 1 --chapters 50       # Extract glossary
jdengine summarize 1                    # Generate summaries
jdengine translate 1                    # Translate chapters
jdengine postprocess prepare 1          # QA + fix pipeline
jdengine export 1 --format epub         # Export

# Inspect
jdengine status                         # Overview of all novels
jdengine status 1                       # Detailed novel status
jdengine glossary 1 --format table      # View extracted glossary

# Desktop GUI
jdengine gui
```

## Configuration

Key settings in `config/config.yaml`:

| Setting | Description |
|---------|-------------|
| `api.*` | Provider configs (URL, key, model, rate limits, timeout) |
| `translation.concurrency` | Parallel worker count |
| `translation.sequential_chapters` | Sequential warm-up before parallelism (0 = all parallel) |
| `translation.routing` | Role-based provider routing (default, extraction, cleanup, etc.) |
| `translation.routing.translation_tiers` | Tiered cascade for failover |
| `glossary.extraction_mode` | `two_stage` or `single_smart` |
| `translation.pre_summarize` | Enable pre-summarization for context |
| `translation.arc_summary_interval` | Arc summary generation frequency |
| `postprocess.mode` | `manual` or `auto` |

## Supported Providers

Any OpenAI-compatible API works. Tested with:

- **DeepSeek** (direct API + via OpenRouter/NIM)
- **NVIDIA NIM** (DeepSeek, Kimi K2, Qwen, Step Flash)
- **Google Gemini** (via OpenAI-compatible endpoint)
- **OpenRouter** (any model)
- **Qwen DashScope**
- **LongCat**
- **Ollama** (local models)
- **vLLM** (local serving)

## License

MIT
