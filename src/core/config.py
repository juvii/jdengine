"""YAML config loader with validation via Pydantic."""

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from src.core.exceptions import ConfigError

_ENV_VAR_RE = re.compile(r"\$\{([^}]+)\}")


def _load_dotenv(project_root: Path) -> None:
    """Load .env file into os.environ if it exists (no dependency needed)."""
    env_path = project_root / ".env"
    if not env_path.exists():
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if value and value[0] in ('"', "'") and value[-1] == value[0]:
                value = value[1:-1]
            os.environ.setdefault(key, value)


def _expand_env_vars(obj):
    """Recursively expand ${VAR} patterns in strings using os.environ."""
    if isinstance(obj, str):
        return _ENV_VAR_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(item) for item in obj]
    return obj

DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "config" / "config.yaml"


class APIProviderConfig(BaseModel):
    base_url: str
    api_key: str = ""
    model: str
    max_rpm: int = 60
    max_tpm: int = 1_000_000
    max_output_tokens: int = 8192
    timeout: float = 300.0
    no_json_mode: bool = False
    no_frequency_penalty: bool = False
    extra_body: dict = Field(default_factory=dict)
    thinker: bool = False
    request_delay: float = 0.0
    daily_token_limit: int = 0  # 0 = unlimited
    # Optional per-provider sampling overrides (None = use global translation config)
    temperature: float | None = None
    top_p: float | None = None
    presence_penalty: float | None = None
    # Prepended to the first system message content (e.g. "/no_think\n" for Qwen3)
    system_prefix: str = ""


class PipelineConfig(BaseModel):
    concurrency: int = 6
    retry_max: int = 3
    retry_delay_seconds: float = 5.0
    circuit_breaker_cooldown: float = 3600.0


class RoutingConfig(BaseModel):
    default: str = "deepseek"
    fallback: str = "ollama"
    extraction_provider: str = ""  # provider for glossary extraction; empty = fallback
    cleanup_provider: str = ""  # compatibility field; runtime translation no longer uses API cleanup
    refine_provider: str = ""  # provider for TER refine pass; empty = fallback
    context_provider: str = ""  # provider for pre-summary and arc pre-generation; empty = fallback
    translation_tiers: list[list[str]] = Field(default_factory=list)  # tiered cascade for translation


class ExamplePair(BaseModel):
    source: str
    target: str
    annotation: str = ""  # brief note on WHY this translation is good


class TranslationConfig(BaseModel):
    temperature: float = 0.7  # literary fiction quality
    extraction_temperature: float = 0.1  # for glossary extraction
    max_output_tokens: int = 8192
    glossary_token_budget: int = 800
    frequency_penalty: float = 0.0
    max_source_tokens: int = 5000  # split chapters longer than this
    chunk_overlap_paragraphs: int = 3  # paragraphs of context overlap between split chunks
    concurrency: int = 4  # parallel workers after sequential phase
    sequential_chapters: int = 5  # build context before parallelizing
    parallel_summary_window: int = Field(
        default=3,
        ge=0,
    )  # number of prior translated summaries to inject in parallel phase (0=legacy frozen summary)
    refine_enabled: bool = False  # TER: Translate-Evaluate-Refine pass
    refine_temperature: float = 0.5  # lower than translation for consistency
    cleanup_timeout_seconds: float = 60.0  # timeout for cleanup LLM calls
    summary_timeout_seconds: float = 600.0  # timeout per attempt for chapter/arc summary (retried up to 3x on timeout)
    arc_summary_interval: int = 25  # generate arc summary every N chapters
    max_context_tokens: int = 64000  # max total prompt tokens before force re-split
    pre_summarize: bool = True  # run pre-summarization phase before translation
    summary_concurrency: int = 6  # parallel summary workers
    summary_max_tokens: int = 500  # max output tokens for summary LLM call
    examples: list[ExamplePair] = Field(default_factory=list)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)


class GlossaryConfig(BaseModel):
    max_recursion_depth: int = 3
    sticky_chapters: int = 3
    seed_chapters: int = 50
    extraction_concurrency: int = Field(default=6, ge=1)  # parallel extraction calls
    extraction_token_budget: int = Field(default=40_000, ge=1)  # per extraction request
    stage1_temperature: float = 0.2  # low-temp scan for broad, stable term discovery
    stage2_temperature: float = 0.6  # higher-temp refine for better translation quality
    auto_extract: bool = True  # compatibility toggle; translate_novel no longer auto-extracts
    extraction_mode: str = "two_stage"  # "two_stage" | "single_smart" | "single"
    stage1_tiers: list[list[str]] = Field(default_factory=list)
    stage2_tiers: list[list[str]] = Field(default_factory=list)
    summary_tiers: list[list[str]] = Field(default_factory=list)  # providers for pre-summarization; falls back to stage1_tiers
    # Smart extract settings (single_smart mode)
    smart_extract_tiers: list[list[str]] = Field(default_factory=list)
    smart_extract_chapters_per_batch: int = Field(default=1, ge=1)  # chapters per LLM call
    # Quality review / refine settings
    refine_frequency_threshold: int = 50  # min corpus freq for auto-review
    refine_batch_size: int = Field(default=10, ge=1)  # terms per review batch
    refine_context_sentences: int = Field(default=20, ge=1)  # sentence windows per term
    refine_tiers: list[list[str]] = Field(default_factory=list)  # provider tiers for quality review
    # Deprecated flat fields kept for backward compat
    stage1_providers: list[str] = Field(default_factory=list)
    stage2_providers: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _migrate_flat_to_tiers(self) -> "GlossaryConfig":
        if not self.stage1_tiers and self.stage1_providers:
            self.stage1_tiers = [self.stage1_providers]
        if not self.stage2_tiers and self.stage2_providers:
            self.stage2_tiers = [self.stage2_providers]
        return self


class OutputConfig(BaseModel):
    format: Literal["markdown", "json", "epub", "both", "all"] = "markdown"
    directory: str = "./output"
    filename_pattern: str = "chapter-{number:04d}.md"
    include_front_matter: bool = True
    include_translation_notes: bool = True


class DatabaseConfig(BaseModel):
    path: str = "./data/babel.db"


class PostprocessConfig(BaseModel):
    mode: Literal["manual", "auto"] = "manual"
    one_click_enabled: bool = True
    scan_jobs: int = 0
    scan_chunk_size: int = 128
    rerun_jobs: int = 2
    local_provider_profile: str = "nim-deepseek-v3.2"
    cleanup_provider: str = "nim-deepseek-v3.2"
    local_context_tokens: int = 10_000
    local_max_output_tokens: int = 3_000
    local_max_source_tokens: int = 1_800
    strict_gate: bool = True
    glossary_enforcement_optional: bool = True
    proofread_provider: str = ""
    proofread_temperature: float = 1.0
    proofread_rpm: int = 0


class JDEngineConfig(BaseModel):
    api: dict[str, APIProviderConfig] = Field(default_factory=dict)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    translation: TranslationConfig = Field(default_factory=TranslationConfig)
    glossary: GlossaryConfig = Field(default_factory=GlossaryConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    postprocess: PostprocessConfig = Field(default_factory=PostprocessConfig)


def load_config(path: Path | str | None = None) -> JDEngineConfig:
    """Load and validate config from YAML file."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH

    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    # Load .env from project root (parent of config/)
    _load_dotenv(config_path.resolve().parent.parent)

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ConfigError(f"Invalid config format in {config_path}")

    # Expand ${VAR} references using environment variables
    raw = _expand_env_vars(raw)

    # Reshape api section: flat dict of providers → dict[str, APIProviderConfig]
    api_raw = raw.pop("api", {})
    api_providers = {}
    for name, provider_data in api_raw.items():
        if isinstance(provider_data, dict):
            api_providers[name] = APIProviderConfig(**provider_data)

    try:
        config = JDEngineConfig(api=api_providers, **raw)
    except Exception as e:
        raise ConfigError(f"Config validation error: {e}") from e

    return config


_config: JDEngineConfig | None = None


def get_config() -> JDEngineConfig:
    """Get the loaded config singleton."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def set_config(config: JDEngineConfig) -> None:
    """Override the config singleton (for testing)."""
    global _config
    _config = config
