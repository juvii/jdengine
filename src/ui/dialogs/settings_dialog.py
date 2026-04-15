"""Settings dialog for editing JDEngine configuration.

Tabbed dialog matching the config structure. "Apply" saves to in-memory
config singleton. "Save to File" writes YAML with backup.
"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime

import yaml
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.core.config import JDEngineConfig, DEFAULT_CONFIG_PATH, set_config

logger = logging.getLogger(__name__)


def _int_spin(value: int, minimum: int = 0, maximum: int = 999999) -> QSpinBox:
    w = QSpinBox()
    w.setRange(minimum, maximum)
    w.setValue(value)
    return w


def _float_spin(value: float, minimum: float = 0.0, maximum: float = 999999.0, decimals: int = 2, step: float = 0.1) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(minimum, maximum)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    return w


def _check(value: bool) -> QCheckBox:
    w = QCheckBox()
    w.setChecked(value)
    return w


def _line(value: str, read_only: bool = False) -> QLineEdit:
    w = QLineEdit(value)
    w.setReadOnly(read_only)
    return w


class SettingsDialog(QDialog):
    """Configuration editor dialog."""

    def __init__(self, config: JDEngineConfig, parent=None):
        super().__init__(parent)
        self._config = config
        self.setWindowTitle("Settings")
        self.setMinimumSize(650, 550)

        layout = QVBoxLayout(self)

        self.tab_widget = QTabWidget()
        layout.addWidget(self.tab_widget, stretch=1)

        # Build tabs
        self._fields: dict[str, QWidget] = {}
        self._build_translation_tab()
        self._build_glossary_tab()
        self._build_pipeline_tab()
        self._build_output_tab()
        self._build_providers_tab()
        self._build_postprocess_tab()
        self._build_appearance_tab()
        self._populate_fields(self._config)

        # Buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)

        self.reset_btn = QPushButton("Reset to Defaults")
        self.reset_btn.clicked.connect(self._reset_defaults)
        btn_row.addWidget(self.reset_btn)

        self.apply_btn = QPushButton("Apply")
        self.apply_btn.setObjectName("primary")
        self.apply_btn.clicked.connect(self._apply)
        btn_row.addWidget(self.apply_btn)

        self.save_btn = QPushButton("Save to File")
        self.save_btn.clicked.connect(self._save_to_file)
        btn_row.addWidget(self.save_btn)

        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.accept)
        btn_row.addWidget(self.close_btn)

        layout.addLayout(btn_row)

    def _scrollable_form(self, tab_name: str) -> QFormLayout:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        inner = QWidget()
        form = QFormLayout(inner)
        form.setSpacing(8)
        form.setContentsMargins(16, 16, 16, 16)
        scroll.setWidget(inner)
        self.tab_widget.addTab(scroll, tab_name)
        return form

    def _add_field(self, form: QFormLayout, key: str, label: str, widget: QWidget) -> None:
        self._fields[key] = widget
        form.addRow(label, widget)

    # --- Translation tab ---

    def _build_translation_tab(self) -> None:
        t = self._config.translation
        form = self._scrollable_form("Translation")

        self._add_field(form, "t.temperature", "Temperature:", _float_spin(t.temperature, 0, 2, 2, 0.05))
        self._add_field(form, "t.max_output_tokens", "Max output tokens:", _int_spin(t.max_output_tokens, 256, 65536))
        self._add_field(form, "t.max_source_tokens", "Max source tokens:", _int_spin(t.max_source_tokens, 256, 65536))
        self._add_field(form, "t.concurrency", "Concurrency:", _int_spin(t.concurrency, 1, 64))
        self._add_field(form, "t.sequential_chapters", "Sequential chapters:", _int_spin(t.sequential_chapters, 0, 100))
        self._add_field(form, "t.parallel_summary_window", "Parallel summary window:", _int_spin(t.parallel_summary_window, 0, 50))
        self._add_field(form, "t.refine_enabled", "TER refine pass:", _check(t.refine_enabled))
        self._add_field(form, "t.refine_temperature", "Refine temperature:", _float_spin(t.refine_temperature, 0, 2, 2, 0.05))
        self._add_field(form, "t.cleanup_timeout_seconds", "Cleanup timeout (s):", _float_spin(t.cleanup_timeout_seconds, 1, 600, 1))
        self._add_field(form, "t.arc_summary_interval", "Arc summary interval:", _int_spin(t.arc_summary_interval, 1, 500))
        self._add_field(form, "t.frequency_penalty", "Frequency penalty:", _float_spin(t.frequency_penalty, -2, 2, 2, 0.1))
        self._add_field(form, "t.glossary_token_budget", "Glossary token budget:", _int_spin(t.glossary_token_budget, 100, 10000))

        # Routing sub-section
        form.addRow(QLabel(""))
        form.addRow(QLabel("Routing"))
        self._add_field(form, "t.routing.default", "Default provider:", _line(t.routing.default))
        self._add_field(form, "t.routing.fallback", "Fallback provider:", _line(t.routing.fallback))

    # --- Glossary tab ---

    def _build_glossary_tab(self) -> None:
        g = self._config.glossary
        form = self._scrollable_form("Glossary")

        self._add_field(form, "g.auto_extract", "Auto extract:", _check(g.auto_extract))
        self._add_field(form, "g.extraction_concurrency", "Extraction concurrency:", _int_spin(g.extraction_concurrency, 1, 200))
        self._add_field(form, "g.extraction_token_budget", "Extraction token budget:", _int_spin(g.extraction_token_budget, 1000, 200000))
        self._add_field(form, "g.seed_chapters", "Seed chapters:", _int_spin(g.seed_chapters, 1, 500))
        self._add_field(form, "g.sticky_chapters", "Sticky chapters:", _int_spin(g.sticky_chapters, 0, 50))
        self._add_field(form, "g.max_recursion_depth", "Max recursion depth:", _int_spin(g.max_recursion_depth, 0, 10))

    # --- Pipeline tab ---

    def _build_pipeline_tab(self) -> None:
        p = self._config.pipeline
        form = self._scrollable_form("Pipeline")

        self._add_field(form, "p.concurrency", "Concurrency:", _int_spin(p.concurrency, 1, 64))
        self._add_field(form, "p.retry_max", "Max retries:", _int_spin(p.retry_max, 0, 20))
        self._add_field(form, "p.retry_delay_seconds", "Retry delay (s):", _float_spin(p.retry_delay_seconds, 0, 120, 1))

    # --- Output tab ---

    def _build_output_tab(self) -> None:
        o = self._config.output
        form = self._scrollable_form("Output")

        fmt_combo = QComboBox()
        for fmt in ("markdown", "epub", "both", "json", "all"):
            fmt_combo.addItem(fmt, fmt)
        idx = fmt_combo.findData(o.format)
        if idx >= 0:
            fmt_combo.setCurrentIndex(idx)
        self._add_field(form, "o.format", "Default format:", fmt_combo)

        self._add_field(form, "o.directory", "Output directory:", _line(o.directory))
        self._add_field(form, "o.filename_pattern", "Filename pattern:", _line(o.filename_pattern))
        self._add_field(form, "o.include_front_matter", "Include front matter:", _check(o.include_front_matter))
        self._add_field(form, "o.include_translation_notes", "Include translation notes:", _check(o.include_translation_notes))

    # --- Providers tab ---

    def _build_providers_tab(self) -> None:
        form = self._scrollable_form("Providers")
        form.addRow(QLabel("API provider settings (API keys are masked)"))
        form.addRow(QLabel(""))

        for name, prov in self._config.api.items():
            form.addRow(QLabel(f"--- {name} ---"))
            self._add_field(form, f"api.{name}.base_url", "Base URL:", _line(prov.base_url))
            self._add_field(form, f"api.{name}.model", "Model:", _line(prov.model))
            key_display = prov.api_key[:8] + "..." if len(prov.api_key) > 8 else "***"
            self._add_field(form, f"api.{name}.api_key", "API Key:", _line(key_display, read_only=True))
            self._add_field(form, f"api.{name}.max_rpm", "Max RPM:", _int_spin(prov.max_rpm, 1, 10000))
            self._add_field(form, f"api.{name}.max_tpm", "Max TPM:", _int_spin(prov.max_tpm, 1, 100_000_000))
            form.addRow(QLabel(""))

    # --- Postprocess tab ---

    def _build_postprocess_tab(self) -> None:
        pp = self._config.postprocess
        form = self._scrollable_form("Postprocess")

        mode_combo = QComboBox()
        mode_combo.addItem("manual", "manual")
        mode_combo.addItem("auto", "auto")
        idx = mode_combo.findData(pp.mode)
        if idx >= 0:
            mode_combo.setCurrentIndex(idx)
        self._add_field(form, "pp.mode", "Mode:", mode_combo)

        self._add_field(form, "pp.one_click_enabled", "One-click enabled:", _check(pp.one_click_enabled))
        self._add_field(form, "pp.scan_jobs", "Scan jobs:", _int_spin(pp.scan_jobs, 0, 64))
        self._add_field(form, "pp.rerun_jobs", "Rerun jobs:", _int_spin(pp.rerun_jobs, 1, 64))
        self._add_field(form, "pp.local_provider_profile", "Rerun provider:", _line(pp.local_provider_profile))
        self._add_field(form, "pp.cleanup_provider", "LLM cleanup provider:", _line(pp.cleanup_provider))
        self._add_field(form, "pp.strict_gate", "Strict gate:", _check(pp.strict_gate))
        self._add_field(form, "pp.local_context_tokens", "Local context tokens:", _int_spin(pp.local_context_tokens, 512, 200000))
        self._add_field(form, "pp.local_max_output_tokens", "Local max output tokens:", _int_spin(pp.local_max_output_tokens, 256, 65536))
        self._add_field(form, "pp.local_max_source_tokens", "Local max source tokens:", _int_spin(pp.local_max_source_tokens, 256, 65536))

    # --- Appearance tab ---

    def _build_appearance_tab(self) -> None:
        form = self._scrollable_form("Appearance")
        form.addRow(QLabel("Theme and font settings"))
        form.addRow(QLabel("Use Ctrl+D or the sidebar toggle to switch themes at runtime."))

    # --- Actions ---

    def _get_value(self, key: str):
        w = self._fields.get(key)
        if w is None:
            return None
        if isinstance(w, QSpinBox):
            return w.value()
        if isinstance(w, QDoubleSpinBox):
            return w.value()
        if isinstance(w, QCheckBox):
            return w.isChecked()
        if isinstance(w, QLineEdit):
            return w.text()
        if isinstance(w, QComboBox):
            return w.currentData()
        return None

    def _set_field_value(self, key: str, value) -> None:
        w = self._fields.get(key)
        if w is None or value is None:
            return
        if isinstance(w, QSpinBox):
            w.setValue(int(value))
            return
        if isinstance(w, QDoubleSpinBox):
            w.setValue(float(value))
            return
        if isinstance(w, QCheckBox):
            w.setChecked(bool(value))
            return
        if isinstance(w, QLineEdit):
            w.setText(str(value))
            return
        if isinstance(w, QComboBox):
            idx = w.findData(value)
            if idx < 0:
                idx = w.findText(str(value))
            if idx >= 0:
                w.setCurrentIndex(idx)

    def _populate_fields(self, config: JDEngineConfig) -> None:
        t = config.translation
        self._set_field_value("t.temperature", t.temperature)
        self._set_field_value("t.max_output_tokens", t.max_output_tokens)
        self._set_field_value("t.max_source_tokens", t.max_source_tokens)
        self._set_field_value("t.concurrency", t.concurrency)
        self._set_field_value("t.sequential_chapters", t.sequential_chapters)
        self._set_field_value("t.parallel_summary_window", t.parallel_summary_window)
        self._set_field_value("t.refine_enabled", t.refine_enabled)
        self._set_field_value("t.refine_temperature", t.refine_temperature)
        self._set_field_value("t.cleanup_timeout_seconds", t.cleanup_timeout_seconds)
        self._set_field_value("t.arc_summary_interval", t.arc_summary_interval)
        self._set_field_value("t.frequency_penalty", t.frequency_penalty)
        self._set_field_value("t.glossary_token_budget", t.glossary_token_budget)
        self._set_field_value("t.routing.default", t.routing.default)
        self._set_field_value("t.routing.fallback", t.routing.fallback)

        g = config.glossary
        self._set_field_value("g.auto_extract", g.auto_extract)
        self._set_field_value("g.extraction_concurrency", g.extraction_concurrency)
        self._set_field_value("g.extraction_token_budget", g.extraction_token_budget)
        self._set_field_value("g.seed_chapters", g.seed_chapters)
        self._set_field_value("g.sticky_chapters", g.sticky_chapters)
        self._set_field_value("g.max_recursion_depth", g.max_recursion_depth)

        p = config.pipeline
        self._set_field_value("p.concurrency", p.concurrency)
        self._set_field_value("p.retry_max", p.retry_max)
        self._set_field_value("p.retry_delay_seconds", p.retry_delay_seconds)

        o = config.output
        self._set_field_value("o.format", o.format)
        self._set_field_value("o.directory", o.directory)
        self._set_field_value("o.filename_pattern", o.filename_pattern)
        self._set_field_value("o.include_front_matter", o.include_front_matter)
        self._set_field_value("o.include_translation_notes", o.include_translation_notes)

        pp = config.postprocess
        self._set_field_value("pp.mode", pp.mode)
        self._set_field_value("pp.one_click_enabled", pp.one_click_enabled)
        self._set_field_value("pp.scan_jobs", pp.scan_jobs)
        self._set_field_value("pp.rerun_jobs", pp.rerun_jobs)
        self._set_field_value("pp.local_provider_profile", pp.local_provider_profile)
        self._set_field_value("pp.cleanup_provider", pp.cleanup_provider)
        self._set_field_value("pp.strict_gate", pp.strict_gate)
        self._set_field_value("pp.local_context_tokens", pp.local_context_tokens)
        self._set_field_value("pp.local_max_output_tokens", pp.local_max_output_tokens)
        self._set_field_value("pp.local_max_source_tokens", pp.local_max_source_tokens)

        for name, prov in config.api.items():
            self._set_field_value(f"api.{name}.base_url", prov.base_url)
            self._set_field_value(f"api.{name}.model", prov.model)
            self._set_field_value(f"api.{name}.max_rpm", prov.max_rpm)
            self._set_field_value(f"api.{name}.max_tpm", prov.max_tpm)

    def _apply(self) -> None:
        """Apply settings to in-memory config singleton."""
        c = self._config

        # Translation
        c.translation.temperature = self._get_value("t.temperature")
        c.translation.max_output_tokens = self._get_value("t.max_output_tokens")
        c.translation.max_source_tokens = self._get_value("t.max_source_tokens")
        c.translation.concurrency = self._get_value("t.concurrency")
        c.translation.sequential_chapters = self._get_value("t.sequential_chapters")
        c.translation.parallel_summary_window = self._get_value("t.parallel_summary_window")
        c.translation.refine_enabled = self._get_value("t.refine_enabled")
        c.translation.refine_temperature = self._get_value("t.refine_temperature")
        c.translation.cleanup_timeout_seconds = self._get_value("t.cleanup_timeout_seconds")
        c.translation.arc_summary_interval = self._get_value("t.arc_summary_interval")
        c.translation.frequency_penalty = self._get_value("t.frequency_penalty")
        c.translation.glossary_token_budget = self._get_value("t.glossary_token_budget")
        c.translation.routing.default = self._get_value("t.routing.default")
        c.translation.routing.fallback = self._get_value("t.routing.fallback")

        # Glossary
        c.glossary.auto_extract = self._get_value("g.auto_extract")
        c.glossary.extraction_concurrency = self._get_value("g.extraction_concurrency")
        c.glossary.extraction_token_budget = self._get_value("g.extraction_token_budget")
        c.glossary.seed_chapters = self._get_value("g.seed_chapters")
        c.glossary.sticky_chapters = self._get_value("g.sticky_chapters")
        c.glossary.max_recursion_depth = self._get_value("g.max_recursion_depth")

        # Pipeline
        c.pipeline.concurrency = self._get_value("p.concurrency")
        c.pipeline.retry_max = self._get_value("p.retry_max")
        c.pipeline.retry_delay_seconds = self._get_value("p.retry_delay_seconds")

        # Output
        c.output.format = self._get_value("o.format")
        c.output.directory = self._get_value("o.directory")
        c.output.filename_pattern = self._get_value("o.filename_pattern")
        c.output.include_front_matter = self._get_value("o.include_front_matter")
        c.output.include_translation_notes = self._get_value("o.include_translation_notes")

        # Providers (base_url, model, rpm, tpm — not api_key)
        for name, prov in c.api.items():
            base_url = self._get_value(f"api.{name}.base_url")
            if base_url is not None:
                prov.base_url = base_url
            model = self._get_value(f"api.{name}.model")
            if model is not None:
                prov.model = model
            rpm = self._get_value(f"api.{name}.max_rpm")
            if rpm is not None:
                prov.max_rpm = rpm
            tpm = self._get_value(f"api.{name}.max_tpm")
            if tpm is not None:
                prov.max_tpm = tpm

        # Postprocess
        c.postprocess.mode = self._get_value("pp.mode")
        c.postprocess.one_click_enabled = self._get_value("pp.one_click_enabled")
        c.postprocess.scan_jobs = self._get_value("pp.scan_jobs")
        c.postprocess.rerun_jobs = self._get_value("pp.rerun_jobs")
        c.postprocess.local_provider_profile = self._get_value("pp.local_provider_profile")
        c.postprocess.cleanup_provider = self._get_value("pp.cleanup_provider")
        c.postprocess.strict_gate = self._get_value("pp.strict_gate")
        c.postprocess.local_context_tokens = self._get_value("pp.local_context_tokens")
        c.postprocess.local_max_output_tokens = self._get_value("pp.local_max_output_tokens")
        c.postprocess.local_max_source_tokens = self._get_value("pp.local_max_source_tokens")

        set_config(c)
        logger.info("Settings applied to in-memory config")
        QMessageBox.information(self, "Applied", "Settings applied to current session.")

    def _save_to_file(self) -> None:
        """Apply settings and write to config YAML with backup."""
        self._apply()

        config_path = DEFAULT_CONFIG_PATH
        if config_path.exists():
            backup = config_path.with_suffix(
                f".backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.yaml"
            )
            shutil.copy2(config_path, backup)
            logger.info("Config backup: %s", backup)

        c = self._config
        data: dict = {
            "api": {},
            "pipeline": c.pipeline.model_dump(),
            "translation": c.translation.model_dump(),
            "glossary": c.glossary.model_dump(),
            "output": c.output.model_dump(),
            "database": c.database.model_dump(),
            "postprocess": c.postprocess.model_dump(),
        }

        for name, prov in c.api.items():
            data["api"][name] = prov.model_dump()

        try:
            with open(config_path, "w") as f:
                yaml.dump(data, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
            logger.info("Config saved to %s", config_path)
            QMessageBox.information(self, "Saved", f"Config saved to {config_path}")
        except Exception as exc:
            logger.exception("Failed to save config")
            QMessageBox.critical(self, "Save Failed", str(exc))

    def _reset_defaults(self) -> None:
        reply = QMessageBox.question(
            self,
            "Reset to Defaults",
            "Reset all settings to factory defaults? This only affects the dialog, not your saved config.",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return

        defaults = JDEngineConfig()
        # Re-populate fields from defaults (preserve api keys)
        defaults.api = self._config.api
        self._config = defaults
        self._populate_fields(defaults)
        QMessageBox.information(
            self, "Reset", "Defaults loaded. Click Apply to use them."
        )
