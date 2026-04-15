"""Dialog for importing local files or via so-novel URL."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
)
from qasync import asyncSlot
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.events import NOVEL_ADDED, bus
from src.modules.ingest.importer import import_novel
from src.modules.ingest.so_novel import is_http_url_source

logger = logging.getLogger(__name__)


class ImportDialog(QDialog):
    """Import dialog with local file/folder and so-novel URL support."""

    imported = Signal(int)
    _PREVIEW_SCAN_MAX_LINES = 20_000
    _PREVIEW_SCAN_MAX_FILE_BYTES = 5 * 1024 * 1024

    def __init__(self, session_factory: async_sessionmaker[AsyncSession], parent=None):
        super().__init__(parent)
        self._session_factory = session_factory
        self._pending_preview_source = ""

        self.setWindowTitle("Import Novel")
        self.setModal(True)
        self.setAcceptDrops(True)
        self.resize(700, 320)

        layout = QGridLayout(self)

        layout.addWidget(QLabel("Source:"), 0, 0)
        self.source_edit = QLineEdit()
        self.source_edit.setPlaceholderText("Drag & drop a file/folder here, or browse...")
        self.source_edit.textChanged.connect(self._on_source_changed)
        layout.addWidget(self.source_edit, 0, 1)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(150)
        self._preview_timer.timeout.connect(self._update_source_preview)

        browse_file_btn = QPushButton("File")
        browse_file_btn.clicked.connect(self._pick_file)
        layout.addWidget(browse_file_btn, 0, 2)

        browse_dir_btn = QPushButton("Folder")
        browse_dir_btn.clicked.connect(self._pick_dir)
        layout.addWidget(browse_dir_btn, 0, 3)

        layout.addWidget(QLabel("Site:"), 1, 0)
        self.site_combo = QComboBox()
        self.site_combo.addItem("Auto", "auto")
        self.site_combo.addItem("Local Files", "local")
        self.site_combo.addItem("so-novel URL", "sonovel")
        layout.addWidget(self.site_combo, 1, 1)

        layout.addWidget(QLabel("so-novel cmd:"), 1, 2)
        self.so_novel_cmd_edit = QLineEdit("sonovel")
        layout.addWidget(self.so_novel_cmd_edit, 1, 3)

        layout.addWidget(QLabel("so-novel home:"), 2, 0)
        self.so_novel_home_edit = QLineEdit()
        layout.addWidget(self.so_novel_home_edit, 2, 1, 1, 2)
        so_novel_home_btn = QPushButton("Folder")
        so_novel_home_btn.clicked.connect(self._pick_so_novel_home)
        layout.addWidget(so_novel_home_btn, 2, 3)

        layout.addWidget(QLabel("Title (optional):"), 3, 0)
        self.title_edit = QLineEdit()
        layout.addWidget(self.title_edit, 3, 1, 1, 3)

        # --- Preview section ---
        self.preview_label = QLabel("")
        self.preview_label.setStyleSheet("color: #888; font-style: italic;")
        layout.addWidget(self.preview_label, 4, 0, 1, 4)

        # --- Progress bar ---
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar, 5, 0, 1, 4)

        self.status_label = QLabel("")
        layout.addWidget(self.status_label, 6, 0, 1, 4)

        self.button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.button_box.accepted.connect(self._on_accept)
        self.button_box.rejected.connect(self.reject)
        layout.addWidget(self.button_box, 7, 0, 1, 4)

    # --- Drag and drop ---

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path:
                self.source_edit.setText(path)

    # --- Preview ---

    def _on_source_changed(self, text: str) -> None:
        self._pending_preview_source = text
        self._preview_timer.start()

    def _update_source_preview(self) -> None:
        """Show a lightweight preview of detected chapters for local sources."""
        source = self._pending_preview_source.strip()
        if not source or is_http_url_source(source):
            self.preview_label.setText("URL source \u2014 chapter count available after import")
            return

        path = Path(source)
        if not path.exists():
            self.preview_label.setText("")
            return

        try:
            if path.is_file():
                file_size = path.stat().st_size
                if file_size > self._PREVIEW_SCAN_MAX_FILE_BYTES:
                    size_kb = file_size / 1024
                    self.preview_label.setText(f"Large file: {size_kb:.0f} KB (chapter scan skipped)")
                    return

                chapter_count, first, last, truncated = self._scan_file_chapter_headers(path)
                if chapter_count > 0:
                    suffix = " (partial scan)" if truncated else ""
                    first_text = first[:50]
                    last_text = last[:50] if last else first_text
                    self.preview_label.setText(
                        f"~{chapter_count} chapters detected{suffix} | "
                        f"First: {first_text} | Last: {last_text}"
                    )
                else:
                    size_kb = file_size / 1024
                    self.preview_label.setText(f"Single file: {size_kb:.0f} KB")

            elif path.is_dir():
                txt_files = sorted(path.glob("*.txt"))
                if txt_files:
                    first_name = txt_files[0].name
                    last_name = txt_files[-1].name if len(txt_files) > 1 else first_name
                    self.preview_label.setText(
                        f"{len(txt_files)} .txt files found | "
                        f"First: {first_name} | Last: {last_name}"
                    )
                else:
                    all_files = list(path.iterdir())
                    self.preview_label.setText(f"Folder: {len(all_files)} items (no .txt files)")
        except Exception:
            logger.exception("Failed to build import preview for %s", path)
            self.preview_label.setText("")

    @classmethod
    def _scan_file_chapter_headers(cls, path: Path) -> tuple[int, str, str, bool]:
        count = 0
        first = ""
        last = ""
        truncated = False

        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line_index, line in enumerate(handle):
                if line_index >= cls._PREVIEW_SCAN_MAX_LINES:
                    truncated = True
                    break
                stripped = line.strip()
                if stripped.startswith("\u7b2c") or stripped.startswith("Chapter"):
                    count += 1
                    if not first:
                        first = stripped
                    last = stripped

        return count, first, last, truncated

    # --- Browsing ---

    def _pick_file(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Novel File",
            "",
            "Text Files (*.txt);;All Files (*)",
        )
        if file_path:
            self.source_edit.setText(file_path)

    def _pick_dir(self) -> None:
        dir_path = QFileDialog.getExistingDirectory(self, "Select Novel Folder")
        if dir_path:
            self.source_edit.setText(dir_path)

    def _pick_so_novel_home(self) -> None:
        dir_path = QFileDialog.getExistingDirectory(self, "Select so-novel Home")
        if dir_path:
            self.so_novel_home_edit.setText(dir_path)

    # --- Import ---

    @asyncSlot()
    async def _on_accept(self) -> None:
        source = self.source_edit.text().strip()
        title = self.title_edit.text().strip() or None
        site = self.site_combo.currentData()
        so_novel_cmd = self.so_novel_cmd_edit.text().strip() or "sonovel"
        so_novel_home = self.so_novel_home_edit.text().strip() or None

        if not source:
            QMessageBox.warning(self, "Missing Source", "Choose a file/folder or enter a novel URL first.")
            return

        if site == "sonovel" and not is_http_url_source(source):
            QMessageBox.warning(self, "Invalid Source", "so-novel mode requires a valid http(s) URL.")
            return

        if site == "local" and is_http_url_source(source):
            QMessageBox.warning(self, "Invalid Source", "Local mode requires a file or folder path.")
            return

        if not is_http_url_source(source) and not Path(source).exists():
            QMessageBox.warning(self, "Invalid Source", f"Path does not exist:\n{source}")
            return

        self.button_box.setEnabled(False)
        self.status_label.setText("Importing...")

        # Show progress bar
        self.progress_bar.setVisible(True)
        if is_http_url_source(source):
            # Indeterminate for URL sources
            self.progress_bar.setRange(0, 0)
        else:
            # Determinate for local — we'll update after import
            self.progress_bar.setRange(0, 0)  # indeterminate during import too

        try:
            novel_id = await import_novel(
                source=source,
                session_factory=self._session_factory,
                novel_title=title,
                site=site,
                so_novel_cmd=so_novel_cmd,
                so_novel_home=so_novel_home,
            )
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(100)
            await bus.emit(NOVEL_ADDED, novel_id=novel_id)
            self.imported.emit(novel_id)
            self.accept()
        except Exception as exc:
            self.progress_bar.setVisible(False)
            self.button_box.setEnabled(True)
            self.status_label.setText(f"Import failed: {exc}")
            QMessageBox.critical(self, "Import Failed", str(exc))
