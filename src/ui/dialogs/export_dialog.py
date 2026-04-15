"""Export dialog with format, chapter range, and directory selection."""

from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)
from qasync import asyncSlot
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.models import Chapter, ChapterStatus, Novel

logger = logging.getLogger(__name__)


class ExportDialog(QDialog):
    """Full-featured export dialog with format, range, and directory options."""

    exported = Signal(str)  # output path

    def __init__(
        self,
        novel_id: int,
        session_factory: async_sessionmaker[AsyncSession],
        default_dir: str = "./output",
        parent=None,
    ):
        super().__init__(parent)
        self._novel_id = novel_id
        self._session_factory = session_factory
        self._output_path: str | None = None

        self.setWindowTitle("Export Novel")
        self.setMinimumWidth(500)

        layout = QVBoxLayout(self)

        # --- Info ---
        self.info_label = QLabel(f"Novel ID: {novel_id}")
        self.info_label.setObjectName("heading")
        layout.addWidget(self.info_label)

        # --- Grid for options ---
        grid = QGridLayout()
        grid.setSpacing(8)
        row = 0

        # Format
        grid.addWidget(QLabel("Format:"), row, 0)
        self.format_combo = QComboBox()
        self.format_combo.addItem("Markdown", "markdown")
        self.format_combo.addItem("EPUB", "epub")
        self.format_combo.addItem("Both", "both")
        grid.addWidget(self.format_combo, row, 1, 1, 2)
        row += 1

        # Chapter range
        grid.addWidget(QLabel("Chapter range:"), row, 0)
        self.range_all = QCheckBox("All chapters")
        self.range_all.setChecked(True)
        self.range_all.toggled.connect(self._on_range_toggled)
        grid.addWidget(self.range_all, row, 1, 1, 2)
        row += 1

        grid.addWidget(QLabel("From:"), row, 0)
        self.range_start = QSpinBox()
        self.range_start.setMinimum(1)
        self.range_start.setMaximum(99999)
        self.range_start.setValue(1)
        self.range_start.setEnabled(False)
        grid.addWidget(self.range_start, row, 1)

        self.range_end_label = QLabel("To:")
        grid.addWidget(self.range_end_label, row, 2)
        row += 1

        grid.addWidget(QLabel(""), row, 0)
        self.range_end = QSpinBox()
        self.range_end.setMinimum(1)
        self.range_end.setMaximum(99999)
        self.range_end.setValue(1)
        self.range_end.setEnabled(False)
        grid.addWidget(self.range_end, row, 1)
        row += 1

        # Output directory
        grid.addWidget(QLabel("Output dir:"), row, 0)
        self.dir_edit = QLineEdit(default_dir)
        grid.addWidget(self.dir_edit, row, 1)
        self.dir_btn = QPushButton("Browse...")
        self.dir_btn.clicked.connect(self._browse_dir)
        grid.addWidget(self.dir_btn, row, 2)
        row += 1

        # Options
        self.front_matter_cb = QCheckBox("Include front matter")
        self.front_matter_cb.setChecked(True)
        grid.addWidget(self.front_matter_cb, row, 0, 1, 3)
        row += 1

        self.notes_cb = QCheckBox("Include translation notes")
        self.notes_cb.setChecked(True)
        grid.addWidget(self.notes_cb, row, 0, 1, 3)
        row += 1

        layout.addLayout(grid)

        # --- Chapter count preview ---
        self.preview_label = QLabel("")
        self.preview_label.setObjectName("secondary")
        layout.addWidget(self.preview_label)

        # --- Progress ---
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)  # indeterminate
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        # --- Status ---
        self.status_label = QLabel("")
        self.status_label.setObjectName("secondary")
        layout.addWidget(self.status_label)

        # --- Buttons ---
        btn_row = QHBoxLayout()
        self.export_btn = QPushButton("Export")
        self.export_btn.setObjectName("primary")
        self.export_btn.clicked.connect(self._do_export)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        self.open_folder_btn = QPushButton("Open Folder")
        self.open_folder_btn.setVisible(False)
        self.open_folder_btn.clicked.connect(self._open_folder)
        btn_row.addStretch(1)
        btn_row.addWidget(self.open_folder_btn)
        btn_row.addWidget(self.export_btn)
        btn_row.addWidget(self.cancel_btn)
        layout.addLayout(btn_row)

        # Load novel info
        asyncio.create_task(self._load_info())

    async def _load_info(self) -> None:
        try:
            async with self._session_factory() as session:
                novel = await session.get(Novel, self._novel_id)
                if novel:
                    self.info_label.setText(f"Export: {novel.title}")
                    self.range_end.setMaximum(novel.total_chapters)
                    self.range_end.setValue(novel.total_chapters)
                    self.range_start.setMaximum(novel.total_chapters)

                count_stmt = (
                    select(func.count(Chapter.id))
                    .where(
                        Chapter.novel_id == self._novel_id,
                        Chapter.status.in_([ChapterStatus.TRANSLATED, ChapterStatus.EXPORTED]),
                    )
                )
                result = await session.execute(count_stmt)
                translated = result.scalar() or 0
                total = novel.total_chapters if novel else 0
                self.preview_label.setText(f"{translated} of {total} chapters ready for export")
        except Exception:
            logger.exception("Failed to load export info")

    def _on_range_toggled(self, checked: bool) -> None:
        self.range_start.setEnabled(not checked)
        self.range_end.setEnabled(not checked)

    def _browse_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory", self.dir_edit.text())
        if path:
            self.dir_edit.setText(path)

    @asyncSlot()
    async def _do_export(self) -> None:
        fmt = self.format_combo.currentData()
        output_dir = self.dir_edit.text().strip()
        if not output_dir:
            QMessageBox.warning(self, "Missing Directory", "Please select an output directory.")
            return

        chapter_range = None
        if not self.range_all.isChecked():
            start = self.range_start.value()
            end = self.range_end.value()
            if start > end:
                QMessageBox.warning(self, "Invalid Range", "Start must be <= end.")
                return
            chapter_range = (start, end)

        self.export_btn.setEnabled(False)
        self.cancel_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.status_label.setText("Exporting...")

        try:
            paths = []

            if fmt in ("markdown", "both"):
                from src.modules.ingest.export import export_novel
                path = await export_novel(
                    novel_id=self._novel_id,
                    session_factory=self._session_factory,
                    output_dir=output_dir,
                    include_front_matter=self.front_matter_cb.isChecked(),
                    include_notes=self.notes_cb.isChecked(),
                    chapter_range=chapter_range,
                )
                paths.append(str(path))

            if fmt in ("epub", "both"):
                from src.modules.ingest.epub_export import export_novel_epub
                path = await export_novel_epub(
                    novel_id=self._novel_id,
                    session_factory=self._session_factory,
                    output_dir=output_dir,
                    chapter_range=chapter_range,
                )
                paths.append(str(path))

            self._output_path = paths[0] if paths else output_dir
            self.progress.setVisible(False)
            self.status_label.setText(f"Export complete: {', '.join(paths)}")
            self.open_folder_btn.setVisible(True)
            self.exported.emit(self._output_path)

        except Exception as exc:
            self.progress.setVisible(False)
            self.status_label.setText(f"Export failed: {exc}")
            QMessageBox.critical(self, "Export Failed", str(exc))
        finally:
            self.export_btn.setEnabled(True)
            self.cancel_btn.setEnabled(True)

    def _open_folder(self) -> None:
        if not self._output_path:
            return
        folder = Path(self._output_path)
        if folder.is_file():
            folder = folder.parent
        try:
            if sys.platform == "linux":
                subprocess.Popen(["xdg-open", str(folder)])
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            elif sys.platform == "win32":
                subprocess.Popen(["explorer", str(folder)])
        except Exception:
            logger.exception("Failed to open folder")
