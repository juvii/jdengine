"""Preview dialog for LLM cleanup proposals."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from src.modules.postprocess.engine import CleanupProposal, CleanupProposalSet

_WARN_BG = QBrush(QColor(255, 255, 180))  # light yellow


class CleanupPreviewDialog(QDialog):
    """Shows proposed CJK replacements with per-row checkboxes and editable English."""

    COL_CHECK = 0
    COL_CHAPTER = 1
    COL_FIELD = 2
    COL_FRAGMENT = 3
    COL_CONTEXT = 4
    COL_ENGLISH = 5

    def __init__(self, proposal_set: CleanupProposalSet, parent=None):
        super().__init__(parent)
        self._proposal_set = proposal_set
        self._proposals = list(proposal_set.proposals)

        self.setWindowTitle(f"LLM Cleanup Preview \u2014 {len(self._proposals)} proposals")
        self.resize(1100, 600)

        layout = QVBoxLayout(self)

        # Table
        self.table = QTableWidget(len(self._proposals), 6)
        self.table.setHorizontalHeaderLabels(
            ["\u2713", "Ch#", "Field", "CJK Fragment", "Context", "Proposed English"]
        )
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setSectionResizeMode(
            self.COL_CONTEXT, QHeaderView.Stretch
        )

        for row, proposal in enumerate(self._proposals):
            has_warning = bool(proposal.warning)

            # Checkbox — warned rows default to unchecked
            check_item = QTableWidgetItem()
            check_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            check_item.setCheckState(Qt.Unchecked if has_warning else Qt.Checked)
            self.table.setItem(row, self.COL_CHECK, check_item)

            # Chapter number
            ch_item = QTableWidgetItem(str(proposal.chapter_number))
            ch_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(row, self.COL_CHAPTER, ch_item)

            # Field
            field_item = QTableWidgetItem(proposal.field)
            field_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(row, self.COL_FIELD, field_item)

            # CJK Fragment
            frag_item = QTableWidgetItem(proposal.fragment)
            frag_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(row, self.COL_FRAGMENT, frag_item)

            # Context: ...before «FRAG» after...
            ctx_before = proposal.context_before[-40:] if len(proposal.context_before) > 40 else proposal.context_before
            ctx_after = proposal.context_after[:40] if len(proposal.context_after) > 40 else proposal.context_after
            context_text = f"...{ctx_before}\u300e{proposal.fragment}\u300f{ctx_after}..."
            ctx_item = QTableWidgetItem(context_text)
            ctx_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            self.table.setItem(row, self.COL_CONTEXT, ctx_item)

            # Proposed English (editable) — show warning as tooltip
            eng_item = QTableWidgetItem(proposal.proposed_english)
            eng_item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable)
            if has_warning:
                eng_item.setToolTip(proposal.warning)
            self.table.setItem(row, self.COL_ENGLISH, eng_item)

            # Yellow background for warned rows
            if has_warning:
                for col in range(self.table.columnCount()):
                    item = self.table.item(row, col)
                    if item:
                        item.setBackground(_WARN_BG)

        self.table.resizeColumnsToContents()
        # Re-apply stretch after resize
        self.table.horizontalHeader().setSectionResizeMode(
            self.COL_CONTEXT, QHeaderView.Stretch
        )
        layout.addWidget(self.table, stretch=1)

        # Buttons
        btn_row = QHBoxLayout()

        select_all_btn = QPushButton("Select All")
        select_all_btn.clicked.connect(self._select_all)
        btn_row.addWidget(select_all_btn)

        deselect_all_btn = QPushButton("Deselect All")
        deselect_all_btn.clicked.connect(self._deselect_all)
        btn_row.addWidget(deselect_all_btn)

        btn_row.addStretch(1)

        apply_btn = QPushButton("Apply Selected")
        apply_btn.clicked.connect(self.accept)
        btn_row.addWidget(apply_btn)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        layout.addLayout(btn_row)

    def _select_all(self) -> None:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, self.COL_CHECK)
            if item:
                item.setCheckState(Qt.Checked)

    def _deselect_all(self) -> None:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, self.COL_CHECK)
            if item:
                item.setCheckState(Qt.Unchecked)

    def get_accepted_proposals(self) -> list[CleanupProposal]:
        """Return checked proposals with possibly-edited English text."""
        accepted: list[CleanupProposal] = []
        for row in range(self.table.rowCount()):
            check_item = self.table.item(row, self.COL_CHECK)
            if check_item and check_item.checkState() == Qt.Checked:
                proposal = self._proposals[row]
                eng_item = self.table.item(row, self.COL_ENGLISH)
                if eng_item:
                    proposal.proposed_english = eng_item.text()
                accepted.append(proposal)
        return accepted
