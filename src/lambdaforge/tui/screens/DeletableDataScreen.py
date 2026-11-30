"""Shared browser toolbar and stable range selection for bulk deletion."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal
from textual.events import Click
from textual.widgets import Button, DataTable, Static

from lambdaforge.tui.screens.Base import DataScreen

MARK_COLUMN = "batch-mark"
MARK_HINT = "Click □ / Space to mark · Shift+click / Shift+↑↓ for a range"


class SelectionTable(DataTable[Any]):
    BINDINGS = [
        Binding("space", "mark_row", "Mark row"),
        Binding("shift+up", "extend_mark(-1)", show=False),
        Binding("shift+down", "extend_mark(1)", show=False),
    ]

    def on_click(self, event: Click) -> None:
        row, column = event.style.meta.get("row"), event.style.meta.get("column")
        if not isinstance(row, int) or not 0 <= row < self.row_count or event.button != 1:
            return
        page = self._browser()
        if page is None:
            return
        if event.shift or event.ctrl or column == 0:
            previous = self.cursor_row
            self.move_cursor(row=row)
            page.mark(row, extend=event.shift, previous=previous)
            event.prevent_default()
            event.stop()
        else:
            page.set_anchor(row)

    def action_mark_row(self) -> None:
        page = self._browser()
        if page is not None:
            page.mark(self.cursor_row)

    def action_extend_mark(self, offset: int) -> None:
        page = self._browser()
        if page is not None and self.row_count:
            previous = self.cursor_row
            row = min(max(0, self.cursor_row + offset), self.row_count - 1)
            self.move_cursor(row=row)
            page.mark(row, extend=True, previous=previous)

    def _browser(self) -> DeletableDataScreen | None:
        page = self.parent
        while page is not None and not isinstance(page, DeletableDataScreen):
            page = page.parent
        return page if isinstance(page, DeletableDataScreen) else None


class DeletableDataScreen(DataScreen):
    """Present marks by immutable row keys, never by a refreshed row's index."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.marked: set[str] = set()
        self._anchor: str | None = None
        self._range_base: set[str] | None = None

    def controls(self) -> ComposeResult:
        yield Horizontal(
            Button("Delete selected…", id=f"{self.id}-delete-selected", flat=True),
            Button("Delete all…", id=f"{self.id}-delete-all", flat=True, variant="error"),
            Button("Clear marks", id=f"{self.id}-clear-marks", flat=True, disabled=True),
            classes="batch-browser-actions",
        )
        yield Static(
            MARK_HINT,
            id="batch-mark-status",
            classes="batch-mark-status",
            markup=False,
        )

    def table_widget(self) -> DataTable[Any]:
        return SelectionTable(id="screen-table", cursor_type="row", zebra_stripes=True)

    def deletion_rows(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    def deletion_key(self, item: dict[str, Any]) -> str | None:
        if item.get("imported") or item.get("study_series_id"):
            return None
        value = item.get("work_id")
        return value if isinstance(value, str) and value.startswith("work-") else None

    def set_anchor(self, row: int) -> None:
        keys = self._keys()
        self._anchor = keys[row] if 0 <= row < len(keys) else None
        self._range_base = None

    def _keys(self) -> list[str | None]:
        return [self.deletion_key(item) for item in self.deletion_rows()]

    def mark(self, row: int, *, extend: bool = False, previous: int = 0) -> None:
        keys = self._keys()
        if not 0 <= row < len(keys):
            return
        key = keys[row]
        if extend:
            if self._anchor is None or self._anchor not in keys:
                self.set_anchor(previous)
            anchor = keys.index(self._anchor) if self._anchor is not None else row
            start, end = sorted((anchor, row))
            if self._range_base is None:
                self._range_base = self.marked.copy()
            self.marked = self._range_base | {
                value for value in keys[start : end + 1] if value is not None
            }
        elif key is not None:
            self.marked.symmetric_difference_update({key})
            self.set_anchor(row)
        self.sync_marks()

    def sync_marks(self) -> None:
        table = self.query_one("#screen-table", DataTable)
        keys = self._keys()
        self.marked.intersection_update(key for key in keys if key is not None)
        if self._anchor not in keys:
            self._anchor = None
            self._range_base = None
        for row, key in zip(table.ordered_rows, keys, strict=False):
            table.update_cell(row.key, MARK_COLUMN, self.mark_cell(key))
        self.query_one(f"#{self.id}-clear-marks", Button).disabled = not self.marked
        status = f"{len(self.marked)} marked · " if self.marked else ""
        self.query_one("#batch-mark-status", Static).update(status + MARK_HINT)

    def mark_cell(self, key: str | None) -> str:
        return "—" if key is None else "☑" if key in self.marked else "□"

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == f"{self.id}-clear-marks":
            event.stop()
            self.marked.clear()
            self._anchor = None
            self._range_base = None
            self.sync_marks()
