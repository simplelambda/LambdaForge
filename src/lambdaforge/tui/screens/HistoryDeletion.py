"""Review and delete an explicit selection of native Works or Studies."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from threading import Thread
from typing import Any

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Label, SelectionList, Static

DeletionScope = Mapping[str, Sequence[Mapping[str, Any]]]


class HistoryDeletion(ModalScreen[bool]):
    """Freeze the exact reviewed subset and surface partial failures after applying it."""

    BINDINGS = [("escape", "close_dialog", "Close")]
    DEFAULT_CSS = """
    HistoryDeletion .wide-modal { height: 90%; width: 92; max-width: 96%; }
    #history-selection, #history-report { height: 1fr; min-height: 3; margin: 1 0; }
    #history-results { height: auto; }
    HistoryDeletion .modal-actions { height: auto; }
    HistoryDeletion .modal-actions Button { min-width: 0; padding: 0 1; }
    """

    def __init__(
        self,
        labels: Mapping[str, str],
        delete: Callable[[Sequence[str], DeletionScope | None], dict[str, Any]],
        *,
        marks: set[str],
        all_visible: bool = False,
        dataset_target: str | None = None,
    ) -> None:
        super().__init__()
        self.labels = dict(labels)
        self.marks = marks
        self.all_visible = all_visible
        self.dataset_target = dataset_target
        self.delete = delete
        self.reviewed: DeletionScope | None = None
        self._busy = False
        self._changed = False

    def compose(self) -> ComposeResult:
        with Vertical(classes="modal-card wide-modal"):
            yield Label(
                f"Delete dataset copies on {self.dataset_target}"
                if self.dataset_target
                else "Delete Work / Study history",
                classes="modal-title",
            )
            yield Static(
                "Only the listed copies on this location will be reviewed. Other locations "
                "and active consumers are protected."
                if self.dataset_target
                else "Mark Works or Studies from the filtered table. Deletion removes history and "
                "verified terminal Job workspaces, including their results and checkpoints. "
                "Shared caches and published datasets are not removed."
            )
            if self.all_visible:
                yield Static(f"Reviewing all {len(self.labels)} entries in the filtered table.")
            yield SelectionList(
                *((Text(label), key, key in self.marks) for key, label in self.labels.items()),
                id="history-selection",
            )
            with VerticalScroll(id="history-report"):
                yield Static("", id="history-results", markup=False)
            yield Static("", id="history-status", markup=False)
            with Horizontal(classes="modal-actions"):
                yield Button("Close", id="history-close")
                yield Button("Select all", id="history-all")
                yield Button("Clear selection", id="history-none")
                yield Button("Review", id="history-review", variant="primary")
                yield Button("Delete reviewed", id="history-apply", variant="error")

    def on_mount(self) -> None:
        self.query_one("#history-report").display = False
        self.query_one("#history-apply").display = False
        self.query_one("#history-selection", SelectionList).focus()
        self._selection_status()
        if self.all_visible and self.labels:
            self.call_after_refresh(self._operate, tuple(self.labels), None)

    def _selection_status(self) -> None:
        selection = self.query_one("#history-selection", SelectionList)
        self.query_one("#history-review", Button).disabled = not selection.selected
        self.query_one("#history-all", Button).disabled = not self.labels
        self.query_one("#history-none", Button).disabled = not selection.selected
        self.query_one("#history-status", Static).update(
            f"{len(selection.selected)} of {len(self.labels)} selected"
            if self.labels
            else "No eligible entries in the filtered table."
        )

    def on_selection_list_selected_changed(self) -> None:
        if not self._busy:
            self._selection_status()

    def action_close_dialog(self) -> None:
        if not self._busy:
            self.dismiss(self._changed)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        event.stop()
        if self._busy:
            return
        button = event.button.id
        selection = self.query_one("#history-selection", SelectionList)
        if button == "history-close":
            self.action_close_dialog()
        elif button == "history-all":
            selection.select_all()
        elif button == "history-none":
            selection.deselect_all()
        elif button == "history-review" and selection.selected:
            self._operate(tuple(selection.selected), None)
        elif button == "history-apply" and self.reviewed:
            self._operate(tuple(self.reviewed), self.reviewed)

    def _operate(self, ids: Sequence[str], reviewed: DeletionScope | None) -> None:
        self._busy = True
        self.query_one("#history-selection").display = False
        self.query_one("#history-report").display = True
        self.query_one("#history-results", Static).update("")
        for button in self.query(Button):
            button.disabled = True
        self.query_one("#history-status", Static).update(
            f"{'Deleting' if reviewed is not None else 'Reviewing'} {len(ids)} selection(s)…"
        )

        def run() -> None:
            try:
                result = self.delete(ids, reviewed)
            except Exception as error:
                self.app.call_from_thread(
                    self._complete, {"items": [{"error": str(error)}]}, reviewed is not None
                )
            else:
                self.app.call_from_thread(self._complete, result, reviewed is not None)

        Thread(target=run, daemon=True, name="lambdaforge-history-delete").start()

    def _complete(self, result: Mapping[str, Any], applied: bool) -> None:
        if not self.is_mounted:
            return
        self._busy = False
        # Refresh even on partial failure; some terminal workspaces may already be gone.
        self._changed = applied
        reviewed: dict[str, Sequence[Mapping[str, Any]]] = {}
        lines: list[str] = []
        total = succeeded = blocked = 0
        for item in result["items"]:
            key = item.get("key", item.get("work_id", ""))
            label = self.labels.get(key, "Deletion request")
            if "error" in item:
                blocked += 1
                lines.append(f"BLOCKED · {label}\n  {item['error']}")
                if item.get("partial_workspaces"):
                    size = sum(
                        int(plan.get("reclaimed_bytes", 0)) for plan in item["partial_workspaces"]
                    )
                    total += size
                    lines.append(f"  Earlier workspaces already removed: {_size(size)}.")
                continue
            if item.get("already_deleted"):
                lines.append(f"ALREADY REMOVED · {label}")
                continue
            succeeded += 1
            size = sum(
                int(plan.get("reclaimed_bytes" if applied else "reclaimable_bytes", 0))
                for plan in item.get("workspaces", ())
            )
            for placement in item.get("placements", ()):
                stale = placement["action"] == "CLEAN_STALE_REGISTRATION"
                size += 0 if stale else int(placement.get("size_bytes") or 0)
                label += f"\n  {placement['cluster']} · {placement['root']}"
                if stale:
                    label += " · stale registration only"
            total += size
            lines.append(f"{'REMOVED' if applied else 'READY'} · {label} · {_size(size)}")
            if item.get("unknown_history_only"):
                lines.append(
                    "  History only, remote workspace kept: "
                    + ", ".join(item["unknown_history_only"])
                )
            if not applied:
                reviewed[key] = item["deletion_scope"]
        self.reviewed = reviewed or None
        self.query_one("#history-results", Static).update("\n\n".join(lines))
        subject = "estimated dataset files" if self.dataset_target else "Job files"
        if applied:
            status = (
                f"{succeeded} removed · {blocked} blocked · {_size(total)} of {subject} removed."
            )
            if not self.dataset_target:
                status += " Use Clear storage to review newly unreferenced cache."
        else:
            status = f"{len(reviewed)} ready · {blocked} blocked · {_size(total)} of {subject}."
            if reviewed:
                status += " Delete reviewed only applies to READY entries."
        self.query_one("#history-status", Static).update(status)
        self.query_one("#history-close", Button).disabled = False
        for key in ("all", "none", "review"):
            self.query_one(f"#history-{key}").display = False
        apply = self.query_one("#history-apply", Button)
        apply.display = bool(reviewed)
        apply.disabled = not reviewed
        self.query_one("#history-close", Button).focus()


def _size(count: int) -> str:
    for unit, scale in (("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if count >= scale:
            return f"{count / scale:,.2f} {unit}"
    return f"{count:,} B"
