"""Immutable DatasetVersion browser."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.widgets import DataTable, Select, Static

from lambdaforge.tui.screens.Base import EntitySelected
from lambdaforge.tui.screens.DeletableDataScreen import MARK_COLUMN, DeletableDataScreen


class DatasetScreen(DeletableDataScreen):
    """Browse immutable dataset versions, placements and lineage."""

    TITLE = "Datasets · versions, members, placements and lineage"
    FILTERABLE = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.target = ""
        self._locations: tuple[str, ...] = ()

    def controls(self) -> ComposeResult:
        yield Select(
            [("All locations · choose a cluster to delete", "")],
            allow_blank=False,
            value="",
            id="datasets-delete-target",
        )
        yield from super().controls()

    def _loaded(self, value: Any) -> None:
        locations = tuple(
            sorted({p["cluster"] for item in value for p in item.get("placements", ())})
        )
        if locations != self._locations:
            self._locations = locations
            select = self.query_one("#datasets-delete-target", Select)
            target = self.target if self.target in locations else ""
            select.set_options(
                [("All locations · choose a cluster to delete", "")]
                + [(f"Location: {cluster}", cluster) for cluster in locations]
            )
            select.value = target
        super()._loaded(value)
        warnings = {warning for item in value for warning in item.get("discovery_warnings", ())}
        conflicts = any(item.get("inventory_conflict") for item in value)
        if warnings or conflicts:
            self.query_one("#screen-status", Static).update(
                "Identity conflicts detected · inspect the selected dataset details."
                if conflicts
                else "Partial inventory · remote discovery warnings in dataset details."
            )

    def _visible(self, value: Any) -> list[dict[str, Any]]:
        if not isinstance(value, list):
            return []
        query = self._filter_text.casefold().strip()
        return [
            item
            for item in value
            if (not self.target or self._placement(item) is not None)
            and query
            in (
                f"{item.get('name')}@{item.get('version')} {item.get('dataset_id')} "
                + " ".join(str(p.get("cluster", "")) for p in item.get("placements", ()))
            ).casefold()
        ]

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id != "datasets-delete-target" or event.value != event.select.value:
            return
        new = str(event.value) if isinstance(event.value, str) else ""
        if new == self.target:
            return
        self.target = new
        self.marked.clear()
        self._anchor = None
        self._range_base = None
        if self.last_success is not None:
            self.populate(self.query_one("#screen-table", DataTable), self.last_success)

    def deletion_rows(self) -> list[dict[str, Any]]:
        return self._visible(self.last_success)

    def _placement(self, item: dict[str, Any]) -> dict[str, Any] | None:
        return next(
            (p for p in item.get("placements", ()) if p.get("cluster") == self.target), None
        )

    @staticmethod
    def _key(item: dict[str, Any]) -> str:
        return f"{item.get('name')}@{item.get('version')}:{item.get('dataset_id')}"

    def deletion_key(self, item: dict[str, Any]) -> str | None:
        return self._key(item) if item.get("dataset_id") and self._placement(item) else None

    def deletion_copy(self, item: dict[str, Any]) -> dict[str, str]:
        placement = self._placement(item)
        assert placement is not None
        return {
            "dataset": f"{item['name']}@{item['version']}",
            "id": str(item["dataset_id"]),
            "root": str(placement.get("root") or ""),
        }

    def populate(self, table: DataTable[Any], value: Any) -> None:
        table.clear(columns=True)
        table.add_column("✓", key=MARK_COLUMN, width=2)
        table.add_columns("Dataset", "Members", "Size", "Locations", "Identity")
        for item in self._visible(value):
            placements = item.get("placements", [])
            table.add_row(
                self.mark_cell(self.deletion_key(item)),
                f"{item.get('name')}@{item.get('version')}",
                str(item.get("sample_count", 0)),
                self._bytes(self._dataset_size(item)),
                ", ".join(str(entry.get("cluster")) for entry in placements) or "none",
                ("REFERENCE · " if item.get("project_reference") else "")
                + ("CONFLICT · " if item.get("inventory_conflict") else "")
                + str(item.get("dataset_id", ""))[-12:],
                key=self._key(item),
            )
        self.sync_marks()
        self.query_one("#screen-detail", Static).update(self.detail(table.cursor_row))

    def detail(self, row: int) -> str:
        items = self.deletion_rows()
        if not 0 <= row < len(items):
            return "Dataset selection is unavailable."
        item = items[row]
        placements = item.get("placements", ())
        locations = ", ".join(
            str(entry.get("cluster", "unknown")) for entry in placements if isinstance(entry, dict)
        )
        partitions = item.get("partitions", {})
        lineage = item.get("lineage", ())
        lineage = lineage if isinstance(lineage, list | tuple) else ()
        return (
            f"{item.get('name')}@{item.get('version')}  ·  IMMUTABLE\n"
            f"Scale        {item.get('sample_count', 0)} members · "
            f"{self._bytes(self._dataset_size(item))}\n"
            f"Organization {len(partitions) if isinstance(partitions, dict) else 0} partitions · "
            f"{len(lineage)} lineage inputs\n"
            f"Locations    {locations or 'not materialized'}\n"
            f"Content ID   {item.get('content_id', item.get('dataset_id', 'unavailable'))}\n"
            + (
                "CONFLICT: the same version has different content across indexes. "
                "Open Manage copies to explicitly choose a reference or retire one exact copy.\n"
                if item.get("inventory_conflict")
                else ""
            )
            + (
                "PROJECT REFERENCE: used for future dataset resolution, not an equivalence claim.\n"
                if item.get("project_reference")
                else ""
            )
            + (
                "Discovery incomplete: " + "; ".join(item.get("discovery_warnings", ())) + "\n"
                if item.get("discovery_warnings")
                else ""
            )
            + "Enter/right opens bounded members, statistics, integrity and lineage views."
        )

    def open_row(self, row: int) -> None:
        items = self.deletion_rows()
        if 0 <= row < len(items):
            self.post_message(EntitySelected("dataset", items[row]))

    @staticmethod
    def _bytes(value: Any) -> str:
        if not isinstance(value, int | float):
            return "unknown"
        size = float(value)
        for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
            if abs(size) < 1024 or unit == "TiB":
                return f"{size:.1f} {unit}"
            size /= 1024
        return "unknown"

    @staticmethod
    def _dataset_size(item: dict[str, Any]) -> int | None:
        direct = item.get("size_bytes")
        if isinstance(direct, int):
            return direct
        for placement in item.get("placements", ()):
            if isinstance(placement, dict) and isinstance(placement.get("size_bytes"), int):
                return int(placement["size_bytes"])
        return None
