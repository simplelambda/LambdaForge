"""Metadata-only search happens before pagination for both local and remote readers."""

import pytest

from lambdaforge.data.index import DatasetIndex, DatasetMember


def test_search_combines_partition_and_label_before_pagination(tmp_path):
    index = DatasetIndex.write(
        tmp_path / "members.jsonl",
        (
            DatasetMember(
                str(i),
                partitions={"split": "train" if i % 2 == 0 else "test"},
                display={"name": f"Proteína {i}"},
            )
            for i in range(80)
        ),
    )
    page = index.page(query="PROTEÍNA", partitions={"split": "train"}, offset=25, limit=10)
    assert page["total"] == 40
    assert page["has_more"]
    assert [r["id"] for r in page["members"]] == [str(i) for i in range(50, 70, 2)]
    assert index.page(query="78", limit=1)["members"][0]["id"] == "78"
    assert index.page(query="absent")["total"] == 0
    assert index.page(offset=100)["has_more"] is False


@pytest.mark.parametrize("options", [{"offset": -1}, {"limit": 0}, {"query": "x" * 513}])
def test_search_rejects_invalid_bounds_without_reading_assets(tmp_path, options):
    with pytest.raises(ValueError):
        DatasetIndex(tmp_path / "absent-index").page(**options)


def test_service_forwards_query_on_local_and_stdlib_remote_placements(tmp_path):
    import sys
    from dataclasses import replace

    from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
    from lambdaforge.controlplane.ClusterProfile import ClusterProfile
    from lambdaforge.data.DatasetPublisher import DatasetPublisher
    from lambdaforge.data.DatasetRegistry import DatasetRegistry
    from lambdaforge.data.DatasetService import DatasetService

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "input.txt").write_text("fixture")
    registry = DatasetRegistry(tmp_path / "registry.json")
    record = DatasetPublisher(registry).publish_members(
        "SearchFixture",
        "1",
        [{"id": f"p-{i}", "assets": {"input": "input.txt"}} for i in range(35)],
        source_root=raw,
        publication_root=tmp_path / "published",
        cluster="local",
        build_provenance={"fixture": True},
    )
    record = replace(
        record, placements=(*record.placements, replace(record.placements[0], cluster="remote"))
    )
    registry.register(record)
    catalog = ClusterCatalog(
        {
            "local": ClusterProfile("local"),
            "remote": ClusterProfile("remote", python=sys.executable),
        }
    )
    service = DatasetService(registry, catalog)
    for cluster in ("local", "remote"):
        page = service.members(record.key, cluster=cluster, query="p-34", limit=1)
        assert page["total"] == 1
        assert page["members"][0]["id"] == "p-34"
