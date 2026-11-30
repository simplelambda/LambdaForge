"""Conjunctive weak-label filtering is native, metadata-only, typed and pre-pagination."""

import json
import sys
from dataclasses import replace

import pytest
from lambdaforge.data.index import DatasetIndex, DatasetMember


def test_global_label_is_independent_of_local_gt_and_filters_before_pagination(tmp_path):
    index = DatasetIndex.write(
        tmp_path / "index.jsonl",
        [
            DatasetMember(
                str(i),
                partitions={"split": "validation", "global_phenotype": "X" if i % 3 else "Y"},
                targets=(
                    {"dna_binding": 1, "local_ground_truth": False}
                    if i >= 50
                    else {"local_ground_truth": False}
                ),
                metadata={"year": 2020 + i},
            )
            for i in range(90)
        ]
        + [
            DatasetMember(
                "negative",
                partitions={"split": "validation", "global_phenotype": "X"},
                targets={"dna_binding": 0, "local_ground_truth": False},
            )
        ],
    )
    filters = [
        {"field": "targets.dna_binding", "operator": "eq", "value": 1},
        {"field": "partitions.global_phenotype", "value": "X"},
    ]
    result = index.page(
        partitions={"split": "validation"}, filters=filters, offset=3, limit=5, facets=True
    )
    expected = [str(i) for i in range(50, 90) if i % 3]
    assert result["total"] == len(expected)
    assert [m["id"] for m in result["members"]] == expected[3:8]
    assert result["has_more"]
    assert index.page(filters=[{"field": "targets.dna_binding", "value": 0}])["total"] == 1
    assert (
        index.page(filters=[{"field": "targets.dna_binding", "operator": "ne", "value": 1}])[
            "total"
        ]
        == 1
    )
    assert (
        index.page(filters=[{"field": "targets.dna_binding", "operator": "missing"}])["total"] == 50
    )
    assert index.page(filters=[{"field": "targets.dna_binding", "value": True}])["total"] == 0
    fields = {f["field"]: f for f in result["facets"]["fields"]}
    assert {v["value"] for v in fields["partitions.global_phenotype"]["values"]} == {"X", "Y"}
    assert (
        index.page(
            query="negative", filters=[{"field": "metadata.year", "operator": "gte", "value": 2050}]
        )["total"]
        == 0
    )


@pytest.mark.parametrize(
    "filters",
    [
        [{"field": "assets.password", "value": "x"}],
        [{"field": "targets.dna_binding", "operator": "bad"}],
        [{"field": "metadata.year", "operator": "gt", "value": "2020"}],
        [{"field": "metadata.password", "value": "x"}],
        [{}],
        [{"field": "targets.x", "operator": "in", "value": []}],
    ],
)
def test_invalid_filters_fail_before_opening_index(tmp_path, filters):
    with pytest.raises(ValueError):
        DatasetIndex(tmp_path / "absent").page(filters=filters)


def test_facets_are_bounded_and_do_not_publish_secrets(tmp_path):
    index = DatasetIndex.write(
        tmp_path / "index.jsonl",
        [
            DatasetMember(str(i), metadata={"phenotype": str(i), "password": "never-publish"})
            for i in range(100)
        ],
    )
    facets = index.page(facets=True)["facets"]["fields"]
    assert [f["field"] for f in facets] == ["metadata.phenotype"]
    assert facets[0]["truncated"] and len(facets[0]["values"]) == 64


def test_service_and_stdlib_remote_reader_preserve_query_filters_and_facets(tmp_path):
    from lambdaforge.controlplane.ClusterCatalog import ClusterCatalog
    from lambdaforge.controlplane.ClusterProfile import ClusterProfile
    from lambdaforge.data.DatasetPublisher import DatasetPublisher
    from lambdaforge.data.DatasetRegistry import DatasetRegistry
    from lambdaforge.data.DatasetService import DatasetService

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "x.txt").write_text("not read by filters")
    registry = DatasetRegistry(tmp_path / "registry.json")
    record = DatasetPublisher(registry).publish_members(
        "Filtered",
        "1",
        [
            {
                "id": str(i),
                "partitions": {"split": "validation", "global_phenotype": "X"},
                "targets": {"dna_binding": i % 2},
                "assets": {"x": "x.txt"},
            }
            for i in range(75)
        ],
        source_root=raw,
        publication_root=tmp_path / "published",
        cluster="local",
        build_provenance={"fixture": True},
    )
    registry.register(
        replace(
            record, placements=(*record.placements, replace(record.placements[0], cluster="remote"))
        )
    )
    catalog = ClusterCatalog(
        {
            "local": ClusterProfile("local"),
            "remote": ClusterProfile("remote", python=sys.executable),
        }
    )
    service = DatasetService(registry, catalog)
    for cluster in ("local", "remote"):
        page = service.members(
            record.key,
            cluster=cluster,
            filters=[{"field": "targets.dna_binding", "value": 1}],
            facets=True,
            offset=25,
            limit=5,
        )
        assert page["total"] == 37 and [r["id"] for r in page["members"]] == [
            "51",
            "53",
            "55",
            "57",
            "59",
        ]
        assert len(page["facets"]["fields"]) == 3


def test_cli_forwards_typed_filters_and_facets(monkeypatch,capsys):
    import importlib
    from lambdaforge.cli.parser import build_parser
    module=importlib.import_module('lambdaforge.cli.DatasetCommands')
    captured={}
    class Service:
        discovery_warnings=[]
        def __init__(self,**kwargs):pass
        def members(self,selector,**kwargs):
            captured.update(kwargs)
            return {'members':[],'total':0,'has_more':False,'facets':{'fields':[]}}
    monkeypatch.setattr(module,'DatasetService',Service)
    monkeypatch.setattr(module.ClusterCatalog,'load',lambda *args:None)
    raw='[{"field":"targets.dna_binding","value":1}]'
    args=build_parser().parse_args(['datasets','members','example@1','--query','protein','--filters',raw,'--facets','--json'])
    module.DatasetCommands.run(args)
    assert captured['filters']==json.loads(raw) and captured['facets'] and captured['query']=='protein'


def test_null_labels_are_unknown_in_inequality_filters(tmp_path):
    index=DatasetIndex.write(tmp_path/'labels.jsonl',[DatasetMember('positive',targets={'dna_binding':1}),DatasetMember('negative',targets={'dna_binding':0}),DatasetMember('null',targets={'dna_binding':None}),DatasetMember('absent')])
    assert [m['id'] for m in index.page(filters=[{'field':'targets.dna_binding','operator':'ne','value':1}])['members']]==['negative']
    assert [m['id'] for m in index.page(filters=[{'field':'targets.dna_binding','value':None}])['members']]==['null']
    assert index.page(facets=True)['facets']['member_count']==4
