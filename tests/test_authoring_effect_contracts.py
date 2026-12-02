"""Cluster and Work configuration schema contracts and native provider boundaries."""

import json
import subprocess
import sys

import pytest
from jsonschema import Draft202012Validator, ValidationError

from lambdaforge.configuration import ConfigurationSchemas
from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.GpuAccessPolicy import GpuAccessPolicy


def test_cluster_schema_defaults_conditions_variants_and_cli_do_not_claim_grants() -> None:
    static = ConfigurationSchemas.schema("cluster")
    Draft202012Validator.check_schema(static)
    for prefix in (["gpu"], ["gpu", "exec"], ["site-launcher", "--"]):
        config = {
            "transport": "ssh",
            "host": "synthetic.invalid",
            "workspace": "/scratch/test",
            "gpu_access": {
                "mode": "command",
                "command_prefix": prefix,
                "visibility_command": ["site-grant", "--json"],
            },
            "pytorch": {"require_cuda": True},
            "python": {"strategy": "existing", "executable": "python3"},
            "resource_safety": "throughput",
        }
        effective = ConfigurationSchemas.resolve_cluster("fixture", config)
        native = ClusterProfile.from_mapping("fixture", config)
        assert effective == native.to_dict()
        assert native.gpu_access.wrap(["python3", "work.py"]) == tuple(
            [*prefix, "python3", "work.py"]
        )
        assert native.gpu_access.visibility_probe() == ("site-grant", "--json")
        native.gpu_access.require_owned_reservation_contract()
    with pytest.raises(ValidationError):
        ConfigurationSchemas.resolve_cluster("bad", {"scheduler": "invented"})
    with pytest.raises(ValidationError):
        ConfigurationSchemas.resolve_cluster("bad", {"transport": "ssh"})
    with pytest.raises(ValidationError):
        ConfigurationSchemas.resolve_cluster("bad", {"auth": {"credential": "password-raw"}})
    unsafe = GpuAccessPolicy(
        "command", ("gpu",), claim_command=("gpu", "claim"), release_command=("gpu", "release")
    )
    with pytest.raises(ValueError, match="ownership"):
        unsafe.require_owned_reservation_contract()
    result = subprocess.run(
        [sys.executable, "-m", "lambdaforge", "config", "schema", "--kind", "cluster", "--json"],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    assert json.loads(result.stdout) == static
    assert ConfigurationSchemas.schema("work")["x-contract-version"] == "work-config-v1"
