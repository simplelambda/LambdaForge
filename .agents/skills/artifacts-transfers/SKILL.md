---
name: artifacts-transfers
description: Use when modifying ArtifactService, TransferService, ProviderEndpointTransport, DataPlacementService, EndpointTransport, replica verification, or dataset/artifact placement.
---

# General Artifacts, Unified Transfers & Automatic Placement

## Source Ownership
- `src/lambdaforge/artifacts/models.py`, `service.py`, `transfers.py`, `placement.py`
- `src/lambdaforge/controlplane/Transport.py`, `LocalTransport.py`, `BinaryCommand.py`
- `src/lambdaforge/data/DatasetTransfer.py`, `DatasetTransferRouting.py`, `DatasetReplicationService.py`

## Hard Invariants
1. **Directional route authorization**: Direct push (`DIRECT`) and pull (`DIRECT_PULL`) routes are strictly directional and require an actual supported capability on the transport. Never fall back to controller relay when a direct capability is unavailable; relay requires explicit `allow_relay=True`.
2. **Genuinely bounded streaming**: Use `ProviderEndpointTransport.iter_pack_chunks(...)` piped directly into `stream_unpack_atomic(...)` over `Transport.stream(...)`; never buffer an entire artifact into a single `bytes` object in controller RAM.
3. **Safe archive extraction**: Reject absolute TAR paths, drive prefixes, `..` traversal, symlinks, hard links, special device/FIFO entries, duplicate entries, and symbolic ancestors before writing any byte.
4. **Race-protected atomic immutable publication**: Acquire the portable exclusive lockfile (`O_CREAT | O_EXCL`) under the kernel-released publication lease. Reclaim only recognized interrupted locks while holding that lease. Retain ambiguous legacy locks and stages for owner review. Revalidate every path ancestor and the exact destination under the lock. Reuse an identical verified replica or reject conflicting content.
5. **Configured provider integration & Job-scoped remote placement**: Use `TransferService.from_cluster_catalog(...)` to register configured profiles and use native bounded peer SSH probes for push then pull. Keep the chosen direction pinned and prioritize verified direct/shared-storage replicas over authorized relay. `{artifact: "<id>"}` inputs are materialized during `ControlPlane._submit` with Job-scoped `artifact-bindings.json` (never mutating sealed bundles) and exported via `LAMBDAFORGE_ARTIFACT_BINDINGS_PATH` so remote workers verify physical content without requiring the controller's `.lambdaforge/artifacts` registry.
6. **Endpoint-namespaced & symlink-safe paths**: Local paths reject symbolic targets and symbolic ancestors BEFORE resolution (`normalize_endpoint_path(..., is_local=True)`); remote paths are validated as absolute POSIX paths (`is_local=False`) with every ancestor checked on the destination. Require a completed stream before committing staged content.

## Required Regression Tests
- `tests/test_unified_transfers_and_placement.py`, `tests/test_seventh_implementation_verification.py`, `tests/test_milestone_a_b_regressions.py`, `tests/test_reform_acceptance.py`.
