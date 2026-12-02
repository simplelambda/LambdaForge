---
name: testing-packaging
description: Use when running verification suites, fixing collection errors, updating pyproject.toml, or validating built wheels and sdists.
---

# Testing, Static Analysis & Packaging

## Verification Checklist
1. **Collection baseline**: `.venv/bin/pytest --collect-only -q` must collect with 0 errors.
2. **Lint & types**: Run `.venv/bin/ruff check` and `.venv/bin/mypy` on all touched modules.
3. **Acceptance & regressions**: Run `tests/test_reform_acceptance.py` plus affected domain suites.
4. **Packaging**: Build wheel and sdist (`python -m build --no-isolation --wheel --sdist`), inspect wheel contents for 0 forbidden modules and 0 heavy core dependencies (`torch`, `lightning`, `torchmetrics`, `textual`), build from a writable disposable source copy and run `tests/packaging/installed_wheel_smoke.py` against the installed wheel outside the checkout. Use existing tools and dependencies for offline checks.
5. **Honest reporting**: Distinguish local unit tests, simulated providers, and real remote cluster tests. Never claim remote execution or release bumps without authorization.
