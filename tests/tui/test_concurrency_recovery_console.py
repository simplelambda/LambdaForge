"""The shared recovery modal reviews auto/integer concurrency without launching anything."""

import asyncio

from textual.widgets import Button, Checkbox, Static

from lambdaforge.tui.App import LambdaForgeApp
from lambdaforge.tui.screens.Workspace import StudyRetryConfirmation
from tests.tui.test_research_console_014 import FakeServices


def test_study_modal_exposes_packing_and_separate_code_and_operational_approval():
    preview = {
        "strategy": "sweep",
        "resumable": True,
        "reuse_runs": 11,
        "retry_runs": 16,
        "pending_runs": 5,
        "code_change_detected": True,
        "configuration": {
            "selected_exists": True,
            "selected_path": "reviewed.yaml",
            "sha256": "a" * 64,
        },
        "operational_recovery": {
            "contract": "study-concurrency-v1",
            "changes": {
                "execution.max_parallel": {
                    "original": "auto",
                    "effective": 2,
                    "reason": "Concurrency ceiling only",
                }
            },
            "packing": {"requested_gpus": 1, "max_parallel": 2, "runs_per_gpu": "auto"},
        },
    }
    result = []

    async def exercise():
        app = LambdaForgeApp(FakeServices())
        async with app.run_test(size=(140, 50)) as pilot:
            dialog = StudyRetryConfirmation(preview)
            app.push_screen(dialog, result.append)
            await pilot.pause()
            text = str(dialog.query_one("#retry-operational-diff", Static).render())
            assert "execution.max_parallel: auto → 2" in text and "Packing ceilings" in text
            button = dialog.query_one("#retry-confirm", Button)
            dialog.on_button_pressed(Button.Pressed(button))
            assert not result
            dialog.query_one("#retry-compatible-code", Checkbox).value = True
            await pilot.pause()
            dialog.on_button_pressed(Button.Pressed(button))
            assert not result
            dialog.query_one("#retry-operational-approval", Checkbox).value = True
            await pilot.pause()
            dialog.on_button_pressed(Button.Pressed(button))
            await pilot.pause()
            assert result == [
                {
                    "accept_code_change": True,
                    "accept_operational_changes": True,
                    "config": "reviewed.yaml",
                    "config_sha256": "a" * 64,
                }
            ]

    asyncio.run(exercise())
