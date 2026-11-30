"""Bounded, redacted evidence for verification, independent of scientific execution."""

from __future__ import annotations

import json
from collections.abc import Sequence

from lambdaforge.controlplane.CommandResult import CommandResult
from lambdaforge.controlplane.SecretRedactor import SecretRedactor
from lambdaforge.controlplane.Transport import Transport


def probe_diagnostic(phase: str, result: CommandResult, command: Sequence[str] = ()) -> str:
    """Do not mistake a warning on stderr for the cause of a failed command."""
    classification = "signal" if result.returncode < 0 else "command-exit"
    if result.returncode >= 0:
        for marker, kind in (
            ("GPU verification:", "gpu-runtime/grant"),
            ("Native library origin mismatch", "native-library-origin"),
            ("ModuleNotFoundError:", "import"),
            ("ImportError:", "import"),
            ("AssertionError", "assertion"),
        ):
            if marker in result.stderr:
                classification = kind
                break
    return SecretRedactor.redact(
        json.dumps(
            {
                "phase": phase,
                "command": [
                    SecretRedactor.redact(v)[:300] if "\n" not in v else "<verification source>"
                    for v in command
                ],
                "classification": classification,
                "exit_status": result.returncode,
                "stdout": SecretRedactor.redact(result.stdout)[-6000:],
                "stderr": SecretRedactor.redact(result.stderr)[-6000:],
            }
        )
    )


def run_verification(transport: Transport, command: Sequence[str], phase: str) -> CommandResult:
    """No automatic retry: a new operation reconnects but never replays unknown work."""
    try:
        result = transport.run(command)
    except (ConnectionError, TimeoutError) as error:
        evidence = {
            "phase": phase,
            "command": [
                SecretRedactor.redact(v)[:300] if "\n" not in v else "<verification source>"
                for v in command
            ],
            "classification": "transport/timeout"
            if isinstance(error, TimeoutError)
            else "transport/unknown-completion",
            "exit_status": None,
            "stdout": SecretRedactor.redact(getattr(error, "stdout", ""))[-6000:],
            "stderr": SecretRedactor.redact(getattr(error, "stderr", ""))[-6000:],
            "connection_error": SecretRedactor.redact(error)[-6000:],
        }
        raise RuntimeError(
            "Environment verification interrupted: " + SecretRedactor.redact(json.dumps(evidence))
        ) from error
    if result.returncode:
        return CommandResult(
            result.returncode, result.stdout, probe_diagnostic(phase, result, command)
        )
    return result
