"""Lost transport is unknown remote completion, never a package/scientific exit."""

from __future__ import annotations

from lambdaforge.controlplane.SecretRedactor import SecretRedactor


class RemoteCommandInterrupted(ConnectionError):
    """Retain available command evidence without authorizing automatic replay."""

    def __init__(self, diagnostic: str, *, stdout: str = "", stderr: str = "") -> None:
        self.stdout = SecretRedactor.redact(stdout)
        self.stderr = SecretRedactor.redact(stderr)
        self.returncode = None
        super().__init__(
            f"{SecretRedactor.redact(diagnostic)}; "
            "remote completion unknown; command not replayed. "
            f"stdout={self.stdout[-4000:]!r}; stderr={self.stderr[-4000:]!r}"
        )
