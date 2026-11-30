"""OpenSSH-based control-plane transport."""

from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Sequence
from contextlib import AbstractContextManager
from pathlib import Path

from lambdaforge.controlplane.BinaryCommand import BinaryCommand, subprocess_stream
from lambdaforge.controlplane.CommandResult import CommandResult
from lambdaforge.controlplane.RemoteCommandInterrupted import RemoteCommandInterrupted
from lambdaforge.controlplane.RemoteCommandTimeout import RemoteCommandTimeout
from lambdaforge.controlplane.SecretRedactor import SecretRedactor
from lambdaforge.controlplane.SshConnectionPolicy import SshConnectionPolicy
from lambdaforge.controlplane.Transport import Transport


class SshTransport(Transport):
    """Use the user's audited OpenSSH configuration and host-key policy."""

    def __init__(
        self,
        host: str,
        *,
        options: Sequence[str] = (),
        user: str | None = None,
        port: int = 22,
        connection: SshConnectionPolicy | None = None,
        control_root: str | Path | None = None,
    ) -> None:
        if not host.strip() or host.startswith("-") or "\n" in host:
            raise ValueError("SSH host must be a non-empty configured host name.")
        if any("\n" in item for item in options):
            raise ValueError("SSH options cannot contain newlines.")
        self.host = host
        self.user = user
        self.port = port
        self.connection = connection or SshConnectionPolicy()
        shared = list(options)
        if not self._has_option(shared, "ConnectTimeout"):
            shared.extend(("-o", f"ConnectTimeout={self.connection.connect_timeout:g}"))
        if self.connection.keepalive > 0 and not self._has_option(shared, "ServerAliveInterval"):
            shared.extend(("-o", f"ServerAliveInterval={self.connection.keepalive:g}"))
        if self.connection.multiplex and not self._has_option(shared, "ControlMaster"):
            root = self._control_root(control_root)
            shared.extend(
                (
                    "-o",
                    "ControlMaster=auto",
                    "-o",
                    f"ControlPersist={self.connection.persist:g}s",
                    "-o",
                    f"ControlPath={root}/%C",
                )
            )
        connection_options = tuple(shared)
        scp_options = tuple(shared)
        if port != 22:
            connection_options = ("-p", str(port), *connection_options)
            scp_options = ("-P", str(port), *scp_options)
        self.options = connection_options
        self.scp_options = scp_options

    @property
    def destination(self) -> str:
        """Return the OpenSSH target while preserving configured host aliases."""
        return f"{self.user}@{self.host}" if self.user else self.host

    def run(
        self,
        command: Sequence[str],
        *,
        cwd: str | Path | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        """Execute an argument vector remotely through one quoted command string."""
        if not command:
            raise ValueError("SSH commands cannot be empty.")
        remote = shlex.join(tuple(command))
        if cwd is not None:
            remote = f"cd {shlex.quote(str(cwd))} && exec {remote}"
        deadline = self.connection.command_timeout if timeout is None else timeout
        try:
            completed = subprocess.run(
                ("ssh", *self.options, self.destination, "--", remote),
                check=False,
                capture_output=True,
                text=True,
                shell=False,
                timeout=deadline,
            )
        except subprocess.TimeoutExpired as error:
            failure = RemoteCommandTimeout(remote, float(deadline or 0))
            for name in ("stdout", "stderr"):
                captured = getattr(error, name, None) or ""
                if isinstance(captured, bytes):
                    captured = captured.decode("utf-8", errors="replace")
                setattr(failure, name, SecretRedactor.redact(captured))
            raise failure from error
        if completed.returncode == 255:
            raise RemoteCommandInterrupted(
                "OpenSSH transport exit 255 (remote outcome unconfirmed)",
                stdout=completed.stdout,
                stderr=completed.stderr,
            )
        return CommandResult(completed.returncode, completed.stdout, completed.stderr)

    @staticmethod
    def _has_option(arguments: Sequence[str], name: str) -> bool:
        lowered = name.lower()
        return any(lowered in item.lower() for item in arguments)

    @staticmethod
    def _control_root(value: str | Path | None) -> str:
        if value is None:
            base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            value = base / "lambdaforge" / "ssh"
        root = Path(value).expanduser().resolve()
        # Unix-domain socket paths are short on several OpenSSH platforms. Keep a
        # private, deterministic fallback rather than silently disabling reuse.
        if len(str(root / ("f" * 40))) >= 96:
            root = Path("/tmp") / f"lambdaforge-{os.getuid()}" / "ssh"
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        root.chmod(0o700)
        return str(root)

    def put(self, source: str | Path, destination: str | Path) -> None:
        """Stage one explicit small bundle with OpenSSH scp."""
        source_path = Path(source).resolve()
        arguments = ["scp", *self.scp_options]
        if source_path.is_dir():
            arguments.append("-r")
        arguments.extend((str(source_path), f"{self.destination}:{destination}"))
        completed = subprocess.run(tuple(arguments), check=False, shell=False)
        if completed.returncode:
            raise RuntimeError(f"scp failed with exit code {completed.returncode}.")

    def stream(self, command: Sequence[str]) -> AbstractContextManager[BinaryCommand]:
        """Use the same audited SSH options/host keys for a bounded binary pipeline."""
        return subprocess_stream(
            ("ssh", *self.options, self.destination, "--", shlex.join(tuple(command)))
        )

    def get(self, source: str | Path, destination: str | Path) -> None:
        """Retrieve one explicit remote path through OpenSSH scp."""
        destination_path = Path(destination).resolve()
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(
            (
                "scp",
                *self.scp_options,
                f"{self.destination}:{source}",
                str(destination_path),
            ),
            check=False,
            shell=False,
        )
        if completed.returncode:
            raise RuntimeError(f"scp retrieval failed with exit code {completed.returncode}.")
