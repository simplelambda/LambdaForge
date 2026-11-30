"""Construct control-plane providers from one cluster profile."""

import sys
from pathlib import PurePosixPath
from threading import Lock
from typing import cast

from lambdaforge.controlplane.ClusterProfile import ClusterProfile
from lambdaforge.controlplane.CredentialService import CredentialService
from lambdaforge.controlplane.EnvironmentProvider import EnvironmentProvider
from lambdaforge.controlplane.ExistingEnvironmentProvider import ExistingEnvironmentProvider
from lambdaforge.controlplane.LocalTransport import LocalTransport
from lambdaforge.controlplane.ManagedEnvironmentProvider import ManagedEnvironmentProvider
from lambdaforge.controlplane.PasswordSshTransport import PasswordSshTransport
from lambdaforge.controlplane.ProcessScheduler import ProcessScheduler
from lambdaforge.controlplane.Scheduler import Scheduler
from lambdaforge.controlplane.SlurmProfile import SlurmProfile
from lambdaforge.controlplane.SlurmScheduler import SlurmScheduler
from lambdaforge.controlplane.SshTransport import SshTransport
from lambdaforge.controlplane.Transport import Transport


class ControlPlaneFactory:
    """Centralize provider selection and keep services dependency-injectable."""

    def __init__(self, credentials: CredentialService | None = None) -> None:
        self.credentials = credentials or CredentialService()
        self._transports: dict[str, tuple[dict[str, object], Transport]] = {}
        self._transport_lock = Lock()

    @staticmethod
    def reader_command(
        profile: ClusterProfile,
        *,
        preferred: str | None = None,
        require_framework: bool = False,
    ) -> tuple[str, ...]:
        """Select a metadata interpreter without GPU claims or environment activation.

        Dependency placement may require the native product/result APIs. In that mode,
        probe candidates before executing the requested operation; an executable file alone
        does not prove a relocated Python prefix or its framework imports are usable.
        Failed operations are never retried under another interpreter.
        """
        if profile.transport == "local":
            return (preferred or sys.executable,)
        assert profile.storage is not None
        choose = """
preferred=$1; fallback=$2; pointer=$3; probe=$4; shift 4
usable() {
 command -v "$1" >/dev/null 2>&1 || return 1
 [ "$probe" = '-' ] || "$1" -B -c "$probe" </dev/null >/dev/null 2>&1
}
if [ "$preferred" != '-' ] && usable "$preferred"; then
 exec "$preferred" "$@"
fi
if [ -r "$pointer" ]; then
 IFS= read -r active < "$pointer"
 if [ -n "$active" ] && [ "$active" != "$preferred" ] && usable "$active"; then
  exec "$active" "$@"
 fi
fi
if [ "$probe" = '-' ]; then exec "$fallback" "$@"; fi
if [ "$fallback" != "$preferred" ] && [ "$fallback" != "${active:-}" ] && usable "$fallback"; then
 exec "$fallback" "$@"
fi
printf '%s\n' \
 'No usable Python with the native LambdaForge product/result APIs.' \
 'Check the configured cluster Python or explicitly repair its managed environment.' \
 'No dependency operation was executed.' >&2
exit 78
"""
        return (
            "sh",
            "-c",
            choose,
            "lambdaforge-evidence-reader",
            preferred or "-",
            profile.python,
            str(PurePosixPath(profile.storage.state_root) / "active-environment"),
            (
                "import encodings; "
                "from lambdaforge.products import ProductRegistry, ProductBundle; "
                "from lambdaforge.work import ResultStore"
                if require_framework
                else "-"
            ),
        )

    def transport(self, profile: ClusterProfile) -> Transport:
        """Build the configured transport."""
        descriptor = profile.to_dict()
        with self._transport_lock:
            cached = self._transports.get(profile.name)
            if cached is not None and cached[0] == descriptor:
                return cached[1]
            transport = self._build_transport(profile)
            self._transports[profile.name] = (descriptor, transport)
            return transport

    def _build_transport(self, profile: ClusterProfile) -> Transport:
        if profile.transport == "local":
            return LocalTransport()
        if profile.auth.mode == "password":
            return PasswordSshTransport(
                profile.host or "",
                user=profile.user,
                port=profile.port,
                timeout=profile.connection.connect_timeout,
                auth_timeout=profile.connection.auth_timeout,
                banner_timeout=profile.connection.banner_timeout,
                keepalive=profile.connection.keepalive,
                command_timeout=profile.connection.command_timeout,
                known_hosts=profile.known_hosts,
                password_provider=lambda: self.credentials.resolve(profile),
            )
        return SshTransport(
            profile.host or "",
            options=profile.ssh_options,
            user=profile.user,
            port=profile.port,
            connection=profile.connection,
        )

    def scheduler(self, profile: ClusterProfile, transport: Transport) -> Scheduler:
        """Build the configured scheduler over the selected transport."""
        if profile.scheduler == "local":
            return ProcessScheduler(transport, profile)
        return SlurmScheduler(transport, profile=cast(SlurmProfile, profile.slurm_profile))

    def environment_provider(self, profile: ClusterProfile) -> EnvironmentProvider:
        """Build the explicit existing/managed environment policy."""
        if profile.environment == "managed":
            return ManagedEnvironmentProvider()
        return ExistingEnvironmentProvider()
