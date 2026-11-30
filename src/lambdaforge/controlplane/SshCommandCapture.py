"""Capture both SSH streams to their read EOF, never to a transient ready/exit flag."""

from __future__ import annotations

import time
from queue import Empty, Full, Queue
from threading import Event, Thread
from typing import Any

from lambdaforge.controlplane.CommandResult import CommandResult
from lambdaforge.controlplane.RemoteCommandInterrupted import RemoteCommandInterrupted
from lambdaforge.controlplane.RemoteCommandTimeout import RemoteCommandTimeout
from lambdaforge.controlplane.SecretRedactor import SecretRedactor


def capture_ssh_command(
    stdout: Any,
    stderr: Any,
    *,
    operation: str,
    timeout: float | None,
    capture_limit_bytes: int,
) -> CommandResult:
    """Read ChannelFiles concurrently; unknown completion is never automatically replayed.

    exit_status_ready() can precede stream EOF: only read()==b'' completes a stream.
    Bounded queue/combined capture keep memory explicit. Closing the channel on abort does
    not assert that the remote command was killed or authorize another invocation.
    """
    channel = stdout.channel
    messages: Queue[tuple[int, bytes | BaseException | None]] = Queue(maxsize=8)
    stopped = Event()
    chunks = [bytearray(), bytearray()]
    total = 0
    complete: set[int] = set()
    started = time.monotonic()

    def send(index: int, value: bytes | BaseException | None) -> None:
        while not stopped.is_set():
            try:
                messages.put((index, value), timeout=0.05)
                return
            except Full:
                continue

    def read(index: int, stream: Any) -> None:
        try:
            while not stopped.is_set():
                value = stream.read(65536)
                if not isinstance(value, bytes):
                    raise TypeError("SSH command capture requires binary channel files")
                if not value:
                    send(index, None)
                    return
                send(index, value)
        except BaseException as error:
            send(index, error)

    readers = [
        Thread(target=read, args=(index, stream), daemon=True, name=f"ssh-capture-{index}")
        for index, stream in enumerate((stdout, stderr))
    ]

    def interrupted(reason: str) -> RemoteCommandInterrupted:
        return RemoteCommandInterrupted(
            reason + f"; captured stdout_bytes={len(chunks[0])}, stderr_bytes={len(chunks[1])}; "
            f"stream_eof={sorted(complete)}; partial output only",
            stdout=bytes(chunks[0]).decode("utf-8", errors="replace"),
            stderr=bytes(chunks[1]).decode("utf-8", errors="replace"),
        )

    def check_deadline() -> None:
        if timeout is not None and time.monotonic() - started >= timeout:
            error = RemoteCommandTimeout(operation, timeout)
            error.stdout = SecretRedactor.redact(bytes(chunks[0]).decode("utf-8", errors="replace"))
            error.stderr = SecretRedactor.redact(bytes(chunks[1]).decode("utf-8", errors="replace"))
            raise error

    try:
        for reader in readers:
            reader.start()
        while len(complete) < 2:
            check_deadline()
            try:
                index, value = messages.get(timeout=0.05)
            except Empty:
                session = channel.get_transport() if hasattr(channel, "get_transport") else None
                if session is not None and not session.is_active():
                    raise interrupted(
                        "SSH disconnected before complete stream observation"
                    ) from None
                continue
            if value is None:
                complete.add(index)
            elif isinstance(value, BaseException):
                if isinstance(value, TimeoutError):
                    error = RemoteCommandTimeout(operation, timeout or 0)
                    error.stdout = SecretRedactor.redact(
                        bytes(chunks[0]).decode("utf-8", errors="replace")
                    )
                    error.stderr = SecretRedactor.redact(
                        bytes(chunks[1]).decode("utf-8", errors="replace")
                    )
                    raise error from value
                raise interrupted(f"SSH stream read failed: {SecretRedactor.redact(value)}")
            else:
                keep = max(0, capture_limit_bytes - total)
                chunks[index].extend(value[:keep])
                total += len(value)
                if total > capture_limit_bytes:
                    raise interrupted(f"SSH capture limit exceeded ({capture_limit_bytes} bytes)")
        # Disconnection may synthesize read EOF. Do not present this as full success.
        if hasattr(channel, "get_transport"):
            session = channel.get_transport()
            if session is None or not session.is_active():
                raise interrupted("SSH disconnected; full remote completion cannot be attested")
        if hasattr(channel, "exit_status_ready"):
            while not channel.exit_status_ready():
                check_deadline()
                if hasattr(channel, "get_transport"):
                    session = channel.get_transport()
                    if session is None or not session.is_active():
                        raise interrupted("SSH disconnected while awaiting exit status")
                if channel.closed:
                    raise interrupted("SSH closed without an exit status")
                time.sleep(0.01)
        status = channel.recv_exit_status()
        if status == -1:
            raise interrupted("SSH supplied no exit status")
        return CommandResult(
            status,
            bytes(chunks[0]).decode("utf-8", errors="replace"),
            bytes(chunks[1]).decode("utf-8", errors="replace"),
        )
    finally:
        stopped.set()
        if hasattr(channel, "close"):
            channel.close()
        for reader in readers:
            if reader.ident is not None:
                reader.join(timeout=1)
