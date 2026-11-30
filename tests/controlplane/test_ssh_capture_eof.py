"""Read completion, not status/ready flags, owns SSH payload integrity."""

from __future__ import annotations

import hashlib
import io
import threading
import time
from types import SimpleNamespace

import pytest

from lambdaforge.controlplane.PasswordSshTransport import PasswordSshTransport
from lambdaforge.controlplane.RemoteCommandInterrupted import RemoteCommandInterrupted
from lambdaforge.controlplane.RemoteCommandTimeout import RemoteCommandTimeout


class Channel:
    closed = True  # Can precede full consumption of the independent ChannelFile buffers.

    def __init__(self, status=0):
        self.status = status
        self.stop = threading.Event()

    def exit_status_ready(self):
        return True

    def recv_ready(self):
        return False  # A transient empty buffer is not EOF.

    def recv_stderr_ready(self):
        return False

    def recv_exit_status(self):
        return self.status

    def close(self):
        self.stop.set()


class DelayedFile:
    def __init__(self, payload, channel, barrier=None):
        self.source = io.BytesIO(payload)
        self.channel = channel
        self.first = True
        self.barrier = barrier

    def read(self, size):
        if self.first:
            self.first = False
            if self.barrier:
                self.barrier.wait(timeout=2)  # Both streams must be drained concurrently.
            time.sleep(0.03)  # status/closed were already observable before data arrived.
        return self.source.read(size)


def fixture_transport(out, err, *, status=0, limit=64 * 1024**2, barrier=None):
    channel = Channel(status)
    streams = (None, DelayedFile(out, channel, barrier), DelayedFile(err, channel, barrier))
    calls = []

    class Client:
        def exec_command(self, command, **kwargs):
            calls.append(command)
            return streams

    transport = PasswordSshTransport(
        "fixture.invalid", password_provider=lambda: "unused", capture_limit_bytes=limit
    )
    transport._client = Client()
    return transport, calls, channel


@pytest.mark.parametrize("size", [6_163_970, 16 * 1024**2])
def test_complete_large_stdout_and_stderr_hashes_despite_early_exit_closed_and_delayed_reads(size):
    stdout = ("αz" * (size // 3 + 1)).encode()[: size - 1] + b"!"
    # Use a precisely valid UTF-8 length, with multibyte characters crossing read boundaries.
    stdout = stdout.decode("utf-8", errors="ignore").encode()
    stderr = b"e" * (size - 3) + "ñ".encode() + b"\n"
    transport, calls, channel = fixture_transport(stdout, stderr, barrier=threading.Barrier(2))
    result = transport.run(("fixture",), timeout=5)
    assert result.returncode == 0
    assert result.stdout.encode() == stdout and result.stderr.encode() == stderr
    assert hashlib.sha256(result.stdout.encode()).digest() == hashlib.sha256(stdout).digest()
    assert hashlib.sha256(result.stderr.encode()).digest() == hashlib.sha256(stderr).digest()
    assert len(calls) == 1


def test_exact_reported_synthetic_json_payload():
    import json

    expected = (json.dumps({"data": "x" * 6_163_970}) + "\n").encode()
    assert len(expected) == 6_163_983
    transport, calls, _ = fixture_transport(expected, b"")
    result = transport.run(("fixture",), timeout=5)
    assert result.stdout.encode() == expected
    assert len(json.loads(result.stdout)["data"]) == 6_163_970


def test_capture_limit_is_explicit_partial_failure_never_success_or_replay():
    transport, calls, _ = fixture_transport(b"x" * 100_000, b"", limit=32768)
    with pytest.raises(RemoteCommandInterrupted, match="capture limit exceeded") as failure:
        transport.run(("side-effectful-not-replayed",), timeout=5)
    assert len(failure.value.stdout.encode()) == 32768
    assert failure.value.returncode is None and "partial output" in str(failure.value)
    assert len(calls) == 1


def test_status_without_eof_cannot_complete_and_deadline_keeps_partial_evidence():
    transport, calls, channel = fixture_transport(b"", b"")

    class Incomplete:
        def __init__(self):
            self.channel = channel
            self.read_once = False

        def read(self, size):
            if not self.read_once:
                self.read_once = True
                return b"partial"
            channel.stop.wait(3)
            return b""

    transport._client.exec_command = lambda *a, **k: (None, Incomplete(), DelayedFile(b"", channel))
    with pytest.raises(RemoteCommandTimeout) as failure:
        transport.run(("fixture",), timeout=0.15)
    assert failure.value.stdout == "partial"


def test_missing_status_after_both_eofs_is_not_success():
    transport, calls, _ = fixture_transport(b"out", b"warning", status=-1)
    with pytest.raises(RemoteCommandInterrupted, match="no exit status") as failure:
        transport.run(("fixture",), timeout=5)
    assert failure.value.stdout == "out" and failure.value.stderr == "warning"
    assert len(calls) == 1


def test_disconnect_with_zero_status_cannot_certify_complete_streams():
    transport, calls, channel = fixture_transport(b"partial", b"warning")
    channel.get_transport = lambda: SimpleNamespace(is_active=lambda: False)
    with pytest.raises(RemoteCommandInterrupted, match="disconnected"):
        transport.run(("fixture",), timeout=5)
    assert len(calls) == 1
