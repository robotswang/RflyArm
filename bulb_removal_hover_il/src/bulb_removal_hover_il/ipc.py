"""Compatibility exports for the shared trusted-local frame protocol."""

from pathlib import Path
import socket

from learning.il_common.ipc import (
    DEFAULT_MAX_MESSAGE_BYTES,
    ProtocolError,
    bind_unix,
    connect_unix as _connect_unix,
    recv_message,
    send_message,
)


def connect_unix(socket_path: str | Path, *, timeout_s: float = 120.0) -> socket.socket:
    """Allow the hover writer its original two-minute startup window."""
    return _connect_unix(socket_path, timeout_s=timeout_s)


__all__ = [
    "DEFAULT_MAX_MESSAGE_BYTES",
    "ProtocolError",
    "bind_unix",
    "connect_unix",
    "recv_message",
    "send_message",
]
