"""Compatibility exports for the shared trusted-local frame protocol."""

from learning.il_common.ipc import (
    DEFAULT_MAX_MESSAGE_BYTES,
    ProtocolError,
    bind_unix,
    connect_unix,
    recv_message,
    send_message,
)

__all__ = [
    "DEFAULT_MAX_MESSAGE_BYTES",
    "ProtocolError",
    "bind_unix",
    "connect_unix",
    "recv_message",
    "send_message",
]
