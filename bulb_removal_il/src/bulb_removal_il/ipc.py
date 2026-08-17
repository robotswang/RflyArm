"""Small trusted-local Unix-socket protocol for large NumPy frame messages."""

from __future__ import annotations

import os
import pickle
import socket
import stat
import struct
from pathlib import Path
from typing import Any

_HEADER = struct.Struct("!Q")
DEFAULT_MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class ProtocolError(RuntimeError):
    """Raised for malformed, truncated, or rejected local protocol messages."""


def _recv_exact(connection: socket.socket, count: int) -> bytes:
    chunks: list[bytes] = []
    remaining = count
    while remaining:
        chunk = connection.recv(remaining)
        if not chunk:
            raise EOFError("socket closed while receiving a message")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def send_message(
    connection: socket.socket, payload: Any, *, max_bytes: int = DEFAULT_MAX_MESSAGE_BYTES
) -> None:
    encoded = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    if len(encoded) > max_bytes:
        raise ProtocolError(f"message is {len(encoded)} bytes; limit is {max_bytes} bytes")
    connection.sendall(_HEADER.pack(len(encoded)) + encoded)


def recv_message(connection: socket.socket, *, max_bytes: int = DEFAULT_MAX_MESSAGE_BYTES) -> Any:
    (size,) = _HEADER.unpack(_recv_exact(connection, _HEADER.size))
    if size > max_bytes:
        raise ProtocolError(f"peer announced {size} bytes; limit is {max_bytes} bytes")
    try:
        return pickle.loads(_recv_exact(connection, size))
    except (pickle.PickleError, EOFError) as error:
        raise ProtocolError(f"invalid payload: {error}") from error


def connect_unix(socket_path: str | Path, *, timeout_s: float = 30.0) -> socket.socket:
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(timeout_s)
    connection.connect(str(socket_path))
    return connection


def bind_unix(socket_path: str | Path, *, backlog: int = 1) -> socket.socket:
    """Bind a Unix socket, removing a stale path but never an active listener."""

    path = Path(socket_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        mode = path.lstat().st_mode
        if not stat.S_ISSOCK(mode):
            raise FileExistsError(f"refusing to replace non-socket path: {path}")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.settimeout(0.2)
            probe.connect(str(path))
        except (ConnectionRefusedError, FileNotFoundError):
            # No process owns the endpoint any longer.
            path.unlink()
        except OSError as error:
            raise OSError(f"cannot determine whether socket is active: {path}: {error}") from error
        else:
            raise FileExistsError(f"an active Unix socket already owns this endpoint: {path}")
        finally:
            probe.close()
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    os.chmod(path, 0o600)
    listener.listen(backlog)
    return listener
