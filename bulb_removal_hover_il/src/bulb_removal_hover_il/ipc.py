"""Small trusted-local Unix-socket protocol used by the hover collector."""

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
    pass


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


def send_message(connection: socket.socket, payload: Any) -> None:
    encoded = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    if len(encoded) > DEFAULT_MAX_MESSAGE_BYTES:
        raise ProtocolError(f"message is too large: {len(encoded)} bytes")
    connection.sendall(_HEADER.pack(len(encoded)) + encoded)


def recv_message(connection: socket.socket) -> Any:
    (size,) = _HEADER.unpack(_recv_exact(connection, _HEADER.size))
    if size > DEFAULT_MAX_MESSAGE_BYTES:
        raise ProtocolError(f"peer announced an oversized message: {size} bytes")
    try:
        return pickle.loads(_recv_exact(connection, size))
    except (pickle.PickleError, EOFError) as error:
        raise ProtocolError(f"invalid payload: {error}") from error


def connect_unix(socket_path: str | Path, *, timeout_s: float = 120.0) -> socket.socket:
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    connection.settimeout(timeout_s)
    connection.connect(str(socket_path))
    return connection


def bind_unix(socket_path: str | Path, backlog: int = 1) -> socket.socket:
    path = Path(socket_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        if not stat.S_ISSOCK(path.lstat().st_mode):
            raise FileExistsError(f"refusing to replace non-socket path: {path}")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.settimeout(0.2)
            probe.connect(str(path))
        except (ConnectionRefusedError, FileNotFoundError):
            path.unlink()
        except OSError as error:
            raise OSError(f"active socket owns endpoint {path}") from error
        else:
            raise FileExistsError(f"active socket owns endpoint {path}")
        finally:
            probe.close()
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(str(path))
    os.chmod(path, 0o600)
    listener.listen(backlog)
    return listener
