from __future__ import annotations

import re
import socket
import threading
from dataclasses import dataclass, field


@dataclass
class CallbackRecord:
    address: tuple[str, int]
    payload: bytes


@dataclass
class CallbackListener:
    host: str = "127.0.0.1"
    port: int = 0
    timeout: float = 2.0
    records: list[CallbackRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind((self.host, self.port))
        self.host, self.port = self._server.getsockname()
        self._server.listen(5)
        self._server.settimeout(self.timeout)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _looks_like_shell_prompt(message: str) -> bool:
        shell_patterns = (
            r"sh-\d+\.\d+\$",
            r"bash-\d+\.\d+\$",
            r"\$\s*$",
            r"#\s*$",
            r">\s*$",
            r"%\s*$",
        )
        stripped = message.strip()
        return any(re.search(pattern, stripped) for pattern in shell_patterns)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, address = self._server.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            with conn:
                try:
                    conn.settimeout(self.timeout)
                except OSError:
                    pass
                while not self._stop.is_set():
                    try:
                        payload = conn.recv(4096)
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    if not payload:
                        break
                    self.records.append(CallbackRecord(address=address, payload=payload))
                    try:
                        message = payload.decode("utf-8", errors="replace")
                    except Exception:
                        message = ""
                    if self._looks_like_shell_prompt(message):
                        try:
                            conn.sendall(b"exit\n")
                        except OSError:
                            pass
                        break

    def stop(self) -> None:
        self._stop.set()
        try:
            self._server.close()
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    def __enter__(self) -> "CallbackListener":
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.stop()
