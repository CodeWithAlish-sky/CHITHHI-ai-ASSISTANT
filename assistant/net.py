"""Online / offline switch used by every part of the app."""
import socket
import time
from contextvars import ContextVar

FORCE_OFFLINE: ContextVar[bool] = ContextVar("force_offline", default=False)
_last = [-100.0, True]  # (time of last check, result)


def internet_up() -> bool:
    """Quick check, remembered for 30 seconds."""
    if time.monotonic() - _last[0] > 30:
        try:
            socket.create_connection(("generativelanguage.googleapis.com", 443), timeout=2).close()
            _last[1] = True
        except OSError:
            _last[1] = False
        _last[0] = time.monotonic()
    return _last[1]


def offline() -> bool:
    return FORCE_OFFLINE.get()
