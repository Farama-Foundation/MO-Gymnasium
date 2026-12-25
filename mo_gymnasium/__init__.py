"""Exports everything that is relevant in the repo."""

# Envs
import mo_gymnasium.envs
from mo_gymnasium import wrappers

# Utils
from mo_gymnasium.utils import make


__version__ = "1.3.3"

try:
    import sys as _sys

    from farama_notifications import notifications as _notifications

    _notice = _notifications.get("mo_gymnasium", {}).get(__version__)
    if _notice:
        print(_notice, file=_sys.stderr)
except Exception:  # nosec
    # Notifications must never prevent the package from importing.
    pass
