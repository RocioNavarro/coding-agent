"""Entorno mínimo para procesos de validación e inspección del TP2."""

import os


def local_process_env() -> dict[str, str]:
    """Evita propagar credenciales, opciones de pytest y redirecciones de Git."""
    names = (
        "PATH", "VIRTUAL_ENV", "LANG", "LC_ALL", "LC_CTYPE", "SYSTEMROOT",
        "WINDIR", "PATHEXT", "COMSPEC", "TMP", "TEMP", "TMPDIR",
    )
    return {name: os.environ[name] for name in names if name in os.environ}
