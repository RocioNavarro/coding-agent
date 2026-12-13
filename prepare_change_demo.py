"""Prepara una calculadora descartable con Git, tests e índice RAG local."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile

import yaml

from rag.cli import index_manifest
from security.process_environment import local_process_env


REQUEST = "Corregí el bug de la calculadora en calculator.py y verificá sus tests."
COMMAND = "python -B -m pytest -q -p no:cacheprovider test_calculator.py"


def prepare_demo(parent: Path | None = None) -> Path:
    """Crea una raíz nueva. El índice de Git sirve de base para el diff sin commits."""
    base = Path(tempfile.mkdtemp(prefix="coding-agent-change-", dir=parent)).resolve()
    root = base / "calculator"
    root.mkdir()
    (root / "calculator.py").write_text(
        "def divide(a, b):\n    return a * b\n", encoding="utf-8"
    )
    (root / "test_calculator.py").write_text(
        "from calculator import divide\n\n\ndef test_divide():\n"
        "    assert divide(10, 2) == 5\n    assert divide(-9, 3) == -3\n",
        encoding="utf-8",
    )
    (root / "contract.md").write_text(
        "Calculadora en calculator.py. El bug de la calculadora afecta a divide. "
        "Los tests verifican que divide(a, b) devuelve a / b. Mantené la firma.",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=root, env=local_process_env(), check=True)
    subprocess.run(
        ["git", "add", "--", "calculator.py", "test_calculator.py", "contract.md"],
        cwd=root, env=local_process_env(), check=True,
    )
    sources = [{"name": "calculadora-contrato", "loader": "local",
                "source_type": "documentation", "path": "contract.md"}]
    manifest = base / "manifest.json"
    manifest.write_text(json.dumps({"sources": sources, "index_path": ".coding-agent/index.json"}),
                        encoding="utf-8")
    index_manifest(manifest, workspace=root)
    profile = {
        "name": "Calculadora",
        "additional_policies": {"protected_paths": ["test_calculator.py", "contract.md", ".coding-agent/**"]},
    }
    (base / "profile.yaml").write_text(yaml.safe_dump(profile), encoding="utf-8")
    config = {
        "profile": "profile.yaml",
        "workspace": {"path": root.name},
        "permissions": {"read": True, "write": True, "run_commands": True, "web_search": False},
        "commands": {"test": COMMAND},
        "rag": {"enabled": True, "index_path": ".coding-agent/index.json", "sources": sources},
        "memory": {"enabled": False},
        "web_search": {"enabled": False},
    }
    path = base / "agent.config.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(prepare_demo())
