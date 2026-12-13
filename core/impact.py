"""Evidencia estática de alcance. No ejecuta ni importa código del proyecto."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Iterator, Sequence

from core.behavior import BehaviorEvidence, Criterion, criteria


@dataclass(frozen=True)
class ImpactScope:
    path: str
    digest: str
    component: str
    first_line: int
    last_line: int
    signature: str | None
    tests: tuple[str, ...]
    consumers: tuple[str, ...]
    kind: str
    candidate_tests: tuple[str, ...]
    criteria: tuple[Criterion, ...] = ()

    def preserves_boundary(self, before: str, after: str) -> bool:
        """Conserva la interfaz y evita extender un cambio local a otro componente."""
        if self.kind == "literal":
            return bool(after.strip()) and len(after.splitlines()) == 1
        if self.kind == "file":
            return True
        try:
            old, new = ast.parse(before), ast.parse(after)
            if len(old.body) != len(new.body):
                return False
            for left, right in zip(old.body, new.body):
                if ast.dump(left) == ast.dump(right):
                    continue
                if type(left) is not type(right):
                    return False
                if isinstance(left, ast.Assign):
                    if not isinstance(right.value, ast.Constant):
                        return False
                    left.value = right.value
                elif isinstance(left, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    left.body = right.body
                else:
                    return False
                if ast.dump(left) != ast.dump(right):
                    return False
            return True
        except (SyntaxError, ValueError, RecursionError):
            return False

    def describe(self) -> str:
        return (f"{self.path}:{self.first_line}-{self.last_line} {self.component}; "
                f"tests={self.tests}; candidatos sin confirmar={self.candidate_tests}; "
                f"consumidores={self.consumers}; "
                "inspección estática parcial, no descarta usos dinámicos ni efectos secundarios")


@dataclass(frozen=True)
class VerifiedImpact:
    """La petición expresa una intención. El fragmento y las referencias tienen origen verificable."""

    scope: ImpactScope
    first_line: int
    last_line: int
    current_fragment: str = field(repr=False)
    requested_behavior: str = field(repr=False)
    technical_references: tuple[str, ...]
    behavior: BehaviorEvidence | None = None

    def describe(self) -> str:
        return (f"{self.scope.describe()}; líneas propuestas={self.first_line}-{self.last_line}; "
                f"fuentes técnicas relacionadas={self.technical_references}")


def _python_scopes(text: str) -> Iterator[tuple[str, int, int, str | None, str]]:
    tree = ast.parse(text)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield (node.name, node.body[0].lineno, node.end_lineno,
                   f"{node.name}({ast.unparse(node.args)})", "function")
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant)):
            yield node.targets[0].id, node.lineno, node.end_lineno, None, "constant"


def _used_symbols(text: str, module: str, path: str, examples: list[Criterion]) -> set[str]:
    """Sólo atribuye referencias directas a un símbolo importado desde el módulo."""
    tree = ast.parse(text)
    names = {
        (alias.asname or alias.name): alias.name
        for node in tree.body if isinstance(node, ast.ImportFrom)
        and not node.level and node.module == module
        for alias in node.names
    }
    examples.extend(criteria(tree, names, path))
    return {names[node.id] for node in ast.walk(tree) if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load) and node.id in names}


def inspect_scopes(path: str, contents: dict[str, bytes], tests: Sequence[str]) -> list[ImpactScope]:
    """Separa referencias comprobadas de meras similitudes entre nombres de archivos."""
    raw = contents[path]
    digest = sha256(raw).hexdigest()
    text = raw.decode("utf-8")
    if not text.strip():
        return []
    suffix = Path(path).suffix
    if suffix == ".py":
        scopes = list(_python_scopes(text))
    else:
        # Alcance de archivo para otros lenguajes. Exige corroboración externa.
        kind = "literal" if suffix == ".txt" and len(text.splitlines()) == 1 else "file"
        scopes = [(path, 1, len(text.splitlines()), None, kind)]
    uses = {}
    examples: list[Criterion] = []
    for other, content in contents.items():
        if other == path or suffix != ".py" or not other.endswith(".py"):
            continue
        try:
            uses[other] = _used_symbols(content.decode("utf-8"), path[:-3].replace("/", "."),
                                        other, examples if other in tests else [])
        except (SyntaxError, ValueError, RecursionError):
            continue
    result = []
    for name, start, end, signature, kind in scopes[:100]:
        refs = [other for other, symbols in uses.items() if name in symbols]
        result.append(ImpactScope(
            path, digest, name, start, end, signature,
            tuple(ref for ref in refs if ref in tests),
            tuple(ref for ref in refs if ref not in tests), kind,
            tuple(t for t in tests if t not in refs and Path(path).stem in Path(t).stem)[:12],
            tuple(item for item in examples if item.component == name),
        ))
    return result
