"""Contrasta hechos observados con requisitos y ejemplos sin ejecutar código del proyecto."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import operator
from pathlib import Path
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.research_ports import EvidenceFragment


@dataclass(frozen=True)
class Criterion:
    path: str
    component: str
    arguments: tuple[object, ...] = field(repr=False)
    expected: object = field(repr=False)


def criteria(tree: ast.Module, names: dict[str, str], path: str) -> list[Criterion]:
    """Sólo aserciones de igualdad con llamada importada y ejemplos literales."""
    examples = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert) or not isinstance(node.test, ast.Compare):
            continue
        test = node.test
        call = test.left
        if (len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq)
                or not isinstance(call, ast.Call) or call.keywords
                or not isinstance(call.func, ast.Name) or call.func.id not in names):
            continue
        try:
            args = tuple(ast.literal_eval(arg) for arg in call.args)
            expected = ast.literal_eval(test.comparators[0])
        except (ValueError, TypeError, RecursionError):
            continue
        examples.append(Criterion(path, names[call.func.id], args, expected))
    return examples


@dataclass(frozen=True)
class Requirement:
    reference: str
    document: str
    parameters: tuple[str, ...]
    expression: str = field(repr=False)


def requirements(component: str, fragment: EvidenceFragment) -> list[Requirement]:
    """Reconoce cláusulas de retorno explícitas, sin interpretar resúmenes del modelo."""
    pattern = (
        rf"(?<!\w){re.escape(component)}(?:\s*\(([^()\n]*)\))?[` ]*"
        r"(?:(?:debe|deberá|must|should)\s+)?(?:devuelve|devolver|retorna|retornar|returns?|=>)\s+"
        r"(.+?)(?=[;\n]|\.(?:\s|$)|$)"
    )
    location = (fragment.metadata or {}).get("path_or_url")
    document = Path(location).name if isinstance(location, str) and "://" not in location else ""
    return [
        Requirement(fragment.reference, document,
                    tuple(arg.strip() for arg in args.split(",") if arg.strip()),
                    expression.strip(" `"))
        for args, expression in re.findall(pattern, fragment.content, re.IGNORECASE)
    ]


def _literal_result(node: ast.expr, values: dict[str, object]) -> object:
    """Subconjunto acotado de expresiones puras. Nunca evalúa llamadas ni atributos."""
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.BinOp):
        operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                      ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
        left, right = (_literal_result(child, values) for child in (node.left, node.right))
        if not all(type(x) in (int, float) and abs(x) < 1e15 for x in (left, right)):
            raise ValueError
        return operations[type(node.op)](left, right)
    return ast.literal_eval(node)


def _normalize(text: str) -> str:
    try:
        return ast.unparse(ast.parse(text, mode="eval").body)
    except (SyntaxError, ValueError, RecursionError):
        return text.strip()


@dataclass(frozen=True)
class BehaviorEvidence:
    path: str
    observed: str = field(repr=False)
    proposed: str = field(repr=False)
    requirements: tuple[Requirement, ...]
    examples: tuple[Criterion, ...]

    def conflicts(self) -> tuple[str, ...]:
        """Conserva los desacuerdos entre criterios aplicables sin adjudicar prioridad."""
        if not self.requirements:
            return ()
        first = self.requirements[0]
        if len({_normalize(item.expression) for item in self.requirements}) > 1:
            return ("Requisitos incompatibles o equivalencia no verificada: " +
                    ", ".join(dict.fromkeys(item.reference for item in self.requirements)),)
        for example in self.examples:
            try:
                values = dict(zip(first.parameters, example.arguments, strict=True))
                expr = ast.parse(first.expression, mode="eval").body
                expected = _literal_result(expr, values)
            except (ArithmeticError, KeyError, SyntaxError, ValueError, TypeError, RecursionError):
                return (f"No se pudo conciliar {first.reference} con {example.path}.",)
            if expected != example.expected:
                return (f"El criterio de {example.path} difiere de {first.reference}.",)
        return ()

    def explains(self, report: str, request: str) -> bool:
        """Sólo resuelve el aviso concreto si se pueden cotejar ambas afirmaciones."""
        if not self.requirements or not self.observed or not self.proposed:
            return False
        if not re.search(r"\b(correg\w*|corrig\w*|repar\w*|arregl\w*|fix\w*)\b", request, re.I):
            return False
        if not _mentions(request, self.path) or re.search(
            r"\b(?:no|sin|don't|not)\s+(?:correg|corrig|repar|arregl|fix)", request, re.I
        ):
            return False
        expected = _normalize(self.requirements[0].expression)
        if _normalize(self.observed) == expected or _normalize(self.proposed) != expected:
            return False
        parts = re.split(r"\b(?:contradic\w*|conflict\w*)\b", report, flags=re.I)
        if len(parts) != 2:
            return False
        code, norm = parts
        return (_mentions(code, self.path) and _mentions(code, self.observed)
                and any((_mentions(norm, item.document) or _mentions(norm, item.reference))
                        and _mentions(norm, item.expression) for item in self.requirements))


def _mentions(text: str, value: str) -> bool:
    """Evita confundir, por ejemplo, dos documentos con sufijos comunes."""
    return bool(value and re.search(r"(?<![\w/-])" + re.escape(value) + r"(?![\w/-])", text))


def return_expression(line: str) -> str:
    match = re.search(r"\breturn\s+([^;\n]+)", line)
    return match.group(1).strip() if match else ""
