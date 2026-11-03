"""Calculations done in Python, not by the LLM.

1. A cheap regex decides whether the question needs arithmetic.
2. The LLM only *extracts* operands (value, unit, source id, quote) and writes an expression.
3. We check every operand really appears in the source it cites (numerical traceability).
4. A restricted AST evaluator computes the result. No eval(), no arbitrary code.
The verified result is handed to the answer prompt, which must use it as-is.
"""
from __future__ import annotations

import ast
import logging
import operator
import re
from dataclasses import asdict, dataclass, field

from services.llm import LLM, LLMError, parse_json
from services.numbers import fmt, number_in_text

log = logging.getLogger(__name__)

CALC_RE = re.compile(
    r"\b(total|sum|add(ed)? up|combined|difference|differ|more than|less than|increase|decrease|growth|grew|"
    r"percent|percentage|average|mean|ratio|times|multipl|divid|calculate|compute|how much (would|will|does|do|is|can)|"
    r"how many (days|hours|weeks)|per (year|month|annum)|variance|change (from|between)|compare|exceed|"
    r"reimburse(ment|d)? for|altogether|in total|overall)\b|%", re.I)

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"min": min, "max": max, "abs": abs, "round": round, "sum": lambda *a: sum(a)}


def needs_calculation(question: str) -> bool:
    return bool(CALC_RE.search(question))


def safe_eval(expr: str, variables: dict[str, float]) -> float:
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in variables:
                raise ValueError(f"unknown variable {node.id}")
            return variables[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow) and abs(ev(node.right)) > 10:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"unsupported expression element {type(node).__name__}")
    return float(ev(ast.parse(expr.replace("×", "*").replace("÷", "/").replace("−", "-"), mode="eval")))


@dataclass
class Operand:
    name: str
    value: float
    unit: str = ""
    source: str = ""
    quote: str = ""
    verified: bool = False


@dataclass
class Calculation:
    expression: str
    display: str
    result: float
    unit: str
    description: str
    operands: list[Operand] = field(default_factory=list)

    @property
    def all_verified(self) -> bool:
        return all(o.verified for o in self.operands)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(all_verified=self.all_verified, result_display=fmt(self.result))
        return d

    def prompt_block(self) -> str:
        ops = "; ".join(f"{o.name} = {fmt(o.value)} {o.unit} [{o.source}]" for o in self.operands)
        flag = "all operands verified in sources" if self.all_verified else \
            "WARNING: some operands were not found in their cited source"
        return (f"VERIFIED CALCULATION (computed in Python, {flag}):\n{self.description}\n"
                f"Operands: {ops}\nFormula: {self.display} = {fmt(self.result)} {self.unit}\n"
                "Use this result exactly; show the formula and cite the operand sources.")


EXTRACT_PROMPT = """You extract numbers for a calculation. Do NOT compute the answer yourself.
Question: {question}

Sources:
{sources}

Return JSON only:
{{"needed": true or false,
  "operands": [{{"name": "short_snake_case", "value": number, "unit": "unit", "source": "S1", "quote": "exact words from the source containing the number"}}],
  "expression": "arithmetic using the operand names, e.g. (q4_2024 - q4_2023) / q4_2023 * 100",
  "result_unit": "unit of the result",
  "description": "one sentence: what is being calculated"}}
Use only numbers that appear in the sources. If the sources lack a needed number, set "needed": false."""


def plan_and_compute(question: str, sources_text: str, source_texts: dict[str, str], llm: LLM) -> Calculation | None:
    try:
        raw = llm.complete([{"role": "user", "content": EXTRACT_PROMPT.format(question=question, sources=sources_text)}],
                           json_mode=True, max_tokens=500)
        plan = parse_json(raw)
    except (LLMError, ValueError) as e:
        log.warning("Calculation planning failed: %s", e)
        return None
    if not plan.get("needed") or not plan.get("operands") or not plan.get("expression"):
        return None
    operands, variables = [], {}
    for o in plan["operands"]:
        try:
            name = re.sub(r"\W", "_", str(o["name"])).strip("_") or f"x{len(operands)}"
            value = float(str(o["value"]).replace(",", "").replace("$", "").replace("%", ""))
        except (KeyError, ValueError):
            continue
        src = str(o.get("source", "")).strip("[] ")
        verified = src in source_texts and number_in_text(value, source_texts[src])
        operands.append(Operand(name, value, str(o.get("unit", "")), src, str(o.get("quote", ""))[:200], verified))
        variables[name] = value
    expr = str(plan["expression"])
    for o in plan["operands"]:  # tolerate names the model wrote with spaces
        expr = expr.replace(str(o.get("name", "")), re.sub(r"\W", "_", str(o.get("name", ""))).strip("_"))
    try:
        result = safe_eval(expr, variables)
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError) as e:
        log.warning("Could not evaluate %r: %s", expr, e)
        return None
    display = expr
    for name, v in sorted(variables.items(), key=lambda kv: -len(kv[0])):
        display = re.sub(rf"\b{re.escape(name)}\b", fmt(v), display)
    return Calculation(expr, display.replace("*", "×"), result, str(plan.get("result_unit", "")),
                       str(plan.get("description", "")), operands)
