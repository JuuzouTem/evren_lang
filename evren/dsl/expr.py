"""
EVRENLANG v2.0 — GUVENLI VEKTORIZE MATEMATIKSEL IFADE DERLEYICISI (AST Tabanli).

Kullanicinin .evren dosyasina yazdigi her turlu fiziksel formulu (or. '-g4 / (r^2 + r_p^2)'
veya '-G_CODATA * mass^2 * phi_poisson') eval() kullanmadan guvenli bicimde NumPy dizileri
uzerinde C hizinda calisan bir fonksiyona derler.
"""

from __future__ import annotations
import ast
import math
from typing import Any, Callable
import numpy as np


def _safe_exp(x):
    return np.exp(np.clip(x, -700.0, 700.0))


def _safe_expm1(x):
    return np.where(x > 700.0, 1e300, np.expm1(np.clip(x, -700.0, 700.0)))


def _safe_coth(x):
    ax = np.abs(x)
    return np.where(ax > 300.0, np.sign(x), 1.0 / np.tanh(np.where(ax < 1e-15, 1e-15, np.clip(x, -300.0, 300.0))))


SAFE_FUNCS: dict[str, Callable] = {
    "exp": _safe_exp,
    "expm1": _safe_expm1,
    "log": lambda x: np.log(np.maximum(x, 1e-300)),
    "log10": lambda x: np.log10(np.maximum(x, 1e-300)),
    "sqrt": lambda x: np.sqrt(np.maximum(x, 0.0)),
    "abs": np.abs,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sinh": lambda x: np.sinh(np.clip(x, -700.0, 700.0)),
    "cosh": lambda x: np.cosh(np.clip(x, -700.0, 700.0)),
    "tanh": np.tanh,
    "coth": _safe_coth,
    "where": np.where,
    "clip": np.clip,
    "min": np.minimum,
    "max": np.maximum,
}

_BIN_OPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a ** b,
    ast.Mod: lambda a, b: a % b,
}

_UNARY_OPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


class ExpressionError(ValueError):
    pass


def _eval_node(node: ast.AST, env: dict[str, Any]):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return math.pi
        if node.id in env:
            return env[node.id]
        raise ExpressionError(f"Tanimsiz degisken: '{node.id}'. Mevcut degiskenler: {sorted(env)}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand, env))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id
        if fname not in SAFE_FUNCS:
            raise ExpressionError(f"Izin verilmeyen fonksiyon: '{fname}'. Desteklenenler: {sorted(SAFE_FUNCS)}")
        args = [_eval_node(a, env) for a in node.args]
        return SAFE_FUNCS[fname](*args)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
        lval = _eval_node(node.left, env)
        rval = _eval_node(node.comparators[0], env)
        op = node.ops[0]
        if isinstance(op, ast.Lt): return lval < rval
        if isinstance(op, ast.LtE): return lval <= rval
        if isinstance(op, ast.Gt): return lval > rval
        if isinstance(op, ast.GtE): return lval >= rval
    raise ExpressionError(f"Desteklenmeyen ifade yapisi: {ast.dump(node)}")


def compile_math_expr(expr_text: str, base_env: dict[str, float] | None = None) -> Callable[..., Any]:
    """Matematik ifadesini (^ -> ** destekli) guvenli vektorel Python fonksiyonuna derler."""
    py_expr = expr_text.strip().replace("^", "**")
    try:
        tree = ast.parse(py_expr, mode="eval")
    except SyntaxError as exc:
        raise ExpressionError(f"Matematik ifadesi sozdizimi hatasi ('{expr_text}'): {exc}") from exc

    static_env = dict(base_env or {})

    def _fn(**runtime_vars):
        env = dict(static_env)
        env.update(runtime_vars)
        return _eval_node(tree, env)

    _fn.source = expr_text.strip()
    _fn.names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    return _fn