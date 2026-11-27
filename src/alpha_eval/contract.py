"""Strategy module contract, static AST sandbox, and canonical AST fingerprinting.

Enforces three safeguards before any LLM-generated strategy executes:
1. Static AST allowlist: permits only pure numerical imports (`numpy`, `pandas`, `math`),
   forbids I/O, dynamic execution, dunder reflection, and hardcoded calendar-year checks.
2. Restricted execution namespace and strict contract validation (`NAME`, `THESIS`,
   `FAILS_WHEN`, `GRID`, `signal`, optional `valid`).
3. Dual AST fingerprinting: exact logic hash and alpha-normalized canonical hash that
   detects structural duplicates even when an LLM renames local variables or grid keys.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ALLOWED_IMPORTS = frozenset({"numpy", "pandas", "math", "__future__", "typing"})
FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "input",
        "breakpoint",
        "dir",
        "help",
        "memoryview",
    }
)
META_FIELDS = frozenset({"NAME", "THESIS", "FAILS_WHEN"})
MAX_GRID_DIMS = 3
MAX_GRID_POINTS = 128

_SAFE_BUILTIN_NAMES = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "float",
    "int",
    "isinstance",
    "issubclass",
    "len",
    "list",
    "max",
    "min",
    "range",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "Exception",
    "ValueError",
    "TypeError",
    "RuntimeError",
    "KeyError",
    "IndexError",
    "ZeroDivisionError",
)


class ContractError(ValueError):
    """Raised when generated strategy code violates syntax, sandbox, or schema rules."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class StrategySpec:
    """Validated, sandbox-loaded strategy ready for causality and gate evaluation."""

    name: str
    thesis: str
    fails_when: str
    grid: dict[str, list[Any]]
    signal_fn: Callable[..., Any]
    valid_fn: Callable[..., bool] | None
    source: str
    exact_fingerprint: str
    canonical_fingerprint: str
    static_leak_tags: tuple[str, ...] = field(default_factory=tuple)


def _safe_import(
    name: str,
    globals_: Mapping[str, Any] | None = None,
    locals_: Mapping[str, Any] | None = None,
    fromlist: Sequence[str] = (),
    level: int = 0,
) -> Any:
    del globals_, locals_
    root = name.split(".", 1)[0]
    if level != 0 or root not in ALLOWED_IMPORTS:
        raise ImportError(f"Disallowed import in strategy sandbox: {name!r}")
    return __import__(name, {}, {}, fromlist, 0)


def _safe_builtins() -> dict[str, Any]:
    import builtins

    out: dict[str, Any] = {k: getattr(builtins, k) for k in _SAFE_BUILTIN_NAMES}
    out["__import__"] = _safe_import
    return out


def _detect_static_leak_tags(tree: ast.AST) -> list[str]:
    """Tag common look-ahead patterns statically for failure-mode diagnostics."""
    tags: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id

            for kw in node.keywords:
                if kw.arg == "center" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    tags.add("rolling_center_true")
                if (
                    kw.arg == "method"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value in ("bfill", "backfill")
                ):
                    tags.add("backfill_leak")

            if func_name in ("bfill", "backfill"):
                tags.add("backfill_leak")
            elif func_name == "gradient":
                tags.add("centered_gradient")
            elif func_name == "shift" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.UnaryOp) and isinstance(arg0.op, ast.USub):
                    if isinstance(arg0.operand, ast.Constant) and isinstance(
                        arg0.operand.value, (int, float)
                    ):
                        if arg0.operand.value > 0:
                            tags.add("negative_shift")
                elif (
                    isinstance(arg0, ast.Constant) and isinstance(arg0.value, (int, float)) and arg0.value < 0
                ):
                    tags.add("negative_shift")
            elif func_name in ("mean", "std", "median", "quantile", "min", "max", "rank", "qcut"):
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Subscript):
                    tags.add(f"full_series_{func_name}")
    return sorted(tags)


def validate_ast(source: str) -> tuple[ast.Module, tuple[str, ...]]:
    """Parse source and enforce AST security and anti-contamination constraints."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ContractError("syntax_error", f"SyntaxError at line {exc.lineno}: {exc.msg}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_IMPORTS:
                    raise ContractError("ast_unsafe", f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise ContractError("ast_unsafe", "Relative imports are disallowed")
            root = node.module.split(".", 1)[0]
            if root not in ALLOWED_IMPORTS:
                raise ContractError("ast_unsafe", f"Disallowed from-import: {node.module}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                raise ContractError("ast_unsafe", f"Dunder attribute access disallowed: {node.attr}")
            if node.attr == "year":
                raise ContractError(
                    "temporal_contamination",
                    "Accessing `.year` is disallowed to prevent hardcoded calendar-regime memorization",
                )
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                raise ContractError("ast_unsafe", f"Disallowed builtin call: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in {
                "to_csv",
                "read_csv",
                "to_parquet",
                "read_parquet",
                "to_pickle",
                "read_pickle",
                "eval",
                "query",
            }:
                raise ContractError("ast_unsafe", f"Disallowed I/O or eval method: .{node.func.attr}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_CALLS:
            raise ContractError("ast_unsafe", f"Disallowed symbol reference: {node.id}")

    tags = tuple(_detect_static_leak_tags(tree))
    return tree, tags


def _strip_meta_and_docstring(tree: ast.Module) -> ast.Module:
    body = list(tree.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]

    def is_meta(stmt: ast.stmt) -> bool:
        if isinstance(stmt, ast.Assign):
            return any(isinstance(t, ast.Name) and t.id in META_FIELDS for t in stmt.targets)
        if isinstance(stmt, ast.AnnAssign):
            return isinstance(stmt.target, ast.Name) and stmt.target.id in META_FIELDS
        return False

    keep = [copy.deepcopy(n) for n in body if not is_meta(n)]
    return ast.Module(body=keep, type_ignores=[])


def _strip_fn_docstrings(node: ast.AST) -> None:
    for sub in ast.walk(node):
        if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.body:
            first = sub.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                sub.body = sub.body[1:]


class _AlphaNormalizer(ast.NodeTransformer):
    """Canonicalize local variable, function-parameter, and GRID-key names for duplicate detection."""

    def __init__(self, preserved: set[str]) -> None:
        self._preserved = preserved
        self._mapping: dict[str, str] = {}
        self._param_mapping: dict[str, str] = {}

    def _map_var(self, name: str) -> str:
        if name in self._preserved:
            return name
        if name in self._param_mapping:
            return self._param_mapping[name]
        if name not in self._mapping:
            self._mapping[name] = f"v{len(self._mapping)}"
        return self._mapping[name]

    def _map_param(self, name: str) -> str:
        if name not in self._param_mapping:
            self._param_mapping[name] = f"p{len(self._param_mapping)}"
        return self._param_mapping[name]

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        # Canonicalize GRID dictionary keys so renaming fast/slow -> short/long matches
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "GRID"
            and isinstance(node.value, ast.Dict)
        ):
            new_keys: list[ast.expr | None] = []
            for k in node.value.keys:
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    new_keys.append(ast.Constant(value=self._map_param(k.value)))
                else:
                    new_keys.append(k)
            node.value.keys = new_keys
            return node
        return self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        if node.name not in self._preserved:
            node.name = self._map_var(node.name)
        for arg in node.args.args:
            if arg.arg in self._param_mapping:
                arg.arg = self._param_mapping[arg.arg]
            elif arg.arg not in self._preserved:
                arg.arg = self._map_var(arg.arg)
            arg.annotation = None
        for arg in node.args.kwonlyargs:
            if arg.arg in self._param_mapping:
                arg.arg = self._param_mapping[arg.arg]
            elif arg.arg not in self._preserved:
                arg.arg = self._map_var(arg.arg)
            arg.annotation = None
        node.returns = None
        self.generic_visit(node)
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._map_var(node.id)
        return node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        node.annotation = ast.Name(id="Any", ctx=ast.Load())
        return self.generic_visit(node)


def exact_fingerprint(source: str) -> str:
    """Hash strategy AST after stripping comments, docstrings, and metadata fields."""
    tree = _strip_meta_and_docstring(ast.parse(source))
    _strip_fn_docstrings(tree)
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode("utf-8")).hexdigest()[:16]


def canonical_fingerprint(source: str) -> str:
    """Hash alpha-normalized AST to catch variable- and parameter-renamed strategy duplicates."""
    tree = _strip_meta_and_docstring(ast.parse(source))
    _strip_fn_docstrings(tree)

    preserved: set[str] = set(_SAFE_BUILTIN_NAMES) | {"GRID", "signal", "valid", "Any"}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                preserved.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                preserved.add(alias.asname or alias.name)

    normalizer = _AlphaNormalizer(preserved)
    norm_tree = normalizer.visit(tree)
    ast.fix_missing_locations(norm_tree)
    return hashlib.sha256(ast.dump(norm_tree, include_attributes=False).encode("utf-8")).hexdigest()[:16]


def _validate_grid(grid: Any) -> dict[str, list[Any]]:
    if not isinstance(grid, dict) or not grid:
        raise ContractError("contract_error", "GRID must be a non-empty dictionary")
    if len(grid) > MAX_GRID_DIMS:
        raise ContractError(
            "contract_error", f"GRID has {len(grid)} dimensions; max allowed is {MAX_GRID_DIMS}"
        )

    clean: dict[str, list[Any]] = {}
    total = 1
    for key, vals in grid.items():
        if not isinstance(key, str) or not key.isidentifier():
            raise ContractError("contract_error", f"Invalid GRID key: {key!r}")
        if not isinstance(vals, (list, tuple)) or len(vals) < 2:
            raise ContractError(
                "contract_error", f"GRID[{key!r}] must be a list/tuple with at least 2 values"
            )
        vals_list = list(vals)
        for v in vals_list:
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise ContractError("contract_error", f"GRID[{key!r}] contains non-numeric value: {v!r}")
            if not np.isfinite(float(v)):
                raise ContractError("contract_error", f"GRID[{key!r}] contains non-finite value: {v!r}")
        clean[key] = vals_list
        total *= len(vals_list)

    if total > MAX_GRID_POINTS:
        raise ContractError(
            "contract_error",
            f"GRID contains {total} combinations; max allowed is {MAX_GRID_POINTS}",
        )
    return clean


def load_strategy_from_source(source: str, fallback_name: str = "unnamed") -> StrategySpec:
    """Validate, sandbox-execute, and extract a StrategySpec from raw Python source."""
    _, leak_tags = validate_ast(source)

    namespace: dict[str, Any] = {"__builtins__": _safe_builtins(), "__name__": f"sandbox_{fallback_name}"}
    try:
        code = compile(source, f"<strategy:{fallback_name}>", "exec")
        exec(code, namespace, namespace)  # noqa: S102
    except ContractError:
        raise
    except ImportError as exc:
        raise ContractError("ast_unsafe", str(exc)) from exc
    except Exception as exc:
        raise ContractError("runtime_error", f"Module execution failed: {type(exc).__name__}: {exc}") from exc

    name = namespace.get("NAME")
    thesis = namespace.get("THESIS")
    fails_when = namespace.get("FAILS_WHEN")
    grid = namespace.get("GRID")
    signal_fn = namespace.get("signal")
    valid_fn = namespace.get("valid")

    if not isinstance(name, str) or not name.strip():
        raise ContractError("contract_error", "Missing or non-string NAME")
    if not isinstance(thesis, str) or len(thesis.strip()) < 10:
        raise ContractError("contract_error", "Missing or too-short THESIS")
    if not isinstance(fails_when, str) or len(fails_when.strip()) < 10:
        raise ContractError("contract_error", "Missing or too-short FAILS_WHEN")

    clean_grid = _validate_grid(grid)

    if not callable(signal_fn):
        raise ContractError("contract_error", "Missing callable signal(df, **params)")
    if valid_fn is not None and not callable(valid_fn):
        raise ContractError("contract_error", "Optional `valid` attribute must be callable")

    # Verify signature accepts df + all GRID keys
    sig = inspect.signature(signal_fn)
    params = list(sig.parameters.values())
    if not params:
        raise ContractError("contract_error", "signal() must accept df as first argument")
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
    if not has_var_kw:
        accepted = {p.name for p in params[1:]}
        missing = set(clean_grid) - accepted
        if missing:
            raise ContractError("contract_error", f"signal() missing GRID parameters: {sorted(missing)}")

    return StrategySpec(
        name=name.strip(),
        thesis=thesis.strip(),
        fails_when=fails_when.strip(),
        grid=clean_grid,
        signal_fn=signal_fn,
        valid_fn=valid_fn,
        source=source,
        exact_fingerprint=exact_fingerprint(source),
        canonical_fingerprint=canonical_fingerprint(source),
        static_leak_tags=leak_tags,
    )
