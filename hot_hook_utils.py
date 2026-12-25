"""Single canonical hot-swap helper module for RedRSI-Serve vLLM-Ascend hot-swap.

Eliminates the upstream dual-module split (`redrsi_serve.sglang_hot_hook` vs bare
`sglang_hot_hook`) so `_CALL_COUNTS` and `_EAGER_CALL_COUNTS` always share one
single dict instance across hot_code, reset_stats, freeze_stats, get_stats, and revert.
"""

import ast
import functools
import inspect
import sys
from typing import Any, Dict, List

_CALL_COUNTS: Dict[str, int] = {}
_CAPTURE_CALL_COUNTS = {}
_INFER_CALL_COUNTS = {}
_EAGER_CALL_COUNTS: Dict[str, int] = {}


class _ColdImportRequiredError(RuntimeError):
    """Raised before mutating worker state when a patch requires cold module import."""


def _wrap_callable_with_counter(fn: Any, sym_key: str) -> Any:
    """Wrap a pure Python function with a lightweight execution counter."""
    if not inspect.isfunction(fn) or getattr(fn, "_orsi_counted", False):
        return fn
    _CAPTURE_CALL_COUNTS[sym_key] = _INFER_CALL_COUNTS[sym_key] = 0
    _CALL_COUNTS[sym_key] = 0
    _EAGER_CALL_COUNTS[sym_key] = 0

    @functools.wraps(fn)
    def _counted(*args: Any, **kwargs: Any) -> Any:
        _CALL_COUNTS[sym_key] = _CALL_COUNTS.get(sym_key, 0) + 1
        _EAGER_CALL_COUNTS[sym_key] = _EAGER_CALL_COUNTS.get(sym_key, 0) + 1
        npu = getattr(sys.modules.get("torch"), "npu", None)
        try:
            capturing = getattr(npu, "is_current_stream_capturing", lambda: False)()
        except RuntimeError:
            pass  # unknown stream state
        else:
            counts = _CAPTURE_CALL_COUNTS if capturing else _INFER_CALL_COUNTS
            counts[sym_key] = counts.get(sym_key, 0) + 1
        return fn(*args, **kwargs)

    _counted._orsi_counted = True  # type: ignore[attr-defined]
    return _counted


def _disable_call_counters() -> None:
    """Keep recorded counts while unwrapping Python counters before performance timing."""
    for name, mod in list(sys.modules.items()):
        if mod is None or not name.startswith(("sglang", "vllm", "rtp_llm", "mindie")):
            continue
        for key, obj in list(vars(mod).items()):
            if inspect.isfunction(obj) and getattr(obj, "_orsi_counted", False):
                setattr(mod, key, obj.__wrapped__)
            elif inspect.isclass(obj) and getattr(obj, "__module__", "") == name:
                for attr, fn in list(vars(obj).items()):
                    if inspect.isfunction(fn) and getattr(fn, "_orsi_counted", False):
                        setattr(obj, attr, fn.__wrapped__)


def _is_benign_header_stmt(node: ast.stmt) -> bool:
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.Pass)):
        return True
    if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
        return True
    if isinstance(node, (ast.Try, ast.If)):
        sub: List[ast.stmt] = list(node.body) + list(node.orelse)
        if isinstance(node, ast.Try):
            sub += [s for h in node.handlers for s in h.body] + list(node.finalbody)
        return all(
            isinstance(s, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign, ast.Pass))
            for s in sub
        )
    return False


def _changed_module_code(original_source: str, new_source: str, filename: str):
    """Compile only changed definitions without replaying module-level registrations."""
    before = ast.parse(original_source)
    after = ast.parse(new_source)

    def identity(node: ast.stmt):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return ("definition", node.name)
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            return ("assignment", tuple(ast.dump(t, include_attributes=False) for t in targets))
        return ("statement", ast.dump(node, include_attributes=False))

    old = {identity(n): (n, ast.dump(n, include_attributes=False)) for n in before.body}
    new_ids = {identity(n) for n in after.body}

    for ident, (old_node, _) in old.items():
        if ident not in new_ids and not _is_benign_header_stmt(old_node):
            raise _ColdImportRequiredError(
                f"Deleted top-level {ident[0]} {ident[1]!r} requires cold import"
            )

    changed_stmts: List[ast.stmt] = []
    for node in after.body:
        ident = identity(node)
        dump_after = ast.dump(node, include_attributes=False)
        if ident in old and old[ident][1] == dump_after:
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            changed_stmts.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            changed_stmts.append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            changed_stmts.append(node)
        elif _is_benign_header_stmt(node):
            changed_stmts.append(node)
        else:
            raise _ColdImportRequiredError(
                f"Changed top-level imperative statement ({type(node).__name__}) requires cold import"
            )

    mod_ast = ast.Module(body=changed_stmts, type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    return compile(mod_ast, filename, "exec")
