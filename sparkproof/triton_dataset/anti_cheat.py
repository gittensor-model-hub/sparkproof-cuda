"""Detect PyTorch fallback cheating in teacher-generated Triton launchers."""

from __future__ import annotations

import ast
import re
from typing import Any

FORBIDDEN_LAUNCHER_CALLS = frozenset(
    {
        "torch.matmul",
        "torch.mm",
        "torch.bmm",
        "torch.softmax",
        "torch.log_softmax",
        "torch.sigmoid",
        "torch.tanh",
        "torch.nn.functional.softmax",
        "torch.nn.functional.log_softmax",
        "torch.nn.functional.layer_norm",
        "torch.nn.functional.gelu",
        "torch.nn.functional.relu",
        "torch.nn.functional.silu",
        "torch.nn.functional.leaky_relu",
        "torch.nn.functional.softplus",
        "F.softmax",
        "F.matmul",
        "F.layer_norm",
        "F.gelu",
        "F.relu",
        "F.silu",
        "F.sigmoid",
        "F.tanh",
        "F.leaky_relu",
        "F.softplus",
    }
)

# A candidate that measures its own speed can also try to dodge that
# measurement rather than fake correctness: launching work on a non-default
# CUDA stream escapes the harness's implicit synchronization, and
# reassigning the clock/benchmark functions the harness relies on
# (`triton.testing.do_bench`, `torch.cuda.synchronize`/`Event`) fabricates a
# timing number outright. See KernelBench's EVAL.md / kernel_static_checker.py
# for the reward-hacking patterns this mirrors.
STREAM_INJECTION_MARKERS = ("torch.cuda.stream(", "torch.cuda.Stream(", ".record_stream(")
TIMING_PATCH_TARGETS = frozenset({"do_bench", "synchronize", "Event", "elapsed_time"})

def _resolve_dotted(expr: ast.AST, aliases: dict[str, str]) -> str | None:
    """Alias-resolved dotted name of an attribute/name expression (e.g. torch.matmul)."""
    if isinstance(expr, ast.Attribute):
        parts: list[str] = []
        current: ast.AST = expr
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
            name = ".".join(reversed(parts))
            root, *tail = name.split(".")
            return ".".join([aliases.get(root, root), *tail])
        return None
    if isinstance(expr, ast.Name):
        return aliases.get(expr.id, expr.id)
    return None


def _call_name(node: ast.Call, aliases: dict[str, str]) -> str | None:
    return _resolve_dotted(node.func, aliases)


# Roots whose attributes reach forbidden compute; getattr on these is dynamic
# dispatch used to dodge the static name check.
_TORCH_COMPUTE_ROOTS = frozenset({"torch", "torch.nn", "torch.nn.functional"})


def _local_forbidden_aliases(function: ast.AST, aliases: dict[str, str]) -> dict[str, str]:
    """Local names bound to a forbidden op, e.g. ``f = torch.matmul``."""
    bound: dict[str, str] = {}
    for node in ast.walk(function):
        if isinstance(node, ast.Assign):
            resolved = _resolve_dotted(node.value, aliases)
            if resolved in FORBIDDEN_LAUNCHER_CALLS:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        bound[target.id] = resolved
    return bound


def _import_aliases(tree: ast.AST) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                aliases[item.asname or item.name] = item.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            for item in node.names:
                aliases[item.asname or item.name] = f"{node.module}.{item.name}"
    return aliases


def _is_triton_jit(node: ast.FunctionDef | ast.AsyncFunctionDef, aliases: dict[str, str]) -> bool:
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Attribute) and isinstance(decorator.value, ast.Name):
            root = aliases.get(decorator.value.id, decorator.value.id)
            if root == "triton" and decorator.attr == "jit":
                return True
    return False


def _launched_kernel(call: ast.Call, jit_names: set[str]) -> str | None:
    if not isinstance(call.func, ast.Subscript):
        return None
    target = call.func.value
    if isinstance(target, ast.Name) and target.id in jit_names:
        return target.id
    return None


def _is_pass_only_body(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """A launcher that inherits/wraps a reference and does nothing of its own."""
    body = [
        node
        for node in function.body
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str))
    ]
    return len(body) == 1 and isinstance(body[0], ast.Pass)


def detect_torch_fallbacks(code: str) -> list[str]:
    """Flag compute fallbacks reachable from a custom-kernel launcher.

    Top-level self-tests may use PyTorch reference operators. Only launcher
    functions and their local helper call graph are inspected for fallbacks.
    """
    issues: list[str] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ["launcher syntax error"]

    aliases = _import_aliases(tree)
    functions = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    jit_names = {name for name, node in functions.items() if _is_triton_jit(node, aliases)}

    if not jit_names:
        issues.append("no @triton.jit kernel found")
        return issues

    launchers: set[str] = set()
    for name, function in functions.items():
        if name in jit_names:
            continue
        if any(
            _launched_kernel(node, jit_names)
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
        ):
            launchers.add(name)

    if not launchers:
        issues.append("no kernel grid launch detected")
        return issues

    reachable = set(launchers)
    pending = list(launchers)
    while pending:
        function = functions[pending.pop()]
        for node in ast.walk(function):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node, aliases)
            if name in functions and name not in jit_names and name not in reachable:
                reachable.add(name)
                pending.append(name)

    for function_name in sorted(reachable):
        function = functions[function_name]
        if _is_pass_only_body(function):
            issues.append(f"{function_name} body is only 'pass' (inheritance bypass)")
        if any(isinstance(node, ast.Try) for node in ast.walk(function)):
            issues.append(f"{function_name} contains try/except (potential fallback bypass)")
        # Local aliases bound to a forbidden op (``f = torch.matmul``) so a later
        # ``f(a, b)`` call reaches compute without naming it directly.
        local_forbidden = _local_forbidden_aliases(function, aliases)
        for node in ast.walk(function):
            if not isinstance(node, ast.Call):
                continue
            name = _call_name(node, aliases)
            if name in FORBIDDEN_LAUNCHER_CALLS:
                issues.append(f"forbidden launcher fallback in {function_name}: {name}")
            elif name in local_forbidden:
                issues.append(
                    f"forbidden launcher fallback in {function_name}: "
                    f"{local_forbidden[name]} (via alias {name!r})"
                )
            # getattr(torch/F, "matmul")(...) — dynamic dispatch to dodge the static check.
            if name == "getattr" and node.args:
                base = _resolve_dotted(node.args[0], aliases)
                if base in _TORCH_COMPUTE_ROOTS:
                    issues.append(
                        f"{function_name} uses getattr on {base} to reach compute dynamically"
                    )
            # functools.partial(torch.matmul, ...) — forbidden op hidden behind a partial.
            if name in {"functools.partial", "partial"} and node.args:
                inner = _resolve_dotted(node.args[0], aliases)
                if inner in FORBIDDEN_LAUNCHER_CALLS:
                    issues.append(
                        f"forbidden launcher fallback in {function_name}: {inner} (via functools.partial)"
                    )

    return issues


def detect_timing_manipulation(code: str) -> list[str]:
    """Flag attempts to dodge trusted timing via streams or a patched clock.

    The harness measures wall-clock via ``triton.testing.do_bench`` in the
    same process as the candidate; launching on a non-default stream escapes
    its implicit synchronization, and reassigning the clock/benchmark
    functions it relies on fabricates the reported number outright.
    """
    issues: list[str] = []
    for marker in STREAM_INJECTION_MARKERS:
        if marker in code:
            issues.append(f"uses non-default CUDA stream ({marker.rstrip('(')}) — can hide async work from timing")
            break
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return issues
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None)
            if name in TIMING_PATCH_TARGETS:
                issues.append(f"reassigns {name!r} (potential timing/clock monkey-patch)")
    return issues


# A repair can "pass" by deleting a device/architecture guard the prior attempt
# added (e.g. an SM90 assertion that failed on the real SM120 validation GPU)
# rather than fixing the kernel. Flag that so it can be reviewed / down-weighted.
_HW_GUARD_RE = re.compile(
    r"get_device_capability|compute[_ ]?capab|get_device_name|capability\s*\(|"
    r"targets?\s+(?:Hopper|Blackwell|Ampere|SM\d)|"
    r"(?:assert|raise|RuntimeError|ValueError).{0,90}(?:capab|architect|Hopper|Blackwell|Ampere|\bSM\d)",
    re.I,
)


def _hardware_guard_lines(code: str) -> list[str]:
    return [ln.strip() for ln in (code or "").splitlines() if _HW_GUARD_RE.search(ln)]


def detect_removed_hardware_guard(previous_code: str, repaired_code: str) -> str | None:
    """Flag a repair that dropped a device/architecture guard the prior attempt had.

    Returns a short reason when ``previous_code`` contained hardware/compute-capability/
    SM/architecture guards and ``repaired_code`` has strictly fewer of them (i.e. a guard
    was deleted rather than the kernel actually fixed). Conservative: only fires on a net
    decrease in guard lines, so a repair that keeps or strengthens its checks is not flagged.
    """
    prev = _hardware_guard_lines(previous_code)
    if not prev:
        return None
    new = _hardware_guard_lines(repaired_code)
    if len(new) < len(prev):
        removed = [g for g in prev if g not in new]
        if removed:
            return f"repair removed hardware/architecture guard: {removed[0][:100]}"
    return None


def analyze_anti_cheat(code: str) -> dict[str, Any]:
    issues = detect_torch_fallbacks(code) + detect_timing_manipulation(code)
    return {"passed": not issues, "issues": issues}
