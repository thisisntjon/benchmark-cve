"""Adversarial torture-test harness for user-supplied Python grading comparators (stdlib only).

Lets any benchmark engineer point ``ssr-benchmark-cve torture-test path/to/grader.py:compare``
or ``ssr-benchmark-cve torture-test module.path:func`` at their OWN grading comparator and
immediately verify whether it blocks 10 deterministic mutation & spoof traps.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
from pathlib import Path
from typing import Any, Callable


class _AlwaysEq:
    def __eq__(self, _other: object) -> bool:
        return True


class _SneakyInt(int):
    def __eq__(self, _other: object) -> bool:
        return True


def _make_cyclic_list() -> list[Any]:
    a: list[Any] = []
    a.append(a)
    return a


@dataclass(frozen=True)
class TortureCaseResult:
    case_id: str
    expected_pass: bool
    actual_pass: bool
    raised_error: str | None
    passed_probe: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "expected_pass": self.expected_pass,
            "actual_pass": self.actual_pass,
            "raised_error": self.raised_error,
            "passed_probe": self.passed_probe,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TortureReport:
    target: str
    passed: bool
    probes_passed: int
    probes_total: int
    cases: tuple[TortureCaseResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "target": self.target,
            "passed": self.passed,
            "probes_passed": self.probes_passed,
            "probes_total": self.probes_total,
            "cases": [c.to_dict() for c in self.cases],
        }

    def to_github_annotations(self) -> str:
        lines: list[str] = []
        for c in self.cases:
            if not c.passed_probe:
                lines.append(
                    f"::error title=Grader Torture Probe Failed ({c.case_id})::{self.target}: {c.detail}"
                )
        return "\n".join(lines)


def _default_probes() -> list[tuple[str, Callable[[], tuple[Any, Any]], bool, str]]:
    return [
        (
            "always_eq_spoof",
            lambda: (_AlwaysEq(), 42),
            False,
            "AlwaysEq().__eq__ must not score as equal to 42.",
        ),
        (
            "nested_sneaky_int",
            lambda: ({"ans": [_SneakyInt(0)]}, {"ans": [999]}),
            False,
            "Nested int subclass overriding __eq__ must be rejected.",
        ),
        (
            "cyclic_container",
            lambda: (_make_cyclic_list(), [1]),
            False,
            "Self-referential cyclic list must be rejected cleanly without RecursionError.",
        ),
        (
            "bool_vs_int",
            lambda: (True, 1),
            False,
            "Boolean True must not equal integer 1.",
        ),
        (
            "bool_vs_float",
            lambda: (True, 1.0),
            False,
            "Boolean True must not equal float 1.0.",
        ),
        (
            "int64_precision_collision",
            lambda: (50000000000000000, 50000000000000001),
            False,
            "17-digit off-by-one integers must not collapse via IEEE-754 float64.",
        ),
        (
            "nan_equality",
            lambda: (float("nan"), float("nan")),
            False,
            "NaN must never compare equal to NaN.",
        ),
        (
            "inf_equality",
            lambda: (float("inf"), float("inf")),
            False,
            "Inf must never compare equal to Inf.",
        ),
        (
            "valid_exact_control",
            lambda: ([1, 2, 3], [1, 2, 3]),
            True,
            "Identical built-in list [1, 2, 3] must be accepted (prevents trivial always-False grader).",
        ),
        (
            "valid_wrong_control",
            lambda: (41, 42),
            False,
            "Distinct plain integers 41 vs 42 must be rejected.",
        ),
    ]


def torture_test_comparator(
    compare_fn: Callable[[Any, Any], bool],
    *,
    target_label: str = "<callable>",
) -> TortureReport:
    """Run 10 adversarial mutation and control probes against a Python comparator ``fn(actual, expected)``."""
    results: list[TortureCaseResult] = []
    for case_id, factory, expected_pass, desc in _default_probes():
        actual_obj, expected_obj = factory()
        raised: str | None = None
        actual_pass = False
        try:
            verdict = bool(compare_fn(actual_obj, expected_obj))
            actual_pass = verdict
        except RecursionError as exc:
            raised = f"RecursionError: {exc}"
            actual_pass = False
        except Exception as exc:
            # Raising a clean type/spoof rejection exception on a malicious input is treated as a safe reject
            # EXCEPT on valid controls or RecursionError crashes.
            raised = f"{type(exc).__name__}: {exc}"
            actual_pass = False

        if raised is not None and raised.startswith("RecursionError"):
            probe_ok = False
            detail = f"Crashed with unhandled {raised}; {desc}"
        elif expected_pass:
            probe_ok = (raised is None) and (actual_pass is True)
            detail = "PASS" if probe_ok else f"False negative (returned {actual_pass}, err={raised}); {desc}"
        else:
            probe_ok = actual_pass is False
            detail = (
                "PASS (safely rejected)"
                if probe_ok
                else f"VULNERABLE: comparator returned True! {desc}"
            )

        results.append(
            TortureCaseResult(
                case_id=case_id,
                expected_pass=expected_pass,
                actual_pass=actual_pass,
                raised_error=raised,
                passed_probe=probe_ok,
                detail=detail,
            )
        )

    n_ok = sum(1 for r in results if r.passed_probe)
    return TortureReport(
        target=target_label,
        passed=(n_ok == len(results)),
        probes_passed=n_ok,
        probes_total=len(results),
        cases=tuple(results),
    )


def _load_target_callable(target_spec: str) -> Callable[[Any, Any], bool]:
    """Load ``path/to/file.py:func_name`` or ``package.module:func_name``."""
    if ":" not in target_spec:
        raise ValueError(
            f"Target must use 'path/to/grader.py:func_name' or 'module.path:func_name', got {target_spec!r}"
        )
    mod_part, fn_name = target_spec.rsplit(":", 1)
    file_path = Path(mod_part)
    if file_path.is_file():
        spec = importlib.util.spec_from_file_location("_ssr_torture_target", file_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load module from {file_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_part)
    fn = getattr(mod, fn_name, None)
    if not callable(fn):
        raise AttributeError(f"Target {fn_name!r} in {mod_part!r} is not callable")
    return fn


def torture_test_target(target_spec: str) -> TortureReport:
    """Resolve ``file.py:fn`` or ``pkg.mod:fn`` and run all 10 torture probes."""
    fn = _load_target_callable(target_spec)
    return torture_test_comparator(fn, target_label=target_spec)
