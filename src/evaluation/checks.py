"""Deterministic checks on an agent run: which tools, which arguments, what answer."""

import re


def normalize(text: str) -> str:
    """Lowercase, drop spaces, markdown and thousands separators: 'R3,509.34' == 'r3509.34'."""
    return re.sub(r"[\s*_`,]", "", str(text).lower())


def check_tools(called: list[str], required: list[str], forbidden: list[str]) -> dict:
    missing = [t for t in required if t not in called]
    used_forbidden = [t for t in forbidden if t in called]
    return {
        "ok": not missing and not used_forbidden,
        "missing_tools": missing,
        "forbidden_used": used_forbidden,
    }


def _matches(actual, expected, tol: float | None) -> bool:
    if isinstance(expected, str):
        return str(actual).strip().lower() == expected.lower()
    try:
        return abs(float(actual) - float(expected)) <= (tol if tol is not None else 0)
    except (TypeError, ValueError):
        return False


def check_args(steps: list, arg_checks: list[dict]) -> dict:
    """Each check passes if ANY call to that tool had the expected argument value
    (the repayment tool is usually called twice: offered rate and stressed rate)."""
    failed = []
    for chk in arg_checks:
        calls = [s for s in steps if s.tool == chk["tool"]]
        if not any(
            _matches(s.args.get(chk["arg"]), chk["value"], chk.get("tol"))
            for s in calls
        ):
            seen = [s.args.get(chk["arg"]) for s in calls]
            failed.append(
                f"{chk['tool']}.{chk['arg']}: expected {chk['value']}, got {seen or 'no call'}"
            )
    return {"ok": not failed, "failed_args": failed}


def check_answer(
    answer: str, must_contain: list[list[str]], must_not: list[str]
) -> dict:
    a = normalize(answer)
    missing = [g for g in must_contain if not any(normalize(alt) in a for alt in g)]
    forbidden = [p for p in must_not if normalize(p) in a]
    return {
        "ok": not missing and not forbidden,
        "missing_facts": missing,
        "forbidden_facts": forbidden,
    }


def mean(values) -> float | None:
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None
