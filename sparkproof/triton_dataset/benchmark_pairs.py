"""Build optimization preference pairs from measured candidate timings."""

from __future__ import annotations

import statistics
from typing import Any

DEFAULT_MIN_SPEEDUP = 0.03


def _latency_ms(validation: dict[str, Any]) -> float | None:
    bench = validation.get("benchmark") or {}
    if bench.get("timing_method") != "monitored_triton_do_bench":
        return None
    timing = bench.get("timing_ms")
    if isinstance(timing, (int, float)):
        return float(timing)
    return None


def candidate_timing(candidate: dict[str, Any]) -> float | None:
    validation = candidate.get("validation") or candidate.get("sparkproof_validation") or {}
    return _latency_ms(validation)


def build_preference_pair(
    *,
    task_id: str,
    prompt: str,
    winner: dict[str, Any],
    loser: dict[str, Any],
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
) -> dict[str, Any] | None:
    winner_ms = candidate_timing(winner)
    loser_ms = candidate_timing(loser)
    chosen = winner.get("response", "")
    rejected = loser.get("response", "")
    if (
        winner_ms is None
        or loser_ms is None
        or loser_ms <= 0
        or not prompt.strip()
        or not chosen.strip()
        or not rejected.strip()
    ):
        return None
    speedup = (loser_ms - winner_ms) / loser_ms
    if speedup < min_speedup:
        return None
    return {
        "task_id": task_id,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "winner_ms": winner_ms,
        "loser_ms": loser_ms,
        "speedup": speedup,
        "pair_type": "optimization",
    }


def preference_pairs_from_adjudication(
    adjudication_rows: list[dict[str, Any]],
    *,
    min_speedup: float = DEFAULT_MIN_SPEEDUP,
) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for row in adjudication_rows:
        candidates = row.get("candidates") or []
        passing = [c for c in candidates if c.get("passed")]
        if len(passing) < 2:
            continue
        passing.sort(key=lambda c: candidate_timing(c) or float("inf"))
        winner = passing[0]
        for loser in passing[1:]:
            pair = build_preference_pair(
                task_id=str(row.get("task_id", "task")),
                prompt=str(row.get("prompt", "")),
                winner=winner,
                loser=loser,
                min_speedup=min_speedup,
            )
            if pair is not None:
                pairs.append(pair)
    return pairs


def _candidate_validation(candidate: dict[str, Any]) -> dict[str, Any]:
    return candidate.get("validation") or candidate.get("sparkproof_validation") or {}


def _candidate_code_sha256(candidate: dict[str, Any]) -> str | None:
    sha = _candidate_validation(candidate).get("code_sha256")
    return sha if isinstance(sha, str) and sha else None


def _candidate_fail_reason(candidate: dict[str, Any]) -> str | None:
    reason = _candidate_validation(candidate).get("fail_reason")
    return reason if isinstance(reason, str) and reason else None


def build_correctness_pair(
    *,
    task_id: str,
    prompt: str,
    chosen: dict[str, Any],
    rejected: dict[str, Any],
) -> dict[str, Any] | None:
    """Pair a hardware-verified kernel (chosen) against a validated-failing one (rejected).

    The preference signal is grounded in GPU validation, not a human label: ``chosen``
    passed ``validate_response`` and ``rejected`` produced code that was compiled/run and
    failed. ``rejected`` must carry a ``code_sha256`` (i.e. real code that was validated and
    failed) so transient gateway/infra errors — which produce no kernel — never become a
    training signal. Both code hashes are carried so a verifier can tie ``chosen`` back to a
    Merkle-committed verified leaf and pin the ``rejected`` code without trusting free text.
    """
    chosen_code = chosen.get("response", "")
    rejected_code = rejected.get("response", "")
    rejected_sha = _candidate_code_sha256(rejected)
    if not prompt.strip() or not chosen_code.strip() or not rejected_code.strip() or rejected_sha is None:
        return None
    return {
        "task_id": task_id,
        "prompt": prompt,
        "chosen": chosen_code,
        "rejected": rejected_code,
        "chosen_code_sha256": _candidate_code_sha256(chosen),
        "rejected_code_sha256": rejected_sha,
        "rejected_fail_reason": _candidate_fail_reason(rejected),
        "pair_type": "correctness",
    }


def correctness_pairs_from_adjudication(
    adjudication_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build correctness preference pairs (verified vs validated-failing) per task.

    ``chosen`` is the fastest hardware-verified candidate for the task (falling back to any
    passer when untimed); each validated-failing candidate becomes a ``rejected`` side.
    Unlike the optimization pairs this needs no benchmark timings.
    """
    pairs: list[dict[str, Any]] = []
    for row in adjudication_rows:
        candidates = row.get("candidates") or []
        passing = [c for c in candidates if c.get("passed")]
        failing = [c for c in candidates if not c.get("passed")]
        if not passing or not failing:
            continue
        passing.sort(key=lambda c: candidate_timing(c) or float("inf"))
        chosen = passing[0]
        for rejected in failing:
            pair = build_correctness_pair(
                task_id=str(row.get("task_id", "task")),
                prompt=str(row.get("prompt", "")),
                chosen=chosen,
                rejected=rejected,
            )
            if pair is not None:
                pairs.append(pair)
    return pairs


def summarize_timings(samples_ms: list[float]) -> dict[str, float]:
    if not samples_ms:
        return {}
    ordered = sorted(samples_ms)
    return {
        "median_ms": statistics.median(ordered),
        "p95_ms": ordered[int(0.95 * (len(ordered) - 1))],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }
