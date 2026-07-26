"""Export preference pairs (optimization + correctness) for SparkDistill DPO."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from sparkproof.triton_dataset.benchmark_pairs import (
    correctness_pairs_from_adjudication,
    preference_pairs_from_adjudication,
)


def load_adjudication(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid adjudication JSON at {path}:{line_number}") from exc
    return rows


def enrich_adjudication_with_responses(
    adjudication: list[dict[str, Any]],
    *,
    checkpoint_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Backfill original prompts from winner checkpoints.

    Checkpoints intentionally contain winners only, so they cannot reconstruct
    missing loser candidates for preference pairs.
    """
    if checkpoint_path is None or not checkpoint_path.is_file():
        return adjudication

    by_task: dict[str, list[dict[str, Any]]] = {}
    with checkpoint_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = (row.get("metadata") or {}).get("prompt_meta") or {}
            task_id = meta.get("task_id") or row.get("task_id")
            if task_id:
                by_task.setdefault(task_id, []).append(row)

    enriched: list[dict[str, Any]] = []
    for row in adjudication:
        out = dict(row)
        task_id = row.get("task_id")
        trajectories = by_task.get(str(task_id), [])
        if not out.get("prompt") and trajectories:
            first = trajectories[0]
            prompt_meta = (first.get("metadata") or {}).get("prompt_meta") or {}
            out["prompt"] = prompt_meta.get("prompt") or ""
        enriched.append(out)
    return enriched


def _normalize_adjudication_rows(adjudication_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten orchestrated rows (``{"results": [...]}``) to a flat per-task list."""
    normalized: list[dict[str, Any]] = []
    for row in adjudication_rows:
        if isinstance(row.get("results"), list):
            normalized.extend(result for result in row["results"] if isinstance(result, dict))
        else:
            normalized.append(row)
    return normalized


def export_dpo_jsonl(
    adjudication_rows: Iterable[dict[str, Any]],
    *,
    min_speedup: float = 0.03,
) -> list[dict[str, Any]]:
    """Optimization pairs: faster-passing (chosen) vs slower-passing (rejected)."""
    pairs = preference_pairs_from_adjudication(_normalize_adjudication_rows(adjudication_rows), min_speedup=min_speedup)
    return [
        {
            "prompt": pair["prompt"],
            "chosen": pair["chosen"],
            "rejected": pair["rejected"],
            "metadata": {
                "task_id": pair["task_id"],
                "pair_type": pair["pair_type"],
                "winner_ms": pair["winner_ms"],
                "loser_ms": pair["loser_ms"],
                "speedup": pair["speedup"],
            },
        }
        for pair in pairs
    ]


def export_correctness_jsonl(
    adjudication_rows: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Correctness pairs: hardware-verified (chosen) vs validated-failing (rejected).

    Needs no benchmark timings — the preference signal is the pass/fail verdict from GPU
    validation. ``metadata`` carries both code hashes and the rejected failure reason.
    """
    pairs = correctness_pairs_from_adjudication(_normalize_adjudication_rows(adjudication_rows))
    return [
        {
            "prompt": pair["prompt"],
            "chosen": pair["chosen"],
            "rejected": pair["rejected"],
            "metadata": {
                "task_id": pair["task_id"],
                "pair_type": pair["pair_type"],
                "chosen_code_sha256": pair["chosen_code_sha256"],
                "rejected_code_sha256": pair["rejected_code_sha256"],
                "rejected_fail_reason": pair["rejected_fail_reason"],
            },
        }
        for pair in pairs
    ]


def export_preference_jsonl(
    adjudication_rows: Iterable[dict[str, Any]],
    *,
    pair_type: str = "optimization",
    min_speedup: float = 0.03,
) -> list[dict[str, Any]]:
    """Dispatch to the optimization and/or correctness exporter(s) by ``pair_type``."""
    rows = list(adjudication_rows)
    if pair_type == "optimization":
        return export_dpo_jsonl(rows, min_speedup=min_speedup)
    if pair_type == "correctness":
        return export_correctness_jsonl(rows)
    if pair_type == "both":
        return export_dpo_jsonl(rows, min_speedup=min_speedup) + export_correctness_jsonl(rows)
    raise ValueError(f"unknown pair_type {pair_type!r} (expected optimization, correctness, or both)")


def write_dpo_jsonl(path: Path, pairs: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
            count += 1
    return count


def _pair_has_secret(pair: dict[str, Any]) -> bool:
    """True if either side of a preference pair leaks a secret / host path."""
    from sparkproof.triton_dataset.release_gate import _SECRET_PATTERNS

    blob = f"{pair.get('chosen', '')}\n{pair.get('rejected', '')}"
    return any(pattern.search(blob) for _label, pattern in _SECRET_PATTERNS)


def write_preferences_into_bundle(
    adjudication_rows: Iterable[dict[str, Any]],
    out_dir: Path,
    *,
    filename: str = "preferences.jsonl",
) -> tuple[Path, str, int] | None:
    """Build correctness preference pairs and write them into a bundle for pinning.

    Returns ``(path, sha256, count)`` — the file bytes hashed the same way `verify` checks
    them (`sparkproof.hashing.sha256_file`) — or ``None`` when no usable pair survives. Any
    pair whose chosen/rejected code matches a secret pattern (the release-gate scanner) is
    dropped, so a failing kernel that leaked an API key or host path never ships in `proof/`.
    """
    from sparkproof.hashing import sha256_file

    pairs = [pair for pair in export_correctness_jsonl(adjudication_rows) if not _pair_has_secret(pair)]
    if not pairs:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / filename
    write_dpo_jsonl(path, pairs)
    return path, sha256_file(str(path)), len(pairs)
