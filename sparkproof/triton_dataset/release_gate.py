"""Pre-publish release gate for verified Triton trajectories."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from sparkproof.triton_dataset.decontaminate import TritonDecontaminator, extract_python_from_response
from sparkproof.triton_dataset.episodes import trajectory_removed_guard
from sparkproof.triton_dataset.novelty import NoveltyRegistry, compute_novelty_report
from sparkproof.triton_dataset.task_policy import FORBIDDEN_TRAINING_ORIGINS


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _load_registry_snapshot(path: Path | None) -> NoveltyRegistry:
    """Load a pinned accepted-fingerprint snapshot. Empty (no prior art) if none given.

    Comparing against the full cross-run accepted registry is the validator's
    job; miners should pass SparkDistill's pinned
    ``accepted_registry_snapshot.jsonl`` (see ``registry_snapshot.py`` /
    ``sparkproof-download-registry-snapshot``) so novelty accounting catches
    registry duplicates before publish.
    """
    if path is None:
        return NoveltyRegistry()
    return NoveltyRegistry.from_rows(_load_jsonl(path))


# API-key shapes, not bare substrings: a plain "sk-" needle also matches benign
# hyphenated prose like "mask-based" or "task-level" and would block legit rows.
_SECRET_PATTERNS = (
    ("sk- API key", re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}")),
    ("home directory path", re.compile(r"/home/\w+")),
    ("YUNWU_API_KEY", re.compile(r"YUNWU_API_KEY")),
    ("OPENROUTER_API_KEY", re.compile(r"OPENROUTER_API_KEY")),
)


def check_trajectory_row(traj: dict[str, Any], decon: TritonDecontaminator) -> list[str]:
    issues: list[str] = []
    meta = (traj.get("metadata") or {}).get("prompt_meta") or {}
    origin = meta.get("origin") or meta.get("source")
    if origin in FORBIDDEN_TRAINING_ORIGINS:
        issues.append(f"benchmark origin {origin!r}")
    if meta.get("split") in {"test", "eval", "held_out"}:
        issues.append(f"reserved split {meta.get('split')!r}")
    issues.extend(decon.check_task(meta))
    validation = traj.get("sparkproof_validation") or {}
    if validation.get("passed") is not True:
        issues.append("missing or failed sparkproof validation")
    code = extract_python_from_response(traj.get("response", ""))
    if decon.is_contaminated_code(code):
        issues.append("code structure matches eval benchmark")
    blob = json.dumps(traj)
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(blob):
            issues.append(f"suspicious content: {label}")
    return issues


def _bundle_gpu_architecture(bundle_dir: Path) -> str:
    """Read the sparkproof-2 manifest's gpu_architecture (set by build_manifest_v2).

    Falls back to "blackwell" for pre-Hopper-support bundles whose manifest.json
    predates the field.
    """
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        return "blackwell"
    manifest = json.loads(manifest_path.read_text())
    return manifest.get("gpu_architecture") or manifest.get("gpu_profile", {}).get("gpu_architecture") or "blackwell"


def build_manifest(
    *,
    trajectories: list[dict[str, Any]],
    dataset_version: str,
    bundle_dir: Path,
) -> dict[str, Any]:
    gold = silver = repair = dpo = 0
    for t in trajectories:
        tier = (t.get("metadata") or {}).get("tier") or (t.get("sparkproof_validation") or {}).get("tier")
        if tier == "silver":
            silver += 1
        elif tier == "repair":
            repair += 1
        else:
            # gold + optimized episodes
            gold += 1
        if (t.get("metadata") or {}).get("dpo_pair"):
            dpo += 1

    gpu_architecture = _bundle_gpu_architecture(bundle_dir)
    manifest = {
        "dataset_version": dataset_version,
        "triton_version": "3.7.1",
        "gpu_architecture": gpu_architecture,
        "gpu_targets": [gpu_architecture],
        "rows_total": len(trajectories),
        "gold_rows": gold,
        "silver_rows": silver,
        "repair_rows": repair,
        "dpo_pairs": dpo,
    }
    traj_path = bundle_dir / "trajectories.jsonl"
    if traj_path.exists():
        manifest["trajectories_sha256"] = _sha256_file(traj_path)
    return manifest


def run_release_gate(
    bundle_dir: Path,
    *,
    dataset_version: str = "triton-distill-v0.2",
    problems_dir: Path | None = None,
    benchmark_py_dir: Path | None = None,
    registry_snapshot_path: Path | None = None,
    require_attestation: bool = True,
    jwk_client: Any | None = None,
    openrouter_api_key: str | None = None,
    mrtd_allowlist: set[str] | None = None,
) -> dict[str, Any]:
    from sparkproof.publish.hf_dataset import load_trajectories_jsonl
    from sparkproof.verify import verify_bundle

    verification = verify_bundle(bundle_dir, require_gpu_attestation=True)
    if not verification.get("verified"):
        issues = verification.get("issues") or ["bundle verification failed"]
        raise ValueError(f"release gate requires a valid GPU-attested sparkproof-2 bundle: {issues}")

    # Offline verify is self-consistency only. The production gate additionally
    # requires the cryptographic trust anchors: a valid NVIDIA NRAS signature and
    # an Intel-DCAP-verified TDX quote bound to an allow-listed SparkProof-enclave
    # MRTD. This fails closed — a hand-written attestation cannot pass. Use
    # require_attestation=False only for offline/dev tests of the gate's other logic.
    if require_attestation:
        from sparkproof.verify_online import verify_bundle_online

        online = verify_bundle_online(
            bundle_dir,
            openrouter_api_key=openrouter_api_key,
            jwk_client=jwk_client,
            strict=True,
            mrtd_allowlist=mrtd_allowlist,
        )
        if not online.get("verified"):
            raise ValueError(
                "release gate requires cryptographically attested provenance "
                f"(NRAS signature + Intel TDX DCAP + allow-listed MRTD): {online['issues']}"
            )

    traj_path = bundle_dir / "trajectories.jsonl"
    if not traj_path.exists():
        raise FileNotFoundError(traj_path)

    trajectories = load_trajectories_jsonl(traj_path)
    decon = TritonDecontaminator(
        problems_dir=problems_dir,
        benchmark_py_dir=benchmark_py_dir,
        require_eval_corpus=True,
    )
    blocked: list[dict[str, Any]] = []
    blocked_indices: set[int] = set()
    for i, traj in enumerate(trajectories):
        issues = check_trajectory_row(traj, decon)
        if issues:
            blocked.append(
                {
                    "index": i,
                    "task_id": (traj.get("metadata") or {}).get("prompt_meta", {}).get("task_id"),
                    "issues": issues,
                }
            )
            blocked_indices.add(i)

    verified_rows = [traj for i, traj in enumerate(trajectories) if i not in blocked_indices]
    registry = _load_registry_snapshot(registry_snapshot_path)
    novelty_report = compute_novelty_report(verified_rows, registry).to_dict()
    (bundle_dir / "novelty_report.json").write_text(json.dumps(novelty_report, indent=2))

    # Non-blocking quality signal: verified rows whose repair passed by deleting a
    # hardware/architecture guard. These kernels still passed hardware validation (so they
    # are not blocked), but the pattern is surfaced for review / reward down-weighting.
    guard_removed = [
        (traj.get("metadata") or {}).get("prompt_meta", {}).get("task_id")
        for traj in verified_rows
        if trajectory_removed_guard(traj)
    ]

    manifest = build_manifest(trajectories=trajectories, dataset_version=dataset_version, bundle_dir=bundle_dir)
    manifest["blocked_rows"] = len(blocked)
    manifest["passed"] = len(blocked) == 0
    manifest["repair_guard_removed_rows"] = len(guard_removed)
    if guard_removed:
        manifest["repair_guard_removed_task_ids"] = [t for t in guard_removed if t][:50]
    # Duplicates don't fail the gate — decontamination blocks eval leakage, novelty
    # only feeds reward accounting (novel_verified_rows), per issue #9's design.
    manifest["novelty"] = novelty_report

    manifest_path = bundle_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))

    if blocked:
        (bundle_dir / "release_gate_blocked.json").write_text(json.dumps(blocked[:50], indent=2))
        raise ValueError(f"release gate failed: {len(blocked)} rows blocked (see release_gate_blocked.json)")

    return manifest
