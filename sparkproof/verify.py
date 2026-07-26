"""Verify SparkProof dataset bundles (OpenRouter xhigh + Blackwell GPU CC)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from sparkproof.gpu.architecture import SUPPORTED_ARCHITECTURES
from sparkproof.hashing import (
    canonical_json_bytes,
    dataset_attestation_nonce,
    sample_leaf_hash,
    sha256_file,
    sha256_hex,
    verified_sample_leaf_hash,
)
from sparkproof.manifest import build_manifest, build_manifest_v2
from sparkproof.merkle import merkle_root
from sparkproof.gateways import ALLOWED_GATEWAYS
from sparkproof.policy import (
    ALLOWED_MODELS,
    GENERATOR_VERSION,
    REQUIRED_REASONING_EFFORT,
    allowed_teachers_manifest,
    validate_gateway_trajectory,
    validate_provider_model,
)
from sparkproof.teacher_request import manifest_generation_config, verify_request_sha256


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _load_trajectories(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def verify_manifest_policy(manifest: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    version = manifest.get("version")
    if version not in {"sparkproof-1", "sparkproof-2"}:
        issues.append(f"unsupported manifest version: {version!r}")
        return issues
    if manifest.get("gateway") not in ALLOWED_GATEWAYS:
        issues.append(f"gateway must be one of {sorted(ALLOWED_GATEWAYS)!r}, got {manifest.get('gateway')!r}")
    allowed = manifest.get("allowed_teachers") or []
    expected = allowed_teachers_manifest(manifest.get("gateway", "openrouter"))
    if allowed != expected:
        issues.append(f"allowed_teachers mismatch: {allowed!r}")
    if version == "sparkproof-2":
        if manifest.get("dataset_kind") != "triton-3.7.1-blackwell":
            issues.append(f"unexpected dataset_kind: {manifest.get('dataset_kind')!r}")
        gpu = manifest.get("gpu_profile") or {}
        gpu_architecture = manifest.get("gpu_architecture") or gpu.get("gpu_architecture")
        if gpu_architecture is None and gpu.get("family") == "blackwell":
            # Legacy manifest predating the gpu_architecture field (before Hopper
            # support existed, every accepted bundle was Blackwell) — the older
            # "family" field is still evidence enough to default, not reject.
            gpu_architecture = "blackwell"
        if gpu_architecture not in SUPPORTED_ARCHITECTURES:
            issues.append(
                f"gpu_architecture must be one of {sorted(SUPPORTED_ARCHITECTURES)!r}, got {gpu_architecture!r}"
            )
    issues.extend(verify_generation_config(manifest))
    return issues


def verify_generation_config(manifest: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    try:
        gen = manifest_generation_config(manifest)
    except ValueError:
        issues.append("missing generation_config in manifest")
        return issues
    if gen.get("reasoning_effort") != REQUIRED_REASONING_EFFORT:
        issues.append(
            f"generation_config.reasoning_effort must be {REQUIRED_REASONING_EFFORT!r}, "
            f"got {gen.get('reasoning_effort')!r}"
        )
    for teacher in manifest.get("allowed_teachers") or []:
        if teacher.get("reasoning_effort") != REQUIRED_REASONING_EFFORT:
            issues.append(
                f"allowed_teacher {teacher.get('provider')!r} missing reasoning_effort={REQUIRED_REASONING_EFFORT!r}"
            )
    return issues


def verify_trajectory_request_hashes(trajectories: list[dict[str, Any]], manifest: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    try:
        gen = manifest_generation_config(manifest)
    except ValueError:
        issues.append("missing generation_config in manifest")
        return issues
    for i, record in enumerate(trajectories):
        try:
            verify_request_sha256(record, gen)
        except ValueError as e:
            issues.append(f"trajectory[{i}]: {e}")
    return issues


def verify_trajectories_v2(trajectories: list[dict[str, Any]], manifest: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if len(trajectories) != manifest.get("sample_count"):
        issues.append(
            f"sample_count mismatch: manifest={manifest.get('sample_count')} trajectories={len(trajectories)}"
        )

    leaves = []
    for i, record in enumerate(trajectories):
        try:
            validate_provider_model(record["provider"], record["model"])
            validate_gateway_trajectory(record)
            validation = record.get("sparkproof_validation")
            if not validation or not validation.get("passed"):
                issues.append(f"trajectory[{i}]: missing sparkproof_validation.passed")
            leaves.append(verified_sample_leaf_hash(record))
        except (ValueError, KeyError, TypeError) as e:
            # A malformed/adversarial row must fail closed (its leaf is skipped, so
            # the Merkle root mismatches) — never crash the verifier.
            issues.append(f"trajectory[{i}]: {e}")

    root = merkle_root(leaves)
    if root != manifest.get("merkle_root"):
        issues.append(f"merkle_root mismatch: expected {manifest.get('merkle_root')} got {root}")
    return issues


def verify_tdx_attestation(bundle_dir: Path, *, production: bool = True) -> list[str]:
    """Require Intel TDX quote bound to the dataset attestation nonce (production)."""
    if not production:
        return []
    path = bundle_dir / "gpu_attestation.json"
    if not path.exists():
        return []
    try:
        att = json.loads(path.read_text())
    except ValueError as e:
        return [f"gpu_attestation.json is not valid JSON: {e}"]
    if not isinstance(att, dict):
        return ["gpu_attestation.json must be a JSON object"]
    if "tdx" not in att:
        return []  # legacy bundle predating TDX requirement
    tdx = att.get("tdx")
    if not tdx:
        return [
            "gpu_attestation.tdx required for production dataset bundles — "
            "regenerate on an Intel TDX guest (provision configfs-tsm; see SparkProof README)"
        ]
    nonce = att.get("nonce") or (att.get("claims") or {}).get("eat_nonce") or ""
    if not nonce:
        return ["gpu_attestation.tdx present but dataset nonce missing"]
    from sparkproof.gpu.tdx import extract_report_data_from_quote, tdx_report_data

    quote_b64 = tdx.get("quote_b64") or ""
    if not quote_b64:
        return ["gpu_attestation.tdx missing quote_b64"]

    # Binding must come from quote bytes (DCAP-verified online). JSON report_data
    # alone is miner-editable and must not rebind a genuine quote to another nonce.
    quote_report_data = extract_report_data_from_quote(quote_b64)
    if quote_report_data is None:
        return ["gpu_attestation.tdx quote_b64 is too short or unparseable to extract REPORTDATA"]
    expected = tdx_report_data(nonce).hex()
    if quote_report_data.lower() != expected:
        return [
            "gpu_attestation.tdx quote REPORTDATA does not match dataset attestation nonce — "
            "TDX quote is not bound to this bundle's trajectories_raw archive"
        ]
    json_report_data = str(tdx.get("report_data") or "").lower()
    if json_report_data and json_report_data != quote_report_data.lower():
        return [
            "gpu_attestation.tdx report_data JSON does not match REPORTDATA inside quote_b64 — "
            "possible post-hoc rebinding of a genuine quote"
        ]
    return []


def verify_gpu_attestation(bundle_dir: Path, manifest: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    path = bundle_dir / "gpu_attestation.json"
    if not path.exists():
        issues.append("missing gpu_attestation.json (required for sparkproof-2)")
        return issues
    try:
        att = json.loads(path.read_text())
    except ValueError as e:
        return [f"gpu_attestation.json is not valid JSON: {e}"]
    if not isinstance(att, dict):
        return ["gpu_attestation.json must be a JSON object"]
    if not att.get("passed"):
        issues.append("gpu_attestation.passed is false")
    token_sha = att.get("token_sha256") or ""
    if manifest.get("attestation_hash") and token_sha != manifest.get("attestation_hash"):
        issues.append("manifest.attestation_hash does not match gpu_attestation.token_sha256")
    gpu = att.get("gpu_profile") or {}
    manifest_gpu = manifest.get("gpu_profile") or {}
    for key in ("family", "profile", "name"):
        if gpu.get(key) != manifest_gpu.get(key):
            issues.append(f"gpu_profile.{key} mismatch between manifest and gpu_attestation")

    # Bundles from before nonce-binding was added won't have this field — only a
    # mismatch (not its absence) proves trajectories_raw.jsonl was swapped after
    # attestation, so absence alone isn't flagged as an issue.
    actual_nonce = att.get("nonce") or (att.get("claims") or {}).get("eat_nonce") or ""
    raw_path = bundle_dir / "trajectories_raw.jsonl"
    if actual_nonce and raw_path.exists():
        raw = _load_trajectories(raw_path)
        expected_nonce = dataset_attestation_nonce(
            manifest.get("prompts_sha256") or "", sha256_hex(canonical_json_bytes(raw))
        )
        if actual_nonce != expected_nonce:
            issues.append(
                "gpu_attestation nonce does not match this bundle's prompts_sha256 + "
                "trajectories_raw.jsonl content — trajectories_raw.jsonl may have been "
                "modified after attestation"
            )
    return issues


def verify_trajectories(trajectories: list[dict[str, Any]], manifest: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if len(trajectories) != manifest.get("sample_count"):
        issues.append(
            f"sample_count mismatch: manifest={manifest.get('sample_count')} trajectories={len(trajectories)}"
        )

    leaves = []
    for i, record in enumerate(trajectories):
        try:
            validate_provider_model(record["provider"], record["model"])
            validate_gateway_trajectory(record)
            if record["provider"] not in ALLOWED_MODELS:
                issues.append(f"trajectory[{i}]: unsupported provider {record['provider']!r}")
            leaves.append(sample_leaf_hash(record))
        except (ValueError, KeyError, TypeError) as e:
            # Fail closed on malformed rows: skip the leaf (root will mismatch)
            # rather than crashing the verifier on adversarial input.
            issues.append(f"trajectory[{i}]: {e}")

    root = merkle_root(leaves)
    if root != manifest.get("merkle_root"):
        issues.append(f"merkle_root mismatch: expected {manifest.get('merkle_root')} got {root}")
    return issues


def _trajectory_teacher_fingerprint(record: dict[str, Any]) -> tuple[Any, ...]:
    return (
        record.get("prompt"),
        record.get("response"),
        record.get("provider"),
        record.get("model"),
        record.get("request_sha256"),
        record.get("gateway"),
        record.get("gateway_model") or record.get("openrouter_model"),
    )


def verify_pinned_generator(manifest: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    if manifest.get("generator_version") != GENERATOR_VERSION:
        issues.append(
            f"generator_version must be {GENERATOR_VERSION!r} "
            f"(got {manifest.get('generator_version')!r}) — bundle was not produced by the pinned SparkProof release"
        )
    return issues


def verify_production_artifacts(bundle_dir: Path) -> list[str]:
    issues: list[str] = []
    for name in (
        "manifest.json",
        "prompts.jsonl",
        "trajectories.jsonl",
        "trajectories_raw.jsonl",
        "validation_report.jsonl",
        "gpu_attestation.json",
    ):
        if not (bundle_dir / name).exists():
            issues.append(f"missing production artifact: {name}")
    return issues


def verify_raw_to_verified_consistency(
    bundle_dir: Path,
    manifest: dict[str, Any],
    verified: list[dict[str, Any]],
) -> list[str]:
    """Ensure verified rows are an unmodified multiset of the attested raw archive."""
    issues: list[str] = []
    raw_path = bundle_dir / "trajectories_raw.jsonl"
    report_path = bundle_dir / "validation_report.jsonl"
    if not raw_path.exists() or not report_path.exists():
        return issues

    raw = _load_trajectories(raw_path)
    reports = _load_trajectories(report_path)
    expected_raw = manifest.get("raw_sample_count")
    if expected_raw is not None and len(raw) != expected_raw:
        issues.append(f"raw_sample_count mismatch: manifest={expected_raw} trajectories_raw.jsonl={len(raw)}")
    if len(reports) != len(raw):
        issues.append(
            f"validation_report.jsonl row count ({len(reports)}) does not match trajectories_raw.jsonl ({len(raw)})"
        )

    passing_indices: list[int] = []
    for report in reports:
        idx = report.get("index")
        if idx is None or idx < 0 or idx >= len(raw):
            issues.append(f"validation report index out of range: {idx!r}")
            continue
        if report.get("validation", {}).get("passed"):
            passing_indices.append(idx)

    verified_fps = {_trajectory_teacher_fingerprint(row) for row in verified}
    for idx in passing_indices:
        fp = _trajectory_teacher_fingerprint(raw[idx])
        if fp not in verified_fps:
            issues.append(
                f"raw trajectory[{idx}] passed validation but no matching verified row — "
                "verified trajectories may have been modified after proving"
            )

    # Hoisted out of the loop below: rebuilding this set per verified row was O(n^2).
    passing_fps = {_trajectory_teacher_fingerprint(raw[idx]) for idx in passing_indices}
    for i, row in enumerate(verified):
        if _trajectory_teacher_fingerprint(row) not in passing_fps:
            issues.append(
                f"verified trajectory[{i}] does not match any passing raw archive row — "
                "miner may have injected or altered rows after validation"
            )

    # Multiplicity: a verified fingerprint may appear at most as many times as it
    # passed validation in the raw archive. The set checks above accept N duplicates
    # of a single passing row, which would inflate sample_count — reject that here.
    passing_counts = Counter(_trajectory_teacher_fingerprint(raw[idx]) for idx in passing_indices)
    verified_counts = Counter(_trajectory_teacher_fingerprint(row) for row in verified)
    for fp, vcount in verified_counts.items():
        pcount = passing_counts.get(fp, 0)
        if pcount and vcount > pcount:
            issues.append(
                f"verified set contains {vcount} copies of a trajectory that passed validation "
                f"only {pcount} time(s) — row-count inflation by duplicating a verified row"
            )

    return issues


def verify_bundle(
    bundle_dir: Path, *, require_gpu_attestation: bool = True, production: bool | None = None
) -> dict[str, Any]:
    manifest_path = bundle_dir / "manifest.json"
    trajectories_path = bundle_dir / "trajectories.jsonl"
    prompts_path = bundle_dir / "prompts.jsonl"

    if not manifest_path.exists() or not trajectories_path.exists():
        raise FileNotFoundError("bundle must contain manifest.json and trajectories.jsonl")

    # Fail closed on malformed/adversarial JSON rather than crashing the verifier.
    try:
        manifest = _load_json(manifest_path)
        trajectories = _load_trajectories(trajectories_path)
    except ValueError as e:
        return {
            "verified": False,
            "issues": [f"bundle contains invalid JSON: {e}"],
            "sample_count": 0,
            "merkle_root": None,
            "gateway": None,
            "manifest_version": None,
            "gpu_attested": (bundle_dir / "gpu_attestation.json").exists(),
        }
    if not isinstance(manifest, dict):
        return {
            "verified": False,
            "issues": ["manifest.json must be a JSON object"],
            "sample_count": 0,
            "merkle_root": None,
            "gateway": None,
            "manifest_version": None,
            "gpu_attested": (bundle_dir / "gpu_attestation.json").exists(),
        }
    strict_production = production if production is not None else require_gpu_attestation
    issues: list[str] = []
    issues.extend(verify_manifest_policy(manifest))
    issues.extend(verify_trajectory_request_hashes(trajectories, manifest))
    if strict_production:
        issues.extend(verify_pinned_generator(manifest))
        issues.extend(verify_production_artifacts(bundle_dir))

    if manifest.get("version") == "sparkproof-2":
        issues.extend(verify_trajectories_v2(trajectories, manifest))
        if require_gpu_attestation:
            issues.extend(verify_gpu_attestation(bundle_dir, manifest))
        if strict_production:
            issues.extend(verify_tdx_attestation(bundle_dir, production=True))
            issues.extend(verify_raw_to_verified_consistency(bundle_dir, manifest, trajectories))
        else:
            validation_report = bundle_dir / "validation_report.jsonl"
            if not validation_report.exists():
                issues.append("missing validation_report.jsonl")
            if not (bundle_dir / "trajectories_raw.jsonl").exists():
                issues.append("missing trajectories_raw.jsonl archive")
    else:
        issues.extend(verify_trajectories(trajectories, manifest))
        if require_gpu_attestation:
            issues.append("production bundles must be sparkproof-2 (run sparkproof-prove on Blackwell)")

    try:
        gen_config = manifest_generation_config(manifest)
        gateway_name = manifest.get("gateway", "openrouter")
        if manifest.get("version") == "sparkproof-2":
            recomputed = build_manifest_v2(
                trajectories,
                prompts_sha256=manifest["prompts_sha256"],
                gpu_profile=manifest["gpu_profile"],
                raw_sample_count=manifest["raw_sample_count"],
                benchmark_enabled=bool((manifest.get("validation") or {}).get("benchmark_enabled")),
                openrouter_generation_config=gen_config,
                gateway=gateway_name,
                attestation_hash=manifest.get("attestation_hash"),
            )
            stable_keys = (
                "version",
                "generator_version",
                "dataset_kind",
                "gateway",
                "allowed_teachers",
                "openrouter_generation_config",
                "sample_count",
                "raw_sample_count",
                "merkle_root",
                "prompts_sha256",
                "gpu_profile",
                "validation",
            )
        else:
            recomputed = build_manifest(
                trajectories,
                prompts_sha256=manifest["prompts_sha256"],
                openrouter_generation_config=gen_config,
                gateway=gateway_name,
            )
            stable_keys = (
                "version",
                "generator_version",
                "gateway",
                "allowed_teachers",
                "openrouter_generation_config",
                "sample_count",
                "merkle_root",
                "prompts_sha256",
            )
        recomputed_dict = recomputed.to_dict()
        for key in stable_keys:
            if recomputed_dict.get(key) != manifest.get(key):
                issues.append(f"manifest.{key} mismatch on recomputation")
    except KeyError as e:
        issues.append(f"manifest missing required key {e}")
    except (ValueError, TypeError) as e:
        issues.append(str(e))

    if prompts_path.exists():
        if sha256_file(str(prompts_path)) != manifest.get("prompts_sha256"):
            issues.append("prompts.jsonl sha256 does not match manifest.prompts_sha256")

    # Optional DPO preference file: only bundles that pin it carry the check, so
    # existing bundles are unaffected. When pinned it is tamper-evident like prompts.jsonl.
    pinned_preferences = manifest.get("preferences_sha256")
    if pinned_preferences is not None:
        preferences_path = bundle_dir / "preferences.jsonl"
        if not preferences_path.exists():
            issues.append("manifest pins preferences_sha256 but preferences.jsonl is missing")
        elif sha256_file(str(preferences_path)) != pinned_preferences:
            issues.append("preferences.jsonl sha256 does not match manifest.preferences_sha256")

    return {
        "verified": len(issues) == 0,
        "issues": issues,
        "sample_count": len(trajectories),
        "merkle_root": manifest.get("merkle_root"),
        "gateway": manifest.get("gateway"),
        "manifest_version": manifest.get("version"),
        "gpu_attested": (bundle_dir / "gpu_attestation.json").exists(),
    }
