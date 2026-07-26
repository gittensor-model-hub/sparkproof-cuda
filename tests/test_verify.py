import json
from pathlib import Path

import pytest

from sparkproof.bundle import write_bundle
from sparkproof.hashing import sha256_file
from sparkproof.manifest import build_manifest
from sparkproof.policy import (
    GATEWAY,
    allowed_teachers_manifest,
    validate_openrouter_trajectory,
)
from sparkproof.hashing import (
    canonical_json_bytes,
    dataset_attestation_nonce,
    sha256_hex,
    verified_sample_leaf_hash,
)
from sparkproof.merkle import merkle_root
from sparkproof.verify import (
    verify_bundle,
    verify_gpu_attestation,
    verify_manifest_policy,
    verify_raw_to_verified_consistency,
    verify_tdx_attestation,
    verify_trajectories_v2,
)
from tests.conftest_helpers import TEST_GEN_CONFIG, make_trajectory


def _verified_v2(provider: str, model: str, *, prompt: str = "2+2?") -> dict:
    traj = make_trajectory(provider, model, prompt=prompt)
    traj["sparkproof_validation"] = {
        "passed": True,
        "triton_version": "3.7.1",
        "code_sha256": "d" * 64,
        "stages": ["syntax", "triton_api", "compile_execute"],
    }
    return traj


def test_verify_gpu_attestation_accepts_matching_nonce(tmp_path: Path):
    raw = [make_trajectory("anthropic", "claude-fable-5")]
    (tmp_path / "trajectories_raw.jsonl").write_text(json.dumps(raw[0]) + "\n")
    manifest = {"prompts_sha256": "prompts-hash", "gpu_profile": {}}
    nonce = dataset_attestation_nonce("prompts-hash", sha256_hex(canonical_json_bytes(raw)))
    (tmp_path / "gpu_attestation.json").write_text(json.dumps({"passed": True, "nonce": nonce, "gpu_profile": {}}))

    assert verify_gpu_attestation(tmp_path, manifest) == []


def test_verify_gpu_attestation_flags_swapped_trajectories_raw(tmp_path: Path):
    raw = [make_trajectory("anthropic", "claude-fable-5")]
    manifest = {"prompts_sha256": "prompts-hash", "gpu_profile": {}}
    nonce = dataset_attestation_nonce("prompts-hash", sha256_hex(canonical_json_bytes(raw)))
    (tmp_path / "gpu_attestation.json").write_text(json.dumps({"passed": True, "nonce": nonce, "gpu_profile": {}}))
    # trajectories_raw.jsonl written AFTER attestation, with different content than
    # what the nonce was bound to — must be flagged, not silently accepted.
    swapped = [make_trajectory("openai", "gpt-5.6")]
    (tmp_path / "trajectories_raw.jsonl").write_text(json.dumps(swapped[0]) + "\n")

    issues = verify_gpu_attestation(tmp_path, manifest)
    assert any("nonce" in issue for issue in issues)


def test_verify_local_bundle_with_allow_unattested(tmp_path: Path):
    trajectories = [make_trajectory("anthropic", "claude-fable-5"), make_trajectory("openai", "gpt-5.6")]
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"prompt": "2+2?"}) + "\n")
    prompts_sha256 = sha256_file(str(prompts))
    manifest = build_manifest(
        trajectories,
        prompts_sha256=prompts_sha256,
        openrouter_generation_config=TEST_GEN_CONFIG,
    ).to_dict()
    bundle_dir = tmp_path / "bundle"
    write_bundle(out_dir=bundle_dir, trajectories=trajectories, manifest=manifest, prompts_path=prompts)

    report = verify_bundle(bundle_dir, require_gpu_attestation=False)
    assert report["verified"] is True
    assert report["issues"] == []
    assert report["gateway"] == GATEWAY


def test_verify_bundle_checks_pinned_preferences(tmp_path: Path):
    trajectories = [make_trajectory("anthropic", "claude-fable-5"), make_trajectory("openai", "gpt-5.6")]
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text(json.dumps({"prompt": "2+2?"}) + "\n")
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    pref_path = bundle_dir / "preferences.jsonl"
    pref_path.write_text(
        json.dumps({"prompt": "p", "chosen": "good", "rejected": "bad", "metadata": {"pair_type": "correctness"}})
        + "\n",
        encoding="utf-8",
    )
    manifest = build_manifest(
        trajectories,
        prompts_sha256=sha256_file(str(prompts)),
        openrouter_generation_config=TEST_GEN_CONFIG,
        preferences_sha256=sha256_file(str(pref_path)),
    ).to_dict()
    write_bundle(out_dir=bundle_dir, trajectories=trajectories, manifest=manifest, prompts_path=prompts)
    assert manifest["preferences_sha256"]

    # Matching pin verifies.
    assert verify_bundle(bundle_dir, require_gpu_attestation=False)["verified"] is True

    # Tampered preferences.jsonl is caught (tamper-evident like prompts.jsonl).
    pref_path.write_text("tampered\n", encoding="utf-8")
    report = verify_bundle(bundle_dir, require_gpu_attestation=False)
    assert not report["verified"]
    assert any("preferences.jsonl sha256" in issue for issue in report["issues"])

    # Pinned but missing is caught too.
    pref_path.unlink()
    report = verify_bundle(bundle_dir, require_gpu_attestation=False)
    assert any("preferences.jsonl is missing" in issue for issue in report["issues"])


def test_verify_rejects_wrong_model(tmp_path: Path):
    trajectories = [make_trajectory("openai", "gpt-5")]
    manifest = {
        "version": "sparkproof-1",
        "generator_version": "0.2.0",
        "gateway": GATEWAY,
        "allowed_teachers": allowed_teachers_manifest(),
        "openrouter_generation_config": TEST_GEN_CONFIG,
        "sample_count": 1,
        "merkle_root": "0" * 64,
        "prompts_sha256": "abc",
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    bundle_dir = tmp_path / "bad"
    write_bundle(out_dir=bundle_dir, trajectories=trajectories, manifest=manifest)
    report = verify_bundle(bundle_dir, require_gpu_attestation=False)
    assert report["verified"] is False


def test_verify_rejects_direct_api_trajectory(tmp_path: Path):
    record = make_trajectory("anthropic", "claude-fable-5")
    record["gateway"] = "direct"
    with pytest.raises(ValueError, match="gateway"):
        validate_openrouter_trajectory(record)


def _sparkproof2_manifest(**overrides):
    base = {
        "version": "sparkproof-2",
        "gateway": "openrouter",
        "allowed_teachers": allowed_teachers_manifest("openrouter"),
        "dataset_kind": "triton-3.7.1-blackwell",
        "gpu_profile": {"family": "blackwell", "gpu_architecture": "blackwell"},
        "gpu_architecture": "blackwell",
    }
    base.update(overrides)
    return base


def test_verify_tdx_attestation_grandfathers_legacy_without_tdx_key(tmp_path: Path):
    (tmp_path / "gpu_attestation.json").write_text(json.dumps({"passed": True, "nonce": "a" * 64}))
    assert verify_tdx_attestation(tmp_path, production=True) == []


def test_verify_tdx_attestation_rejects_explicit_null_tdx(tmp_path: Path):
    (tmp_path / "gpu_attestation.json").write_text(json.dumps({"passed": True, "nonce": "a" * 64, "tdx": None}))
    issues = verify_tdx_attestation(tmp_path, production=True)
    assert any("tdx required" in issue for issue in issues)


def test_verify_tdx_attestation_accepts_bound_quote(tmp_path: Path):
    import base64

    from sparkproof.gpu.tdx import _TDX_REPORT_DATA_OFFSET, tdx_report_data

    nonce = "b" * 64
    report = tdx_report_data(nonce)
    quote = b"\x00" * _TDX_REPORT_DATA_OFFSET + report + b"\x00" * 128
    (tmp_path / "gpu_attestation.json").write_text(
        json.dumps(
            {
                "passed": True,
                "nonce": nonce,
                "tdx": {
                    "quote_b64": base64.b64encode(quote).decode(),
                    "report_data": report.hex(),
                },
            }
        )
    )
    assert verify_tdx_attestation(tmp_path, production=True) == []


def test_verify_tdx_attestation_rejects_forged_json_report_data(tmp_path: Path):
    """Genuine quote for nonce A + JSON report_data for nonce B must fail."""
    import base64

    from sparkproof.gpu.tdx import _TDX_REPORT_DATA_OFFSET, tdx_report_data

    nonce_a = "a" * 64
    nonce_b = "b" * 64
    quote = b"\x00" * _TDX_REPORT_DATA_OFFSET + tdx_report_data(nonce_a) + b"\x00" * 128
    (tmp_path / "gpu_attestation.json").write_text(
        json.dumps(
            {
                "passed": True,
                "nonce": nonce_b,
                "tdx": {
                    "quote_b64": base64.b64encode(quote).decode(),
                    "report_data": tdx_report_data(nonce_b).hex(),
                },
            }
        )
    )
    issues = verify_tdx_attestation(tmp_path, production=True)
    assert any("REPORTDATA" in i or "report_data" in i for i in issues)


def test_verify_tdx_attestation_rejects_json_sidecar_mismatch(tmp_path: Path):
    import base64

    from sparkproof.gpu.tdx import _TDX_REPORT_DATA_OFFSET, tdx_report_data

    nonce = "c" * 64
    quote = b"\x00" * _TDX_REPORT_DATA_OFFSET + tdx_report_data(nonce) + b"\x00" * 128
    (tmp_path / "gpu_attestation.json").write_text(
        json.dumps(
            {
                "passed": True,
                "nonce": nonce,
                "tdx": {
                    "quote_b64": base64.b64encode(quote).decode(),
                    "report_data": tdx_report_data("d" * 64).hex(),
                },
            }
        )
    )
    issues = verify_tdx_attestation(tmp_path, production=True)
    assert any("JSON" in i or "report_data" in i for i in issues)


def test_verify_manifest_policy_accepts_blackwell():
    issues = verify_manifest_policy(_sparkproof2_manifest())
    assert not any("gpu_architecture" in i for i in issues)


def test_verify_manifest_policy_accepts_hopper_h100():
    manifest = _sparkproof2_manifest(
        gpu_profile={"family": "hopper", "gpu_architecture": "hopper-h100"},
        gpu_architecture="hopper-h100",
    )
    issues = verify_manifest_policy(manifest)
    assert not any("gpu_architecture" in i for i in issues)


def test_verify_manifest_policy_rejects_unsupported_architecture():
    manifest = _sparkproof2_manifest(
        gpu_profile={"family": "ampere", "gpu_architecture": "ampere-a100"},
        gpu_architecture="ampere-a100",
    )
    issues = verify_manifest_policy(manifest)
    assert any("gpu_architecture" in i for i in issues)


def test_verify_manifest_policy_rejects_missing_architecture():
    manifest = _sparkproof2_manifest(gpu_profile={}, gpu_architecture=None)
    issues = verify_manifest_policy(manifest)
    assert any("gpu_architecture" in i for i in issues)


def test_verify_manifest_policy_reads_architecture_from_gpu_profile_fallback():
    # Older callers might only set gpu_profile.gpu_architecture without the
    # top-level manifest field — still accepted via fallback.
    manifest = _sparkproof2_manifest(gpu_architecture=None, gpu_profile={"gpu_architecture": "hopper-h200"})
    issues = verify_manifest_policy(manifest)
    assert not any("gpu_architecture" in i for i in issues)


def test_verify_bundle_fails_closed_on_malformed_manifest(tmp_path: Path):
    """An adversarial/corrupt manifest must yield verified=False, never crash the verifier."""
    (tmp_path / "manifest.json").write_text("{ this is not valid json")
    (tmp_path / "trajectories.jsonl").write_text(json.dumps(make_trajectory("anthropic", "claude-fable-5")) + "\n")
    report = verify_bundle(tmp_path, require_gpu_attestation=False)
    assert report["verified"] is False
    assert any("invalid json" in i.lower() for i in report["issues"])


def test_verify_bundle_fails_closed_on_manifest_missing_keys(tmp_path: Path):
    """A sparkproof-2 manifest missing required keys is rejected, not a KeyError crash."""
    (tmp_path / "manifest.json").write_text(json.dumps({"version": "sparkproof-2"}))
    (tmp_path / "trajectories.jsonl").write_text(json.dumps(_verified_v2("anthropic", "claude-fable-5")) + "\n")
    report = verify_bundle(tmp_path, require_gpu_attestation=False)
    assert report["verified"] is False  # and no exception was raised


def test_verify_trajectories_v2_detects_tampered_committed_field():
    """Mutating a Merkle-committed field after proving must fail verification."""
    traj = _verified_v2("anthropic", "claude-fable-5", prompt="write add kernel")
    manifest = _sparkproof2_manifest(sample_count=1, merkle_root=merkle_root([verified_sample_leaf_hash(traj)]))
    assert verify_trajectories_v2([traj], manifest) == []

    tampered = dict(traj)
    tampered["response"] = "MUTATED after proving"
    issues = verify_trajectories_v2([tampered], manifest)
    assert any("merkle_root mismatch" in i for i in issues)


def test_raw_to_verified_flags_injected_row(tmp_path: Path):
    """A verified row with no matching passing raw row is post-proof injection."""
    raw = [
        _verified_v2("anthropic", "claude-fable-5", prompt="task-a"),
        _verified_v2("openai", "gpt-5.6-sol", prompt="task-b"),
    ]
    (tmp_path / "trajectories_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    reports = [{"index": 0, "validation": {"passed": True}}, {"index": 1, "validation": {"passed": True}}]
    (tmp_path / "validation_report.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reports))
    manifest = {"raw_sample_count": 2}

    # Honest bundle: verified rows are exactly the passing raw rows.
    assert verify_raw_to_verified_consistency(tmp_path, manifest, raw) == []

    injected = dict(raw[0])
    injected["response"] = "INJECTED after validation"
    issues = verify_raw_to_verified_consistency(tmp_path, manifest, raw + [injected])
    assert any("inject" in i.lower() or "does not match" in i.lower() for i in issues)


def test_raw_to_verified_flags_dropped_passing_row(tmp_path: Path):
    """A passing raw row missing from the verified set is flagged (silent drop / swap)."""
    raw = [
        _verified_v2("anthropic", "claude-fable-5", prompt="task-a"),
        _verified_v2("openai", "gpt-5.6-sol", prompt="task-b"),
    ]
    (tmp_path / "trajectories_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    reports = [{"index": 0, "validation": {"passed": True}}, {"index": 1, "validation": {"passed": True}}]
    (tmp_path / "validation_report.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reports))
    manifest = {"raw_sample_count": 2}

    issues = verify_raw_to_verified_consistency(tmp_path, manifest, [raw[0]])
    assert any("no matching verified row" in i for i in issues)


def test_raw_to_verified_flags_row_count_inflation(tmp_path: Path):
    """CORR-3: duplicating one passing row N times must be rejected as inflation."""
    raw = [
        _verified_v2("anthropic", "claude-fable-5", prompt="task-a"),
        _verified_v2("openai", "gpt-5.6-sol", prompt="task-b"),
    ]
    (tmp_path / "trajectories_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
    reports = [{"index": 0, "validation": {"passed": True}}, {"index": 1, "validation": {"passed": True}}]
    (tmp_path / "validation_report.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reports))
    manifest = {"raw_sample_count": 2}

    # Honest 1:1 multiset passes.
    assert verify_raw_to_verified_consistency(tmp_path, manifest, raw) == []

    # Three copies of a row that only passed once → inflation.
    inflated = [raw[0], dict(raw[0]), dict(raw[0]), raw[1]]
    issues = verify_raw_to_verified_consistency(tmp_path, manifest, inflated)
    assert any("inflation" in i.lower() for i in issues)
