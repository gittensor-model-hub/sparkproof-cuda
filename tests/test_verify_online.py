"""Strict online trust-anchor verification (SEC-1/2/3, SEC-TDX-1).

Exercises the production trust path: a valid NVIDIA NRAS signature plus an
Intel-DCAP-verified TDX quote bound to an allow-listed SparkProof MRTD are all
mandatory. NRAS signing uses a local EC key pair; DCAP is stubbed (dcap-qvl is
an optional, network-bound dependency).
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec

from sparkproof.gpu.tdx import _TDX_MRTD_OFFSET, _TDX_REPORT_DATA_OFFSET, tdx_report_data
from sparkproof.hashing import canonical_json_bytes, dataset_attestation_nonce, sha256_hex
from sparkproof.verify_online import verify_attestation_signature, verify_bundle_online
from tests.conftest_helpers import make_trajectory

GOOD_MRTD = "ab" * 48  # 48-byte MRTD as hex (96 chars)


class _StaticJwkClient:
    def __init__(self, public_key):
        self._public_key = public_key

    def get_signing_key_from_jwt(self, raw_jwt):
        class _Key:
            key = self._public_key

        return _Key()


@pytest.fixture(scope="module")
def keypair():
    private = ec.generate_private_key(ec.SECP384R1())
    return private, private.public_key()


def _nras_token(private_key, *, nonce: str, measres: str | None = "comparison-successful") -> str:
    claims = {
        "iss": "https://nras.attestation.nvidia.com",
        "iat": int(time.time()) - 3600,
        "exp": int(time.time()) + 3600,
        "eat_nonce": nonce,
    }
    if measres is not None:
        claims["measres"] = measres
    raw_jwt = jwt.encode(claims, private_key, algorithm="ES384", headers={"kid": "k"})
    composite = [["JWT", "outer"], {"REMOTE_GPU_CLAIMS": [["JWT", raw_jwt]]}]
    return json.dumps(composite)


def _quote_with_mrtd(nonce: str, mrtd_hex: str) -> str:
    buf = bytearray(b"\x00" * (_TDX_REPORT_DATA_OFFSET + 64))
    buf[_TDX_MRTD_OFFSET : _TDX_MRTD_OFFSET + 48] = bytes.fromhex(mrtd_hex)
    buf[_TDX_REPORT_DATA_OFFSET : _TDX_REPORT_DATA_OFFSET + 64] = tdx_report_data(nonce)
    return base64.b64encode(bytes(buf)).decode()


def _attested_bundle(
    tmp_path: Path,
    private_key,
    *,
    mrtd_hex: str = GOOD_MRTD,
    token: str | None = None,
    measres: str | None = "comparison-successful",
) -> Path:
    raw = [make_trajectory("anthropic", "claude-fable-5", prompt="add kernel")]
    (tmp_path / "trajectories_raw.jsonl").write_text(json.dumps(raw[0]) + "\n")
    (tmp_path / "trajectories.jsonl").write_text(json.dumps(raw[0]) + "\n")
    prompts_sha = "p" * 64
    (tmp_path / "manifest.json").write_text(json.dumps({"prompts_sha256": prompts_sha}))
    nonce = dataset_attestation_nonce(prompts_sha, sha256_hex(canonical_json_bytes(raw)))
    resolved_token = token if token is not None else _nras_token(private_key, nonce=nonce, measres=measres)
    (tmp_path / "gpu_attestation.json").write_text(
        json.dumps(
            {
                "passed": True,
                "token": resolved_token,
                "nonce": nonce,
                "claims": {"eat_nonce": nonce},
                "tdx": {"quote_b64": _quote_with_mrtd(nonce, mrtd_hex), "report_data": tdx_report_data(nonce).hex()},
            }
        )
    )
    return tmp_path


@pytest.fixture
def _dcap_ok(monkeypatch):
    monkeypatch.setattr(
        "sparkproof.gpu.tdx.verify_tdx_quote",
        lambda *a, **k: {"verified": True, "status": "UpToDate", "advisory_ids": []},
    )


def test_strict_online_accepts_fully_attested_bundle(tmp_path, keypair, _dcap_ok):
    private, public = keypair
    bundle = _attested_bundle(tmp_path, private)
    result = verify_bundle_online(
        bundle, jwk_client=_StaticJwkClient(public), strict=True, mrtd_allowlist={GOOD_MRTD}
    )
    assert result["verified"] is True, result["issues"]
    assert result["strict"] is True


def test_strict_online_rejects_forged_attestation_no_signature(tmp_path, keypair, _dcap_ok):
    private, public = keypair
    bundle = _attested_bundle(tmp_path, private, token="tok")  # not a real signed NRAS token
    result = verify_bundle_online(
        bundle, jwk_client=_StaticJwkClient(public), strict=True, mrtd_allowlist={GOOD_MRTD}
    )
    assert result["verified"] is False
    assert any("nras" in i.lower() for i in result["issues"])


def test_strict_online_rejects_unlisted_mrtd(tmp_path, keypair, _dcap_ok):
    private, public = keypair
    bundle = _attested_bundle(tmp_path, private, mrtd_hex="cd" * 48)
    result = verify_bundle_online(
        bundle, jwk_client=_StaticJwkClient(public), strict=True, mrtd_allowlist={GOOD_MRTD}
    )
    assert result["verified"] is False
    assert any("mrtd" in i.lower() for i in result["issues"])


def test_strict_online_fails_closed_on_empty_mrtd_allowlist(tmp_path, keypair, _dcap_ok):
    private, public = keypair
    bundle = _attested_bundle(tmp_path, private)
    result = verify_bundle_online(
        bundle, jwk_client=_StaticJwkClient(public), strict=True, mrtd_allowlist=set()
    )
    assert result["verified"] is False
    assert any("allow-list" in i.lower() for i in result["issues"])


def test_strict_online_rejects_failed_dcap(tmp_path, keypair, monkeypatch):
    private, public = keypair
    monkeypatch.setattr(
        "sparkproof.gpu.tdx.verify_tdx_quote",
        lambda *a, **k: {"verified": False, "status": "OutOfDate", "advisory_ids": ["INTEL-SA-1"]},
    )
    bundle = _attested_bundle(tmp_path, private)
    result = verify_bundle_online(
        bundle, jwk_client=_StaticJwkClient(public), strict=True, mrtd_allowlist={GOOD_MRTD}
    )
    assert result["verified"] is False
    assert any("dcap" in i.lower() for i in result["issues"])


def test_strict_online_rejects_missing_tdx(tmp_path, keypair, _dcap_ok):
    private, public = keypair
    bundle = _attested_bundle(tmp_path, private)
    att = json.loads((bundle / "gpu_attestation.json").read_text())
    att.pop("tdx")
    (bundle / "gpu_attestation.json").write_text(json.dumps(att))
    result = verify_bundle_online(
        bundle, jwk_client=_StaticJwkClient(public), strict=True, mrtd_allowlist={GOOD_MRTD}
    )
    assert result["verified"] is False
    assert any("tdx" in i.lower() for i in result["issues"])


def test_nras_signature_flags_swapped_raw_archive(tmp_path, keypair):
    """TEST-4: a token bound to nonce A over a raw archive of content B is rejected."""
    private, public = keypair
    bundle = _attested_bundle(tmp_path, private)
    # Swap the raw archive after attestation → recomputed nonce no longer matches eat_nonce.
    (bundle / "trajectories_raw.jsonl").write_text(
        json.dumps(make_trajectory("openai", "gpt-5.6-sol", prompt="different")) + "\n"
    )
    manifest = json.loads((bundle / "manifest.json").read_text())
    issues = verify_attestation_signature(bundle, manifest, jwk_client=_StaticJwkClient(public))
    assert any("nonce" in i.lower() for i in issues)


def test_strict_online_rejects_token_missing_measurement(tmp_path, keypair, _dcap_ok):
    """SEC-8: in strict mode an absent measurement claim fails closed."""
    private, public = keypair
    bundle = _attested_bundle(tmp_path, private, measres=None)
    result = verify_bundle_online(
        bundle, jwk_client=_StaticJwkClient(public), strict=True, mrtd_allowlist={GOOD_MRTD}
    )
    assert result["verified"] is False
    assert any("measurement" in i.lower() for i in result["issues"])
