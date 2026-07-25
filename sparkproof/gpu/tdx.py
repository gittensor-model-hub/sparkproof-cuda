"""Intel TDX measured-VM attestation for dataset-generation bundles.

Binds the SparkProof validation pipeline (userland + kernel) to the same
dataset-bound nonce as GPU CC attestation, so validators can trust the
measured guest — not just the GPU — ran the release gate.
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

# TDX quote v4 layout: 48-byte header + 584-byte TD report body; REPORTDATA is
# the final 64 bytes of the body; MRTD follows earlier fixed fields.
_TDX_QUOTE_HEADER_LEN = 48
_TDX_BODY_LEN = 584
_TDX_REPORT_DATA_OFFSET = _TDX_QUOTE_HEADER_LEN + _TDX_BODY_LEN - 64
_TDX_MRTD_OFFSET = _TDX_QUOTE_HEADER_LEN + 16 + 48 + 48 + 8 + 8 + 8

DEFAULT_TSM_REPORT_PATH = Path("/sys/kernel/config/tsm/report/sparkproof")

# Known-good SparkProof-enclave MRTD (guest measurement) allow-list. Empty by
# default: strict verification fails closed until an operator provisions the
# measurement(s) of the audited SparkProof TDX guest image.
_MRTD_ALLOWLIST_ENV = "SPARKPROOF_TDX_MRTD_ALLOWLIST"
_MRTD_POLICY_PATH_ENV = "SPARKPROOF_TDX_MRTD_ALLOWLIST_PATH"
_DEFAULT_MRTD_POLICY = Path(__file__).resolve().parents[2] / "policies" / "tdx_mrtd_allowlist.json"


def tdx_report_data(nonce_hex: str) -> bytes:
    """64-byte TDX REPORTDATA for a dataset nonce: sha256 bytes + zero padding."""
    digest = bytes.fromhex(nonce_hex)
    if len(digest) > 64:
        raise ValueError("nonce too long for TDX report data (max 64 bytes)")
    return digest.ljust(64, b"\x00")


def extract_report_data_from_quote(quote_b64: str) -> str | None:
    """Hex REPORTDATA sliced from a TDX quote — never trust JSON ``report_data`` alone."""
    try:
        quote = base64.b64decode(quote_b64, validate=False)
    except Exception:
        return None
    if len(quote) < _TDX_REPORT_DATA_OFFSET + 64:
        return None
    return quote[_TDX_REPORT_DATA_OFFSET : _TDX_REPORT_DATA_OFFSET + 64].hex()


def extract_mrtd_from_quote(quote_b64: str) -> str | None:
    """Hex MRTD (guest measurement) sliced from a TDX quote, or None if unparseable."""
    try:
        quote = base64.b64decode(quote_b64, validate=False)
    except Exception:
        return None
    if len(quote) < _TDX_MRTD_OFFSET + 48:
        return None
    return quote[_TDX_MRTD_OFFSET : _TDX_MRTD_OFFSET + 48].hex()


def _normalize_mrtd(value: str) -> str:
    value = value.strip().lower()
    if value.startswith("0x"):
        value = value[2:]
    return value


def expected_tdx_mrtds(policy_path: Path | None = None) -> set[str]:
    """Allow-list of known-good SparkProof-enclave MRTD measurements.

    Sourced from the ``SPARKPROOF_TDX_MRTD_ALLOWLIST`` env var (comma/space
    separated hex) and a JSON policy file (a list of hex strings, or an object
    with an ``mrtds`` list). Empty by default — strict verification fails closed
    until provisioned.
    """
    allow: set[str] = set()
    for token in re.split(r"[,\s]+", os.environ.get(_MRTD_ALLOWLIST_ENV, "")):
        if token.strip():
            allow.add(_normalize_mrtd(token))
    path = policy_path or Path(os.environ.get(_MRTD_POLICY_PATH_ENV) or _DEFAULT_MRTD_POLICY)
    if path.exists():
        try:
            data = json.loads(path.read_text())
        except ValueError:
            data = None
        entries = data.get("mrtds") if isinstance(data, dict) else data
        if isinstance(entries, list):
            for entry in entries:
                if isinstance(entry, str) and entry.strip():
                    allow.add(_normalize_mrtd(entry))
    return allow


def verify_tdx_measurement(quote_b64: str, *, allowlist: set[str] | None = None) -> list[str]:
    """Check the quote's MRTD against the SparkProof-enclave allow-list (fail closed).

    Returns a non-empty issue list when no allow-list is configured, the MRTD
    cannot be extracted, or the MRTD is not a known-good SparkProof measurement.
    """
    allow = allowlist if allowlist is not None else expected_tdx_mrtds()
    if not allow:
        return [
            f"no TDX MRTD allow-list configured — set {_MRTD_ALLOWLIST_ENV} or "
            "policies/tdx_mrtd_allowlist.json to the known-good SparkProof-enclave measurement(s)"
        ]
    mrtd = extract_mrtd_from_quote(quote_b64)
    if mrtd is None:
        return ["tdx quote too short or unparseable to extract MRTD"]
    if _normalize_mrtd(mrtd) not in allow:
        return [
            f"tdx MRTD {mrtd} is not in the SparkProof-enclave allow-list — "
            "quote came from an unrecognized measured guest"
        ]
    return []


def tdx_quote(nonce_hex: str, report_path: Path | None = None) -> dict | None:
    """Capture an Intel TDX quote binding `nonce_hex`, or None without TDX/TSM."""
    node = report_path or Path(os.environ.get("SPARKPROOF_TSM_REPORT_PATH") or DEFAULT_TSM_REPORT_PATH)
    created = False
    try:
        if not node.is_dir():
            node.mkdir()
            created = True
        (node / "inblob").write_bytes(tdx_report_data(nonce_hex))
        quote = (node / "outblob").read_bytes()
        provider = (node / "provider").read_text().strip() if (node / "provider").exists() else ""
    except OSError:
        return None
    finally:
        if created:
            try:
                node.rmdir()
            except OSError:
                pass
    if len(quote) < _TDX_REPORT_DATA_OFFSET + 64:
        return None
    return {
        "provider": provider,
        "quote_b64": base64.b64encode(quote).decode(),
        "report_data": quote[_TDX_REPORT_DATA_OFFSET : _TDX_REPORT_DATA_OFFSET + 64].hex(),
        "mrtd": quote[_TDX_MRTD_OFFSET : _TDX_MRTD_OFFSET + 48].hex(),
    }


def verify_tdx_quote(quote_b64: str, pccs_url: str | None = None) -> dict:
    """DCAP-verify a TDX quote via Intel PCS (validator-side)."""
    try:
        import dcap_qvl
    except ImportError:
        return {"verified": False, "status": "dcap-qvl not installed", "advisory_ids": []}

    import asyncio

    try:
        quote = base64.b64decode(quote_b64)
        report = asyncio.run(dcap_qvl.get_collateral_and_verify(quote, pccs_url))
    except Exception as exc:
        return {"verified": False, "status": f"verification error: {exc}", "advisory_ids": []}
    return {
        "verified": report.status == "UpToDate" and not report.advisory_ids,
        "status": report.status,
        "advisory_ids": list(report.advisory_ids),
    }
