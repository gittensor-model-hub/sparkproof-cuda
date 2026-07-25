"""Tests for Intel TDX helpers in SparkProof dataset attestation."""

from sparkproof.gpu.tdx import tdx_quote, tdx_report_data


def test_tdx_report_data_pads_nonce():
    nonce = "ab" * 32
    data = tdx_report_data(nonce)
    assert len(data) == 64
    assert data[:32] == bytes.fromhex(nonce)
    assert data[32:] == b"\x00" * 32


def test_extract_report_data_from_quote():
    import base64

    from sparkproof.gpu.tdx import _TDX_REPORT_DATA_OFFSET, extract_report_data_from_quote, tdx_report_data

    nonce = "cd" * 32
    quote = b"\x00" * _TDX_REPORT_DATA_OFFSET + tdx_report_data(nonce) + b"\x00" * 32
    assert extract_report_data_from_quote(base64.b64encode(quote).decode()) == tdx_report_data(nonce).hex()
    assert extract_report_data_from_quote("AAAA") is None


def test_tdx_quote_absent_without_tsm_node(tmp_path):
    assert tdx_quote("ab" * 32, report_path=tmp_path / "missing" / "tsm") is None


def test_expected_tdx_mrtds_reads_env(monkeypatch):
    from sparkproof.gpu.tdx import expected_tdx_mrtds

    monkeypatch.setenv("SPARKPROOF_TDX_MRTD_ALLOWLIST", "AABB 0xCCDD,eeff")
    got = expected_tdx_mrtds()
    assert {"aabb", "ccdd", "eeff"} <= got


def test_verify_tdx_measurement_fail_closed_and_membership():
    import base64

    from sparkproof.gpu.tdx import (
        _TDX_MRTD_OFFSET,
        _TDX_REPORT_DATA_OFFSET,
        verify_tdx_measurement,
    )

    mrtd = "11" * 48
    buf = bytearray(b"\x00" * (_TDX_REPORT_DATA_OFFSET + 64))
    buf[_TDX_MRTD_OFFSET : _TDX_MRTD_OFFSET + 48] = bytes.fromhex(mrtd)
    quote = base64.b64encode(bytes(buf)).decode()

    assert verify_tdx_measurement(quote, allowlist=set())  # empty allow-list → fail closed
    assert verify_tdx_measurement(quote, allowlist={"22" * 48})  # unlisted → issue
    assert verify_tdx_measurement(quote, allowlist={mrtd}) == []  # allow-listed → ok
