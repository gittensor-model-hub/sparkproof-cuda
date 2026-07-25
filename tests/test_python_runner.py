"""Untrusted candidate code must not see host secrets in its subprocess env (SEC-4)."""

from __future__ import annotations

from sparkproof.triton_dataset.python_runner import (
    _is_secret_env_name,
    run_python_source,
    scrubbed_subprocess_env,
)


def test_scrubbed_env_removes_secrets_but_keeps_runtime_vars(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret")
    monkeypatch.setenv("YUNWU_API_KEY", "yn-secret")
    monkeypatch.setenv("HF_TOKEN", "hf-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    monkeypatch.setenv("BT_WALLET_MNEMONIC", "word word word")
    monkeypatch.setenv("TRITON_CACHE_DIR", "/tmp/triton")
    monkeypatch.setenv("CUDA_HOME", "/usr/local/cuda")

    env = scrubbed_subprocess_env()

    assert "OPENROUTER_API_KEY" not in env
    assert "YUNWU_API_KEY" not in env
    assert "HF_TOKEN" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "BT_WALLET_MNEMONIC" not in env
    # Runtime variables Triton/CUDA need must survive the scrub.
    assert env.get("TRITON_CACHE_DIR") == "/tmp/triton"
    assert env.get("CUDA_HOME") == "/usr/local/cuda"


def test_secret_env_name_classifier():
    assert _is_secret_env_name("OPENROUTER_API_KEY")
    assert _is_secret_env_name("some_token")
    assert _is_secret_env_name("MY_PASSWORD")
    assert _is_secret_env_name("wallet_private_key")
    assert not _is_secret_env_name("PATH")
    assert not _is_secret_env_name("CUDA_VISIBLE_DEVICES")
    assert not _is_secret_env_name("TRITON_CACHE_DIR")
    assert not _is_secret_env_name("LD_LIBRARY_PATH")


def test_run_python_source_hides_api_key_from_untrusted_code(monkeypatch):
    """End-to-end: a kernel that tries to read the gateway key sees nothing."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-leak-me")
    src = "import os; print('LEAK' if os.environ.get('OPENROUTER_API_KEY') else 'CLEAN')"
    result = run_python_source(src, gpu_index=0, timeout=60)
    assert result.returncode == 0, result.output
    assert "CLEAN" in result.output
    assert "LEAK" not in result.output
