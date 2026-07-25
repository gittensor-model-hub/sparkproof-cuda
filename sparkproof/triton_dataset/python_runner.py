"""Shared isolated Python subprocess runner for GPU validation harnesses."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Mapping


@dataclass(frozen=True)
class PythonExecution:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False

    @property
    def output(self) -> str:
        return self.stdout + self.stderr


# The code executed here is untrusted teacher/miner-generated kernel source. Any
# host environment variable whose name contains one of these fragments (or is an
# exact match below) is stripped before exec so candidate code cannot read the
# teacher-gateway API keys, HuggingFace tokens, or Bittensor wallet material out
# of os.environ and exfiltrate them. Triton/CUDA/PyTorch runtime vars never match
# these fragments, so a deny-list cannot break kernel compilation/execution.
_SECRET_ENV_FRAGMENTS = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PASSPHRASE",
    "MNEMONIC",
    "PRIVATE",
    "CREDENTIAL",
    "API_",
)
_SECRET_ENV_EXACT = frozenset(
    {
        "OPENROUTER_API_KEY",
        "YUNWU_API_KEY",
        "HF_TOKEN",
        "HF_API_TOKEN",
        "HUGGINGFACE_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "BT_WALLET_MNEMONIC",
    }
)


def _is_secret_env_name(name: str) -> bool:
    upper = name.upper()
    if upper in _SECRET_ENV_EXACT:
        return True
    return any(fragment in upper for fragment in _SECRET_ENV_FRAGMENTS)


def scrubbed_subprocess_env() -> dict[str, str]:
    """Host environment with secret-bearing variables removed.

    Used for every untrusted candidate execution so kernel code cannot read
    API keys / wallet secrets from ``os.environ``.
    """
    return {k: v for k, v in os.environ.items() if not _is_secret_env_name(k)}


def run_python_source(
    source: str,
    *,
    gpu_index: int,
    timeout: int,
    env_overrides: Mapping[str, str] | None = None,
) -> PythonExecution:
    """Run source in a temporary file with consistent CUDA isolation and cleanup."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as handle:
        handle.write(source)
        tmpfile = Path(handle.name)

    env = scrubbed_subprocess_env()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    if env_overrides:
        env.update(env_overrides)

    try:
        process = subprocess.run(
            [sys.executable, str(tmpfile)],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return PythonExecution(
            returncode=process.returncode,
            stdout=process.stdout,
            stderr=process.stderr,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return PythonExecution(returncode=-1, stdout=stdout, stderr=stderr or "TIMEOUT", timed_out=True)
    finally:
        tmpfile.unlink(missing_ok=True)
