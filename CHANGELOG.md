# Changelog

All notable changes to SparkProof are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`generator_version` in published bundles tracks the SparkProof release that produced them (currently `0.3.0`).

---

## [Unreleased]

## [0.3.0] — 2026-07-26

Dataset-quality and training-signal release. It closes the validator-hack / architecture-mismatch
pattern found in the merged data (portable-code prompts + retargeting prompts to the *actual*
validating GPU + a non-blocking guard-removal flag), adds denser preference signal (DPO correctness
pairs, now sha256-pinned and attested in the manifest, plus a token-efficient diff-style repair
export), and broadens the corpus with license-gated external task seeds (KernelBook / opus / gpt-oss —
PyTorch tasks only, re-proved from scratch on attested hardware).

`generator_version` remains **0.3.0**; the bundle manifest gained an **optional, attested**
`preferences_sha256` (additive — bundles without it verify exactly as before). Package release `0.3.0`.

### Added
- **Attested preference file in the bundle** (`sparkproof-triton-generate --export-preferences`):
  correctness preference pairs can now be written into the bundle as `preferences.jsonl` and
  **sha256-pinned in the manifest** (`preferences_sha256`, carried through the Blackwell
  re-seal), so a validator re-checks them tamper-evidently like `prompts.jsonl` and they ship
  in `proof/` for the SparkDistill DPO track. The rejected side is **secret-scanned** with the
  release-gate patterns before writing, so a failing kernel that leaked an API key or host path
  never publishes. The pin is optional — existing bundles are unaffected, and the check only
  runs when a bundle carries it. (Deliberate follow-up: fold `preferences_sha256` into the
  GPU/TDX attestation nonce so the rejected side is attestation-bound, not just sha-referenced.)
- **Diff-style SFT export for repair turns** (`sparkproof-publish-dataset --repair-style diff`):
  multi-turn episodes re-emitted the whole ~100-line kernel on every repair even when <10% of lines
  changed. The new `diff` mode renders repair/optimize assistant turns as a unified diff against the
  previous attempt (keeping the `<think>` rationale), cutting repair-turn size ~23% on the current
  merged data (much more for small-diff repairs). `full` (default) is unchanged. Export-view only —
  the raw/attested `trajectories.jsonl`, `code_sha256`, and Merkle leaves keep the complete code.
- **External corpus → task seeds** (`sparkproof-import-external-tasks`): import
  [KernelBook](https://huggingface.co/datasets/GPUMODE/KernelBook),
  [opus multi-turn traces](https://huggingface.co/datasets/ppbhatt500/kernelbook-opus4.8-multiturn-traces),
  and [gpt-oss reasoning traces](https://huggingface.co/datasets/ppbhatt500/kernelbook-triton-reasoning-traces)
  as **PyTorch problems only** (origin `kernelbook_seed`). Filters to permissive
  licenses, drops KernelBench-sourced rows, decontaminates against TritonBench +
  [KernelBench](https://huggingface.co/datasets/ScalingIntelligence/KernelBench)
  fingerprints, and only takes code-only repair hints from opus failed turns. Never
  copies external CoT/messages/kernels — re-prove with `sparkproof-triton-generate` on a CC VM.
  Script: `scripts/import_external_tasks.sh`.
- **Anti-cheat flags repairs that pass by deleting a hardware guard** (dataset-quality signal):
  `anti_cheat.detect_removed_hardware_guard` + `episodes.episode_removed_guard` detect the
  validator-hack seen in the merged data — a repair that "passes" by removing a device / SM /
  compute-capability / architecture assertion the failed attempt had (e.g. an SM90 guard that
  failed on the real SM120 GPU) instead of fixing the kernel. The release gate records a
  **non-blocking** `repair_guard_removed_rows` count (+ task ids) in `dataset_manifest.json` — these
  kernels still passed hardware validation, so they are surfaced for review / reward down-weighting,
  not dropped. Complements the portable-prompt nudge (which prevents the guard being added at all).
- **Correctness preference pairs for DPO** (`triton_dataset/benchmark_pairs.py`,
  `dpo_export.py`, `sparkproof-export-dpo --pair-type`): the DPO exporter previously built
  only *optimization* pairs (faster-vs-slower, both passing, requires monitored timings).
  It now also builds *correctness* pairs — `chosen` = a hardware-verified kernel, `rejected`
  = a validated-failing one — straight from the per-task candidate verdicts already retained
  in `adjudication.jsonl`, needing no benchmark timings. The preference signal is grounded in
  GPU validation rather than a human label. Infra/gateway failures (which produce no
  `code_sha256`) are excluded so only real failing kernels become a training signal, and each
  pair carries `chosen_code_sha256` / `rejected_code_sha256` so a verifier can tie `chosen`
  back to a Merkle-committed verified leaf. Export via `--pair-type {optimization,correctness,both}`.
  (Follow-up: pin `preferences.jsonl` in the bundle manifest + fold into the GPU/TDX
  attestation nonce so the rejected side is attested, not just sha-referenced.)


### Changed
- **Prompts are retargeted to the actual validating GPU (root-cause dataset-quality fix)**:
  `sparkproof-triton-generate` now detects the GPU it validates on and, for any prompt that
  declares a different `gpu_architecture` (e.g. a "Hopper SM90" prompt run on a Blackwell SM12x
  miner), rewrites the SM label in the `system`/`prompt` text and updates `gpu_architecture` via
  `build_prompts.reconcile_prompt_architecture`. This removes the task-label ↔ hardware mismatch
  that made teachers add an SM guard which then failed validation (and induced the guard-removal
  "repair"). No-op when the declared arch already matches or no GPU is detectable (dev/CPU).
- **Prompts steer teachers to portable, non-hacky kernels (dataset-quality fix)**: analysis of the
  merged `sparkproof-mining` set showed repairs that "passed" by *deleting a hardware/SM
  architecture assertion* the model had added (e.g. a kernel prompted "for Hopper SM90" that then
  failed on the real SM120 validation GPU). The generation system prompt + structured
  `IMPLEMENTATION` requirements now instruct teachers to **write portable code with no device /
  compute-capability / SM / architecture asserts** (SparkProof attests the GPU separately), and the
  repair prompts (`validator_feedback_content`, `_repair_prompt`) now tell the model to **fix the
  root cause — not pass by deleting assertions, weakening the `torch.allclose` test, or loosening
  tolerances**. Prompt-only change; no trust/hash-boundary impact. Improves generation quality for
  every miner immediately.

## [0.2.0] — 2026-07-25

Security-hardening release from a whole-project audit. Production dataset acceptance now
requires real cryptographic attestation — an NVIDIA NRAS signature **and** an Intel-TDX-DCAP-verified
quote bound to an allow-listed SparkProof-enclave MRTD — and the verifier fails closed on
malformed/adversarial bundles. Untrusted teacher/miner kernel code runs with host secrets scrubbed,
anti-cheat catches torch-fallback indirection, generation is more robust (resume/retry/checkpoint),
and the tamper-evident hash boundaries are de-duplicated behind byte-identical golden tests.

> **⚠️ Breaking (publish/release path):** `run_release_gate` / `sparkproof-publish-dataset` now fail
> closed unless strict attestation passes. Install `dcap-qvl` and provision the MRTD allow-list
> (`SPARKPROOF_TDX_MRTD_ALLOWLIST` env or `policies/tdx_mrtd_allowlist.json`) before publishing;
> until then the gate rejects all bundles by design. The cheap offline `sparkproof-verify` /
> `verify_bundle` are unchanged — CPU-only verification still works.

`generator_version` remains **0.3.0** (bundle format unchanged); package release `0.2.0`.

### Added
- **Multi-turn training episodes** (fail → critique → fix → optimize → accept):
  `generate_with_repair` records a `metadata.episode` (`sparkproof-episode-v1`) with
  real validator feedback turns and an optional measured optimization pass when
  `--benchmark` is set. HF/SFT export prefers multi-turn chat messages over
  single Prompt→Answer rows. Flags: `--no-episodes`, `--no-optimize`.
- **Audit follow-up docs**: `docs/PIPELINE_REDESIGN.md` (incremental, trust-preserving
  datagen-factory redesign) and `docs/SECURITY_FINDINGS.md` (design-review backlog of
  trust-boundary findings deliberately left for maintainer sign-off).

### Changed
- **Single canonical fenced-code extractor (QUAL-1)**: three byte-identical copies of the
  ```python``` block extractor (validator → attested `code_sha256`, generation/repair, and
  decontamination/novelty) are unified into `triton_dataset/code_extract.extract_fenced_python`.
  Behavior is unchanged (golden test pins agreement across all entrypoints); this removes the
  risk of the copies drifting and desyncing the attested code from the inspected code.
- **Shared teacher-leaf payload (QUAL-3)**: `sample_leaf_hash` and `verified_sample_leaf_hash`
  now build their common 12-field teacher-provenance payload via one `_teacher_leaf_payload`
  helper, so a field can't be added to one tamper-evident boundary but not the other. Byte-identical
  (leaf hashing sorts keys); a golden test pins the exact digests.
- **`generate_with_repair` optimize pass extracted (QUAL-5)**: the best-effort measured
  optimization is now a self-contained `_run_optimize_pass` returning an `_OptimizeOutcome`, so the
  accept branch reads linearly and the optimize/rollback logic is isolated. Behavior unchanged
  (covered by the existing episode/optimize tests, including the transient-failure rollback).

### Security
- **`request_sha256` claims corrected to integrity-only (SEC-5)**: `verify_request_sha256`'s
  docstring and mismatch message no longer imply it proves a real teacher call — the miner supplies
  both the request body and the hash, so it only confirms body integrity + pinned config. They now
  point to the online OpenRouter ledger check as the actual proof-of-call. No behavior change.
- **Anti-cheat catches torch-fallback indirection (SEC-6)**: `detect_torch_fallbacks` now flags
  fallbacks reached indirectly from a launcher — `getattr(torch/F, …)` dynamic dispatch, a forbidden
  op behind `functools.partial`, and a local alias (`f = torch.matmul; f(…)`) — not just directly
  named calls. (Instantiate-then-call of an `nn` module is a tracked follow-up.)
- **Row-count inflation blocked (CORR-3)**: `verify_raw_to_verified_consistency` now compares
  verified vs passing-raw trajectories as a multiset — duplicating one passing row N× to inflate
  `sample_count` is rejected, not just the previous set-membership subset check.
- **NRAS measurement gate can fail closed (SEC-8)**: `verify_nras_token(require_measurement=True)`
  rejects a token with no `measres` / `x-nvidia-overall-att-result` claim; strict verification
  (`verify_bundle_online(strict=True)`, the release gate) enables it, so an absent measurement no
  longer silently passes. Default/offline verification stays grandfathered.
- **Production acceptance now requires cryptographic attestation (SEC-1/2/3, SEC-TDX-1)**:
  the release gate (`run_release_gate`) and `sparkproof-verify --require-attestation` fail
  closed unless `verify_bundle_online(strict=True)` passes — a valid **NVIDIA NRAS
  signature** *and* an **Intel-DCAP-verified TDX quote** whose **MRTD is in the
  SparkProof-enclave allow-list**. A hand-written `gpu_attestation.json`, an unsigned quote,
  or a genuine quote from an unrecognized guest are all rejected. The cheap offline
  `verify_bundle` / default `sparkproof-verify` are unchanged (CPU-only verification still
  works). **Operational note:** the strict gate needs `dcap-qvl` and an MRTD allow-list
  (`SPARKPROOF_TDX_MRTD_ALLOWLIST` env or `policies/tdx_mrtd_allowlist.json`); it fails
  closed (rejects all bundles) until the known-good SparkProof MRTD is provisioned.
- **Untrusted candidate code no longer sees host secrets**: the shared subprocess runner
  (`python_runner.run_python_source`, used by the Triton validator and reference bench)
  now runs teacher/miner-generated kernels with a **scrubbed environment** —
  `scrubbed_subprocess_env()` strips any variable whose name looks secret (`*_API_KEY`,
  `*_TOKEN`, `*_SECRET`, wallet mnemonics, HuggingFace tokens, …) so candidate code cannot
  read `OPENROUTER_API_KEY` / `YUNWU_API_KEY` out of `os.environ` and exfiltrate it.
  Triton/CUDA runtime variables are preserved.

### Fixed
- **`optimize_request_sha256` provenance label corrected (CORR-6)**: when the optimize pass ran
  but the base kernel remained the winner, the base/repair prior hash was mislabeled under
  `optimize_request_sha256`. The label now follows the actual winner — `optimize_request_sha256`
  only when the optimized candidate was selected, otherwise the repair key.
- **Resume no longer silently drops transient tasks**: a `gateway_error` adjudication row
  is now treated as non-terminal, so `--resume` retries it instead of counting it done.
- **Retryable gateway HTTP errors are transient, not fatal**: an exhausted-retry
  429/502/503/504 now raises `GatewayTransientError` (recorded as a `gateway_error` row and
  skipped) instead of a bare `RuntimeError` that aborted the whole run; genuinely terminal
  codes (401/400/…) still abort.
- **Checkpoint ordering**: the winning trajectory is now checkpointed *before* the
  adjudication row (the `--resume` completion marker), so a crash between the two writes can
  no longer mark a task done while dropping its verified winner.
- **Verifier fails closed on malformed/adversarial bundles**: `verify_bundle` now returns
  `verified=false` (never crashes) on invalid manifest/trajectory JSON or a manifest missing
  required keys; malformed rows and attestation JSON are rejected instead of raising.
- **Consistent Blackwell pass-rate floor**: `sparkproof-generate` gained `--min-pass-rate`
  (default `0.5`) and the library default rose from `0.0`→`0.5`, so the legacy path can no
  longer seal a bundle on a single passing row.
- **Self-evolution survives a malformed parent kernel**: `apply_evolution` catches
  `SyntaxError` from `strip_boundary_mask` and skips the child instead of aborting the run.
- **Multi-turn generation no longer discards verified kernels on a flaky enhancement call**:
  the optimization pass (`generate_with_repair`) and the Sol→Fable CoT recovery
  (`generate_best_of_n`) run *after* a kernel already passed hardware validation. A
  transient gateway/benchmark failure in either used to propagate up and record the whole
  prompt as a `gateway_error` row, throwing away the verified result. Both passes are now
  best-effort: on failure they fall back to the verified base kernel/winner, drop any
  dangling `optimize_feedback` turn so the episode stays well-formed, and record
  `metadata.optimize_error` for the optimize case.
- **Yunwu teacher timeouts during dataset generation**: gateway chat calls now default to
  a 15-minute read timeout on yunwu (900s; was 300s), retry transient failures (read
  timeout, connection blips, HTTP 429/502/503/504) with exponential backoff, and record
  `gateway_error` adjudication rows instead of aborting the whole `sparkproof-triton-generate`
  run. Configure via `SPARKPROOF_GATEWAY_TIMEOUT`, `SPARKPROOF_YUNWU_TIMEOUT`,
  `SPARKPROOF_GATEWAY_RETRIES`, and `SPARKPROOF_GATEWAY_RETRY_BACKOFF`.
- **TDX binding reads REPORTDATA from ``quote_b64``, not JSON** : `verify_tdx_attestation`
  extracts the 64-byte REPORTDATA at the TDX v4 offset inside the quote and compares it
  to `tdx_report_data(nonce)`. Miner-editable `tdx.report_data` can no longer rebind a
  genuine Intel-signed quote to another dataset nonce; JSON/quote mismatches are rejected.

## [0.1.3] — 2026-07-21

Train-able CoT recovery when GPT 5.6 Sol wins with encrypted reasoning, plus repair-tier
novelty fingerprinting that matches the mining task (not the self-repair wrapper).

`generator_version` remains **0.3.0** (package release `0.1.3`).

### Added
- **Sol→Fable training-CoT recovery** ([#31]): when GPT 5.6 Sol wins best-of-N but only
  returns encrypted/empty reasoning, SparkProof calls Claude Fable 5 to (1) re-solve
  with Sol's verified kernel as a hint and re-validate, preferring Fable when it
  passes with plaintext CoT, else (2) explain Sol's gold answer and attach Fable's
  rationale under `reasoning` (`metadata.cot_recovery`: `fable_resolve` /
  `fable_explain`). SFT export skips encrypted reasoning JSON and prefers
  `prompt_meta.prompt` as the user turn.
- **`scripts/yunwu_reasoning_probe.py`**: probe yunwu `gpt-5.6-sol` reasoning shapes
  (plaintext vs encrypted `reasoning_details`) using the production request format.

### Fixed
- **Repair-tier novelty fingerprint** ([#29], [#30]): `fingerprint_row()` now prefers
  `metadata.prompt_meta.prompt` over top-level `prompt`, so repair rows fingerprint the
  mining task instead of the shared self-repair wrapper. Fixes false exact duplicates and
  pre-gen vs post-gen novelty mismatch on repair-heavy bundles.

## [0.1.1] — 2026-07-15

Hopper joins Blackwell for dataset generation, per-device NRAS tokens are
cryptographically verified, OpenRouter ledger checks accept dated build suffixes,
and Intel TDX closes the userland trust gap on the dataset track.

`generator_version` in new bundles remains **0.3.0** (package release `0.1.1`).

### Added

- **Per-device NRAS JWKS verification** ([#18]): `verify_nras_token` now
  signature-verifies every GPU device JWT in `REMOTE_GPU_CLAIMS` (not just the
  platform token). Signed `hwmodel` / driver claims are exposed under
  `claims["devices"]` — hardware corroboration no longer trusts unsigned JSON.
- **Hopper H100/H200 dataset generation** ([#20]): `sparkproof/gpu/architecture.py`
  accepts Blackwell (SM10x/12x) or Hopper H100/H200 (SM90, memory-size split).
  Prompt templates, doc chunks, mutation/failure-mining/self-evolution text, API-unit
  registry (Hopper excludes FP4), decontamination fingerprints, and
  `dataset_manifest.json` are architecture-aware.
- **Intel TDX measured-VM attestation** ([#22]): `sparkproof/gpu/tdx.py` captures
  Intel TDX quotes via configfs-tsm with `report_data` bound to the dataset
  attestation nonce. Production `sparkproof-verify` requires `gpu_attestation.tdx`
  on new bundles; `--online` DCAP-verifies via `dcap-qvl` (`tdx_signature_checked`).
  Legacy bundles without a `tdx` key are grandfathered.

### Changed

- **OpenRouter response model recording** ([#19]): trajectories store OpenRouter's
  actual `payload.model` in `gateway_model`; pinned request slug kept in
  `metadata.openrouter_requested_model`. Dated build suffixes (e.g.
  `gpt-5.6-sol-20260709`) accepted in policy and online ledger checks.
- **Legacy `gpu_architecture` fallback** ([#21]): pre-Hopper bundles missing
  `gpu_architecture` default to `"blackwell"` when `gpu_profile.family == "blackwell"`.

### Security

| Threat | Before | After |
|---|---|---|
| Unsigned per-device GPU claims in attestation JSON | Possible | **Blocked** — device JWTs JWKS-verified ([#18]) |
| Patched userland + valid NRAS GPU token | Possible | **Blocked** — TDX quote binds measured guest ([#22]) |
| OpenRouter dated slug vs pinned request model | `--online` false reject | **Accepted** when ledger matches ([#19]) |

### Miner setup (TDX guest, once per boot)

```bash
sudo chmod 0777 /sys/kernel/config/tsm/report
mkdir /sys/kernel/config/tsm/report/sparkproof
sudo chmod 0666 /sys/kernel/config/tsm/report/sparkproof/inblob
export SPARKPROOF_TSM_REPORT_PATH=/sys/kernel/config/tsm/report/sparkproof
```

Pairs with SparkDistill [#122](https://github.com/gittensor-model-hub/SparkDistill/pull/122).

---

## [0.1.2] — 2026-07-15

Miner-side accepted-registry snapshot download so novelty checks catch cross-registry
duplicates before publish — pairs with SparkDistill [#119](https://github.com/gittensor-model-hub/SparkDistill/pull/119).

`generator_version` remains **0.3.0** (package release `0.1.2`).

### Added

- **`sparkproof/triton_dataset/registry_snapshot.py`** — download
  `accepted_registry_snapshot.jsonl` + `mix_manifest.json` from the canonical mining HF
  repo; verify `accepted_registry_snapshot_sha256` and row-count pins.
- **`sparkproof-download-registry-snapshot`** CLI + `scripts/download_registry_snapshot.sh`
  — local download with optional `--verify-only` against live pins.
- **`sparkproof-publish-dataset --mining-repo`** — bare flag downloads from
  `gittensor-model-hub/sparkproof-mining` and passes the verified snapshot to the release
  gate (alternative to manual `--registry-snapshot`).
- **`docs/MINER_GUIDE.md`** — dataset-track workflow including registry dedupe prevention.

### Fixed

- **Architecture-scoped exact dedupe** ([#26]): exact prompt/code fingerprints are keyed as
  `{gpu_architecture}:{hash}`. The same prompt on Blackwell vs Hopper is a fresh row, not
  an exact duplicate. Near-semantic dedupe was already architecture-aware via
  `semantic_task_fingerprint`. Pairs with SparkDistill [#133](https://github.com/gittensor-model-hub/SparkDistill/pull/133)
  and the republished `sparkproof-mining` canonical mix (174→178 rows).

---

## [Unreleased] — online trust anchors (PR #17, shipped in v0.1.0)

Closes the remaining gap where a miner could fabricate `gpu_attestation.json` or replay an attestation token from another bundle. Offline verification proves internal consistency; online verification anchors the bundle to NVIDIA's and (optionally) OpenRouter's external roots of trust.

### Added

- **`sparkproof/gpu/token_verify.py`** — cryptographic NRAS JWT verification.
  - `extract_detached_gpu_jwt()` pulls the real NVIDIA-signed per-GPU claims JWT out of the SDK's composite token (the outer `client.get_token()` wrapper is *not* the hardware evidence).
  - `verify_nras_token()` validates signature against NVIDIA's published JWKS (`https://nras.attestation.nvidia.com/.well-known/jwks.json`), checks issuer (`nras.attestation.nvidia.com`), measurement result (`measres` / `x-nvidia-overall-att-result`), and optional dataset-bound `eat_nonce`.
  - Expired tokens (`exp` in the past) still verify by signature — NRAS tokens are short-lived but validators re-check bundles days later; signature validity is the trust anchor, not freshness.

- **`sparkproof/verify_online.py`** — orchestrates online trust-anchor checks.
  - `verify_attestation_signature()` re-derives the expected nonce from `manifest.prompts_sha256` + `trajectories_raw.jsonl` and verifies the stored token.
  - `verify_openrouter_generations()` re-queries `https://openrouter.ai/api/v1/generation` for recorded generation IDs and cross-checks the routed model against the bundle record. Requires the API key that created the generation (OpenRouter scopes the endpoint per key) — miner self-audit or validator key escrow.
  - `verify_bundle_online()` runs all available online checks and returns `{verified, issues, nras_signature_checked, openrouter_ledger_checked}`.

- **`sparkproof-verify --online`** — CLI flag to run online checks after offline `verify_bundle`. Sets `report["online"]` and fails the bundle if any online issue is found. When `OPENROUTER_API_KEY` is set, also runs the OpenRouter ledger cross-check.

- **`tests/test_token_verify.py`** — 10 unit tests with a local EC keypair (no network): valid signature, expired-but-signed token, forged signature, wrong nonce, wrong issuer, failed measurement, OpenRouter ledger match/mismatch, missing generation ID.

### Changed

- **`pyproject.toml`** — moved `pyjwt>=2.0.0` from the optional `gpu` extra to **core dependencies**, so validators without a GPU or `nv-attestation-sdk` can still verify NRAS signatures.

### Security

| Threat | Offline verify (PR #16) | Online verify (PR #17) |
|---|---|---|
| Fabricated `gpu_attestation.json` | Catches missing/malformed token, nonce mismatch vs manifest | **Catches invalid NRAS signature** — only NVIDIA can sign |
| Token stolen from another bundle | Nonce must match this bundle's content hash | **Signed `eat_nonce` must match** re-derived nonce |
| Post-prove trajectory swap | Raw/verified consistency + release-gate sha256 | Unchanged (already blocked) |
| Wrong teacher model (yunwu) | Pinned slug validation at generation + verify | Unchanged |
| Wrong teacher model (openrouter) | Manifest policy + request hashes | **Optional ledger re-query** confirms routed model |

### Verified — RTX PRO 6000 Blackwell CC VM (2026-07-11)

Environment: `ubuntu@157.254.50.65:20004`, NVIDIA RTX PRO 6000 Blackwell Server Edition (compute 12.0), confidential computing **ON**.

| Suite | Result |
|---|---|
| SparkProof unit tests | **247 passed**, 9 skipped (GPU off) |
| SparkProof GPU tests (`SPARKPROOF_RUN_GPU_TESTS=1`) | **9 passed** on real Blackwell hardware |
| `tests/test_token_verify.py` | **10 passed** |
| SparkDistill validator tests | **37 passed** |

**Live NRAS + JWKS:**
- Content-bound nonce attestation → `attest passed: True`, `nonce_verified: True`
- `verify_nras_token()` against NVIDIA's live JWKS → `verified: True`, `issues: []`
- Wrong expected nonce → rejected ("not produced for this bundle's content")
- Forged claims + original signature → rejected ("NRAS JWT signature is INVALID")

**Full pipeline e2e:**
```
build-prompts (4 prompts)
  → triton-generate (--limit 2, --benchmark, --strict-validate, --capture-ir, yunwu)
  → proved 2/2 with GPU attestation (nonce verified)
  → release gate passed (2 rows, 0 blocked)
  → sparkproof-verify --online → VERIFIED
  → SparkDistill eval.dataset_verify → verified=true
```

Teachers: `claude-fable-5` (anthropic), `gpt-5.6` (openai, from `gpt-5.6-sol` gateway slug).

**Tamper test:** append text to a trajectory row after proving → `dataset:REJECT` ("rows changed after release gate").

---

## [0.3.0] — trustless production verification (PR #16, 2026-07-11)

Production bundles must pass stricter checks than dev bundles. Validators can reject miner-side tampering without trusting the miner's word.

### Added

- **`verify_pinned_generator()`** — `manifest.generator_version` must equal the validator's `GENERATOR_VERSION` (`0.3.0`). Bundles from older or forked SparkProof builds are rejected.

- **`verify_production_artifacts()`** — requires the full proof directory:
  - `manifest.json`
  - `prompts.jsonl`
  - `trajectories.jsonl`
  - `trajectories_raw.jsonl`
  - `validation_report.jsonl`
  - `gpu_attestation.json`

- **`verify_raw_to_verified_consistency()`** — ensures `trajectories.jsonl` (verified rows) is an unmodified subset of `trajectories_raw.jsonl` (pre-prove archive):
  - `validation_report.jsonl` row count must match raw archive
  - Every passing raw index must have a matching verified fingerprint `(prompt, response, provider, model, request_sha256, gateway, gateway_model)`
  - No verified row may exist that doesn't correspond to a passing raw row — blocks injection or alteration after validation

- **`sparkproof-verify --dev`** — skips production integrity checks (pinned generator, artifact set, raw/verified consistency) for local development.

- **`production` parameter on `verify_bundle()`** — defaults to `require_gpu_attestation`; when `True`, runs all production checks.

### Changed

- **Yunwu gateway model pinning** — production teachers are now strictly:
  - Anthropic: `claude-fable-5` (was `claude-sonnet-5`)
  - OpenAI: `gpt-5.6-sol` (was `gpt-5-mini`)
  - `YUNWU_PINNED_SLUGS` enforced at env load — misconfigured `YUNWU_MODEL_*` vars raise `ValueError` before any generation starts
  - `YUNWU_ACCEPTED_RESPONSE_SLUGS` allows `gpt-5.6` as a response alias when gateway echoes without `-sol` suffix
  - `normalize_upstream_model()` and `validate_gateway_trajectory()` reject non-pinned yunwu response slugs

- **`sparkproof/cli/yunwu_probe.py`** — `--auto` now requires pinned production slugs (`claude-fable-5`, `gpt-5.6-sol`) to pass smoke tests before writing `.env`.

- **`.env.example`** — defaults updated to `claude-fable-5` / `gpt-5.6-sol`.

- **`README.md`** — gateway table updated to reflect pinned yunwu slugs.

### Tests

- `tests/test_yunwu_gateway.py` — added `test_yunwu_rejects_non_pinned_gateway_slug`.

---

## [0.3.0] — release gate & sampling (PR #15, 2026-07-11)

### Fixed

- **Release gate secret scan false positives** — bare `"sk-"` substring matched benign hyphenated words like `mask-based`. Replaced with shape-aware regex `\bsk-[A-Za-z0-9_\-]{16,}` plus targeted patterns for home paths and env key names.

- **`held_out` split leakage** — trajectories with `split: held_out` were not blocked from publish. Now treated as a reserved split alongside `test` and `eval`.

### Changed

- **Stratified sampling documentation** — `max_share` cap applies per **source**, not per `(source, family)` bucket. Docstrings in `stratified_sampling.py` and `--max-bucket-share` help in `build_prompts.py` corrected to match code.

### Tests

- `test_release_gate_secret_scan_ignores_benign_hyphenated_words`
- `test_release_gate_secret_scan_still_catches_real_api_keys_and_paths`
- `test_release_gate_blocks_held_out_split`

---

## [0.3.0] — benchmark integrity & anti-cheat (PR #14, #12)

### Added

- **Reference-vs-kernel speedup metric** — `KernelBench fast_p` timing for candidate ranking; self-reported `do_bench` timings no longer influence winner selection (closes #13).

### Changed

- **Anti-cheat static checks expanded** — AST inspection now covers:
  - Operation coverage (required Triton ops present in kernel body)
  - PyTorch fallback bypass patterns
  - Timing manipulation (CUDA stream injection, clock patching)
  - Correct `kernel[grid](...)` launch syntax

### Fixed

- Candidate ranking could be gamed by inflated self-reported benchmark numbers.

---

## [0.3.0] — dataset flywheel (PR #10, #11)

### Added

- **Identity-free diverse sampling** — `run_seed` entropy scopes prompt selection; stratified round-robin across sources with per-source `max_share` cap; sampling provenance recorded in `prompts.sampling.json`.

- **Novelty gate** — fingerprint-based duplicate detection within a bundle; wired into the release gate with `novelty_report.json` artifact.

### Changed

- Release gate now requires `novelty_report.json` and blocks rows that fail novelty or decontamination checks.

---

## [0.3.0] — HF publish & attestation binding (PR #6–#8)

### Added

- **HF proof artifact upload** — `sparkproof-publish-dataset` uploads bundle proof artifacts (`manifest.json`, `gpu_attestation.json`, `trajectories*.jsonl`, etc.) alongside dataset rows.

- **Content-bound GPU attestation** — NRAS `eat_nonce` derived from `sha256(prompts_sha256 + trajectories_raw_sha256)`; binds attestation to this specific bundle's content (fixes #5).

### Fixed

- Proof artifacts are uploaded **before** dataset rows go public on Hugging Face, so the first snapshot already contains verifiable proof.

---

## [0.3.0] — validation pipeline hardening (PR #2–#4)

### Fixed

- Adversarial validation runs each seed in an isolated subprocess (not shared interpreter state).
- `strip_seed_overrides` → `rewrite_seed_overrides` preserves valid Python syntax when rewriting `torch.manual_seed` calls.
- `prove_blackwell_bundle` respects explicit `--strict-validate` / `--capture-ir` flags (no silent downgrade).
- IR capture uses Triton's `TRITON_DUMP_DIR` instead of fragile inline execution.
- Benchmark timing wraps `triton.testing.do_bench` to capture kernel-only timings.
- DPO export backfills prompt context; empty-prompt pairs rejected.
- Ancestry splitting quarantines existing `eval`/`held_out` splits in merged components.
- Checkpoint prompt backfill and timeout misclassification from flywheel review.

### Added

- Test coverage for self-evolution and failure-mining at parity with mutation source.

---

## Validator integration (SparkDistill)

These SparkProof changes are consumed by SparkDistill's dataset track:

| SparkDistill module | What it checks |
|---|---|
| `eval/dataset_verify.py` | Required proof artifacts, release gate pass, sha256 consistency, re-runs `sparkproof-verify` in production mode |
| `eval/registry_gate.py` | Schema validation, duplicate detection, end-to-end HF download + `dataset_verify` for registry PRs |
| `.github/workflows/dataset_registry.yml` | Auto-verify and merge registry PRs on pass |

Production verification command chain:

```bash
# Miner (Blackwell CC VM)
sparkproof-triton-generate ... --strict-validate --benchmark
sparkproof-verify --bundle bundles/run-001 --online

# Validator (no GPU required for signature check)
sparkproof-verify --bundle proof/ --online
python -m eval.dataset_verify --hf-repo user/sparkproof-triton-v0 --sparkproof-root ../SparkProof
```

---

## Upgrade notes

### Yunwu users

Update `.env` before running generation:

```bash
YUNWU_MODEL_ANTHROPIC=claude-fable-5
YUNWU_MODEL_OPENAI=gpt-5.6-sol
```

Old slugs (`claude-sonnet-5`, `gpt-5-mini`) are rejected at startup.

### Validators

- Install SparkProof with core deps only (`uv sync`) — `pyjwt` is now required, not optional.
- Run `sparkproof-verify --online` for full trustless verification including NRAS signature.
- `OPENROUTER_API_KEY` is only needed for OpenRouter ledger cross-check (yunwu bundles skip this).
- Bundles without `trajectories_raw.jsonl` or with `generator_version != 0.3.0` fail production verify.

### GPU test runners

Set `SPARKPROOF_RUN_GPU_TESTS=1` on a Blackwell or Hopper runner. Triton JIT requires `Python.h` — use uv-managed CPython (`uv python install 3.12`) if system `python3-dev` is unavailable.

---

[Unreleased]: https://github.com/gittensor-model-hub/SparkProof/compare/v0.1.3...HEAD
[0.1.3]: https://github.com/gittensor-model-hub/SparkProof/releases/tag/v0.1.3
[0.1.2]: https://github.com/gittensor-model-hub/SparkProof/releases/tag/v0.1.2
[0.1.1]: https://github.com/gittensor-model-hub/SparkProof/releases/tag/v0.1.1
[0.1.0]: https://github.com/gittensor-model-hub/SparkProof/releases/tag/v0.1.0
