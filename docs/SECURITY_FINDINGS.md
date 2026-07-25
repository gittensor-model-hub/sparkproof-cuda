# SparkProof Security Findings — Design-Review Backlog

Produced by the whole-project security audit (2026-07). This file tracks findings
that **touch the attestation/verification trust boundary, the leaf/hash surface, or
run determinism** and therefore require a maintainer design decision rather than a
mechanical fix.

Severity uses the audit's adversarially-verified rating. "Verdict" is the
independent verifier's conclusion (CONFIRMED = reproduced in the code as written).

> **Status update — SEC-1/2/3 and SEC-TDX-1 are now ENFORCED.** The production
> `run_release_gate` and `sparkproof-verify --require-attestation` now fail closed
> unless the NVIDIA NRAS signature **and** an Intel-DCAP-verified TDX quote **bound
> to an allow-listed SparkProof MRTD** all verify (`verify_bundle_online(strict=True)`).
> The cheap offline `verify_bundle` / default `sparkproof-verify` are unchanged.
> **Operational requirement:** the strict gate needs `dcap-qvl` installed and the MRTD
> allow-list provisioned (`SPARKPROOF_TDX_MRTD_ALLOWLIST` or
> `policies/tdx_mrtd_allowlist.json`); it **rejects everything** until the known-good
> SparkProof-enclave MRTD is pinned. See the strike-through items below.

---

## HIGH — attestation forgeable on the default / release-gate path — ✅ ENFORCED (strict gate)

### SEC-1/2/3 — GPU (NRAS) signature and TDX DCAP verification are opt-in (`--online`)
- **Where:** `sparkproof/verify.py` (`verify_gpu_attestation`, `verify_tdx_attestation`, `verify_bundle`), `sparkproof/verify_online.py`, `sparkproof/triton_dataset/release_gate.py`.
- **Verdict:** CONFIRMED.
- **What:** The default `sparkproof-verify` and `run_release_gate` compute only *self-consistency* checks (REPORTDATA byte-slice equals the recomputed nonce; `gpu_attestation.passed` is trusted as written). The only steps that check Intel's DCAP signature over the TDX quote and NVIDIA's JWKS signature over the NRAS token live in `verify_online.*` behind the opt-in `--online` flag, which the release gate never invokes.
- **Failure scenario:** A miner hand-writes `gpu_attestation.json` with `passed:true`, a `token_sha256` echoed into `manifest.attestation_hash`, and a self-referential `nonce = dataset_attestation_nonce(prompts_sha256, sha256(canonical(raw)))` (a pure function of miner-supplied bundle content). Omitting the `tdx` key grandfathers the TDX requirement. Default verify and the release gate both return `verified=true` without ever verifying a cryptographic signature.
- **Recommended fix:** Make NRAS-signature + TDX-DCAP verification **mandatory** for any production `verified=true` (route the release gate / `verify_bundle` through `verify_bundle_online`, or refuse a `sparkproof-2` pass unless DCAP+NRAS ran). Blast radius: every release-gate verdict — this is the product's core soundness claim, hence design review.

### SEC-TDX-1 — TDX MRTD is never checked against an allow-list
- **Where:** `sparkproof/verify.py:138` / `sparkproof/gpu/tdx.py:68` (MRTD is sliced but never read by any verifier).
- **Verdict:** CONFIRMED.
- **What:** Even with `--online` DCAP verification, nothing compares the quote's MRTD (guest measurement) — or RTMRs — to a pinned SparkProof-enclave measurement. A genuine, Intel-signed quote from *any* attacker-controlled TD passes.
- **Failure scenario:** Attacker boots any TDX guest running arbitrary validation software, writes `tdx_report_data(nonce)` into the TSM inblob, reads back a legitimately-signed quote, and passes every TDX check. TDX then proves only "*some* measured VM chose this nonce", not "the SparkProof validator produced this verdict."
- **Recommended fix:** Verify MRTD (+ RTMRs as appropriate) against a pinned allow-list of expected SparkProof-enclave measurements; treat missing/unknown MRTD as failure in production. Requires provisioning and publishing the known-good measurements — a policy decision.

---

## MEDIUM — verification-trust and anti-cheat semantics

### SEC-4 (env exfiltration) — **FIXED in the hardening PR** (deny-list scrub)
Listed here for completeness: untrusted candidate code previously ran with the full
`os.environ`. Now scrubbed in `python_runner.scrubbed_subprocess_env`. A stricter
allow-list (keep only PATH/CUDA_*/TRITON_*) is a possible follow-up but risks breaking
Triton JIT and needs GPU-side validation.

### CORR-3 — raw→verified consistency is set-based, ignores multiplicity — ✅ FIXED
- **Where:** `sparkproof/verify.py` (`verify_raw_to_verified_consistency`).
- **Verdict:** CONFIRMED. **What:** Verified rows were checked as a *set* subset of passing raw rows, so a miner could duplicate one passing row N× to inflate `sample_count`.
- **Fix (landed):** an additive `collections.Counter` check now rejects any verified fingerprint that appears more times than it passed validation in the raw archive (`test_raw_to_verified_flags_row_count_inflation`). The existing drop/injection set checks are unchanged.

### SEC-5 — `request_sha256` is self-consistency only — ✅ RELABELED
- **Where:** `sparkproof/teacher_request.py`. It is recomputed from a body the miner supplies, so it proves integrity/pinned-config consistency, not that a teacher call happened.
- **Fix (landed):** `verify_request_sha256`'s docstring and mismatch message no longer claim it proves a teacher call; they frame it as a body-integrity check and point to `verify_online.verify_openrouter_generations` (the online ledger cross-check) as the actual proof-of-call. No behavior change — the real binding still needs the escrowed ledger / in-enclave transcript, now not over-claimed in the reward path.

### SEC-6 — anti-cheat torch-fallback detection is name-based — ✅ PARTIALLY FIXED
- **Where:** `sparkproof/triton_dataset/anti_cheat.py`. `getattr`/`functools.partial`/local-alias/bound-method routes to `torch.*` bypassed `_call_name`, admitting torch-faked "kernels."
- **Fix (landed):** within reachable launcher functions, `detect_torch_fallbacks` now also flags (a) `getattr(torch|torch.nn|torch.nn.functional, …)` dynamic dispatch, (b) a forbidden op behind `functools.partial`, and (c) a local alias bound to a forbidden op (`f = torch.matmul; f(…)`). **Still open:** instantiate-then-call of an `nn` module (`m = torch.nn.Softmax(); m(x)`) — needs an `nn`-class denylist and light dataflow, tracked as a follow-up.

### CORR-6 — `optimize_request_sha256` provenance mislabel — ✅ FIXED
- **Where:** `sparkproof/triton_dataset/multi_candidate.py`. When the optimize pass ran but the base kernel won, the base/repair prior hash was stored under `optimize_request_sha256`.
- **Fix (landed):** `_OptimizeOutcome` now carries a `selected` flag (the optimized candidate became the winner), distinct from `used` (it merely ran). `preserve_prior_request_sha256_as` is labeled by the actual winner — `optimize_request_sha256` only when the optimized candidate was selected, else the repair key. Regression test: `test_optimize_ran_but_base_won_is_not_labeled_optimize`.

---

## LOW — hardening and hygiene on the trust surface

- **SEC-7 — OPEN (GPU-node follow-up)** — timing nonce is embedded as a literal in the candidate's own temp source (`validator.py:89`); candidate can read `__file__` and forge the monitored-timing marker. Fix: run monitored `do_bench` in a parent process reading the result over a pipe. Deliberately not attempted in the CPU audit sweep — it restructures the trusted-timing path and must be validated with the GPU timing tests on a Blackwell/Hopper node, not landed blind.
- **SEC-8** — NRAS measurement gate fails **open** when `measres` / `x-nvidia-overall-att-result` is absent (`token_verify.py`). ✅ **FIXED:** `verify_nras_token(require_measurement=True)` now rejects an absent measurement claim, and the strict production path (`verify_bundle_online(strict=True)`) passes `require_measurement=strict`, so the release gate fails closed on it. Default/non-strict stays grandfathered.
- **QUAL-1 / QUAL-3 / QUAL-5** — the fenced-code extractor (feeds the attested `code_sha256`), the 12-field teacher-leaf payload (`sample_leaf_hash` vs `verified_sample_leaf_hash`), and `generate_with_repair`'s stamping paths are duplicated. Deduping them reduces the risk of the attested-code-≠-inspected-code / v1-covers-less-than-v2 drift, but each edits a tamper-evident boundary and must be verified byte-identical under a golden test → design review.

---

## Pipeline (throughput / determinism) — see `docs/PIPELINE_REDESIGN.md`

**PIPE-3** (bounded concurrency) is high value but must preserve the Merkle root's
trajectory-file-order determinism via a deterministic `task_id` re-sort before
`write_bundle`. Tracked as Phase 2 of the redesign, behind `--concurrency` (default 1).
