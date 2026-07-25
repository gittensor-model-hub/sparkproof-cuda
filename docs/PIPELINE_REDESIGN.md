# SparkProof Datagen Factory — Incremental Redesign

> Design note produced from the whole-project audit (2026-07). Describes an
> incremental, trust-preserving redesign of the generation pipeline. The four
> load-bearing trust guarantees it must never break are called out inline.
> Phase 0 (the safety fixes) is largely landed already; Phases 1–3 are proposals.

Grounded in the actual generation path: `sparkproof/cli/triton_generate.py` (driver), `sparkproof/triton_dataset/orchestrate.py`, `sparkproof/triton_dataset/multi_candidate.py`, `sparkproof/generate/gateway_client.py`, `sparkproof/pipeline/blackwell.py`, `sparkproof/triton_dataset/release_gate.py`, `sparkproof/publish/hf_dataset.py`.

The current driver is a single `for prompt_record in iter_prompts(...)` loop (`triton_generate.py:205-310`) that mutates two in-memory lists and appends to two JSONL checkpoints. All redesign below keeps the *hashing/attestation points untouched* — the only hard trust constraint the refactor must respect is that `merkle_root` is computed in **trajectory file order** and the attestation nonce is derived over the full canonicalized raw set (`blackwell.py:88`). Every proposal is annotated for that.

---

## 1. Stage abstraction / factory interface

**Problem today:** stage logic is inlined in `main()` (generate → evolve → decontaminate) and partly duplicated in `orchestrate.run_dataset_generation_step`. There is no seam to unit-test a single stage, and the two paths (`--orchestrate` vs best-of-N) diverge in their result shapes (`orchestrate.py:47-93` emits `{"status": ...}` dicts; the best-of-N path at `triton_generate.py:272-288` builds a different `adjudication_row`).

**New module `sparkproof/pipeline/factory.py`:**

```python
class Adjudication(str, Enum):        # single source of truth for states
    ACCEPTED = "accepted"
    REJECTED_TASK = "rejected_task"           # non-trainable / decontam task hit
    CONTAMINATED_CODE = "contaminated_code"
    MINED_FAILURE = "mined_failure"
    GATEWAY_ERROR = "gateway_error"
    EVOLVE_ERROR = "evolve_error"             # NEW - see robustness
    VALIDATION_ERROR = "validation_error"     # NEW - GPU/harness crash
    SKIPPED_RESUME = "skipped_resume"

@dataclass(frozen=True)
class StageResult:
    state: Adjudication
    task_id: str
    trajectory: dict | None = None
    candidates: list[dict] = ()
    issues: list[str] = ()
    error: str | None = None
    metrics: dict = ()                        # tokens, retries, durations

class Stage(Protocol):
    name: str
    def run(self, item: dict, ctx: "PipelineContext") -> list[StageResult]: ...

@dataclass
class PipelineContext:      # everything a stage needs, injected -> testable
    gateway: str; api_key: str; providers: list[str]
    validator_pool: "GpuValidatorPool"        # replaces bare validator
    decontaminator: TritonDecontaminator
    budget: "BudgetTracker"
    checkpoint: "CheckpointStore"
    metrics: "RunMetrics"
    run_seed: str; run_id: str; config: dict
```

**Incremental refactor (no logic rewrite):** wrap the *existing* functions as thin stages so behavior is byte-identical:
- `GenerateStage.run` calls the current `generate_best_of_n` (`multi_candidate.py:345`) or `generate_best_candidate` (`multi_candidate.py:431`) and maps `winner`/`candidates` → `StageResult`. Note `generate_best_candidate` already accepts `validator=None` and a dict-shaped `client` (`multi_candidate.py:33-36, 434`), so it is already injectable — good seam to build on.
- `EvolveStage.run` wraps `evolve_verified_trajectory` (`triton_generate.py:294-297`).
- `DecontaminateStage.run` wraps `decontaminator.filter_trajectories` (`triton_generate.py:318`) / `check_task`.
- `run_dataset_generation_step` (`orchestrate.py:22`) becomes `OrchestrateStage.run` and returns `list[StageResult]` instead of the ad-hoc `{"base_task_id", "results":[{"status":...}]}` — collapsing the two divergent result shapes into one.

`main()` shrinks to: build stage list → `run_pipeline(items, stages, ctx)`. **Trust: unchanged** — hashing (`rebind_leaf_prompt` at `multi_candidate.py:281`, `code_sha256` in the validator, `verified_sample_leaf_hash` at prove time) stays exactly where it is; the refactor only reorganizes call sites.

---

## 2. Robustness

### 2a. Per-item isolation (fixes finding #4 — one bad kernel aborts the run)
Today only `GatewayTransientError` is caught (`triton_generate.py:233, 262`). `evolve_verified_trajectory` at line 294 and `self_evolve.strip_boundary_mask`'s `ast.parse` are **outside** any guard, so one unparseable parent `SyntaxError` kills the whole run.

**Change:** `run_pipeline` wraps every `stage.run(item, ctx)` in a broad `try/except Exception`, mapping the exception type → an `Adjudication` state and always emitting a `StageResult` (never propagating). Plus a defensive local fix: in `self_evolve.apply_evolution`/`strip_boundary_mask`, catch `SyntaxError` and skip the child. **Trust: unchanged** (only failed items get dropped; nothing enters the bundle that wasn't validated).

### 2b. Idempotent resumable checkpoints (fixes finding #1 — resume silently drops winners)
`completed_task_ids` is derived from the **adjudication** checkpoint (`triton_generate.py:172-176`), but adjudication is appended *before* the winning trajectory (orchestrate path `:240` then `:244`; best-of-N path `:290` then `:293`). A crash in between marks the task done yet loses the verified row on `--resume`.

**Change — `CheckpointStore` with atomic per-task commit:**
- Write each task as one record `per_task/<task_id>.json` via `tempfile` + `os.fsync` + `os.replace` (atomic rename). The record holds *both* adjudication and trajectory. A task is "complete" only if its atomic file exists → resume can never skip a half-persisted task.
- Keep `generation_checkpoint.jsonl` / `generation_adjudication.jsonl` as *derived rollups* regenerated by scanning `per_task/` on load, so downstream consumers (`dpo_export.enrich_adjudication_with_responses`, `triton_generate.py:354`) keep working unchanged.

**Trust: unchanged** — final `write_bundle` still consumes the trajectory list; atomicity only changes durability, not content or order.

### 2c. Structured adjudication states
Replace the scattered string literals (`"gateway_error"` at `:59`, `"accepted"`/`"rejected_task"`/`"contaminated_code"`/`"mined_failure"` in `orchestrate.py:47-89`) with the `Adjudication` enum. Enables reliable metrics (§4) and resume logic keyed on a closed set. **Trust: unchanged.**

### 2d. Resumable, per-record-isolated prove (finding #5)
`prove_blackwell_bundle` re-validates every raw row in one unguarded loop (`blackwell.py:95-116`); any GPU exception or sub-threshold pass rate discards all work.

**Change:** stream `validation_report.jsonl` and verified rows to disk **incrementally per record**, wrap each `validator.validate_response` (`blackwell.py:96`) in `try/except` that records a failed report row (`Adjudication.VALIDATION_ERROR`) instead of aborting, and support `--resume-prove` by reloading the partial `validation_report.jsonl` and skipping done indices.

**Trust — the critical constraint:** the attestation nonce is computed over the **full** canonicalized raw set *before* validation (`blackwell.py:88`), and `verified_sample_leaf_hash` refuses non-`passed` rows. So the resumable prove MUST: (i) reload the *same* `trajectories_raw.jsonl` and recompute the nonce over the whole set — never over a partial; (ii) append verified rows in **raw index order** so `merkle_root` (file-order dependent) is reproducible; (iii) still only stamp `sparkproof_validation` on passing rows. With those three held, resumability is trust-neutral. Emit the pass-rate failure (`blackwell.py:119-123`) as a report artifact in addition to raising.

### 2e. Consistent pass-rate floor (finding #6)
`generate.py` calls `prove_blackwell_bundle` without `min_pass_rate` → default `0.0` (`blackwell.py:47`), while `triton_generate.py:120-124` defaults `0.5`. Add `--min-pass-rate` (default `0.5`) to `generate.py:main` and pass it through. **Trust: strengthens** the legacy path (rejects near-empty bundles); does not weaken anything.

---

## 3. Throughput

### 3a. Bounded per-prompt concurrency with a serialized GPU (finding #2)
Everything is strictly one-at-a-time today. Teacher calls in `gateway_client._post_chat` are `urllib` network I/O (`gateway_client.py:71`) → threads give real parallelism; only the GPU exec must be serialized.

**Change:**
- `run_pipeline` uses `concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency)` submitting `run_item` per prompt. New flag `--concurrency` (**default 1 → identical to today**).
- `GpuValidatorPool` guards `TritonKernelValidator.validate_response` with a `threading.Semaphore` sized to the number of `--gpu` indices (repeatable). The validator pins `CUDA_VISIBLE_DEVICES` per `gpu_index` (`python_runner.py`), so N GPUs → N concurrent validations, teacher calls run unbounded above that. Repair/optimize/CoT loops (`multi_candidate.py:156, 205, 403`) interleave network + GPU: only the GPU section holds the semaphore.

**Trust — the make-or-break point:** `merkle_root` is computed in trajectory file order (per the cli-publish map). Concurrent completion reorders results, which would change the root. So `run_pipeline` collects `StageResult`s into a dict keyed by `task_id` and, after the pool drains, re-emits trajectories in **deterministic `iter_prompts` order** (or sorted by `task_id`) before `write_bundle` (`triton_generate.py:342`). With deterministic reordering, the Merkle root is reproducible and **all attestation/verify guarantees are preserved**.

### 3b. Token/cost budget + backpressure (finding #3)
`metadata.usage` is recorded per record (`gateway_client.py:160`) but never aggregated; retry×timeout can burn ~45 min on one prompt.

**Change — `BudgetTracker` in ctx:**
- Accumulate `completion_tokens`/`prompt_tokens` (and a cost estimate) from `metadata.usage` after each `generate_via_gateway`. Flags `--max-tokens-budget`, `--max-cost-usd`, `--run-deadline-seconds`.
- **Backpressure:** the submission gate checks `budget.exceeded()` *before* submitting each new item; when tripped, stop submitting, let in-flight tasks drain, flush checkpoints, and proceed to manifest/prove with what completed (graceful, not `SystemExit`). The bounded pool itself is the second backpressure mechanism.

### 3c. Per-prompt wall-clock cap in the gateway (finding #3)
`_post_chat` (`gateway_client.py:69-98`) retries `retries+1` times each at full `read_timeout` with exponential backoff — unbounded worst case.

**Change:** thread a `deadline` (monotonic) into `_post_chat`/`generate_via_gateway`; clamp each attempt to `timeout=min(read_timeout, remaining)` and break the retry loop once `time.monotonic() > deadline`. Caps the retry×timeout product so one slow relay can't stall a worker. **Trust: unchanged** — a timed-out prompt becomes a `GATEWAY_ERROR` adjudication row, same as today, just faster.

---

## 4. Observability

### 4a. Per-stage + quality metrics
New `RunMetrics` in ctx: counters keyed by `(stage, Adjudication)` plus durations, tokens, cost, retries, repairs-used, optimize-improved. Populate from `StageResult.metrics`. Quality counters reuse existing signals: tier distribution from `assign_tier` (`multi_candidate.py:59`), pass rate from prove, decontam `blocked_rows` (`release_gate.py:166`), novelty `novel_verified_rows` (`release_gate.py:162`).

### 4b. `run_manifest.json` (operational, **non-hashed**)
Write a `run_manifest.json` next to the bundle recording: `run_id`, `run_seed` (currently only reachable via `sampling.generation_run_seed`, `triton_generate.py:333`), git commit, `generator_version`, gateway, provider set, all config flags, `prompts_sha256`, per-stage/per-state counts, budget consumed, wall time, decontam fingerprint counts (`triton_generate.py:185`), `min_pass_rate`, and the prove report (`blackwell.py:152`).

**Trust — deliberately kept separate:** this file is **not** a hashed artifact and must stay out of `manifest.json`'s `stable_keys`. `verify_bundle` recomputes `build_manifest(_v2)` over a fixed key set (version, generator_version, gateway, allowed_teachers, generation_config, counts, merkle_root, prompts_sha256, gpu_profile, validation). Adding operational provenance to `run_manifest.json` rather than `manifest.json` means **verify is untouched** and no new field widens the trust surface.

---

## 5. Provenance completeness

Current provenance is decent (request_sha256 rebind at `multi_candidate.py:281`, `prompt_meta` preserved at `multi_candidate.py:373`, gen_config flags recorded per the recent commit) but has gaps:

1. **Run identity is under-recorded.** `run_seed` only survives if a `.sampling.json` exists (`triton_generate.py:331-333`). Fix: always persist `run_seed`, git commit, `generator_version` to `run_manifest.json` (§4b). **Trust: unchanged** (non-hashed).

2. **Keep operational fields OUT of `generation_config`.** `generation_config` **is** in `manifest.json`'s stable_keys and is what production verify pins (`reasoning_effort==xhigh`, teachers, etc.). Adding concurrency/budget knobs there would pollute the trust artifact even though `build_manifest` stays self-consistent. Recommendation: `gen_config` (`triton_generate.py:320-328`) keeps only pinned semantics + the existing episode/optimize flags; concurrency/budget/min_pass_rate live in `run_manifest.json`. **Trust: preserved** — the pinned-generator check is unaffected.

3. **Per-item provenance links.** Adjudication rows should carry `run_seed`, `evolve_parent_task_id` (for evolved children from `evolve_verified_trajectory`), and a budget snapshot. `adjudication.jsonl` is written `ensure_ascii=True` (`triton_generate.py:350`) but is **not** a hashed artifact, so extending it is trust-neutral (unlike `trajectories.jsonl`, which must stay canonical/`ensure_ascii=False` for nonce/merkle round-trip fidelity — do not touch that writer).

---

## Migration path (four independently shippable phases)

- **Phase 0 — safety fixes, zero behavior change (smallest PRs):** checkpoint ordering + atomic `CheckpointStore` (finding #1); wrap `self_evolve` + broad per-item guard (finding #4); `generate.py --min-pass-rate` (finding #6).
- **Phase 1 — stage seam:** add `factory.py` (`Stage`/`StageResult`/`Adjudication`), wrap existing `generate_best_of_n`/`evolve`/`decontaminate`/`run_dataset_generation_step` as stages, run with `max_workers=1`. Behavior-identical, now unit-testable. Collapse the two divergent result shapes.
- **Phase 2 — throughput:** `ThreadPoolExecutor` + `GpuValidatorPool` semaphore + **deterministic task_id reordering before `write_bundle`** + `BudgetTracker` + gateway `deadline`. All behind `--concurrency` (default 1).
- **Phase 3 — observability + prove resumability:** `RunMetrics`, `run_manifest.json`, incremental/resumable `prove_blackwell_bundle` (finding #5).

**Net trust posture:** every phase preserves the four load-bearing guarantees — (1) Merkle root over trajectory file order (held by deterministic reordering), (2) attestation nonce over the full canonical raw set computed before validation (held by full-set nonce on prove-resume), (3) `verified_sample_leaf_hash` refusing non-passed rows (untouched), (4) `request_sha256`/`code_sha256` rebinding at their current call sites (untouched). No proposal moves a hashing point or adds a field to `manifest.json`'s stable key set.

**Files touched:** `sparkproof/pipeline/factory.py` (new), `sparkproof/cli/triton_generate.py`, `sparkproof/cli/generate.py`, `sparkproof/triton_dataset/orchestrate.py`, `sparkproof/triton_dataset/self_evolve.py`, `sparkproof/generate/gateway_client.py`, `sparkproof/pipeline/blackwell.py`. `multi_candidate.py`, `release_gate.py`, `hf_dataset.py`, `hashing.py`, `merkle.py`, `verify.py` are **not** modified — the trust core stays frozen.
