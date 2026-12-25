# NicheRunner roadmap

## Status legend

- [x] Done
- [ ] Not started
- [~] In progress / partial

## 1) HPG execution contract (RunSpec + RunState)

Goal: make it unambiguous how a run is launched, tracked, resumed, and reported.

- [~] RunSpec (single JSON/YAML describing a run: dataset paths, params, resources, env, stage toggles)
  - Current: `config.json` + `config.resolved.json` are used; not formalized as a contract.
- [~] RunState (queued/running/failed/succeeded + per-stage logs + artifacts)
  - Current: run status and logs exist; no formal state machine doc.
- [ ] Naming conventions for run IDs and output dirs (doc)
- [ ] Clear ownership: backend emits RunState; pipeline emits artifacts with consistent layout
- [~] Failure policy (retryable vs non-retryable errors) as part of RunSpec/RunState
  - Current: MVP uses fail-fast; retries deferred.
- [~] Storage policy (scratch vs shared output roots) documented in RunSpec
  - Current: use `/blue` for inputs/outputs/intermediates in MVP.

## 2) SLURM integration as a subsystem

Minimum production capabilities:

- [x] Submit jobs (sbatch) and capture job IDs
  - Current: `prepare_run` + sbatch submission capture job IDs.
- [~] Poll status (squeue/sacct) and update RunState
  - Current: worker polls `sacct`/`squeue` and updates run status; no per-stage status.
- [~] Stream or fetch logs in a structured way
  - Current: log fetch endpoint exists; logs are not structured or streamed.
- [ ] Retry/resume at stage boundaries (defer to Sprint 2)
- [ ] Handle quotas/partitions/time limits (policy + validation; not MVP-blocking)
- [ ] Optional: job arrays or per-stage jobs
- [x] Stage chaining policy (single job sequential for MVP; dependencies later)

## 3) Pipeline clarity and usability

- [ ] `pipeline/README.md` (how to run each stage, inputs/outputs, artifacts, resume)
- [x] `--dry-run` and `--validate` modes (P0 in MVP)
  - Current: API `POST /runs/dry-run` + `run_pipeline.py --dry-run/--validate`.
- [ ] Golden-run test on a tiny dataset or mock data
- [~] Logging improvements
  - Current: stage logs exist; not structured.

## 4) GPU enablement

- [ ] Stage-level resource flags (cpu|gpu, gpu type)
- [ ] Device selection via config (auto/cpu/cuda)
- [ ] SLURM `--gres=gpu` integration

## 5) Reproducibility + environments

- [ ] Containerization (Apptainer/Singularity) or conda lockfile strategy (deferred)
- [ ] Environment version recorded in each run (RunSpec field)

## 6) Observability

- [~] Structured logs per stage (JSONL preferred)
  - Current: per-stage logs exist under `output_dir/logs/*`, but not structured.
- [~] Artifact index
  - Current: report manifest exists; not a formal contract.
- [ ] Run summary JSON rendered by UI

## 7) App productization

- [~] Paper-ready pipeline stages in UI
  - Current: includes `rcausal_mgm` + report pipeline.
- [ ] Monitoring page improvements (live status, logs, artifacts)
- [ ] UI validation / preview of resolved RunSpec

## Already completed (highlights)

- [x] RCausalMGM stage integrated end-to-end (pipeline, validation, UI, presets)
- [x] RCausalMGM script added and wired
- [x] NMF now writes `cosmx_with_nmf.h5ad` for RCausalMGM consumption
- [x] Report groups include RCausalMGM outputs
- [x] HPG production setup guide (`docs/HPG_SETUP.md`)

## Two-person development plan

Split work to avoid overlap:

- Dev A (control plane): API, DB, SLURM submit/poll/cancel, run status/monitoring, UI run pages.
- Dev B (data plane): pipeline runner, stage entrypoints, artifact layout, logs, tests, docs.

Week 1 alignment:

- Joint work: lock RunSpec + RunState schema first, then split tasks.
- Avoid parallel changes to interfaces until the contract is agreed.
- MVP defaults (do not block starting):
  - SLURM partition/QoS: submit without specifying; use defaults or learn from errors.
  - Stage chaining: single SLURM job running stages sequentially; polling for status only.
  - Storage: use `/blue` for inputs, outputs, intermediates; scratch later.
  - Failure policy: no retries in MVP; fail fast and fix inputs/code.
  - Dry-run/validate are P0.
  - Containers/HA deferred; JSONL logs are enough for now.

## Current plan (Hybrid: MVP + Sprint 1)

Discovery (1-2 weeks, not blocking MVP):

- Dev A: confirm HPG policy constraints and run a test submit to learn defaults if needed
- Dev B: confirm production data paths + required columns for spatial h5ad + metadata
- Joint: document decisions and update presets once confirmed

MVP production (3-6 weeks):

- Dev A: production dataset registry + preset wiring + API env vars
- Dev B: verify pipeline output layout + RCausalMGM defaults + one end-to-end run
- Joint (P0): dry-run + validate modes (iterate without burning HPG hours)
- Joint: codify MVP fail-fast policy (no retries)

Sprint 1 (2-4 weeks):

- Dev A: SLURM polling + run state transitions + run summary JSON endpoint
- Dev B: RunSpec/RunState docs + pipeline emits run summary JSON/artifact index

## Next sprint (non-MVP)

Sprint 2 (3-6 weeks):

- Pipeline README + golden-run test
- GPU resource support + SLURM `--gres=gpu`

## Deferred for now (intentionally skipped)

- Containerization (use HPG modules/conda first)
- Fancy observability beyond JSONL logs
- Backup/HA
