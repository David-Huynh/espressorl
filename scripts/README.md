# EspressoRL Offline Scripts

Organized by pipeline stage so source-specific data fetchers stay strictly separated from source-agnostic model trainers and production evaluators:

- **`data/`** — External shot collection & binary corpus builders (source-specific):
  - `fetch_visualizer_shots.py` — Resumable Visualizer.coffee shot harvester
  - `fetch_sprofiler_shots.py` — Resumable SproFiler shot harvester
  - `build_hydraulic_cache.py` — Packs Visualizer, SproFiler, GaggiMate, and Gaggiuino exports into one SHA-256-verified ragged `.npz` corpus
- **`training/`** — Source-agnostic model trainers (automatically run the full production audit unless `-SkipAudit` is passed):
  - `train_hydraulic_world_model.py` / `run_world_model.ps1` — 100-member NEUBAY Hydraulic World Model
  - `train_preference_reward.py` / `run_preference_reward.ps1` — History-Conditioned Preference Reward Model (`H3`)
  - `train_neubay_policy.py` / `run_neubay_policy.ps1` — Closed-Loop Recurrent REDQ NEUBAY Actor-Critic
- **`evaluation/`** — Production auditing, release gates, and benchmarks:
  - `audit_models.py` / `run_model_audit.ps1` — Audits World Model, Preference Reward, and Actor checkpoints, writing `<model>.audit.json` + `<model>.audit.md` and enforcing `-StrictGates`
  - `benchmark_postgres_replay.py` — Postgres warehouse replay benchmark
- **`legacy/`** — Superseded ETP1 trajectory prior scripts (scheduled for removal in Phase 1):
  - `train_trajectory_prior.py` / `run_trajectory_prior.ps1`
