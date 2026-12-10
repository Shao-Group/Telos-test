# Agent handoff — paper reproduction repo

## Roles

| Component | Role |
|-----------|------|
| This repo | Paper experiments, benchmark, evaluation, plotting |
| Product **Telos** | `train` / `predict` (pin a checkout; do not upstream paper extras) |

## Status

- Package layout: `src/telos_repro` + product `telos.*` helpers.
- Public path: install → build three bundle groups → run every result family → validate → plot.
  The authoritative clean-machine sequence is [`docs/REPRODUCE.md`](REPRODUCE.md).
- Machine paths: `configs/paths.yaml` (from `paths.example.yaml`) or env vars / `scripts/parity/local.env`.

## Pipeline

1. Pin compatible Telos-repro and product Telos commits.
2. Configure `configs/paths.yaml` (`bundles_root`, output roots, Telos, gffcompare).
3. Build human, mouse, and tissue bundles separately (`docs/DATA.md`).
4. Run the ordered experiment sequence in `docs/REPRODUCE.md`.
5. Validate counts/statuses and capture provenance before plotting.

## Rules

1. Write outputs under configured `runs_root` / `figures_root` (defaults: `runs/`, `plot_v2/`).
2. Train/predict only via product `telos`.
3. Keep absolute lab paths out of committed configs and scripts.
