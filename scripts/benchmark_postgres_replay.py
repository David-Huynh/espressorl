from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Sequence

from espresso_rl.application.hydraulic_replay import (
    run_closed_loop_channeling_benchmark,
    run_phase1_model_comparison,
)
from espresso_rl.domain.hydraulic_control import HydraulicReplayShot, ModelReplayReport
from espresso_rl.domain.models import FixedCadenceShotSequence
from espresso_rl.domain.profile import PUMP_TARGET_MODE_FLOW, PUMP_TARGET_MODE_PRESSURE


class JsonFileReplaySource:
    """Offline replay adapter loading exported shot JSON snapshots."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def list_replay_shots(self) -> Sequence[HydraulicReplayShot]:
        rows = json.loads(self._path.read_text(encoding="utf-8"))
        return _rows_to_replay_shots(rows)


class PostgresReadOnlyReplaySource:
    """Read-only Postgres adapter reading ESPRESSORL_POSTGRES_DSN from env."""

    def __init__(self, dsn: str) -> None:
        if not dsn:
            raise ValueError("ESPRESSORL_POSTGRES_DSN is required for --postgres mode")
        self._dsn = dsn

    def list_replay_shots(self) -> Sequence[HydraulicReplayShot]:
        import psycopg

        with psycopg.connect(self._dsn, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        shot_id,
                        timestamp,
                        bean_context_id,
                        grinder_context_id,
                        profile_id,
                        profile_label,
                        relative_grind_steps_from_reference,
                        dose_in_g,
                        target_yield_g,
                        beverage_out_g,
                        shot_end_state,
                        fixed_cadence_sequence_json
                    FROM shots
                    WHERE fixed_cadence_sequence_json IS NOT NULL
                      AND shot_type = 'espresso'
                    ORDER BY timestamp ASC, shot_id ASC
                    """
                )
                cols = [desc.name for desc in cur.description]
                rows = []
                for rec in cur.fetchall():
                    item = dict(zip(cols, rec))
                    item["fixed_cadence_sequence"] = json.loads(item.pop("fixed_cadence_sequence_json"))
                    rows.append(item)
        return _rows_to_replay_shots(rows)


def _rows_to_replay_shots(rows: Sequence[dict]) -> list[HydraulicReplayShot]:
    shots: list[HydraulicReplayShot] = []
    for row in rows:
        raw_seq = row.get("fixed_cadence_sequence")
        if not raw_seq:
            continue
        try:
            sequence = FixedCadenceShotSequence.from_dict(raw_seq)
            grind = row.get("relative_grind_steps_from_reference")
            shots.append(
                HydraulicReplayShot(
                    shot_id=str(row["shot_id"]),
                    timestamp=int(row["timestamp"]),
                    bean_context_id=str(row.get("bean_context_id") or "unknown_bean"),
                    grinder_context_id=str(row.get("grinder_context_id") or "unknown_grinder"),
                    profile_id=str(row.get("profile_id") or "unknown_profile"),
                    profile_label=str(row.get("profile_label") or row.get("profile_id") or "unknown"),
                    relative_grind_steps=0.0 if grind is None else float(grind),
                    dose_in_g=float(row.get("dose_in_g") or 18.0),
                    target_yield_g=float(row.get("target_yield_g") or 36.0),
                    beverage_out_g=float(row.get("beverage_out_g") or 0.0),
                    shot_end_state=str(row.get("shot_end_state") or "finished"),
                    sequence=sequence,
                )
            )
        except ValueError:
            continue
    return shots


def format_markdown_report(reports: Sequence[ModelReplayReport]) -> str:
    lines: list[str] = [
        "# Phase 1 Causal Hydraulic Replay Benchmark (Simulated ESP32-S3 float32)",
        "",
        "| Model | Shots | Ctx | 1s Flow RMSE | 2s Flow RMSE | 4s Flow RMSE | 2s P RMSE | 4s P RMSE | 2s W RMSE | 4s W RMSE | 2s Flow Cov95 | 2s P Cov95 | Basis M | NaNs | Chol FB |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rep in reports:
        by_s = {round(m.horizon_s, 1): m for m in rep.horizons}
        m1 = by_s.get(1.0)
        m2 = by_s.get(2.0)
        m4 = by_s.get(4.0)
        lines.append(
            f"| `{rep.model_name}` | {rep.shot_count_evaluated} | {rep.context_count} | "
            f"{m1.flow_rmse_g_s:.3f} | {m2.flow_rmse_g_s:.3f} | {m4.flow_rmse_g_s:.3f} | "
            f"{m2.pressure_rmse_bar:.3f} | {m4.pressure_rmse_bar:.3f} | "
            f"{m2.weight_rmse_g:.3f} | {m4.weight_rmse_g:.3f} | "
            f"{m2.flow_coverage_95*100:.1f}% | {m2.pressure_coverage_95*100:.1f}% | "
            f"{rep.peak_basis_size} | {rep.non_finite_count} | {rep.cholesky_fallback_count} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 1 causal hydraulic replay benchmark.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--json", type=Path, help="Path to exported fixed-cadence shot JSON snapshot.")
    group.add_argument(
        "--postgres",
        action="store_true",
        help="Read directly from Postgres using ESPRESSORL_POSTGRES_DSN environment variable.",
    )
    args = parser.parse_args(argv)

    if args.json:
        source = JsonFileReplaySource(args.json)
    else:
        source = PostgresReadOnlyReplaySource(os.environ.get("ESPRESSORL_POSTGRES_DSN", ""))

    reports = run_phase1_model_comparison(source)
    print(format_markdown_report(reports))
    print("\n## Closed-Loop Channeling Rescue Simulation (Level 1 CEM GP-MPC)\n")
    for mode, delta in (
        (PUMP_TARGET_MODE_PRESSURE, (0.0, 0.0, 0.0)),
        (PUMP_TARGET_MODE_PRESSURE, (-0.2, 0.3, -0.2)),
        (PUMP_TARGET_MODE_FLOW, (0.0, 0.0, 0.0)),
    ):
        res = run_closed_loop_channeling_benchmark(mode=mode, delta_theta=delta)
        print(
            f"- `{res.scenario_name}`: flow RMSE {res.open_loop_flow_rmse_g_s:.3f} -> {res.mpc_flow_rmse_g_s:.3f} g/s, "
            f"peak flow {res.open_loop_peak_flow_g_s:.2f} -> {res.mpc_peak_flow_g_s:.2f} g/s, "
            f"bounds_viol={res.bounds_violations}, slew_viol={res.slew_violations}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
