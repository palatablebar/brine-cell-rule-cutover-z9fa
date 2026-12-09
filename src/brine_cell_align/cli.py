"""Command-line entry point for demo, bench, fault-replay/fuzz, and HTTP server."""

import argparse
import json
import os
import sys
from typing import Sequence

from brine_cell_align.brine_replay_bench import BrineReplayBenchService
from brine_cell_align.coordinator import BrineCellCoordinator
from brine_cell_align.http_api import create_http_server
from brine_cell_align.policy_shadow import ShadowCandidateSpec, ShadowStateError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brine_cell_align",
        description="Chlor-alkali membrane electrolyzer micro-batch aggregation CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run end-to-end chlor-alkali micro-batch demo")
    demo_cmd.add_argument("--db-path", default=":memory:", help="SQLite WAL file path or :memory:")

    bench_cmd = sub.add_parser("bench", help="Run linear scaling and tracemalloc memory benchmark")
    bench_cmd.add_argument("--items", type=int, default=1500, help="Number of readings to process")
    bench_cmd.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")
    bench_cmd.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")

    replay_cmd = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Run five-way parity and adversarial fault replay checks",
    )
    replay_cmd.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")

    dual_bench_cmd = sub.add_parser("dual-bench", help="Benchmark dual (official+shadow) path vs production baseline")
    dual_bench_cmd.add_argument("--items", type=int, default=800, help="Number of readings to process")
    dual_bench_cmd.add_argument("--batch-size", type=int, default=40, help="Micro-batch size")
    dual_bench_cmd.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    dual_bench_cmd.add_argument("--max-time-ratio", type=float, default=2.0, help="Allowed dual/single elapsed ratio")
    dual_bench_cmd.add_argument("--max-mem-ratio", type=float, default=2.0, help="Allowed dual/single peak memory ratio")

    shadow_demo_cmd = sub.add_parser("shadow-demo", help="Run dual-policy shadow trial and takeover lifecycle demo")
    shadow_demo_cmd.add_argument("--db-path", default=":memory:", help="SQLite WAL file path or :memory:")

    serve_cmd = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_cmd.add_argument("--host", default="0.0.0.0", help="Listen address")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Listen port")
    serve_cmd.add_argument(
        "--db-path",
        default=os.environ.get("BRINE_DB_PATH", "/data/chlor_policy.db"),
        help="SQLite WAL file path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        coord = BrineCellCoordinator(db_path=args.db_path)
        try:
            result = coord.run_demo()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        finally:
            coord.close()

    if args.command == "bench":
        bench = BrineReplayBenchService()
        report = bench.run_linear_bench(items=args.items, batch_size=args.batch_size, seed=args.seed)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.command in ("fault-replay", "fuzz"):
        bench = BrineReplayBenchService()
        report = bench.run_fault_replay(seed=args.seed)
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.passed else 1

    if args.command == "dual-bench":
        bench = BrineReplayBenchService()
        report = bench.run_dual_path_bench(
            items=args.items, batch_size=args.batch_size, seed=args.seed,
            max_time_ratio=args.max_time_ratio, max_mem_ratio=args.max_mem_ratio,
        )
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.within_budget else 1

    if args.command == "shadow-demo":
        coord = BrineCellCoordinator(db_path=args.db_path)
        try:
            result = _run_shadow_demo(coord)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        finally:
            coord.close()

    if args.command == "serve":
        coord = BrineCellCoordinator(db_path=args.db_path)
        server = create_http_server(coord, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    return 2


def _demo_reading(rid: str, bank: str, slot: int, event_ms: int, ka: float, *, drift_mv: float = 0.0, offset: float = 0.0, brine: float = 310.0) -> dict:
    volt = 2.38 + 0.17 * ka + drift_mv / 1000.0
    return {
        "reading_id": rid, "bank_id": bank, "cell_slot": slot, "event_ms": event_ms,
        "brine_nacl_gpl": brine + offset, "impurity_ppm": 15.0, "current_density_ka": ka,
        "cell_voltage_v": round(volt, 6), "caustic_pct": 32.0, "dc_kwh_per_ton": 2180.0,
        "slot_state": "ACTIVE", "shard_tag": f"shard-{slot % 3}", "baseline_offset": offset,
    }


def _run_shadow_demo(coord: BrineCellCoordinator) -> dict:
    """Full lifecycle: register candidate, trial, gated takeover, alerts follow new version."""
    steps: list[dict] = []
    base_ms = 1_700_000_000_000

    steps.append({"step": "initial_state", "state": coord.get_state()["policy"]})

    spec = ShadowCandidateSpec(
        policy_version="v2.0-brine310",
        brine_target_gpl=310.0,
        voltage_drift_mv_limit=20.0,
        min_samples_per_band=2,
        auto_takeover=True,
    )
    coord.register_shadow_candidate(spec)
    steps.append({"step": "register_candidate", "shadow": coord.shadow_state()})

    mid_high = [
        _demo_reading(f"demo-mh-{i}", "BANK-A" if i % 2 == 0 else "BANK-B", i + 1, base_ms + i * 20, 4.5 if i % 2 == 0 else 6.0)
        for i in range(4)
    ]
    r1 = coord.submit_batch(
        batch_id="shadow-demo-b1", expected_revision=coord.wal.get_snapshot().revision,
        raw_readings=mid_high, window_start_ms=base_ms, window_end_ms=base_ms + 5_000, batch_size=4,
    )
    steps.append({"step": "batch_mid_high_only", "shadow_verdict": r1["shadow"], "coverage": coord.shadow_state()["coverage"]})

    try:
        coord.attempt_takeover()
        steps.append({"step": "manual_takeover_urge", "result": "unexpectedly_succeeded"})
    except ShadowStateError as exc:
        steps.append({"step": "manual_takeover_urge", "result": "rejected_by_system", "reason": str(exc)})

    low_load = [
        _demo_reading(f"demo-low-{i}", "BANK-C", i + 5, base_ms + 1_000 + i * 20, 3.0)
        for i in range(3)
    ]
    r2 = coord.submit_batch(
        batch_id="shadow-demo-b2", expected_revision=coord.wal.get_snapshot().revision,
        raw_readings=low_load, window_start_ms=base_ms, window_end_ms=base_ms + 5_000, batch_size=4,
    )
    steps.append({"step": "batch_low_load_completes_coverage", "shadow_verdict": r2["shadow"]})

    drift_batch = [_demo_reading("demo-drift-1", "BANK-A", 9, base_ms + 2_000, 4.5, drift_mv=50.0)]
    r3 = coord.submit_batch(
        batch_id="shadow-demo-b3", expected_revision=coord.wal.get_snapshot().revision,
        raw_readings=drift_batch, window_start_ms=base_ms, window_end_ms=base_ms + 5_000, batch_size=4,
    )
    steps.append({"step": "post_takeover_alerts_follow_new_version", "gate": r3["gate"]})

    steps.append({"step": "final_state", "state": coord.get_state()["policy"], "shadow": coord.shadow_state()})
    return {"scenario": "dual_policy_shadow_takeover", "steps": steps}


if __name__ == "__main__":
    sys.exit(main())
