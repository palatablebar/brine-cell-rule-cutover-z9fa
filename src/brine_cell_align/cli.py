"""Command-line entry point for demo, bench, fault-replay/fuzz, and HTTP server."""

import argparse
import json
import os
import sys
from typing import Sequence

from brine_cell_align.brine_replay_bench import BrineReplayBenchService
from brine_cell_align.coordinator import BrineCellCoordinator
from brine_cell_align.http_api import create_http_server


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


if __name__ == "__main__":
    sys.exit(main())
