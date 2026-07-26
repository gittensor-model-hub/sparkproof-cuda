"""Export DPO preference pairs from a generation bundle."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sparkproof.triton_dataset.dpo_export import (
    enrich_adjudication_with_responses,
    export_preference_jsonl,
    load_adjudication,
    write_dpo_jsonl,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="generation bundle directory")
    parser.add_argument("--out", type=Path, required=True, help="output preference jsonl path")
    parser.add_argument(
        "--pair-type",
        choices=["optimization", "correctness", "both"],
        default="optimization",
        help=(
            "optimization: faster-vs-slower passing kernels (needs --benchmark timings); "
            "correctness: hardware-verified vs validated-failing kernels (no timings needed)"
        ),
    )
    parser.add_argument("--min-speedup", type=float, default=0.03, help="optimization pairs only")
    args = parser.parse_args(argv)

    adjudication_path = args.bundle / "adjudication.jsonl"
    if not adjudication_path.is_file():
        adjudication_path = args.bundle / "generation_adjudication.jsonl"
    if not adjudication_path.is_file():
        print(f"error: no adjudication jsonl in {args.bundle}", file=sys.stderr)
        return 2

    rows = enrich_adjudication_with_responses(
        load_adjudication(adjudication_path),
        checkpoint_path=args.bundle / "generation_checkpoint.jsonl",
    )
    pairs = export_preference_jsonl(rows, pair_type=args.pair_type, min_speedup=args.min_speedup)
    count = write_dpo_jsonl(args.out, pairs)
    print(f"exported {count} {args.pair_type} preference pairs to {args.out}", file=sys.stderr)
    if count == 0:
        hint = (
            "no task had a verified and a validated-failing candidate"
            if args.pair_type == "correctness"
            else "no task had two passing, monitored benchmarks above the speedup threshold"
        )
        print(f"warning: {hint}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
