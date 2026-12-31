"""CLI for awneuron — parallel cognitive neuron swarms."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from awneuron import __version__, default_brick_neurons, run_adversarial_fuzz
from awneuron.swarm import NeuronSwarm


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="awneuron",
        description="Parallel auto-firing cognitive neuron swarms across the aw* stack.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List registered default cognitive neurons")
    p_list.add_argument("--json", action="store_true", dest="as_json")

    p_fire = sub.add_parser("fire", help="Fire matching cognitive neurons in parallel")
    p_fire.add_argument("query", help="Prompt or task query to gather context for")
    p_fire.add_argument("--only", default="", help="Comma-separated neuron or brick names")
    p_fire.add_argument("--all", action="store_true", dest="fire_all", help="Fire all neurons")
    p_fire.add_argument("--cwd", default=".", help="Working directory for code/git neurons")
    p_fire.add_argument("--json", action="store_true", dest="as_json")

    p_fuzz = sub.add_parser(
        "fuzz",
        help="Run Adversarial MicroSec static AST audit + isolated fuzz probes",
    )
    p_fuzz.add_argument("--code", default="", help="Python code or expression to audit and fuzz")
    p_fuzz.add_argument(
        "--callable",
        dest="callable_name",
        default="",
        help="Target callable name (e.g. 'parse_val' or 'module:func')",
    )
    p_fuzz.add_argument("--cwd", default=".", help="Working directory added to sys.path")
    p_fuzz.add_argument(
        "--timeout",
        type=float,
        default=6.0,
        help="Isolated subprocess timeout in seconds (default: 6.0)",
    )
    p_fuzz.add_argument("--json", action="store_true", dest="as_json")

    p_evo = sub.add_parser(
        "evolve-rules",
        help="Distill zero-false-positive learned fuzz rules from high-surprise receipts",
    )
    p_evo.add_argument("--ledger", default="", help="Override receipt ledger JSONL path")
    p_evo.add_argument("--store", default="", help="Override learned fuzz rules JSONL path")
    p_evo.add_argument("--min-surprise", type=float, default=0.5)
    p_evo.add_argument("--json", action="store_true", dest="as_json")

    p_doc = sub.add_parser("doctor", help="Verify swarm wiring and brick availability")
    p_doc.add_argument("--json", action="store_true", dest="as_json")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    swarm = NeuronSwarm(default_brick_neurons())

    if args.command == "list":
        rows = swarm.list_neurons()
        if args.as_json:
            print(json.dumps({"ok": True, "neurons": rows}, indent=2))
        else:
            for row in rows:
                print(f"{row['name']:16s} [{row['brick']:13s}]  {row['description']}")
        return 0

    if args.command == "fire":
        only = [s.strip() for s in args.only.split(",") if s.strip()] if args.only else None
        need_fuzz = any(s.lower() in {"adversarial_fuzz", "microsec_fuzz"} for s in (only or []))
        fire_swarm = NeuronSwarm(default_brick_neurons(include_fuzz=True)) if need_fuzz else swarm
        report = fire_swarm.fire_sync(args.query, only=only, fire_all=args.fire_all, cwd=args.cwd)
        if args.as_json:
            print(json.dumps({"ok": True, **report.to_dict()}, indent=2))
        else:
            block = report.to_prompt_block()
            print(block if block else "(no active neuron context returned)")
        return 0

    if args.command == "fuzz":
        if not args.code.strip() and not args.callable_name.strip():
            err_msg = "provide --code and/or --callable to fuzz"
            if args.as_json:
                print(json.dumps({"ok": False, "error": err_msg}, indent=2))
            else:
                print(f"error: {err_msg}", file=sys.stderr)
            return 2
        result = run_adversarial_fuzz(
            args.code,
            callable_name=args.callable_name,
            cwd=args.cwd,
            timeout_s=args.timeout,
        )
        if args.as_json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(result.summary)
            if result.reproducer:
                print(f"Reproducer: {result.reproducer}")
        return 0 if result.ok else 1

    if args.command == "evolve-rules":
        from awneuron.rule_evolution import RuleEvolutionEngine

        engine = RuleEvolutionEngine(
            store_path=args.store or None,
            ledger_path=args.ledger or None,
        )
        report = engine.evolve_from_ledger(min_surprise=args.min_surprise)
        payload = {"ok": True, **report.to_dict()}
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"evolve-rules: inspected={payload['inspected_receipts']} "
                f"promoted={payload['promoted_count']} "
                f"rejected_fp={payload['rejected_false_positive']} "
                f"active={payload['total_active_rules']}"
            )
        return 0

    if args.command == "doctor":
        report = swarm.fire_sync("doctor health probe", fire_all=True)
        payload = {
            "ok": True,
            "version": __version__,
            "neurons_total": len(swarm.list_neurons()),
            "fired": len(report.results),
            "active": len(report.active_results()),
            "total_latency_ms": round(report.total_latency_ms, 2),
        }
        if args.as_json:
            print(json.dumps(payload, indent=2))
        else:
            print(
                f"awneuron {__version__}: {payload['neurons_total']} neurons registered, "
                f"{payload['active']}/{payload['fired']} active "
                f"({payload['total_latency_ms']} ms)"
            )
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
