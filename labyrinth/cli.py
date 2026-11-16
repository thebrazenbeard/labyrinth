"""Command-line interface for offline mazes and controlled prompt experiments."""

from __future__ import annotations

import argparse
import json
import sys

from .adapters import AdapterError, load_adapter
from .runner import (
    build_training_artifact,
    load_json,
    run_experiment,
    run_maze,
    save_json_new,
)
from .maze import generate_maze
from .toy_backend import ToyLinearAdapter, evaluate_toy_model, run_toy_experiment
from .report_audit import audit_report
from .hf_report_audit import audit_hf_report


def _tiers(raw: str) -> tuple[int, ...]:
    try:
        tiers = tuple(int(token.strip()) for token in raw.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("tiers must be comma-separated integers") from exc
    if not tiers or len(tiers) != len(set(tiers)) or any(t not in (1, 2, 3, 4) for t in tiers):
        raise argparse.ArgumentTypeError("tiers must be unique values drawn from 1,2,3,4")
    return tiers


def _positive(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _public_exam_seed(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seed must be a signed 32-bit integer") from exc
    if not -(2**31) <= value <= 2**31 - 1:
        raise argparse.ArgumentTypeError("seed must be a signed 32-bit integer")
    return value


def _public_exam_variant(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("variant must be between 0 and 31") from exc
    if not 0 <= value <= 31:
        raise argparse.ArgumentTypeError("variant must be between 0 and 31")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="labyrinth", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    def shared(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--seed", type=int, default=2026)
        subparser.add_argument("--tiers", type=_tiers, default=(1, 2, 3))
        subparser.add_argument("--adapter", choices=("replay", "ollama"), default="replay")
        subparser.add_argument("--replay-file", metavar="JSON", help="Exact prompt-to-answer JSON mapping")
        subparser.add_argument("--model", help="Required Ollama model identifier")
        subparser.add_argument("--base-url", default="http://127.0.0.1:11434")
        subparser.add_argument("--timeout-seconds", type=float, default=30.0)
        subparser.add_argument("--allow-remote-ollama", action="store_true")
        subparser.add_argument("--report", metavar="JSON", help="New report path; existing files are never overwritten")

    run = subcommands.add_parser("run", help="Generate and score a deterministic maze")
    shared(run)
    run.add_argument("--count", type=_positive, default=3, help="Tasks PER tier (default: 3)")
    run.add_argument("--split", default="eval", help="Short split identifier (default: eval)")

    experiment = subcommands.add_parser("experiment", help="Compare four held-out in-context conditions")
    shared(experiment)
    experiment.add_argument("--train-count", type=_positive, default=3, help="Training examples PER tier")
    experiment.add_argument("--eval-count", type=_positive, default=3, help="Held-out tasks PER tier")
    artifacts = experiment.add_mutually_exclusive_group()
    artifacts.add_argument("--artifact-in", metavar="JSON", help="Reuse a saved demonstrations artifact")
    artifacts.add_argument("--artifact-out", metavar="JSON", help="Persist a new demonstrations artifact")

    toy = subcommands.add_parser("train-toy", help="Run a CPU-only toy parameter-learning experiment (NOT an LLM)")
    toy.add_argument("--seed", type=int, default=0)
    toy.add_argument("--train-count", type=_positive, default=64)
    toy.add_argument("--eval-count", type=_positive, default=64)
    toy.add_argument("--epochs", type=_positive, default=80)
    toy.add_argument("--learning-rate", type=float, default=0.5)
    toy.add_argument("--checkpoint-out", metavar="JSON", help="Exclusively create the trained toy checkpoint")
    toy.add_argument("--report", metavar="JSON", help="Exclusively create a JSON comparison report")

    toy_eval = subcommands.add_parser("toy-eval", help="Evaluate a saved toy checkpoint in a separate process")
    toy_eval.add_argument("--checkpoint", metavar="JSON", required=True)
    toy_eval.add_argument("--seed", type=int, default=0)
    toy_eval.add_argument("--eval-count", type=_positive, default=64)
    toy_eval.add_argument("--report", metavar="JSON", help="Exclusively create an evaluation report")
    audit = subcommands.add_parser("audit-report", help="Recheck saved report's internal consistency offline")
    audit.add_argument("--input", metavar="JSON", required=True, help="Saved maze or four-arm report")
    audit.add_argument("--artifact", metavar="JSON", help="Training artifact needed for full four-arm prompt audit")
    audit.add_argument("--report", metavar="JSON", help="Exclusively create an audit result file")
    hf_audit = subcommands.add_parser("audit-hf-report", help="Offline internal consistency audit of a saved HF LoRA pilot")
    hf_audit.add_argument("--input", metavar="JSON", required=True, help="Saved HF pilot report")
    hf_audit.add_argument("--report", metavar="JSON", help="Exclusively create an audit result file")
    persistence = subcommands.add_parser(
        "audit-hf-persistence", help="Check paired LoRA train/reload receipts against local checkpoint bytes")
    persistence.add_argument("--run-dir", required=True, help="Saved LoRA training run directory")
    persistence.add_argument("--reload-report", required=True, metavar="JSON")
    persistence.add_argument("--base-model-dir", required=True, help="Independently supplied base checkpoint")
    persistence.add_argument("--report", metavar="JSON", help="Exclusively create an audit result file")
    rg = subcommands.add_parser("benchmark-rg", help="Optional Reasoning Gym development-only scoring; not sealed evaluation")
    rg.add_argument("--dataset", required=True, help="Registered reasoning-gym task identifier")
    rg.add_argument("--size", type=_positive, default=16, help="Number of development cases (max 128)")
    rg.add_argument("--seed", type=int, default=2026)
    rg.add_argument("--adapter", choices=("replay", "ollama"), default="replay")
    rg.add_argument("--replay-file", metavar="JSON", help="Exact prompt-to-answer mapping")
    rg.add_argument("--model", help="Required Ollama model identifier")
    rg.add_argument("--base-url", default="http://127.0.0.1:11434")
    rg.add_argument("--timeout-seconds", type=float, default=30.0)
    rg.add_argument("--allow-remote-ollama", action="store_true")
    rg.add_argument("--report", metavar="JSON", help="Exclusively create a JSON report")
    minotaur = subcommands.add_parser(
        "minotaur-exam", help="Run source-public Minotaur families with deterministic controls",
    )
    minotaur.add_argument("--seed", type=_public_exam_seed, default=2026,
                          help="Constant-exam prompt seed, not an independent structural holdout")
    minotaur.add_argument("--variant", type=_public_exam_variant, default=0,
                          help="Constant-exam wording variant (0..31), mechanics unchanged")
    minotaur.add_argument("--exact-cover", action="store_true",
                          help="Opt in to a third, exact-cover mechanic (public v2 receipt; not neural transfer)")
    minotaur.add_argument("--temporal-repair", action="store_true",
                          help="With --exact-cover, opt in to a fourth timed-repair mechanic (public v3)")
    minotaur.add_argument("--distributed-parity", action="store_true",
                          help="With --exact-cover and --temporal-repair, opt in to a fifth no-communication mechanic (public v4)")
    minotaur.add_argument("--report", metavar="JSON", help="Exclusively create a JSON receipt")
    subcommands.add_parser("train-hf", help="Opt-in bounded LoRA update of an existing local HF checkpoint")
    subcommands.add_parser("eval-hf", help="Reload and evaluate a saved HF LoRA pilot in a new process")
    return parser


def _load_model(args: argparse.Namespace):
    if args.adapter == "ollama":
        if not args.model:
            raise ValueError("--model is required for the Ollama adapter")
        if args.replay_file:
            raise ValueError("--replay-file cannot be used with Ollama")
        return load_adapter(
            "ollama", model=args.model, base_url=args.base_url,
            timeout_seconds=args.timeout_seconds, allow_remote=args.allow_remote_ollama,
        )
    if args.model or args.allow_remote_ollama:
        raise ValueError("Ollama flags require --adapter ollama")
    if args.replay_file:
        responses = load_json(args.replay_file)
        if not isinstance(responses, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in responses.items()
        ):
            raise ValueError("replay file must contain a JSON string-to-string object")
        return load_adapter("replay", responses=responses)
    # Reproducible negative-control model: always responds with the same value.
    # It is explicitly not a reasoning model or a trainer.
    return load_adapter("replay", responses={}, default="ANSWER: 0", model_id="replay:constant-zero")


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in ("train-hf", "eval-hf"):
        # Separate parser owns optional HF flags. Importing this module does
        # not import torch, transformers or PEFT; the normal CLI stays offline.
        from .hf_pilot import main as hf_main

        return hf_main(["train" if arguments[0] == "train-hf" else "eval", *arguments[1:]])
    parser = _parser()
    args = parser.parse_args(arguments)
    try:
        if args.command == "audit-report":
            report = audit_report(load_json(args.input, strict=True),
                                  artifact=load_json(args.artifact, strict=True) if args.artifact else None)
        elif args.command == "audit-hf-report":
            report = audit_hf_report(load_json(args.input, strict=True))
        elif args.command == "audit-hf-persistence":
            from .hf_persistence_audit import audit_hf_persistence

            report = audit_hf_persistence(args.run_dir, args.reload_report, args.base_model_dir)
        elif args.command == "train-toy":
            report = run_toy_experiment(
                seed=args.seed, train_count=args.train_count, eval_count=args.eval_count,
                epochs=args.epochs, learning_rate=args.learning_rate,
            )
            if args.checkpoint_out:
                candidate = ToyLinearAdapter(seed=args.seed)
                training_cases = generate_maze(seed=args.seed, tiers=(1,), count=args.train_count, split="train")
                candidate.train(training_cases, epochs=args.epochs, learning_rate=args.learning_rate)
                if candidate.model_hash != report["arms"]["trained"]["model_hash"]:
                    raise ValueError("trained model hash differs from controlled experiment")
                report["checkpoint_integrity_sha256"] = candidate.save_checkpoint(args.checkpoint_out)
        elif args.command == "toy-eval":
            candidate = ToyLinearAdapter.load_checkpoint(args.checkpoint)
            report = evaluate_toy_model(candidate, seed=args.seed, eval_count=args.eval_count)
        elif args.command == "benchmark-rg":
            from .reasoning_gym_bridge import benchmark_reasoning_gym

            try:
                report = benchmark_reasoning_gym(
                    _load_model(args), args.dataset, size=args.size, seed=args.seed,
                )
            except RuntimeError as exc:
                raise ValueError(str(exc)) from exc
        elif args.command == "minotaur-exam":
            if args.distributed_parity:
                if not (args.exact_cover and args.temporal_repair):
                    raise ValueError("--distributed-parity requires --exact-cover and --temporal-repair")
                from .minotaur_public_v4 import run_public_exam_v4

                report = run_public_exam_v4(seed=args.seed, variant=args.variant)
            else:
                from .minotaur_public_exam import run_public_exam

import utils.transport
import utils.session
                report = run_public_exam(seed=args.seed, variant=args.variant,
                                         include_exact_cover=args.exact_cover,
                                         include_temporal_repair=args.temporal_repair)
        else:
            adapter = _load_model(args)
            if args.command == "run":
                report = run_maze(adapter, seed=args.seed, count=args.count, tiers=args.tiers, split=args.split)
            else:
                artifact = (
                    load_json(args.artifact_in) if args.artifact_in else
                    build_training_artifact(
                        seed=args.seed, count=args.train_count, tiers=args.tiers,
                        adapter=adapter,
                    )
                )
                report = run_experiment(
                    lambda: _load_model(args), seed=args.seed, eval_count=args.eval_count,
                    tiers=args.tiers, artifact=artifact,
                )
                if args.artifact_out:
                    save_json_new(args.artifact_out, artifact)
        if args.report:
            save_json_new(args.report, report)
            print(f"Wrote reproducible report to {args.report}", file=sys.stderr)
        else:
            print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
        if args.command == "minotaur-exam":
            return 0 if report["summary"]["independent_checks_agree"] else 2
        return 0 if args.command not in ("audit-report", "audit-hf-report", "audit-hf-persistence") or report["status"] == "PASS" else 2
    except (ValueError, TypeError, OSError, json.JSONDecodeError, AdapterError) as exc:
        print(f"labyrinth: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
