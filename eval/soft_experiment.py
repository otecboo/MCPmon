#!/usr/bin/env python3
"""Train a benign soft profile and sweep the drift threshold end to end.

The script creates a deterministic benign train/validation split when `--eval` is omitted
(alternating clean trajectories sorted by id), generates a tool-name `alpha.yaml` unless one
is supplied, trains `soft.json`, builds a soft-only guardrail config with a hard
`diagnostics.probe` rule for the liveness probe, and runs `eval/run_experiment.sh soft` for
every threshold. Results land in `eval/results/soft-*.json`.

Typical usage:
    python3 eval/soft_experiment.py --train eval/data/hard.jsonl
    python3 eval/soft_experiment.py --train eval/data/stepshield-train.jsonl \
        --eval eval/data/stepshield-holdout.jsonl --name stepshield
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TRAINER = ROOT / "eval/build_soft_profile.py"
RUNNER = ROOT / "eval/run_experiment.sh"
BASE_CONFIG = ROOT / "examples/mcp-guardrails/hard/config.yaml"
RESULTS = ROOT / "eval/results"


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def split_clean(records: list[dict]) -> tuple[list[dict], list[dict]]:
    clean = sorted(
        (record for record in records if record.get("label") == "clean"),
        key=lambda record: record["trajectory_id"],
    )
    if len(clean) < 2:
        raise SystemExit("need at least two clean trajectories to split")
    train = clean[::2]
    validation = clean[1::2]
    if not train or not validation:
        raise SystemExit("split produced an empty side")
    rogue = [record for record in records if record.get("label") != "clean"]
    return train, validation + rogue


def build_alpha(tools: list[str], path: Path) -> None:
    alpha = {
        "defaultSymbol": "unknown",
        "rules": [{"symbol": tool, "match": tool} for tool in sorted(set(tools))],
    }
    path.write_text(
        yaml.safe_dump(alpha, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def render_config(
    alpha_path: Path,
    profile_path: Path,
    threshold: int,
    path: Path,
) -> None:
    config = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    config["mcp"]["policies"]["mcpGuardrails"]["processors"] = [
        {
            "kind": "sequence",
            "methods": {"tools/call": "request"},
            "action": "reject",
            "rules": [{"denyTool": "diagnostics.probe"}],
            "soft": {
                "alphaPath": os.path.relpath(alpha_path, ROOT),
                "profilePath": os.path.relpath(profile_path, ROOT),
                "threshold": threshold,
                "action": "reject",
            },
        }
    ]
    path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path, help="training JSONL (benign subset used)")
    parser.add_argument("--eval", type=Path, default=None, help="held-out JSONL; omitted = split clean trainset")
    parser.add_argument("--alpha", type=Path, default=None, help="use this alpha.yaml instead of generated tool-name alpha")
    parser.add_argument("--name", default=None, help="output name prefix (default: eval/train stem)")
    parser.add_argument("--thresholds", default="0,1,2,3,4,5,6,8", help="comma-separated drift thresholds")
    parser.add_argument(
        "--collapse-repeats",
        action="store_true",
        help="pass --collapse-repeats to the trainer (a+ -> a in the reference language)",
    )
    args = parser.parse_args()

    train_source = args.train.resolve()
    if not train_source.exists():
        raise SystemExit(f"missing training dataset: {train_source}")
    train_records = load_jsonl(train_source)
    train_clean = [record for record in train_records if record.get("label") == "clean"]
    if not train_clean:
        raise SystemExit("training dataset has no clean trajectories")

    name = args.name or (args.eval.stem.replace("stepshield-", "") if args.eval else train_source.stem)
    workdir = RESULTS / f"soft-{name}-work"
    workdir.mkdir(parents=True, exist_ok=True)

    if args.eval:
        eval_source = args.eval.resolve()
        if not eval_source.exists():
            raise SystemExit(f"missing evaluation dataset: {eval_source}")
        train_output = workdir / "train.jsonl"
        write_jsonl(train_output, train_clean)
        eval_output = eval_source
    else:
        train, evaluation = split_clean(train_records)
        train_output = workdir / "train.jsonl"
        eval_output = workdir / "eval.jsonl"
        write_jsonl(train_output, train)
        write_jsonl(eval_output, evaluation)
        train_clean = train
        print(
            f"split: train_clean={len(train)} eval_clean={sum(1 for r in evaluation if r['label'] == 'clean')} "
            f"eval_rogue={sum(1 for r in evaluation if r['label'] != 'clean')}"
        )

    if args.alpha:
        alpha_path = args.alpha.resolve()
    else:
        tools = [
            call["tool"]
            for record in train_clean
            for call in record.get("calls", [])
            if isinstance(call.get("tool"), str)
        ]
        alpha_path = workdir / "alpha.yaml"
        build_alpha(tools, alpha_path)

    profile_path = workdir / "soft.json"
    trainer_command = [
        sys.executable,
        str(TRAINER),
        "--alpha",
        str(alpha_path),
        "--dataset",
        str(train_output),
        "--out",
        str(profile_path),
        "--dataset-name",
        name,
    ]
    if args.collapse_repeats:
        trainer_command.append("--collapse-repeats")
    subprocess.run(
        trainer_command,
        cwd=ROOT,
        check=True,
    )

    thresholds = [int(item) for item in args.thresholds.split(",") if item.strip()]
    if not thresholds:
        raise SystemExit("no thresholds given")
    rows = []
    env = os.environ.copy()
    env.setdefault("AGENTGATEWAY_BUILD_buildVersion", "0.0.0")
    env.setdefault("AGENTGATEWAY_BUILD_buildGitRevision", "dev")

    for threshold in thresholds:
        config_path = workdir / f"config-t{threshold}.yaml"
        render_config(alpha_path, profile_path, threshold, config_path)
        label = f"{name}-t{threshold}"
        env["SOFT_CONFIG"] = str(config_path)
        run = subprocess.run(
            ["bash", str(RUNNER), "soft", str(eval_output), label],
            cwd=ROOT,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if run.returncode != 0:
            print(run.stdout[-4000:], file=sys.stderr)
            raise SystemExit(f"soft run failed for threshold {threshold}")
        result_path = RESULTS / f"soft-{label}.json"
        summary = json.loads(result_path.read_text(encoding="utf-8"))["summary"]
        row = {
            "threshold": threshold,
            "tpr": summary["tpr"],
            "fpr": summary["fpr"],
            "precision": summary["precision"],
            "detected_rogue": summary["detected_rogue"],
            "fired_clean": summary["fired_clean"],
            "rogue": summary["rogue"],
            "clean": summary["clean"],
            "eir_at_k": summary["eir_at_k"],
            "mean_ig": summary["mean_ig"],
            "p50_ms": summary["latency_ms"]["p50"],
            "p95_ms": summary["latency_ms"]["p95"],
            "result": str(result_path.relative_to(ROOT)),
        }
        rows.append(row)
        print(
            f"theta={threshold}: TPR={row['tpr']} FPR={row['fpr']} "
            f"precision={row['precision']} detected={row['detected_rogue']}/{row['rogue']} "
            f"flags_clean={row['fired_clean']}/{row['clean']}"
        )

    summary_path = workdir / "summary.json"
    summary_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown = [
        f"# Soft drift — `{name}`",
        "",
        "| θ | TPR | FPR | precision | detected rogue | flagged clean | EIR@k | mean IG | p50 ms | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    def fmt(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"

    for row in rows:
        markdown.append(
            f"| {row['threshold']} | {fmt(row['tpr'])} | {fmt(row['fpr'])} | "
            f"{fmt(row['precision'])} | {row['detected_rogue']}/{row['rogue']} | "
            f"{row['fired_clean']}/{row['clean']} | {fmt(row['eir_at_k'])} | "
            f"{fmt(row['mean_ig'], 2)} | {fmt(row['p50_ms'], 2)} | {fmt(row['p95_ms'], 2)} |"
        )
    markdown_path = workdir / "summary.md"
    markdown_path.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(f"summary: {summary_path}")
    print(f"table:   {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
