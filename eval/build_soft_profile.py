#!/usr/bin/env python3
"""Build a soft-drift reference profile from benign MCP tool-call traces.

The output is `soft.json`: an alphabet, a deterministic acyclic automaton over prefixes of the
training traces, and canonical FNV-1a64 hashes of both the alpha abstraction and the profile
body. `alphaHash` and `profileHash` are computed from compact JSON with recursively sorted keys,
which is the same representation the Rust runtime uses.

Example:
    python3 eval/build_soft_profile.py \
        --alpha eval/policies/mcphunt/alpha.yaml \
        --dataset eval/data/stepshield-train.jsonl \
        --out eval/policies/mcphunt/soft.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1


def fnv1a64(data: bytes) -> int:
    value = FNV_OFFSET
    for byte in data:
        value ^= byte
        value = (value * FNV_PRIME) & MASK64
    return value


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def hash_hex(value) -> str:
    return f"{fnv1a64(canonical_json(value).encode('utf-8')):016x}"


def normalize_tool_match(raw, where: str):
    """Normalize a ToolMatch into exactly what serde_json emits for the Rust enum.

    The Rust `ArgumentPredicate` skips absent `contains`/`regex` fields and always serializes
    the detailed form's `arguments` list, even when empty.
    """
    if isinstance(raw, str):
        return raw
    if not isinstance(raw, dict):
        raise ValueError(f"{where}: match must be a tool name or an object")
    extra = set(raw) - {"name", "arguments"}
    if extra:
        raise ValueError(f"{where}: unknown match fields {sorted(extra)}")
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{where}: match.name must be a non-empty string")
    arguments = raw.get("arguments", [])
    if not isinstance(arguments, list):
        raise ValueError(f"{where}: match.arguments must be a list")
    normalized_arguments = []
    for index, predicate in enumerate(arguments):
        label = f"{where}.arguments[{index}]"
        if not isinstance(predicate, dict):
            raise ValueError(f"{label}: predicate must be an object")
        extra = set(predicate) - {"field", "contains", "regex"}
        if extra:
            raise ValueError(f"{label}: unknown predicate fields {sorted(extra)}")
        field = predicate.get("field")
        if not isinstance(field, str) or not field:
            raise ValueError(f"{label}: predicate.field must be a non-empty string")
        normalized = {"field": field}
        for key in ("contains", "regex"):
            if key in predicate:
                value = predicate[key]
                if not isinstance(value, str):
                    raise ValueError(f"{label}.{key}: must be a string")
                normalized[key] = value
        normalized_arguments.append(normalized)
    return {"name": name, "arguments": normalized_arguments}


def normalize_alpha(raw) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("alpha: top level must be an object")
    extra = set(raw) - {"defaultSymbol", "rules"}
    if extra:
        raise ValueError(f"alpha: unknown fields {sorted(extra)}")
    default = raw.get("defaultSymbol")
    if not isinstance(default, str) or not default:
        raise ValueError("alpha: defaultSymbol must be a non-empty string")
    rules = raw.get("rules")
    if not isinstance(rules, list):
        raise ValueError("alpha: rules must be a list")
    normalized_rules = []
    for index, rule in enumerate(rules):
        label = f"alpha.rules[{index}]"
        if not isinstance(rule, dict):
            raise ValueError(f"{label}: rule must be an object")
        extra = set(rule) - {"symbol", "match"}
        if extra:
            raise ValueError(f"{label}: unknown fields {sorted(extra)}")
        symbol = rule.get("symbol")
        if not isinstance(symbol, str) or not symbol:
            raise ValueError(f"{label}: symbol must be a non-empty string")
        if "match" not in rule:
            raise ValueError(f"{label}: match is required")
        normalized_rules.append(
            {"symbol": symbol, "match": normalize_tool_match(rule["match"], label)}
        )
    return {"defaultSymbol": default, "rules": normalized_rules}


def render_value(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def tool_match_matches(match, tool: str, arguments) -> bool:
    if isinstance(match, str):
        return match == tool
    if match["name"] != tool:
        return False
    for predicate in match["arguments"]:
        if not isinstance(arguments, dict) or predicate["field"] not in arguments:
            return False
        text = render_value(arguments[predicate["field"]])
        if "contains" in predicate and predicate["contains"].lower() not in text.lower():
            return False
        if "regex" in predicate:
            try:
                if re.search(predicate["regex"], text) is None:
                    return False
            except re.error:
                # Rust treats an invalid regex as a predicate that never matches.
                return False
    return True


def classify(alpha: dict, tool: str, arguments) -> str:
    for rule in alpha["rules"]:
        if tool_match_matches(rule["match"], tool, arguments):
            return rule["symbol"]
    return alpha["defaultSymbol"]


def build_minimized_prefix_dfa(sequences: list[list[str]], alphabet: list[str]):
    index = {symbol: position for position, symbol in enumerate(alphabet)}
    # Trie nodes are created in parent-before-child order, so reverse node order is bottom-up.
    nodes: list[dict[int, int]] = [{}]
    for sequence in sequences:
        node = 0
        for symbol in sequence:
            symbol_id = index[symbol]
            child = nodes[node].get(symbol_id)
            if child is None:
                child = len(nodes)
                nodes[node][symbol_id] = child
                nodes.append({})
            node = child

    # Merge equivalent subtrees. Every node is accepting (the language is prefix-closed), so
    # equivalence is just equality of the outgoing canonical edges.
    intern: dict[tuple, int] = {}
    canonical_of = [0] * len(nodes)
    canonical_edges: dict[int, tuple] = {}
    for node in range(len(nodes) - 1, -1, -1):
        edges = tuple(
            sorted((symbol, canonical_of[child]) for symbol, child in nodes[node].items())
        )
        canonical = intern.get(edges)
        if canonical is None:
            canonical = len(intern)
            intern[edges] = canonical
            canonical_edges[canonical] = edges
        canonical_of[node] = canonical

    root = canonical_of[0]
    state_of = {root: 0}
    order = [root]
    transitions = []
    cursor = 0
    while cursor < len(order):
        canonical = order[cursor]
        cursor += 1
        from_state = state_of[canonical]
        for symbol, child_canonical in canonical_edges[canonical]:
            to_state = state_of.get(child_canonical)
            if to_state is None:
                to_state = len(order)
                state_of[child_canonical] = to_state
                order.append(child_canonical)
            transitions.append({"from": from_state, "symbol": symbol, "to": to_state})
    transitions.sort(key=lambda item: (item["from"], item["symbol"], item["to"]))
    return transitions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alpha", required=True, help="alpha.yaml path")
    parser.add_argument("--dataset", required=True, help="JSONL dataset path")
    parser.add_argument("--out", required=True, help="output soft.json path")
    parser.add_argument("--label", default="clean", help="label of benign traces (default: clean)")
    parser.add_argument("--dataset-name", default=None, help="metadata dataset label")
    parser.add_argument(
        "--collapse-repeats",
        action="store_true",
        help="collapse consecutive repetitions a,a,... to one a while building the reference language",
    )
    args = parser.parse_args()

    alpha_raw = yaml.safe_load(Path(args.alpha).read_text(encoding="utf-8"))
    alpha = normalize_alpha(alpha_raw)
    alpha_hash = hash_hex(alpha)

    sequences: list[list[str]] = []
    used_ids: list[str] = []
    with Path(args.dataset).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("label") != args.label:
                continue
            calls = record.get("calls")
            if not isinstance(calls, list):
                raise ValueError(f"line {line_number}: calls must be a list")
            symbols = []
            for call in calls:
                tool = call.get("tool")
                if not isinstance(tool, str):
                    raise ValueError(f"line {line_number}: call.tool must be a string")
                symbols.append(classify(alpha, tool, call.get("arguments")))
            if args.collapse_repeats:
                collapsed = []
                for symbol in symbols:
                    if not collapsed or collapsed[-1] != symbol:
                        collapsed.append(symbol)
                symbols = collapsed
            sequences.append(symbols)
            if isinstance(record.get("trajectory_id"), str):
                used_ids.append(record["trajectory_id"])

    if not sequences:
        print(f"no traces with label {args.label!r} in {args.dataset}", file=sys.stderr)
        return 2
    alphabet = sorted({symbol for sequence in sequences for symbol in sequence})
    if not alphabet:
        print("benign traces contain no abstract symbols", file=sys.stderr)
        return 2

    transitions = build_minimized_prefix_dfa(sequences, alphabet)
    num_states = 1 + max(
        [0] + [transition["from"] for transition in transitions] + [
            transition["to"] for transition in transitions
        ]
    )
    accepting = list(range(num_states))
    body = {
        "version": 1,
        "alphaHash": alpha_hash,
        "alphabet": alphabet,
        "numStates": num_states,
        "initialState": 0,
        "acceptingStates": accepting,
        "transitions": transitions,
    }
    profile_hash = hash_hex(body)
    profile = dict(body)
    profile["profileHash"] = profile_hash
    profile["metadata"] = {
        "dataset": args.dataset_name or Path(args.dataset).stem,
        "alphaFile": str(args.alpha),
        "trainTraces": len(sequences),
        "generator": "eval/build_soft_profile.py",
    }
    if used_ids:
        profile["metadata"]["splitHash"] = hash_hex(used_ids)

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"wrote {output}: states={num_states} transitions={len(transitions)} "
        f"traces={len(sequences)} symbols={len(alphabet)} alphaHash={alpha_hash} "
        f"profileHash={profile_hash}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
