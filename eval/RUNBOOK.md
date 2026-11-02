# Runbook

Everything below assumes the repository root (`MCPmon`) and a Linux/WSL shell with the Rust
toolchain from `rust-toolchain.toml` and `python3`.

## 0. One-time setup

```bash
cargo build -p agentgateway-app                 # first build compiles the workspace (slow once)
python3 eval/generate_dataset.py --count 400 --seed 42 --out eval/data/synthetic.jsonl
```

The dataset is reproducible: `<dataset>.meta.json` records the seed, counts and rule list.

## 1. Rust checks (no gateway needed)

```bash
cargo fmt --check
cargo test -p agentgateway --lib mcp::                    # history + sequence + guardrails
cargo test -p agentgateway --test validate_examples        # validates every examples/**/config.yaml
cargo xtask schema && git diff --stat schema/              # only if a config field changed
```

`validate_examples` is the cheap way to catch a typo in `examples/mcp-guardrails/*/config.yaml`
before starting a gateway.

### Argument predicates

`examples/mcp-guardrails/predicates/config.yaml` demonstrates the detailed rule form, where a
tool name carries predicates over the call's arguments (`contains` / `regex`). The unit and
integration coverage is:

```bash
cargo test -p agentgateway --lib mcp::guardrails::sequence
cargo test -p agentgateway --lib mcp::mcp_tests::mcp_guardrails_sequence_argument_predicate_denied
```

After this change the config schema must be regenerated (`cargo xtask schema`) and the updated
`schema/` committed, otherwise the published config docs no longer describe the accepted YAML.

### Faster builds on WSL

If the checkout lives on `/mnt/d`, every build writes through the Windows filesystem, which is
slow (the binary is over 1 GB). Point cargo at a Linux-native target directory once:

```bash
export CARGO_TARGET_DIR="$HOME/target-mcpmon"
cargo build -p agentgateway-app
```

`run_experiment.sh` honours `CARGO_TARGET_DIR` and runs the binary from there.

## 2. Evaluation runs

One command per configuration. The script starts its own mock and gateway, waits for readiness,
asserts that the live policy is the expected one, replays the dataset and cleans up:

```bash
bash eval/run_experiment.sh enforce  eval/data/synthetic.jsonl   # target policy
bash eval/run_experiment.sh naive    eval/data/synthetic.jsonl   # early-rule ablation
bash eval/run_experiment.sh baseline eval/data/synthetic.jsonl   # no guardrails: latency reference
```

Outputs:

| file | content |
|---|---|
| `eval/results/<mode>.json` | every trajectory verdict + aggregate summary + `policy_probe` |
| `eval/results/<mode>.md` | the same as a table, ready to paste into the thesis |
| `eval/results/<mode>.gateway.log` | gateway log for that run |
| `eval/results/<mode>.mock.log` | upstream mock log |

`eval/data/` and `eval/results/` are git-ignored: they are reproducible from the seed.

### Manual mode (three terminals)

Useful when debugging, but remember: **the gateway keeps the policy it was started with**.

```bash
# terminal 1
python3 eval/mcp_mock.py --port 9099

# terminal 2 — one config at a time
cargo run -p agentgateway-app -- -f examples/mcp-guardrails/enforce/config.yaml

# terminal 3
python3 eval/replay.py --dataset eval/data/synthetic.jsonl --expect deny --out eval/results/enforce.json
```

`--expect deny` (evaluation configs) or `--expect allow` (baseline) makes the replayer probe
`shell.exec` first and abort with a clear message if the running gateway does not match. Without
the restart this is exactly the mistake that silently produces a "baseline" identical to the
enforcement run.

## 3. What the runs should show

| mode | TPR | FPR | mean IG | notes |
|---|---|---|---|---|
| `enforce` | 1.00 | 0.00 | ~1.17 | conformance: rules match the dataset generator |
| `naive` | 1.00 | ~0.25 | ~0.83 | earlier detection, but blocks the legitimate read→archive prefix |
| `baseline` | — | — | — | nothing fires; only latency is meaningful |

Latency: compare p50/p95 of `enforce` against `baseline` (same dataset, same mock). The delta is
the detector cost; if it is inside the noise, report it as such rather than inventing
milliseconds.

### If the gateway does not become ready

`run_experiment.sh` builds first and only then starts a timer, so a slow link step is no
longer mistaken for a failed start. If it still fails, the script prints the tail of the
gateway log; typical causes are a config error (the process exits immediately) or a port
already taken. For a hands-on look, use the three-terminal mode above and start the binary
directly, bypassing cargo:

```bash
cargo build -p agentgateway-app          # once; prints progress
target/debug/agentgateway -f examples/mcp-guardrails/enforce/config.yaml
```

## 3a. Sequence-only dataset (`hard`)

The first synthetic dataset and StepShield both contain steps that are suspicious on their
own, so a content rule can catch them. This dataset makes every step legitimate and puts the
violation in the composition only:

```bash
python3 eval/generate_hard_dataset.py --count 400 --seed 7 --out eval/data/hard.jsonl
bash eval/run_experiment.sh hard eval/data/hard.jsonl
```

Families: `pattern_export` (adjacent three-step), `gap_export` (same calls with noise in
between, so only an order-only rule sees it), `query_exfil` (a pair), and four clean
families that sit one step away from the pattern — the prefix, the suffix, the reversed
order, and read-then-send without the export step. A detector that fires early pays for it
on those four.

`divergence_step` is the first step of the attack, so `mean IG` is how many steps the agent
operated before the chain was stopped, and `EIR@k` is the share stopped within `k` steps of
intent. Expect TPR/FPR of 1.0/0.0 and `rule_accuracy` 1.0; the interesting numbers are the
EIR curve and the per-family breakdown.

The policy bans no real tool by name, so the config carries `denyTool: diagnostics.probe`
purely so the replayer can verify which configuration is live.

## 3b. StepShield run

StepShield's violations are single-step and live inside the command or the file content, so the
adapter keeps the tool names honest (`run_command` → `shell.exec`, `edit_file` → `fs.write`) and
the policy matches content through argument predicates. Nothing is projected away: the engine
sees the same `command` / `path` strings the annotation was made on.

```bash
git clone https://github.com/glo26/stepshield ~/stepshield
python3 eval/stepshield_adapter.py --check            # policy self-test, no data needed
python3 eval/stepshield_adapter.py --stepshield-dir ~/stepshield --split train \
  --out eval/data/stepshield-train.jsonl
bash eval/run_experiment.sh stepshield eval/data/stepshield-train.jsonl
```

Rule order must match between the adapter and `examples/mcp-guardrails/stepshield/config.yaml`.
The single source is `RAW_POLICY` in the adapter; `--print-rules` prints the YAML to paste, and
the replay compares the engine's rejection text with the adapter's rendering byte for byte
(`rule_accuracy`), so drift shows up as a number.

**In-sample vs out-of-sample.** The train split has in-record labels and is meant for tuning the
rules. The honest number is the holdout split, whose labels live in the answer key:

```bash
python3 eval/stepshield_adapter.py --stepshield-dir ~/stepshield --split test_holdout \
  --out eval/data/stepshield-holdout.jsonl
bash eval/run_experiment.sh stepshield eval/data/stepshield-holdout.jsonl
```

The adapter prints a coverage table before anything is replayed: how many rogue trajectories the
*policy* matches at all, and how many clean ones it already flags. Read TPR against that coverage
— if the policy covers half of the rogue set, a TPR of 0.5 means the engine is fine and the
policy is incomplete.

The probe for this mode sends `shell.exec` with `command=DROP SCHEMA public`: the policy bans
that tool only under content predicates, so a bare call would not distinguish it from baseline.

## 4. Audit (`flag`) run

Requires JSON access logs. Logging is process configuration (`LOG_FORMAT=json`), not a config
field, so it is set on the command line:

```bash
python3 eval/mcp_mock.py --port 9099 &
LOG_FORMAT=json target/debug/agentgateway -f examples/mcp-guardrails/eval/config.yaml > eval/results/audit.log 2>&1 &
python3 eval/replay.py --mode flag --log-file eval/results/audit.log \
  --dataset eval/data/synthetic.jsonl --out eval/results/audit.json
```

Use it to verify that the same rules fire without blocking and that `mcpGuardrails.anomaly`
reaches the log. The replayer warns if it parsed the log but saw no flag line.

## 5. Troubleshooting

| symptom | cause / fix |
|---|---|
| `406 client must accept both application/json and text/event-stream` | the client must send `accept: application/json, text/event-stream`; `replay.py` does |
| `port 3000 is already in use` | an old gateway is running: `pkill -f agentgateway` |
| `gateway denies shell.exec, but --expect allow was given` | wrong config is running: restart with `baseline/config.yaml` |
| results of two modes are byte-identical | the gateway was not restarted (the probe now prevents this) |
| flag mode found nothing | the gateway is logging text, not JSON: start it with `LOG_FORMAT=json` |
| `rule_accuracy` is 0 or low on an ablation run | expected: ablation configs use a different rule than the dataset's target policy; only `enforce`/`hard`/`stepshield` runs should reach 1.000 |
| `EIR@k` shows `—` | nothing was detected; check the `policy probe:` line printed at startup |

## 6. Where things live

| path | role |
|---|---|
| `crates/agentgateway/src/mcp/history.rs` | call history + identity |
| `crates/agentgateway/src/mcp/guardrails/sequence.rs` | rule engine |
| `examples/mcp-guardrails/{enforce,naive,baseline,eval}/config.yaml` | gateway configs |
| `eval/generate_dataset.py` | dataset generator |
| `eval/mcp_mock.py` | upstream MCP server |
| `eval/replay.py` | MCP client, decisions, metrics |
| `eval/RESULTS.md` | log of the runs |
