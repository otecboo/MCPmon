# Argument predicates

The rules in this directory look inside `tools/call` arguments, not only at the tool name.
`denyTool: shell.exec` cannot tell `ls` from `rm -rf`; the detailed form can:

```yaml
- denyTool:
    name: shell.exec
    arguments:
    - field: command
      regex: '(?i)\brm\s+-[a-z]*[rf]'
```

Both forms are accepted, so existing string-only rules keep working unchanged.

## Semantics

| field | meaning |
|---|---|
| `name` | tool name, matched exactly, same namespace rules as the bare form |
| `arguments[].field` | top-level field of the call's `arguments` object |
| `arguments[].contains` | case-insensitive substring test |
| `arguments[].regex` | Rust `regex` match against the field rendered as text |

All predicates of a rule must match. A missing field never matches. A predicate with
neither `contains` nor `regex`, or with an invalid regex, is reported by `load_warnings`
and never matches at runtime — a broken rule cannot silently allow traffic.

`denyAfter` and `denyPattern` compare earlier steps **by name** and evaluate predicates
for the call being decided: the history records tool names only, so a rule constrains the
completing call. Extending history with argument snapshots is a separate change.

## Verified behaviour

```bash
cargo test -p agentgateway --lib mcp::guardrails::sequence
cargo test -p agentgateway --lib mcp::mcp_tests::mcp_guardrails_sequence_argument_predicate_denied
```

The second test goes through the real MCP path: the same tool with `n = 1` passes and
with `n = 4` is rejected by the predicate.

## Schema

The config shape changed, so regenerate the published schema and commit it:

```bash
cargo xtask schema
```
