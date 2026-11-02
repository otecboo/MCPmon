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

Both sides of a chain accept the detailed form. The completing call is matched against its live
arguments; earlier calls are matched against a bounded snapshot recorded with each history entry:

```yaml
- denyAfter:
    before:
      name: shell.exec
      arguments:
      - field: command
        contains: "cat .env"
    after:
      name: shell.exec
      arguments:
      - field: command
        contains: "curl"
```

This is what makes chains expressible when one tool covers everything: without the snapshot,
`before: shell.exec` would also match the completing call and the rule would collapse into
"any command, then curl". The snapshot keeps the first `MAX_ARG_FIELDS` top-level scalar fields,
truncates each value, and caps the total text per call, so a session's memory stays bounded; a
field that did not fit simply cannot match.

## Verified behaviour

```bash
cargo test -p agentgateway --lib mcp::guardrails::sequence
cargo test -p agentgateway --lib sequence_argument_predicate
cargo test -p agentgateway --lib mcp::history::tests::argument_snapshot
```

`deny_after_can_constrain_both_sides_by_content` is the canonical case: `ls -> pwd` passes,
`cat .env` alone passes, `curl` alone passes, and `cat .env -> curl` is rejected. The integration
test drives the same predicate through the real MCP path with the same tool on both sides.

## Schema

The config shape changed, so regenerate the published schema and commit it:

```bash
cargo xtask schema
```
