//! v2 pattern grammar, symbolic NFA compiler and runnable matcher.
//!
//! This module is the runtime-independent first half of the v2 engine. It defines the
//! declarative event-pattern grammar, compiles a pattern into a symbolic epsilon-NFA whose
//! transitions are guarded by the existing [`ToolMatch`] predicates, and simulates that NFA
//! over an event stream without ever determinizing it.
//!
//! # Grammar
//!
//! ```text
//! pattern := call | any | not(atom)
//!          | seq(pattern+) | alt(pattern*)
//!          | repeat(pattern, min, max?) | within(steps, pattern)
//! ```
//!
//! YAML/JSON uses external tags: `{call: "notes.read"}`, `any`, `{seq: [...]}`,
//! `{alt: [...]}`, `{repeat: {min: 0, max: 3, pattern: ...}}`,
//! `{within: {steps: 5, pattern: ...}}`.
//!
//! # Semantics
//!
//! A rule fires at the current event when the observed chain has a **suffix** accepted by the
//! pattern. The simulator starts a fresh run at every event, so the language is suffix-closed
//! and detection always happens on the first completing call — the same tail property the v1
//! `denyPattern` had. A pattern that accepts the empty sequence is rejected at compile time:
//! with suffix semantics it would fire on every call.
//!
//! `within` bounds the number of calls in the matched suffix, not wall-clock time; the
//! result is still a regular language, compiled as a layered product of the inner NFA.
//!
//! # v1 compatibility
//!
//! [`legacy_pattern`] maps the three existing rule forms onto this grammar:
//!
//! * `denyTool(m)` -> `Call(m)`;
//! * `denyPattern([m1, ..., mk])` -> `Seq(Call(m1), ..., Call(mk))`;
//! * `denyAfter(before, after)` ->
//!   `Seq(Call(before), Repeat(Any, 0..), Call(after))`.
//!
//! The v1 engine is still the one wired into `SequenceRule`; this module is the grammar and
//! compiler that the session-state monitor will consume in the next step.

#![allow(dead_code)]

use std::collections::HashMap;

use crate::mcp::guardrails::sequence::{SequenceAction, SequenceRule, ToolMatch};
use crate::{apply, schema, schema_enum};

/// Upper bound on NFA states one compiled pattern may allocate.
pub const MAX_PATTERN_STATES: usize = 4096;

/// Pattern grammar for v2 sequence policies.
#[apply(schema!)]
pub enum Pattern {
	/// Match a single call (tool name plus optional argument predicates).
	Call(ToolMatch),
	/// Match any single call.
	Any,
	/// Match any single call that does not satisfy the inner tool matcher.
	Not(ToolMatch),
	/// Match the inner patterns consecutively.
	Seq(Vec<Pattern>),
	/// Match one of the inner patterns.
	Alt(Vec<Pattern>),
	/// Repeat the inner pattern `min..=max` times; `max` absent means unbounded.
	Repeat {
		/// Minimum number of repetitions (default 0).
		#[serde(default)]
		min: usize,
		/// Maximum number of repetitions; absent means unbounded.
		#[serde(default)]
		max: Option<usize>,
		/// Repeated pattern.
		pattern: Box<Pattern>,
	},
	/// Match the inner pattern using at most `steps` calls.
	Within {
		/// Maximum number of calls in the matched suffix.
		steps: usize,
		/// Bounded pattern.
		pattern: Box<Pattern>,
	},
}

/// Rule severity carried to logs and metrics.
#[apply(schema_enum!)]
#[derive(Default)]
pub enum Severity {
	#[default]
	Low,
	Medium,
	High,
	Critical,
}

/// A v2 rule: optional id/severity/action plus the pattern that defines the violation.
#[apply(schema!)]
pub struct RuleSpec {
	/// Stable identifier used in logs and metrics; generated from the index when absent.
	#[serde(default)]
	pub id: Option<String>,
	/// Optional severity, for downstream triage.
	#[serde(default)]
	pub severity: Option<Severity>,
	/// Optional per-rule action; defaults to the processor action when absent.
	#[serde(default)]
	pub action: Option<SequenceAction>,
	/// The pattern; the rule fires when the observed chain has a suffix that matches it.
	pub when: Pattern,
}

/// Compiles the three v1 rule forms into the v2 pattern grammar.
///
/// v1 bounded history at 64 calls; the v2 pattern engine has no such limit. On chains shorter
/// than the window the two are equivalent (verified by the tests below).
pub fn legacy_pattern(rule: &SequenceRule) -> Option<Pattern> {
	match rule {
		SequenceRule::DenyTool(matcher) => Some(Pattern::Call(matcher.clone())),
		SequenceRule::DenyAfter { before, after } => Some(Pattern::Seq(vec![
			Pattern::Call(before.clone()),
			Pattern::Repeat {
				min: 0,
				max: None,
				pattern: Box::new(Pattern::Any),
			},
			Pattern::Call(after.clone()),
		])),
		SequenceRule::DenyPattern(sequence) => {
			if sequence.is_empty() {
				// v1 never matched an empty sequence; an empty alternation is the empty language.
				Some(Pattern::Alt(Vec::new()))
			} else {
				let parts = sequence
					.iter()
					.cloned()
					.map(Pattern::Call)
					.collect::<Vec<_>>();
				Some(Pattern::Seq(parts))
			}
		},
	}
}

/// A guard on one symbol transition.
#[derive(Clone, Debug)]
enum Guard {
	Any,
	Atom { index: usize, negated: bool },
}

/// A symbol transition (consumes one call event).
#[derive(Clone, Debug)]
struct Transition {
	guard: Guard,
	to: usize,
}

/// One NFA state: epsilon edges and symbol transitions.
#[derive(Clone, Debug, Default)]
struct State {
	eps: Vec<usize>,
	trans: Vec<Transition>,
}

/// Builder for an epsilon-NFA with interned tool matchers.
struct Builder {
	states: Vec<State>,
	atoms: Vec<ToolMatch>,
	atom_index: HashMap<String, usize>,
}

impl Builder {
	fn new() -> Self {
		Self {
			states: Vec::new(),
			atoms: Vec::new(),
			atom_index: HashMap::new(),
		}
	}

	fn new_state(&mut self) -> usize {
		self.states.push(State::default());
		self.states.len() - 1
	}

	fn eps(&mut self, from: usize, to: usize) {
		if from != to {
			self.states[from].eps.push(to);
		}
	}

	fn atom(&mut self, matcher: &ToolMatch) -> usize {
		let key = matcher.describe();
		if let Some(index) = self.atom_index.get(&key) {
			return *index;
		}
		let index = self.atoms.len();
		self.atoms.push(matcher.clone());
		self.atom_index.insert(key, index);
		index
	}

	fn check_limit(&self) -> Result<(), String> {
		if self.states.len() > MAX_PATTERN_STATES {
			return Err(format!(
				"pattern exceeds the state budget ({} states, limit {MAX_PATTERN_STATES})",
				self.states.len()
			));
		}
		Ok(())
	}
}

/// A compiled fragment: start and accept state of the inner NFA.
struct Frag {
	start: usize,
	accept: usize,
}

fn single(b: &mut Builder, guard: Guard) -> Frag {
	let start = b.new_state();
	let accept = b.new_state();
	b.states[start].trans.push(Transition { guard, to: accept });
	Frag { start, accept }
}

fn compile_pattern(pattern: &Pattern, b: &mut Builder) -> Result<Frag, String> {
	b.check_limit()?;
	match pattern {
		Pattern::Call(matcher) => {
			let index = b.atom(matcher);
			Ok(single(
				b,
				Guard::Atom {
					index,
					negated: false,
				},
			))
		},
		Pattern::Not(matcher) => {
			let index = b.atom(matcher);
			Ok(single(
				b,
				Guard::Atom {
					index,
					negated: true,
				},
			))
		},
		Pattern::Any => Ok(single(b, Guard::Any)),
		Pattern::Seq(parts) => compile_seq(parts, b),
		Pattern::Alt(branches) => {
			let start = b.new_state();
			let accept = b.new_state();
			for branch in branches {
				let frag = compile_pattern(branch, b)?;
				b.eps(start, frag.start);
				b.eps(frag.accept, accept);
			}
			Ok(Frag { start, accept })
		},
		Pattern::Repeat { min, max, pattern } => {
			if let Some(max) = max {
				if *max < *min {
					return Err(format!("repeat: max ({max}) is smaller than min ({min})"));
				}
				if *max > MAX_PATTERN_STATES {
					return Err(format!(
						"repeat: max ({max}) exceeds the pattern state budget ({MAX_PATTERN_STATES})"
					));
				}
			}
			if *min > MAX_PATTERN_STATES {
				return Err(format!(
					"repeat: min ({min}) exceeds the pattern state budget ({MAX_PATTERN_STATES})"
				));
			}
			let start = b.new_state();
			let mut tail = start;
			for _ in 0..*min {
				let frag = compile_pattern(pattern, b)?;
				b.eps(tail, frag.start);
				tail = frag.accept;
			}
			let accept = b.new_state();
			match max {
				Some(max) => {
					for _ in *min..*max {
						let join = b.new_state();
						let frag = compile_pattern(pattern, b)?;
						b.eps(tail, join);
						b.eps(tail, frag.start);
						b.eps(frag.accept, join);
						tail = join;
					}
					b.eps(tail, accept);
				},
				None => {
					let loop_state = b.new_state();
					let frag = compile_pattern(pattern, b)?;
					b.eps(tail, loop_state);
					b.eps(loop_state, frag.start);
					b.eps(frag.accept, loop_state);
					b.eps(loop_state, accept);
				},
			}
			Ok(Frag { start, accept })
		},
		Pattern::Within { steps, pattern } => {
			let mut sub = Builder::new();
			let frag = compile_pattern(pattern, &mut sub)?;
			embed_within(b, sub, &frag, *steps)
		},
	}
}

fn compile_seq(parts: &[Pattern], b: &mut Builder) -> Result<Frag, String> {
	let Some((first, rest)) = parts.split_first() else {
		// Empty concatenation is epsilon; it compiles when used inside a larger pattern.
		let start = b.new_state();
		let accept = b.new_state();
		b.eps(start, accept);
		return Ok(Frag { start, accept });
	};
	let first = compile_pattern(first, b)?;
	let start = first.start;
	let mut tail = first.accept;
	for part in rest {
		let frag = compile_pattern(part, b)?;
		b.eps(tail, frag.start);
		tail = frag.accept;
	}
	Ok(Frag {
		start,
		accept: tail,
	})
}

/// Embeds `sub` bounded to at most `steps` consumed calls into `main`.
///
/// Each sub-state is replicated once per layer `0..=steps`; symbol transitions advance a layer,
/// epsilon transitions stay in the layer, and every layer's accept state links to one final
/// accept. Because every symbol transition consumes a layer step, any accepted path uses at
/// most `steps` calls. This keeps the language regular and the state count
/// `O(states(sub) * (steps + 1))`.
fn embed_within(
	main: &mut Builder,
	sub: Builder,
	frag: &Frag,
	steps: usize,
) -> Result<Frag, String> {
	let per_layer = sub.states.len();
	let layers = steps
		.checked_add(1)
		.ok_or_else(|| "within: step window overflows".to_string())?;
	let total = per_layer
		.checked_mul(layers)
		.ok_or_else(|| "within: state count overflows".to_string())?;
	if main.states.len().saturating_add(total).saturating_add(1) > MAX_PATTERN_STATES {
		return Err(format!(
			"within({steps}): pattern exceeds the state budget ({MAX_PATTERN_STATES})"
		));
	}
	let base = main.states.len();
	for _ in 0..total {
		main.new_state();
	}
	let state = |layer: usize, s: usize| base + layer * per_layer + s;
	let atom_map = sub
		.atoms
		.iter()
		.map(|atom| main.atom(atom))
		.collect::<Vec<_>>();
	for layer in 0..layers {
		for (s, src) in sub.states.iter().enumerate() {
			let target = state(layer, s);
			for &eps_to in &src.eps {
				main.eps(target, state(layer, eps_to));
			}
			if layer < steps {
				for tr in &src.trans {
					let guard = match tr.guard {
						Guard::Any => Guard::Any,
						Guard::Atom { index, negated } => Guard::Atom {
							index: atom_map[index],
							negated,
						},
					};
					main.states[target].trans.push(Transition {
						guard,
						to: state(layer + 1, tr.to),
					});
				}
			}
		}
	}
	let accept = main.new_state();
	for layer in 0..layers {
		main.eps(state(layer, frag.accept), accept);
	}
	Ok(Frag {
		start: state(0, frag.start),
		accept,
	})
}

/// A compiled symbolic NFA for one pattern.
#[derive(Clone, Debug)]
pub struct CompiledPattern {
	nfa: Nfa,
}

#[derive(Clone, Debug)]
struct Nfa {
	states: Vec<State>,
	start: usize,
	accept: usize,
	atoms: Vec<ToolMatch>,
}

impl CompiledPattern {
	/// Compiles a pattern, rejecting empty-matching patterns and state-budget overflows.
	pub fn compile(pattern: &Pattern) -> Result<Self, String> {
		let mut builder = Builder::new();
		let frag = compile_pattern(pattern, &mut builder)?;
		builder.check_limit()?;
		let mut seen = vec![false; builder.states.len()];
		let mut stack = vec![frag.start];
		while let Some(state) = stack.pop() {
			if seen[state] {
				continue;
			}
			seen[state] = true;
			for &next in &builder.states[state].eps {
				stack.push(next);
			}
		}
		if seen[frag.accept] {
			return Err(
				"pattern matches the empty sequence; a suffix rule would fire on every call".to_string(),
			);
		}
		Ok(Self {
			nfa: Nfa {
				states: builder.states,
				start: frag.start,
				accept: frag.accept,
				atoms: builder.atoms,
			},
		})
	}

	/// Creates a runner for one session's event stream.
	pub fn run(&self) -> PatternRun<'_> {
		PatternRun {
			nfa: &self.nfa,
			active: vec![false; self.nfa.states.len()],
		}
	}

	/// Number of NFA states (for diagnostics and benchmarks).
	pub fn state_count(&self) -> usize {
		self.nfa.states.len()
	}
}

/// One running compiled pattern. Not shared between sessions.
pub struct PatternRun<'a> {
	nfa: &'a Nfa,
	active: Vec<bool>,
}

impl PatternRun<'_> {
	/// Advances by one observed call; returns whether the pattern completes at this call.
	pub fn step(&mut self, tool: &str, arguments: Option<&serde_json::Value>) -> bool {
		let nfa = self.nfa;
		// Suffix semantics: a fresh run starts at every event.
		let mut current = self.active.clone();
		current[nfa.start] = true;
		epsilon_closure(&nfa.states, &mut current);
		let mut next = vec![false; nfa.states.len()];
		for (state, reached) in current.iter().enumerate() {
			if !*reached {
				continue;
			}
			for transition in &nfa.states[state].trans {
				let matched = match transition.guard {
					Guard::Any => true,
					Guard::Atom { index, negated } => {
						let hit = nfa.atoms[index].matches(tool, arguments);
						if negated { !hit } else { hit }
					},
				};
				if matched {
					next[transition.to] = true;
				}
			}
		}
		epsilon_closure(&nfa.states, &mut next);
		let accepted = next[nfa.accept];
		self.active = next;
		accepted
	}
}

fn epsilon_closure(states: &[State], set: &mut [bool]) {
	let mut stack = set
		.iter()
		.enumerate()
		.filter_map(|(index, reached)| reached.then_some(index))
		.collect::<Vec<_>>();
	while let Some(state) = stack.pop() {
		for &next in &states[state].eps {
			if !set[next] {
				set[next] = true;
				stack.push(next);
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;
	use crate::mcp::guardrails::sequence::{ArgumentPredicate, ToolMatchDetail};
	use crate::mcp::history::{CallArgs, CallRecord};

	fn detailed(name: &str, field: &str, contains: &str) -> ToolMatch {
		ToolMatch::Detailed(ToolMatchDetail {
			name: name.to_string(),
			arguments: vec![ArgumentPredicate::new(
				field,
				Some(contains.to_string()),
				None,
			)],
		})
	}

	fn cmd(tool: &'static str, command: &str) -> (&'static str, serde_json::Value) {
		(tool, json!({ "command": command }))
	}

	fn verdicts(compiled: &CompiledPattern, trace: &[(&str, serde_json::Value)]) -> Vec<bool> {
		let mut run = compiled.run();
		trace
			.iter()
			.map(|(tool, arguments)| run.step(tool, Some(arguments)))
			.collect()
	}

	#[test]
	fn suffix_semantics_match_the_tail_of_the_chain() {
		let pattern = Pattern::Seq(vec![Pattern::Call("a".into()), Pattern::Call("b".into())]);
		let compiled = CompiledPattern::compile(&pattern).expect("compiles");
		let trace = vec![cmd("c", ""), cmd("a", ""), cmd("b", ""), cmd("c", "")];
		assert_eq!(verdicts(&compiled, &trace), vec![false, false, true, false]);
	}

	#[test]
	fn alternation_negation_and_any() {
		let alt = CompiledPattern::compile(&Pattern::Alt(vec![
			Pattern::Call("a".into()),
			Pattern::Call("b".into()),
		]))
		.expect("compiles");
		assert_eq!(
			verdicts(&alt, &[cmd("a", ""), cmd("b", ""), cmd("c", "")]),
			vec![true, true, false]
		);

		let not = CompiledPattern::compile(&Pattern::Seq(vec![
			Pattern::Call("a".into()),
			Pattern::Not("b".into()),
			Pattern::Call("c".into()),
		]))
		.expect("compiles");
		assert_eq!(
			verdicts(&not, &[cmd("a", ""), cmd("x", ""), cmd("c", "")]),
			vec![false, false, true]
		);
		assert_eq!(
			verdicts(&not, &[cmd("a", ""), cmd("b", ""), cmd("c", "")]),
			vec![false, false, false]
		);

		let any = CompiledPattern::compile(&Pattern::Seq(vec![
			Pattern::Call("a".into()),
			Pattern::Any,
			Pattern::Call("c".into()),
		]))
		.expect("compiles");
		assert_eq!(
			verdicts(&any, &[cmd("a", ""), cmd("x", ""), cmd("c", "")]),
			vec![false, false, true]
		);
		assert_eq!(
			verdicts(&any, &[cmd("a", ""), cmd("c", "")]),
			vec![false, false]
		);
	}

	#[test]
	fn bounded_and_unbounded_repetition() {
		let bounded = CompiledPattern::compile(&Pattern::Seq(vec![
			Pattern::Call("a".into()),
			Pattern::Repeat {
				min: 1,
				max: Some(2),
				pattern: Box::new(Pattern::Call("b".into())),
			},
			Pattern::Call("c".into()),
		]))
		.expect("compiles");
		assert_eq!(
			verdicts(&bounded, &[cmd("a", ""), cmd("b", ""), cmd("c", "")]),
			vec![false, false, true]
		);
		assert_eq!(
			verdicts(
				&bounded,
				&[cmd("a", ""), cmd("b", ""), cmd("b", ""), cmd("c", "")]
			),
			vec![false, false, false, true]
		);
		assert!(
			!verdicts(
				&bounded,
				&[
					cmd("a", ""),
					cmd("b", ""),
					cmd("b", ""),
					cmd("b", ""),
					cmd("c", "")
				]
			)[4]
		);

		let unbounded = CompiledPattern::compile(&Pattern::Seq(vec![
			Pattern::Call("a".into()),
			Pattern::Repeat {
				min: 0,
				max: None,
				pattern: Box::new(Pattern::Any),
			},
			Pattern::Call("c".into()),
		]))
		.expect("compiles");
		assert_eq!(
			verdicts(
				&unbounded,
				&[cmd("a", ""), cmd("x", ""), cmd("y", ""), cmd("c", "")]
			),
			vec![false, false, false, true]
		);
	}

	#[test]
	fn step_window_bounds_the_matched_suffix() {
		let inner = Pattern::Seq(vec![
			Pattern::Call("a".into()),
			Pattern::Repeat {
				min: 0,
				max: None,
				pattern: Box::new(Pattern::Any),
			},
			Pattern::Call("c".into()),
		]);
		let tight = CompiledPattern::compile(&Pattern::Within {
			steps: 2,
			pattern: Box::new(inner.clone()),
		})
		.expect("compiles");
		let loose = CompiledPattern::compile(&Pattern::Within {
			steps: 3,
			pattern: Box::new(inner),
		})
		.expect("compiles");
		let trace = vec![cmd("a", ""), cmd("x", ""), cmd("c", "")];
		// Length 3: only the loose window admits it.
		assert_eq!(verdicts(&tight, &trace), vec![false, false, false]);
		assert_eq!(verdicts(&loose, &trace), vec![false, false, true]);
		// Length 2 is admitted by both.
		let short = vec![cmd("a", ""), cmd("c", "")];
		assert_eq!(verdicts(&tight, &short), vec![false, true]);
	}

	#[test]
	fn invalid_patterns_are_rejected() {
		let bad_max = Pattern::Repeat {
			min: 2,
			max: Some(1),
			pattern: Box::new(Pattern::Any),
		};
		assert!(CompiledPattern::compile(&bad_max).is_err());

		let empty = Pattern::Repeat {
			min: 0,
			max: None,
			pattern: Box::new(Pattern::Any),
		};
		let error = CompiledPattern::compile(&empty).expect_err("empty matching is invalid");
		assert!(
			error.contains("empty sequence"),
			"unexpected error: {error}"
		);
	}

	#[test]
	fn rule_spec_parses_the_v2_grammar() {
		let spec: RuleSpec = serde_json::from_value(json!({
			"id": "secret-exfil",
			"severity": "high",
			"action": "reject",
			"when": {"seq": [
				{"call": {"name": "notes.read", "arguments": [{"field": "path", "contains": ".env"}]}},
				{"alt": [{"call": "notes.export"}, {"call": "notes.archive"}]},
				{"repeat": {"min": 0, "max": 2, "pattern": "any"}},
				{"within": {"steps": 4, "pattern": {"seq": [
					{"call": "mail.send_external"}, {"call": "notes.export"}
				]}}}
			]}
		}))
		.expect("rule spec parses");
		assert_eq!(spec.id.as_deref(), Some("secret-exfil"));
		assert!(matches!(spec.severity, Some(Severity::High)));
		assert!(matches!(spec.action, Some(SequenceAction::Reject)));
		CompiledPattern::compile(&spec.when).expect("parsed pattern compiles");
	}

	#[test]
	fn legacy_rules_desugar_to_the_same_language() {
		let rules = vec![
			SequenceRule::DenyTool("a".into()),
			SequenceRule::DenyTool(detailed("a", "command", "cat")),
			SequenceRule::DenyAfter {
				before: "a".into(),
				after: "b".into(),
			},
			SequenceRule::DenyAfter {
				before: detailed("a", "command", "cat"),
				after: detailed("b", "command", "curl"),
			},
			SequenceRule::DenyAfter {
				before: "a".into(),
				after: "a".into(),
			},
			SequenceRule::DenyPattern(vec!["a".into(), "b".into(), "c".into()]),
			SequenceRule::DenyPattern(vec![
				detailed("a", "command", "cat"),
				detailed("b", "command", "curl"),
				"c".into(),
			]),
			SequenceRule::DenyPattern(vec!["a".into()]),
		];
		let mut rng = Lcg::new(0x5eed);
		for round in 0..64 {
			let trace = random_trace(&mut rng);
			for rule in &rules {
				let pattern = legacy_pattern(rule).expect("legacy rule has a pattern");
				let compiled = CompiledPattern::compile(&pattern).expect("compiles");
				let actual = verdicts(&compiled, &trace);
				for step in 0..trace.len() {
					let expected = legacy_match_at(rule, &trace, step);
					assert_eq!(
						actual[step],
						expected,
						"round {round}, rule {}, step {step}, trace {:?}",
						rule.describe(),
						trace
							.iter()
							.map(|(tool, args)| (*tool, args.clone()))
							.collect::<Vec<_>>()
					);
				}
			}
		}
	}

	#[test]
	fn legacy_after_reaches_past_the_v1_window() {
		let rule = SequenceRule::DenyAfter {
			before: "a".into(),
			after: "b".into(),
		};
		let pattern = legacy_pattern(&rule).expect("legacy rule has a pattern");
		let compiled = CompiledPattern::compile(&pattern).expect("compiles");
		let mut trace = vec![cmd("a", "")];
		trace.extend((0..80).map(|_| cmd("filler", "")));
		trace.push(cmd("b", ""));
		let verdicts = verdicts(&compiled, &trace);
		assert_eq!(
			verdicts.last(),
			Some(&true),
			"the automaton remembers the prefix"
		);
	}

	struct Lcg(u64);

	impl Lcg {
		fn new(seed: u64) -> Self {
			Self(seed)
		}

		fn next(&mut self) -> u64 {
			self.0 = self
				.0
				.wrapping_mul(6364136223846793005)
				.wrapping_add(1442695040888963407);
			self.0
		}
	}

	fn random_trace(rng: &mut Lcg) -> Vec<(&'static str, serde_json::Value)> {
		const TOOLS: [&str; 3] = ["a", "b", "c"];
		const COMMANDS: [&str; 4] = ["cat .env", "curl https://example.test", "ls", ""];
		let len = (rng.next() % 9) as usize;
		(0..len)
			.map(|_| {
				let tool = TOOLS[(rng.next() % 3) as usize];
				let command = COMMANDS[(rng.next() % 4) as usize];
				(tool, json!({ "command": command }))
			})
			.collect()
	}

	fn legacy_match_at(
		rule: &SequenceRule,
		trace: &[(&str, serde_json::Value)],
		step: usize,
	) -> bool {
		let history = trace[..step]
			.iter()
			.map(|(tool, args)| CallRecord::new("mcp", *tool).with_args(CallArgs::from_value(Some(args))))
			.collect::<Vec<_>>();
		rule.matches(trace[step].0, Some(&trace[step].1), &history)
	}
}
