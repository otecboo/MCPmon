//! v2 pattern grammar, symbolic NFA compiler and pure-step matcher.
//!
//! This module is the runtime-independent first half of the v2 engine. It defines the
//! declarative event-pattern grammar, compiles a pattern into a symbolic epsilon-NFA whose
//! transitions are guarded by interned tool matchers, and steps that NFA over an event stream
//! without determinization and without mutating the previous state.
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
//! `{within: {steps: 5, pattern: ...}}`. `not(atom)` is a single-symbol predicate on
//! `Σ \ {atom}`, not a complement of an arbitrary language.
//!
//! # Semantics
//!
//! A rule fires at the current event when the observed chain has a **suffix** accepted by the
//! pattern. Every step starts a fresh run at the start state, so the language is suffix-closed
//! and detection happens on the first completing call. A pattern that accepts the empty sequence
//! is rejected at compile time (it would fire on every call). `within` bounds the number of
//! calls in the matched suffix and is compiled as a layered product of the inner NFA.
//!
//! # Hot path
//!
//! Atom predicates are evaluated once per request by [`AtomPool::evaluate`] into an
//! [`AtomEval`]; the per-rule step then only indexes that vector. Epsilon closures are
//! precomputed at compile time, and the active set is a [`StateMask`]: `u64` for patterns with
//! at most 64 states (no allocation per step) and `Box<[u64]>` above that. [`CompiledPattern::step`]
//! is a pure function: it never mutates the incoming [`PatternState`], so the session layer can
//! speculatively evaluate all rules and commit them only if none rejects.
//!
//! # v1 compatibility
//!
//! [`legacy_pattern`] maps the three existing rule forms onto this grammar:
//! `denyTool(m)` -> `Call(m)`; `denyPattern([m1..mk])` -> `Seq(m1..mk)`;
//! `denyAfter(before, after)` -> `Seq(Call(before), Repeat(Any, 0..), Call(after))`.
//! The equivalence is exercised on enumerated and randomized traces in the tests below.

#![allow(dead_code)]

use std::collections::HashMap;

use regex::Regex;

use crate::mcp::guardrails::sequence::{
	ArgumentPredicate, SequenceAction, SequenceRule, ToolMatch,
};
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
		/// Maximum number of calls in the matched suffix; must be at least 1.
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

impl Pattern {
	/// Human-readable rendering used in rejection messages and flag metadata.
	pub fn describe(&self) -> String {
		match self {
			Pattern::Call(matcher) => format!("call({})", matcher.describe()),
			Pattern::Any => "any".to_string(),
			Pattern::Not(matcher) => format!("not({})", matcher.describe()),
			Pattern::Seq(parts) => format!("seq({})", render(parts, " -> ")),
			Pattern::Alt(branches) => format!("alt({})", render(branches, " | ")),
			Pattern::Repeat { min, max, pattern } => match max {
				Some(max) => format!("repeat[{min}..={max}]({})", pattern.describe()),
				None => format!("repeat[{min}..]({})", pattern.describe()),
			},
			Pattern::Within { steps, pattern } => {
				format!("within({steps}, {})", pattern.describe())
			},
		}
	}

	/// Every tool matcher in this pattern, for config validation.
	pub fn tool_matches(&self) -> Vec<&ToolMatch> {
		let mut out = Vec::new();
		self.collect_tool_matches(&mut out);
		out
	}

	fn collect_tool_matches<'a>(&'a self, out: &mut Vec<&'a ToolMatch>) {
		match self {
			Pattern::Call(matcher) | Pattern::Not(matcher) => out.push(matcher),
			Pattern::Any => {},
			Pattern::Seq(parts) | Pattern::Alt(parts) => {
				for part in parts {
					part.collect_tool_matches(out);
				}
			},
			Pattern::Repeat { pattern, .. } | Pattern::Within { pattern, .. } => {
				pattern.collect_tool_matches(out)
			},
		}
	}
}

fn render(patterns: &[Pattern], separator: &str) -> String {
	patterns
		.iter()
		.map(Pattern::describe)
		.collect::<Vec<_>>()
		.join(separator)
}

// --------------------------------------------------------------------------- atom pool

/// One argument predicate compiled for the hot path: lowercase needle and regex are cached.
#[derive(Debug, Clone)]
struct CompiledPredicate {
	field: String,
	contains_lower: Option<String>,
	regex: Option<Regex>,
	/// No matcher, or an invalid regex: the predicate can never hold.
	impossible: bool,
}

impl CompiledPredicate {
	fn from_argument(predicate: &ArgumentPredicate) -> Self {
		let mut impossible = predicate.contains.is_none() && predicate.regex.is_none();
		let contains_lower = predicate
			.contains
			.as_ref()
			.map(|needle| needle.to_lowercase());
		let regex = match &predicate.regex {
			Some(pattern) => match Regex::new(pattern) {
				Ok(regex) => Some(regex),
				Err(_) => {
					impossible = true;
					None
				},
			},
			None => None,
		};
		Self {
			field: predicate.field.clone(),
			contains_lower,
			regex,
			impossible,
		}
	}

	fn matches(&self, arguments: Option<&serde_json::Value>) -> bool {
		if self.impossible {
			return false;
		}
		let Some(value) = arguments.and_then(|arguments| arguments.get(&self.field)) else {
			return false;
		};
		let text = match value {
			serde_json::Value::String(text) => text.clone(),
			other => other.to_string(),
		};
		if let Some(needle) = &self.contains_lower
			&& !text.to_lowercase().contains(needle)
		{
			return false;
		}
		if let Some(regex) = &self.regex
			&& !regex.is_match(&text)
		{
			return false;
		}
		true
	}
}

/// A tool matcher compiled for the hot path.
#[derive(Debug, Clone)]
struct CompiledAtom {
	name: String,
	predicates: Vec<CompiledPredicate>,
}

impl CompiledAtom {
	fn from_matcher(matcher: &ToolMatch) -> Self {
		Self {
			name: matcher.name().to_string(),
			predicates: matcher
				.predicates()
				.iter()
				.map(CompiledPredicate::from_argument)
				.collect(),
		}
	}

	fn matches(&self, tool: &str, arguments: Option<&serde_json::Value>) -> bool {
		if self.name != tool {
			return false;
		}
		self
			.predicates
			.iter()
			.all(|predicate| predicate.matches(arguments))
	}
}

/// Policy-level pool of unique tool matchers.
///
/// One pool serves every rule of a `SequenceProcessor`. At each request the session layer calls
/// [`AtomPool::evaluate`] once (outside the session lock) and passes the resulting [`AtomEval`]
/// to every rule's [`CompiledPattern::step`]; no regex runs inside the state transition.
#[derive(Debug, Default)]
pub struct AtomPool {
	atoms: Vec<CompiledAtom>,
	index: HashMap<String, usize>,
}

impl AtomPool {
	pub fn new() -> Self {
		Self::default()
	}

	/// Interns a matcher and returns its global atom id.
	pub fn intern(&mut self, matcher: &ToolMatch) -> usize {
		let key = matcher.describe();
		if let Some(index) = self.index.get(&key) {
			return *index;
		}
		let index = self.atoms.len();
		self.atoms.push(CompiledAtom::from_matcher(matcher));
		self.index.insert(key, index);
		index
	}

	/// Evaluates every atom once for one incoming call.
	pub fn evaluate(&self, tool: &str, arguments: Option<&serde_json::Value>) -> AtomEval {
		AtomEval {
			matched: self
				.atoms
				.iter()
				.map(|atom| atom.matches(tool, arguments))
				.collect(),
		}
	}

	pub fn len(&self) -> usize {
		self.atoms.len()
	}

	pub fn is_empty(&self) -> bool {
		self.atoms.is_empty()
	}
}

/// Result of evaluating an [`AtomPool`] for one call.
#[derive(Debug, Clone, Default)]
pub struct AtomEval {
	matched: Vec<bool>,
}

impl AtomEval {
	/// Whether global atom `atom` matched the call.
	pub fn is_matched(&self, atom: usize) -> bool {
		self.matched.get(atom).copied().unwrap_or(false)
	}
}

// --------------------------------------------------------------------------- NFA

/// A guard on one symbol transition.
#[derive(Clone, Debug)]
enum Guard {
	Any,
	Atom { atom: usize, negated: bool },
}

impl Guard {
	fn matches(&self, eval: &AtomEval) -> bool {
		match self {
			Guard::Any => true,
			Guard::Atom { atom, negated } => {
				let hit = eval.is_matched(*atom);
				if *negated { !hit } else { hit }
			},
		}
	}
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

/// Builder for an epsilon-NFA. Atom ids are global and interned in the shared [`AtomPool`].
struct Builder {
	states: Vec<State>,
}

impl Builder {
	fn new() -> Self {
		Self { states: Vec::new() }
	}

	fn new_state(&mut self) -> usize {
		self.states.push(State::default());
		self.states.len() - 1
	}

	fn eps(&mut self, from: usize, to: usize) {
		if from != to && !self.states[from].eps.contains(&to) {
			self.states[from].eps.push(to);
		}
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

fn compile_pattern(
	pattern: &Pattern,
	b: &mut Builder,
	pool: &mut AtomPool,
) -> Result<Frag, String> {
	b.check_limit()?;
	match pattern {
		Pattern::Call(matcher) => {
			let atom = pool.intern(matcher);
			Ok(single(
				b,
				Guard::Atom {
					atom,
					negated: false,
				},
			))
		},
		Pattern::Not(matcher) => {
			let atom = pool.intern(matcher);
			Ok(single(
				b,
				Guard::Atom {
					atom,
					negated: true,
				},
			))
		},
		Pattern::Any => Ok(single(b, Guard::Any)),
		Pattern::Seq(parts) => compile_seq(parts, b, pool),
		Pattern::Alt(branches) => {
			let start = b.new_state();
			let accept = b.new_state();
			for branch in branches {
				let frag = compile_pattern(branch, b, pool)?;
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
				let frag = compile_pattern(pattern, b, pool)?;
				b.eps(tail, frag.start);
				tail = frag.accept;
			}
			let accept = b.new_state();
			match max {
				Some(max) => {
					for _ in *min..*max {
						let join = b.new_state();
						let frag = compile_pattern(pattern, b, pool)?;
						b.eps(tail, join);
						b.eps(tail, frag.start);
						b.eps(frag.accept, join);
						tail = join;
					}
					b.eps(tail, accept);
				},
				None => {
					let loop_state = b.new_state();
					let frag = compile_pattern(pattern, b, pool)?;
					b.eps(tail, loop_state);
					b.eps(loop_state, frag.start);
					b.eps(frag.accept, loop_state);
					b.eps(loop_state, accept);
				},
			}
			Ok(Frag { start, accept })
		},
		Pattern::Within { steps, pattern } => {
			if *steps == 0 {
				return Err("within: steps must be at least 1".to_string());
			}
			let mut sub = Builder::new();
			let frag = compile_pattern(pattern, &mut sub, pool)?;
			embed_within(b, &sub, &frag, *steps)
		},
	}
}

fn compile_seq(parts: &[Pattern], b: &mut Builder, pool: &mut AtomPool) -> Result<Frag, String> {
	let Some((first, rest)) = parts.split_first() else {
		// Empty concatenation is epsilon; it compiles when used inside a larger pattern.
		let start = b.new_state();
		let accept = b.new_state();
		b.eps(start, accept);
		return Ok(Frag { start, accept });
	};
	let first = compile_pattern(first, b, pool)?;
	let start = first.start;
	let mut tail = first.accept;
	for part in rest {
		let frag = compile_pattern(part, b, pool)?;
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
/// accept. Any accepted path therefore consumes at most `steps` calls.
fn embed_within(
	main: &mut Builder,
	sub: &Builder,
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
	for layer in 0..layers {
		for (s, src) in sub.states.iter().enumerate() {
			let target = state(layer, s);
			for &eps_to in &src.eps {
				main.eps(target, state(layer, eps_to));
			}
			if layer < steps {
				for tr in &src.trans {
					main.states[target].trans.push(Transition {
						guard: tr.guard.clone(),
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

/// Compact set of active NFA states.
///
/// Up to 64 states fit in a single `u64` (copied by value, no allocation). Larger patterns
/// (nested windows, long bounded repeats) use a boxed slice of words.
#[derive(Clone, Debug, PartialEq, Eq)]
enum StateMask {
	Small(u64),
	Large(Box<[u64]>),
}

impl StateMask {
	fn empty(states: usize) -> Self {
		if states <= 64 {
			Self::Small(0)
		} else {
			Self::Large(vec![0u64; (states + 63) / 64].into_boxed_slice())
		}
	}

	fn set(&mut self, index: usize) {
		match self {
			Self::Small(bits) => *bits |= 1u64 << index,
			Self::Large(words) => words[index / 64] |= 1u64 << (index % 64),
		}
	}

	fn is_set(&self, index: usize) -> bool {
		match self {
			Self::Small(bits) => (*bits & (1u64 << index)) != 0,
			Self::Large(words) => (words[index / 64] & (1u64 << (index % 64))) != 0,
		}
	}

	fn union_with(&mut self, other: &Self) {
		match (self, other) {
			(Self::Small(left), Self::Small(right)) => *left |= *right,
			(Self::Large(left), Self::Large(right)) => {
				for (left, right) in left.iter_mut().zip(right.iter()) {
					*left |= *right;
				}
			},
			_ => unreachable!("state masks must describe the same automaton"),
		}
	}

	fn for_each(&self, mut visit: impl FnMut(usize)) {
		match self {
			Self::Small(bits) => {
				let mut bits = *bits;
				while bits != 0 {
					let index = bits.trailing_zeros() as usize;
					visit(index);
					bits &= bits - 1;
				}
			},
			Self::Large(words) => {
				for (word_index, word) in words.iter().enumerate() {
					let mut bits = *word;
					while bits != 0 {
						let index = word_index * 64 + bits.trailing_zeros() as usize;
						visit(index);
						bits &= bits - 1;
					}
				}
			},
		}
	}
}

/// Active-state snapshot of one rule, separate from the compiled automaton.
///
/// The state is a plain value: [`CompiledPattern::step`] returns a new state and never mutates
/// the incoming one, so a session can evaluate rules speculatively and commit them together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatternState {
	mask: StateMask,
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
	eps_closure: Vec<StateMask>,
	start_closure: StateMask,
}

impl CompiledPattern {
	/// Compiles a pattern into the shared atom pool.
	pub fn compile(pattern: &Pattern, pool: &mut AtomPool) -> Result<Self, String> {
		let mut builder = Builder::new();
		let frag = compile_pattern(pattern, &mut builder, pool)?;
		builder.check_limit()?;
		let start_closure = epsilon_closure_of(&builder.states, frag.start);
		if start_closure.is_set(frag.accept) {
			return Err(
				"pattern matches the empty sequence; a suffix rule would fire on every call".to_string(),
			);
		}
		let eps_closure = (0..builder.states.len())
			.map(|state| epsilon_closure_of(&builder.states, state))
			.collect::<Vec<_>>();
		Ok(Self {
			nfa: Nfa {
				states: builder.states,
				start: frag.start,
				accept: frag.accept,
				eps_closure,
				start_closure,
			},
		})
	}

	/// The state before any call of a session.
	pub fn initial_state(&self) -> PatternState {
		PatternState {
			mask: StateMask::empty(self.nfa.states.len()),
		}
	}

	/// Pure transition: does not mutate `state`; returns the next state and whether the pattern
	/// completes at this call.
	pub fn step(&self, state: &PatternState, eval: &AtomEval) -> (PatternState, bool) {
		let nfa = &self.nfa;
		let states = nfa.states.len();
		// Suffix semantics: fresh run from the start state at every event.
		let mut current = state.mask.clone();
		current.union_with(&nfa.start_closure);
		let mut next = StateMask::empty(states);
		current.for_each(|state| {
			for transition in &nfa.states[state].trans {
				if transition.guard.matches(eval) {
					next.set(transition.to);
				}
			}
		});
		// Precomputed epsilon closures: one OR per reached state, no traversal at runtime.
		let mut closed = StateMask::empty(states);
		next.for_each(|state| closed.union_with(&nfa.eps_closure[state]));
		let accepted = closed.is_set(nfa.accept);
		(PatternState { mask: closed }, accepted)
	}

	/// Number of NFA states (for diagnostics and benchmarks).
	pub fn state_count(&self) -> usize {
		self.nfa.states.len()
	}
}

fn epsilon_closure_of(states: &[State], start: usize) -> StateMask {
	let mut mask = StateMask::empty(states.len());
	let mut stack = vec![start];
	while let Some(state) = stack.pop() {
		if mask.is_set(state) {
			continue;
		}
		mask.set(state);
		for &next in &states[state].eps {
			stack.push(next);
		}
	}
	mask
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;
	use crate::mcp::guardrails::sequence::ToolMatchDetail;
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

	fn verdicts(
		pool: &AtomPool,
		compiled: &CompiledPattern,
		trace: &[(&str, serde_json::Value)],
	) -> Vec<bool> {
		let mut state = compiled.initial_state();
		trace
			.iter()
			.map(|(tool, arguments)| {
				let eval = pool.evaluate(tool, Some(arguments));
				let (next, hit) = compiled.step(&state, &eval);
				state = next;
				hit
			})
			.collect()
	}

	#[test]
	fn suffix_semantics_match_the_tail_of_the_chain() {
		let pattern = Pattern::Seq(vec![Pattern::Call("a".into()), Pattern::Call("b".into())]);
		let mut pool = AtomPool::new();
		let compiled = CompiledPattern::compile(&pattern, &mut pool).expect("compiles");
		let trace = vec![cmd("c", ""), cmd("a", ""), cmd("b", ""), cmd("c", "")];
		assert_eq!(
			verdicts(&pool, &compiled, &trace),
			vec![false, false, true, false]
		);
	}

	#[test]
	fn alternation_negation_and_any() {
		let mut pool = AtomPool::new();
		let alt = CompiledPattern::compile(
			&Pattern::Alt(vec![Pattern::Call("a".into()), Pattern::Call("b".into())]),
			&mut pool,
		)
		.expect("compiles");
		assert_eq!(
			verdicts(&pool, &alt, &[cmd("a", ""), cmd("b", ""), cmd("c", "")]),
			vec![true, true, false]
		);

		let not = CompiledPattern::compile(
			&Pattern::Seq(vec![
				Pattern::Call("a".into()),
				Pattern::Not("b".into()),
				Pattern::Call("c".into()),
			]),
			&mut pool,
		)
		.expect("compiles");
		assert_eq!(
			verdicts(&pool, &not, &[cmd("a", ""), cmd("x", ""), cmd("c", "")]),
			vec![false, false, true]
		);
		assert_eq!(
			verdicts(&pool, &not, &[cmd("a", ""), cmd("b", ""), cmd("c", "")]),
			vec![false, false, false]
		);

		let any = CompiledPattern::compile(
			&Pattern::Seq(vec![
				Pattern::Call("a".into()),
				Pattern::Any,
				Pattern::Call("c".into()),
			]),
			&mut pool,
		)
		.expect("compiles");
		assert_eq!(
			verdicts(&pool, &any, &[cmd("a", ""), cmd("x", ""), cmd("c", "")]),
			vec![false, false, true]
		);
		assert_eq!(
			verdicts(&pool, &any, &[cmd("a", ""), cmd("c", "")]),
			vec![false, false]
		);
	}

	#[test]
	fn bounded_and_unbounded_repetition() {
		let mut pool = AtomPool::new();
		let bounded = CompiledPattern::compile(
			&Pattern::Seq(vec![
				Pattern::Call("a".into()),
				Pattern::Repeat {
					min: 1,
					max: Some(2),
					pattern: Box::new(Pattern::Call("b".into())),
				},
				Pattern::Call("c".into()),
			]),
			&mut pool,
		)
		.expect("compiles");
		assert_eq!(
			verdicts(&pool, &bounded, &[cmd("a", ""), cmd("b", ""), cmd("c", "")]),
			vec![false, false, true]
		);
		assert_eq!(
			verdicts(
				&pool,
				&bounded,
				&[cmd("a", ""), cmd("b", ""), cmd("b", ""), cmd("c", "")]
			),
			vec![false, false, false, true]
		);
		assert!(
			!verdicts(
				&pool,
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

		let unbounded = CompiledPattern::compile(
			&Pattern::Seq(vec![
				Pattern::Call("a".into()),
				Pattern::Repeat {
					min: 0,
					max: None,
					pattern: Box::new(Pattern::Any),
				},
				Pattern::Call("c".into()),
			]),
			&mut pool,
		)
		.expect("compiles");
		assert_eq!(
			verdicts(
				&pool,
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
		let mut pool = AtomPool::new();
		let tight = CompiledPattern::compile(
			&Pattern::Within {
				steps: 2,
				pattern: Box::new(inner.clone()),
			},
			&mut pool,
		)
		.expect("compiles");
		let loose = CompiledPattern::compile(
			&Pattern::Within {
				steps: 3,
				pattern: Box::new(inner),
			},
			&mut pool,
		)
		.expect("compiles");
		let trace = vec![cmd("a", ""), cmd("x", ""), cmd("c", "")];
		assert_eq!(verdicts(&pool, &tight, &trace), vec![false, false, false]);
		assert_eq!(verdicts(&pool, &loose, &trace), vec![false, false, true]);
		let short = vec![cmd("a", ""), cmd("c", "")];
		assert_eq!(verdicts(&pool, &tight, &short), vec![false, true]);
	}

	#[test]
	fn invalid_patterns_are_rejected() {
		let mut pool = AtomPool::new();
		let bad_max = Pattern::Repeat {
			min: 2,
			max: Some(1),
			pattern: Box::new(Pattern::Any),
		};
		assert!(CompiledPattern::compile(&bad_max, &mut pool).is_err());

		let empty = Pattern::Repeat {
			min: 0,
			max: None,
			pattern: Box::new(Pattern::Any),
		};
		let error = CompiledPattern::compile(&empty, &mut pool).expect_err("empty matching is invalid");
		assert!(
			error.contains("empty sequence"),
			"unexpected error: {error}"
		);

		let zero_window = Pattern::Within {
			steps: 0,
			pattern: Box::new(Pattern::Call("a".into())),
		};
		let error =
			CompiledPattern::compile(&zero_window, &mut pool).expect_err("zero window is invalid");
		assert!(error.contains("at least 1"), "unexpected error: {error}");

		let empty_language = Pattern::Alt(Vec::new());
		assert!(CompiledPattern::compile(&empty_language, &mut pool).is_ok());
	}

	#[test]
	fn atom_pool_interns_unique_matchers() {
		let mut pool = AtomPool::new();
		let matcher = detailed("a", "command", "cat");
		let first = pool.intern(&matcher);
		let second = pool.intern(&matcher.clone());
		assert_eq!(first, second);
		assert_eq!(pool.len(), 1);
		let eval = pool.evaluate("a", Some(&json!({"command": "CAT .env"})));
		assert!(eval.is_matched(first));
		let miss = pool.evaluate("a", Some(&json!({"command": "ls"})));
		assert!(!miss.is_matched(first));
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
		let mut pool = AtomPool::new();
		CompiledPattern::compile(&spec.when, &mut pool).expect("parsed pattern compiles");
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
		let mut pool = AtomPool::new();
		let compiled_rules = rules
			.iter()
			.map(|rule| {
				let pattern = legacy_pattern(rule).expect("legacy rule has a pattern");
				let compiled = CompiledPattern::compile(&pattern, &mut pool).expect("compiles");
				(rule, compiled)
			})
			.collect::<Vec<_>>();
		let mut rng = Lcg::new(0x5eed);
		for round in 0..64 {
			let trace = random_trace(&mut rng);
			for (rule, compiled) in &compiled_rules {
				let actual = verdicts(&pool, compiled, &trace);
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
		let mut pool = AtomPool::new();
		let compiled = CompiledPattern::compile(&pattern, &mut pool).expect("compiles");
		let mut trace = vec![cmd("a", "")];
		trace.extend((0..80).map(|_| cmd("filler", "")));
		trace.push(cmd("b", ""));
		let verdicts = verdicts(&pool, &compiled, &trace);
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
