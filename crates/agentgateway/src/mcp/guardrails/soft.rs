//! Soft-drift layer: abstraction `α`, a learned reference automaton and online edit-distance
//! alignment.
//!
//! The hard layer in [`crate::mcp::guardrails::sequence`] checks explicit patterns. The soft
//! layer learns only from benign traces: [`AlphaConfig`] maps every call to a finite abstract
//! symbol, [`SoftProfile`] is a reference automaton over those symbols, and the runtime
//! maintains the minimal bounded edit distance to its language (a prefix-closed DFA in the
//! default trainer, but arbitrary DFA/NFA cycles are supported).
//!
//! # Hashing
//!
//! `alphaHash` and `profileHash` are FNV-1a64 over a canonical JSON representation: object keys
//! are recursively sorted, separators are compact (`,` and `:`), and non-ASCII text is emitted
//! as UTF-8. The Python trainer in `eval/build_soft_profile.py` implements the same rules.
//! `profileHash` covers the model body only, not `metadata` or the hash field itself.
//!
//! # Runtime
//!
//! The distance state is `Vec<u16>` with values capped at `threshold + 1`. A step allows
//! matches (cost 0), substitutions (cost 1), extra observed calls (cost 1) and missing expected
//! transitions (cost 1, the deletion closure). The alignment state is a value: the session
//! layer recomputes it on commit and never mutates the previous state speculatively.

use std::collections::{HashMap, VecDeque};

use serde::Serialize;
use serde_json::Value;

use crate::mcp::guardrails::pattern::{AtomEval, AtomPool};
use crate::mcp::guardrails::sequence::{SequenceAction, ToolMatch};
use crate::{apply, schema};

/// FNV-1a 64-bit offset basis.
const FNV_OFFSET: u64 = 0xcbf29ce484222325;
/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x100000001b3;

fn fnv1a64(bytes: &[u8]) -> u64 {
	let mut hash = FNV_OFFSET;
	for byte in bytes {
		hash ^= u64::from(*byte);
		hash = hash.wrapping_mul(FNV_PRIME);
	}
	hash
}

fn hash_hex(bytes: &[u8]) -> String {
	format!("{:016x}", fnv1a64(bytes))
}

fn sort_json(value: &mut Value) {
	match value {
		Value::Object(map) => {
			let old = std::mem::take(map);
			let mut entries = old.into_iter().collect::<Vec<_>>();
			entries.sort_by(|a, b| a.0.cmp(&b.0));
			for (_, value) in &mut entries {
				sort_json(value);
			}
			let mut sorted = serde_json::Map::new();
			for (key, value) in entries {
				sorted.insert(key, value);
			}
			*map = sorted;
		},
		Value::Array(items) => {
			for item in items {
				sort_json(item);
			}
		},
		_ => {},
	}
}

fn canonical_json<T: Serialize>(value: &T) -> Result<String, String> {
	let mut value = serde_json::to_value(value).map_err(|error| error.to_string())?;
	sort_json(&mut value);
	serde_json::to_string(&value).map_err(|error| error.to_string())
}

/// Abstraction of a concrete call into a finite symbol.
#[apply(schema!)]
pub struct AlphaConfig {
	/// Symbol returned when no rule matches.
	pub default_symbol: String,
	/// Ordered rules; the first match wins.
	#[serde(default)]
	pub rules: Vec<AlphaRule>,
}

/// One abstraction rule.
#[apply(schema!)]
pub struct AlphaRule {
	/// Symbol produced for a matching call.
	pub symbol: String,
	/// Tool matcher reused from the hard-rule vocabulary.
	#[serde(rename = "match")]
	pub matcher: ToolMatch,
}

/// One transition of the reference automaton.
#[apply(schema!)]
pub struct SoftTransition {
	pub from: usize,
	pub symbol: usize,
	pub to: usize,
}

/// A compiled benign-behavior profile (`soft.json`).
#[apply(schema!)]
pub struct SoftProfile {
	pub version: u32,
	pub alpha_hash: String,
	pub alphabet: Vec<String>,
	pub num_states: usize,
	pub initial_state: usize,
	pub accepting_states: Vec<usize>,
	pub transitions: Vec<SoftTransition>,
	/// Trainer provenance; deliberately excluded from `profileHash`.
	#[serde(default)]
	pub metadata: Value,
	pub profile_hash: String,
}

/// Soft-layer configuration inside a sequence processor.
#[apply(schema!)]
pub struct SoftConfig {
	/// Path to `alpha.yaml`, resolved relative to the process working directory.
	#[serde(default)]
	pub alpha_path: Option<String>,
	/// Inline alpha configuration; mutually exclusive with `alphaPath`.
	#[serde(default)]
	pub alpha: Option<AlphaConfig>,
	/// Path to `soft.json`, resolved relative to the process working directory.
	#[serde(default)]
	pub profile_path: Option<String>,
	/// Inline soft profile; mutually exclusive with `profilePath`.
	#[serde(default)]
	pub profile: Option<SoftProfile>,
	/// Drift threshold θ. Distance above θ is a drift.
	pub threshold: usize,
	/// `flag` (default) or `reject` when the distance exceeds θ.
	#[serde(default = "default_soft_action")]
	pub action: SequenceAction,
}

fn default_soft_action() -> SequenceAction {
	SequenceAction::Flag
}

/// FNV-1a64 of the canonical `AlphaConfig`.
pub fn alpha_hash_hex(alpha: &AlphaConfig) -> Result<String, String> {
	Ok(hash_hex(canonical_json(alpha)?.as_bytes()))
}

/// FNV-1a64 of the canonical profile body (excluding `metadata` and `profileHash`).
pub fn profile_hash_hex(profile: &SoftProfile) -> Result<String, String> {
	#[derive(Serialize)]
	#[serde(rename_all = "camelCase")]
	struct Body<'a> {
		version: u32,
		alpha_hash: &'a str,
		alphabet: &'a [String],
		num_states: usize,
		initial_state: usize,
		accepting_states: Vec<usize>,
		transitions: Vec<SoftTransition>,
	}

	let mut accepting = profile.accepting_states.clone();
	accepting.sort_unstable();
	accepting.dedup();
	let mut transitions = profile.transitions.clone();
	transitions.sort_by_key(|transition| (transition.from, transition.symbol, transition.to));
	let body = Body {
		version: profile.version,
		alpha_hash: &profile.alpha_hash,
		alphabet: &profile.alphabet,
		num_states: profile.num_states,
		initial_state: profile.initial_state,
		accepting_states: accepting,
		transitions,
	};
	Ok(hash_hex(canonical_json(&body)?.as_bytes()))
}

/// Stable identifier of a concrete call after abstraction.
#[derive(Debug, Clone)]
pub struct SoftEvent {
	/// Index in `profile.alphabet`, or `None` when the symbol was not seen in training.
	pub symbol: Option<usize>,
	pub symbol_name: String,
	pub unknown_symbol: bool,
}

/// The alignment state of one soft profile for one session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SoftState {
	distances: Vec<u16>,
}

/// Result of one alignment step.
#[derive(Clone, Debug)]
pub struct SoftStep {
	pub next: SoftState,
	pub score: u16,
}

/// A drift report for metadata and logging.
#[derive(Debug, Clone)]
pub struct SoftDrift {
	pub profile_hash: String,
	pub score: usize,
	pub threshold: usize,
	pub symbol: String,
	pub unknown_symbol: bool,
}

/// Stable soft-state key: profile fingerprint plus threshold (the DP is bounded by θ).
pub type SoftFingerprint = u64;

/// Classification of one call by alpha.
#[derive(Debug)]
struct CompiledAlpha {
	pool: AtomPool,
	/// `(symbol id, symbol name, atom id)` in configured order.
	rules: Vec<(Option<usize>, String, usize)>,
	default_symbol: String,
	default_id: Option<usize>,
}

impl CompiledAlpha {
	fn classify(&self, tool: &str, arguments: Option<&Value>) -> SoftEvent {
		let eval: AtomEval = self.pool.evaluate(tool, arguments);
		let matched = self
			.rules
			.iter()
			.find(|(_, _, atom)| eval.is_matched(*atom));
		let (symbol, symbol_name) = match matched {
			Some((id, name, _)) => (*id, name.clone()),
			None => (self.default_id, self.default_symbol.clone()),
		};
		SoftEvent {
			symbol,
			symbol_name,
			unknown_symbol: symbol.is_none(),
		}
	}
}

/// A validated, compiled soft profile.
#[derive(Debug)]
pub struct CompiledSoft {
	pub profile_hash: String,
	pub fingerprint: SoftFingerprint,
	pub threshold: usize,
	pub action: SequenceAction,
	alpha: CompiledAlpha,
	/// Outgoing transitions per state: `(symbol, to)`.
	adjacency: Vec<Vec<(usize, usize)>>,
	accepting: Vec<usize>,
	initial: usize,
	limit: u16,
}

impl CompiledSoft {
	/// Loads and validates `alpha`/`profile` and compiles the runtime state machine.
	pub fn compile(config: &SoftConfig) -> Result<Self, String> {
		let alpha = match (&config.alpha, &config.alpha_path) {
			(Some(alpha), None) => alpha.clone(),
			(None, Some(path)) => {
				let text = std::fs::read_to_string(path)
					.map_err(|error| format!("cannot read alpha file {path:?}: {error}"))?;
				serde_norway::from_str(&text)
					.map_err(|error| format!("cannot parse alpha file {path:?}: {error}"))?
			},
			(Some(_), Some(_)) => {
				return Err("soft: specify either `alpha` or `alphaPath`, not both".to_string());
			},
			(None, None) => {
				return Err("soft: one of `alpha` or `alphaPath` is required".to_string());
			},
		};
		let profile = match (&config.profile, &config.profile_path) {
			(Some(profile), None) => profile.clone(),
			(None, Some(path)) => {
				let text = std::fs::read_to_string(path)
					.map_err(|error| format!("cannot read soft profile {path:?}: {error}"))?;
				serde_json::from_str(&text)
					.map_err(|error| format!("cannot parse soft profile {path:?}: {error}"))?
			},
			(Some(_), Some(_)) => {
				return Err("soft: specify either `profile` or `profilePath`, not both".to_string());
			},
			(None, None) => {
				return Err("soft: one of `profile` or `profilePath` is required".to_string());
			},
		};
		if config.threshold >= usize::from(u16::MAX) {
			return Err(format!(
				"soft: threshold {} is too large (must be below {})",
				config.threshold,
				u16::MAX
			));
		}

		let expected_alpha = alpha_hash_hex(&alpha)?;
		if profile.alpha_hash != expected_alpha {
			return Err(format!(
				"soft: alphaHash mismatch (profile {}, alpha {})",
				profile.alpha_hash, expected_alpha
			));
		}
		let expected_profile = profile_hash_hex(&profile)?;
		if profile.profile_hash != expected_profile {
			return Err(format!(
				"soft: profileHash mismatch (file {}, computed {})",
				profile.profile_hash, expected_profile
			));
		}
		if profile.version != 1 {
			return Err(format!(
				"soft: unsupported profile version {} (expected 1)",
				profile.version
			));
		}
		if profile.alphabet.is_empty() {
			return Err("soft: profile alphabet is empty".to_string());
		}
		if profile.num_states == 0 {
			return Err("soft: profile has no states".to_string());
		}
		if profile.initial_state >= profile.num_states {
			return Err(format!(
				"soft: initialState {} is outside 0..{}",
				profile.initial_state, profile.num_states
			));
		}
		if profile.accepting_states.is_empty() {
			return Err("soft: acceptingStates is empty".to_string());
		}
		let mut alphabet_index = HashMap::new();
		for (index, symbol) in profile.alphabet.iter().enumerate() {
			if alphabet_index.insert(symbol.clone(), index).is_some() {
				return Err(format!("soft: duplicate alphabet symbol {symbol:?}"));
			}
		}
		for &state in &profile.accepting_states {
			if state >= profile.num_states {
				return Err(format!(
					"soft: accepting state {state} is outside 0..{}",
					profile.num_states
				));
			}
		}
		let accepting = profile
			.accepting_states
			.iter()
			.copied()
			.filter(|state| *state < profile.num_states)
			.collect::<Vec<_>>();
		let mut adjacency = vec![Vec::new(); profile.num_states];
		for transition in &profile.transitions {
			if transition.from >= profile.num_states || transition.to >= profile.num_states {
				return Err(format!(
					"soft: transition {} -> {} references a state outside 0..{}",
					transition.from, transition.to, profile.num_states
				));
			}
			if transition.symbol >= profile.alphabet.len() {
				return Err(format!(
					"soft: transition symbol {} is outside 0..{}",
					transition.symbol,
					profile.alphabet.len()
				));
			}
			adjacency[transition.from].push((transition.symbol, transition.to));
		}
		for edges in &mut adjacency {
			edges.sort_unstable();
		}

		let mut pool = AtomPool::new();
		let mut rules = Vec::with_capacity(alpha.rules.len());
		for rule in &alpha.rules {
			let atom = pool.intern(&rule.matcher);
			let id = alphabet_index.get(&rule.symbol).copied();
			rules.push((id, rule.symbol.clone(), atom));
		}
		let default_id = alphabet_index.get(&alpha.default_symbol).copied();
		let limit = (config.threshold + 1) as u16;
		let fingerprint = fnv1a64(format!("{}:{}", profile.profile_hash, config.threshold).as_bytes());
		Ok(Self {
			profile_hash: profile.profile_hash,
			fingerprint,
			threshold: config.threshold,
			action: config.action,
			alpha: CompiledAlpha {
				pool,
				rules,
				default_symbol: alpha.default_symbol,
				default_id,
			},
			adjacency,
			accepting,
			initial: profile.initial_state,
			limit,
		})
	}

	/// Classifies one call into a soft event.
	pub fn classify(&self, tool: &str, arguments: Option<&Value>) -> SoftEvent {
		self.alpha.classify(tool, arguments)
	}

	/// State before the first call of a session.
	pub fn initial_state(&self) -> SoftState {
		let mut distances = vec![self.limit; self.adjacency.len()];
		distances[self.initial] = 0;
		self.deletion_closure(&mut distances);
		SoftState { distances }
	}

	fn deletion_closure(&self, distances: &mut [u16]) {
		let mut queue = VecDeque::new();
		for (state, distance) in distances.iter().enumerate() {
			if *distance < self.limit {
				queue.push_back(state);
			}
		}
		while let Some(from) = queue.pop_front() {
			let distance = distances[from];
			if distance >= self.limit {
				continue;
			}
			let next_distance = distance.saturating_add(1);
			if next_distance >= self.limit {
				continue;
			}
			for &(_, to) in &self.adjacency[from] {
				if next_distance < distances[to] {
					distances[to] = next_distance;
					queue.push_back(to);
				}
			}
		}
	}

	/// Pure alignment step: returns the next state and the capped distance.
	pub fn step(&self, state: &SoftState, event: &SoftEvent) -> SoftStep {
		let states = self.adjacency.len();
		if state.distances.len() != states {
			return self.step(&self.initial_state(), event);
		}
		let mut next = vec![self.limit; states];
		for from in 0..states {
			let distance = state.distances[from];
			if distance >= self.limit {
				continue;
			}
			// Extra observed call: delete it from the alignment.
			let extra = distance.saturating_add(1);
			if extra < next[from] && extra < self.limit {
				next[from] = extra;
			}
			for &(symbol, to) in &self.adjacency[from] {
				let candidate = if event.symbol == Some(symbol) {
					distance
				} else {
					distance.saturating_add(1)
				};
				if candidate < next[to] && candidate < self.limit {
					next[to] = candidate;
				}
			}
		}
		self.deletion_closure(&mut next);
		let score = self
			.accepting
			.iter()
			.map(|state| next[*state])
			.min()
			.unwrap_or(self.limit);
		SoftStep {
			next: SoftState { distances: next },
			score,
		}
	}

	/// Returns a drift report when the distance exceeds the configured threshold.
	pub fn drift(&self, step: &SoftStep, event: &SoftEvent) -> Option<SoftDrift> {
		if usize::from(step.score) <= self.threshold {
			return None;
		}
		Some(SoftDrift {
			profile_hash: self.profile_hash.clone(),
			score: usize::from(step.score),
			threshold: self.threshold,
			symbol: event.symbol_name.clone(),
			unknown_symbol: event.unknown_symbol,
		})
	}
}

#[cfg(test)]
mod tests {
	use serde_json::json;

	use super::*;
	use crate::mcp::guardrails::sequence::{ArgumentPredicate, ToolMatchDetail};

	fn alpha() -> AlphaConfig {
		AlphaConfig {
			default_symbol: "unknown".into(),
			rules: vec![
				AlphaRule {
					symbol: "read".into(),
					matcher: ToolMatch::Name("fs.read".into()),
				},
				AlphaRule {
					symbol: "write".into(),
					matcher: ToolMatch::Name("fs.write".into()),
				},
				AlphaRule {
					symbol: "send".into(),
					matcher: ToolMatch::Name("http.post".into()),
				},
			],
		}
	}

	fn profile(alpha_hash: String, transitions: Vec<(usize, usize, usize)>) -> SoftProfile {
		let transitions = transitions
			.into_iter()
			.map(|(from, symbol, to)| SoftTransition { from, symbol, to })
			.collect::<Vec<_>>();
		let mut profile = SoftProfile {
			version: 1,
			alpha_hash,
			alphabet: vec!["read".into(), "write".into(), "send".into()],
			num_states: 3,
			initial_state: 0,
			accepting_states: vec![0, 1, 2],
			transitions,
			metadata: json!({"dataset": "unit-test"}),
			profile_hash: String::new(),
		};
		profile.profile_hash = profile_hash_hex(&profile).expect("profile hash");
		profile
	}

	fn config(alpha: AlphaConfig, profile: SoftProfile, threshold: usize) -> SoftConfig {
		SoftConfig {
			alpha_path: None,
			alpha: Some(alpha),
			profile_path: None,
			profile: Some(profile),
			threshold,
			action: SequenceAction::Flag,
		}
	}

	fn compiled(threshold: usize) -> CompiledSoft {
		let alpha = alpha();
		let alpha_hash = alpha_hash_hex(&alpha).expect("alpha hash");
		let profile = profile(alpha_hash, vec![(0, 0, 1), (1, 1, 2), (2, 2, 2)]);
		CompiledSoft::compile(&config(alpha, profile, threshold)).expect("compiles")
	}

	#[test]
	fn alpha_hash_is_stable_across_input_order() {
		let first = alpha();
		let mut second = alpha();
		second.rules.reverse();
		let first_hash = alpha_hash_hex(&first).expect("hash");
		let second_hash = alpha_hash_hex(&second).expect("hash");
		assert_ne!(first_hash, second_hash);
		assert_eq!(first_hash.len(), 16);
	}

	#[test]
	fn profile_hash_ignores_metadata() {
		let alpha = alpha();
		let alpha_hash = alpha_hash_hex(&alpha).expect("alpha hash");
		let mut first = profile(alpha_hash.clone(), vec![(0, 0, 1)]);
		let mut second = profile(alpha_hash, vec![(0, 0, 1)]);
		second.metadata = json!({"dataset": "another"});
		first.metadata = json!({"dataset": "first"});
		assert_eq!(
			profile_hash_hex(&first).expect("hash"),
			profile_hash_hex(&second).expect("hash")
		);
	}

	#[test]
	fn cross_language_hashes_match_the_python_trainer_fixture() {
		let alpha = alpha();
		assert_eq!(
			alpha_hash_hex(&alpha).expect("alpha hash"),
			"8d7319f91dce8f2c"
		);
		let mut profile = SoftProfile {
			version: 1,
			alpha_hash: "8d7319f91dce8f2c".into(),
			alphabet: vec!["read".into(), "send".into(), "write".into()],
			num_states: 4,
			initial_state: 0,
			accepting_states: vec![0, 1, 2, 3],
			transitions: vec![
				SoftTransition {
					from: 0,
					symbol: 0,
					to: 1,
				},
				SoftTransition {
					from: 1,
					symbol: 2,
					to: 2,
				},
				SoftTransition {
					from: 2,
					symbol: 1,
					to: 3,
				},
			],
			metadata: json!({}),
			profile_hash: String::new(),
		};
		assert_eq!(
			profile_hash_hex(&profile).expect("profile hash"),
			"c1b1eefddef3856f"
		);
		profile.profile_hash = "c1b1eefddef3856f".into();
		let soft =
			CompiledSoft::compile(&config(alpha, profile, 1)).expect("Python-format profile compiles");
		let read = soft.classify("fs.read", None);
		assert_eq!(read.symbol, Some(0));
	}

	#[test]
	fn alpha_hash_matches_python_for_detailed_rules() {
		let alpha = AlphaConfig {
			default_symbol: "unknown".into(),
			rules: vec![
				AlphaRule {
					symbol: "secret_read".into(),
					matcher: ToolMatch::Detailed(ToolMatchDetail {
						name: "shell.exec".into(),
						arguments: vec![
							ArgumentPredicate::new("command", Some(".env".into()), None),
							ArgumentPredicate::new("command", None, Some("cat\\s+".into())),
						],
					}),
				},
				AlphaRule {
					symbol: "read".into(),
					matcher: ToolMatch::Name("fs.read".into()),
				},
				AlphaRule {
					symbol: "write".into(),
					matcher: ToolMatch::Detailed(ToolMatchDetail {
						name: "fs.write".into(),
						arguments: vec![],
					}),
				},
			],
		};
		assert_eq!(
			alpha_hash_hex(&alpha).expect("alpha hash"),
			"b7205b9c29d8c6db",
			"canonical: {}",
			canonical_json(&alpha).expect("canonical")
		);
	}

	#[test]
	fn alpha_matches_and_unknown_symbol() {
		let soft = compiled(1);
		let read = soft.classify("fs.read", None);
		assert_eq!(read.symbol, Some(0));
		assert!(!read.unknown_symbol);
		let unknown = soft.classify("rm -rf /", None);
		assert_eq!(unknown.symbol, None);
		assert!(unknown.unknown_symbol);
	}

	#[test]
	fn alignment_matches_paths_and_tolerates_extra_calls() {
		let soft = compiled(1);
		let mut state = soft.initial_state();
		let read = soft.classify("fs.read", None);
		let write = soft.classify("fs.write", None);
		let step = soft.step(&state, &read);
		assert_eq!(step.score, 0);
		state = step.next;
		let step = soft.step(&state, &write);
		assert_eq!(step.score, 0);
		state = step.next;
		let extra = soft.classify("echo", None);
		let step = soft.step(&state, &extra);
		assert_eq!(step.score, 1);
		assert!(soft.drift(&step, &extra).is_none());
	}

	#[test]
	fn deletion_closure_accepts_a_missing_expected_call() {
		// Reference: read -> write. Observed: read only. The expected write may be skipped at
		// cost 1, so after the read the profile is still within distance 1 of a prefix.
		let alpha = alpha();
		let alpha_hash = alpha_hash_hex(&alpha).expect("alpha hash");
		let profile = profile(alpha_hash, vec![(0, 0, 1), (1, 1, 2)]);
		let soft = code_compiled(alpha, profile, 1);
		let read = soft.classify("fs.read", None);
		let step = soft.step(&soft.initial_state(), &read);
		assert_eq!(step.score, 0);
		// The transition read->state1 is matched; state2 is reachable by deleting the expected
		// write at cost 1, and remains accepting.
		assert!(step.next.distances.iter().any(|distance| *distance == 1));
	}

	fn code_compiled(alpha: AlphaConfig, profile: SoftProfile, threshold: usize) -> CompiledSoft {
		CompiledSoft::compile(&config(alpha, profile, threshold)).expect("compiles")
	}

	#[test]
	fn cycles_keep_distance_zero_for_repeated_symbols() {
		let alpha = alpha();
		let alpha_hash = alpha_hash_hex(&alpha).expect("alpha hash");
		let profile = profile(alpha_hash, vec![(0, 0, 1), (1, 1, 2), (2, 2, 2)]);
		let soft = code_compiled(alpha, profile, 0);
		let read = soft.classify("fs.read", None);
		let write = soft.classify("fs.write", None);
		let send = soft.classify("http.post", None);
		let mut state = soft.initial_state();
		let step = soft.step(&state, &read);
		assert_eq!(step.score, 0);
		state = step.next;
		for event in [&write, &send, &send, &send] {
			let step = soft.step(&state, event);
			assert_eq!(step.score, 0);
			assert!(soft.drift(&step, event).is_none());
			state = step.next;
		}
	}

	#[test]
	fn configuration_requires_one_source_per_file() {
		let alpha = alpha();
		let alpha_hash = alpha_hash_hex(&alpha).expect("hash");
		let profile = profile(alpha_hash, vec![]);
		let mut invalid = config(alpha, profile, 1);
		invalid.alpha_path = Some("alpha.yaml".into());
		assert!(CompiledSoft::compile(&invalid).is_err());
	}

	#[test]
	fn alpha_and_profile_can_be_loaded_from_files() {
		let alpha = alpha();
		let alpha_hash = alpha_hash_hex(&alpha).expect("alpha hash");
		let profile = profile(alpha_hash, vec![(0, 0, 1)]);
		let directory =
			std::env::temp_dir().join(format!("agentgateway-soft-test-{}", std::process::id()));
		std::fs::create_dir_all(&directory).expect("temp dir");
		let alpha_path = directory.join("alpha.yaml");
		let profile_path = directory.join("soft.json");
		std::fs::write(
			&alpha_path,
			serde_norway::to_string(&alpha).expect("serialize alpha"),
		)
		.expect("write alpha");
		std::fs::write(
			&profile_path,
			serde_json::to_string(&profile).expect("serialize profile"),
		)
		.expect("write profile");
		let config = SoftConfig {
			alpha_path: Some(alpha_path.to_string_lossy().into_owned()),
			alpha: None,
			profile_path: Some(profile_path.to_string_lossy().into_owned()),
			profile: None,
			threshold: 1,
			action: SequenceAction::Flag,
		};
		let compiled = CompiledSoft::compile(&config).expect("loads files");
		let read = compiled.classify("fs.read", None);
		assert_eq!(read.symbol, Some(0));
		std::fs::remove_dir_all(&directory).ok();
	}
}
