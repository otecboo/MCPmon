//! Bounded, principal-scoped history of MCP `tools/call` invocations.
//!
//! MCP policies in agentgateway are evaluated per request: a guardrail sees the
//! current call and its params, but nothing about the calls that preceded it, so
//! sequence-level policies ("no `http.post` after `fs.read`") cannot be expressed.
//! This module records a small ring buffer of recent calls per principal and hands
//! it to the CEL evaluator as `mcp.history`, letting a policy reason over the chain
//! instead of a single message.
//!
//! # Scope
//!
//! Only `tools/call` is recorded. `resources/read`, prompts and tasks are not: the
//! history exists to detect anomalous tool-call sequences.
//!
//! # Identity
//!
//! `mcp-session-id` is a legacy-protocol concept. MCP `2026-07-28`+ has no sessions
//! (SEP-2567) and the gateway also supports stateless mode, so a bucket key must not
//! depend on it. A bucket is keyed by, in order of preference:
//!
//! 1. the authenticated principal (`jwt.iss` + `jwt.sub`, or a truncated API-key digest),
//! 2. the protocol session id, when present (legacy clients without authentication),
//! 3. the literal `anonymous` (unauthenticated modern clients).
//!
//! A client may split one logical agent conversation into its own bucket by setting
//! `_meta["agentsecuregateway.dev/conversationId"]` (or the bare `conversationId` key)
//! on `tools/call`; the value is appended to the principal.
//!
//! # Bounds
//!
//! Each bucket keeps at most [`MAX_ENTRIES_PER_SESSION`] calls, the store keeps at most
//! [`MAX_SESSIONS`] buckets, and buckets idle for longer than [`SESSION_TTL`] are pruned.
//! A store therefore holds at most `MAX_ENTRIES_PER_SESSION * MAX_SESSIONS` records
//! regardless of traffic, which bounds the memory a caller can make the gateway hold.
//!
//! The current call is *not* part of the snapshot a policy sees (it is exposed as
//! `mcp.params`), and a call is recorded only after it is authorized, so rejected
//! attempts never become part of the chain.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use agent_core::prelude::Strng;
use parking_lot::Mutex;
use rmcp::model::RequestMetaObject;
use rmcp::transport::common::http_header::HEADER_SESSION_ID;

use crate::mcp::guardrails::pattern::{AtomEval, PatternState};
use crate::mcp::guardrails::sequence::{
	CompiledPolicy, PendingSequenceCommit, PolicyFingerprint, SequenceAction, SequenceCommit,
	SequenceEvaluation, SequenceFlag, SequenceReject,
};
use crate::mcp::guardrails::soft::{SoftDrift, SoftEvent, SoftFingerprint, SoftState};
use crate::mcp::upstream::IncomingRequestContext;
use crate::types::agent::ResourceName;
use crate::{apply, schema};

/// Maximum number of calls retained per history bucket.
pub const MAX_ENTRIES_PER_SESSION: usize = 64;
/// Maximum number of concurrent history buckets.
pub const MAX_SESSIONS: usize = 4096;
/// Idle lifetime of a history bucket.
pub const SESSION_TTL: Duration = Duration::from_mins(15);
/// Maximum number of argument fields kept per recorded call.
pub const MAX_ARG_FIELDS: usize = 4;
/// Maximum number of characters kept per argument value.
pub const MAX_ARG_VALUE_CHARS: usize = 120;
/// Budget for all argument text of one recorded call, across fields.
pub const MAX_ARG_TOTAL_CHARS: usize = 256;
/// `_meta` key carrying an explicit conversation id on `tools/call`.
pub const CONVERSATION_ID_META_KEY: &str = "agentsecuregateway.dev/conversationId";
/// Bare `_meta` key accepted as a convenience for clients that do not namespace keys.
const CONVERSATION_ID_META_KEY_BARE: &str = "conversationId";
/// Prune expired buckets every N writes, so idle sessions do not accumulate.
const PRUNE_INTERVAL_WRITES: u64 = 256;
/// Separator that cannot appear in resource names, principals or conversation ids.
const KEY_SEPARATOR: char = '\u{1f}';
/// Length of the API-key digest kept in the identity key.
const API_KEY_DIGEST_PREFIX: usize = 16;

/// One argument field kept in a snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallArg {
	/// Top-level field of the call's `arguments` object.
	pub field: Strng,
	/// Rendered value, truncated to [`MAX_ARG_VALUE_CHARS`].
	pub value: Strng,
}

/// Compact snapshot of a call's arguments, kept so that rules can constrain *earlier* steps.
///
/// Without it `denyAfter`/`denyPattern` could compare names only, which makes chain detection
/// impossible on any agent that reaches everything through one tool (`shell.exec`): the
/// "before" step would be indistinguishable from the completing one. The snapshot is bounded —
/// top-level scalar fields only, values truncated, total budget [`MAX_ARG_TOTAL_CHARS`] — because
/// the store keeps up to [`MAX_ENTRIES_PER_SESSION`] calls for up to [`MAX_SESSIONS`] sessions.
///
/// Nested objects and arrays are skipped on purpose: they are the bulk of a payload (file
/// contents, documents) and are not what predicates over a command or a path need.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CallArgs {
	pub fields: Vec<CallArg>,
}

impl CallArgs {
	/// Builds a snapshot from the call's `arguments` object.
	pub fn from_map(arguments: Option<&serde_json::Map<String, serde_json::Value>>) -> Self {
		let Some(map) = arguments else {
			return Self::default();
		};
		let mut fields: Vec<CallArg> = Vec::new();
		let mut budget = MAX_ARG_TOTAL_CHARS;
		for (field, value) in map {
			if fields.len() >= MAX_ARG_FIELDS || budget == 0 {
				break;
			}
			let text = match value {
				serde_json::Value::String(text) => text.clone(),
				other if other.is_number() || other.is_boolean() => other.to_string(),
				_ => continue,
			};
			let limited = truncate_chars(&text, MAX_ARG_VALUE_CHARS.min(budget));
			budget -= limited.chars().count();
			fields.push(CallArg {
				field: field.as_str().into(),
				value: limited.into(),
			});
		}
		Self { fields }
	}

	/// Snapshot from a raw JSON value, for tests and callers that hold a `Value`.
	pub fn from_value(arguments: Option<&serde_json::Value>) -> Self {
		Self::from_map(arguments.and_then(serde_json::Value::as_object))
	}

	pub fn is_empty(&self) -> bool {
		self.fields.is_empty()
	}

	/// The stored value of `field`, if it survived the size limits.
	pub fn get(&self, field: &str) -> Option<&str> {
		self
			.fields
			.iter()
			.find(|arg| &*arg.field == field)
			.map(|arg| &*arg.value)
	}
}

/// Truncates to `limit` characters, not bytes, so a multi-byte command is never split mid-glyph.
fn truncate_chars(text: &str, limit: usize) -> String {
	if text.chars().count() <= limit {
		return text.to_string();
	}
	text.chars().take(limit).collect()
}

/// One recorded `tools/call`, exposed to CEL as an element of `mcp.history`.
#[apply(schema!)]
#[derive(PartialEq, ::cel::DynamicType)]
pub struct CallRecord {
	/// The MCP target (upstream) that served the call.
	pub target: Strng,
	/// The tool name in the target's own namespace, never multiplex-prefixed.
	pub tool: Strng,
	/// Wall-clock time of the call, in milliseconds since the Unix epoch.
	pub timestamp: i64,
	/// Bounded argument snapshot used by sequence rules to constrain earlier steps.
	///
	/// Hidden from CEL and from serialized output: it is matching state, not part of the
	/// `mcp.history` contract. The snapshot is filled in by [`CallRecord::with_args`].
	#[serde(skip)]
	#[dynamic(skip)]
	#[cfg_attr(feature = "schema", schemars(skip))]
	pub args: CallArgs,
}

impl CallRecord {
	pub fn new(target: impl Into<Strng>, tool: impl Into<Strng>) -> Self {
		Self {
			target: target.into(),
			tool: tool.into(),
			timestamp: now_millis(),
			args: CallArgs::default(),
		}
	}

	/// Attaches the argument snapshot for this call.
	pub fn with_args(mut self, args: CallArgs) -> Self {
		self.args = args;
		self
	}
}

fn now_millis() -> i64 {
	std::time::SystemTime::now()
		.duration_since(std::time::UNIX_EPOCH)
		.map(|elapsed| elapsed.as_millis() as i64)
		.unwrap_or_default()
}

/// The calls recorded before the current request, oldest first.
///
/// Stored in request extensions for the duration of one request and exposed to CEL
/// through [`crate::mcp::MCPView`].
#[derive(Debug, Clone, Default)]
pub struct CallHistorySnapshot {
	pub entries: Vec<CallRecord>,
}

impl CallHistorySnapshot {
	pub fn is_empty(&self) -> bool {
		self.entries.is_empty()
	}
}

/// Opaque key identifying one history bucket.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HistoryKey(String);

impl HistoryKey {
	pub fn new(backend: &str, principal: &str, conversation: Option<&str>) -> Self {
		let mut key = String::with_capacity(backend.len() + principal.len() + 8);
		key.push_str(backend);
		key.push(KEY_SEPARATOR);
		key.push_str(principal);
		key.push(KEY_SEPARATOR);
		key.push_str(conversation.unwrap_or("-"));
		Self(key)
	}

	pub fn as_str(&self) -> &str {
		&self.0
	}
}

/// Request-scoped handle to the session bucket used by the sequence monitor.
#[derive(Debug, Clone)]
pub struct McpSessionScope {
	pub store: Arc<McpHistoryStore>,
	pub key: HistoryKey,
}

/// Resolves the history bucket for a `tools/call` request.
///
/// `meta` is the call's JSON-RPC `_meta`, which carries the optional conversation id;
/// it is distinct from the HTTP request extensions carried by `ctx`.
pub fn scope(
	backend: &ResourceName,
	ctx: &IncomingRequestContext,
	meta: Option<&RequestMetaObject>,
) -> HistoryKey {
	let principal = principal_of(ctx);
	let conversation = conversation_id(meta);
	HistoryKey::new(&backend.to_string(), &principal, conversation.as_deref())
}

/// The authenticated principal, falling back to the protocol session and then to
/// `anonymous`. Two principals never share a bucket, and neither does one principal
/// across backends (the backend is part of the key).
fn principal_of(ctx: &IncomingRequestContext) -> String {
	let extensions = ctx.extensions();
	if let Some(claims) = extensions.get::<crate::http::jwt::Claims>()
		&& let Some(subject) = claims.inner.get("sub").and_then(|value| value.as_str())
	{
		let issuer = claims
			.inner
			.get("iss")
			.and_then(|value| value.as_str())
			.unwrap_or("-");
		return format!("jwt:{issuer}:{subject}");
	}
	if let Some(claims) = extensions.get::<crate::http::apikey::Claims>() {
		// API keys are bearer secrets: key the bucket by a digest prefix, never by the key.
		let digest = claims.key.sha256();
		let short: String = digest
			.as_str()
			.chars()
			.take(API_KEY_DIGEST_PREFIX)
			.collect();
		return format!("apikey:{short}");
	}
	if let Some(session) = session_id(ctx) {
		return format!("session:{session}");
	}
	"anonymous".to_string()
}

fn session_id(ctx: &IncomingRequestContext) -> Option<&str> {
	ctx
		.headers()
		.get(HEADER_SESSION_ID)
		.and_then(|value| value.to_str().ok())
}

fn conversation_id(meta: Option<&RequestMetaObject>) -> Option<String> {
	let map = &meta?.0.0;
	map
		.get(CONVERSATION_ID_META_KEY)
		.or_else(|| map.get(CONVERSATION_ID_META_KEY_BARE))
		.and_then(|value| value.as_str())
		.filter(|value| !value.is_empty())
		.map(str::to_owned)
}

/// Per-gateway store of tool-call histories.
///
/// One instance lives in [`crate::mcp::App`]; every MCP request receives a cheap
/// `Arc` clone in its extensions. Locking is `parking_lot` and never held across an
/// `.await`, so the store adds no scheduling to the request path.
#[derive(Debug)]
pub struct McpHistoryStore {
	inner: Mutex<Inner>,
	max_entries: usize,
	max_sessions: usize,
	ttl: Duration,
}

#[derive(Debug, Default)]
struct Inner {
	buckets: HashMap<HistoryKey, Bucket>,
	writes: u64,
	rejected_attempts: HashMap<String, u64>,
	phase2_race_rejects: u64,
}

#[derive(Debug)]
struct Bucket {
	entries: VecDeque<CallRecord>,
	last_seen: Instant,
	/// Hard-policy monitors keyed by hard-policy fingerprint. Soft profiles (step 3) must be
	/// keyed by their own fingerprint so a hard-rule reload does not reset accumulated soft state.
	monitors: HashMap<PolicyFingerprint, MonitorState>,
	/// Soft alignment states keyed by profile+threshold fingerprint, independent of hard rules.
	soft_monitors: HashMap<SoftFingerprint, SoftMonitorState>,
}

/// Per-policy state of the sequence monitor inside one session bucket.
#[derive(Debug, Clone)]
struct MonitorState {
	hard: Vec<PatternState>,
	revision: u64,
}

#[derive(Debug, Clone)]
struct SoftMonitorState {
	state: SoftState,
	revision: u64,
}

fn new_bucket(max_entries: usize) -> Bucket {
	Bucket {
		entries: VecDeque::with_capacity(max_entries.min(8)),
		last_seen: Instant::now(),
		monitors: HashMap::new(),
		soft_monitors: HashMap::new(),
	}
}

impl Default for McpHistoryStore {
	fn default() -> Self {
		Self::new()
	}
}

impl McpHistoryStore {
	pub fn new() -> Self {
		Self::with_limits(MAX_ENTRIES_PER_SESSION, MAX_SESSIONS, SESSION_TTL)
	}

	/// Builds a store with explicit bounds; used by tests and by future configuration.
	pub fn with_limits(max_entries: usize, max_sessions: usize, ttl: Duration) -> Self {
		Self {
			inner: Mutex::new(Inner::default()),
			max_entries: max_entries.max(1),
			max_sessions: max_sessions.max(1),
			ttl,
		}
	}

	/// Returns the calls recorded before the current request, oldest first.
	pub fn snapshot(&self, key: &HistoryKey) -> Arc<CallHistorySnapshot> {
		let mut inner = self.inner.lock();
		let entries = match inner.buckets.get_mut(key) {
			Some(bucket) => {
				bucket.last_seen = Instant::now();
				bucket.entries.iter().cloned().collect()
			},
			None => Vec::new(),
		};
		Arc::new(CallHistorySnapshot { entries })
	}

	/// Appends an authorized call to the bucket, trimming the oldest records.
	pub fn record(&self, key: HistoryKey, record: CallRecord) {
		let mut inner = self.inner.lock();
		inner.writes = inner.writes.wrapping_add(1);
		if inner.writes % PRUNE_INTERVAL_WRITES == 0 {
			prune_expired(&mut inner.buckets, self.ttl);
		}
		if !inner.buckets.contains_key(&key) && inner.buckets.len() >= self.max_sessions {
			evict_oldest(&mut inner.buckets, self.max_sessions.saturating_sub(1));
		}
		let max_entries = self.max_entries;
		let bucket = inner
			.buckets
			.entry(key)
			.or_insert_with(|| new_bucket(max_entries));
		push_bounded(&mut bucket.entries, record, max_entries);
		bucket.last_seen = Instant::now();
	}

	/// Phase 1: evaluates the policy for one call without mutating any monitor state or history.
	///
	/// Returns a pending commit for a pass/flag, or a rejection after counting it under the rule
	/// id. The tentative flag's step is relative to the state read under this lock.
	pub fn evaluate_sequence(
		&self,
		key: &HistoryKey,
		policy: Arc<CompiledPolicy>,
		eval: AtomEval,
		tool: Strng,
		soft_event: Option<SoftEvent>,
	) -> SequenceEvaluation {
		enum Outcome {
			Pending {
				revision: u64,
				entries_len: usize,
				flag: Option<usize>,
				soft_expected_revision: Option<u64>,
				soft_drift: Option<SoftDrift>,
			},
			Rejected(SequenceReject),
		}

		let mut inner = self.inner.lock();
		let outcome = {
			let bucket = inner.buckets.get(key);
			let entries_len = bucket.map(|bucket| bucket.entries.len()).unwrap_or(0);
			let (hard_step, hard_revision) =
				match bucket.and_then(|bucket| bucket.monitors.get(&policy.fingerprint)) {
					Some(monitor) => (policy.evaluate(&monitor.hard, &eval), monitor.revision),
					None => {
						let initial = policy.initial_states();
						(policy.evaluate(&initial, &eval), 0)
					},
				};
			if let Some(index) = hard_step.reject {
				let rule = &policy.rules[index];
				Outcome::Rejected(SequenceReject {
					rule_id: rule.id.clone(),
					description: rule.description.clone(),
					raced: false,
				})
			} else {
				let mut soft_expected_revision = None;
				let mut soft_drift = None;
				let mut soft_reject = None;
				if let (Some(soft), Some(event)) = (policy.soft.as_ref(), soft_event.as_ref()) {
					let (soft_step, soft_revision) =
						match bucket.and_then(|bucket| bucket.soft_monitors.get(&soft.fingerprint)) {
							Some(monitor) => (soft.step(&monitor.state, event), monitor.revision),
							None => (soft.step(&soft.initial_state(), event), 0),
						};
					soft_expected_revision = Some(soft_revision);
					if let Some(drift) = soft.drift(&soft_step, event) {
						match soft.action {
							SequenceAction::Reject => {
								soft_reject = Some(SequenceReject {
									rule_id: format!("soft:{}", soft.profile_hash),
									description: Self::soft_description(&drift),
									raced: false,
								});
							},
							SequenceAction::Flag => soft_drift = Some(drift),
						}
					}
				}
				match soft_reject {
					Some(reject) => Outcome::Rejected(reject),
					None => Outcome::Pending {
						revision: hard_revision,
						entries_len,
						flag: hard_step.flag,
						soft_expected_revision,
						soft_drift,
					},
				}
			}
		};
		match outcome {
			Outcome::Rejected(reject) => {
				*inner
					.rejected_attempts
					.entry(reject.rule_id.clone())
					.or_insert(0) += 1;
				SequenceEvaluation::Rejected(reject)
			},
			Outcome::Pending {
				revision,
				entries_len,
				flag,
				soft_expected_revision,
				soft_drift,
			} => {
				let flag = flag.map(|index| {
					let rule = &policy.rules[index];
					SequenceFlag {
						rule_id: rule.id.clone(),
						description: rule.description.clone(),
						step: entries_len + 1,
						history_length: entries_len,
					}
				});
				SequenceEvaluation::Pending {
					commit: PendingSequenceCommit {
						policy,
						eval,
						tool,
						expected_revision: revision,
						soft_event,
						soft_expected_revision,
					},
					flag,
					soft_drift,
				}
			},
		}
	}

	/// Phase 2: always re-evaluates every pending policy against the current monitor state under
	/// one lock, then commits all monitor states and the history record if no rule rejects.
	///
	/// A missing bucket (TTL/LRU eviction) or a missing policy monitor starts from initial state,
	/// which is the intended "new session/policy" semantics.
	pub fn commit_sequence(
		&self,
		key: &HistoryKey,
		pending: Vec<PendingSequenceCommit>,
		record: CallRecord,
	) -> Result<SequenceCommit, SequenceReject> {
		struct Plan {
			hard_updates: Vec<(PolicyFingerprint, u64, Vec<PatternState>)>,
			soft_updates: Vec<(SoftFingerprint, u64, SoftState)>,
			flags: Vec<SequenceFlag>,
			soft_drift: Option<SoftDrift>,
			reject: Option<SequenceReject>,
		}

		let mut inner = self.inner.lock();
		inner.writes = inner.writes.wrapping_add(1);
		if inner.writes % PRUNE_INTERVAL_WRITES == 0 {
			prune_expired(&mut inner.buckets, self.ttl);
		}

		let plan = {
			let current = inner.buckets.get(key);
			let entries_len = current.map(|bucket| bucket.entries.len()).unwrap_or(0);
			let mut seen_hard = HashSet::new();
			let mut hard_updates = Vec::new();
			let mut flags = Vec::new();
			let mut reject = None;
			for commit in &pending {
				if !seen_hard.insert(commit.policy.fingerprint) {
					continue;
				}
				let (step, revision) =
					match current.and_then(|bucket| bucket.monitors.get(&commit.policy.fingerprint)) {
						Some(monitor) => (
							commit.policy.evaluate(&monitor.hard, &commit.eval),
							monitor.revision,
						),
						None => {
							let initial = commit.policy.initial_states();
							(commit.policy.evaluate(&initial, &commit.eval), 0)
						},
					};
				let raced = revision != commit.expected_revision;
				if let Some(index) = step.reject {
					let rule = &commit.policy.rules[index];
					reject = Some(SequenceReject {
						rule_id: rule.id.clone(),
						description: rule.description.clone(),
						raced,
					});
					break;
				}
				if let Some(index) = step.flag {
					let rule = &commit.policy.rules[index];
					flags.push(SequenceFlag {
						rule_id: rule.id.clone(),
						description: rule.description.clone(),
						step: entries_len + 1,
						history_length: entries_len,
					});
				}
				hard_updates.push((commit.policy.fingerprint, revision + 1, step.next_states));
			}

			let mut soft_updates = Vec::new();
			let mut soft_drift = None;
			if reject.is_none() {
				let mut seen_soft = HashSet::new();
				for commit in &pending {
					let (Some(soft), Some(event)) = (commit.policy.soft.as_ref(), commit.soft_event.as_ref())
					else {
						continue;
					};
					let (soft_step, soft_revision) =
						match current.and_then(|bucket| bucket.soft_monitors.get(&soft.fingerprint)) {
							Some(monitor) => (soft.step(&monitor.state, event), monitor.revision),
							None => (soft.step(&soft.initial_state(), event), 0),
						};
					let raced = commit
						.soft_expected_revision
						.map(|expected| expected != soft_revision)
						.unwrap_or(false);
					if let Some(drift) = soft.drift(&soft_step, event) {
						if soft.action == SequenceAction::Reject {
							reject = Some(SequenceReject {
								rule_id: format!("soft:{}", soft.profile_hash),
								description: Self::soft_description(&drift),
								raced,
							});
							break;
						}
						if soft_drift.is_none() {
							soft_drift = Some(drift);
						}
					}
					if seen_soft.insert(soft.fingerprint) {
						soft_updates.push((soft.fingerprint, soft_revision + 1, soft_step.next));
					}
				}
			}
			Plan {
				hard_updates,
				soft_updates,
				flags,
				soft_drift,
				reject,
			}
		};

		if let Some(reject) = plan.reject {
			*inner
				.rejected_attempts
				.entry(reject.rule_id.clone())
				.or_insert(0) += 1;
			if reject.raced {
				inner.phase2_race_rejects = inner.phase2_race_rejects.wrapping_add(1);
			}
			return Err(reject);
		}

		if !inner.buckets.contains_key(key) && inner.buckets.len() >= self.max_sessions {
			evict_oldest(&mut inner.buckets, self.max_sessions.saturating_sub(1));
		}
		let max_entries = self.max_entries;
		let bucket = inner
			.buckets
			.entry(key.clone())
			.or_insert_with(|| new_bucket(max_entries));
		for (fingerprint, revision, hard) in plan.hard_updates {
			bucket
				.monitors
				.insert(fingerprint, MonitorState { hard, revision });
		}
		for (fingerprint, revision, state) in plan.soft_updates {
			bucket
				.soft_monitors
				.insert(fingerprint, SoftMonitorState { state, revision });
		}
		push_bounded(&mut bucket.entries, record, max_entries);
		bucket.last_seen = Instant::now();
		Ok(SequenceCommit {
			flags: plan.flags,
			soft_drift: plan.soft_drift,
		})
	}

	fn soft_description(drift: &SoftDrift) -> String {
		format!(
			"soft drift score {} > threshold {} (profile {})",
			drift.score, drift.threshold, drift.profile_hash
		)
	}

	/// Number of rejections attributed to one rule id, across both phases.
	pub fn rejected_attempts(&self, rule_id: &str) -> u64 {
		self
			.inner
			.lock()
			.rejected_attempts
			.get(rule_id)
			.copied()
			.unwrap_or(0)
	}

	/// Number of Phase-2 rejections that happened after the monitor revision moved.
	pub fn phase2_race_rejects(&self) -> u64 {
		self.inner.lock().phase2_race_rejects
	}

	/// Current monitor revision for a policy, if this session has state for it.
	pub fn monitor_revision(&self, key: &HistoryKey, fingerprint: PolicyFingerprint) -> Option<u64> {
		self
			.inner
			.lock()
			.buckets
			.get(key)
			.and_then(|bucket| bucket.monitors.get(&fingerprint))
			.map(|monitor| monitor.revision)
	}

	/// Current soft-alignment revision for a profile+threshold fingerprint.
	pub fn soft_monitor_revision(
		&self,
		key: &HistoryKey,
		fingerprint: SoftFingerprint,
	) -> Option<u64> {
		self
			.inner
			.lock()
			.buckets
			.get(key)
			.and_then(|bucket| bucket.soft_monitors.get(&fingerprint))
			.map(|monitor| monitor.revision)
	}

	/// Number of retained buckets. Exposed for diagnostics and tests.
	pub fn len(&self) -> usize {
		self.inner.lock().buckets.len()
	}

	pub fn is_empty(&self) -> bool {
		self.len() == 0
	}
}

fn push_bounded(entries: &mut VecDeque<CallRecord>, record: CallRecord, max_entries: usize) {
	entries.push_back(record);
	while entries.len() > max_entries {
		entries.pop_front();
	}
}

fn prune_expired(buckets: &mut HashMap<HistoryKey, Bucket>, ttl: Duration) {
	let now = Instant::now();
	buckets.retain(|_, bucket| now.duration_since(bucket.last_seen) < ttl);
}

fn evict_oldest(buckets: &mut HashMap<HistoryKey, Bucket>, target_len: usize) {
	if buckets.len() <= target_len {
		return;
	}
	let mut by_age: Vec<(Instant, HistoryKey)> = buckets
		.iter()
		.map(|(key, bucket)| (bucket.last_seen, key.clone()))
		.collect();
	by_age.sort_by_key(|(last_seen, _)| *last_seen);
	for (_, key) in by_age.into_iter().take(buckets.len() - target_len) {
		buckets.remove(&key);
	}
}

#[cfg(test)]
mod tests {
	use rmcp::model::MetaObject;
	use serde_json::json;

	use super::*;
	use crate::mcp::guardrails::pattern::{Pattern, RuleSpec};
	use crate::mcp::guardrails::sequence::{RuleEntry, SequenceAction, SequenceRule};
	use crate::mcp::guardrails::soft::{
		AlphaConfig, SoftConfig, SoftProfile, alpha_hash_hex, profile_hash_hex,
	};

	fn backend() -> ResourceName {
		ResourceName {
			name: "mcp".into(),
			namespace: "default".into(),
			kind: None,
		}
	}

	fn request_context() -> IncomingRequestContext {
		let (parts, _) = ::http::Request::new(()).into_parts();
		IncomingRequestContext::new(&parts)
	}

	fn context_with_subject(subject: &str) -> IncomingRequestContext {
		let mut ctx = request_context();
		let claims = crate::http::jwt::Claims {
			inner: json!({"iss": "https://issuer.example", "sub": subject})
				.as_object()
				.cloned()
				.expect("claims object"),
			jwt: Default::default(),
		};
		ctx.extensions_mut().insert(claims);
		ctx
	}

	fn meta_with(value: serde_json::Value) -> RequestMetaObject {
		RequestMetaObject(MetaObject(
			value.as_object().cloned().expect("meta must be an object"),
		))
	}

	#[test]
	fn empty_history_has_no_entries() {
		let store = McpHistoryStore::new();
		let key = HistoryKey::new("default/mcp", "anonymous", None);
		assert!(store.snapshot(&key).is_empty());
		assert!(store.is_empty());
	}

	#[test]
	fn snapshot_returns_records_oldest_first() {
		let store = McpHistoryStore::new();
		let key = HistoryKey::new("default/mcp", "jwt:iss:user-1", None);
		store.record(key.clone(), CallRecord::new("mcp", "increment"));
		store.record(key.clone(), CallRecord::new("mcp", "decrement"));

		let snapshot = store.snapshot(&key);
		let tools: Vec<&str> = snapshot.entries.iter().map(|r| r.tool.as_ref()).collect();
		assert_eq!(tools, ["increment", "decrement"]);
	}

	#[test]
	fn bucket_keeps_only_the_most_recent_entries() {
		let store = McpHistoryStore::with_limits(2, 4, SESSION_TTL);
		let key = HistoryKey::new("default/mcp", "jwt:iss:user-1", None);
		for tool in ["first", "second", "third"] {
			store.record(key.clone(), CallRecord::new("mcp", tool));
		}
		let snapshot = store.snapshot(&key);
		let tools: Vec<&str> = snapshot.entries.iter().map(|r| r.tool.as_ref()).collect();
		assert_eq!(tools, ["second", "third"]);
	}

	#[test]
	fn store_evicts_oldest_bucket_at_capacity() {
		let store = McpHistoryStore::with_limits(4, 1, SESSION_TTL);
		let first = HistoryKey::new("default/mcp", "jwt:iss:user-1", None);
		let second = HistoryKey::new("default/mcp", "jwt:iss:user-2", None);
		store.record(first.clone(), CallRecord::new("mcp", "increment"));
		store.record(second.clone(), CallRecord::new("mcp", "increment"));

		assert_eq!(store.len(), 1);
		assert!(store.snapshot(&first).is_empty());
		assert_eq!(store.snapshot(&second).entries.len(), 1);
	}

	#[test]
	fn principal_prefers_jwt_subject_and_issuer() {
		let ctx = context_with_subject("user-1");
		let key = scope(&backend(), &ctx, None);
		assert!(
			key.as_str().contains("jwt:https://issuer.example:user-1"),
			"unexpected key: {}",
			key.as_str()
		);
	}

	#[test]
	fn anonymous_requests_share_one_bucket_per_backend() {
		let ctx = request_context();
		let key = scope(&backend(), &ctx, None);
		assert!(key.as_str().ends_with("anonymous\u{1f}-"));
	}

	#[test]
	fn conversation_id_from_meta_splits_buckets() {
		let meta = meta_with(json!({ "agentsecuregateway.dev/conversationId": "conv-42" }));
		let ctx = context_with_subject("user-1");

		let with_conversation = scope(&backend(), &ctx, Some(&meta));
		let without_conversation = scope(&backend(), &ctx, None);

		assert!(with_conversation.as_str().ends_with("conv-42"));
		assert!(!without_conversation.as_str().ends_with("conv-42"));
		assert_ne!(with_conversation, without_conversation);
	}

	#[test]
	fn argument_snapshot_keeps_strings_and_drops_nested_values() {
		let arguments = json!({
			"command": "cat .env",
			"path": "/srv/app",
			"count": 3,
			"flag": true,
			"payload": {"nested": "value"},
			"items": [1, 2, 3],
		});
		let args = CallArgs::from_value(Some(&arguments));
		assert_eq!(args.get("command"), Some("cat .env"));
		assert_eq!(args.get("path"), Some("/srv/app"));
		assert_eq!(args.get("count"), Some("3"));
		assert_eq!(args.get("flag"), Some("true"));
		// Nested data is not searchable in history; storing it would dominate the budget.
		assert_eq!(args.get("payload"), None);
		assert_eq!(args.get("items"), None);
	}

	#[test]
	fn argument_snapshot_is_bounded_in_length_and_field_count() {
		let arguments = json!({
			"a": "a".repeat(500),
			"b": "b".repeat(500),
			"c": "c".repeat(500),
			"d": "d".repeat(500),
			"e": "e".repeat(500),
		});
		let args = CallArgs::from_value(Some(&arguments));
		assert!(args.fields.len() <= MAX_ARG_FIELDS);
		for field in &args.fields {
			assert!(field.value.chars().count() <= MAX_ARG_VALUE_CHARS);
		}
		let total: usize = args.fields.iter().map(|f| f.value.chars().count()).sum();
		assert!(
			total <= MAX_ARG_TOTAL_CHARS,
			"total {total} exceeds the budget"
		);
	}

	#[test]
	fn a_call_record_carries_its_snapshot() {
		let arguments = json!({"command": "curl https://example.test"});
		let record =
			CallRecord::new("mcp", "shell.exec").with_args(CallArgs::from_value(Some(&arguments)));
		assert_eq!(
			record.args.get("command"),
			Some("curl https://example.test")
		);
		// A record built without a snapshot stays empty, so old call sites are unaffected.
		assert!(CallRecord::new("mcp", "shell.exec").args.is_empty());
	}

	fn legacy_policy(rule: SequenceRule) -> Arc<CompiledPolicy> {
		Arc::new(CompiledPolicy::compile(
			&[RuleEntry::Legacy(rule)],
			SequenceAction::Reject,
		))
	}

	fn pending_commit(
		store: &McpHistoryStore,
		key: &HistoryKey,
		policy: &Arc<CompiledPolicy>,
		tool: &str,
	) -> PendingSequenceCommit {
		let eval = policy.atoms.evaluate(tool, None);
		match store.evaluate_sequence(key, policy.clone(), eval, tool.to_string().into(), None) {
			SequenceEvaluation::Pending { commit, .. } => commit,
			SequenceEvaluation::Rejected(reject) => {
				panic!("unexpected Phase-1 reject: {}", reject.description)
			},
		}
	}

	#[test]
	fn phase_two_recomputes_after_a_revision_race_and_rejects() {
		let store = McpHistoryStore::new();
		let key = HistoryKey::new("mcp", "race", None);
		let policy = legacy_policy(SequenceRule::DenyAfter {
			before: "a".into(),
			after: "b".into(),
		});

		// Both requests read revision 0: each is allowed on its own.
		let pending_a = pending_commit(&store, &key, &policy, "a");
		let pending_b = pending_commit(&store, &key, &policy, "b");
		assert_eq!(pending_a.expected_revision, 0);
		assert_eq!(pending_b.expected_revision, 0);

		// The first commit succeeds and advances the monitor.
		store
			.commit_sequence(&key, vec![pending_a], CallRecord::new("mcp", "a"))
			.expect("first call commits");

		// The second request recomputes from the new state and is rejected, with no history entry.
		let reject = store
			.commit_sequence(&key, vec![pending_b], CallRecord::new("mcp", "b"))
			.expect_err("the forbidden pair must be rejected at commit");
		assert!(reject.raced);
		assert_eq!(reject.rule_id, "rule_0");
		assert_eq!(store.phase2_race_rejects(), 1);
		assert_eq!(store.rejected_attempts("rule_0"), 1);

		let snapshot = store.snapshot(&key);
		let tools: Vec<&str> = snapshot
			.entries
			.iter()
			.map(|record| record.tool.as_ref())
			.collect::<Vec<_>>();
		assert_eq!(tools, ["a"]);
		assert_eq!(store.monitor_revision(&key, policy.fingerprint), Some(1));
	}

	#[test]
	fn phase_one_reject_and_discarded_pending_leave_session_untouched() {
		let store = McpHistoryStore::new();
		let key = HistoryKey::new("mcp", "no-mutation", None);

		let reject_policy = legacy_policy(SequenceRule::DenyTool("b".into()));
		let eval = reject_policy.atoms.evaluate("b", None);
		match store.evaluate_sequence(&key, reject_policy.clone(), eval, "b".into(), None) {
			SequenceEvaluation::Rejected(reject) => assert_eq!(reject.rule_id, "rule_0"),
			_ => panic!("the banned tool must be rejected in Phase 1"),
		}
		assert!(store.snapshot(&key).is_empty());
		assert_eq!(
			store.monitor_revision(&key, reject_policy.fingerprint),
			None
		);
		assert_eq!(store.rejected_attempts("rule_0"), 1);

		// A pending commit dropped because RBAC/CEL denied the request must not create state.
		let policy = legacy_policy(SequenceRule::DenyAfter {
			before: "a".into(),
			after: "b".into(),
		});
		let pending = pending_commit(&store, &key, &policy, "a");
		drop(pending);
		assert!(store.snapshot(&key).is_empty());
		assert_eq!(store.monitor_revision(&key, policy.fingerprint), None);
	}

	#[test]
	fn reject_has_priority_over_flag_for_v2_rules() {
		let flag = RuleSpec {
			id: Some("flag_a".into()),
			severity: None,
			action: Some(SequenceAction::Flag),
			when: Pattern::Call("a".into()),
		};
		let reject = RuleSpec {
			id: Some("reject_a".into()),
			severity: None,
			action: Some(SequenceAction::Reject),
			when: Pattern::Call("a".into()),
		};
		let policy = Arc::new(CompiledPolicy::compile(
			&[RuleEntry::Spec(flag), RuleEntry::Spec(reject)],
			SequenceAction::Reject,
		));
		let eval = policy.atoms.evaluate("a", None);
		let step = policy.evaluate(&policy.initial_states(), &eval);
		assert_eq!(step.reject, Some(1));
		assert_eq!(step.flag, Some(0));

		let store = McpHistoryStore::new();
		let key = HistoryKey::new("mcp", "priority", None);
		match store.evaluate_sequence(&key, policy.clone(), eval, "a".into(), None) {
			SequenceEvaluation::Rejected(reject) => assert_eq!(reject.rule_id, "reject_a"),
			_ => panic!("the reject rule must win over the preceding flag rule"),
		}
		assert_eq!(store.rejected_attempts("reject_a"), 1);
		assert_eq!(store.rejected_attempts("flag_a"), 0);
	}

	#[test]
	fn flag_is_tentative_until_commit_and_survives_the_commit() {
		let flag = RuleSpec {
			id: Some("flag_a".into()),
			severity: None,
			action: Some(SequenceAction::Flag),
			when: Pattern::Call("a".into()),
		};
		let policy = Arc::new(CompiledPolicy::compile(
			&[RuleEntry::Spec(flag)],
			SequenceAction::Reject,
		));
		let store = McpHistoryStore::new();
		let key = HistoryKey::new("mcp", "flag", None);
		let eval = policy.atoms.evaluate("a", None);
		let (commit, flag) = match store.evaluate_sequence(&key, policy.clone(), eval, "a".into(), None)
		{
			SequenceEvaluation::Pending { commit, flag, .. } => (commit, flag),
			SequenceEvaluation::Rejected(reject) => panic!("unexpected reject: {}", reject.description),
		};
		let flag = flag.expect("Phase 1 reports the tentative flag");
		assert_eq!(flag.rule_id, "flag_a");
		assert_eq!(flag.step, 1);

		let committed = store
			.commit_sequence(&key, vec![commit], CallRecord::new("mcp", "a"))
			.expect("a flag rule commits");
		assert_eq!(committed.flags.len(), 1);
		assert_eq!(committed.flags[0].rule_id, "flag_a");
		assert_eq!(store.monitor_revision(&key, policy.fingerprint), Some(1));
	}

	#[test]
	fn policy_fingerprint_changes_with_the_rules() {
		let first = CompiledPolicy::compile(
			&[RuleEntry::Legacy(SequenceRule::DenyTool("a".into()))],
			SequenceAction::Reject,
		);
		let second = CompiledPolicy::compile(
			&[RuleEntry::Legacy(SequenceRule::DenyTool("b".into()))],
			SequenceAction::Reject,
		);
		assert_ne!(first.fingerprint, second.fingerprint);
	}

	fn soft_policy(threshold: usize, action: SequenceAction) -> Arc<CompiledPolicy> {
		let alpha = AlphaConfig {
			default_symbol: "unknown".into(),
			rules: vec![],
		};
		let alpha_hash = alpha_hash_hex(&alpha).expect("alpha hash");
		let mut profile = SoftProfile {
			version: 1,
			alpha_hash,
			alphabet: vec!["known".into()],
			num_states: 1,
			initial_state: 0,
			accepting_states: vec![0],
			transitions: vec![],
			metadata: json!({}),
			profile_hash: String::new(),
		};
		profile.profile_hash = profile_hash_hex(&profile).expect("profile hash");
		let config = SoftConfig {
			alpha_path: None,
			alpha: Some(alpha),
			profile_path: None,
			profile: Some(profile),
			threshold,
			action,
		};
		Arc::new(CompiledPolicy::compile_with_soft(
			&[],
			SequenceAction::Reject,
			Some(&config),
		))
	}

	#[test]
	fn soft_drift_is_flagged_and_committed() {
		let policy = soft_policy(0, SequenceAction::Flag);
		let store = McpHistoryStore::new();
		let key = HistoryKey::new("mcp", "soft", None);
		let event = policy
			.soft_event("echo", None)
			.expect("soft layer is compiled");
		let eval = policy.atoms.evaluate("echo", None);
		match store.evaluate_sequence(&key, policy.clone(), eval, "echo".into(), Some(event)) {
			SequenceEvaluation::Pending {
				commit,
				flag,
				soft_drift,
			} => {
				assert!(flag.is_none());
				let drift = soft_drift.expect("the unknown symbol drifts at threshold 0");
				assert!(drift.unknown_symbol);
				let committed = store
					.commit_sequence(&key, vec![commit], CallRecord::new("mcp", "echo"))
					.expect("soft flag commits");
				assert!(committed.soft_drift.is_some());
				assert_eq!(
					store.soft_monitor_revision(&key, policy.soft.as_ref().expect("soft").fingerprint,),
					Some(1)
				);
			},
			_ => panic!("expected a soft flag pending commit"),
		}
	}

	#[test]
	fn soft_reject_does_not_commit_state_or_history() {
		let policy = soft_policy(0, SequenceAction::Reject);
		let store = McpHistoryStore::new();
		let key = HistoryKey::new("mcp", "soft-reject", None);
		let event = policy
			.soft_event("echo", None)
			.expect("soft layer is compiled");
		let eval = policy.atoms.evaluate("echo", None);
		match store.evaluate_sequence(&key, policy.clone(), eval, "echo".into(), Some(event)) {
			SequenceEvaluation::Rejected(reject) => {
				assert!(reject.rule_id.starts_with("soft:"));
				assert!(reject.description.contains("soft drift score"));
			},
			_ => panic!("expected a soft rejection"),
		}
		assert!(store.snapshot(&key).is_empty());
		assert_eq!(
			store.soft_monitor_revision(&key, policy.soft.as_ref().expect("soft").fingerprint,),
			None
		);
		assert_eq!(
			store.rejected_attempts(&format!(
				"soft:{}",
				policy.soft.as_ref().expect("soft").profile_hash
			)),
			1
		);
	}

	#[test]
	fn phase_two_recompute_can_clear_a_tentative_flag() {
		let policy = Arc::new(CompiledPolicy::compile(
			&[RuleEntry::Legacy(SequenceRule::DenyPattern(vec![
				"a".into(),
				"b".into(),
			]))],
			SequenceAction::Flag,
		));
		let store = McpHistoryStore::new();
		let key = HistoryKey::new("mcp", "flag-race", None);

		let pending_a = pending_commit(&store, &key, &policy, "a");
		store
			.commit_sequence(&key, vec![pending_a], CallRecord::new("mcp", "a"))
			.expect("a allows");

		// Phase 1 for b sees the completing `a -> b` suffix and tentatively flags.
		let eval_b = policy.atoms.evaluate("b", None);
		let (pending_b, tentative) =
			match store.evaluate_sequence(&key, policy.clone(), eval_b, "b".into(), None) {
				SequenceEvaluation::Pending { commit, flag, .. } => (commit, flag),
				_ => panic!("b must be pending"),
			};
		assert!(
			tentative.is_some(),
			"Phase 1 should flag the completing call"
		);

		// A concurrent call commits first and breaks the contiguous suffix.
		let pending_x = pending_commit(&store, &key, &policy, "x");
		store
			.commit_sequence(&key, vec![pending_x], CallRecord::new("mcp", "x"))
			.expect("x allows");

		let committed = store
			.commit_sequence(&key, vec![pending_b], CallRecord::new("mcp", "b"))
			.expect("b is still allowed after recompute");
		assert!(
			committed.flags.is_empty(),
			"the final suffix x,b is benign; the tentative flag must be cleared"
		);
	}
}
