//! etcd-like KV store: Raft log as WAL, in-memory MVCC, snapshots and log compaction, time-travel reads.
//!
//! This module is the pure MVCC state machine: `apply(command) -> result`, no clock, no I/O.
//! Every successful write creates a new global revision. Each version of a key is stored
//! under `(key, revision)`; a delete stores a tombstone. Reads can target any revision in
//! `[compacted, current]` (time travel); older reads return [`Error::Compacted`].
//!
//! Wall-clock time enters only through [`Command::Stamped`]: the proposer stamps the
//! command, so every replica derives the same revision-to-time index. [`Store::get_at_time`]
//! reads by time and [`Store::retention_target`] turns a [`Retention`] policy into the
//! revision a host should propose as [`Command::Compact`].
//!
//! Who and why enter through [`Command::Audited`]. Every write revision keeps an
//! [`AuditRecord`]; before a compaction drops a revision, the host archives its record to an
//! [`AuditSegment`] (see [`Store::audit_to_archive`]), and [`Store::audit`] answers queries
//! over the archive plus the live records, so results do not change with compaction.

use std::collections::{BTreeMap, BTreeSet};

pub mod audit;
mod codec;
pub mod local;
pub mod replica;

pub use audit::{AuditOp, AuditQuery, AuditRecord, AuditSegment, DenialAudit, FileAudit, MemAudit};
pub use local::AuditedStore;

use codec::{Reader, Writer};

pub type Key = Vec<u8>;
pub type Value = Vec<u8>;
pub type Revision = u64;

/// Snapshot image header: magic, then one format-version byte. See
/// [`Store::to_bytes`] for the layout and the pre-header rejection decision.
const IMAGE_MAGIC: &[u8] = b"FLST";
const IMAGE_VERSION: u8 = 1;

/// A write applied to the store. Deterministic: the same command sequence yields the same state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Command {
    Put {
        key: Key,
        value: Value,
    },
    Delete {
        key: Key,
    },
    /// Write `value` (or delete when `None`) only if the key's current mod revision equals
    /// `expected_mod_rev`. `0` means "the key must not exist".
    Cas {
        key: Key,
        expected_mod_rev: Revision,
        value: Option<Value>,
    },
    /// Several [`TxnOp`]s applied atomically: every `expected_mod_rev` is checked first and,
    /// if all hold, every changed key is written in one revision. On a mismatch nothing is
    /// written and the first mismatching op (in order) reports [`Error::CasConflict`].
    /// Keys must be distinct: [`Command::decode`] rejects duplicates, and applying a
    /// duplicate-key `Txn` fails with [`Error::DuplicateKey`] and writes nothing.
    Txn {
        ops: Vec<TxnOp>,
    },
    /// Drop history older than `rev`. Reads below `rev` then fail with `Compacted`.
    Compact {
        rev: Revision,
    },
    /// Apply `cmd` at wall-clock time `at_ms` (ms since the Unix epoch, read by the proposer).
    /// The store clock never goes backwards: a stamp older than the clock is clamped to it.
    /// [`Command::decode`] rejects a nested `Stamped`.
    Stamped {
        at_ms: u64,
        cmd: Box<Command>,
    },
    /// Apply `cmd` on behalf of `actor`, for `reason`; recorded in the write's [`AuditRecord`].
    /// [`Command::decode`] accepts it only outermost: around a `Stamped` or a plain command.
    Audited {
        actor: String,
        reason: Option<String>,
        cmd: Box<Command>,
    },
    /// Record an authorization denial by `actor` as a dedicated audit record
    /// (fleetr#139): a new revision that changes no key, so the denial replicates
    /// and survives compaction through the same audit path as writes. Wrap in
    /// [`Command::Stamped`] for the denial time. The proposer coalesces and caps
    /// these; the store records exactly what it is given.
    Denial {
        actor: String,
        denial: DenialAudit,
    },
}

/// One compare-and-swap inside a [`Command::Txn`]; same meaning as [`Command::Cas`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TxnOp {
    pub key: Key,
    pub expected_mod_rev: Revision,
    pub value: Option<Value>,
}

/// Who wrote a revision and why.
type By = (String, Option<String>);

impl Command {
    /// Binary encoding used as a Raft entry payload.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer::default();
        match self {
            Command::Put { key, value } => {
                w.u8(0);
                w.bytes(key);
                w.bytes(value);
            }
            Command::Delete { key } => {
                w.u8(1);
                w.bytes(key);
            }
            Command::Cas {
                key,
                expected_mod_rev,
                value,
            } => {
                w.u8(2);
                w.bytes(key);
                w.u64(*expected_mod_rev);
                w.opt_bytes(value.as_deref());
            }
            Command::Compact { rev } => {
                w.u8(3);
                w.u64(*rev);
            }
            Command::Txn { ops } => {
                w.u8(6);
                w.u64(ops.len() as u64);
                for op in ops {
                    w.bytes(&op.key);
                    w.u64(op.expected_mod_rev);
                    w.opt_bytes(op.value.as_deref());
                }
            }
            Command::Stamped { at_ms, cmd } => {
                w.u8(4);
                w.u64(*at_ms);
                w.0.extend_from_slice(&cmd.encode());
            }
            Command::Audited { actor, reason, cmd } => {
                w.u8(5);
                w.bytes(actor.as_bytes());
                w.opt_bytes(reason.as_ref().map(|s| s.as_bytes()));
                w.0.extend_from_slice(&cmd.encode());
            }
            Command::Denial { actor, denial } => {
                w.u8(7);
                w.bytes(actor.as_bytes());
                denial.write(&mut w);
            }
        }
        w.0
    }

    /// Inverse of [`Command::encode`]; `None` on malformed input.
    pub fn decode(b: &[u8]) -> Option<Command> {
        let mut r = Reader(b);
        let cmd = if r.0.first() == Some(&5) {
            r.u8()?;
            Command::Audited {
                actor: String::from_utf8(r.bytes()?).ok()?,
                reason: match r.opt_bytes()? {
                    None => None,
                    Some(b) => Some(String::from_utf8(b).ok()?),
                },
                cmd: Box::new(Self::decode_stamped(&mut r)?),
            }
        } else {
            Self::decode_stamped(&mut r)?
        };
        r.end()?;
        Some(cmd)
    }

    /// A `Stamped` around a plain command, or a plain command.
    fn decode_stamped(r: &mut Reader) -> Option<Command> {
        if r.0.first() != Some(&4) {
            return Self::decode_plain(r);
        }
        r.u8()?;
        Some(Command::Stamped {
            at_ms: r.u64()?,
            cmd: Box::new(Self::decode_plain(r)?),
        })
    }

    /// Any command except the wrappers, so untrusted input cannot nest deeply.
    fn decode_plain(r: &mut Reader) -> Option<Command> {
        let cmd = match r.u8()? {
            0 => Command::Put {
                key: r.bytes()?,
                value: r.bytes()?,
            },
            1 => Command::Delete { key: r.bytes()? },
            2 => Command::Cas {
                key: r.bytes()?,
                expected_mod_rev: r.u64()?,
                value: r.opt_bytes()?,
            },
            3 => Command::Compact { rev: r.u64()? },
            6 => {
                let mut ops: Vec<TxnOp> = Vec::new();
                for _ in 0..r.u64()? {
                    ops.push(TxnOp {
                        key: r.bytes()?,
                        expected_mod_rev: r.u64()?,
                        value: r.opt_bytes()?,
                    });
                }
                if duplicate_key(&ops).is_some() {
                    return None;
                }
                Command::Txn { ops }
            }
            7 => Command::Denial {
                actor: String::from_utf8(r.bytes()?).ok()?,
                denial: DenialAudit::read(r)?,
            },
            _ => return None,
        };
        Some(cmd)
    }
}

/// The first key (in sorted order, so every replica reports the same one) that
/// appears in more than one op, if any.
fn duplicate_key(ops: &[TxnOp]) -> Option<Key> {
    let mut keys: Vec<&Key> = ops.iter().map(|o| &o.key).collect();
    keys.sort();
    keys.windows(2).find(|w| w[0] == w[1]).map(|w| w[0].clone())
}

/// How much history to keep readable. Hosts turn it into a compaction with
/// [`Store::retention_target`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retention {
    /// Keep the current revision and the `n` revisions before it readable.
    Revisions(u64),
    /// Keep every state of the last `ms` milliseconds readable, including the state that
    /// was current exactly `ms` ago.
    Duration { ms: u64 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyValue {
    pub key: Key,
    pub value: Value,
    /// Revision of the write that produced this value.
    pub mod_rev: Revision,
    /// Revision of the write that created this key's current incarnation: a put on an absent
    /// or deleted key starts one, later puts keep it. Always `<= mod_rev`.
    pub create_rev: Revision,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The requested revision was compacted away; `compacted` is the oldest readable revision.
    Compacted { compacted: Revision },
    /// The requested revision does not exist yet.
    FutureRevision { current: Revision },
    /// CAS precondition failed; `actual` is the key's current mod revision (0 if absent).
    CasConflict { actual: Revision },
    /// A [`Command::Txn`] named the same key in more than one op; nothing was written.
    /// `key` is the first duplicated key in sorted order. Not retryable as-is: the
    /// caller must merge the duplicate ops into one.
    DuplicateKey { key: Key },
}

/// One stored version of a key. `create_rev` lives next to the value so that compaction,
/// which drops older versions (and tombstones), cannot lose the create revision of a live key.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Version {
    /// `None` = tombstone.
    value: Option<Value>,
    /// Revision of the first put of this incarnation (unused for a tombstone).
    create_rev: Revision,
}

/// The revision a compaction command (possibly stamped/audited) would compact to.
pub(crate) fn compaction_rev(cmd: &Command) -> Option<Revision> {
    match cmd {
        Command::Compact { rev } => Some(*rev),
        Command::Stamped { cmd, .. } | Command::Audited { cmd, .. } => compaction_rev(cmd),
        _ => None,
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Store {
    /// `None` value = tombstone.
    data: BTreeMap<(Key, Revision), Version>,
    /// Distinct keys with at least one retained version in `data`, so
    /// [`Store::range`] visits each key in the range once and seeks its
    /// version instead of scanning every retained version. Derived state:
    /// kept in sync by `record` and `compact`, rebuilt by
    /// [`Store::from_bytes`], and not part of the snapshot wire format.
    keys: BTreeSet<Key>,
    current: Revision,
    compacted: Revision,
    /// Store clock: the latest (clamped) stamp applied, in ms. 0 until the first stamp.
    now_ms: u64,
    /// Write time -> newest revision written at that time. Times are monotonic in
    /// revision, so the newest revision at or before `t` is `range(..=t).next_back()`.
    /// Entries for revisions below `compacted` are dropped.
    by_time: BTreeMap<u64, Revision>,
    /// Audit record of every write revision >= `compacted`; older ones live in the host's
    /// [`AuditSegment`].
    /// Keyed by `(revision, key)`: a [`Command::Txn`] writes several keys in one revision.
    audit: BTreeMap<(Revision, Key), AuditRecord>,
}

impl Store {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn current_revision(&self) -> Revision {
        self.current
    }

    pub fn compacted_revision(&self) -> Revision {
        self.compacted
    }

    /// The store clock in ms: the latest stamp applied (see [`Command::Stamped`]).
    pub fn now_ms(&self) -> u64 {
        self.now_ms
    }

    /// Apply one command. Writes return the new revision. A delete of an absent key and a
    /// compaction change no key and return the current revision unchanged.
    pub fn apply(&mut self, cmd: Command) -> Result<Revision, Error> {
        self.apply_by(cmd, &By::default())
    }

    fn apply_by(&mut self, cmd: Command, by: &By) -> Result<Revision, Error> {
        match cmd {
            Command::Audited { actor, reason, cmd } => self.apply_by(*cmd, &(actor, reason)),
            Command::Stamped { at_ms, cmd } => {
                self.now_ms = self.now_ms.max(at_ms);
                self.apply_by(*cmd, by)
            }
            Command::Put { key, value } => Ok(self.write(key, Some(value), by)),
            Command::Delete { key } => {
                if self.latest(&key, self.current).is_none() {
                    return Ok(self.current);
                }
                Ok(self.write(key, None, by))
            }
            Command::Cas {
                key,
                expected_mod_rev,
                value,
            } => {
                let actual = self.latest(&key, self.current).map_or(0, |(rev, _, _)| rev);
                if actual != expected_mod_rev {
                    return Err(Error::CasConflict { actual });
                }
                // Deleting an absent key with expected 0 is a no-op, like Delete.
                if actual == 0 && value.is_none() {
                    return Ok(self.current);
                }
                Ok(self.write(key, value, by))
            }
            Command::Txn { ops } => {
                if let Some(key) = duplicate_key(&ops) {
                    return Err(Error::DuplicateKey { key });
                }
                for op in &ops {
                    let actual = self.latest(&op.key, self.current).map_or(0, |(r, _, _)| r);
                    if actual != op.expected_mod_rev {
                        return Err(Error::CasConflict { actual });
                    }
                }
                // Like Cas: deleting an absent key is a no-op and writes no record.
                let changes: Vec<(Key, Option<Value>)> = ops
                    .into_iter()
                    .filter(|op| !(op.expected_mod_rev == 0 && op.value.is_none()))
                    .map(|op| (op.key, op.value))
                    .collect();
                if changes.is_empty() {
                    return Ok(self.current);
                }
                self.current += 1;
                for (key, value) in changes {
                    self.record(key, value, by);
                }
                self.by_time.insert(self.now_ms, self.current);
                Ok(self.current)
            }
            Command::Compact { rev } => {
                self.compact(rev)?;
                Ok(self.current)
            }
            Command::Denial { actor, denial } => {
                self.current += 1;
                let key = match (&denial.kind, &denial.name) {
                    (Some(kind), Some(name)) => format!("{kind}/{name}").into_bytes(),
                    (Some(kind), None) => kind.clone().into_bytes(),
                    _ => Vec::new(),
                };
                let rec = AuditRecord {
                    revision: self.current,
                    key: key.clone(),
                    op: AuditOp::Denied,
                    actor,
                    reason: None,
                    time_ms: self.now_ms,
                    denial: Some(denial),
                };
                self.audit.insert((self.current, key), rec);
                self.by_time.insert(self.now_ms, self.current);
                Ok(self.current)
            }
        }
    }

    /// Read `key` at `at` (latest when `None`). `Ok(None)` means absent at that revision.
    pub fn get(&self, key: &[u8], at: Option<Revision>) -> Result<Option<KeyValue>, Error> {
        let rev = self.check_rev(at)?;
        Ok(self
            .latest(key, rev)
            .map(|(mod_rev, create_rev, value)| KeyValue {
                key: key.to_vec(),
                value: value.clone(),
                mod_rev,
                create_rev,
            }))
    }

    /// The revision that was current at wall-clock time `at_ms`: the newest revision written
    /// at or before it (0 before the first write). `Error::Compacted` when that state was
    /// compacted away.
    pub fn revision_at_time(&self, at_ms: u64) -> Result<Revision, Error> {
        let rev = self
            .by_time
            .range(..=at_ms)
            .next_back()
            .map_or(0, |(_, &r)| r);
        self.check_rev(Some(rev))
    }

    /// Read `key` as it was at wall-clock time `at_ms`. Times after the store clock read
    /// the current state.
    pub fn get_at_time(&self, key: &[u8], at_ms: u64) -> Result<Option<KeyValue>, Error> {
        self.get(key, Some(self.revision_at_time(at_ms)?))
    }

    /// The revision to propose as `Command::Compact` so that only `policy`'s window stays
    /// readable, given the host's clock `now_ms`. `None` when nothing new would be dropped.
    pub fn retention_target(&self, policy: Retention, now_ms: u64) -> Option<Revision> {
        let target = match policy {
            Retention::Revisions(n) => self.current.saturating_sub(n),
            Retention::Duration { ms } => self
                .by_time
                .range(..=now_ms.saturating_sub(ms))
                .next_back()
                .map_or(0, |(_, &r)| r),
        };
        (target > self.compacted).then_some(target)
    }

    /// Audit records matching `q`, in revision order. `archived` is the host's
    /// [`AuditSegment`] content; its records of still-readable revisions are ignored in
    /// favour of the live ones, so archiving early or twice never duplicates a result.
    pub fn audit(&self, archived: &[AuditRecord], q: &AuditQuery) -> Vec<AuditRecord> {
        archived
            .iter()
            .filter(|r| r.revision < self.compacted)
            .chain(self.audit.values())
            .filter(|r| q.matches(r))
            .cloned()
            .collect()
    }

    /// The records a host must append to its [`AuditSegment`] before applying `cmd`:
    /// for a compaction, every live record the compaction would drop that the segment
    /// does not already hold. `last_archived` is the segment's newest revision and
    /// `archived_at_last` the keys it holds at that revision: a multi-key `Txn` writes
    /// several records at one revision, and a segment can end mid-revision (a torn
    /// append), so the newest revision alone does not say which of its records are
    /// already archived. Empty for any other command.
    pub fn audit_to_archive(
        &self,
        cmd: &Command,
        last_archived: Revision,
        archived_at_last: &BTreeSet<Key>,
    ) -> Vec<AuditRecord> {
        let Some(rev) = compaction_rev(cmd) else {
            return Vec::new();
        };
        self.audit
            .range((last_archived, Key::new())..(rev.max(last_archived), Key::new()))
            .filter(|(_, r)| r.revision != last_archived || !archived_at_last.contains(&r.key))
            .map(|(_, r)| r.clone())
            .collect()
    }

    /// All live keys in `[start, end)` at `at` (latest when `None`), in key order.
    /// An empty `end` means "no upper bound".
    pub fn range(
        &self,
        start: &[u8],
        end: &[u8],
        at: Option<Revision>,
    ) -> Result<Vec<KeyValue>, Error> {
        let rev = self.check_rev(at)?;
        let mut out: Vec<KeyValue> = Vec::new();
        for key in self.keys.range(start.to_vec()..) {
            if !end.is_empty() && key.as_slice() >= end {
                break;
            }
            if let Some((mod_rev, create_rev, value)) = self.latest(key, rev) {
                out.push(KeyValue {
                    key: key.clone(),
                    value: value.clone(),
                    mod_rev,
                    create_rev,
                });
            }
        }
        Ok(out)
    }

    /// Full state image, used as the Raft snapshot payload.
    ///
    /// Layout: a 5-byte header, then the payload. The header is the magic
    /// `FLST` (4 bytes) followed by one format-version byte (currently 1);
    /// the payload after it is the pre-header encoding unchanged: `current`,
    /// `compacted`, `now_ms`, the time index, every key version (with its
    /// `create_rev`), and the live audit records, all big-endian via
    /// [`Writer`]. Bump the version byte on any payload layout change so an
    /// old reader rejects a new image instead of mis-decoding it.
    ///
    /// Images written before the header existed are rejected, not decoded:
    /// no released images exist, so there is nothing to stay compatible
    /// with, and guessing would reintroduce the ambiguity the header removes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.0.extend_from_slice(IMAGE_MAGIC);
        w.u8(IMAGE_VERSION);
        w.u64(self.current);
        w.u64(self.compacted);
        w.u64(self.now_ms);
        w.u64(self.by_time.len() as u64);
        for (t, r) in &self.by_time {
            w.u64(*t);
            w.u64(*r);
        }
        w.u64(self.data.len() as u64);
        for ((k, r), v) in &self.data {
            w.bytes(k);
            w.u64(*r);
            w.opt_bytes(v.value.as_deref());
            w.u64(v.create_rev);
        }
        w.u64(self.audit.len() as u64);
        self.audit.values().for_each(|r| r.write(&mut w));
        w.0
    }

    /// Inverse of [`Store::to_bytes`]; `None` on malformed input, including
    /// a truncated header, a wrong magic, or an unknown format version.
    pub fn from_bytes(b: &[u8]) -> Option<Store> {
        let header = IMAGE_MAGIC.len() + 1;
        if b.len() < header || &b[..IMAGE_MAGIC.len()] != IMAGE_MAGIC {
            return None;
        }
        if b[IMAGE_MAGIC.len()] != IMAGE_VERSION {
            return None;
        }
        let mut r = Reader(&b[header..]);
        let mut s = Store {
            current: r.u64()?,
            compacted: r.u64()?,
            now_ms: r.u64()?,
            by_time: BTreeMap::new(),
            data: BTreeMap::new(),
            keys: BTreeSet::new(),
            audit: BTreeMap::new(),
        };
        for _ in 0..r.u64()? {
            let t = r.u64()?;
            s.by_time.insert(t, r.u64()?);
        }
        for _ in 0..r.u64()? {
            let k = r.bytes()?;
            let rev = r.u64()?;
            let value = r.opt_bytes()?;
            let create_rev = r.u64()?;
            s.keys.insert(k.clone());
            s.data.insert((k, rev), Version { value, create_rev });
        }
        for _ in 0..r.u64()? {
            let rec = AuditRecord::read(&mut r)?;
            s.audit.insert((rec.revision, rec.key.clone()), rec);
        }
        r.end()?;
        Some(s)
    }

    fn write(&mut self, key: Key, value: Option<Value>, by: &By) -> Revision {
        self.current += 1;
        self.record(key, value, by);
        self.by_time.insert(self.now_ms, self.current);
        self.current
    }

    /// Store one key's version and audit record at the (already advanced) current revision.
    fn record(&mut self, key: Key, value: Option<Value>, by: &By) {
        let rec = AuditRecord {
            revision: self.current,
            key: key.clone(),
            op: if value.is_some() {
                AuditOp::Put
            } else {
                AuditOp::Delete
            },
            actor: by.0.clone(),
            reason: by.1.clone(),
            time_ms: self.now_ms,
            denial: None,
        };
        self.audit.insert((self.current, rec.key.clone()), rec);
        let create_rev = match &value {
            // A put continues the live incarnation, or starts a new one.
            Some(_) => self
                .latest(&key, self.current)
                .map_or(self.current, |(_, create_rev, _)| create_rev),
            None => 0,
        };
        self.keys.insert(key.clone());
        self.data
            .insert((key, self.current), Version { value, create_rev });
    }

    /// Latest live version of `key` at or below `rev`: (mod_rev, create_rev, value).
    fn latest(&self, key: &[u8], rev: Revision) -> Option<(Revision, Revision, &Value)> {
        let (&(_, r), v) = self
            .data
            .range((key.to_vec(), 0)..=(key.to_vec(), rev))
            .next_back()?;
        v.value.as_ref().map(|val| (r, v.create_rev, val))
    }

    fn check_rev(&self, at: Option<Revision>) -> Result<Revision, Error> {
        let rev = at.unwrap_or(self.current);
        if rev > self.current {
            return Err(Error::FutureRevision {
                current: self.current,
            });
        }
        if rev < self.compacted {
            return Err(Error::Compacted {
                compacted: self.compacted,
            });
        }
        Ok(rev)
    }

    /// Keep, per key, only versions needed to answer reads at revisions >= `rev`.
    fn compact(&mut self, rev: Revision) -> Result<(), Error> {
        if rev > self.current {
            return Err(Error::FutureRevision {
                current: self.current,
            });
        }
        if rev <= self.compacted {
            return Err(Error::Compacted {
                compacted: self.compacted,
            });
        }
        let mut drop = Vec::new();
        // Newest version <= rev seen so far for the current key: (key, rev, is_tombstone).
        let mut newest: Option<(&Key, Revision, bool)> = None;
        for ((k, r), v) in self.data.iter().filter(|((_, r), _)| *r <= rev) {
            match newest {
                // An older version of the same key is shadowed by this one.
                Some((nk, nr, _)) if nk == k => drop.push((nk.clone(), nr)),
                // Key changed: a tombstone as newest version is invisible at every rev >= `rev`.
                Some((nk, nr, true)) => drop.push((nk.clone(), nr)),
                _ => {}
            }
            newest = Some((k, *r, v.value.is_none()));
        }
        if let Some((nk, nr, true)) = newest {
            drop.push((nk.clone(), nr));
        }
        let dropped_keys: BTreeSet<Key> = drop.iter().map(|(k, _)| k.clone()).collect();
        for k in drop {
            self.data.remove(&k);
        }
        // A key whose last retained version was dropped leaves the index;
        // one recreated after `rev` still has versions and stays.
        for k in dropped_keys {
            if self
                .data
                .range((k.clone(), 0)..=(k.clone(), Revision::MAX))
                .next()
                .is_none()
            {
                self.keys.remove(&k);
            }
        }
        self.by_time.retain(|_, r| *r >= rev);
        self.audit = self.audit.split_off(&(rev, Key::new()));
        self.compacted = rev;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(s: &mut Store, k: &str, v: &str) -> Revision {
        s.apply(Command::Put {
            key: k.into(),
            value: v.into(),
        })
        .unwrap()
    }

    fn val(s: &Store, k: &str, at: Option<Revision>) -> Option<String> {
        s.get(k.as_bytes(), at)
            .unwrap()
            .map(|kv| String::from_utf8(kv.value).unwrap())
    }

    #[test]
    fn put_get_and_time_travel() {
        let mut s = Store::new();
        assert_eq!(put(&mut s, "a", "1"), 1);
        assert_eq!(put(&mut s, "a", "2"), 2);
        assert_eq!(val(&s, "a", None).as_deref(), Some("2"));
        assert_eq!(val(&s, "a", Some(1)).as_deref(), Some("1"));
        assert_eq!(val(&s, "a", Some(0)), None);
        assert_eq!(s.get(b"a", None).unwrap().unwrap().mod_rev, 2);
        assert_eq!(
            s.get(b"a", Some(3)),
            Err(Error::FutureRevision { current: 2 })
        );
    }

    #[test]
    fn delete_creates_tombstone_and_absent_delete_is_noop() {
        let mut s = Store::new();
        put(&mut s, "a", "1");
        assert_eq!(s.apply(Command::Delete { key: "a".into() }), Ok(2));
        assert_eq!(val(&s, "a", None), None);
        assert_eq!(val(&s, "a", Some(1)).as_deref(), Some("1"));
        assert_eq!(s.apply(Command::Delete { key: "a".into() }), Ok(2));
        assert_eq!(s.apply(Command::Delete { key: "z".into() }), Ok(2));
    }

    #[test]
    fn range_scan_respects_bounds_revision_and_tombstones() {
        let mut s = Store::new();
        put(&mut s, "a", "1"); // 1
        put(&mut s, "b", "1"); // 2
        put(&mut s, "c", "1"); // 3
        put(&mut s, "b", "2"); // 4
        s.apply(Command::Delete { key: "a".into() }).unwrap(); // 5
        let keys = |v: Vec<KeyValue>| {
            v.into_iter()
                .map(|kv| (String::from_utf8(kv.key).unwrap(), kv.mod_rev))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            keys(s.range(b"a", b"", None).unwrap()),
            vec![("b".into(), 4), ("c".into(), 3)]
        );
        assert_eq!(
            keys(s.range(b"a", b"c", Some(3)).unwrap()),
            vec![("a".into(), 1), ("b".into(), 2)]
        );
    }

    /// The pre-index `range`: scan every retained version and keep the newest
    /// live one per key. The indexed implementation must agree with it.
    fn range_brute_force(s: &Store, start: &[u8], end: &[u8], rev: Revision) -> Vec<KeyValue> {
        let mut out: Vec<KeyValue> = Vec::new();
        let mut last: Option<(&Key, Revision, &Version)> = None;
        let flush = |out: &mut Vec<KeyValue>, last: Option<(&Key, Revision, &Version)>| {
            if let Some((
                k,
                r,
                Version {
                    value: Some(v),
                    create_rev,
                },
            )) = last
            {
                out.push(KeyValue {
                    key: k.clone(),
                    value: v.clone(),
                    mod_rev: r,
                    create_rev: *create_rev,
                });
            }
        };
        for ((k, r), v) in s.data.range((start.to_vec(), 0)..) {
            if !end.is_empty() && k.as_slice() >= end {
                break;
            }
            if *r > rev {
                continue;
            }
            if last.is_some_and(|(lk, _, _)| lk != k) {
                flush(&mut out, last.take());
            }
            last = Some((k, *r, v));
        }
        flush(&mut out, last);
        out
    }

    #[test]
    fn range_matches_brute_force_over_random_history() {
        let keys: [&[u8]; 7] = [b"a", b"a/1", b"a/2", b"b", b"c", b"d", b"e"];
        let bounds: [(&[u8], &[u8]); 5] = [
            (b"", b""),
            (b"a", b"b"),
            (b"a/", b"a0"),
            (b"b", b""),
            (b"d", b"b"),
        ];
        for seed in 1..=50u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut s = Store::new();
            for step in 0..200 {
                let key = keys[rng.next(keys.len() as u64) as usize].to_vec();
                let cmd = match rng.next(10) {
                    0..=5 => Command::Put {
                        key,
                        value: vec![rng.next(256) as u8],
                    },
                    6..=8 => Command::Delete { key },
                    _ => Command::Compact {
                        rev: rng.next(s.current_revision() + 1),
                    },
                };
                let _ = s.apply(cmd);
                if step % 17 != 0 {
                    continue;
                }
                // The index is exactly the distinct keys retained in `data`;
                // any drift between the two fails here.
                let distinct: BTreeSet<Key> = s.data.keys().map(|(k, _)| k.clone()).collect();
                assert_eq!(s.keys, distinct, "seed {seed} step {step} index drift");
                // Snapshot load rebuilds the same index.
                let back = Store::from_bytes(&s.to_bytes()).unwrap();
                assert_eq!(back, s, "seed {seed} step {step} snapshot");
                for rev in s.compacted_revision()..=s.current_revision() {
                    for (start, end) in bounds {
                        assert_eq!(
                            s.range(start, end, Some(rev)).unwrap(),
                            range_brute_force(&s, start, end, rev),
                            "seed {seed} step {step} rev {rev} bounds {start:?}..{end:?}"
                        );
                    }
                }
                assert_eq!(
                    s.range(b"", b"", None).unwrap(),
                    range_brute_force(&s, b"", b"", s.current_revision()),
                    "seed {seed} step {step} latest"
                );
            }
        }
    }

    #[test]
    fn range_does_not_resurrect_tombstoned_or_compacted_away_keys() {
        let mut s = Store::new();
        put(&mut s, "a", "1"); // 1
        put(&mut s, "b", "1"); // 2
        s.apply(Command::Delete { key: "a".into() }).unwrap(); // 3, tombstone
                                                               // Tombstoned but retained: still indexed, never emitted.
        assert!(s.keys.contains(b"a".as_slice()));
        assert_eq!(
            s.range(b"", b"", None)
                .unwrap()
                .iter()
                .map(|kv| kv.key.clone())
                .collect::<Vec<_>>(),
            [b"b".to_vec()]
        );
        // Compaction drops every version of "a": it leaves the index and
        // does not reappear, including after a snapshot round-trip.
        s.apply(Command::Compact { rev: 3 }).unwrap();
        assert!(!s.keys.contains(b"a".as_slice()));
        assert_eq!(s.range(b"a", b"b", None).unwrap(), []);
        let back = Store::from_bytes(&s.to_bytes()).unwrap();
        assert_eq!(
            back.range(b"", b"", None).unwrap(),
            s.range(b"", b"", None).unwrap()
        );
        // Recreating it after compaction indexes it again with the new create_rev.
        put(&mut s, "a", "2"); // 4
        let got = s.range(b"a", b"b", None).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!((got[0].mod_rev, got[0].create_rev), (4, 4));
    }

    #[test]
    fn cas_on_mod_revision() {
        let mut s = Store::new();
        let create = |exp, v: Option<&str>| Command::Cas {
            key: "k".into(),
            expected_mod_rev: exp,
            value: v.map(Into::into),
        };
        assert_eq!(s.apply(create(0, Some("x"))), Ok(1));
        assert_eq!(
            s.apply(create(0, Some("y"))),
            Err(Error::CasConflict { actual: 1 })
        );
        assert_eq!(s.apply(create(1, Some("y"))), Ok(2));
        assert_eq!(
            s.apply(create(1, None)),
            Err(Error::CasConflict { actual: 2 })
        );
        assert_eq!(s.apply(create(2, None)), Ok(3));
        assert_eq!(val(&s, "k", None), None);
        // Failed CAS does not create a revision.
        assert_eq!(s.current_revision(), 3);
    }

    #[test]
    fn compaction_keeps_reads_at_or_after_and_rejects_older() {
        let mut s = Store::new();
        put(&mut s, "a", "1"); // 1
        put(&mut s, "a", "2"); // 2
        put(&mut s, "b", "1"); // 3
        s.apply(Command::Delete { key: "b".into() }).unwrap(); // 4
        put(&mut s, "a", "3"); // 5
        s.apply(Command::Compact { rev: 4 }).unwrap();
        assert_eq!(s.get(b"a", Some(3)), Err(Error::Compacted { compacted: 4 }));
        assert_eq!(val(&s, "a", Some(4)).as_deref(), Some("2"));
        assert_eq!(val(&s, "b", Some(4)), None);
        assert_eq!(val(&s, "a", None).as_deref(), Some("3"));
        // Only a@2, a@5 remain: a@1 shadowed, b@3 shadowed, tombstone b@4 dropped.
        assert_eq!(s.data.len(), 2);
        assert_eq!(
            s.apply(Command::Compact { rev: 4 }),
            Err(Error::Compacted { compacted: 4 })
        );
        assert_eq!(
            s.apply(Command::Compact { rev: 9 }),
            Err(Error::FutureRevision { current: 5 })
        );
    }

    fn stamped(at_ms: u64, cmd: Command) -> Command {
        Command::Stamped {
            at_ms,
            cmd: Box::new(cmd),
        }
    }

    fn put_at(s: &mut Store, at_ms: u64, k: &str, v: &str) -> Revision {
        s.apply(stamped(
            at_ms,
            Command::Put {
                key: k.into(),
                value: v.into(),
            },
        ))
        .unwrap()
    }

    #[test]
    fn time_travel_by_timestamp_boundaries() {
        let mut s = Store::new();
        assert_eq!(s.revision_at_time(0), Ok(0));
        assert_eq!(put_at(&mut s, 100, "a", "1"), 1);
        assert_eq!(put_at(&mut s, 100, "a", "2"), 2);
        assert_eq!(put_at(&mut s, 200, "a", "3"), 3);
        // A stamp behind the clock is clamped: rev 4 is recorded at 200, not 150.
        assert_eq!(put_at(&mut s, 150, "b", "1"), 4);
        assert_eq!(s.now_ms(), 200);
        // A failed or no-op stamped command still advances the clock but adds no revision.
        assert_eq!(
            s.apply(stamped(300, Command::Delete { key: "z".into() })),
            Ok(4)
        );
        assert_eq!(s.now_ms(), 300);
        for (t, rev) in [(0, 0), (99, 0), (100, 2), (149, 2), (199, 2), (200, 4)] {
            assert_eq!(s.revision_at_time(t), Ok(rev), "at {t}");
        }
        assert_eq!(s.revision_at_time(u64::MAX), Ok(4));
        let at = |t| {
            s.get_at_time(b"a", t)
                .unwrap()
                .map(|kv| String::from_utf8(kv.value).unwrap())
        };
        assert_eq!(at(99), None);
        assert_eq!(at(100).as_deref(), Some("2"));
        assert_eq!(at(199).as_deref(), Some("2"));
        assert_eq!(at(200).as_deref(), Some("3"));
        assert_eq!(s.get_at_time(b"b", 199), Ok(None));
    }

    #[test]
    fn retention_drives_compaction_and_time_reads_outside_fail() {
        let mut s = Store::new();
        for (i, t) in [10, 20, 30, 40, 50].into_iter().enumerate() {
            put_at(&mut s, t, "a", &i.to_string()); // revs 1..=5
        }
        assert_eq!(s.retention_target(Retention::Revisions(2), 0), Some(3));
        assert_eq!(s.retention_target(Retention::Revisions(5), 0), None);
        assert_eq!(s.retention_target(Retention::Revisions(9), 0), None);
        // Keep the last 25 ms at now=55: the state at t=30 (rev 3) must stay readable.
        assert_eq!(
            s.retention_target(Retention::Duration { ms: 25 }, 55),
            Some(3)
        );
        assert_eq!(s.retention_target(Retention::Duration { ms: 50 }, 55), None);
        // A host clock behind the window start (no underflow) keeps everything.
        assert_eq!(s.retention_target(Retention::Duration { ms: 99 }, 5), None);
        s.apply(Command::Compact { rev: 3 }).unwrap();
        assert_eq!(s.retention_target(Retention::Revisions(2), 0), None);
        assert_eq!(s.retention_target(Retention::Duration { ms: 25 }, 55), None);
        // Inside the window: readable, including the boundary.
        assert_eq!(s.revision_at_time(30), Ok(3));
        assert_eq!(s.get_at_time(b"a", 39).unwrap().unwrap().value, b"2");
        // Outside: an explicit error naming the oldest readable revision.
        for t in [0, 10, 29] {
            assert_eq!(
                s.get_at_time(b"a", t),
                Err(Error::Compacted { compacted: 3 }),
                "at {t}"
            );
        }
        // Index entries below the compaction point are gone, the rest remain.
        assert_eq!(s.by_time.keys().copied().collect::<Vec<_>>(), [30, 40, 50]);
    }

    fn audited(actor: &str, reason: Option<&str>, cmd: Command) -> Command {
        Command::Audited {
            actor: actor.into(),
            reason: reason.map(Into::into),
            cmd: Box::new(cmd),
        }
    }

    #[test]
    fn audit_records_who_why_when_and_what_and_survives_compaction() {
        let mut s = Store::new();
        let p = |k: &str| Command::Put {
            key: k.into(),
            value: b"v".to_vec(),
        };
        s.apply(audited("alice", Some("deploy"), stamped(100, p("a"))))
            .unwrap(); // 1
        s.apply(p("b")).unwrap(); // 2, unattributed
        s.apply(audited("bob", None, Command::Delete { key: "a".into() }))
            .unwrap(); // 3
                       // Failed and no-op writes leave no record.
        let conflict = Command::Cas {
            key: "a".into(),
            expected_mod_rev: 9,
            value: None,
        };
        assert!(s.apply(audited("eve", None, conflict)).is_err());
        s.apply(audited("eve", None, Command::Delete { key: "z".into() }))
            .unwrap();
        let all = s.audit(&[], &AuditQuery::default());
        let rec = |revision, key: &str, op, actor: &str, reason: Option<&str>| AuditRecord {
            revision,
            key: key.into(),
            op,
            actor: actor.into(),
            reason: reason.map(Into::into),
            time_ms: 100,
            denial: None,
        };
        assert_eq!(
            all,
            [
                rec(1, "a", AuditOp::Put, "alice", Some("deploy")),
                rec(2, "b", AuditOp::Put, "", None),
                rec(3, "a", AuditOp::Delete, "bob", None),
            ]
        );
        let by_bob = AuditQuery {
            actor: Some("bob".into()),
            ..AuditQuery::default()
        };
        // Compaction to 3 drops revisions 1 and 2; archiving them first keeps the answers.
        let compact = audited("ops", None, Command::Compact { rev: 3 });
        let archive = s.audit_to_archive(&compact, 0, &Default::default());
        assert_eq!(archive, all[..2]);
        assert!(s
            .audit_to_archive(&p("x"), 0, &Default::default())
            .is_empty());
        // Re-archiving against a segment that already holds revision 2's record
        // adds nothing; one ending at revision 2 without it (mid-revision) still
        // gets it: the last revision alone does not prove the record is held.
        assert!(s
            .audit_to_archive(
                &Command::Compact { rev: 3 },
                2,
                &BTreeSet::from([b"b".to_vec()])
            )
            .is_empty());
        assert_eq!(
            s.audit_to_archive(&Command::Compact { rev: 3 }, 2, &Default::default()),
            all[1..2]
        );
        s.apply(compact).unwrap();
        assert_eq!(s.audit(&archive, &AuditQuery::default()), all);
        assert_eq!(s.audit(&archive, &by_bob), all[2..]);
        // Without the archive, compacted records are gone; live ones stay.
        assert_eq!(s.audit(&[], &AuditQuery::default()), all[2..]);
        // A duplicate archive of a live record is ignored; a re-archive adds nothing.
        assert_eq!(s.audit(&all, &AuditQuery::default()), all);
        // Live records travel with the snapshot.
        let back = Store::from_bytes(&s.to_bytes()).unwrap();
        assert_eq!(back.audit(&archive, &AuditQuery::default()), all);
    }

    #[test]
    fn command_and_store_encoding_round_trip() {
        let cmds = [
            Command::Put {
                key: b"k".to_vec(),
                value: b"v".to_vec(),
            },
            Command::Delete { key: Vec::new() },
            Command::Cas {
                key: b"k".to_vec(),
                expected_mod_rev: 7,
                value: None,
            },
            Command::Cas {
                key: b"k".to_vec(),
                expected_mod_rev: 0,
                value: Some(Vec::new()),
            },
            Command::Compact { rev: 3 },
            audited(
                "alice",
                Some("why"),
                stamped(5, Command::Delete { key: Vec::new() }),
            ),
            audited("", None, Command::Compact { rev: 1 }),
            stamped(
                1 << 40,
                Command::Put {
                    key: b"t".to_vec(),
                    value: b"v".to_vec(),
                },
            ),
        ];
        let mut s = Store::new();
        for c in &cmds {
            let b = c.encode();
            assert_eq!(Command::decode(&b).as_ref(), Some(c));
            assert_eq!(Command::decode(&b[..b.len() - 1]), None, "truncated");
            let mut long = b.clone();
            long.push(0);
            assert_eq!(Command::decode(&long), None, "trailing bytes");
            let _ = s.apply(c.clone());
        }
        put(&mut s, "a", "1");
        s.apply(Command::Delete { key: "a".into() }).unwrap();
        let img = s.to_bytes();
        assert_eq!(Store::from_bytes(&img), Some(s.clone()));
        assert_eq!(Store::from_bytes(&img[..img.len() - 1]), None);
        assert_eq!(Command::decode(&[9]), None);
        // The clock and time index travel with the snapshot.
        assert_eq!(s.now_ms(), 1 << 40);
        let back = Store::from_bytes(&img).unwrap();
        assert_eq!(back.revision_at_time(1 << 40), s.revision_at_time(1 << 40));
        // Nested stamps are rejected on decode.
        let del = || Command::Delete { key: Vec::new() };
        let nested = stamped(1, stamped(2, del()));
        assert_eq!(Command::decode(&nested.encode()), None);
        // Audited only outermost, at most once.
        for bad in [
            stamped(1, audited("a", None, del())),
            audited("a", None, audited("b", None, del())),
        ] {
            assert_eq!(Command::decode(&bad.encode()), None, "{bad:?}");
        }
        // Actor and reason must be UTF-8.
        let mut b = audited("a", None, del()).encode();
        b[9] = 0xFF;
        assert_eq!(Command::decode(&b), None);
    }

    #[test]
    fn image_version_header_rejects_unknown_and_pre_version_images() {
        // Build state covering current/compacted/now_ms, a version with a
        // create_rev older than its mod_rev, a tombstone, and audit records.
        let mut s = Store::new();
        s.apply(audited(
            "alice",
            Some("seed"),
            stamped(
                1_000,
                Command::Put {
                    key: b"a".to_vec(),
                    value: b"1".to_vec(),
                },
            ),
        ))
        .unwrap();
        put(&mut s, "a", "2"); // mod_rev 2, create_rev stays 1
        put(&mut s, "b", "x");
        s.apply(Command::Delete { key: "b".into() }).unwrap(); // tombstone
        s.apply(Command::Compact { rev: 2 }).unwrap();
        assert_eq!(s.compacted_revision(), 2);
        assert_eq!(s.now_ms(), 1_000);

        let img = s.to_bytes();
        // Header is exactly magic + version, payload after it unchanged.
        assert_eq!(&img[..IMAGE_MAGIC.len()], IMAGE_MAGIC);
        assert_eq!(img[IMAGE_MAGIC.len()], IMAGE_VERSION);
        // Round-trip preserves everything, including create_rev and audit.
        let back = Store::from_bytes(&img).unwrap();
        assert_eq!(back, s);
        assert_eq!(back.current_revision(), s.current_revision());
        assert_eq!(back.compacted_revision(), 2);
        assert_eq!(back.now_ms(), 1_000);
        assert_eq!(back.get(b"a", None).unwrap().unwrap().create_rev, 1);
        // Live audit records (revisions 2..=4; compaction dropped revision 1).
        assert_eq!(back.audit(&[], &AuditQuery::default()).len(), 3);

        // Unknown version: rejected, never partially decoded. This is the
        // assertion that fails on the old unversioned format, where byte 4
        // was payload and flipping it changed `current` instead.
        for v in [0u8, 2, 255] {
            let mut bad = img.clone();
            bad[IMAGE_MAGIC.len()] = v;
            assert_eq!(Store::from_bytes(&bad), None, "version {v}");
        }
        // Wrong magic is rejected too.
        let mut bad = img.clone();
        bad[0] ^= 0xFF;
        assert_eq!(Store::from_bytes(&bad), None, "magic");
        // Decision pinned: a pre-version image (the payload alone, exactly
        // what the old format wrote) does not decode.
        assert_eq!(
            Store::from_bytes(&img[IMAGE_MAGIC.len() + 1..]),
            None,
            "pre-version image"
        );
        // Every truncation, header included, returns None without panicking.
        for n in 0..img.len() {
            assert_eq!(Store::from_bytes(&img[..n]), None, "truncated to {n}");
        }
        // Trailing garbage after a valid image is still rejected.
        let mut long = img.clone();
        long.push(0);
        assert_eq!(Store::from_bytes(&long), None, "trailing byte");
    }

    /// xorshift64; tests only, keeps the crate dependency-free.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }
    }

    /// Naive model: a full key->(value, mod_rev, create_rev) snapshot per revision.
    #[test]
    fn randomized_against_naive_model() {
        type Snap = BTreeMap<Key, (Value, Revision, Revision)>;
        let seeds: u64 = std::env::var("FLEETR_STORE_SEEDS").map_or(200, |v| v.parse().unwrap());
        for seed in 1..=seeds {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut s = Store::new();
            let mut hist: Vec<Snap> = vec![Snap::new()];
            let mut compacted = 0;
            // times[r] = write time of revision r (model of the time index); clock = store clock.
            let mut times: Vec<u64> = vec![0];
            let mut clock = 0u64;
            // Full audit history (model) and the host's archive segment.
            let mut all_audit: Vec<AuditRecord> = Vec::new();
            let mut archive: Vec<AuditRecord> = Vec::new();
            for _ in 0..300 {
                let key = vec![b'a' + rng.next(6) as u8];
                let cur = hist.len() as u64 - 1;
                let snap = hist.last().unwrap().clone();
                let actual = snap.get(&key).map_or(0, |e| e.1);
                let cmd = match rng.next(10) {
                    0..=3 => Command::Put {
                        key: key.clone(),
                        value: vec![rng.next(256) as u8],
                    },
                    4..=5 => Command::Delete { key: key.clone() },
                    6..=8 => Command::Cas {
                        key: key.clone(),
                        expected_mod_rev: if rng.next(2) == 0 {
                            actual
                        } else {
                            rng.next(cur + 1)
                        },
                        value: (rng.next(3) != 0).then(|| vec![rng.next(256) as u8]),
                    },
                    _ => Command::Compact {
                        rev: rng.next(cur + 2),
                    },
                };
                // Model the expected outcome.
                let mut next = snap.clone();
                let expect = match &cmd {
                    Command::Put { value, .. } => {
                        let c = snap.get(&key).map_or(cur + 1, |e| e.2);
                        next.insert(key.clone(), (value.clone(), cur + 1, c));
                        Ok(cur + 1)
                    }
                    Command::Delete { .. } => {
                        if next.remove(&key).is_some() {
                            Ok(cur + 1)
                        } else {
                            Ok(cur)
                        }
                    }
                    Command::Cas {
                        expected_mod_rev,
                        value,
                        ..
                    } => {
                        if *expected_mod_rev != actual {
                            Err(Error::CasConflict { actual })
                        } else if let Some(v) = value {
                            let c = snap.get(&key).map_or(cur + 1, |e| e.2);
                            next.insert(key.clone(), (v.clone(), cur + 1, c));
                            Ok(cur + 1)
                        } else if next.remove(&key).is_some() {
                            Ok(cur + 1)
                        } else {
                            Ok(cur)
                        }
                    }
                    Command::Compact { rev } => {
                        if *rev > cur {
                            Err(Error::FutureRevision { current: cur })
                        } else if *rev <= compacted {
                            Err(Error::Compacted { compacted })
                        } else {
                            compacted = *rev;
                            Ok(cur)
                        }
                    }
                    Command::Stamped { .. } | Command::Audited { .. } => {
                        unreachable!("wrapped below")
                    }
                    Command::Txn { .. } => unreachable!("covered by the txn_* tests"),
                    Command::Denial { .. } => unreachable!("covered by the denial_* tests"),
                };
                // Half the commands are stamped; stamps sometimes go backwards (clamped).
                let cmd = if rng.next(2) == 0 {
                    let at_ms = (clock + rng.next(20)).saturating_sub(5);
                    clock = clock.max(at_ms);
                    stamped(at_ms, cmd)
                } else {
                    cmd
                };
                // Half are audited, by one of two actors, sometimes with a reason.
                let by: By = match rng.next(4) {
                    0 | 1 => Default::default(),
                    n => (["alice", "bob"][n as usize - 2].into(), None),
                };
                let reason = (rng.next(2) == 0).then(|| format!("r{}", rng.next(3)));
                let by = (by.0.clone(), reason.filter(|_| !by.0.is_empty()));
                let cmd = if by.0.is_empty() {
                    cmd
                } else {
                    audited(&by.0, by.1.as_deref(), cmd)
                };
                let last = archive.last().map_or(0, |r: &AuditRecord| r.revision);
                let held: BTreeSet<Key> = archive
                    .iter()
                    .filter(|r| r.revision == last)
                    .map(|r| r.key.clone())
                    .collect();
                archive.extend(s.audit_to_archive(&cmd, last, &held));
                assert_eq!(s.apply(cmd.clone()), expect, "seed {seed} cmd {cmd:?}");
                if expect == Ok(cur + 1) {
                    all_audit.push(AuditRecord {
                        revision: cur + 1,
                        key: key.clone(),
                        op: if next.contains_key(&key) {
                            AuditOp::Put
                        } else {
                            AuditOp::Delete
                        },
                        actor: by.0,
                        reason: by.1,
                        time_ms: clock,
                        denial: None,
                    });
                    hist.push(next);
                    times.push(clock);
                }
                // Compaction footprint: every revision > compacted wrote exactly one version, and
                // the newest version <= compacted survives only for keys live at `compacted`.
                let cur = hist.len() as u64 - 1;
                assert_eq!(
                    s.data.len() as u64,
                    cur - compacted + hist[compacted as usize].len() as u64,
                    "seed {seed} footprint after {cmd:?}"
                );
                // Audit answers as if nothing was ever compacted.
                let (r0, r1) = (rng.next(cur + 2), rng.next(cur + 2));
                let (t0, t1) = (rng.next(clock + 2), rng.next(clock + 2));
                let q = AuditQuery {
                    key_prefix: match rng.next(3) {
                        0 => vec![b'a' + rng.next(6) as u8],
                        _ => Vec::new(),
                    },
                    actor: match rng.next(4) {
                        0 => None,
                        n => Some(["", "alice", "bob"][n as usize - 1].into()),
                    },
                    revisions: r0.min(r1)..=r0.max(r1),
                    time_ms: t0.min(t1)..=t0.max(t1),
                };
                let want: Vec<_> = all_audit.iter().filter(|r| q.matches(r)).cloned().collect();
                assert_eq!(s.audit(&archive, &q), want, "seed {seed} audit {q:?}");
                let t = rng.next(clock + 3);
                let want = (1..times.len()).rev().find(|&r| times[r] <= t).unwrap_or(0) as u64;
                let want = if want < compacted {
                    Err(Error::Compacted { compacted })
                } else {
                    Ok(want)
                };
                assert_eq!(s.revision_at_time(t), want, "seed {seed} time {t}");
                // Check every readable and unreadable revision.
                let cur = hist.len() as u64 - 1;
                let at = rng.next(cur + 2);
                let k = vec![b'a' + rng.next(6) as u8];
                if at > cur {
                    assert_eq!(
                        s.get(&k, Some(at)),
                        Err(Error::FutureRevision { current: cur })
                    );
                } else if at < compacted {
                    assert_eq!(s.get(&k, Some(at)), Err(Error::Compacted { compacted }));
                    assert_eq!(
                        s.range(b"", b"", Some(at)),
                        Err(Error::Compacted { compacted })
                    );
                } else {
                    let m = &hist[at as usize];
                    let got = s
                        .get(&k, Some(at))
                        .unwrap()
                        .map(|kv| (kv.value, kv.mod_rev, kv.create_rev));
                    assert_eq!(got, m.get(&k).cloned(), "seed {seed} get at {at}");
                    // Bounds of length 0..=2 cover the empty key, prefixes and start >= end;
                    // an empty end means no upper bound.
                    let bound = |rng: &mut Rng| -> Key {
                        (0..rng.next(3)).map(|_| b'a' + rng.next(6) as u8).collect()
                    };
                    let start = bound(&mut rng);
                    let end = if rng.next(4) == 0 {
                        Vec::new()
                    } else {
                        bound(&mut rng)
                    };
                    let got: Snap = s
                        .range(&start, &end, Some(at))
                        .unwrap()
                        .into_iter()
                        .map(|kv| (kv.key, (kv.value, kv.mod_rev, kv.create_rev)))
                        .collect();
                    let want: Snap = m
                        .iter()
                        .filter(|(k, _)| **k >= start && (end.is_empty() || **k < end))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    assert_eq!(got, want, "seed {seed} range {start:?}..{end:?} at {at}");
                }
            }
        }
    }

    fn del(s: &mut Store, k: &str) -> Revision {
        s.apply(Command::Delete { key: k.into() }).unwrap()
    }

    fn create_rev(s: &Store, k: &str, at: Option<Revision>) -> Revision {
        s.get(k.as_bytes(), at).unwrap().unwrap().create_rev
    }

    #[test]
    fn create_rev_put_and_update_keep_it() {
        let mut s = Store::new();
        put(&mut s, "a", "1"); // rev 1
        put(&mut s, "b", "1"); // rev 2
        put(&mut s, "a", "2"); // rev 3
        s.apply(Command::Cas {
            key: b"a".to_vec(),
            expected_mod_rev: 3,
            value: Some(b"3".to_vec()),
        })
        .unwrap(); // rev 4
        let a = s.get(b"a", None).unwrap().unwrap();
        assert_eq!((a.create_rev, a.mod_rev), (1, 4));
        assert_eq!(create_rev(&s, "b", None), 2);
        let all = s.range(b"", b"", None).unwrap();
        assert_eq!(
            all.iter().map(|kv| kv.create_rev).collect::<Vec<_>>(),
            vec![1, 2]
        );
    }

    #[test]
    fn create_rev_delete_then_put_starts_a_new_incarnation() {
        let mut s = Store::new();
        put(&mut s, "a", "1"); // 1
        del(&mut s, "a"); // 2
        put(&mut s, "a", "2"); // 3
        put(&mut s, "a", "3"); // 4
        assert_eq!(create_rev(&s, "a", None), 3);
        // A Txn put on a deleted key and a CAS-delete + CAS-create also start a new one.
        s.apply(Command::Txn {
            ops: vec![op("a", 4, None), op("b", 0, Some("x"))],
        })
        .unwrap(); // 5
        s.apply(Command::Txn {
            ops: vec![op("a", 0, Some("y")), op("b", 5, Some("z"))],
        })
        .unwrap(); // 6
        assert_eq!(create_rev(&s, "a", None), 6);
        assert_eq!(create_rev(&s, "b", None), 5);
    }

    #[test]
    fn create_rev_history_reads_see_the_incarnation_of_that_revision() {
        let mut s = Store::new();
        put(&mut s, "a", "1"); // 1
        put(&mut s, "a", "2"); // 2
        del(&mut s, "a"); // 3
        put(&mut s, "a", "3"); // 4
        assert_eq!(create_rev(&s, "a", Some(1)), 1);
        assert_eq!(create_rev(&s, "a", Some(2)), 1);
        assert_eq!(s.get(b"a", Some(3)).unwrap(), None);
        assert_eq!(create_rev(&s, "a", Some(4)), 4);
        let at2 = s.range(b"", b"", Some(2)).unwrap();
        assert_eq!(at2[0].create_rev, 1);
    }

    #[test]
    fn create_rev_survives_snapshot_restore_and_compaction() {
        let mut s = Store::new();
        put(&mut s, "a", "1"); // 1: created here
        put(&mut s, "b", "1"); // 2
        for i in 0..5 {
            put(&mut s, "a", &i.to_string()); // 3..=7
        }
        del(&mut s, "b"); // 8
        put(&mut s, "b", "2"); // 9: new incarnation
                               // Compact away the version that created "a" and the tombstone of "b".
        s.apply(Command::Compact { rev: 9 }).unwrap();
        assert_eq!(create_rev(&s, "a", None), 1);
        assert_eq!(create_rev(&s, "b", None), 9);
        assert_eq!(s.range(b"", b"", Some(9)).unwrap()[0].create_rev, 1);
        let restored = Store::from_bytes(&s.to_bytes()).unwrap();
        assert_eq!(restored, s);
        assert_eq!(create_rev(&restored, "a", None), 1);
        assert_eq!(create_rev(&restored, "b", None), 9);
        // Writes after the restore keep extending the same incarnation.
        let mut restored = restored;
        put(&mut restored, "a", "z");
        assert_eq!(create_rev(&restored, "a", None), 1);
    }

    fn op(key: &str, expected_mod_rev: Revision, value: Option<&str>) -> TxnOp {
        TxnOp {
            key: key.into(),
            expected_mod_rev,
            value: value.map(|v| v.into()),
        }
    }

    #[test]
    fn txn_with_a_stale_expectation_writes_nothing() {
        let mut s = Store::new();
        put(&mut s, "a", "1"); // rev 1
        put(&mut s, "b", "1"); // rev 2
        let before = s.clone();
        // First op holds, second is stale (b is at 2), third is also stale: the first
        // mismatch in order is reported.
        let txn = Command::Txn {
            ops: vec![
                op("a", 1, Some("2")),
                op("b", 1, Some("2")),
                op("c", 9, Some("2")),
            ],
        };
        assert_eq!(s.apply(txn), Err(Error::CasConflict { actual: 2 }));
        assert_eq!(s, before, "no revision, version or audit record consumed");
        assert_eq!(s.current_revision(), 2);
        assert_eq!(val(&s, "a", None).as_deref(), Some("1"));
    }

    #[test]
    fn txn_gives_every_key_the_same_mod_rev_and_one_audit_record_each() {
        let mut s = Store::new();
        put(&mut s, "a", "1"); // 1
        put(&mut s, "gone", "1"); // 2
        let txn = Command::Audited {
            actor: "sched".into(),
            reason: Some("bind".into()),
            cmd: Box::new(Command::Stamped {
                at_ms: 50,
                cmd: Box::new(Command::Txn {
                    ops: vec![
                        op("pod", 0, Some("bound")),
                        op("a", 1, Some("2")),
                        op("gone", 2, None),
                        op("absent", 0, None), // no-op delete: no version, no record
                    ],
                }),
            }),
        };
        assert_eq!(s.apply(txn), Ok(3));
        assert_eq!(s.current_revision(), 3);
        for k in ["pod", "a", "gone"] {
            let v = s.get(k.as_bytes(), None).unwrap();
            assert_eq!(v.map(|kv| kv.mod_rev), (k != "gone").then_some(3), "{k}");
        }
        assert_eq!(s.get(b"absent", Some(3)).unwrap(), None);
        // Time travel sees the whole txn or none of it.
        assert_eq!(val(&s, "pod", Some(2)), None);
        assert_eq!(val(&s, "a", Some(2)).as_deref(), Some("1"));
        assert_eq!(s.revision_at_time(50), Ok(3));
        let recs = s.audit(&[], &AuditQuery::default());
        let at3: Vec<_> = recs
            .iter()
            .filter(|r| r.revision == 3)
            .map(|r| (r.key.clone(), r.op, r.actor.clone(), r.time_ms))
            .collect();
        assert_eq!(
            at3,
            vec![
                (b"a".to_vec(), AuditOp::Put, "sched".into(), 50),
                (b"gone".to_vec(), AuditOp::Delete, "sched".into(), 50),
                (b"pod".to_vec(), AuditOp::Put, "sched".into(), 50),
            ]
        );
    }

    #[test]
    fn txn_of_only_noops_or_no_ops_consumes_no_revision() {
        let mut s = Store::new();
        put(&mut s, "a", "1");
        assert_eq!(s.apply(Command::Txn { ops: vec![] }), Ok(1));
        let del = Command::Txn {
            ops: vec![op("zz", 0, None)],
        };
        assert_eq!(s.apply(del), Ok(1));
        assert_eq!(s.audit(&[], &AuditQuery::default()).len(), 1);
    }

    #[test]
    fn txn_rejects_duplicate_keys_in_decode_and_apply() {
        let dup = Command::Txn {
            ops: vec![op("a", 0, Some("1")), op("a", 0, Some("2"))],
        };
        assert_eq!(Command::decode(&dup.encode()), None);
        let mut s = Store::new();
        put(&mut s, "a", "0");
        let before = s.clone();
        assert_eq!(
            s.apply(dup),
            Err(Error::DuplicateKey { key: b"a".to_vec() })
        );
        assert_eq!(s, before, "a duplicate-key Txn changes nothing");
        assert_eq!(s.current_revision(), 1);
        assert_eq!(val(&s, "a", None).as_deref(), Some("0"));
        // Distinct keys still decode.
        let ok = Command::Txn {
            ops: vec![op("a", 0, Some("1")), op("b", 0, None)],
        };
        assert_eq!(Command::decode(&ok.encode()), Some(ok));
    }

    #[test]
    fn txn_encode_round_trips_wrapped_and_rejects_garbage() {
        let txn = Command::Txn {
            ops: vec![op("a", 3, Some("x")), op("b", 0, None)],
        };
        let wrapped = Command::Audited {
            actor: "u".into(),
            reason: None,
            cmd: Box::new(Command::Stamped {
                at_ms: 7,
                cmd: Box::new(txn.clone()),
            }),
        };
        for c in [txn.clone(), wrapped] {
            assert_eq!(Command::decode(&c.encode()), Some(c));
        }
        // Truncated, trailing bytes, and an op count larger than the payload.
        let b = txn.encode();
        assert_eq!(Command::decode(&b[..b.len() - 1]), None);
        assert_eq!(Command::decode(&[b.clone(), vec![0]].concat()), None);
        let mut huge = vec![6];
        huge.extend_from_slice(&u64::MAX.to_be_bytes());
        assert_eq!(Command::decode(&huge), None);
        // A Txn cannot wrap another command, and Stamped cannot nest inside it.
        assert_eq!(Command::decode(&[4, 0, 0, 0, 0, 0, 0, 0, 1, 4]), None);
    }

    #[test]
    fn snapshot_after_a_txn_restores_equal_state_and_audit_survives_compaction() {
        let mut s = Store::new();
        put(&mut s, "a", "1");
        s.apply(Command::Audited {
            actor: "u".into(),
            reason: None,
            cmd: Box::new(Command::Txn {
                ops: vec![op("a", 1, Some("2")), op("b", 0, Some("1"))],
            }),
        })
        .unwrap(); // rev 2: two keys
        put(&mut s, "c", "1"); // 3
        let restored = Store::from_bytes(&s.to_bytes()).unwrap();
        assert_eq!(restored, s);
        assert_eq!(restored.audit(&[], &AuditQuery::default()).len(), 4);

        // Archive what a compaction to rev 3 drops: both records of rev 2 must be kept.
        let compact = Command::Compact { rev: 3 };
        let archived = s.audit_to_archive(&compact, 0, &Default::default());
        assert_eq!(archived.iter().filter(|r| r.revision == 2).count(), 2);
        let before = s.audit(&archived, &AuditQuery::default());
        s.apply(compact).unwrap();
        assert_eq!(s.audit(&archived, &AuditQuery::default()), before);
        assert_eq!(Store::from_bytes(&s.to_bytes()).unwrap(), s);
    }

    #[test]
    fn txn_matches_sequential_semantics_on_random_runs() {
        // Model: a Txn equals "check all, then apply each op" on a plain map.
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        let mut s = Store::new();
        let mut model: BTreeMap<String, (Revision, String)> = BTreeMap::new();
        let mut rev = 0;
        for _ in 0..500 {
            let mut ops = Vec::new();
            for k in ["a", "b", "c", "d"] {
                if next(2) == 0 {
                    continue;
                }
                let cur = model.get(k).map_or(0, |(r, _)| *r);
                let exp = if next(4) == 0 { cur + 1 } else { cur };
                let value = (next(3) != 0).then(|| format!("v{}", next(100)));
                ops.push(op(k, exp, value.as_deref()));
            }
            let ok = ops.iter().all(|o| {
                model
                    .get(&String::from_utf8(o.key.clone()).unwrap())
                    .map_or(0, |(r, _)| *r)
                    == o.expected_mod_rev
            });
            let changed = ops
                .iter()
                .any(|o| !(o.expected_mod_rev == 0 && o.value.is_none()));
            let got = s.apply(Command::Txn { ops: ops.clone() });
            if !ok {
                assert!(matches!(got, Err(Error::CasConflict { .. })));
                continue;
            }
            if changed {
                rev += 1;
            }
            assert_eq!(got, Ok(rev));
            for o in &ops {
                let k = String::from_utf8(o.key.clone()).unwrap();
                match (&o.value, o.expected_mod_rev == 0) {
                    (None, true) => {}
                    (None, false) => {
                        model.remove(&k);
                    }
                    (Some(v), _) => {
                        model.insert(k, (rev, String::from_utf8(v.clone()).unwrap()));
                    }
                }
            }
            for k in ["a", "b", "c", "d"] {
                let want = model.get(k).map(|(r, v)| (*r, v.clone()));
                let have = s
                    .get(k.as_bytes(), None)
                    .unwrap()
                    .map(|kv| (kv.mod_rev, String::from_utf8(kv.value).unwrap()));
                assert_eq!(have, want, "key {k}");
            }
        }
        assert_eq!(s.current_revision(), rev);
    }

    fn denial_cmd() -> Command {
        Command::Stamped {
            at_ms: 1_700,
            cmd: Box::new(Command::Denial {
                actor: "mallory".into(),
                denial: DenialAudit {
                    verb: "delete".into(),
                    kind: Some("Deployment".into()),
                    name: Some("web".into()),
                    reason: "no matching rule".into(),
                    policy_revision: Some(9),
                    count: 3,
                },
            }),
        }
    }

    #[test]
    fn denial_records_audit_without_changing_any_key() {
        let mut s = Store::new();
        s.apply(Command::Put {
            key: b"Deployment/web".to_vec(),
            value: b"v".to_vec(),
        })
        .unwrap();
        let rev = s.apply(denial_cmd()).unwrap();
        assert_eq!(rev, 2);
        // The denied delete changed nothing, at the denial revision or later.
        assert_eq!(
            s.get(b"Deployment/web", Some(2)).unwrap().unwrap().value,
            b"v"
        );
        let recs = s.audit(&[], &AuditQuery::default());
        assert_eq!(recs.len(), 2);
        let d = &recs[1];
        assert_eq!(d.op, AuditOp::Denied);
        assert_eq!(d.key, b"Deployment/web");
        assert_eq!(d.actor, "mallory");
        assert_eq!(d.time_ms, 1_700);
        let denial = d.denial.as_ref().expect("denial fields recorded");
        assert_eq!(denial.verb, "delete");
        assert_eq!(denial.kind.as_deref(), Some("Deployment"));
        assert_eq!(denial.name.as_deref(), Some("web"));
        assert_eq!(denial.reason, "no matching rule");
        assert_eq!(denial.policy_revision, Some(9));
        assert_eq!(denial.count, 3);
        // Prefix and actor queries find it like a write record.
        let q = AuditQuery {
            key_prefix: b"Deployment/".to_vec(),
            actor: Some("mallory".into()),
            ..AuditQuery::default()
        };
        assert_eq!(s.audit(&[], &q).len(), 1);
    }

    #[test]
    fn denial_command_and_record_round_trip_and_survive_compaction() {
        let cmd = denial_cmd();
        assert_eq!(Command::decode(&cmd.encode()), Some(cmd.clone()));
        let mut s = Store::new();
        s.apply(cmd).unwrap();
        // Snapshot image round-trips the denial record.
        let back = Store::from_bytes(&s.to_bytes()).unwrap();
        assert_eq!(
            back.audit(&[], &AuditQuery::default()),
            s.audit(&[], &AuditQuery::default())
        );
        // Compaction archives it like a write record; the query answer is unchanged.
        s.apply(Command::Put {
            key: b"k".to_vec(),
            value: b"v".to_vec(),
        })
        .unwrap();
        let archive = s.audit_to_archive(&Command::Compact { rev: 2 }, 0, &Default::default());
        assert_eq!(archive.len(), 1);
        assert_eq!(archive[0].op, AuditOp::Denied);
        s.apply(Command::Compact { rev: 2 }).unwrap();
        let all = s.audit(&archive, &AuditQuery::default());
        assert_eq!(all.len(), 2);
        assert_eq!(all[0], archive[0]);
    }

    #[test]
    fn kindless_denial_has_an_empty_key() {
        let mut s = Store::new();
        s.apply(Command::Denial {
            actor: "mallory".into(),
            denial: DenialAudit {
                verb: "audit".into(),
                kind: None,
                name: None,
                reason: "no matching rule".into(),
                policy_revision: None,
                count: 1,
            },
        })
        .unwrap();
        let recs = s.audit(&[], &AuditQuery::default());
        assert_eq!(recs[0].key, b"");
        assert_eq!(recs[0].denial.as_ref().unwrap().verb, "audit");
    }
}
