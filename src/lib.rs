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

use std::collections::BTreeMap;

mod codec;
pub mod replica;

use codec::{Reader, Writer};

pub type Key = Vec<u8>;
pub type Value = Vec<u8>;
pub type Revision = u64;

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
}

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
            Command::Stamped { at_ms, cmd } => {
                w.u8(4);
                w.u64(*at_ms);
                w.0.extend_from_slice(&cmd.encode());
            }
        }
        w.0
    }

    /// Inverse of [`Command::encode`]; `None` on malformed input.
    pub fn decode(b: &[u8]) -> Option<Command> {
        let mut r = Reader(b);
        let cmd = if b.first() == Some(&4) {
            r.u8()?;
            Command::Stamped {
                at_ms: r.u64()?,
                cmd: Box::new(Self::decode_plain(&mut r)?),
            }
        } else {
            Self::decode_plain(&mut r)?
        };
        r.end()?;
        Some(cmd)
    }

    /// Any command except `Stamped`, so untrusted input cannot nest deeply.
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
            _ => return None,
        };
        Some(cmd)
    }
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
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The requested revision was compacted away; `compacted` is the oldest readable revision.
    Compacted { compacted: Revision },
    /// The requested revision does not exist yet.
    FutureRevision { current: Revision },
    /// CAS precondition failed; `actual` is the key's current mod revision (0 if absent).
    CasConflict { actual: Revision },
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Store {
    /// `None` value = tombstone.
    data: BTreeMap<(Key, Revision), Option<Value>>,
    current: Revision,
    compacted: Revision,
    /// Store clock: the latest (clamped) stamp applied, in ms. 0 until the first stamp.
    now_ms: u64,
    /// Write time -> newest revision written at that time. Times are monotonic in
    /// revision, so the newest revision at or before `t` is `range(..=t).next_back()`.
    /// Entries for revisions below `compacted` are dropped.
    by_time: BTreeMap<u64, Revision>,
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
        match cmd {
            Command::Stamped { at_ms, cmd } => {
                self.now_ms = self.now_ms.max(at_ms);
                self.apply(*cmd)
            }
            Command::Put { key, value } => Ok(self.write(key, Some(value))),
            Command::Delete { key } => {
                if self.latest(&key, self.current).is_none() {
                    return Ok(self.current);
                }
                Ok(self.write(key, None))
            }
            Command::Cas {
                key,
                expected_mod_rev,
                value,
            } => {
                let actual = self.latest(&key, self.current).map_or(0, |(rev, _)| rev);
                if actual != expected_mod_rev {
                    return Err(Error::CasConflict { actual });
                }
                // Deleting an absent key with expected 0 is a no-op, like Delete.
                if actual == 0 && value.is_none() {
                    return Ok(self.current);
                }
                Ok(self.write(key, value))
            }
            Command::Compact { rev } => {
                self.compact(rev)?;
                Ok(self.current)
            }
        }
    }

    /// Read `key` at `at` (latest when `None`). `Ok(None)` means absent at that revision.
    pub fn get(&self, key: &[u8], at: Option<Revision>) -> Result<Option<KeyValue>, Error> {
        let rev = self.check_rev(at)?;
        Ok(self.latest(key, rev).map(|(mod_rev, value)| KeyValue {
            key: key.to_vec(),
            value: value.clone(),
            mod_rev,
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

    /// All live keys in `[start, end)` at `at` (latest when `None`), in key order.
    /// An empty `end` means "no upper bound".
    // shortcut: scans every version in the range, upgrade to a per-key index if ranges get slow.
    pub fn range(
        &self,
        start: &[u8],
        end: &[u8],
        at: Option<Revision>,
    ) -> Result<Vec<KeyValue>, Error> {
        let rev = self.check_rev(at)?;
        let mut out: Vec<KeyValue> = Vec::new();
        let mut last: Option<(&Key, Revision, &Option<Value>)> = None;
        let flush = |out: &mut Vec<KeyValue>, last: Option<(&Key, Revision, &Option<Value>)>| {
            if let Some((k, r, Some(v))) = last {
                out.push(KeyValue {
                    key: k.clone(),
                    value: v.clone(),
                    mod_rev: r,
                });
            }
        };
        for ((k, r), v) in self.data.range((start.to_vec(), 0)..) {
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
        Ok(out)
    }

    /// Full state image, used as the Raft snapshot payload.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::default();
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
            w.opt_bytes(v.as_deref());
        }
        w.0
    }

    /// Inverse of [`Store::to_bytes`]; `None` on malformed input.
    pub fn from_bytes(b: &[u8]) -> Option<Store> {
        let mut r = Reader(b);
        let mut s = Store {
            current: r.u64()?,
            compacted: r.u64()?,
            now_ms: r.u64()?,
            by_time: BTreeMap::new(),
            data: BTreeMap::new(),
        };
        for _ in 0..r.u64()? {
            let t = r.u64()?;
            s.by_time.insert(t, r.u64()?);
        }
        for _ in 0..r.u64()? {
            let k = r.bytes()?;
            let rev = r.u64()?;
            s.data.insert((k, rev), r.opt_bytes()?);
        }
        r.end()?;
        Some(s)
    }

    fn write(&mut self, key: Key, value: Option<Value>) -> Revision {
        self.current += 1;
        self.data.insert((key, self.current), value);
        self.by_time.insert(self.now_ms, self.current);
        self.current
    }

    /// Latest live version of `key` at or below `rev`.
    fn latest(&self, key: &[u8], rev: Revision) -> Option<(Revision, &Value)> {
        let (&(_, r), v) = self
            .data
            .range((key.to_vec(), 0)..=(key.to_vec(), rev))
            .next_back()?;
        v.as_ref().map(|v| (r, v))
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
            newest = Some((k, *r, v.is_none()));
        }
        if let Some((nk, nr, true)) = newest {
            drop.push((nk.clone(), nr));
        }
        for k in drop {
            self.data.remove(&k);
        }
        self.by_time.retain(|_, r| *r >= rev);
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
        let nested = stamped(1, stamped(2, Command::Delete { key: Vec::new() }));
        assert_eq!(Command::decode(&nested.encode()), None);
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

    /// Naive model: a full key->(value, mod_rev) snapshot per revision.
    #[test]
    fn randomized_against_naive_model() {
        type Snap = BTreeMap<Key, (Value, Revision)>;
        for seed in 1..=200u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let mut s = Store::new();
            let mut hist: Vec<Snap> = vec![Snap::new()];
            let mut compacted = 0;
            // times[r] = write time of revision r (model of the time index); clock = store clock.
            let mut times: Vec<u64> = vec![0];
            let mut clock = 0u64;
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
                        next.insert(key.clone(), (value.clone(), cur + 1));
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
                            next.insert(key.clone(), (v.clone(), cur + 1));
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
                    Command::Stamped { .. } => unreachable!("wrapped below"),
                };
                // Half the commands are stamped; stamps sometimes go backwards (clamped).
                let cmd = if rng.next(2) == 0 {
                    let at_ms = (clock + rng.next(20)).saturating_sub(5);
                    clock = clock.max(at_ms);
                    stamped(at_ms, cmd)
                } else {
                    cmd
                };
                assert_eq!(s.apply(cmd.clone()), expect, "seed {seed} cmd {cmd:?}");
                if expect == Ok(cur + 1) {
                    hist.push(next);
                    times.push(clock);
                }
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
                        .map(|kv| (kv.value, kv.mod_rev));
                    assert_eq!(got, m.get(&k).cloned(), "seed {seed} get at {at}");
                    let got: Snap = s
                        .range(b"b", b"e", Some(at))
                        .unwrap()
                        .into_iter()
                        .map(|kv| (kv.key, (kv.value, kv.mod_rev)))
                        .collect();
                    let want: Snap = m
                        .range(b"b".to_vec()..b"e".to_vec())
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    assert_eq!(got, want, "seed {seed} range at {at}");
                }
            }
        }
    }
}
