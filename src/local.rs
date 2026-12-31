//! Audit-preserving host for a non-replicated [`Store`].
//!
//! A bare `Store` drops the audit records of compacted revisions: `Store::audit(&[], q)`
//! only answers for revisions that are still readable. [`Replica`](crate::replica::Replica)
//! avoids that by appending those records to an [`AuditSegment`] before every compaction.
//! [`AuditedStore`] is the same archive-before-apply step for a host that has no Raft
//! (the local/single-node API), so both paths answer an audit query identically.
//!
//! Contract for a host (fleetr-api's `Api` is the intended adopter): hold an `AuditedStore`
//! instead of a bare `Store`; route every write, compaction included, through
//! [`AuditedStore::apply`]; answer audit queries and watch polls with
//! [`AuditedStore::audit`]. To persist, keep the segment ([`FileAudit`](crate::FileAudit))
//! and the store image, and rebuild with [`AuditedStore::from_parts`] after a restart.

use crate::{AuditQuery, AuditRecord, AuditSegment, Command, Error, MemAudit, Revision, Store};
use std::io;

/// A [`Store`] plus the [`AuditSegment`] that keeps the audit records of its compacted
/// revisions. Sans-IO apart from the segment the caller chooses ([`MemAudit`] or a
/// [`FileAudit`](crate::FileAudit)).
pub struct AuditedStore<A: AuditSegment = MemAudit> {
    store: Store,
    audit: A,
}

impl<A: AuditSegment> AuditedStore<A> {
    /// An empty store archiving to `audit` (normally an empty segment).
    pub fn new(audit: A) -> Self {
        Self::from_parts(Store::new(), audit)
    }

    /// Reassemble after a restart from a persisted store and its segment. A segment that is
    /// ahead of the store (crash between archive and apply) is fine: records the
    /// segment already holds (by `(revision, key)`) are not archived again, so
    /// re-applying never duplicates them.
    pub fn from_parts(store: Store, audit: A) -> Self {
        AuditedStore { store, audit }
    }

    /// Read access to the store (reads, watches, revisions).
    pub fn store(&self) -> &Store {
        &self.store
    }

    /// Read access to the archive segment.
    pub fn segment(&self) -> &A {
        &self.audit
    }

    pub fn current_revision(&self) -> Revision {
        self.store.current_revision()
    }

    pub fn compacted_revision(&self) -> Revision {
        self.store.compacted_revision()
    }

    /// Hand back the store and segment, e.g. to persist or reopen them.
    pub fn into_parts(self) -> (Store, A) {
        (self.store, self.audit)
    }

    /// Apply `cmd`. Records a compaction would drop are appended to the segment first, so
    /// an IO error from the segment leaves the store untouched (`Err` outer) and a crash
    /// between the two steps is repaired by applying the same command again.
    pub fn apply(&mut self, cmd: Command) -> io::Result<Result<Revision, Error>> {
        let recs = crate::audit::to_archive(&self.store, &cmd, &self.audit)?;
        if !recs.is_empty() {
            self.audit.append(&recs)?;
        }
        Ok(self.store.apply(cmd))
    }

    /// Audit records matching `q` in revision order: archived records of compacted
    /// revisions followed by the live ones. Only the archived records inside `q`'s
    /// revision range (and below the compaction point) are read from the segment.
    pub fn audit(&self, q: &AuditQuery) -> io::Result<Vec<AuditRecord>> {
        let archived =
            crate::audit::archived_in_range(&self.audit, self.store.compacted_revision(), q)?;
        Ok(self.store.audit(&archived, q))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FileAudit, TxnOp};

    fn audited(actor: &str, cmd: Command) -> Command {
        Command::Audited {
            actor: actor.into(),
            reason: Some("because".into()),
            cmd: Box::new(Command::Stamped {
                at_ms: 1000,
                cmd: Box::new(cmd),
            }),
        }
    }

    fn put(k: &str, v: &str) -> Command {
        Command::Put {
            key: k.into(),
            value: v.into(),
        }
    }

    /// Writes by two actors, one of them a multi-key Txn (several records in one revision).
    fn populate<A: AuditSegment>(h: &mut AuditedStore<A>) {
        h.apply(audited("alice", put("a/1", "x"))).unwrap().unwrap();
        h.apply(audited("bob", put("b/1", "y"))).unwrap().unwrap();
        let txn = Command::Txn {
            ops: vec![
                TxnOp {
                    key: "a/2".into(),
                    expected_mod_rev: 0,
                    value: Some("z".into()),
                },
                TxnOp {
                    key: "b/2".into(),
                    expected_mod_rev: 0,
                    value: Some("w".into()),
                },
            ],
        };
        h.apply(audited("alice", txn)).unwrap().unwrap();
        h.apply(audited("bob", Command::Delete { key: "b/1".into() }))
            .unwrap()
            .unwrap();
    }

    fn queries() -> Vec<AuditQuery> {
        vec![
            AuditQuery::default(),
            AuditQuery {
                actor: Some("alice".into()),
                ..AuditQuery::default()
            },
            AuditQuery {
                key_prefix: "b/".into(),
                ..AuditQuery::default()
            },
            AuditQuery {
                revisions: 2..=3,
                ..AuditQuery::default()
            },
        ]
    }

    #[test]
    fn answers_survive_compaction_and_reopen() {
        let mut h = AuditedStore::new(MemAudit::default());
        populate(&mut h);
        let before: Vec<_> = queries().iter().map(|q| h.audit(q).unwrap()).collect();
        assert_eq!(before[0].len(), 5, "4 revisions, the Txn wrote 2 records");

        let cur = h.current_revision();
        h.apply(Command::Compact { rev: cur }).unwrap().unwrap();
        assert_eq!(h.compacted_revision(), cur);
        let after: Vec<_> = queries().iter().map(|q| h.audit(q).unwrap()).collect();
        assert_eq!(before, after, "compaction must not change audit answers");
        assert!(!h.segment().is_empty(), "records were archived");
    }

    #[test]
    fn a_bare_store_loses_compacted_records() {
        // Pins the bug the helper fixes: same scenario, no archiving.
        let mut s = Store::new();
        for cmd in [
            audited("alice", put("a/1", "x")),
            audited("bob", put("b/1", "y")),
        ] {
            s.apply(cmd).unwrap();
        }
        assert_eq!(s.audit(&[], &AuditQuery::default()).len(), 2);
        s.apply(Command::Compact { rev: 2 }).unwrap();
        assert_eq!(s.audit(&[], &AuditQuery::default()).len(), 1);
    }

    #[test]
    fn file_segment_reopens_with_identical_answers() {
        let dir = std::env::temp_dir().join(format!("fleetr-local-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("audit-reopen");
        let _ = std::fs::remove_file(&path);

        let mut h = AuditedStore::new(FileAudit::open(&path).unwrap());
        populate(&mut h);
        let cur = h.current_revision();
        h.apply(Command::Compact { rev: cur }).unwrap().unwrap();
        let want: Vec<_> = queries().iter().map(|q| h.audit(q).unwrap()).collect();

        let (store, seg) = h.into_parts();
        drop(seg);
        let h = AuditedStore::from_parts(store, FileAudit::open(&path).unwrap());
        let got: Vec<_> = queries().iter().map(|q| h.audit(q).unwrap()).collect();
        assert_eq!(want, got);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn reapplying_a_compaction_after_a_crash_does_not_duplicate() {
        let mut h = AuditedStore::new(MemAudit::default());
        populate(&mut h);
        let want = h.audit(&AuditQuery::default()).unwrap();
        let cur = h.current_revision();
        let compact = Command::Compact { rev: cur };

        // Crash between archive and apply: the segment has the records, the store does not
        // know about the compaction yet.
        let (store, mut seg) = h.into_parts();
        let recs = store.audit_to_archive(&compact, 0, &Default::default());
        assert!(!recs.is_empty());
        seg.append(&recs).unwrap();
        let mut h = AuditedStore::from_parts(store, seg);
        let archived = h.segment().len();

        h.apply(compact).unwrap().unwrap();
        assert_eq!(h.segment().len(), archived, "no duplicates");
        assert_eq!(h.audit(&AuditQuery::default()).unwrap(), want);
    }

    #[test]
    fn a_failing_segment_leaves_the_store_untouched() {
        struct Full(Vec<AuditRecord>);
        impl AuditSegment for Full {
            fn append(&mut self, _: &[AuditRecord]) -> io::Result<()> {
                Err(io::Error::other("disk full"))
            }
            fn last_revision(&self) -> Revision {
                self.0.last().map_or(0, |r| r.revision)
            }
            fn len(&self) -> u64 {
                self.0.len() as u64
            }
            fn query(&self, q: &AuditQuery) -> io::Result<Vec<AuditRecord>> {
                Ok(self.0.iter().filter(|r| q.matches(r)).cloned().collect())
            }
            fn for_each(
                &self,
                f: &mut dyn FnMut(&AuditRecord) -> io::Result<()>,
            ) -> io::Result<()> {
                self.0.iter().try_for_each(f)
            }
        }
        let mut h = AuditedStore::new(Full(Vec::new()));
        h.apply(audited("a", put("k", "v"))).unwrap().unwrap();
        h.apply(audited("a", put("k", "w"))).unwrap().unwrap();
        assert!(h.apply(Command::Compact { rev: 2 }).is_err());
        assert_eq!(h.compacted_revision(), 0, "compaction was not applied");
    }

    /// Random audited writes and compactions: every audit answer equals the answer of a
    /// store that never compacts, for every seed.
    #[test]
    fn randomized_audit_matches_an_uncompacted_store() {
        let seeds: u64 = std::env::var("FLEETR_STORE_SEEDS").map_or(100, |v| v.parse().unwrap());
        for seed in 1..=seeds {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut next = |n: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % n
            };
            let mut h = AuditedStore::new(MemAudit::default());
            let mut oracle = Store::new();
            for _ in 0..200 {
                let key = format!("k{}", next(5));
                let actor = ["alice", "bob"][next(2) as usize];
                let cmd = match next(6) {
                    0..=2 => put(&key, "v"),
                    3 => Command::Delete {
                        key: key.clone().into(),
                    },
                    4 => Command::Txn {
                        ops: (0..1 + next(2))
                            .map(|i| TxnOp {
                                key: format!("t{i}").into(),
                                expected_mod_rev: 0,
                                value: Some("t".into()),
                            })
                            .collect(),
                    },
                    _ => {
                        let rev = next(h.current_revision() + 2);
                        h.apply(Command::Compact { rev }).unwrap().ok();
                        continue;
                    }
                };
                let cmd = audited(actor, cmd);
                // CAS conflicts from a repeated Txn key are fine: both sides agree.
                assert_eq!(
                    h.apply(cmd.clone()).unwrap(),
                    oracle.apply(cmd),
                    "seed {seed}"
                );
            }
            for q in queries() {
                assert_eq!(h.audit(&q).unwrap(), oracle.audit(&[], &q), "seed {seed}");
            }
        }
    }
}
