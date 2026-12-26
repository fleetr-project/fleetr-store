//! Audit records and the append-only audit segment.
//!
//! Every write revision carries an [`AuditRecord`] (who, why, when, what). The [`Store`]
//! keeps the records of readable revisions; before a compaction drops older revisions, the
//! replica appends their records to an [`AuditSegment`], so audit queries answer the same
//! before and after compaction.
//!
//! [`Store`]: crate::Store

use crate::codec::{scan_frames, write_frame, Framing, Reader, Writer};
use crate::{Key, Revision};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::ops::RangeInclusive;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditOp {
    Put,
    Delete,
    /// An authorization denial recorded by [`Command::Denial`](crate::Command::Denial):
    /// the revision changed no key, and the record's `denial` field says what was refused.
    Denied,
}

/// What an [`AuditOp::Denied`] record refused (fleetr#139, docs/rbac.md section 4 in
/// the integration repo). The store treats the strings as opaque; the API layer owns
/// their vocabulary (verb and kind names, the denial reason text).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenialAudit {
    /// The refused operation, e.g. `delete`.
    pub verb: String,
    /// The kind acted on; `None` for a kindless verb (`plan`, `audit`) and watch-all.
    pub kind: Option<String>,
    /// The object name, when the operation named one.
    pub name: Option<String>,
    /// Why it was refused, e.g. `no matching rule`.
    pub reason: String,
    /// Revision of the policy snapshot that decided; `None` while no snapshot was ready.
    pub policy_revision: Option<Revision>,
    /// Denials coalesced into this record (at least 1).
    pub count: u64,
}

impl DenialAudit {
    pub(crate) fn write(&self, w: &mut Writer) {
        w.bytes(self.verb.as_bytes());
        w.opt_bytes(self.kind.as_ref().map(|s| s.as_bytes()));
        w.opt_bytes(self.name.as_ref().map(|s| s.as_bytes()));
        w.bytes(self.reason.as_bytes());
        match self.policy_revision {
            None => w.u8(0),
            Some(rev) => {
                w.u8(1);
                w.u64(rev);
            }
        }
        w.u64(self.count);
    }

    pub(crate) fn read(r: &mut Reader) -> Option<DenialAudit> {
        let text = |r: &mut Reader| String::from_utf8(r.bytes()?).ok();
        let opt_text = |r: &mut Reader| match r.opt_bytes()? {
            None => Some(None),
            Some(b) => String::from_utf8(b).ok().map(Some),
        };
        Some(DenialAudit {
            verb: text(r)?,
            kind: opt_text(r)?,
            name: opt_text(r)?,
            reason: text(r)?,
            policy_revision: match r.u8()? {
                0 => None,
                1 => Some(r.u64()?),
                _ => return None,
            },
            count: r.u64()?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditRecord {
    pub revision: Revision,
    pub key: Key,
    pub op: AuditOp,
    /// Who wrote it; empty for a write not wrapped in [`Command::Audited`](crate::Command::Audited).
    pub actor: String,
    pub reason: Option<String>,
    /// Store clock at the write (ms since the Unix epoch; 0 before the first stamp).
    pub time_ms: u64,
    /// Set exactly when `op` is [`AuditOp::Denied`]: what was refused. The record's
    /// `actor` is the denied identity and its `key` is `Kind/name`, `Kind`, or empty
    /// for a kindless denial, mirroring `kind`/`name` here for prefix queries.
    pub denial: Option<DenialAudit>,
}

impl AuditRecord {
    pub(crate) fn write(&self, w: &mut Writer) {
        w.u64(self.revision);
        w.bytes(&self.key);
        w.u8(match self.op {
            AuditOp::Put => 0,
            AuditOp::Delete => 1,
            AuditOp::Denied => 2,
        });
        w.bytes(self.actor.as_bytes());
        w.opt_bytes(self.reason.as_ref().map(|s| s.as_bytes()));
        w.u64(self.time_ms);
        match &self.denial {
            None => w.u8(0),
            Some(d) => {
                w.u8(1);
                d.write(w);
            }
        }
    }

    pub(crate) fn read(r: &mut Reader) -> Option<AuditRecord> {
        Self::read_inner(r, false)
    }

    /// Like [`AuditRecord::read`], but a record ending at `time_ms` (written
    /// before denial audit existed) still decodes. Only for a framed segment
    /// payload, where end-of-input is unambiguous; a snapshot image always
    /// carries the presence byte.
    pub(crate) fn read_segment(r: &mut Reader) -> Option<AuditRecord> {
        Self::read_inner(r, true)
    }

    fn read_inner(r: &mut Reader, segment: bool) -> Option<AuditRecord> {
        Some(AuditRecord {
            revision: r.u64()?,
            key: r.bytes()?,
            op: match r.u8()? {
                0 => AuditOp::Put,
                1 => AuditOp::Delete,
                2 => AuditOp::Denied,
                _ => return None,
            },
            actor: String::from_utf8(r.bytes()?).ok()?,
            reason: match r.opt_bytes()? {
                None => None,
                Some(b) => Some(String::from_utf8(b).ok()?),
            },
            time_ms: r.u64()?,
            // Records written before denial audit existed end at `time_ms`; in a
            // framed segment payload that is end-of-input, so they still decode.
            // (In a snapshot image the trailing presence byte is always written;
            // pre-denial images do not decode, as with `create_rev` before them.)
            denial: if segment && r.end().is_some() {
                None
            } else {
                match r.u8()? {
                    0 => None,
                    1 => Some(DenialAudit::read(r)?),
                    _ => return None,
                }
            },
        })
    }
}

/// Filter for audit queries; every condition must hold. [`Default`] matches everything.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditQuery {
    pub key_prefix: Key,
    pub actor: Option<String>,
    pub revisions: RangeInclusive<Revision>,
    pub time_ms: RangeInclusive<u64>,
}

impl Default for AuditQuery {
    fn default() -> Self {
        AuditQuery {
            key_prefix: Key::new(),
            actor: None,
            revisions: 0..=Revision::MAX,
            time_ms: 0..=u64::MAX,
        }
    }
}

impl AuditQuery {
    pub fn matches(&self, r: &AuditRecord) -> bool {
        r.key.starts_with(&self.key_prefix)
            && self.actor.as_ref().is_none_or(|a| *a == r.actor)
            && self.revisions.contains(&r.revision)
            && self.time_ms.contains(&r.time_ms)
    }
}

/// Append-only storage for audit records of compacted revisions, in revision order.
pub trait AuditSegment {
    /// Must be durable when it returns.
    fn append(&mut self, recs: &[AuditRecord]) -> io::Result<()>;
    fn records(&self) -> &[AuditRecord];
}

#[derive(Clone, Debug, Default)]
pub struct MemAudit(Vec<AuditRecord>);

impl AuditSegment for MemAudit {
    fn append(&mut self, recs: &[AuditRecord]) -> io::Result<()> {
        self.0.extend_from_slice(recs);
        Ok(())
    }
    fn records(&self) -> &[AuditRecord] {
        &self.0
    }
}

/// File-backed [`AuditSegment`]: records framed as `len: u64 | crc32: u32 | payload`,
/// fsynced on every append, mirrored in memory.
// shortcut: the whole segment is held in memory and queries scan it; add an on-disk
// index or rotate segments when audit history outgrows memory.
pub struct FileAudit {
    file: File,
    mem: Vec<AuditRecord>,
}

impl FileAudit {
    /// Open or create the segment at `path`. A torn final record (a crash mid-append) is
    /// truncated; a bad record followed by more data is reported as corruption.
    pub fn open(path: impl AsRef<Path>) -> io::Result<FileAudit> {
        let path = path.as_ref();
        let mut buf = Vec::new();
        match File::open(path) {
            Ok(mut f) => drop(f.read_to_end(&mut buf)?),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let (frames, pos) = scan_frames(&buf, "audit", Framing::Plain)?;
        let mem = frames
            .into_iter()
            .map(|payload| {
                let mut pr = Reader(payload);
                let rec = AuditRecord::read_segment(&mut pr).filter(|_| pr.end().is_some());
                rec.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "corrupt audit record")
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        file.set_len(pos as u64)?;
        file.sync_all()?;
        crate::replica::sync_parent(path)?;
        Ok(FileAudit { file, mem })
    }
}

impl AuditSegment for FileAudit {
    fn append(&mut self, recs: &[AuditRecord]) -> io::Result<()> {
        let mut w = Writer::default();
        for rec in recs {
            let mut p = Writer::default();
            rec.write(&mut p);
            write_frame(&mut w, &p.0, Framing::Plain);
        }
        self.file.write_all(&w.0)?;
        self.file.sync_data()?;
        self.mem.extend_from_slice(recs);
        Ok(())
    }
    fn records(&self) -> &[AuditRecord] {
        &self.mem
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(revision: Revision, actor: &str) -> AuditRecord {
        AuditRecord {
            revision,
            key: format!("k{revision}").into(),
            op: AuditOp::Put,
            actor: actor.into(),
            reason: revision.is_multiple_of(2).then(|| "why".into()),
            time_ms: revision * 10,
            denial: None,
        }
    }

    #[test]
    fn crc32_matches_the_ieee_check_value() {
        assert_eq!(crate::codec::crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn query_matches_every_condition() {
        let r = rec(4, "alice");
        assert!(AuditQuery::default().matches(&r));
        let q = |f: fn(&mut AuditQuery)| {
            let mut q = AuditQuery::default();
            f(&mut q);
            q.matches(&r)
        };
        assert!(q(|q| q.key_prefix = b"k4".to_vec()));
        assert!(!q(|q| q.key_prefix = b"k5".to_vec()));
        assert!(q(|q| q.actor = Some("alice".into())));
        assert!(!q(|q| q.actor = Some("bob".into())));
        assert!(q(|q| q.revisions = 4..=4));
        assert!(!q(|q| q.revisions = 5..=9));
        assert!(q(|q| q.time_ms = 40..=40));
        assert!(!q(|q| q.time_ms = 0..=39));
    }

    #[test]
    fn file_audit_opens_in_a_fresh_nested_dir_and_round_trips_records() {
        let root = std::env::temp_dir().join(format!("fleetr-audit-nested-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = root.join("a").join("b");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("audit");
        let want = vec![rec(1, "a"), rec(2, "b")];
        FileAudit::open(&p).unwrap().append(&want).unwrap();
        assert_eq!(FileAudit::open(&p).unwrap().records(), want);
        assert!(FileAudit::open(root.join("nope").join("audit")).is_err());
    }

    #[test]
    fn file_audit_reopens_truncates_a_torn_tail_and_rejects_corruption() {
        let dir = std::env::temp_dir().join(format!("fleetr-audit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("audit");
        let _ = std::fs::remove_file(&p);
        let want = vec![rec(1, "a"), rec(2, "b"), rec(3, "")];
        {
            let mut f = FileAudit::open(&p).unwrap();
            f.append(&want[..2]).unwrap();
            f.append(&want[2..]).unwrap();
        }
        assert_eq!(FileAudit::open(&p).unwrap().records(), want);
        let good = std::fs::read(&p).unwrap();

        // Torn tail: a frame whose claimed length runs past the end of the file.
        let mut torn = good.clone();
        torn.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 90, 1, 2, 3, 4, 5]);
        std::fs::write(&p, &torn).unwrap();
        let mut f = FileAudit::open(&p).unwrap();
        assert_eq!(f.records(), want);
        assert_eq!(std::fs::read(&p).unwrap(), good, "tail truncated");
        f.append(&[rec(4, "d")]).unwrap();
        assert_eq!(FileAudit::open(&p).unwrap().records().len(), 4);

        // A flipped payload byte in the first record, with records after it: corruption.
        let mut bad = good.clone();
        bad[13] ^= 1;
        std::fs::write(&p, &bad).unwrap();
        assert_eq!(
            FileAudit::open(&p).err().map(|e| e.kind()),
            Some(io::ErrorKind::InvalidData)
        );
        // The same flip in the only (last) record is a torn tail.
        let one = 12 + {
            let mut p = Writer::default();
            want[0].write(&mut p);
            p.0.len()
        };
        let mut last = good[..one].to_vec();
        last[13] ^= 1;
        std::fs::write(&p, &last).unwrap();
        assert!(FileAudit::open(&p).unwrap().records().is_empty());
    }

    #[test]
    fn file_audit_reads_records_written_before_denial_audit() {
        // A pre-denial record ends at time_ms, with no denial presence byte.
        let dir = std::env::temp_dir().join(format!("fleetr-audit-old-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("audit");
        let mut payload = Writer::default();
        payload.u64(1);
        payload.bytes(b"Pod/web");
        payload.u8(0);
        payload.bytes(b"alice");
        payload.opt_bytes(Some(b"why"));
        payload.u64(42);
        let mut framed = Writer::default();
        write_frame(&mut framed, &payload.0, Framing::Plain);
        std::fs::write(&p, &framed.0).unwrap();
        let records = FileAudit::open(&p).unwrap().records().to_vec();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].actor, "alice");
        assert_eq!(records[0].denial, None);
    }
}
