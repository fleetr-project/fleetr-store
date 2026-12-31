//! Audit records and the append-only audit segment.
//!
//! Every write revision carries an [`AuditRecord`] (who, why, when, what). The [`Store`]
//! keeps the records of readable revisions; before a compaction drops older revisions, the
//! replica appends their records to an [`AuditSegment`], so audit queries answer the same
//! before and after compaction.
//!
//! [`Store`]: crate::Store

use crate::codec::{crc32, write_frame, Framing, Reader, Writer};
use crate::{Key, Revision};
use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};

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

/// The segment records a query can still need: those inside `q`'s revision range
/// and below `compacted` (records of still-readable revisions are answered from
/// the live store instead). Narrows the range before querying so a file segment
/// reads only the frames that can match.
pub(crate) fn archived_in_range<A: AuditSegment>(
    seg: &A,
    compacted: Revision,
    q: &AuditQuery,
) -> io::Result<Vec<AuditRecord>> {
    if compacted == 0 || *q.revisions.start() >= compacted {
        return Ok(Vec::new());
    }
    let narrowed = AuditQuery {
        revisions: *q.revisions.start()..=(*q.revisions.end()).min(compacted - 1),
        ..q.clone()
    };
    seg.query(&narrowed)
}

/// The segment's newest revision and the keys it holds at that revision. A
/// multi-key `Txn` writes several records at one revision and a segment can end
/// mid-revision (a torn append), so deduplicating against the segment needs the
/// `(revision, key)` identity of its tail, not the revision alone. Reads only the
/// tail revision's records.
pub(crate) fn tail_keys<A: AuditSegment>(seg: &A) -> io::Result<(Revision, BTreeSet<Key>)> {
    let last = seg.last_revision();
    if last == 0 {
        return Ok((0, BTreeSet::new()));
    }
    let q = AuditQuery {
        revisions: last..=last,
        ..AuditQuery::default()
    };
    Ok((last, seg.query(&q)?.into_iter().map(|r| r.key).collect()))
}

/// The records a host must append to `seg` before applying `cmd` to `store`
/// (see [`Store::audit_to_archive`](crate::Store::audit_to_archive)). The segment
/// is only read for a compaction command, so ordinary writes pay no segment IO.
pub(crate) fn to_archive<A: AuditSegment>(
    store: &crate::Store,
    cmd: &crate::Command,
    seg: &A,
) -> io::Result<Vec<AuditRecord>> {
    if crate::compaction_rev(cmd).is_none() {
        return Ok(Vec::new());
    }
    let (last, held_at_last) = tail_keys(seg)?;
    Ok(store.audit_to_archive(cmd, last, &held_at_last))
}

/// Append-only storage for audit records of compacted revisions, in revision order.
///
/// Queries never require holding the whole segment in memory: [`AuditSegment::query`]
/// returns only the records matching the query, and [`AuditSegment::for_each`] streams
/// records one at a time (snapshot shipping uses it, so its memory stays bounded by
/// one record plus the encoded image it is building).
pub trait AuditSegment {
    /// Must be durable when it returns. Records are appended in revision order.
    fn append(&mut self, recs: &[AuditRecord]) -> io::Result<()>;
    /// Revision of the newest record, or 0 when the segment is empty.
    fn last_revision(&self) -> Revision;
    /// Number of records in the segment.
    fn len(&self) -> u64;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Records matching `q`, in revision order.
    fn query(&self, q: &AuditQuery) -> io::Result<Vec<AuditRecord>>;
    /// Visit every record in revision order, one at a time.
    fn for_each(&self, f: &mut dyn FnMut(&AuditRecord) -> io::Result<()>) -> io::Result<()>;
}

#[derive(Clone, Debug, Default)]
pub struct MemAudit(Vec<AuditRecord>);

impl AuditSegment for MemAudit {
    fn append(&mut self, recs: &[AuditRecord]) -> io::Result<()> {
        self.0.extend_from_slice(recs);
        Ok(())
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
    fn for_each(&self, f: &mut dyn FnMut(&AuditRecord) -> io::Result<()>) -> io::Result<()> {
        self.0.iter().try_for_each(f)
    }
}

/// File-backed [`AuditSegment`]: records framed as `len: u64 | crc32: u32 | payload`,
/// fsynced on every append.
///
/// Memory bound: only a compact index is held in memory, one `(revision, offset)`
/// pair (16 bytes) per record; record bodies stay on disk. `open` streams the file
/// one frame at a time to validate it and build the index, and a query reads only
/// the frames whose revision falls in the query range, one record at a time, so
/// peak memory is the index plus the matching records the caller asked for.
pub struct FileAudit {
    file: File,
    path: PathBuf,
    index: Vec<(Revision, u64)>,
    end: u64,
}

fn corrupt() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "corrupt audit record")
}

fn decode(payload: &[u8]) -> io::Result<AuditRecord> {
    let mut pr = Reader(payload);
    AuditRecord::read_segment(&mut pr)
        .filter(|_| pr.end().is_some())
        .ok_or_else(corrupt)
}

impl FileAudit {
    /// Open or create the segment at `path`. A torn final record (a crash mid-append) is
    /// truncated; a bad record followed by more data is reported as corruption.
    pub fn open(path: impl AsRef<Path>) -> io::Result<FileAudit> {
        let path = path.as_ref();
        let mut index = Vec::new();
        let mut pos: u64 = 0;
        match File::open(path) {
            Ok(mut f) => {
                let file_len = f.metadata()?.len();
                // Stream frame by frame with the same torn-tail/corruption
                // semantics scan_frames gives the WAL: a short header, a short
                // payload, or a bad CRC on the frame ending at EOF is a torn
                // tail; a bad CRC with more data after the frame is corruption.
                while pos < file_len {
                    let mut header = [0u8; 12];
                    if file_len - pos < header.len() as u64 {
                        break;
                    }
                    f.read_exact(&mut header)?;
                    let len = u64::from_be_bytes(header[..8].try_into().unwrap());
                    let crc = u32::from_be_bytes(header[8..].try_into().unwrap());
                    // A torn header can claim a length near u64::MAX; checked
                    // arithmetic keeps that a torn tail, not an overflow panic.
                    let Some(frame_end) = pos.checked_add(12).and_then(|p| p.checked_add(len))
                    else {
                        break;
                    };
                    if frame_end > file_len {
                        break;
                    }
                    let mut payload = vec![0u8; len as usize];
                    f.read_exact(&mut payload)?;
                    if crc32(&payload) != crc {
                        if frame_end < file_len {
                            return Err(corrupt());
                        }
                        break;
                    }
                    index.push((decode(&payload)?.revision, pos));
                    pos = frame_end;
                }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        file.set_len(pos)?;
        file.sync_all()?;
        crate::replica::sync_parent(path)?;
        Ok(FileAudit {
            file,
            path: path.to_path_buf(),
            index,
            end: pos,
        })
    }

    /// Read and decode the frame at `offset` from a freshly opened handle, so
    /// queries need no mutable borrow of the append handle.
    fn read_at(f: &mut File, offset: u64) -> io::Result<AuditRecord> {
        f.seek(SeekFrom::Start(offset))?;
        let mut header = [0u8; 12];
        f.read_exact(&mut header)?;
        let len = u64::from_be_bytes(header[..8].try_into().unwrap());
        let crc = u32::from_be_bytes(header[8..].try_into().unwrap());
        // Bound the claimed length against the file before allocating, so a
        // segment mutated after `open` is corruption, not a huge allocation.
        let file_len = f.metadata()?.len();
        let frame_end = offset
            .checked_add(12)
            .and_then(|p| p.checked_add(len))
            .ok_or_else(corrupt)?;
        if frame_end > file_len {
            return Err(corrupt());
        }
        let len = usize::try_from(len).map_err(|_| corrupt())?;
        let mut payload = vec![0u8; len];
        f.read_exact(&mut payload)?;
        if crc32(&payload) != crc {
            return Err(corrupt());
        }
        decode(&payload)
    }
}

impl AuditSegment for FileAudit {
    fn append(&mut self, recs: &[AuditRecord]) -> io::Result<()> {
        let mut w = Writer::default();
        let mut offsets = Vec::with_capacity(recs.len());
        for rec in recs {
            offsets.push((rec.revision, self.end + w.0.len() as u64));
            let mut p = Writer::default();
            rec.write(&mut p);
            write_frame(&mut w, &p.0, Framing::Plain);
        }
        self.file.write_all(&w.0)?;
        self.file.sync_data()?;
        self.end += w.0.len() as u64;
        self.index.extend(offsets);
        Ok(())
    }
    fn last_revision(&self) -> Revision {
        self.index.last().map_or(0, |&(rev, _)| rev)
    }
    fn len(&self) -> u64 {
        self.index.len() as u64
    }
    fn query(&self, q: &AuditQuery) -> io::Result<Vec<AuditRecord>> {
        let from = self
            .index
            .partition_point(|&(rev, _)| rev < *q.revisions.start());
        let to = self
            .index
            .partition_point(|&(rev, _)| rev <= *q.revisions.end());
        let mut out = Vec::new();
        if from < to {
            let mut f = File::open(&self.path)?;
            for &(_, offset) in &self.index[from..to] {
                let rec = Self::read_at(&mut f, offset)?;
                if q.matches(&rec) {
                    out.push(rec);
                }
            }
        }
        Ok(out)
    }
    fn for_each(&self, f: &mut dyn FnMut(&AuditRecord) -> io::Result<()>) -> io::Result<()> {
        if self.index.is_empty() {
            return Ok(());
        }
        let mut file = File::open(&self.path)?;
        for &(_, offset) in &self.index {
            f(&Self::read_at(&mut file, offset)?)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all(seg: &FileAudit) -> Vec<AuditRecord> {
        seg.query(&AuditQuery::default()).unwrap()
    }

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
        assert_eq!(all(&FileAudit::open(&p).unwrap()), want);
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
        assert_eq!(all(&FileAudit::open(&p).unwrap()), want);
        let good = std::fs::read(&p).unwrap();

        // Torn tail: a frame whose claimed length runs past the end of the file.
        let mut torn = good.clone();
        torn.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 90, 1, 2, 3, 4, 5]);
        std::fs::write(&p, &torn).unwrap();
        let mut f = FileAudit::open(&p).unwrap();
        assert_eq!(all(&f), want);
        assert_eq!(std::fs::read(&p).unwrap(), good, "tail truncated");
        f.append(&[rec(4, "d")]).unwrap();
        assert_eq!(FileAudit::open(&p).unwrap().len(), 4);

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
        assert!(FileAudit::open(&p).unwrap().is_empty());
    }

    #[test]
    fn file_audit_open_truncates_a_header_claiming_a_huge_length() {
        let dir = std::env::temp_dir().join(format!("fleetr-audit-huge-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("audit");
        let _ = std::fs::remove_file(&p);
        let want = vec![rec(1, "a")];
        FileAudit::open(&p).unwrap().append(&want).unwrap();
        let good = std::fs::read(&p).unwrap();

        // A torn final header claiming len = u64::MAX must not overflow the
        // frame-end computation; it is a torn tail like any short frame.
        let mut torn = good.clone();
        torn.extend_from_slice(&u64::MAX.to_be_bytes());
        torn.extend_from_slice(&0u32.to_be_bytes());
        torn.extend_from_slice(&[0u8; 8]);
        std::fs::write(&p, &torn).unwrap();
        let mut f = FileAudit::open(&p).unwrap();
        assert_eq!(all(&f), want, "good records survive");
        assert_eq!(std::fs::read(&p).unwrap(), good, "tail truncated");
        f.append(&[rec(2, "b")]).unwrap();
        assert_eq!(FileAudit::open(&p).unwrap().len(), 2);

        // A segment mutated after open to claim a huge length is corruption
        // on query, not a huge allocation.
        let f = FileAudit::open(&p).unwrap();
        let mut mutated = std::fs::read(&p).unwrap();
        mutated[..8].copy_from_slice(&u64::MAX.to_be_bytes());
        std::fs::write(&p, &mutated).unwrap();
        assert_eq!(
            f.query(&AuditQuery::default()).err().map(|e| e.kind()),
            Some(io::ErrorKind::InvalidData)
        );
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
        let records = all(&FileAudit::open(&p).unwrap());
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].actor, "alice");
        assert_eq!(records[0].denial, None);
    }

    #[test]
    fn file_audit_query_returns_only_the_requested_revision_range() {
        let dir = std::env::temp_dir().join(format!("fleetr-audit-range-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("audit");
        let _ = std::fs::remove_file(&p);
        let want: Vec<_> = (1..=6)
            .map(|r| rec(r, if r % 2 == 0 { "even" } else { "odd" }))
            .collect();
        {
            let mut f = FileAudit::open(&p).unwrap();
            f.append(&want).unwrap();
            assert_eq!(f.last_revision(), 6);
            assert_eq!(f.len(), 6);
        }
        // Reopen: the index is rebuilt from disk, no records() slice exists.
        let f = FileAudit::open(&p).unwrap();
        let q = AuditQuery {
            revisions: 2..=4,
            ..AuditQuery::default()
        };
        assert_eq!(f.query(&q).unwrap(), want[1..4]);
        // A range outside the segment, and an inverted range, match nothing.
        let q = AuditQuery {
            revisions: 7..=9,
            ..AuditQuery::default()
        };
        assert!(f.query(&q).unwrap().is_empty());
        let (hi, lo) = (4, 2);
        let q = AuditQuery {
            revisions: hi..=lo,
            ..AuditQuery::default()
        };
        assert!(f.query(&q).unwrap().is_empty());
        // Other filters still apply within the range.
        let q = AuditQuery {
            revisions: 1..=6,
            actor: Some("even".into()),
            ..AuditQuery::default()
        };
        let got = f.query(&q).unwrap();
        assert_eq!(
            got.iter().map(|r| r.revision).collect::<Vec<_>>(),
            vec![2, 4, 6]
        );
        // for_each streams everything in order (snapshot shipping path).
        let mut streamed = Vec::new();
        f.for_each(&mut |r| {
            streamed.push(r.clone());
            Ok(())
        })
        .unwrap();
        assert_eq!(streamed, want);
        // MemAudit answers the same range query.
        let mut mem = MemAudit::default();
        mem.append(&want).unwrap();
        let q = AuditQuery {
            revisions: 2..=4,
            ..AuditQuery::default()
        };
        assert_eq!(mem.query(&q).unwrap(), want[1..4]);
        assert_eq!(mem.last_revision(), 6);
    }
}
