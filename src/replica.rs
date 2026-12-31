//! A store replicated through Raft.
//!
//! [`Replica`] is the Raft host for one node: it encodes [`Command`]s as
//! Raft entries, persists Raft state through a [`Wal`], applies committed
//! entries to the MVCC [`Store`] in log order, and uses [`Store::to_bytes`]
//! as the Raft snapshot image. Because every node applies the same committed
//! entries to a deterministic state machine, every node reaches the same
//! state. The replica does no networking and reads no clock: the host feeds
//! it ticks and peer messages and sends the messages it returns.
//!
//! The Raft log is the WAL: there is no separate store log.
//!
//! Before a committed compaction is applied, the audit records it would drop are appended
//! to the replica's [`AuditSegment`], so [`Replica::audit`] keeps answering for them.
//!
//! The Raft snapshot image is the store image followed by the archived audit records, so a
//! node that installs a snapshot taken after a compaction gets the records it lacks and
//! answers audit queries like the leader. Installing merges only the records the
//! receiver segment does not already hold (deduplicated by `(revision, key)`, since a
//! multi-key Txn writes several records at one revision), so a receiver that already
//! holds part of the archive is not duplicated, and installing the same image twice
//! is a no-op for the segment.
//!
//! The image is not trimmed to the receiver: it is encoded once, in [`Replica::compact`],
//! before any receiver is known, the same image is stored in the WAL (where it restores a
//! lost segment on restart) and `fleetr-raft` chunks that one image to whichever peer
//! lags. The Raft messages carry no receiver audit watermark, so the leader cannot learn
//! which records a given receiver already holds; trimming per receiver would need a
//! `fleetr-raft` protocol change (a watermark in the append/snapshot responses plus
//! per-peer snapshot encoding), which is out of this crate's scope. Instead the transfer
//! is streamed in bounded chunks: `fleetr-raft` sends the image as
//! `SnapshotChunk` messages of at most `SNAPSHOT_CHUNK_BYTES` with a bounded in-flight
//! window, encoding streams records out of the segment one at a time, and installing
//! validates then merges them in bounded batches, so neither message size nor the record
//! working set grows with the archive. Hypothesis: total transferred bytes still grow
//! with the archive, which matters only once segments reach sizes where re-shipping them
//! to a mostly caught-up peer dominates recovery time; verify by measuring snapshot
//! install time against segment size before paying for the protocol change.

use crate::codec::{scan_frames, write_frame, Framing, Reader, Writer};
use crate::{AuditQuery, AuditRecord, AuditSegment, Command, Error, MemAudit, Revision, Store};
use fleetr_raft::{
    Config, Entry, HardState, Index, Input, Membership, Message, Node, ReadState, Snapshot,
};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// Durable Raft state, following the host contract of [`fleetr_raft`].
/// Every method must be durable when it returns.
pub trait Wal {
    /// Hard state, snapshot, and the entries right after the snapshot.
    fn load(&self) -> (HardState, Option<Snapshot>, Vec<Entry>);
    fn save_snapshot(&mut self, s: &Snapshot) -> io::Result<()>;
    fn save_hard_state(&mut self, hs: HardState) -> io::Result<()>;
    /// Write each entry at its index, discarding stored entries at or after it.
    fn append(&mut self, entries: &[Entry]) -> io::Result<()>;
}

/// In-memory [`Wal`]; survives a simulated crash when the host keeps it.
#[derive(Clone, Debug, Default)]
pub struct MemWal {
    hs: HardState,
    snap: Option<Snapshot>,
    /// Entries after `snap`.
    log: Vec<Entry>,
}

impl MemWal {
    fn base(&self) -> Index {
        self.snap.as_ref().map_or(0, |s| s.index)
    }
}

impl Wal for MemWal {
    fn load(&self) -> (HardState, Option<Snapshot>, Vec<Entry>) {
        (self.hs, self.snap.clone(), self.log.clone())
    }
    fn save_snapshot(&mut self, s: &Snapshot) -> io::Result<()> {
        // Keep the suffix only if the stored entry at the snapshot index has its term.
        let k = s.index.checked_sub(self.base() + 1).map(|k| k as usize);
        match k {
            Some(k) if self.log.get(k).map(|e| e.term) == Some(s.term) => {
                self.log.drain(..=k);
            }
            _ => self.log.clear(),
        }
        self.snap = Some(s.clone());
        Ok(())
    }
    fn save_hard_state(&mut self, hs: HardState) -> io::Result<()> {
        self.hs = hs;
        Ok(())
    }
    fn append(&mut self, entries: &[Entry]) -> io::Result<()> {
        for e in entries {
            self.log.truncate((e.index - self.base() - 1) as usize);
            self.log.push(e.clone());
        }
        Ok(())
    }
}

/// File-backed [`Wal`]: an append-only record file, fsynced on every write,
/// rewritten (write temp, fsync, rename) on every snapshot so it stays bounded.
/// The state is mirrored in a [`MemWal`].
///
/// On disk: an 8-byte magic header, then records framed as
/// `len: u64 | len_crc: u32 | crc32: u32 | payload` (see [`scan_frames`]), the extra
/// length CRC telling a corrupted length from a torn write. Files from before the
/// framing (no magic) are rejected with `InvalidData` rather than parsed or
/// truncated; the project has no deployed WALs to migrate (hypothesis: verify by
/// checking no cluster predating this change is still in use). The same applies
/// to `FLTRWAL1` files: version 2 adds the joint voter set to the membership
/// encoding (fleetr-project/fleetr-raft#16), so a version 1 WAL is rejected
/// rather than read with its joint state silently dropped.
pub struct FileWal {
    path: PathBuf,
    file: File,
    mem: MemWal,
}

const WAL_MAGIC: &[u8; 8] = b"FLTRWAL2";

const REC_HS: u8 = 1;
const REC_SNAP: u8 = 2;
const REC_ENTRY: u8 = 3;

/// fsync the parent directory of `path` so a newly created or renamed
/// directory entry survives power loss. A bare relative filename (empty
/// parent) is skipped.
pub(crate) fn sync_parent(path: &Path) -> io::Result<()> {
    match path.parent().filter(|d| !d.as_os_str().is_empty()) {
        Some(dir) => File::open(dir)?.sync_all(),
        None => Ok(()),
    }
}

impl FileWal {
    /// Open or create the WAL at `path`. A truncated final record (a crash
    /// mid-write) is discarded.
    pub fn open(path: impl AsRef<Path>) -> io::Result<FileWal> {
        let path = path.as_ref().to_path_buf();
        let mut buf = Vec::new();
        match File::open(&path) {
            Ok(mut f) => drop(f.read_to_end(&mut buf)?),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        // An empty file, or one torn inside the magic itself, is a fresh WAL.
        let fresh = WAL_MAGIC.starts_with(&buf);
        if !fresh && !buf.starts_with(WAL_MAGIC) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not a WAL file (missing magic header; old unchecksummed format?)",
            ));
        }
        let mut mem = MemWal::default();
        let mut good = if fresh { 0 } else { WAL_MAGIC.len() };
        if !fresh {
            let (frames, used) = scan_frames(&buf[good..], "WAL", Framing::LenChecked)?;
            for rec in frames {
                apply_record(&mut mem, rec).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "corrupt WAL record")
                })?;
            }
            good += used;
        }
        let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
        file.set_len(good as u64)?;
        if good == 0 {
            file.write_all(WAL_MAGIC)?;
        }
        file.sync_all()?;
        // fsyncing the file does not make its directory entry durable.
        sync_parent(&path)?;
        Ok(FileWal { path, file, mem })
    }

    /// The file this WAL is stored in.
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn write(&mut self, recs: &[Vec<u8>]) -> io::Result<()> {
        let mut w = Writer::default();
        for r in recs {
            write_frame(&mut w, r, Framing::LenChecked);
        }
        self.file.write_all(&w.0)?;
        self.file.sync_data()
    }
}

fn apply_record(mem: &mut MemWal, rec: &[u8]) -> Option<()> {
    let mut r = Reader(rec);
    match r.u8()? {
        REC_HS => {
            let term = r.u64()?;
            let voted_for = match r.u8()? {
                0 => None,
                _ => Some(r.u64()?),
            };
            mem.hs = HardState { term, voted_for };
        }
        REC_SNAP => {
            let s = Snapshot {
                index: r.u64()?,
                term: r.u64()?,
                membership: read_membership(&mut r)?,
                data: r.bytes()?,
            };
            mem.save_snapshot(&s).ok()?;
        }
        REC_ENTRY => {
            let e = read_entry(&mut r)?;
            // A record that does not extend the stored log is corrupt.
            if e.index <= mem.base() || e.index > mem.base() + mem.log.len() as Index + 1 {
                return None;
            }
            mem.append(&[e]).ok()?;
        }
        _ => return None,
    }
    r.end()
}

fn hs_record(hs: HardState) -> Vec<u8> {
    let mut w = Writer::default();
    w.u8(REC_HS);
    w.u64(hs.term);
    match hs.voted_for {
        None => w.u8(0),
        Some(id) => {
            w.u8(1);
            w.u64(id);
        }
    }
    w.0
}

fn snap_record(s: &Snapshot) -> Vec<u8> {
    let mut w = Writer::default();
    w.u8(REC_SNAP);
    w.u64(s.index);
    w.u64(s.term);
    write_membership(&mut w, &s.membership);
    w.bytes(&s.data);
    w.0
}

fn entry_record(e: &Entry) -> Vec<u8> {
    let mut w = Writer::default();
    w.u8(REC_ENTRY);
    w.u64(e.term);
    w.u64(e.index);
    w.bytes(&e.data);
    match &e.conf {
        None => w.u8(0),
        Some(m) => {
            w.u8(1);
            write_membership(&mut w, m);
        }
    }
    w.0
}

fn read_entry(r: &mut Reader) -> Option<Entry> {
    Some(Entry {
        term: r.u64()?,
        index: r.u64()?,
        data: r.bytes()?,
        conf: match r.u8()? {
            0 => None,
            1 => Some(read_membership(r)?),
            _ => return None,
        },
    })
}

fn write_membership(w: &mut Writer, m: &Membership) {
    for set in [&m.voters, &m.learners] {
        w.u64(set.len() as u64);
        set.iter().for_each(|&id| w.u64(id));
    }
    // Joint voter set: flag, then the set when joint.
    match &m.new_voters {
        None => w.u8(0),
        Some(new) => {
            w.u8(1);
            w.u64(new.len() as u64);
            new.iter().for_each(|&id| w.u64(id));
        }
    }
}

fn read_membership(r: &mut Reader) -> Option<Membership> {
    let mut m = Membership::default();
    for set in [&mut m.voters, &mut m.learners] {
        for _ in 0..r.u64()? {
            set.insert(r.u64()?);
        }
    }
    m.new_voters = match r.u8()? {
        0 => None,
        1 => {
            let mut new = std::collections::BTreeSet::new();
            for _ in 0..r.u64()? {
                new.insert(r.u64()?);
            }
            Some(new)
        }
        _ => return None,
    };
    Some(m)
}

impl Wal for FileWal {
    fn load(&self) -> (HardState, Option<Snapshot>, Vec<Entry>) {
        self.mem.load()
    }
    fn save_snapshot(&mut self, s: &Snapshot) -> io::Result<()> {
        // Build the next state on a copy: the mirror must never claim state the file
        // does not have.
        let mut next = self.mem.clone();
        next.save_snapshot(s)?;
        let mut recs = vec![hs_record(next.hs), snap_record(s)];
        recs.extend(next.log.iter().map(entry_record));
        let mut w = Writer(WAL_MAGIC.to_vec());
        recs.iter()
            .for_each(|r| write_frame(&mut w, r, Framing::LenChecked));
        let tmp = self.path.with_extension("tmp");
        let mut f = File::create(&tmp)?;
        f.write_all(&w.0)?;
        f.sync_all()?;
        fs::rename(&tmp, &self.path)?;
        // The rename made the new content the file's content, so the mirror follows it
        // even if the directory sync or the reopen below fails.
        self.mem = next;
        sync_parent(&self.path)?;
        self.file = OpenOptions::new().append(true).open(&self.path)?;
        Ok(())
    }
    fn save_hard_state(&mut self, hs: HardState) -> io::Result<()> {
        // File first, mirror second: a failed write leaves the mirror unchanged.
        self.write(&[hs_record(hs)])?;
        self.mem.save_hard_state(hs)
    }
    fn append(&mut self, entries: &[Entry]) -> io::Result<()> {
        self.write(&entries.iter().map(entry_record).collect::<Vec<_>>())?;
        self.mem.append(entries)
    }
}

/// What one [`Replica::step`] produced for the host.
#[derive(Debug, Default)]
pub struct Ready {
    /// Send these to their peers (they may be dropped or reordered).
    pub messages: Vec<Message>,
    /// Log index of an accepted proposal; `None` if this node is not leader.
    pub proposed: Option<Index>,
    /// Result of each command applied in this step, by Raft log index.
    pub results: Vec<(Index, Result<Revision, Error>)>,
    /// ReadIndex outcomes; the store has already applied every returned index.
    pub reads: Vec<ReadState>,
    /// The store was replaced by a snapshot received from the leader.
    pub installed_snapshot: bool,
}

/// One store replica: a Raft [`Node`], its [`Wal`], the MVCC [`Store`] and the
/// [`AuditSegment`] that keeps audit records of compacted revisions.
pub struct Replica<W: Wal, A: AuditSegment = MemAudit> {
    node: Node,
    store: Store,
    wal: W,
    audit: A,
    /// Highest log index reflected in `store`.
    applied: Index,
    /// Set by the first IO error from `step`; see [`Replica::step`].
    failed: bool,
}

impl<W: Wal> Replica<W> {
    /// [`Replica::open_with_audit`] with an in-memory audit segment.
    pub fn open(cfg: Config, wal: W) -> io::Result<Self> {
        Self::open_with_audit(cfg, wal, MemAudit::default())
    }
}

impl<W: Wal, A: AuditSegment> Replica<W, A> {
    /// Start from whatever `wal` and `audit` hold (empty for a fresh node). Committed
    /// entries after the snapshot are re-applied once the node learns the
    /// commit index.
    pub fn open_with_audit(cfg: Config, wal: W, audit: A) -> io::Result<Self> {
        let (hs, snap, log) = wal.load();
        let mut audit = audit;
        let (store, applied) = match &snap {
            Some(s) => {
                // The segment can be shorter than the snapshot's archive (for example a
                // segment file lost or replaced while the WAL survived); the image is the
                // source of the missing records.
                let store = install_image(&s.data, &mut audit)?;
                (store, s.index)
            }
            None => (Store::new(), 0),
        };
        Ok(Replica {
            node: Node::restore(cfg, hs, snap, log),
            store,
            wal,
            audit,
            applied,
            failed: false,
        })
    }

    pub fn node(&self) -> &Node {
        &self.node
    }
    pub fn store(&self) -> &Store {
        &self.store
    }
    pub fn applied(&self) -> Index {
        self.applied
    }
    /// Give the WAL back, e.g. to reopen after a simulated crash.
    pub fn into_wal(self) -> W {
        self.wal
    }
    /// Give the WAL and the audit segment back.
    pub fn into_parts(self) -> (W, A) {
        (self.wal, self.audit)
    }

    /// Audit records matching `q`, archived and live, in revision order. Only the
    /// archived records inside `q`'s revision range are read from the segment.
    pub fn audit(&self, q: &AuditQuery) -> io::Result<Vec<AuditRecord>> {
        let archived =
            crate::audit::archived_in_range(&self.audit, self.store.compacted_revision(), q)?;
        Ok(self.store.audit(&archived, q))
    }

    /// Propose a store command; see [`Ready::proposed`].
    pub fn propose(&mut self, cmd: &Command) -> io::Result<Ready> {
        self.step(Input::Propose(cmd.encode()))
    }

    /// Snapshot the store at the applied index and compact the Raft log.
    pub fn compact(&mut self) -> io::Result<Ready> {
        let (index, data) = (self.applied, encode_image(&self.store, &self.audit)?);
        self.step(Input::Compact { index, data })
    }

    /// Feed one input to Raft and carry out the host contract: persist, then
    /// return messages, then apply committed entries.
    ///
    /// Fail-stop: the Raft node is advanced before anything is persisted, so after an IO
    /// error the in-memory state may be ahead of what is durable. The first error
    /// poisons the replica: every later `step`, `propose` and `compact` returns an error
    /// at once, touching neither the node, the store, the WAL nor the audit segment, and
    /// emitting no messages. Drop the replica and reopen it from its WAL and audit
    /// segment ([`Replica::into_parts`], [`Replica::into_wal`]) to recover.
    pub fn step(&mut self, input: Input) -> io::Result<Ready> {
        if self.failed {
            return Err(io::Error::other(
                "replica failed after an IO error; reopen it from its WAL and audit segment",
            ));
        }
        let r = self.step_inner(input);
        self.failed = r.is_err();
        r
    }

    fn step_inner(&mut self, input: Input) -> io::Result<Ready> {
        let out = self.node.step(input);
        let mut ready = Ready {
            proposed: out.proposed,
            ..Ready::default()
        };
        if let Some(s) = out.snapshot {
            let installed = if s.index > self.applied {
                // Archive first: if we crash before the WAL has the snapshot, the extra
                // records are skipped later by the revision check.
                Some(install_image(&s.data, &mut self.audit)?)
            } else {
                None
            };
            self.wal.save_snapshot(&s)?;
            if let Some(store) = installed {
                self.store = store;
                self.applied = s.index;
                ready.installed_snapshot = true;
            }
        }
        if let Some(hs) = out.hard_state {
            self.wal.save_hard_state(hs)?;
        }
        if !out.persist.is_empty() {
            self.wal.append(&out.persist)?;
        }
        ready.messages = out.messages;
        for e in out.apply {
            if e.conf.is_some() || e.data.is_empty() {
                self.applied = e.index;
                continue;
            }
            // An undecodable payload was not proposed through `propose`; every
            // node skips it the same way, so state stays identical.
            if let Some(cmd) = Command::decode(&e.data) {
                // Archive before applying: a crash in between re-applies the entry, and
                // the segment tail check keeps the re-archive from duplicating records
                // (or losing the rest of a revision the segment ends in the middle of).
                let recs = crate::audit::to_archive(&self.store, &cmd, &self.audit)?;
                if !recs.is_empty() {
                    self.audit.append(&recs)?;
                }
                ready.results.push((e.index, self.store.apply(cmd)));
            }
            // Only after the entry is reflected in the store (or skipped): a failed audit
            // append above must not mark it applied.
            self.applied = e.index;
        }
        ready.reads = out.reads;
        Ok(ready)
    }
}

/// Snapshot image: the store image, then the archived record count, then the records
/// streamed one at a time from the segment. The format is unchanged from the first
/// version of this encoding, so an image written by an older build still installs.
fn encode_image<A: AuditSegment>(store: &Store, archived: &A) -> io::Result<Vec<u8>> {
    let mut w = Writer::default();
    w.bytes(&store.to_bytes());
    w.u64(archived.len());
    archived.for_each(&mut |r| {
        r.write(&mut w);
        Ok(())
    })?;
    Ok(w.0)
}

/// Records merged into the segment per `append` during install: bounds the record
/// working set (and, for a file segment, the fsync count) whatever the archive size.
const INSTALL_BATCH: usize = 128;

/// Decode a snapshot image and merge its archived records into `audit`, returning the
/// store. Only records the segment does not already hold are appended, so a receiver
/// that already holds part of the archive keeps exactly one copy of each record and
/// installing the same image twice does not duplicate anything. Deduplication is by
/// `(revision, key)`: a multi-key `Txn` writes several records at one revision, and
/// a receiver segment can end mid-revision, so its last revision alone does not say
/// which of that revision's records it holds.
///
/// Two passes over the record bytes: the first validates that every record parses,
/// revisions do not decrease (every writer of a segment appends in revision order;
/// several records may share a revision), and no `(revision, key)` repeats, so a
/// corrupt image merges nothing; the second streams the missing records into the
/// segment in [`INSTALL_BATCH`] batches instead of materializing the archive. The
/// validation set holds only the current revision's keys, so its size is bounded by
/// one write's key count, not by the archive.
fn install_image<A: AuditSegment>(data: &[u8], audit: &mut A) -> io::Result<Store> {
    let corrupt = || io::Error::new(io::ErrorKind::InvalidData, "corrupt store snapshot");
    let mut r = Reader(data);
    let store = Store::from_bytes(&r.bytes().ok_or_else(corrupt)?).ok_or_else(corrupt)?;
    let count = r.u64().ok_or_else(corrupt)?;
    let records = r.0;
    let mut prev = 0;
    let mut keys_at_prev = std::collections::BTreeSet::new();
    for _ in 0..count {
        let rec = AuditRecord::read(&mut r).ok_or_else(corrupt)?;
        if rec.revision == 0 || rec.revision < prev {
            return Err(corrupt());
        }
        if rec.revision > prev {
            keys_at_prev.clear();
            prev = rec.revision;
        }
        if !keys_at_prev.insert(rec.key) {
            return Err(corrupt());
        }
    }
    r.end().ok_or_else(corrupt)?;

    let (last, held_at_last) = crate::audit::tail_keys(audit)?;
    let mut r = Reader(records);
    let mut batch: Vec<AuditRecord> = Vec::with_capacity(INSTALL_BATCH);
    for _ in 0..count {
        // Validated above; a parse failure here cannot happen on the same bytes.
        let rec = AuditRecord::read(&mut r).ok_or_else(corrupt)?;
        if rec.revision < last || (rec.revision == last && held_at_last.contains(&rec.key)) {
            continue;
        }
        batch.push(rec);
        if batch.len() == INSTALL_BATCH {
            audit.append(&batch)?;
            batch.clear();
        }
    }
    if !batch.is_empty() {
        audit.append(&batch)?;
    }
    Ok(store)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn entry(term: u64, index: u64, data: &[u8]) -> Entry {
        Entry {
            term,
            index,
            data: data.to_vec(),
            conf: None,
        }
    }

    fn tmp_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("fleetr-store-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        let _ = fs::remove_file(&p);
        p
    }

    #[test]
    fn mem_wal_follows_host_contract() {
        let mut w = MemWal::default();
        w.append(&[entry(1, 1, b"a"), entry(1, 2, b"b"), entry(1, 3, b"c")])
            .unwrap();
        // Overwrite from index 2 discards the old suffix.
        w.append(&[entry(2, 2, b"x")]).unwrap();
        assert_eq!(w.load().2, vec![entry(1, 1, b"a"), entry(2, 2, b"x")]);
        // Snapshot matching the stored term keeps the suffix after it.
        w.append(&[entry(2, 3, b"y")]).unwrap();
        let snap = |index, term| Snapshot {
            index,
            term,
            ..Snapshot::default()
        };
        w.save_snapshot(&snap(2, 2)).unwrap();
        assert_eq!(w.load().2, vec![entry(2, 3, b"y")]);
        // A snapshot that conflicts with the stored log discards it.
        w.save_snapshot(&snap(3, 9)).unwrap();
        assert!(w.load().2.is_empty());
        assert_eq!(w.load().1.unwrap().index, 3);
    }

    #[test]
    fn snapshot_with_conflicting_term_drops_whole_suffix() {
        let log: Vec<Entry> = (1..=5).map(|i| entry(1, i, b"v")).collect();
        let snap = |index, term| Snapshot {
            index,
            term,
            ..Snapshot::default()
        };
        let p = tmp_path("conflicting-snapshot");
        let mut mem = MemWal::default();
        let mut file = FileWal::open(&p).unwrap();
        for w in [&mut mem as &mut dyn Wal, &mut file as &mut dyn Wal] {
            w.append(&log).unwrap();
            // Index 2 is inside the log, but its stored term is 1, not 9:
            // entries 3..=5 must go too, not only the prefix.
            w.save_snapshot(&snap(2, 9)).unwrap();
            let (_, s, entries) = w.load();
            assert_eq!(s.unwrap().index, 2);
            assert!(entries.is_empty(), "suffix kept: {entries:?}");
        }
        let (_, s, entries) = FileWal::open(&p).unwrap().load();
        assert_eq!((s.unwrap().index, entries.len()), (2, 0));

        // Control: a matching term keeps exactly the entries after the snapshot.
        let mut mem = MemWal::default();
        mem.append(&log).unwrap();
        mem.save_snapshot(&snap(2, 1)).unwrap();
        assert_eq!(mem.load().2, log[2..].to_vec());
    }

    #[test]
    fn file_wal_reopens_to_the_same_state_and_drops_a_torn_tail() {
        let p = tmp_path("wal");
        // Joint, so the reopen below covers the new voter set in both the
        // entry and snapshot membership encodings.
        let conf = Membership {
            voters: BTreeSet::from([1, 2]),
            learners: BTreeSet::from([3]),
            new_voters: Some(BTreeSet::from([2, 4])),
        };
        let mut want = MemWal::default();
        {
            let mut w = FileWal::open(&p).unwrap();
            let hs = HardState {
                term: 3,
                voted_for: Some(2),
            };
            let ops = |w: &mut dyn Wal| {
                w.save_hard_state(hs).unwrap();
                w.append(&[entry(1, 1, b"a"), entry(1, 2, b"b")]).unwrap();
                w.append(&[Entry {
                    conf: Some(conf.clone()),
                    ..entry(3, 2, b"")
                }])
                .unwrap();
                w.save_snapshot(&Snapshot {
                    index: 1,
                    term: 1,
                    membership: conf.clone(),
                    data: b"img".to_vec(),
                })
                .unwrap();
                w.append(&[entry(3, 3, b"c")]).unwrap();
            };
            ops(&mut w);
            ops(&mut want);
        }
        let reopened = FileWal::open(&p).unwrap();
        assert_eq!(reopened.load(), want.load());
        assert_eq!(reopened.load().2.len(), 2);

        // Simulate a crash in the middle of appending a record.
        let len = fs::metadata(&p).unwrap().len();
        let mut f = OpenOptions::new().append(true).open(&p).unwrap();
        f.write_all(&[0, 0, 0, 0, 0, 0, 0, 40, REC_ENTRY, 0])
            .unwrap();
        drop(f);
        let mut reopened = FileWal::open(&p).unwrap();
        assert_eq!(reopened.load(), want.load());
        assert_eq!(fs::metadata(&p).unwrap().len(), len, "tail truncated");
        reopened.append(&[entry(3, 4, b"d")]).unwrap();
        assert_eq!(FileWal::open(&p).unwrap().load().2.len(), 3);
    }

    #[test]
    fn file_wal_rejects_version_1_magic() {
        // A FLTRWAL1 file predates the joint membership encoding; opening it
        // must fail loudly instead of dropping joint state.
        let p = tmp_path("wal-v1");
        fs::write(&p, b"FLTRWAL1").unwrap();
        let err = FileWal::open(&p).err().expect("v1 WAL rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    /// Write a WAL of several records; returns the file bytes, the byte offset at which
    /// each record's frame starts, and the state after every record (index 0 = empty).
    fn sample_wal(name: &str) -> (PathBuf, Vec<u8>, Vec<usize>, Vec<LoadedState>) {
        let p = tmp_path(name);
        let mut w = FileWal::open(&p).unwrap();
        let mut starts = Vec::new();
        let mut states = vec![w.load()];
        let mut step = |w: &mut FileWal, f: &dyn Fn(&mut FileWal)| {
            starts.push(fs::metadata(&p).unwrap().len() as usize);
            f(w);
            states.push(w.load());
        };
        step(&mut w, &|w| {
            w.save_hard_state(HardState {
                term: 2,
                voted_for: Some(1),
            })
            .unwrap()
        });
        step(&mut w, &|w| w.append(&[entry(2, 1, b"aaaa")]).unwrap());
        step(&mut w, &|w| w.append(&[entry(2, 2, b"bbbb")]).unwrap());
        step(&mut w, &|w| {
            w.save_hard_state(HardState {
                term: 3,
                voted_for: None,
            })
            .unwrap()
        });
        step(&mut w, &|w| w.append(&[entry(3, 3, b"cccc")]).unwrap());
        drop(w);
        (p.clone(), fs::read(&p).unwrap(), starts, states)
    }

    type LoadedState = (HardState, Option<Snapshot>, Vec<Entry>);

    fn open_err_kind(p: &Path) -> Option<io::ErrorKind> {
        FileWal::open(p).err().map(|e| e.kind())
    }

    #[test]
    fn file_wal_payload_corruption_in_a_middle_record_is_an_error_not_a_truncation() {
        let (p, bytes, starts, _) = sample_wal("wal-flip-payload");
        let mut bad = bytes.clone();
        // A payload byte of record 2 (an entry), with valid records after it.
        bad[starts[2] + 16 + 3] ^= 0x40;
        fs::write(&p, &bad).unwrap();
        assert_eq!(open_err_kind(&p), Some(io::ErrorKind::InvalidData));
        assert_eq!(fs::read(&p).unwrap(), bad, "file must not be truncated");
    }

    #[test]
    fn file_wal_length_corruption_overrunning_into_later_records_is_an_error() {
        let (p, bytes, starts, _) = sample_wal("wal-flip-len");
        let mut bad = bytes.clone();
        // Low byte of the u64 length of record 1: claims a longer record that still
        // ends inside the file, swallowing the records after it.
        bad[starts[1] + 7] ^= 0x05;
        fs::write(&p, &bad).unwrap();
        assert_eq!(open_err_kind(&p), Some(io::ErrorKind::InvalidData));
        assert_eq!(fs::read(&p).unwrap(), bad, "file must not be truncated");
        // Length shrunk below the real size: the next frame starts mid-payload.
        let mut bad = bytes;
        bad[starts[1] + 7] ^= 0x01;
        fs::write(&p, &bad).unwrap();
        assert_eq!(open_err_kind(&p), Some(io::ErrorKind::InvalidData));
    }

    #[test]
    fn file_wal_torn_or_corrupt_final_record_is_truncated_and_earlier_state_kept() {
        let (p, bytes, starts, states) = sample_wal("wal-torn");
        let last = *starts.last().unwrap();
        // Cut inside the last (entry) record, and corrupt only its payload.
        // Short header (15 bytes) and complete header with a short payload (20 bytes).
        let cuts: Vec<Vec<u8>> = [last + 15, last + 20]
            .iter()
            .map(|&n| bytes[..n].to_vec())
            .collect();
        let mut flipped = bytes.clone();
        *flipped.last_mut().unwrap() ^= 0xFF;
        for img in cuts.into_iter().chain([flipped]) {
            fs::write(&p, &img).unwrap();
            let w = FileWal::open(&p).unwrap();
            assert_eq!(w.load(), states[states.len() - 2]);
            assert_eq!(fs::metadata(&p).unwrap().len() as usize, last);
        }
        // Same with a HardState record as the torn tail, after valid entries.
        let mut hs_tail = bytes[..starts[4]].to_vec();
        hs_tail.truncate(starts[3] + 14);
        fs::write(&p, &hs_tail).unwrap();
        let w = FileWal::open(&p).unwrap();
        assert_eq!(w.load(), states[3]);
        assert_eq!(fs::metadata(&p).unwrap().len() as usize, starts[3]);
    }

    #[test]
    fn file_wal_rejects_an_old_format_file_without_touching_it() {
        let p = tmp_path("wal-old-format");
        // Old framing: `len: u64 | payload`, no magic, no CRC.
        let mut w = Writer::default();
        w.bytes(&hs_record(HardState {
            term: 9,
            voted_for: Some(4),
        }));
        fs::write(&p, &w.0).unwrap();
        assert_eq!(open_err_kind(&p), Some(io::ErrorKind::InvalidData));
        assert_eq!(fs::read(&p).unwrap(), w.0);
        // A file torn inside the magic is a fresh WAL.
        fs::write(&p, &WAL_MAGIC[..3]).unwrap();
        FileWal::open(&p).unwrap();
        assert_eq!(fs::read(&p).unwrap(), WAL_MAGIC);
    }

    #[test]
    fn file_wal_byte_flip_sweep_detects_every_flip_outside_the_final_record() {
        let (p, bytes, starts, states) = sample_wal("wal-sweep");
        let last = *starts.last().unwrap();
        for off in 0..bytes.len() {
            for mask in [0x01u8, 0x10, 0x80] {
                let mut bad = bytes.clone();
                bad[off] ^= mask;
                fs::write(&p, &bad).unwrap();
                let got = FileWal::open(&p);
                if off < last {
                    // Magic or a record that has valid records after it.
                    let e = got
                        .err()
                        .unwrap_or_else(|| panic!("flip at {off} accepted"));
                    assert_eq!(e.kind(), io::ErrorKind::InvalidData, "flip at {off}");
                    assert_eq!(fs::read(&p).unwrap(), bad, "flip at {off} truncated");
                } else if let Ok(w) = got {
                    // The final record may look torn, but then only it is dropped.
                    assert_eq!(w.load(), states[states.len() - 2], "flip at {off}");
                }
            }
        }
    }

    #[test]
    fn sync_parent_handles_bare_nested_and_missing_parents() {
        // A bare relative filename has an empty parent and is skipped.
        sync_parent(Path::new("wal")).unwrap();
        let nested = tmp_path("sync-parent").with_file_name("sync-parent-dir");
        fs::create_dir_all(&nested).unwrap();
        sync_parent(&nested.join("wal")).unwrap();
        // A failing directory sync must surface, not be swallowed.
        assert!(sync_parent(&nested.join("missing").join("wal")).is_err());
    }

    #[test]
    fn file_wal_opens_in_a_fresh_nested_dir_and_round_trips_hard_state() {
        let root = tmp_path("nested-wal").with_file_name("nested-wal-root");
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("a").join("b");
        fs::create_dir_all(&dir).unwrap();
        let p = dir.join("wal");
        let hs = HardState {
            term: 7,
            voted_for: Some(2),
        };
        let mut w = FileWal::open(&p).unwrap();
        w.save_hard_state(hs).unwrap();
        drop(w);
        assert_eq!(FileWal::open(&p).unwrap().load().0, hs);
        // The parent must exist; open does not create it.
        assert!(FileWal::open(root.join("nope").join("wal")).is_err());
    }

    #[test]
    fn file_wal_persists_hard_state_across_reopen() {
        let hs = |term, voted_for| HardState { term, voted_for };
        let p = tmp_path("hard-state");
        let mut w = FileWal::open(&p).unwrap();
        w.save_hard_state(hs(3, Some(2))).unwrap();
        w.append(&[entry(3, 1, b"a")]).unwrap();
        drop(w);
        // The vote must survive a restart, or the node could vote twice in term 3.
        assert_eq!(FileWal::open(&p).unwrap().load().0, hs(3, Some(2)));

        // The last save wins, including a cleared vote in a newer term.
        let mut w = FileWal::open(&p).unwrap();
        w.save_hard_state(hs(4, Some(1))).unwrap();
        w.save_hard_state(hs(5, None)).unwrap();
        drop(w);
        assert_eq!(FileWal::open(&p).unwrap().load().0, hs(5, None));

        // A hard state saved after a snapshot rewrite lands in the rewritten file.
        let mut w = FileWal::open(&p).unwrap();
        let snap = Snapshot {
            index: 1,
            term: 3,
            ..Snapshot::default()
        };
        w.save_snapshot(&snap).unwrap();
        w.save_hard_state(hs(6, Some(3))).unwrap();
        drop(w);
        let (loaded, s, _) = FileWal::open(&p).unwrap().load();
        assert_eq!(loaded, hs(6, Some(3)));
        assert_eq!(s.unwrap().index, 1);
        fs::remove_file(&p).unwrap();
    }

    #[test]
    fn single_node_replica_applies_and_recovers_from_wal() {
        let cfg = || Config {
            id: 1,
            voters: vec![1],
            election_ticks: 3,
            heartbeat_ticks: 1,
            seed: 1,
        };
        let mut r = Replica::open(cfg(), MemWal::default()).unwrap();
        while r.node().role() != fleetr_raft::Role::Leader {
            r.step(Input::Tick).unwrap();
        }
        let put = |v: &str| Command::Put {
            key: b"k".to_vec(),
            value: v.into(),
        };
        let ready = r.propose(&put("1")).unwrap();
        assert!(ready.proposed.is_some());
        assert_eq!(ready.results, vec![(ready.proposed.unwrap(), Ok(1))]);
        let snap_index = r.applied();
        assert_eq!(Some(snap_index), ready.proposed);
        r.compact().unwrap();
        r.propose(&put("2")).unwrap();
        let want = r.store().clone();
        // Restart: snapshot restores rev 1, the log replays rev 2.
        let mut r = Replica::open(cfg(), r.into_wal()).unwrap();
        assert_eq!(r.store().current_revision(), 1);
        // Right after reopen only the snapshot is applied; the log is replayed
        // once the node learns the commit index.
        assert_eq!(r.applied(), snap_index);
        while r.store() != &want {
            r.step(Input::Tick).unwrap();
        }
        assert!(r.node().role() == fleetr_raft::Role::Leader);
    }

    #[test]
    fn audit_queries_are_identical_before_and_after_compaction_and_restart() {
        use crate::{AuditQuery, FileAudit};
        let cfg = || Config {
            id: 1,
            voters: vec![1],
            election_ticks: 3,
            heartbeat_ticks: 1,
            seed: 1,
        };
        let path = tmp_path("audit");
        let mut r =
            Replica::open_with_audit(cfg(), MemWal::default(), FileAudit::open(&path).unwrap())
                .unwrap();
        while r.node().role() != fleetr_raft::Role::Leader {
            r.step(Input::Tick).unwrap();
        }
        for (i, actor) in ["alice", "bob", "alice", "carol"].into_iter().enumerate() {
            let cmd = Command::Audited {
                actor: actor.into(),
                reason: Some(format!("change {i}")),
                cmd: Box::new(Command::Stamped {
                    at_ms: 10 * i as u64,
                    cmd: Box::new(Command::Put {
                        key: format!("pods/{}", i % 2).into(),
                        value: b"v".to_vec(),
                    }),
                }),
            };
            r.propose(&cmd).unwrap();
        }
        let queries = [
            AuditQuery::default(),
            AuditQuery {
                actor: Some("alice".into()),
                ..AuditQuery::default()
            },
            AuditQuery {
                key_prefix: b"pods/1".to_vec(),
                time_ms: 0..=15,
                ..AuditQuery::default()
            },
            AuditQuery {
                revisions: 2..=3,
                ..AuditQuery::default()
            },
        ];
        let answers = |r: &Replica<MemWal, FileAudit>| {
            queries
                .iter()
                .map(|q| r.audit(q).unwrap())
                .collect::<Vec<_>>()
        };
        let before = answers(&r);
        assert_eq!(before[0].len(), 4);
        assert_eq!(before[1].len(), 2);
        assert_eq!(before[2].len(), 1);
        r.propose(&Command::Compact { rev: 4 }).unwrap();
        assert_eq!(r.store().compacted_revision(), 4);
        assert_eq!(r.audit.len(), 3, "revisions 1..=3 archived");
        assert_eq!(answers(&r), before);

        // Restart: the log replays the compaction; the segment on disk is not duplicated.
        let wal = r.into_wal();
        let mut r = Replica::open_with_audit(cfg(), wal, FileAudit::open(&path).unwrap()).unwrap();
        while r.store().compacted_revision() != 4 {
            r.step(Input::Tick).unwrap();
        }
        assert_eq!(FileAudit::open(&path).unwrap().len(), 3);
        assert_eq!(answers(&r), before);
    }

    type Node3 = Replica<MemWal, MemAudit>;

    /// Deliver messages among live replicas until the network is quiet; node `cut` is
    /// partitioned away (nothing to or from it is delivered). Returns the largest
    /// snapshot chunk payload delivered and how many chunks there were.
    fn pump(rs: &mut [Node3], cut: Option<u64>, ticks: usize) -> (usize, usize) {
        let mut queue: Vec<Message> = Vec::new();
        let (mut max_chunk, mut chunks) = (0, 0);
        for _ in 0..ticks {
            for r in rs.iter_mut() {
                queue.extend(r.step(Input::Tick).unwrap().messages);
            }
            while !queue.is_empty() {
                for m in std::mem::take(&mut queue) {
                    if Some(m.to) == cut || Some(m.from) == cut {
                        continue;
                    }
                    if let fleetr_raft::Body::SnapshotChunk(c) = &m.body {
                        max_chunk = max_chunk.max(c.data.len());
                        chunks += 1;
                    }
                    let r = rs.iter_mut().find(|r| r.node().id() == m.to).unwrap();
                    queue.extend(r.step(Input::Message(m)).unwrap().messages);
                }
            }
        }
        (max_chunk, chunks)
    }

    #[test]
    fn follower_that_installs_a_snapshot_answers_audit_like_the_leader() {
        let cfg = |id| Config {
            id,
            voters: vec![1, 2, 3],
            election_ticks: 10,
            heartbeat_ticks: 2,
            seed: id,
        };
        let mut rs: Vec<Node3> = (1..=3)
            .map(|id| Replica::open(cfg(id), MemWal::default()).unwrap())
            .collect();
        pump(&mut rs, None, 60);
        let leader = rs
            .iter()
            .position(|r| r.node().role() == fleetr_raft::Role::Leader)
            .expect("a leader");
        let cut = rs[(leader + 1) % 3].node().id();
        let audited = |i: u64| Command::Audited {
            actor: format!("actor{}", i % 2),
            reason: Some(format!("change {i}")),
            cmd: Box::new(Command::Stamped {
                at_ms: 10 * i,
                cmd: Box::new(Command::Put {
                    key: format!("pods/{i}").into(),
                    value: b"v".to_vec(),
                }),
            }),
        };
        // One write replicates to everyone before the partition.
        rs[leader].propose(&audited(0)).unwrap();
        pump(&mut rs, None, 5);
        // Writes and a compaction the cut-off follower misses, then a Raft snapshot
        // that removes those log entries.
        for i in 1..=4 {
            // Replication messages go out with the next tick inside `pump`.
            rs[leader].propose(&audited(i)).unwrap();
            pump(&mut rs, Some(cut), 3);
        }
        rs[leader].propose(&Command::Compact { rev: 5 }).unwrap();
        pump(&mut rs, Some(cut), 5);
        for r in rs.iter_mut().filter(|r| r.node().id() != cut) {
            r.compact().unwrap();
        }
        pump(&mut rs, Some(cut), 5);
        let fi = rs.iter().position(|r| r.node().id() == cut).unwrap();
        assert!(
            rs[fi].store().compacted_revision() < 5,
            "follower was cut off"
        );

        // Heal: the log is gone, so the follower must install the snapshot.
        pump(&mut rs, None, 60);
        assert_eq!(rs[fi].store().compacted_revision(), 5);
        let q = AuditQuery::default();
        let want = rs[leader].audit(&q).unwrap();
        assert_eq!(want.len(), 5);
        assert_eq!(rs[fi].audit(&q).unwrap(), want);

        // Restart the follower from its WAL and segment: still identical.
        let (wal, audit) = rs.remove(fi).into_parts();
        rs.insert(fi, Replica::open_with_audit(cfg(cut), wal, audit).unwrap());
        pump(&mut rs, None, 30);
        assert_eq!(rs[fi].audit(&q).unwrap(), want);

        // Restart with a lost segment: the snapshot image restores the archive, once.
        let (wal, _) = rs.remove(fi).into_parts();
        let r = Replica::open_with_audit(cfg(cut), wal, MemAudit::default()).unwrap();
        assert_eq!(r.audit(&q).unwrap(), want);
        let (wal, audit) = r.into_parts();
        assert_eq!(audit.len(), 4, "revisions 1..=4 archived once");
        // Reopening again with that segment does not duplicate anything.
        let r = Replica::open_with_audit(cfg(cut), wal, audit).unwrap();
        assert_eq!(r.audit(&q).unwrap(), want);
        assert_eq!(r.into_parts().1.len(), 4);
    }

    #[test]
    fn snapshot_image_install_merges_missing_records_once_and_rejects_corruption() {
        let rec = |revision: u64| AuditRecord {
            revision,
            key: format!("pods/{revision}").into(),
            op: crate::AuditOp::Put,
            actor: "alice".into(),
            reason: Some(format!("change {revision}")),
            time_ms: revision * 10,
            denial: None,
        };
        let want: Vec<_> = (1..=6).map(rec).collect();
        let mut full = MemAudit::default();
        full.append(&want).unwrap();
        let image = encode_image(&Store::new(), &full).unwrap();

        // A receiver that already holds part of the archive ends with exactly one
        // copy of every record, and installing the same image again adds nothing.
        let mut partial = MemAudit::default();
        partial.append(&want[..3]).unwrap();
        install_image(&image, &mut partial).unwrap();
        assert_eq!(partial.query(&AuditQuery::default()).unwrap(), want);
        install_image(&image, &mut partial).unwrap();
        assert_eq!(partial.len(), 6, "second install duplicates nothing");

        // A fresh receiver gets the whole archive.
        let mut fresh = MemAudit::default();
        install_image(&image, &mut fresh).unwrap();
        assert_eq!(fresh.query(&AuditQuery::default()).unwrap(), want);

        // An image in the original hand-written layout (store bytes, count, records)
        // still installs: the format did not change.
        let mut w = Writer::default();
        w.bytes(&Store::new().to_bytes());
        w.u64(want.len() as u64);
        want.iter().for_each(|r| r.write(&mut w));
        let mut old = MemAudit::default();
        install_image(&w.0, &mut old).unwrap();
        assert_eq!(old.query(&AuditQuery::default()).unwrap(), want);

        // A truncated image and an out-of-order archive are rejected whole: the
        // receiver segment is left exactly as it was.
        let mut seg = MemAudit::default();
        seg.append(&want[..2]).unwrap();
        assert!(install_image(&image[..image.len() - 1], &mut seg).is_err());
        let mut w = Writer::default();
        w.bytes(&Store::new().to_bytes());
        w.u64(2);
        rec(5).write(&mut w);
        rec(4).write(&mut w);
        assert!(install_image(&w.0, &mut seg).is_err());
        assert_eq!(seg.query(&AuditQuery::default()).unwrap(), want[..2]);
    }

    #[test]
    fn snapshot_image_install_accepts_several_records_at_one_revision() {
        // A multi-key Txn writes one audit record per key, all at the single new
        // revision, so a real archive ends with several records sharing a revision.
        let rec = |revision: u64, key: &str| AuditRecord {
            revision,
            key: key.into(),
            op: crate::AuditOp::Put,
            actor: "alice".into(),
            reason: None,
            time_ms: revision * 10,
            denial: None,
        };
        let want = vec![
            rec(1, "pods/a"),
            rec(2, "pods/a"),
            rec(2, "pods/b"),
            rec(2, "pods/c"),
        ];
        let mut full = MemAudit::default();
        full.append(&want).unwrap();
        let image = encode_image(&Store::new(), &full).unwrap();
        let sorted = |seg: &MemAudit| {
            let mut got = seg.query(&AuditQuery::default()).unwrap();
            got.sort_by(|a, b| (a.revision, &a.key).cmp(&(b.revision, &b.key)));
            got
        };

        // A fresh receiver gets every record, and a second install is a no-op
        // even though the archive ends mid-revision-count (three at revision 2).
        let mut fresh = MemAudit::default();
        install_image(&image, &mut fresh).unwrap();
        assert_eq!(sorted(&fresh), want);
        install_image(&image, &mut fresh).unwrap();
        assert_eq!(fresh.len(), 4, "second install duplicates nothing");

        // A receiver whose segment ends mid-revision (only pods/b of revision 2,
        // e.g. a torn append) gains the missing keys of that revision without
        // duplicating the one it holds.
        let mut partial = MemAudit::default();
        partial.append(&[want[0].clone(), want[2].clone()]).unwrap();
        install_image(&image, &mut partial).unwrap();
        assert_eq!(sorted(&partial), want);
        install_image(&image, &mut partial).unwrap();
        assert_eq!(partial.len(), 4, "second install duplicates nothing");

        // Decreasing revisions and a duplicated (revision, key) are still
        // rejected whole, leaving the receiver untouched.
        for bad in [
            vec![rec(2, "pods/a"), rec(1, "pods/a")],
            vec![rec(2, "pods/a"), rec(2, "pods/a")],
        ] {
            let mut seg = MemAudit::default();
            seg.append(&want[..1]).unwrap();
            let mut w = Writer::default();
            w.bytes(&Store::new().to_bytes());
            w.u64(bad.len() as u64);
            bad.iter().for_each(|r| r.write(&mut w));
            assert!(install_image(&w.0, &mut seg).is_err());
            assert_eq!(seg.query(&AuditQuery::default()).unwrap(), want[..1]);
        }
    }

    #[test]
    fn multi_key_txn_archive_installs_after_compaction() {
        // End to end through the real writers: a Txn over three keys at one
        // revision, a later write, compaction archiving both revisions, then a
        // snapshot image installed into a fresh segment.
        let mut store = Store::new();
        let op = |key: &str| crate::TxnOp {
            key: key.into(),
            expected_mod_rev: 0,
            value: Some(b"v".to_vec()),
        };
        store
            .apply(Command::Txn {
                ops: vec![op("pods/a"), op("pods/b"), op("pods/c")],
            })
            .unwrap(); // revision 1: three audit records
        store
            .apply(Command::Put {
                key: "pods/d".into(),
                value: b"v".to_vec(),
            })
            .unwrap(); // revision 2
        store
            .apply(Command::Put {
                key: "pods/e".into(),
                value: b"v".to_vec(),
            })
            .unwrap(); // revision 3
        let compact = Command::Compact { rev: 3 };
        let archived = store.audit_to_archive(&compact, 0, &Default::default());
        assert_eq!(archived.len(), 4);
        assert_eq!(archived.iter().filter(|r| r.revision == 1).count(), 3);
        store.apply(compact).unwrap();

        let mut leader_seg = MemAudit::default();
        leader_seg.append(&archived).unwrap();
        let image = encode_image(&store, &leader_seg).unwrap();
        let mut fresh = MemAudit::default();
        let installed = install_image(&image, &mut fresh).unwrap();
        assert_eq!(installed, store);
        assert_eq!(
            fresh.query(&AuditQuery::default()).unwrap(),
            archived,
            "every same-revision record survives the install"
        );
    }

    #[test]
    fn large_archive_installs_in_bounded_chunks_to_a_partial_receiver() {
        let cfg = |id| Config {
            id,
            voters: vec![1, 2, 3],
            election_ticks: 10,
            heartbeat_ticks: 2,
            seed: id,
        };
        let mut rs: Vec<Node3> = (1..=3)
            .map(|id| Replica::open(cfg(id), MemWal::default()).unwrap())
            .collect();
        pump(&mut rs, None, 60);
        let leader = rs
            .iter()
            .position(|r| r.node().role() == fleetr_raft::Role::Leader)
            .expect("a leader");
        let cut = rs[(leader + 1) % 3].node().id();
        // Long reasons make each archived record ~4 KiB, so the archive spans
        // several snapshot chunks.
        let audited = |i: u64| Command::Audited {
            actor: "alice".into(),
            reason: Some(format!("change {i} {}", "x".repeat(4096))),
            cmd: Box::new(Command::Put {
                key: format!("pods/{i}").into(),
                value: b"v".to_vec(),
            }),
        };
        // Phase 1 replicates to everyone; the compaction archives revisions 1..=29
        // on every node, so the cut follower starts phase 2 holding part of the
        // archive the snapshot will carry.
        for i in 0..30 {
            rs[leader].propose(&audited(i)).unwrap();
            pump(&mut rs, None, 3);
        }
        rs[leader].propose(&Command::Compact { rev: 30 }).unwrap();
        pump(&mut rs, None, 10);
        let fi = rs.iter().position(|r| r.node().id() == cut).unwrap();
        assert_eq!(rs[fi].audit.len(), 29, "partial archive before the cut");

        // Phase 2 is cut off from the follower; a second compaction archives
        // revisions up to 59 on the leader, then the Raft log is compacted away.
        for i in 30..60 {
            rs[leader].propose(&audited(i)).unwrap();
            pump(&mut rs, Some(cut), 3);
        }
        rs[leader].propose(&Command::Compact { rev: 60 }).unwrap();
        pump(&mut rs, Some(cut), 10);
        for r in rs.iter_mut().filter(|r| r.node().id() != cut) {
            r.compact().unwrap();
        }
        pump(&mut rs, Some(cut), 5);
        assert_eq!(rs[leader].audit.len(), 59);

        // Heal: the archive crosses as bounded chunks, never one whole-image
        // message, and the partial receiver merges without duplicating its part.
        let (max_chunk, chunks) = pump(&mut rs, None, 120);
        assert!(chunks >= 2, "archive streamed as {chunks} chunks");
        assert!(
            max_chunk <= fleetr_raft::SNAPSHOT_CHUNK_BYTES,
            "largest chunk {max_chunk} exceeds the bound"
        );
        assert_eq!(rs[fi].store().compacted_revision(), 60);
        assert_eq!(rs[fi].audit.len(), 59, "no duplicated archived records");
        let q = AuditQuery::default();
        assert_eq!(rs[fi].audit(&q).unwrap(), rs[leader].audit(&q).unwrap());
        assert_eq!(rs[fi].audit(&q).unwrap().len(), 60);
    }

    #[test]
    fn txn_proposed_through_raft_applies_identically_on_all_replicas() {
        let cfg = |id| Config {
            id,
            voters: vec![1, 2, 3],
            election_ticks: 10,
            heartbeat_ticks: 2,
            seed: id,
        };
        let mut rs: Vec<Node3> = (1..=3)
            .map(|id| Replica::open(cfg(id), MemWal::default()).unwrap())
            .collect();
        pump(&mut rs, None, 60);
        let leader = rs
            .iter()
            .position(|r| r.node().role() == fleetr_raft::Role::Leader)
            .expect("a leader");
        let op = |key: &str, exp, value: Option<&str>| crate::TxnOp {
            key: key.into(),
            expected_mod_rev: exp,
            value: value.map(|v| v.into()),
        };
        let propose = |rs: &mut [Node3], cmd: Command| {
            rs[leader].propose(&cmd).unwrap();
            pump(rs, None, 5);
        };
        propose(
            &mut rs,
            Command::Put {
                key: b"node".to_vec(),
                value: b"v1".to_vec(),
            },
        );
        propose(
            &mut rs,
            Command::Txn {
                ops: vec![op("pod", 0, Some("bound")), op("node", 1, Some("v2"))],
            },
        );
        // A stale Txn is rejected identically on every replica and changes nothing.
        propose(
            &mut rs,
            Command::Txn {
                ops: vec![op("pod", 0, Some("again")), op("node", 1, Some("v3"))],
            },
        );
        for r in &rs {
            let st = r.store();
            assert_eq!(st.current_revision(), 2, "node {}", r.node().id());
            assert_eq!(st.get(b"pod", None).unwrap().unwrap().mod_rev, 2);
            assert_eq!(st.get(b"node", None).unwrap().unwrap().mod_rev, 2);
        }
        assert!(rs.iter().all(|r| r.store() == rs[0].store()));
    }
}

#[cfg(test)]
mod fail_stop_tests {
    use super::*;
    use crate::{AuditQuery, Command};
    use std::cell::RefCell;
    use std::rc::Rc;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Op {
        HardState,
        Append,
        Snapshot,
        Audit,
    }

    /// Fail the `skip`+1-th call of `target` once, then behave normally.
    #[derive(Default)]
    struct Fault {
        target: Option<Op>,
        skip: usize,
        fired: bool,
    }

    type Shared = Rc<RefCell<Fault>>;

    fn arm(f: &Shared, op: Op, skip: usize) {
        *f.borrow_mut() = Fault {
            target: Some(op),
            skip,
            fired: false,
        };
    }

    fn check(f: &Shared, op: Op) -> io::Result<()> {
        let mut f = f.borrow_mut();
        if f.target == Some(op) {
            if f.skip == 0 {
                f.target = None;
                f.fired = true;
                return Err(io::Error::other("injected fault"));
            }
            f.skip -= 1;
        }
        Ok(())
    }

    /// A failed call changes nothing durable, like a write that never reached disk.
    struct FaultyWal {
        inner: MemWal,
        fault: Shared,
    }

    impl Wal for FaultyWal {
        fn load(&self) -> (HardState, Option<Snapshot>, Vec<Entry>) {
            self.inner.load()
        }
        fn save_snapshot(&mut self, s: &Snapshot) -> io::Result<()> {
            check(&self.fault, Op::Snapshot)?;
            self.inner.save_snapshot(s)
        }
        fn save_hard_state(&mut self, hs: HardState) -> io::Result<()> {
            check(&self.fault, Op::HardState)?;
            self.inner.save_hard_state(hs)
        }
        fn append(&mut self, entries: &[Entry]) -> io::Result<()> {
            check(&self.fault, Op::Append)?;
            self.inner.append(entries)
        }
    }

    struct FaultyAudit {
        inner: MemAudit,
        fault: Shared,
    }

    impl AuditSegment for FaultyAudit {
        fn append(&mut self, recs: &[AuditRecord]) -> io::Result<()> {
            check(&self.fault, Op::Audit)?;
            self.inner.append(recs)
        }
        fn last_revision(&self) -> Revision {
            self.inner.last_revision()
        }
        fn len(&self) -> u64 {
            self.inner.len()
        }
        fn query(&self, q: &crate::AuditQuery) -> io::Result<Vec<AuditRecord>> {
            self.inner.query(q)
        }
        fn for_each(&self, f: &mut dyn FnMut(&AuditRecord) -> io::Result<()>) -> io::Result<()> {
            self.inner.for_each(f)
        }
    }

    type R = Replica<FaultyWal, FaultyAudit>;

    fn cfg() -> Config {
        Config {
            id: 1,
            voters: vec![1],
            election_ticks: 3,
            heartbeat_ticks: 1,
            seed: 1,
        }
    }

    fn open(wal: MemWal, audit: MemAudit, fault: &Shared) -> R {
        let wal = FaultyWal {
            inner: wal,
            fault: fault.clone(),
        };
        let audit = FaultyAudit {
            inner: audit,
            fault: fault.clone(),
        };
        Replica::open_with_audit(cfg(), wal, audit).unwrap()
    }

    fn reopen(r: R, fault: &Shared) -> R {
        let (w, a) = r.into_parts();
        open(w.inner, a.inner, fault)
    }

    fn put(k: &str, v: &str) -> Command {
        Command::Put {
            key: k.into(),
            value: v.into(),
        }
    }

    /// Tick until leader; `Err` as soon as a step fails.
    fn elect(r: &mut R) -> io::Result<()> {
        while r.node().role() != fleetr_raft::Role::Leader {
            r.step(Input::Tick)?;
        }
        Ok(())
    }

    /// Everything a poisoned replica must leave untouched.
    type Durable = (
        Store,
        Index,
        (HardState, Option<Snapshot>, Vec<Entry>),
        usize,
    );

    fn snapshot_of(r: &R) -> Durable {
        (
            r.store().clone(),
            r.applied(),
            r.wal.load(),
            r.audit.len() as usize,
        )
    }

    /// After an error: the replica refuses everything and changes nothing.
    fn assert_poisoned(r: &mut R, fault: &Shared) {
        *fault.borrow_mut() = Fault::default(); // storage is healthy again
        let before = snapshot_of(r);
        let role = r.node().role();
        let node_state = |r: &R| (r.node().term(), r.node().last_index(), r.node().commit());
        let node_before = node_state(r);
        assert!(r.step(Input::Tick).is_err());
        assert!(r.propose(&put("after", "x")).is_err());
        assert!(r.compact().is_err());
        let after = snapshot_of(r);
        assert!(before.0 == after.0, "store changed after poison");
        assert_eq!(before.1, after.1, "applied changed after poison");
        assert_eq!(before.2 .0, after.2 .0, "hard state changed after poison");
        assert_eq!(before.2 .2, after.2 .2, "WAL log changed after poison");
        assert_eq!(before.3, after.3, "audit changed after poison");
        assert_eq!(role, r.node().role());
        assert_eq!(node_before, node_state(r), "Raft node touched after poison");
    }

    /// Reopened from the durable parts, the replica makes progress and keeps `acked`.
    fn assert_recovers(r: R, fault: &Shared, acked: &[(&str, &str)]) -> R {
        let mut r = reopen(r, fault);
        elect(&mut r).unwrap();
        let ready = r.propose(&put("marker", "m")).unwrap();
        assert!(ready.results.iter().all(|(_, res)| res.is_ok()));
        for (k, v) in acked {
            let kv = r.store().get(k.as_bytes(), None).unwrap().unwrap();
            assert_eq!(kv.value, v.as_bytes(), "acknowledged key {k} lost");
        }
        assert!(r.store().get(b"marker", None).unwrap().is_some());
        r
    }

    fn leader() -> (R, Shared) {
        let fault = Shared::default();
        let mut r = open(MemWal::default(), MemAudit::default(), &fault);
        elect(&mut r).unwrap();
        for (k, v) in [("a", "1"), ("b", "2"), ("c", "3")] {
            r.propose(&put(k, v)).unwrap();
        }
        (r, fault)
    }

    const ACKED: [(&str, &str); 3] = [("a", "1"), ("b", "2"), ("c", "3")];

    #[test]
    fn hard_state_failure_poisons_and_reopen_recovers() {
        let fault = Shared::default();
        let mut r = open(MemWal::default(), MemAudit::default(), &fault);
        arm(&fault, Op::HardState, 0);
        assert!(elect(&mut r).is_err());
        assert!(fault.borrow().fired);
        assert_poisoned(&mut r, &fault);
        assert_recovers(r, &fault, &[]);
    }

    #[test]
    fn append_failure_poisons_and_the_entry_is_not_applied() {
        let (mut r, fault) = leader();
        arm(&fault, Op::Append, 0);
        assert!(r.propose(&put("lost", "x")).is_err());
        assert_poisoned(&mut r, &fault);
        let r = assert_recovers(r, &fault, &ACKED);
        assert!(r.store().get(b"lost", None).unwrap().is_none());
    }

    #[test]
    fn snapshot_failure_poisons_and_reopen_recovers() {
        let (mut r, fault) = leader();
        arm(&fault, Op::Snapshot, 0);
        assert!(r.compact().is_err());
        assert_poisoned(&mut r, &fault);
        assert_recovers(r, &fault, &ACKED);
    }

    #[test]
    fn audit_failure_during_compaction_apply_does_not_mark_the_entry_applied() {
        let (mut r, fault) = leader();
        let applied = r.applied();
        arm(&fault, Op::Audit, 0);
        assert!(r.propose(&Command::Compact { rev: 3 }).is_err());
        assert!(fault.borrow().fired);
        // The Compact entry is durable but must not count as applied.
        assert_eq!(r.applied(), applied);
        assert_poisoned(&mut r, &fault);
        let r = assert_recovers(r, &fault, &[("c", "3")]);
        // The compaction was re-applied after reopen and the audit history survived it.
        assert!(r.store().get(b"a", Some(1)).is_err());
        let revs: Vec<_> = r
            .audit(&AuditQuery::default())
            .unwrap()
            .iter()
            .map(|a| a.revision)
            .collect();
        assert!(revs.starts_with(&[1, 2, 3]), "audit lost: {revs:?}");
    }

    /// Fail every possible call in turn through a script that elects, writes, compacts
    /// the log and compacts the store. Whatever call fails, the replica poisons itself and
    /// a reopen keeps every acknowledged write and can make progress.
    #[test]
    fn fault_at_every_call_recovers_with_acknowledged_writes_intact() {
        let ops = [Op::HardState, Op::Append, Op::Snapshot, Op::Audit];
        let mut fired_ops = std::collections::BTreeSet::new();
        for op in [ops[0], ops[1], ops[2], ops[3]] {
            for nth in 0..40 {
                let fault = Shared::default();
                let mut r = open(MemWal::default(), MemAudit::default(), &fault);
                arm(&fault, op, nth);
                let mut acked: Vec<(String, String)> = Vec::new();
                let mut failed = false;
                let script: Vec<Option<Command>> = vec![
                    None, // elect
                    Some(put("k0", "v0")),
                    Some(put("k1", "v1")),
                    Some(put("k2", "v2")),
                    Some(Command::Compact { rev: 2 }),
                    Some(put("k3", "v3")),
                ];
                for (i, cmd) in script.iter().enumerate() {
                    let res = match cmd {
                        None => elect(&mut r).map(|_| None),
                        Some(c) => r.propose(c).map(Some),
                    };
                    match res {
                        Ok(Some(ready)) => {
                            if let Some(Command::Put { key, value }) = cmd {
                                if ready.results.iter().all(|(_, x)| x.is_ok()) {
                                    acked.push((
                                        String::from_utf8(key.clone()).unwrap(),
                                        String::from_utf8(value.clone()).unwrap(),
                                    ));
                                }
                            }
                        }
                        Ok(None) => {}
                        Err(_) => {
                            failed = true;
                            break;
                        }
                    }
                    // Mid-script log compaction exercises the snapshot path.
                    if i == 3 && r.compact().is_err() {
                        failed = true;
                        break;
                    }
                }
                if !failed {
                    assert!(!fault.borrow().fired);
                    continue;
                }
                assert!(
                    fault.borrow().fired,
                    "{op:?}#{nth} failed without injection"
                );
                fired_ops.insert(format!("{op:?}"));
                assert_poisoned(&mut r, &fault);
                let acked_ref: Vec<(&str, &str)> = acked
                    .iter()
                    .map(|(k, v)| (k.as_str(), v.as_str()))
                    .collect();
                assert_recovers(r, &fault, &acked_ref);
            }
        }
        // Every kind of failure point was actually reached by the sweep.
        assert_eq!(fired_ops.len(), 4, "reached only {fired_ops:?}");
    }

    #[test]
    fn file_wal_failed_write_leaves_the_mirror_and_the_file_unchanged() {
        let path = {
            let dir = std::env::temp_dir().join(format!("fleetr-store-fs-{}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            let p = dir.join("wal");
            let _ = fs::remove_file(&p);
            p
        };
        let e = |i: u64| Entry {
            term: 1,
            index: i,
            data: vec![i as u8],
            conf: None,
        };
        let mut w = FileWal::open(&path).unwrap();
        w.append(&[e(1)]).unwrap();
        let hs = HardState {
            term: 1,
            voted_for: Some(1),
        };
        w.save_hard_state(hs).unwrap();
        // A read-only handle makes the next writes fail.
        w.file = File::open(&path).unwrap();
        assert!(w.append(&[e(2)]).is_err());
        assert!(w
            .save_hard_state(HardState {
                term: 9,
                voted_for: None
            })
            .is_err());
        let (mem_hs, _, mem_log) = w.load();
        assert_eq!(mem_hs, hs);
        assert_eq!(mem_log, vec![e(1)]);
        let (disk_hs, _, disk_log) = FileWal::open(&path).unwrap().load();
        assert_eq!((disk_hs, disk_log), (hs, vec![e(1)]));
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn file_wal_failed_snapshot_leaves_the_mirror_unchanged() {
        let dir = std::env::temp_dir().join(format!("fleetr-store-snap-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("wal");
        let _ = fs::remove_file(&path);
        let e = |i: u64| Entry {
            term: 1,
            index: i,
            data: vec![i as u8],
            conf: None,
        };
        let mut w = FileWal::open(&path).unwrap();
        w.append(&[e(1), e(2)]).unwrap();
        // A directory at the temp path makes `File::create` fail.
        fs::create_dir_all(path.with_extension("tmp")).unwrap();
        let snap = Snapshot {
            index: 2,
            term: 1,
            membership: Default::default(),
            data: vec![],
        };
        assert!(w.save_snapshot(&snap).is_err());
        let (_, mem_snap, mem_log) = w.load();
        assert!(mem_snap.is_none());
        assert_eq!(mem_log, vec![e(1), e(2)]);
        let (_, disk_snap, disk_log) = FileWal::open(&path).unwrap().load();
        assert!(disk_snap.is_none());
        assert_eq!(disk_log, vec![e(1), e(2)]);
        fs::remove_dir_all(&dir).unwrap();
    }
}
