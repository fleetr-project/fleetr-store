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
//! shortcut: the audit segment is node-local and not part of the Raft snapshot, so a node
//! that installs a snapshot taken after a compaction lacks the archived records of that
//! compaction; ship the segment with snapshots when followers must answer full audit queries.

use crate::codec::{Reader, Writer};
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
/// shortcut: records carry a length prefix but no checksum, so only a truncated
/// tail is detected; add a CRC if torn writes inside a record become a concern.
pub struct FileWal {
    path: PathBuf,
    file: File,
    mem: MemWal,
}

const REC_HS: u8 = 1;
const REC_SNAP: u8 = 2;
const REC_ENTRY: u8 = 3;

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
        let mut mem = MemWal::default();
        let mut r = Reader(&buf);
        let mut good = 0;
        while let Some(rec) = r.bytes() {
            apply_record(&mut mem, &rec)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "corrupt WAL record"))?;
            good = buf.len() - r.0.len();
        }
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        file.set_len(good as u64)?;
        file.sync_all()?;
        Ok(FileWal { path, file, mem })
    }

    /// The file this WAL is stored in.
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn write(&mut self, recs: &[Vec<u8>]) -> io::Result<()> {
        let mut w = Writer::default();
        for r in recs {
            w.bytes(r);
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
}

fn read_membership(r: &mut Reader) -> Option<Membership> {
    let mut m = Membership::default();
    for set in [&mut m.voters, &mut m.learners] {
        for _ in 0..r.u64()? {
            set.insert(r.u64()?);
        }
    }
    Some(m)
}

impl Wal for FileWal {
    fn load(&self) -> (HardState, Option<Snapshot>, Vec<Entry>) {
        self.mem.load()
    }
    fn save_snapshot(&mut self, s: &Snapshot) -> io::Result<()> {
        self.mem.save_snapshot(s)?;
        let mut recs = vec![hs_record(self.mem.hs), snap_record(s)];
        recs.extend(self.mem.log.iter().map(entry_record));
        let mut w = Writer::default();
        recs.iter().for_each(|r| w.bytes(r));
        let tmp = self.path.with_extension("tmp");
        let mut f = File::create(&tmp)?;
        f.write_all(&w.0)?;
        f.sync_all()?;
        fs::rename(&tmp, &self.path)?;
        if let Some(dir) = self.path.parent().filter(|d| !d.as_os_str().is_empty()) {
            File::open(dir)?.sync_all()?;
        }
        self.file = OpenOptions::new().append(true).open(&self.path)?;
        Ok(())
    }
    fn save_hard_state(&mut self, hs: HardState) -> io::Result<()> {
        self.mem.save_hard_state(hs)?;
        self.write(&[hs_record(hs)])
    }
    fn append(&mut self, entries: &[Entry]) -> io::Result<()> {
        self.mem.append(entries)?;
        self.write(&entries.iter().map(entry_record).collect::<Vec<_>>())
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
        let (store, applied) = match &snap {
            Some(s) => (decode_image(&s.data)?, s.index),
            None => (Store::new(), 0),
        };
        Ok(Replica {
            node: Node::restore(cfg, hs, snap, log),
            store,
            wal,
            audit,
            applied,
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

    /// Audit records matching `q`, archived and live, in revision order.
    pub fn audit(&self, q: &AuditQuery) -> Vec<AuditRecord> {
        self.store.audit(self.audit.records(), q)
    }

    /// Propose a store command; see [`Ready::proposed`].
    pub fn propose(&mut self, cmd: &Command) -> io::Result<Ready> {
        self.step(Input::Propose(cmd.encode()))
    }

    /// Snapshot the store at the applied index and compact the Raft log.
    pub fn compact(&mut self) -> io::Result<Ready> {
        let (index, data) = (self.applied, self.store.to_bytes());
        self.step(Input::Compact { index, data })
    }

    /// Feed one input to Raft and carry out the host contract: persist, then
    /// return messages, then apply committed entries.
    pub fn step(&mut self, input: Input) -> io::Result<Ready> {
        let out = self.node.step(input);
        let mut ready = Ready {
            proposed: out.proposed,
            ..Ready::default()
        };
        if let Some(s) = out.snapshot {
            self.wal.save_snapshot(&s)?;
            if s.index > self.applied {
                self.store = decode_image(&s.data)?;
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
            self.applied = e.index;
            if e.conf.is_some() || e.data.is_empty() {
                continue;
            }
            // An undecodable payload was not proposed through `propose`; every
            // node skips it the same way, so state stays identical.
            if let Some(cmd) = Command::decode(&e.data) {
                // Archive before applying: a crash in between re-applies the entry, and
                // `last` keeps the re-archive from duplicating records.
                let last = self.audit.records().last().map_or(0, |r| r.revision);
                let recs = self.store.audit_to_archive(&cmd, last);
                if !recs.is_empty() {
                    self.audit.append(&recs)?;
                }
                ready.results.push((e.index, self.store.apply(cmd)));
            }
        }
        ready.reads = out.reads;
        Ok(ready)
    }
}

fn decode_image(data: &[u8]) -> io::Result<Store> {
    Store::from_bytes(data)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "corrupt store snapshot"))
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
        let conf = Membership {
            voters: BTreeSet::from([1, 2]),
            learners: BTreeSet::from([3]),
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
        let answers =
            |r: &Replica<MemWal, FileAudit>| queries.iter().map(|q| r.audit(q)).collect::<Vec<_>>();
        let before = answers(&r);
        assert_eq!(before[0].len(), 4);
        assert_eq!(before[1].len(), 2);
        assert_eq!(before[2].len(), 1);
        r.propose(&Command::Compact { rev: 4 }).unwrap();
        assert_eq!(r.store().compacted_revision(), 4);
        assert_eq!(r.audit.records().len(), 3, "revisions 1..=3 archived");
        assert_eq!(answers(&r), before);

        // Restart: the log replays the compaction; the segment on disk is not duplicated.
        let wal = r.into_wal();
        let mut r = Replica::open_with_audit(cfg(), wal, FileAudit::open(&path).unwrap()).unwrap();
        while r.store().compacted_revision() != 4 {
            r.step(Input::Tick).unwrap();
        }
        assert_eq!(FileAudit::open(&path).unwrap().records().len(), 3);
        assert_eq!(answers(&r), before);
    }
}
