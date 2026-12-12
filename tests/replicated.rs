//! Three store replicas over Raft with a lossy, reordering network, random
//! crashes, forced leader loss and log compaction must converge to identical
//! store state, and must agree on the result of every applied command.
//!
//! shortcut: drives `fleetr_raft::Node`s with its own small network loop
//! (reusing the raft simulator's seeded `Rng`) because `fleetr_raft::sim::Sim`
//! has no pluggable state machine; move to fleetr-sim once it can host one.

use fleetr_raft::sim::Rng;
use fleetr_raft::{Config, Input, Message, NodeId, Role};
use fleetr_raft::{Entry, HardState, Snapshot};
use fleetr_store::replica::{FileWal, MemWal, Ready, Replica, Wal};
use fleetr_store::{Command, Error, Revision};
use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;

const N: u64 = 3;

/// The WAL under test: in memory (it survives a crash because the host keeps
/// it) or on disk (a crash drops the handle and a restart reopens the file).
enum AnyWal {
    Mem(MemWal),
    File(FileWal),
}

impl Wal for AnyWal {
    fn load(&self) -> (HardState, Option<Snapshot>, Vec<Entry>) {
        match self {
            AnyWal::Mem(w) => w.load(),
            AnyWal::File(w) => w.load(),
        }
    }
    fn save_snapshot(&mut self, s: &Snapshot) -> io::Result<()> {
        match self {
            AnyWal::Mem(w) => w.save_snapshot(s),
            AnyWal::File(w) => w.save_snapshot(s),
        }
    }
    fn save_hard_state(&mut self, hs: HardState) -> io::Result<()> {
        match self {
            AnyWal::Mem(w) => w.save_hard_state(hs),
            AnyWal::File(w) => w.save_hard_state(hs),
        }
    }
    fn append(&mut self, entries: &[Entry]) -> io::Result<()> {
        match self {
            AnyWal::Mem(w) => w.append(entries),
            AnyWal::File(w) => w.append(entries),
        }
    }
}

/// What survives a crash.
enum Disk {
    Mem(MemWal),
    File(PathBuf),
}

enum Slot {
    Up(Box<Replica<AnyWal>>),
    /// Crashed: only the disk survives.
    Down(Disk),
}

#[derive(Default, Debug)]
struct Stats {
    leader_losses: usize,
    leaders: usize,
    snapshots_installed: usize,
    restarts: usize,
}

struct Cluster {
    rng: Rng,
    now: u64,
    seq: u64,
    slots: BTreeMap<NodeId, Slot>,
    in_flight: BTreeMap<(u64, u64), Message>,
    /// First result seen for each applied log index; every node must agree.
    results: BTreeMap<u64, Result<Revision, Error>>,
    terms_led: BTreeMap<u64, NodeId>,
    drop: u32,
    stats: Stats,
}

impl Cluster {
    /// `dir`: run every node on a `FileWal` in this directory instead of a
    /// `MemWal`.
    fn new(seed: u64, dir: Option<&std::path::Path>) -> Self {
        let mut c = Cluster {
            rng: Rng::new(seed),
            now: 0,
            seq: 0,
            slots: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            results: BTreeMap::new(),
            terms_led: BTreeMap::new(),
            drop: 100,
            stats: Stats::default(),
        };
        for id in 1..=N {
            let disk = match dir {
                Some(d) => Disk::File(d.join(format!("node{id}.wal"))),
                None => Disk::Mem(MemWal::default()),
            };
            c.slots.insert(id, Slot::Down(disk));
            c.start(id);
        }
        c
    }

    fn start(&mut self, id: NodeId) {
        let cfg = Config {
            id,
            voters: (1..=N).collect(),
            election_ticks: 10,
            heartbeat_ticks: 2,
            seed: self.rng.next_u64(),
        };
        let Some(Slot::Down(disk)) = self.slots.remove(&id) else {
            panic!("start of a live node")
        };
        let wal = match disk {
            Disk::Mem(w) => AnyWal::Mem(w),
            Disk::File(p) => AnyWal::File(FileWal::open(p).expect("reopen FileWal")),
        };
        let r = Replica::open(cfg, wal).expect("open");
        self.slots.insert(id, Slot::Up(Box::new(r)));
    }

    fn crash(&mut self, id: NodeId) {
        let slot = match self.slots.remove(&id).expect("known node") {
            Slot::Up(r) => Slot::Down(match r.into_wal() {
                AnyWal::Mem(w) => Disk::Mem(w),
                // Dropping the FileWal closes the file; only the path is kept.
                AnyWal::File(w) => Disk::File(w.path().to_path_buf()),
            }),
            down => down,
        };
        self.slots.insert(id, slot);
    }

    fn live(&self, id: NodeId) -> Option<&Replica<AnyWal>> {
        match &self.slots[&id] {
            Slot::Up(r) => Some(r),
            Slot::Down(_) => None,
        }
    }

    fn leader(&self) -> Option<NodeId> {
        (1..=N)
            .filter_map(|id| self.live(id))
            .filter(|r| r.node().role() == Role::Leader)
            .max_by_key(|r| r.node().term())
            .map(|r| r.node().id())
    }

    fn handle(&mut self, id: NodeId, ready: Ready) {
        for m in ready.messages {
            if self.rng.chance(self.drop) {
                continue;
            }
            self.seq += 1;
            let at = self.now + self.rng.below(4);
            self.in_flight.insert((at, self.seq), m);
        }
        for (index, res) in ready.results {
            let first = self.results.entry(index).or_insert_with(|| res.clone());
            assert_eq!(*first, res, "node {id} applied index {index} differently");
        }
        self.stats.snapshots_installed += ready.installed_snapshot as usize;
    }

    fn input(&mut self, id: NodeId, f: impl FnOnce(&mut Replica<AnyWal>) -> Ready) {
        let Some(Slot::Up(r)) = self.slots.get_mut(&id) else {
            return;
        };
        let ready = f(r);
        let (role, term) = (r.node().role(), r.node().term());
        self.handle(id, ready);
        if role == Role::Leader {
            let prev = *self.terms_led.entry(term).or_insert(id);
            assert_eq!(prev, id, "two leaders in term {term}");
        }
    }

    fn random_command(&mut self) -> Command {
        let key = vec![b'a' + self.rng.below(5) as u8];
        let value = vec![self.rng.below(256) as u8];
        match self.rng.below(10) {
            0..=4 => Command::Put { key, value },
            5..=6 => Command::Delete { key },
            7..=8 => Command::Cas {
                key,
                expected_mod_rev: self.rng.below(20),
                value: Some(value),
            },
            _ => Command::Compact {
                rev: self.rng.below(40),
            },
        }
    }

    fn step(&mut self, chaos: bool) {
        self.now += 1;
        if chaos {
            // Leader loss: periodically kill the current leader.
            if self.now.is_multiple_of(150) {
                if let Some(l) = self.leader() {
                    self.crash(l);
                    self.stats.leader_losses += 1;
                }
            }
            if self.rng.chance(3) {
                let id = 1 + self.rng.below(N);
                self.crash(id);
            }
            for id in 1..=N {
                if self.live(id).is_none() && self.rng.chance(30) {
                    self.start(id);
                    self.stats.restarts += 1;
                }
            }
            for id in 1..=N {
                if self.rng.chance(10) {
                    self.input(id, |r| r.compact().unwrap());
                }
            }
        }
        if self.rng.chance(300) {
            if let Some(l) = self.leader() {
                let cmd = self.random_command();
                self.input(l, |r| r.propose(&cmd).unwrap());
            }
        }
        while let Some(e) = self.in_flight.first_entry() {
            if e.key().0 > self.now {
                break;
            }
            let m = e.remove();
            self.input(m.to, |r| r.step(Input::Message(m)).unwrap());
        }
        for id in 1..=N {
            self.input(id, |r| r.step(Input::Tick).unwrap());
        }
    }

    /// Heal, then run until every replica has applied the leader's commit
    /// index and holds the same store.
    fn converge(&mut self) {
        self.drop = 0;
        for id in 1..=N {
            if self.live(id).is_none() {
                self.start(id);
            }
        }
        for _ in 0..3000 {
            self.step(false);
            let Some(l) = self.leader() else { continue };
            let commit = self.live(l).unwrap().node().commit();
            let rs: Vec<_> = (1..=N).map(|id| self.live(id).unwrap()).collect();
            if commit > 0
                && rs.iter().all(|r| r.applied() == commit)
                && rs.iter().all(|r| r.store() == rs[0].store())
            {
                return;
            }
        }
        panic!("no convergence after healing");
    }
}

fn run(seed: u64) -> Cluster {
    run_on(seed, None)
}

fn run_on(seed: u64, dir: Option<&std::path::Path>) -> Cluster {
    let mut c = Cluster::new(seed, dir);
    for _ in 0..1500 {
        c.step(true);
    }
    c.converge();
    c.stats.leaders = c.terms_led.len();
    c
}

#[test]
fn three_replicas_converge_across_200_seeds_with_leader_loss() {
    let mut total = Stats::default();
    let mut revisions = 0;
    for seed in 0..200 {
        let c =
            std::panic::catch_unwind(|| run(seed)).unwrap_or_else(|_| panic!("seed {seed} failed"));
        let s = c.live(1).unwrap().store();
        // Snapshot images encode the full state, so equal bytes = equal state.
        let img = s.to_bytes();
        for id in 2..=N {
            assert_eq!(c.live(id).unwrap().store().to_bytes(), img, "seed {seed}");
        }
        assert!(
            c.stats.leader_losses > 0 && c.stats.leaders > 1,
            "seed {seed}: {:?}",
            c.stats
        );
        revisions += s.current_revision();
        total.leader_losses += c.stats.leader_losses;
        total.snapshots_installed += c.stats.snapshots_installed;
        total.restarts += c.stats.restarts;
    }
    // Guard against a vacuous pass.
    assert!(revisions > 200 * 50, "too little progress: {revisions}");
    assert!(
        total.snapshots_installed > 200,
        "too few snapshot installs: {total:?}"
    );
    assert!(total.restarts > 200 * 3, "too few restarts: {total:?}");
}

#[test]
fn same_seed_same_state() {
    let img = |seed| run(seed).live(1).unwrap().store().to_bytes();
    assert_eq!(img(7), img(7));
    assert_ne!(img(7), img(8));
}

#[test]
fn three_file_wal_replicas_converge() {
    let base = std::env::temp_dir().join(format!("fleetr-store-replicated-{}", std::process::id()));
    let mut total = Stats::default();
    let mut revisions = 0;
    for seed in 0..40 {
        let dir = base.join(format!("seed{seed}"));
        std::fs::create_dir_all(&dir).unwrap();
        let c = std::panic::catch_unwind(|| run_on(seed, Some(&dir)))
            .unwrap_or_else(|_| panic!("seed {seed} failed"));
        let img = c.live(1).unwrap().store().to_bytes();
        for id in 2..=N {
            assert_eq!(c.live(id).unwrap().store().to_bytes(), img, "seed {seed}");
        }
        assert!(
            c.stats.leader_losses > 0 && c.stats.leaders > 1,
            "seed {seed}: {:?}",
            c.stats
        );
        // The WAL files really are on disk and were reopened from there.
        for id in 1..=N {
            assert!(dir.join(format!("node{id}.wal")).exists(), "seed {seed}");
        }
        revisions += c.live(1).unwrap().store().current_revision();
        total.snapshots_installed += c.stats.snapshots_installed;
        total.restarts += c.stats.restarts;
        drop(c);
        std::fs::remove_dir_all(&dir).unwrap();
    }
    let _ = std::fs::remove_dir_all(&base);
    assert!(revisions > 40 * 50, "too little progress: {revisions}");
    assert!(
        total.snapshots_installed > 40,
        "too few snapshot installs: {total:?}"
    );
    assert!(total.restarts > 40 * 3, "too few restarts: {total:?}");
}
