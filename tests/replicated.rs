//! Three store replicas over Raft on the `fleetr_sim::Sim` harness (lossy,
//! duplicating, reordering network, partitions, random crashes, forced leader
//! loss and log compaction) must converge to identical store state, and must
//! agree on the result of every applied command.

use fleetr_raft::{Config, Input as RaftInput, Role};
use fleetr_raft::{Entry, HardState, Snapshot};
use fleetr_sim::{Faults, Input, Node, NodeId, Sim, Time};
use fleetr_store::replica::{FileWal, MemWal, Ready, Replica, Wal};
use fleetr_store::{Command, Error, Revision};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;
use std::rc::Rc;

const N: usize = 3;

/// What survives a crash: an in-memory WAL the host keeps, or a file path.
#[derive(Clone)]
enum Disk {
    Mem(Rc<RefCell<MemWal>>),
    File(PathBuf),
}

/// The WAL under test, opened from a [`Disk`].
enum AnyWal {
    Mem(Rc<RefCell<MemWal>>),
    File(FileWal),
}

impl AnyWal {
    fn open(disk: &Disk) -> Self {
        match disk {
            Disk::Mem(w) => AnyWal::Mem(w.clone()),
            Disk::File(p) => AnyWal::File(FileWal::open(p).expect("reopen FileWal")),
        }
    }
}

impl Wal for AnyWal {
    fn load(&self) -> (HardState, Option<Snapshot>, Vec<Entry>) {
        match self {
            AnyWal::Mem(w) => w.borrow().load(),
            AnyWal::File(w) => w.load(),
        }
    }
    fn save_snapshot(&mut self, s: &Snapshot) -> io::Result<()> {
        match self {
            AnyWal::Mem(w) => w.borrow_mut().save_snapshot(s),
            AnyWal::File(w) => w.save_snapshot(s),
        }
    }
    fn save_hard_state(&mut self, hs: HardState) -> io::Result<()> {
        match self {
            AnyWal::Mem(w) => w.borrow_mut().save_hard_state(hs),
            AnyWal::File(w) => w.save_hard_state(hs),
        }
    }
    fn append(&mut self, entries: &[Entry]) -> io::Result<()> {
        match self {
            AnyWal::Mem(w) => w.borrow_mut().append(entries),
            AnyWal::File(w) => w.append(entries),
        }
    }
}

/// Cross-node observations shared by all wrappers of one run.
#[derive(Default)]
struct Shared {
    /// First result seen for each applied log index; every node must agree.
    results: BTreeMap<u64, Result<Revision, Error>>,
    terms_led: BTreeMap<u64, u64>,
    snapshots_installed: usize,
}

/// External commands the test sends to a replica.
#[derive(Debug)]
enum Cmd {
    Propose(Command),
    Compact,
}

/// A `Replica` as a simulator node. Raft ids are `sim id + 1`.
struct R {
    sim_id: NodeId,
    disk: Disk,
    /// Counts restarts so each incarnation gets its own Raft seed.
    incarnation: u64,
    replica: Replica<AnyWal>,
    shared: Rc<RefCell<Shared>>,
}

impl R {
    fn new(sim_id: NodeId, disk: Disk, incarnation: u64, shared: Rc<RefCell<Shared>>) -> Self {
        let cfg = Config {
            id: sim_id as u64 + 1,
            voters: (1..=N as u64).collect(),
            election_ticks: 10,
            heartbeat_ticks: 2,
            seed: (sim_id as u64) << 32 | incarnation,
        };
        let replica = Replica::open(cfg, AnyWal::open(&disk)).expect("open");
        R {
            sim_id,
            disk,
            incarnation,
            replica,
            shared,
        }
    }

    fn is_leader(&self) -> bool {
        self.replica.node().role() == Role::Leader
    }

    fn absorb(&mut self, ready: Ready) -> Vec<(NodeId, fleetr_raft::Message)> {
        let mut sh = self.shared.borrow_mut();
        for (index, res) in ready.results {
            let first = sh.results.entry(index).or_insert_with(|| res.clone());
            assert_eq!(
                *first, res,
                "node {} applied index {index} differently",
                self.sim_id
            );
        }
        sh.snapshots_installed += ready.installed_snapshot as usize;
        let node = self.replica.node();
        if node.role() == Role::Leader {
            let (term, id) = (node.term(), self.sim_id);
            let prev = *sh.terms_led.entry(term).or_insert(id as u64);
            assert_eq!(prev, id as u64, "two leaders in term {term}");
        }
        ready
            .messages
            .into_iter()
            .map(|m| (m.to as usize - 1, m))
            .collect()
    }
}

impl Node for R {
    type Msg = fleetr_raft::Message;
    type Cmd = Cmd;

    fn handle(&mut self, _now: Time, input: Input<Self::Msg, Cmd>) -> Vec<(NodeId, Self::Msg)> {
        let ready = match input {
            Input::Message { msg, .. } => self.replica.step(RaftInput::Message(msg)),
            Input::Tick => self.replica.step(RaftInput::Tick),
            Input::Command(Cmd::Propose(c)) => self.replica.propose(&c),
            Input::Command(Cmd::Compact) => self.replica.compact(),
        }
        .unwrap();
        self.absorb(ready)
    }

    /// Reopen from the persisted WAL only; the old handle is dropped by the
    /// simulator right after.
    fn recover(&self) -> Self {
        R::new(
            self.sim_id,
            self.disk.clone(),
            self.incarnation + 1,
            self.shared.clone(),
        )
    }
}

const FAULTS: Faults = Faults {
    drop: 100,
    duplicate: 30,
    max_delay: 3,
    partition: 10,
    heal: 100,
    crash: 3,
    torn: 0,
    restart: 100,
    max_down: 2,
};

#[derive(Default, Debug)]
struct Stats {
    leader_losses: usize,
    leaders: usize,
    snapshots_installed: usize,
    restarts: usize,
}

struct Cluster {
    sim: Sim<R>,
    shared: Rc<RefCell<Shared>>,
    stats: Stats,
}

fn random_command(sim: &mut Sim<R>) -> Command {
    let rng = sim.rng();
    let key = vec![b'a' + rng.below(5) as u8];
    let value = vec![rng.below(256) as u8];
    match rng.below(10) {
        0..=4 => Command::Put { key, value },
        5..=6 => Command::Delete { key },
        7..=8 => Command::Cas {
            key,
            expected_mod_rev: rng.below(20),
            value: Some(value),
        },
        _ => Command::Compact { rev: rng.below(40) },
    }
}

impl Cluster {
    /// `dir`: run every node on a `FileWal` in this directory instead of a
    /// `MemWal`.
    fn new(seed: u64, dir: Option<&std::path::Path>) -> Self {
        let shared = Rc::new(RefCell::new(Shared::default()));
        let nodes = (0..N)
            .map(|id| {
                let disk = match dir {
                    Some(d) => Disk::File(d.join(format!("node{}.wal", id + 1))),
                    None => Disk::Mem(Rc::default()),
                };
                R::new(id, disk, 0, shared.clone())
            })
            .collect();
        Cluster {
            sim: Sim::new(nodes, seed, FAULTS),
            shared,
            stats: Stats::default(),
        }
    }

    fn leader(&self) -> Option<NodeId> {
        (0..N)
            .filter(|&id| self.sim.is_up(id) && self.sim.node(id).is_leader())
            .max_by_key(|&id| self.sim.node(id).replica.node().term())
    }

    fn step(&mut self, chaos: bool) {
        if chaos {
            // Leader loss: periodically kill the current leader.
            if (self.sim.now() + 1).is_multiple_of(150) {
                if let Some(l) = self.leader() {
                    self.sim.crash(l);
                    self.stats.leader_losses += 1;
                }
            }
            for id in 0..N {
                if self.sim.rng().chance(10) {
                    self.sim.command(id, Cmd::Compact);
                }
            }
        }
        if self.sim.rng().chance(300) {
            if let Some(l) = self.leader() {
                let cmd = random_command(&mut self.sim);
                self.sim.command(l, Cmd::Propose(cmd));
            }
        }
        self.sim.step();
    }

    /// Heal, then run until every replica has applied the leader's commit
    /// index and holds the same store.
    fn converge(&mut self) {
        self.sim.faults = Faults::NONE;
        self.sim.heal();
        for id in 0..N {
            self.sim.restart(id);
        }
        for _ in 0..3000 {
            self.step(false);
            let Some(l) = self.leader() else { continue };
            let commit = self.sim.node(l).replica.node().commit();
            let rs: Vec<_> = self.sim.nodes().iter().map(|n| &n.replica).collect();
            if commit > 0
                && rs.iter().all(|r| r.applied() == commit)
                && rs.iter().all(|r| r.store() == rs[0].store())
            {
                return;
            }
        }
        panic!("no convergence after healing");
    }

    fn store_image(&self, id: NodeId) -> Vec<u8> {
        self.sim.node(id).replica.store().to_bytes()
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
    c.stats.leaders = c.shared.borrow().terms_led.len();
    c.stats.snapshots_installed = c.shared.borrow().snapshots_installed;
    c.stats.restarts = c.sim.stats().restarts as usize;
    c
}

#[test]
fn three_replicas_converge_across_200_seeds_with_leader_loss() {
    let mut total = Stats::default();
    let mut revisions = 0;
    for seed in 0..200 {
        let c =
            std::panic::catch_unwind(|| run(seed)).unwrap_or_else(|_| panic!("seed {seed} failed"));
        let s = c.sim.node(0).replica.store();
        // Snapshot images encode the full state, so equal bytes = equal state.
        let img = s.to_bytes();
        for id in 1..N {
            assert_eq!(c.store_image(id), img, "seed {seed}");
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
    let img = |seed| run(seed).store_image(0);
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
        let img = c.store_image(0);
        for id in 1..N {
            assert_eq!(c.store_image(id), img, "seed {seed}");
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
        revisions += c.sim.node(0).replica.store().current_revision();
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
