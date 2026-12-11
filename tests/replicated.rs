//! Three store replicas over Raft with a lossy, reordering network, random
//! crashes, forced leader loss and log compaction must converge to identical
//! store state, and must agree on the result of every applied command.
//!
//! shortcut: drives `fleetr_raft::Node`s with its own small network loop
//! (reusing the raft simulator's seeded `Rng`) because `fleetr_raft::sim::Sim`
//! has no pluggable state machine; move to fleetr-sim once it can host one.

use fleetr_raft::sim::Rng;
use fleetr_raft::{Config, Input, Message, NodeId, Role};
use fleetr_store::replica::{MemWal, Ready, Replica};
use fleetr_store::{Command, Error, Revision};
use std::collections::BTreeMap;

const N: u64 = 3;

enum Slot {
    Up(Box<Replica<MemWal>>),
    /// Crashed: only the WAL survives.
    Down(MemWal),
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
    fn new(seed: u64) -> Self {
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
            c.slots.insert(id, Slot::Down(MemWal::default()));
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
        let Some(Slot::Down(wal)) = self.slots.remove(&id) else {
            panic!("start of a live node")
        };
        let r = Replica::open(cfg, wal).expect("open");
        self.slots.insert(id, Slot::Up(Box::new(r)));
    }

    fn crash(&mut self, id: NodeId) {
        let slot = match self.slots.remove(&id).expect("known node") {
            Slot::Up(r) => Slot::Down(r.into_wal()),
            down => down,
        };
        self.slots.insert(id, slot);
    }

    fn live(&self, id: NodeId) -> Option<&Replica<MemWal>> {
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

    fn input(&mut self, id: NodeId, f: impl FnOnce(&mut Replica<MemWal>) -> Ready) {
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
    let mut c = Cluster::new(seed);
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
