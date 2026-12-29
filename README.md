# fleetr-store

etcd-like KV store: Raft log as WAL, in-memory MVCC, snapshots and log compaction, time-travel reads.

Part of [fleetr](https://github.com/fleetr-project/fleetr). Goals, rules and the task queue live in the integration repo:
[GOAL.md](https://github.com/fleetr-project/fleetr/blob/main/GOAL.md), [RULES.md](https://github.com/fleetr-project/fleetr/blob/main/RULES.md), [Issues](https://github.com/fleetr-project/fleetr/issues).

Run the quality gate with `bash scripts/check.sh`.

## Status
- `Store`: pure MVCC state machine (`apply(Command)`), revision reads, CAS on mod revision, MVCC compaction. Time travel by wall-clock time (`get_at_time`; time comes only from `Command::Stamped`, clamped monotonic) and a `Retention` policy (last N revisions or T ms) that `retention_target` turns into the revision a host proposes as `Command::Compact`. `Command::encode` and `Store::to_bytes` give the Raft entry and snapshot encodings; the snapshot image starts with a magic + format-version header (`FLST` + version byte 1), and `Store::from_bytes` rejects an unknown version or a pre-header image instead of mis-decoding it.
- Audit: `Command::Audited` attaches an actor and optional reason; every write revision keeps an `AuditRecord` (key, revision, op, actor, reason, time). Before a compaction applies, `Replica` archives the dropped records to an `AuditSegment` (`MemAudit`, or `FileAudit`: append-only, length-prefixed + CRC32 frames), and `Store::audit` / `Replica::audit` query by key prefix, actor, revision and time range with the same answers before and after compaction.
- `replica::Replica`: Raft host for one node. Proposes encoded commands, persists Raft state through the `Wal` trait (`MemWal`, or `FileWal`: fsynced append-only records, rewritten on snapshot), applies committed entries in log order, and snapshots/restores the store for Raft log compaction.
- Tests: `tests/replicated.rs` runs 3 replicas over a lossy, reordering network with random crashes, a forced leader kill every 150 ticks and log compaction, across 200 seeds; all replicas must agree on every applied result and converge to byte-identical state.
- Not yet: network transport, ReadIndex reads through the store, a checksum per WAL record (see the `shortcut:` comments).
