//! etcd-like KV store: Raft log as WAL, in-memory MVCC, snapshots and log compaction, time-travel reads.

#[cfg(test)]
mod tests {
    #[test]
    fn builds() {}
}
