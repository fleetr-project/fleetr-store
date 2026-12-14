//! Minimal length-prefixed binary encoding (big-endian integers).

#[derive(Default)]
pub(crate) struct Writer(pub(crate) Vec<u8>);

impl Writer {
    pub(crate) fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub(crate) fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    pub(crate) fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    pub(crate) fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.0.extend_from_slice(b);
    }
    pub(crate) fn opt_bytes(&mut self, b: Option<&[u8]>) {
        match b {
            None => self.u8(0),
            Some(b) => {
                self.u8(1);
                self.bytes(b);
            }
        }
    }
}

/// Every method returns `None` on truncated or malformed input.
pub(crate) struct Reader<'a>(pub(crate) &'a [u8]);

impl Reader<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        if self.0.len() < n {
            return None;
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Some(head)
    }
    pub(crate) fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    pub(crate) fn u64(&mut self) -> Option<u64> {
        Some(u64::from_be_bytes(self.take(8)?.try_into().ok()?))
    }
    pub(crate) fn u32(&mut self) -> Option<u32> {
        Some(u32::from_be_bytes(self.take(4)?.try_into().ok()?))
    }
    pub(crate) fn bytes(&mut self) -> Option<Vec<u8>> {
        let n = usize::try_from(self.u64()?).ok()?;
        Some(self.take(n)?.to_vec())
    }
    pub(crate) fn opt_bytes(&mut self) -> Option<Option<Vec<u8>>> {
        match self.u8()? {
            0 => Some(None),
            1 => Some(Some(self.bytes()?)),
            _ => None,
        }
    }
    pub(crate) fn end(&self) -> Option<()> {
        self.0.is_empty().then_some(())
    }
}

/// Bytes a frame adds in front of its payload: `len: u64 | crc32: u32`.
const FRAME_HEADER: usize = 12;

/// Append `payload` framed as `len: u64 | crc32: u32 | payload`.
pub(crate) fn write_frame(w: &mut Writer, payload: &[u8]) {
    w.u64(payload.len() as u64);
    w.u32(crc32(payload));
    w.0.extend_from_slice(payload);
}

/// Split `buf` into the payloads of consecutive frames written by [`write_frame`].
/// Returns the payloads and the length of the valid prefix of `buf`.
///
/// A torn final frame (short header, short payload, or a bad CRC on the frame that
/// ends exactly at the end of `buf`) is not an error: the valid prefix just ends before
/// it, and the caller truncates the file there. A bad frame with more data after its
/// claimed end cannot be a torn write, so it is reported as `InvalidData` and the
/// caller must not truncate. `what` names the record kind in the error message.
///
/// shortcut: a corrupted length prefix that points past the end of `buf` looks exactly
/// like a torn write and is truncated; closing that needs a per-record sequence number or
/// a trailer, to be added if disk corruption (not just crashes) becomes a concern.
pub(crate) fn scan_frames<'a>(
    buf: &'a [u8],
    what: &str,
) -> std::io::Result<(Vec<&'a [u8]>, usize)> {
    let mut frames = Vec::new();
    let mut pos = 0;
    while pos < buf.len() {
        let rest = &buf[pos..];
        let mut r = Reader(rest);
        let frame = (|| {
            let n = usize::try_from(r.u64()?).ok()?;
            let crc = r.u32()?;
            let payload = r.0.get(..n)?;
            (crc32(payload) == crc).then_some(payload)
        })();
        match frame {
            Some(payload) => {
                pos += FRAME_HEADER + payload.len();
                frames.push(payload);
            }
            None => {
                let claimed = rest
                    .get(..8)
                    .map(|b| u64::from_be_bytes(b.try_into().unwrap()));
                if claimed
                    .is_some_and(|n| n.saturating_add(FRAME_HEADER as u64) < rest.len() as u64)
                {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("corrupt {what} record"),
                    ));
                }
                break;
            }
        }
    }
    Ok((frames, pos))
}

/// CRC-32 (IEEE 802.3, reflected), bitwise; records are small, speed does not matter.
pub(crate) fn crc32(b: &[u8]) -> u32 {
    let mut c = !0u32;
    for &x in b {
        c ^= u32::from(x);
        for _ in 0..8 {
            c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
        }
    }
    !c
}
