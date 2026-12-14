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

/// Frame layouts. `Plain` is `len: u64 | crc32: u32 | payload`. `LenChecked` is
/// `len: u64 | len_crc: u32 | crc32: u32 | payload`, where `len_crc` is the CRC of the
/// 8 length bytes, so a corrupted length is told apart from a torn write.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Framing {
    Plain,
    LenChecked,
}

impl Framing {
    fn header(self) -> usize {
        match self {
            Framing::Plain => 12,
            Framing::LenChecked => 16,
        }
    }
}

/// Append `payload` framed as described by `fr`.
pub(crate) fn write_frame(w: &mut Writer, payload: &[u8], fr: Framing) {
    let len = (payload.len() as u64).to_be_bytes();
    w.0.extend_from_slice(&len);
    if fr == Framing::LenChecked {
        w.u32(crc32(&len));
    }
    w.u32(crc32(payload));
    w.0.extend_from_slice(payload);
}

/// Split `buf` into the payloads of consecutive frames written by [`write_frame`].
/// Returns the payloads and the length of the valid prefix of `buf`.
///
/// A torn final frame is not an error: the valid prefix just ends before it, and the
/// caller truncates the file there. Torn means a short header, a short payload, or a bad
/// payload CRC on the frame that ends exactly at the end of `buf`. Anything a torn write
/// cannot produce is reported as `InvalidData` and the caller must not truncate: a bad
/// payload CRC with more data after the frame, and (for `LenChecked`) a complete header
/// whose length CRC does not match. `what` names the record kind in the error message.
///
/// A crash can leave a zero-filled tail on some filesystems; under `LenChecked` that is a
/// complete header with a bad length CRC and is reported as corruption (fail closed).
pub(crate) fn scan_frames<'a>(
    buf: &'a [u8],
    what: &str,
    fr: Framing,
) -> std::io::Result<(Vec<&'a [u8]>, usize)> {
    let corrupt = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("corrupt {what} record"),
        )
    };
    let mut frames = Vec::new();
    let mut pos = 0;
    while pos < buf.len() {
        let rest = &buf[pos..];
        let mut r = Reader(rest);
        let Some(len) = r.u64() else { break };
        if fr == Framing::LenChecked {
            let Some(len_crc) = r.u32() else { break };
            if len_crc != crc32(&len.to_be_bytes()) {
                return Err(corrupt());
            }
        }
        let Some(crc) = r.u32() else { break };
        let Some(payload) = usize::try_from(len).ok().and_then(|n| r.0.get(..n)) else {
            break;
        };
        if crc32(payload) == crc {
            pos += fr.header() + payload.len();
            frames.push(payload);
        } else if fr.header() as u64 + len < rest.len() as u64 {
            return Err(corrupt());
        } else {
            break;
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
