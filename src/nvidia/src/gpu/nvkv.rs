//! NVKV, the key/value encoding GSP-RM 615.71.09 uses for GMCAPI payloads (system info and registry to GSP,
//! static info back).
//!
//! Follows `inc/libraries/nvkv/nvkv.h` (encoder helpers) and `src/libraries/nvkv/nvkv.c` (`nvkvDecode`) of
//! NVIDIA's open kernel modules at tag 615.71.09, including their bounds behaviour: an encoder call that does not
//! fit writes nothing but still advances the index (so the caller can size a buffer with a first pass), and the
//! decoder stops with `OutOfRange` when an instruction's values would reach past the buffer. Checked word for word
//! against the compiled reference by `tools/oracle_nvkv_615.py` (`nvkv_vectors.rs`).
//!
//! Buffers are little-endian byte slices; one NVKV word is 8 bytes. Instruction word:
//! `key[15:0] | index[27:16] | opcode[31:28] | count or imm32[63:32]`.

pub const OPCODE_IMM32: u64 = 0x0;
pub const OPCODE_SEQ32: u64 = 0x1;
pub const OPCODE_SEQ64: u64 = 0x2;
pub const OPCODE_ARRAY8: u64 = 0x3;
pub const OPCODE_ARRAY32: u64 = 0x4;
pub const OPCODE_ARRAY64: u64 = 0x5;

/// `NVKV_KEY_COUNT` / `NVKV_KEY_IMM32`: the fields are masked to their widths as `REF_NUM64` does.
pub const fn instruction(opcode: u64, index: u64, key: u64, count_or_imm: u64) -> u64 {
    (key & 0xffff)
        | ((index & 0xfff) << 16)
        | ((opcode & 0xf) << 28)
        | ((count_or_imm & 0xffff_ffff) << 32)
}

const fn words_for_bytes(bytes: u64) -> u64 {
    bytes.div_ceil(8)
}

/// `NVKVContext` over a byte buffer of `limit` words (`buf.len() / 8`).
pub struct Encoder<'a> {
    buf: &'a mut [u8],
    index: u64,
}

impl<'a> Encoder<'a> {
    /// `nvkvBegin(ptr64, kvIndex, kvLimit)` with the limit taken from the buffer length.
    pub fn new(buf: &'a mut [u8], start_index: u64) -> Self {
        Self {
            buf,
            index: start_index,
        }
    }

    /// Words used so far (`kvIndex`); larger than `limit()` after an overflow.
    pub const fn index(&self) -> u64 {
        self.index
    }

    pub fn limit(&self) -> u64 {
        (self.buf.len() / 8) as u64
    }

    /// Whether every call so far fitted.
    pub fn fits(&self) -> bool {
        self.index <= self.limit()
    }

    fn room(&self, words: u64) -> bool {
        self.index
            .checked_add(words)
            .is_some_and(|end| end <= self.limit())
    }

    fn put(&mut self, word_index: u64, value: u64) {
        let at = (word_index * 8) as usize;
        self.buf[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }

    /// Copies `bytes` to word `word_index` onward and zero-fills the rest of `words` words.
    fn put_bytes(&mut self, word_index: u64, bytes: &[u8], words: u64) {
        let at = (word_index * 8) as usize;
        let end = at + (words * 8) as usize;
        let dst = &mut self.buf[at..end];
        // byte loops, not memcpy/memset: this code runs in the kernel object
        crate::gpu::ga10x_gsp::copy(&mut dst[..bytes.len()], bytes);
        crate::gpu::ga10x_gsp::zero(&mut dst[bytes.len()..]);
    }

    /// `nvkvSetData`
    pub fn data(&mut self, value: u64) {
        if self.room(1) {
            self.put(self.index, value);
        }
        self.index += 1;
    }

    /// `nvkvSetImm32` (`NVKV_SET_SEQ32_1U`)
    pub fn imm32(&mut self, index: u64, key: u64, value: u32) {
        if self.room(1) {
            self.put(
                self.index,
                instruction(OPCODE_IMM32, index, key, u64::from(value)),
            );
        }
        self.index += 1;
    }

    /// `nvkvSetSeq32_2U` / `nvkvSetSeq32_4U` (`NVKV_SET_SEQ32_2U..4U`): `values` belong to the consecutive keys
    /// `key, key + 1, ...`; 2 to 4 values, packed two per word (a third value is padded with 0 as the macro does).
    pub fn seq32(&mut self, index: u64, key: u64, values: &[u32]) {
        let words = 1 + if values.len() > 2 { 2 } else { 1 };
        if self.room(words) {
            self.put(
                self.index,
                instruction(OPCODE_SEQ32, index, key, values.len() as u64),
            );
            let v = |i: usize| u64::from(values.get(i).copied().unwrap_or(0));
            self.put(self.index + 1, v(0) | (v(1) << 32));
            if words == 3 {
                self.put(self.index + 2, v(2) | (v(3) << 32));
            }
        }
        self.index += words;
    }

    /// `nvkvSetSeq64_1U..4U` (`NVKV_SET_SEQ64_*`): one word per value, consecutive keys.
    pub fn seq64(&mut self, index: u64, key: u64, values: &[u64]) {
        let n = values.len() as u64;
        if self.room(1 + n) {
            self.put(self.index, instruction(OPCODE_SEQ64, index, key, n));
            for (i, &v) in values.iter().enumerate() {
                self.put(self.index + 1 + i as u64, v);
            }
        }
        self.index += 1 + n;
    }

    /// `nvkvSetArray64` (`NVKV_SET_ARRAY64`)
    pub fn array64(&mut self, index: u64, key: u64, values: &[u64]) {
        let n = values.len() as u64;
        if self.room(1 + n) {
            self.put(self.index, instruction(OPCODE_ARRAY64, index, key, n));
            for (i, &v) in values.iter().enumerate() {
                self.put(self.index + 1 + i as u64, v);
            }
        }
        self.index += 1 + n;
    }

    /// `nvkvSetArray32` (`NVKV_SET_ARRAY32`): packed, zero padded to a word.
    pub fn array32(&mut self, index: u64, key: u64, values: &[u32]) {
        let n = values.len() as u64;
        let words = words_for_bytes(n * 4);
        if self.room(1 + words) {
            self.put(self.index, instruction(OPCODE_ARRAY32, index, key, n));
            let at = ((self.index + 1) * 8) as usize;
            for (i, &v) in values.iter().enumerate() {
                self.buf[at + i * 4..at + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            for b in &mut self.buf[at + values.len() * 4..at + (words * 8) as usize] {
                *b = 0;
            }
        }
        self.index += 1 + words;
    }

    /// `nvkvSetArray8` (`NVKV_SET_ARRAY8`, `NVKV_SET_VALUE`): zero padded to a word.
    pub fn array8(&mut self, index: u64, key: u64, bytes: &[u8]) {
        let n = bytes.len() as u64;
        let words = words_for_bytes(n);
        if self.room(1 + words) {
            self.put(self.index, instruction(OPCODE_ARRAY8, index, key, n));
            self.put_bytes(self.index + 1, bytes, words);
        }
        self.index += 1 + words;
    }

    /// `nvkvSetString8` (`NVKV_SET_STRING8_LEN`): the string up to its first NUL within `max_len` bytes
    /// (`portStringLengthSafe`), always sent with one NUL, the count including it.
    pub fn string8(&mut self, index: u64, key: u64, s: &[u8], max_len: usize) {
        let window = &s[..s.len().min(max_len)];
        let len = window.iter().position(|&b| b == 0).unwrap_or(window.len());
        let size = len as u64 + 1;
        let words = words_for_bytes(size);
        if self.room(1 + words) {
            self.put(self.index, instruction(OPCODE_ARRAY8, index, key, size));
            self.put_bytes(self.index + 1, &window[..len], words);
        }
        self.index += 1 + words;
    }
}

/// One `keyHandler` call of `nvkvDecode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item<'a> {
    /// Word index of the instruction (`decodeIndex`).
    pub decode_index: u64,
    pub index: u64,
    pub key: u64,
    pub value: Value<'a>,
}

/// `NVKVValue`: scalars of IMM32/SEQ32 (`U32`) and SEQ64 (`U64`) come one call per key; arrays in one call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value<'a> {
    U32(u32),
    U64(u64),
    /// `count` bytes.
    Array8(&'a [u8]),
    /// `count` little-endian `u32`s (`bytes.len() == 4 * count`).
    Array32(&'a [u8]),
    /// `count` little-endian `u64`s (`bytes.len() == 8 * count`).
    Array64(&'a [u8]),
}

impl Value<'_> {
    /// `valueCount`
    pub fn count(&self) -> usize {
        match *self {
            Value::U32(_) | Value::U64(_) => 1,
            Value::Array8(b) => b.len(),
            Value::Array32(b) => b.len() / 4,
            Value::Array64(b) => b.len() / 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// `NV_ERR_OUT_OF_RANGE`: an instruction's values reach past `max_words`.
    OutOfRange { decode_index: u64 },
    /// `NV_ERR_INVALID_COMMAND`: an opcode above 5.
    InvalidCommand { decode_index: u64, word: u64 },
}

fn word(kv: &[u8], i: u64) -> u64 {
    let at = (i * 8) as usize;
    let mut b = [0u8; 8];
    b.copy_from_slice(&kv[at..at + 8]);
    u64::from_le_bytes(b)
}

/// `nvkvDecode(keyHandler, pKV, maxKVCount, ctx)`: `max_words` is clamped to the buffer; `handler` returns
/// `false` to stop early (still `Ok`, as `NV_OK`).
pub fn decode<'a>(
    kv: &'a [u8],
    max_words: u64,
    mut handler: impl FnMut(Item<'a>) -> bool,
) -> Result<(), DecodeError> {
    let max = max_words.min((kv.len() / 8) as u64);
    let mut i = 0u64;
    while i < max {
        let decode_index = i;
        let w = word(kv, i);
        i += 1;
        let key = w & 0xffff;
        let index = (w >> 16) & 0xfff;
        let opcode = (w >> 28) & 0xf;
        let count = w >> 32;
        let call = |key: u64, value: Value<'a>| Item {
            decode_index,
            index,
            key,
            value,
        };
        match opcode {
            OPCODE_IMM32 => {
                if !handler(call(key, Value::U32(count as u32))) {
                    return Ok(());
                }
            }
            OPCODE_SEQ32 => {
                let words = words_for_bytes(count * 4);
                if i + words > max {
                    return Err(DecodeError::OutOfRange { decode_index });
                }
                let base = (i * 8) as usize;
                for v in 0..count {
                    let at = base + (v * 4) as usize;
                    let mut b = [0u8; 4];
                    b.copy_from_slice(&kv[at..at + 4]);
                    if !handler(call(key + v, Value::U32(u32::from_le_bytes(b)))) {
                        return Ok(());
                    }
                }
                i += words;
            }
            OPCODE_SEQ64 => {
                if i + count > max {
                    return Err(DecodeError::OutOfRange { decode_index });
                }
                for v in 0..count {
                    if !handler(call(key + v, Value::U64(word(kv, i + v)))) {
                        return Ok(());
                    }
                }
                i += count;
            }
            OPCODE_ARRAY8 | OPCODE_ARRAY32 | OPCODE_ARRAY64 => {
                let elem = match opcode {
                    OPCODE_ARRAY8 => 1,
                    OPCODE_ARRAY32 => 4,
                    _ => 8,
                };
                let words = words_for_bytes(count * elem);
                if i + words > max {
                    return Err(DecodeError::OutOfRange { decode_index });
                }
                let at = (i * 8) as usize;
                let bytes = &kv[at..at + (count * elem) as usize];
                let value = match opcode {
                    OPCODE_ARRAY8 => Value::Array8(bytes),
                    OPCODE_ARRAY32 => Value::Array32(bytes),
                    _ => Value::Array64(bytes),
                };
                if !handler(call(key, value)) {
                    return Ok(());
                }
                i += words;
            }
            _ => {
                return Err(DecodeError::InvalidCommand {
                    decode_index,
                    word: w,
                })
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "nvkv_tests.rs"]
mod tests;
