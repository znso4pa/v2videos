//! AC 系数的**本地位缓存 + 合并查表**。
//!
//! 原来的热路径每个系数要走 `Vlc::decode`（快表 + 位游标回写）、再查
//! `AC_INDEX_DECODE`、再 `r.bit()` 读符号 —— 三次位读取 + 两次表查找 + 一次跨 crate
//! 调用。这里按 `mpeg12` 的做法在块内维护一个左对齐的 64 位缓存，并把
//! 「码长 + last + run + level + 是否 escape」压进一张 11 位快表：一个系数一次查表、
//! 一次 `advance`。长码从本地建的前缀树走；escape / 尾部不足 24 位时交还给
//! `BitReader` 走原路径（`mb::decode_ac_coeff`），保证错误语义与逐位一致。
//!
//! 表是从 `v2v_tables` 里的 `AC_TABLES` / `AC_INDEX_DECODE` / `AC_LAST_DECODE`
//! 派生出来的缓存，不改任何真源数据。

use crate::tables;

/// 快表位宽：11 位（2048 × 4 字节 = 8 KB/表，两套码表同时活 16 KB）。
/// 9 位只覆盖约四成长的码；11 位把长码树走压低到少数符号，实测又省 3% 左右。
pub(crate) const AC_LUT_BITS: u32 = 11;

/// 每个编码集的合并表。
pub(crate) struct AcTable {
    /// 2^11 个槽：`0` = 长码 / 未定义（走前缀树）；否则低 5 位码长、
    /// bit5 = escape、bit6 = last、bits7..13 = run、bits13..21 = level。
    /// 定长 `Box<[u32; N]>`：下标上界写在类型里，逐系数查表不再有边界检查。
    slots: Box<[u32; 1 << AC_LUT_BITS]>,
    /// 前缀树：`> 0` 子节点下标，`< 0` 叶子（符号 = `-值 - 1`），`0` 未定义。
    nodes: Vec<[i32; 2]>,
    /// 每个符号的合并信息：bit0 = last、bits1..7 = run、bits7..15 = level。
    info: Vec<u32>,
    last_sym: usize,
}

impl AcTable {
    fn build(cs: usize) -> Self {
        let size = tables::AC_SIZES[cs] as usize;
        let last_sym = size - 1;
        let idx_dec = &tables::AC_INDEX_DECODE[cs];
        let last_decode = tables::AC_LAST_DECODE[cs] as usize;
        let src = &tables::AC_TABLES[cs];

        let mut nodes: Vec<[i32; 2]> = vec![[0, 0]];
        let mut info = vec![0u32; size];
        let mut slots = Box::new([0u32; 1 << AC_LUT_BITS]);

        for sym in 0..size {
            let e = src[sym];
            let (code, len) = (e[0], e[1]);
            if len == 0 {
                continue;
            }
            if sym == last_sym {
                // escape：码本身正常进快表（带 kind=1），后续位交回慢路径。
                if len <= AC_LUT_BITS {
                    let slot = len | ((1u32) << 5);
                    let base = (code << (AC_LUT_BITS - len)) as usize;
                    slots[base..base + (1usize << (AC_LUT_BITS - len))].fill(slot);
                }
            } else {
                let run = idx_dec[sym][0];
                let level = idx_dec[sym][1];
                let last = sym >= last_decode;
                info[sym] = (last as u32) | (run << 1) | (level << 7);
                if len <= AC_LUT_BITS {
                    let slot = len | ((last as u32) << 6) | (run << 7) | (level << 13);
                    let base = (code << (AC_LUT_BITS - len)) as usize;
                    slots[base..base + (1usize << (AC_LUT_BITS - len))].fill(slot);
                }
            }
            // 前缀树（所有长度的码都放，长码从根走）。
            let mut cur = 0usize;
            for i in (0..len).rev() {
                let bit = ((code >> i) & 1) as usize;
                if i == 0 {
                    nodes[cur][bit] = -(sym as i32) - 1;
                } else {
                    let next = nodes[cur][bit];
                    if next > 0 {
                        cur = next as usize;
                    } else {
                        nodes.push([0, 0]);
                        let ni = nodes.len() - 1;
                        nodes[cur][bit] = ni as i32;
                        cur = ni;
                    }
                }
            }
        }
        Self {
            slots,
            nodes,
            info,
            last_sym,
        }
    }
}

/// 某个编码集的合并表（首次用到时建一次）。
pub(crate) fn ac_table(cs: usize) -> &'static AcTable {
    static V: std::sync::OnceLock<Vec<AcTable>> = std::sync::OnceLock::new();
    &V.get_or_init(|| (0..8).map(AcTable::build).collect())[cs]
}

/// 块内位缓存：左对齐的 64 位窗口（与 `mpeg12` 的 `BitCache` 同构）。
pub(crate) struct BitCache<'a> {
    data: &'a [u8],
    pos: usize,
    end_bits: usize,
    cache: u64,
    valid: u32,
}

impl<'a> BitCache<'a> {
    #[inline]
    pub(crate) fn new(data: &'a [u8], pos: usize) -> Self {
        let mut c = Self {
            data,
            pos,
            end_bits: data.len() * 8,
            cache: 0,
            valid: 0,
        };
        c.refill();
        c
    }

    #[inline]
    fn read64(&self, at: usize) -> u64 {
        let byte = at >> 3;
        match self.data.get(byte..byte + 8) {
            Some(s) => u64::from_be_bytes(s.try_into().unwrap()),
            None => {
                let mut w = 0u64;
                for i in 0..8usize {
                    w = (w << 8) | *self.data.get(byte + i).unwrap_or(&0) as u64;
                }
                w
            }
        }
    }

    #[inline]
    fn refill(&mut self) {
        if self.valid >= 32 {
            return;
        }
        let keep = self.valid as usize;
        let at = self.pos + keep;
        let off = (at & 7) as u32;
        let w = self.read64(at) << off;
        self.cache |= w >> keep;
        self.valid = 64.min(keep as u32 + 64 - off);
    }

    /// 偷看 24 位（最长 AC 码 23 位 + 1 位符号）。
    #[inline(always)]
    pub(crate) fn peek24(&mut self) -> u32 {
        if self.valid < 24 {
            self.refill();
        }
        (self.cache >> 40) as u32
    }

    #[inline(always)]
    pub(crate) fn advance(&mut self, n: u32) {
        debug_assert!(self.valid >= n);
        self.cache <<= n;
        self.valid -= n;
        self.pos += n as usize;
    }

    #[inline]
    pub(crate) fn bits_left(&self) -> usize {
        self.end_bits.saturating_sub(self.pos)
    }

    #[inline]
    pub(crate) fn pos(&self) -> usize {
        self.pos
    }
}

/// 从缓存里解一个**普通** AC 系数（含符号位）。
///
/// 返回 `None` 表示交回慢路径：escape、未定义前缀、或需要从根走但位数不足
/// （调用方已保证有 24 位，所以这里只剩前两种）。命中 `None` 时**不改缓存**。
#[inline(always)]
pub(crate) fn decode_cached(table: &AcTable, c: &mut BitCache<'_>) -> Option<(bool, u32, i32)> {
    let w = c.peek24();
    let slot = table.slots[(w >> (24 - AC_LUT_BITS)) as usize];
    if slot != 0 {
        if (slot >> 5) & 1 != 0 {
            return None; // escape
        }
        let len = slot & 31;
        let sign = (w >> (23 - len)) & 1;
        c.advance(len + 1);
        let last = (slot >> 6) & 1 != 0;
        let run = (slot >> 7) & 63;
        let level = ((slot >> 13) & 255) as i32;
        return Some((last, run, if sign != 0 { -level } else { level }));
    }
    // 长码：从根走本地前缀树。
    let mut cur = 0usize;
    let mut len = 0u32;
    loop {
        let bit = ((w >> (23 - len)) & 1) as usize;
        len += 1;
        let next = table.nodes[cur][bit];
        if next < 0 {
            let sym = (-next - 1) as usize;
            if sym == table.last_sym {
                return None; // escape
            }
            let info = table.info[sym];
            let sign = (w >> (23 - len)) & 1;
            c.advance(len + 1);
            let last = info & 1 != 0;
            let run = (info >> 1) & 63;
            let level = ((info >> 7) & 255) as i32;
            return Some((last, run, if sign != 0 { -level } else { level }));
        }
        if next == 0 || len >= 23 {
            return None;
        }
        cur = next as usize;
    }
}
