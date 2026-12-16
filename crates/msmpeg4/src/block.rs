//! 系数（AC）解码 —— MP43 里最硬的一核。
//!
//! 一串系数按 RL（run-level）前缀码走，外加**三种 escape**：
//!
//! ```text
//!   普通：解出 (run, level, last)
//!   escape 码之后看两位：
//!     1x → 第一 escape：再解一个 RL 码，run 照用，level += max_level[last][run] * qmul
//!     01 → 第二 escape：再解一个 RL 码，run += max_run[last][level/qmul]，level 用解出的
//!     00 → 第三 escape：last(1) + run(6) + level(8 位有符号) 明文给出
//! ```
//!
//! 反量化：`level > 0 ? level*qmul + qadd : level*qmul - qadd`。
//! MS-MPEG-4 v3 的第三 escape 是 1+6+8 位。**`run_diff` 是帧内/帧间的唯一差别**：
//! 帧内 0、帧间 1，只作用在第二 escape 的 run 上。
//!
//! 剩下的就是 **MS-MPEG-4 自己的那部分**：6 张标准 RL 表的派发表，以及块解码
//! 用的上下文 `AcCtx`。容器（`RlTable`）与解码/编码逻辑在 `v2v-kernel::rl`。

use crate::tables;
use std::sync::OnceLock;
use v2v_kernel::bitreader::BitReader;
use crate::version::Version;
use v2v_kernel::error::{Error, Result};
use v2v_kernel::rl::RlTable;

/// `ff_rl_table` 的 6 张表：0/1/2 = 帧内亮度（低 / 高 / 中运动），3/4/5 = 色度 / 帧间。
///
/// ⚠️ **解码端与编码端共用这一份** —— 这张派发表以前在 `frame.rs` 与 `encode.rs`
/// 里各写了一遍（逐项参数完全相同）。按 AGENTS.md「一张派发表只有一份真源」：
/// 加表、改 `last`、换码表都只改这里。
///
/// 2 与 5 是 MPEG-4 的通用表（`ff_mpeg4_rl_intra` / `ff_h263_rl_inter`，各 102 项）——
/// 都已经生成好了。P 帧的 `rl_table_index = 2` 会落到 5（`3 + 2`）。
///
/// 下标越界**明确报 Unsupported**，不猜一张表顶上（读坏帧头时 `rl_table_index`
/// 可以到 3 以上）。
///
/// ⚠️ 是自由函数而不是 `RlTable::for_standard`：`RlTable` 现在住在 `v2v-kernel`，
/// 而 Rust **不允许**给外部类型写 inherent impl。
pub fn rl_table_for_standard(index: usize) -> Result<RlTable> {
    Ok(match index {
        0 => RlTable::new(&tables::RL0_VLC, &tables::RL0_RUN, &tables::RL0_LEVEL, 85),
        1 => RlTable::new(&tables::RL2_VLC, &tables::RL2_RUN, &tables::RL2_LEVEL, 119),
        2 => RlTable::new(
            &tables::RL_INTRA_VLC,
            &tables::RL_INTRA_RUN,
            &tables::RL_INTRA_LEVEL,
            67,
        ),
        3 => RlTable::new(&tables::RL1_VLC, &tables::RL1_RUN, &tables::RL1_LEVEL, 81),
        4 => RlTable::new(&tables::RL4_VLC, &tables::RL4_RUN, &tables::RL4_LEVEL, 99),
        5 => RlTable::new(
            &tables::RL_INTER_VLC,
            &tables::RL_INTER_RUN,
            &tables::RL_INTER_LEVEL,
            58,
        ),
        _ => return Err(Error::Unsupported(format!("RL 表下标 {index}"))),
    })
}


/// 编码端用的**缓存版**：`RlTable` 只取决于静态码表、与帧数据无关，建一次全局共享
/// （解码端 `DecodeTables` 已有同款缓存，这里补上编码侧的）。
pub(crate) fn rl_table_cached(index: usize) -> Result<&'static RlTable> {
    static TABLES: [OnceLock<RlTable>; 6] = [const { OnceLock::new() }; 6];
    if index >= TABLES.len() {
        return Err(Error::Unsupported(format!("RL 表下标 {index}")));
    }
    Ok(TABLES[index].get_or_init(|| {
        rl_table_for_standard(index).expect("静态 RL 表下标一定有效")
    }))
}

/// 解码用的 RL 表：`RlTable` 加一张本地的 `AC_FAST_BITS` 位快表。
///
/// 与 `RlTable` 自带的 9 位快表相比，这里用 10 位（多覆盖一段码长），
/// 并且配合 [`BitCache`]：整块系数走本地 64 位位缓存，符号与符号位都不再
/// 每次经过 `BitReader` 的边界检查；只有长码才同步回 `BitReader` 慢路。
const AC_FAST_BITS: u32 = 12;

pub(crate) struct RlDec {
    rl: RlTable,
    fast: Vec<u32>,
}

impl RlDec {
    pub(crate) fn new(rl: RlTable) -> Self {
        let n = rl.len();
        let mut fast = vec![0u32; 1 << AC_FAST_BITS];
        for sym in 0..=n {
            let Some((code, len)) = rl.code_len(sym) else {
                continue;
            };
            if len == 0 || len > AC_FAST_BITS {
                continue;
            }
            let (run_v, level_v) = if sym == n {
                (66u32, 0u32) // escape
            } else {
                let (run, level, last) = rl.symbol(sym);
                let mut r = run as u32 + 1;
                if last {
                    r += 192;
                }
                (r, (level as u32) & 0xff)
            };
            let entry = len | (run_v << 5) | (level_v << 14);
            let base = (code << (AC_FAST_BITS - len)) as usize;
            fast[base..base + (1 << (AC_FAST_BITS - len))].fill(entry);
        }
        Self { rl, fast }
    }

    #[inline(always)]
    fn fast_symbol(&self, c: &mut BitCache, qmul: i32, qadd: i32) -> Option<(i32, i32)> {
        if c.bits_left() < AC_FAST_BITS as usize {
            return None;
        }
        c.need(AC_FAST_BITS).ok()?;
        let e = self.fast[c.peek(AC_FAST_BITS) as usize];
        if e == 0 {
            return None;
        }
        let len = e & 0x1f;
        c.consume(len);
        let run = ((e >> 5) & 0x1ff) as i32;
        // level 字节为 0 = escape：必须是字面 0，不能乘 qmul 加 qadd。
        let lv = (((e >> 14) & 0xff) as u8 as i8) as i32;
        let level = if lv == 0 { 0 } else { lv * qmul + qadd };
        Some((run, level))
    }

    #[inline(always)]
    fn symbol(
        &self,
        c: &mut BitCache,
        r: &mut BitReader,
        qmul: i32,
        qadd: i32,
    ) -> Result<(i32, i32)> {
        if let Some(v) = self.fast_symbol(c, qmul, qadd) {
            return Ok(v);
        }
        self.slow_symbol(c, r, qmul, qadd)
    }

    #[cold]
    #[inline(never)]
    fn slow_symbol(
        &self,
        c: &mut BitCache,
        r: &mut BitReader,
        qmul: i32,
        qadd: i32,
    ) -> Result<(i32, i32)> {
        r.set_pos(c.pos);
        let res = self.rl.decode_symbol(r, qmul, qadd);
        c.reset_from(r);
        let (run, level, _) = res?;
        Ok((run, level))
    }
}

/// 块内系数解码的本地 64 位位缓存（MSB 优先）。
struct BitCache<'a> {
    data: &'a [u8],
    pos: usize,
    total: usize,
    buf: u64,
    nbits: u32,
}

impl<'a> BitCache<'a> {
    #[inline]
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            total: data.len().saturating_mul(8),
            buf: 0,
            nbits: 0,
        }
    }
    #[inline]
    fn reset_from(&mut self, r: &BitReader) {
        self.pos = r.bit_pos();
        self.buf = 0;
        self.nbits = 0;
    }
    #[inline]
    fn bits_left(&self) -> usize {
        self.total - self.pos
    }
    #[inline]
    fn refill(&mut self) {
        if self.nbits >= 48 {
            return;
        }
        let start = self.pos + self.nbits as usize;
        if start >= self.total {
            return;
        }
        let byte = start >> 3;
        let off = (start & 7) as u32;
        let w = (match self.data.get(byte..byte + 8) {
            Some(s) => u64::from_be_bytes(s.try_into().unwrap()),
            None => {
                let mut w = 0u64;
                for i in 0..8usize {
                    w = (w << 8) | *self.data.get(byte + i).unwrap_or(&0) as u64;
                }
                w
            }
        }) << off;
        let avail = (self.total - start).min((64 - off) as usize) as u32;
        let space = 64 - self.nbits;
        let take = space.min(avail);
        if take == 0 {
            return;
        }
        let top = if take == 64 { w } else { w >> (64 - take) };
        self.buf |= top << (64 - self.nbits - take);
        self.nbits += take;
    }
    #[inline]
    fn need(&mut self, n: u32) -> Result<()> {
        if self.nbits < n {
            self.refill();
        }
        if self.nbits < n {
            return Err(Error::Eof);
        }
        Ok(())
    }
    #[inline]
    fn peek(&self, n: u32) -> u32 {
        (self.buf >> (64 - n)) as u32
    }
    #[inline]
    fn consume(&mut self, n: u32) {
        self.buf <<= n;
        self.nbits -= n;
        self.pos += n as usize;
    }
    #[inline]
    fn bit(&mut self) -> Result<u32> {
        self.need(1)?;
        let v = (self.buf >> 63) as u32;
        self.consume(1);
        Ok(v)
    }
    #[inline]
    fn u(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.need(n)?;
        let v = self.peek(n);
        self.consume(n);
        Ok(v)
    }
}

/// 从 `i` 开始解一串系数，写入 `block`（已按扫描序展开到自然序由调用方做）。
///
/// `run_diff`：它只加在**第二 escape** 的 run 上。取值**按版本不同**：
/// 帧内 = `version.intra_run_diff()`、帧间 = `version.inter_run_diff()`
/// （见 `Version` 的说明 —— 注意帧间那一条是「**只有 V2 是 0**」）。
///
/// 解出来的系数**直接按 `scan` 落进 `block`** —— 一趟到底。
///
/// ⚠️ 原来是「攒进 `ctx.out`，调用方再遍历一遍落位」：每个系数多一次 `Vec::push`，
/// 外加调用方那趟的**两次边界检查**（`scan[i]` 与 `block[..]`）。
/// 采样里这个函数占整条解码的四成，所以这一趟值得省。
pub fn decode_ac(
    rl: &RlDec,
    r: &mut BitReader,
    qmul: i32,
    qadd: i32,
    run_diff: i32,
    start_i: i32,
    block: &mut [i16; 64],
    scan: &[u8; 64],
    ctx: &mut AcCtx,
) -> Result<()> {
    decode_ac_inner::<false>(rl, r, qmul, qadd, run_diff, start_i, block, scan, ctx)?;
    Ok(())
}

/// 同 `decode_ac`，额外返回**写入过的自然序系数位图**（bit `idx` = `block[idx]` 被写过）。
///
/// 帧内块的反量化只处理这份掩码里的项，避免对 63 个恒为零的 AC 位置逐一判非零。
pub(crate) fn decode_ac_tracked(
    rl: &RlDec,
    r: &mut BitReader,
    qmul: i32,
    qadd: i32,
    run_diff: i32,
    start_i: i32,
    block: &mut [i16; 64],
    scan: &[u8; 64],
    ctx: &mut AcCtx,
) -> Result<u64> {
    decode_ac_inner::<true>(rl, r, qmul, qadd, run_diff, start_i, block, scan, ctx)
}

fn decode_ac_inner<const TRACK: bool>(
    rl: &RlDec,
    r: &mut BitReader,
    qmul: i32,
    qadd: i32,
    run_diff: i32,
    start_i: i32,
    block: &mut [i16; 64],
    scan: &[u8; 64],
    ctx: &mut AcCtx,
) -> Result<u64> {
    let mut c = BitCache::new(r.data(), r.bit_pos());
    let out = decode_ac_cached::<TRACK>(rl, r, &mut c, qmul, qadd, run_diff, start_i, block, scan, ctx);
    r.set_pos(c.pos);
    out
}

fn decode_ac_cached<const TRACK: bool>(
    rl: &RlDec,
    r: &mut BitReader,
    c: &mut BitCache,
    qmul: i32,
    qadd: i32,
    run_diff: i32,
    start_i: i32,
    block: &mut [i16; 64],
    scan: &[u8; 64],
    ctx: &mut AcCtx,
) -> Result<u64> {
    let mut i = start_i;
    let mut mask = 0u64;

    loop {
        let (run, mut level) = rl.symbol(c, r, qmul, qadd)?;
        let mut needs_sign = true;

        if level == 0 {
            // ---- escape ----
            if c.bit()? == 1 {
                // 第一 escape：再解一个 RL 符号，run 照用，level 补上该 (last,run) 的上界
                let (run2, lvl2) = rl.symbol(c, r, qmul, qadd)?;
                let base = run2 - if run2 >= 192 { 192 } else { 0 };
                let li = usize::from(run2 >= 192);
                i += run2;
                level = lvl2 + rl.rl.max_level_at(li, ((base - 1) & 63) as usize) * qmul;
            } else if c.bit()? == 1 {
                // 第二 escape：再解一个 RL 符号，run 再补上该 (last, level) 的上界（+run_diff）
                let (run2, lvl2) = rl.symbol(c, r, qmul, qadd)?;
                let li = usize::from(run2 >= 192);
                let lv = (lvl2 / qmul).clamp(0, 63) as usize;
                i += run2 + rl.rl.max_run_at(li, lv as i32) + run_diff;
                level = lvl2;
            } else if ctx.version.is_wmv() {
                // 第三 escape（**WMV1/WMV2 的变长版**）
                //
                // ⚠️ 「level 用几位、run 用几位」**一帧只读一次**，之后同一帧里的
                // 第三 escape 全部沿用（`esc3_level_length` 在帧头解析的末尾归零）。
                // 所以这段必须跨块、跨宏块保持状态 —— 当成无状态写会从第二个
                // 第三 escape 起全体错位。
                let last = c.bit()? != 0;
                if ctx.esc3_level_length == 0 {
                    let ll = if ctx.qscale < 8 {
                        // 码率低时频谱稀疏，长度用 3 位直接给，0 是转义。
                        let v = c.u(3)?;
                        if v == 0 {
                            8 + c.u(1)?
                        } else {
                            v
                        }
                    } else {
                        // 高 qscale：一元码，读到 1 为止（上限 8）。
                        let mut v = 2u32;
                        while v < 8 && c.bit()? == 0 {
                            v += 1;
                        }
                        v
                    };
                    ctx.esc3_level_length = ll;
                    ctx.esc3_run_length = c.u(2)? + 3;
                }
                let raw_run = c.u(ctx.esc3_run_length)? as i32;
                let sign = c.bit()? != 0;
                let mag = c.u(ctx.esc3_level_length)? as i32;
                let l = if sign { -mag } else { mag };
                level = if l > 0 {
                    l * qmul + qadd
                } else {
                    l * qmul - qadd
                };
                i += raw_run + 1;
                if last {
                    i += 192;
                }
                needs_sign = false;
            } else {
                // 第三 escape（**V1/V2/V3 的定长版**）：last(1) + run(6) + level（有符号 8 位）
                let last = c.bit()? != 0;
                let raw_run = c.u(6)? as i32;
                let l = (c.u(8)? as u8) as i8 as i32;
                level = if l > 0 {
                    l * qmul + qadd
                } else {
                    l * qmul - qadd
                };
                i += raw_run + 1;
                if last {
                    i += 192;
                }
                needs_sign = false;
            }
        } else {
            i += run;
        }

        if needs_sign && c.bit()? != 0 {
            level = -level;
        }

        if i > 62 {
            i -= 192;
            if i & !63 != 0 {
                // ⚠️ **上游默认是「容忍」而不是报错**：`ff_msmpeg4_decode_block` 里
                // 只有当 `err_recognition` 含 `AV_EF_BITSTREAM|AV_EF_COMPLIANT` 时
                // 才返回错误；默认（0）打一行 "ignoring overflow" 就 `i = 63; break`。
                //
                // ⚠️ 注意 `break` 之前**不写这个系数**（上游也是先 break 再写，
                // 那条路根本走不到 `block[scan[i]] = level`）—— 多写一个系数会让
                // 那一块多出一个「凭空来的高频」，肉眼看不出来、逐像素一比就现形。
                //
                // 真实 MP42 流里确实会撞上（第一帧第 293 位），严格报错会把
                // ffmpeg 能解的流拒掉。
                break;
            }
            let idx = (scan[(i as usize) & 63] & 63) as usize;
            block[idx] = level as i16;
            if TRACK {
                mask |= 1u64 << idx;
            }
            break;
        }
        let idx = (scan[(i as usize) & 63] & 63) as usize;
        block[idx] = level as i16;
        if TRACK {
            mask |= 1u64 << idx;
        }
    }

    Ok(mask)
}

/// 解系数时的**版本相关上下文** —— 由调用方跨块持有。
///
/// 之所以要带着走：WMV1/WMV2 的第三 escape 长度**在帧内粘住**（见 `decode_ac`），
/// 一帧里第一次遇到时才读，之后所有块沿用。调用方（`Decoder`）每帧把它归零一次。
#[derive(Debug, Clone, Default)]
pub struct AcCtx {
    pub version: Version,
    /// 当前帧的 `qscale` —— 决定第三 escape 的长度前缀怎么读（`< 8` 与 `>= 8` 两条路）。
    pub qscale: u8,
    /// 第三 escape 的 level 位宽（0 = 这一帧还没遇到过第三 escape）。
    pub esc3_level_length: u32,
    /// 第三 escape 的 run 位宽。
    pub esc3_run_length: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testbit::BitWriter;
    use v2v_kernel::mc::ZIGZAG;
    use crate::tables;

    fn table0() -> RlTable {
        RlTable::new(&tables::RL0_VLC, &tables::RL0_RUN, &tables::RL0_LEVEL, 85)
    }

    fn dec0() -> RlDec {
        RlDec::new(table0())
    }

    #[test]
    fn derived_tables_are_consistent() {
        let t = table0();
        // max_level[last][run] 必须是该 (last,run) 下出现过的最大 level。
        // （`RlTable` 的字段是私有的，这里走公开访问器 —— 顺带证明访问器与
        // 内部索引是同一套语义。）
        for i in 0..t.len() {
            let (run, level, last) = t.symbol(i);
            let li = usize::from(last);
            assert!(t.max_level_at(li, run) >= level, "max_level 不是上界");
        }
        // 有一个 (last=0, run=0) 的 level=16 —— 抽查。
        assert_eq!(t.max_level_at(0, 0), 16);
    }

    #[test]
    fn decodes_a_normal_sequence() {
        let d = dec0();
        // 符号 0：level=1, run=0, last=0（表里 {0x1,2}）；符号 85 起是 last=1。
        let mut w = BitWriter::new();
        let (c0, l0) = (tables::RL0_VLC[0][0], tables::RL0_VLC[0][1]);
        w.put(c0, l0);
        w.put(0, 1); // 符号
        // 一个 last=1 的符号
        let idx = 85;
        let (c1, l1) = (tables::RL0_VLC[idx][0], tables::RL0_VLC[idx][1]);
        w.put(c1, l1);
        w.put(0, 1); // 符号
        let mut data = w.finish();
        data.extend_from_slice(&[0, 0]);

        let mut r = BitReader::new(&data);
        let mut blk = [0i16; 64];
        decode_ac(&d, &mut r, 1, 0, 0, 0, &mut blk, &ZIGZAG, &mut AcCtx::default()).unwrap();
        // 系数现在**直接按 `ZIGZAG` 落进 block**，所以查 block 而不是查列表。
        // run 打包为 `table_run + 1`，所以 run=0 的符号落在扫描位 1（0 是直流）。
        assert_eq!(blk[ZIGZAG[1] as usize], 1);
        // 第二个符号带 last：i += run+1+192，再因 i>62 减 192 → run+2。
        let at = tables::RL0_RUN[idx] as usize + 2;
        assert_eq!(blk[ZIGZAG[at] as usize], tables::RL0_LEVEL[idx] as i16);
        // 除了这两个位置，其余都该是 0。
        // ⚠️ `ZIGZAG` 是「扫描序 → 块下标」，所以要看的是**块下标**在不在
        // {`ZIGZAG[1]`, `ZIGZAG[at]`} 里 —— 拿 `ZIGZAG[i]` 去比是比错了对象。
        let hit = [ZIGZAG[1] as usize, ZIGZAG[at] as usize];
        for (i, &v) in blk.iter().enumerate() {
            if !hit.contains(&i) {
                assert_eq!(v, 0, "块下标 {i} 不该有系数");
            }
        }
    }

    #[test]
    fn decodes_the_third_escape() {
        let d = dec0();
        // escape 码 = RL0_VLC 的最后一项（下标 132）。
        let (ce, le) = (
            tables::RL0_VLC[tables::RL0_VLC.len() - 1][0],
            tables::RL0_VLC[tables::RL0_VLC.len() - 1][1],
        );
        let mut w = BitWriter::new();
        w.put(ce, le);
        w.put(0, 1); // b0 = 0
        w.put(0, 1); // b1 = 0  → 第三 escape
        w.put(1, 1); // last = 1
        w.put(5, 6); // run = 5
        w.put(7, 8); // level = 7（有符号 8 位）
        let data = w.finish();

        let mut r = BitReader::new(&data);
        let mut blk = [0i16; 64];
        decode_ac(&d, &mut r, 1, 0, 0, 0, &mut blk, &ZIGZAG, &mut AcCtx::default()).unwrap();
        // i = 0 + run(5) + 1 = 6，last → i += 192 → 198 → >62 → 198-192 = 6
        // 系数现在直接落在 `block` 上：**扫描序 6** 对应块下标 `ZIGZAG[6]`。
        assert_eq!(blk[ZIGZAG[6] as usize], 7);
        assert_eq!(blk.iter().filter(|&&v| v != 0).count(), 1);
    }

    #[test]
    fn dequantizes_inter_levels() {
        let d = dec0();
        let mut w = BitWriter::new();
        let (c0, l0) = (tables::RL0_VLC[0][0], tables::RL0_VLC[0][1]);
        w.put(c0, l0);
        w.put(1, 1); // 负号 → level = -1
        let (ce, le) = (
            tables::RL0_VLC[tables::RL0_VLC.len() - 1][0],
            tables::RL0_VLC[tables::RL0_VLC.len() - 1][1],
        );
        w.put(ce, le);
        w.put(0, 1);
        w.put(0, 1);
        w.put(1, 1); // last
        w.put(0, 6); // run 0
        w.put(1, 8); // level 1（有符号 8 位）
        let data = w.finish();

        // 帧内：qmul=1, qadd=0
        let mut r = BitReader::new(&data);
        let mut blk = [0i16; 64];
        decode_ac(&d, &mut r, 1, 0, 0, 0, &mut blk, &ZIGZAG, &mut AcCtx::default()).unwrap();
        assert_eq!(blk[ZIGZAG[1] as usize], -1);
        // 帧间：qmul=2*qscale(=4), qadd=(qscale-1)|1(=1)
        let mut r = BitReader::new(&data);
        let mut blk = [0i16; 64];
        decode_ac(&d, &mut r, 4, 1, 0, 0, &mut blk, &ZIGZAG, &mut AcCtx::default()).unwrap();
        assert_eq!(blk[ZIGZAG[1] as usize], -4 - 1); // -1*4 - 1
    }

    #[test]
    fn second_escape_adds_run_diff() {
        // 第二 escape 是帧内/帧间唯一不同的地方：`i += run + max_run[...] + run_diff`，
        // 帧内 run_diff = 0、帧间 = 1。
        let d = dec0();
        let (ce, le) = (
            tables::RL0_VLC[tables::RL0_VLC.len() - 1][0],
            tables::RL0_VLC[tables::RL0_VLC.len() - 1][1],
        );
        let (c0, l0) = (tables::RL0_VLC[0][0], tables::RL0_VLC[0][1]);
        let mut w = BitWriter::new();
        w.put(ce, le); // escape 码
        w.put(0, 1); // b0 = 0
        w.put(1, 1); // b1 = 1 → 第二 escape
        w.put(c0, l0); // 内层 RL 符号
        w.put(0, 1); // 内层符号位
        // 收尾用一个 last 符号（下标 85 起 last=1），否则循环会继续读
        let idx = 85;
        w.put(tables::RL0_VLC[idx][0], tables::RL0_VLC[idx][1]);
        w.put(0, 1);
        let data = w.finish();

        let mut r = BitReader::new(&data);
        let mut blk = [0i16; 64];
        decode_ac(&d, &mut r, 1, 0, 0, 0, &mut blk, &ZIGZAG, &mut AcCtx::default()).unwrap();
        let mut r = BitReader::new(&data);
        let mut blk2 = [0i16; 64];
        decode_ac(&d, &mut r, 1, 0, 1, 0, &mut blk2, &ZIGZAG, &mut AcCtx::default()).unwrap();

        // 系数现在直接落在 `block` 上，所以按**扫描序**把非零项读回来比。
        let scan_of = |b: &[i16; 64]| -> Vec<(usize, i16)> {
            (0..64)
                .filter(|&i| b[ZIGZAG[i] as usize] != 0)
                .map(|i| (i, b[ZIGZAG[i] as usize]))
                .collect()
        };
        let (intra, inter) = (scan_of(&blk), scan_of(&blk2));
        assert_eq!(intra.len(), 2);
        assert_eq!(inter.len(), 2);
        assert_eq!(
            inter[0].0,
            intra[0].0 + 1,
            "帧间的第二 escape 应当让 run 多走 1"
        );
        // 收尾符号的位置也跟着 +1
        assert_eq!(inter[1].0, intra[1].0 + 1);
        // level 不受 run_diff 影响
        assert_eq!(inter[0].1, intra[0].1);
    }
}
