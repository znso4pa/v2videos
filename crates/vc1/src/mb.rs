//! VC-1 的**宏块层**：I 帧与 P 帧的宏块语法 + 系数解码 + 重建。
//!
//! 对照上游：`vc1_block.c` 的 `vc1_decode_i_blocks()` / `vc1_decode_p_blocks()`、
//! `vc1_decode_i_block()` / `vc1_decode_intra_block()` / `vc1_decode_p_block()`、
//! `vc1_decode_ac_coeff()`，以及 `GET_MVDATA` / `GET_MQUANT` 两个宏。
//!
//! ## 三处最容易写错、而且错了不会报错的地方
//!
//! 1. **DC 预测是「全量」不是「差分」**：`dc_val` 里存的是**预测后的完整 DC**，
//!    下一块拿它当预测值。所以 `block[0] = dcdiff * scale` 已经是完整系数，
//!    逆变换出来直接就是像素（I 帧 `put_pixels_clamped` 是**覆盖**，不是叠加）。
//! 2. **P 帧的帧内块多一个 `+128`**：I 帧走 `put_pixels_clamped`（块值当像素用），
//!    P 帧的帧内块走 `put_signed_pixels_clamped`（块值 + 128 再夹取）。
//!    同一份系数在两处的像素差 128 —— 这是上游的写法，不是笔误。
//! 3. **AC 预测的「左 / 上」是内存布局里的行 / 列**：`res_fasttx` 下
//!    `left_blk_sh = 0`、`top_blk_sh = 3`（转置布局），别按名字想当然。

use v2v_kernel::{BitReader, Error, Result, Vlc};

use crate::decoder::Ctx;
use crate::idct;
use crate::mv::BmvType;
use crate::tables;

// ---- 前缀码（每张表建一次树，全局共用）----

fn vlc_u16(t: &[[u16; 2]]) -> Vlc {
    let v: Vec<[u32; 2]> = t.iter().map(|p| [p[0] as u32, p[1] as u32]).collect();
    Vlc::new(&v)
}

/// 宏块类型（I 帧的 CBP）：**就是** MS-MPEG-4 那张 `ff_msmp4_mb_i_vlc`。
pub(crate) fn vlc_mb_intra() -> &'static Vlc {
    static V: std::sync::OnceLock<Vlc> = std::sync::OnceLock::new();
    V.get_or_init(|| Vlc::new(&v2v_msmpeg4::tables::MB_INTRA))
}

/// DC 差分：`[dc_table_index][亮度/色度]`，同样是 MS-MPEG-4 那张 `ff_msmp4_dc_vlc`。
pub(crate) fn vlc_dc(table: usize, chroma: bool) -> &'static Vlc {
    static V: std::sync::OnceLock<Vec<Vlc>> = std::sync::OnceLock::new();
    let all = V.get_or_init(|| {
        let mut out = Vec::with_capacity(4);
        for t in 0..2 {
            for c in 0..2 {
                out.push(Vlc::new(&v2v_msmpeg4::tables::DC[t][c]));
            }
        }
        out
    });
    &all[table * 2 + chroma as usize]
}

/// AC 系数：8 个编码集各一张。
pub(crate) fn vlc_ac(codingset: usize) -> &'static Vlc {
    static V: std::sync::OnceLock<Vec<Vlc>> = std::sync::OnceLock::new();
    let all = V.get_or_init(|| {
        tables::AC_TABLES
            .iter()
            .map(|t| Vlc::new(t))
            .collect::<Vec<_>>()
    });
    &all[codingset]
}

pub(crate) fn vlc_p_cbpcy(tab: usize) -> &'static Vlc {
    static V: std::sync::OnceLock<Vec<Vlc>> = std::sync::OnceLock::new();
    &V.get_or_init(|| tables::P_CBPCY_VLC.iter().map(|t| vlc_u16(t)).collect())[tab]
}

pub(crate) fn vlc_p_mv_diff(tab: usize) -> &'static Vlc {
    static V: std::sync::OnceLock<Vec<Vlc>> = std::sync::OnceLock::new();
    &V.get_or_init(|| tables::P_MV_DIFF_VLC.iter().map(|t| vlc_u16(t)).collect())[tab]
}

pub(crate) fn vlc_ttmb(tab: usize) -> &'static Vlc {
    static V: std::sync::OnceLock<Vec<Vlc>> = std::sync::OnceLock::new();
    &V.get_or_init(|| tables::TTMB_VLC.iter().map(|t| vlc_u16(t)).collect())[tab]
}

pub(crate) fn vlc_ttblk(tab: usize) -> &'static Vlc {
    static V: std::sync::OnceLock<Vec<Vlc>> = std::sync::OnceLock::new();
    &V.get_or_init(|| tables::TTBLK_VLC.iter().map(|t| vlc_u16(t)).collect())[tab]
}

pub(crate) fn vlc_subblkpat(tab: usize) -> &'static Vlc {
    static V: std::sync::OnceLock<Vec<Vlc>> = std::sync::OnceLock::new();
    &V.get_or_init(|| tables::SUBBLKPAT_VLC.iter().map(|t| vlc_u16(t)).collect())[tab]
}

/// `vc1_i_pred_dc()` 里那张小表：`scale -> 1024/scale` 那一列「外边界值」。
/// 上游是函数内的局部静态表，照抄。
static DCPRED: [u16; 32] = [
    0, 1024, 512, 341, 256, 205, 171, 146, 128, 114, 102, 93, 85, 79, 73, 68, 64, 60, 57, 54, 51,
    49, 47, 45, 43, 41, 39, 38, 37, 35, 34, 33,
];

/// 色度 DC 定标与亮度**同一张表**。
///
/// ⚠️ 这里差点写错，留个记号：`ff_mpv_common_defaults()` 里 `c_dc_scale_table` 确实
/// 先被赋成 `ff_mpeg1_dc_scale_table`（整张表全是 8），但 `vc1dec.c` 的
/// `vc1_decode_init()` **紧接着把两张表都换成了** `ff_wmv3_dc_scale_table`：
/// ```c
/// s->y_dc_scale_table = ff_wmv3_dc_scale_table;
/// s->c_dc_scale_table = ff_wmv3_dc_scale_table;
/// ```
/// 只看第一处赋值会以为色度恒为 8 —— 实测那样整帧色度会偏 1..7 级
/// （判据是逐像素 0 差，立刻就红）。所以这里跟着亮度走。
#[inline]
fn c_dc_scale(y_dc_scale: i32) -> i32 {
    y_dc_scale
}

/// `offset_table[1]` 与 `size_table`：`GET_MVDATA` 里那两张本地小表。
static MV_OFFSET: [u8; 9] = [0, 1, 3, 7, 15, 31, 63, 127, 255];
static MV_SIZE: [u8; 6] = [0, 2, 3, 4, 5, 8];

/// `ff_vc1_pred_dc()` 里那句跨量化步长的换算：
/// `(int)((unsigned)v * y_dc_scale_table[q2] * ff_vc1_dqscale[i] + 0x20000) >> 18`。
///
/// ⚠️ **右移必须是算术右移**。上游先把 `(unsigned)` 乘积**转回 `int`** 再 `>> 18`，
/// 所以负数走的是算术右移；在 `u32` 上做逻辑右移会把 `-24` 变成 `16352` 这种
/// 大正数 —— 差值恰好是 `1 << 14`，不是「差一点」，而是整块 DC 被抬到天上。
/// 实测（2026-11-09）：一个 P 帧的帧内宏块因此 6 个块全饱和成 255，
/// 而且**只有这一块**错（要求邻居量化步长不同 + 邻居 DC 为负，两个条件同时成立才触发）。
#[inline]
fn dc_rescale(v: i32, q2: i32, dqscale_index: i32) -> i32 {
    let prod = (v as u32)
        .wrapping_mul(tables::DC_SCALE[q2.clamp(0, 31) as usize] as u32)
        .wrapping_mul(tables::DQSCALE[dqscale_index as usize])
        .wrapping_add(0x20000);
    (prod as i32) >> 18
}

/// `vc1_decode_ac_coeff()`：解一个 AC 系数（`(last, run, level)`）。
///
/// 热路径（非 escape）内联进来：每个块都要调用几十次，参数里的 VLC / 派生表
/// 由调用方按块提前取好，省掉逐系数一次 `OnceLock` + 表头下标与边界检查。
/// escape 分支很少走，单独冷函数，避免把热路径撑大而阻止内联。
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn decode_ac_coeff(
    r: &mut BitReader<'_>,
    vlc: &Vlc,
    codingset: usize,
    last_sym: usize,
    idx_dec: &[[u32; 2]; 185],
    last_decode: usize,
    esc3_level_length: &mut u32,
    esc3_run_length: &mut u32,
    esc59: bool,
) -> Result<(bool, u32, i32)> {
    let index = vlc.decode(r)?;
    if index != last_sym {
        let e = idx_dec[index];
        let run = e[0];
        let level = e[1] as i32;
        let last = index >= last_decode;
        let sign = r.bit()?;
        return Ok((last, run, (level ^ -(sign as i32)) + sign as i32));
    }
    decode_ac_coeff_escape(
        r,
        vlc,
        codingset,
        last_sym,
        idx_dec,
        last_decode,
        esc3_level_length,
        esc3_run_length,
        esc59,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn decode_ac_coeff_escape(
    r: &mut BitReader<'_>,
    vlc: &Vlc,
    codingset: usize,
    last_sym: usize,
    idx_dec: &[[u32; 2]; 185],
    last_decode: usize,
    esc3_level_length: &mut u32,
    esc3_run_length: &mut u32,
    esc59: bool,
) -> Result<(bool, u32, i32)> {
    let escape = decode210(r)?;
    let (run, level, last, sign);
    if escape != 2 {
        let index = vlc.decode(r)?;
        if index >= last_sym {
            return Err(Error::Bad("vc1: AC escape 的第二个下标越界".into()));
        }
        let e = idx_dec[index];
        let mut r0 = e[0];
        let mut l0 = e[1] as i32;
        let lst = index >= last_decode;
        if escape == 0 {
            let d = if lst {
                tables::AC_LAST_DELTA_LEVEL[codingset][r0 as usize]
            } else {
                tables::AC_DELTA_LEVEL[codingset][r0 as usize]
            };
            l0 += d as i32;
        } else {
            let d = if lst {
                tables::AC_LAST_DELTA_RUN[codingset][l0 as usize]
            } else {
                tables::AC_DELTA_RUN[codingset][l0 as usize]
            };
            r0 += d as u32 + 1;
        }
        run = r0;
        level = l0;
        last = lst;
        sign = r.bit()?;
    } else {
        last = r.bit()? != 0;
        if *esc3_level_length == 0 {
            if esc59 {
                // 表 59
                *esc3_level_length = r.u(3)?;
                if *esc3_level_length == 0 {
                    *esc3_level_length = r.u(2)? + 8;
                }
            } else {
                // 表 60
                *esc3_level_length = get_unary(r, 1, 6)? + 2;
            }
            *esc3_run_length = 3 + r.u(2)?;
        }
        run = r.u(*esc3_run_length)?;
        sign = r.bit()?;
        level = r.u(*esc3_level_length)? as i32;
    }
    Ok((last, run, (level ^ -(sign as i32)) + sign as i32))
}

fn decode210(r: &mut BitReader<'_>) -> Result<u32> {
    if r.bit()? != 0 {
        Ok(0)
    } else {
        Ok(2 - r.bit()?)
    }
}

/// `get_unary(stop, len)`：读到 `stop` 或读满 `len` 位为止，返回**没读到 stop 的位数**。
fn get_unary(r: &mut BitReader<'_>, stop: u32, len: u32) -> Result<u32> {
    let mut i = 0;
    while i < len {
        if r.bit()? == stop {
            break;
        }
        i += 1;
    }
    Ok(i)
}


/// 从本地位缓存解一个 AC 系数；escape / 尾部不足 24 位时交回 `BitReader` 慢路径。
macro_rules! next_ac {
    ($self:expr, $table:expr, $vlc:expr, $cs:expr, $last_sym:expr, $idx_dec:expr, $last_decode:expr, $esc59:expr, $c:expr) => {{
        if $c.bits_left() >= 24 {
            if let Some(v) = crate::ac::decode_cached($table, &mut $c) {
                v
            } else {
                $self.r.set_pos($c.pos());
                let v = decode_ac_coeff(
                    &mut $self.r,
                    $vlc,
                    $cs,
                    $last_sym,
                    $idx_dec,
                    $last_decode,
                    &mut $self.esc3_level_length,
                    &mut $self.esc3_run_length,
                    $esc59,
                )?;
                $c = crate::ac::BitCache::new($self.r.data(), $self.r.bit_pos());
                v
            }
        } else {
            $self.r.set_pos($c.pos());
            let v = decode_ac_coeff(
                &mut $self.r,
                $vlc,
                $cs,
                $last_sym,
                $idx_dec,
                $last_decode,
                &mut $self.esc3_level_length,
                &mut $self.esc3_run_length,
                $esc59,
            )?;
            $c = crate::ac::BitCache::new($self.r.data(), $self.r.bit_pos());
            v
        }
    }};
}

impl Ctx<'_, '_> {
    // ================= I 帧 =================

    /// `vc1_decode_i_blocks()`。
    pub(crate) fn decode_i_blocks(&mut self) -> Result<()> {
        let y_idx = self.hdr.y_ac_table_index.unwrap_or(0);
        self.codingset = match y_idx {
            0 => {
                if self.hdr.pqindex <= 8 {
                    tables::CS_HIGH_RATE_INTRA as usize
                } else {
                    tables::CS_LOW_MOT_INTRA as usize
                }
            }
            1 => tables::CS_HIGH_MOT_INTRA as usize,
            _ => tables::CS_MID_RATE_INTRA as usize,
        };
        self.codingset2 = self.coding_set2();
        self.vlc_ac1 = vlc_ac(self.codingset);
        self.vlc_ac2 = vlc_ac(self.codingset2);
        self.ac1 = crate::ac::ac_table(self.codingset);
        self.ac2 = crate::ac::ac_table(self.codingset2);
        // I 帧的 DC 定标整帧一样（y 与 c 各查各的表）。
        self.y_dc_scale = tables::DC_SCALE[self.hdr.pq as usize] as i32;
        self.c_dc_scale = c_dc_scale(self.y_dc_scale);

        for mby in 0..self.mb_height {
            for mbx in 0..self.mb_width {
                *self.last_mb = (mbx, mby);
                *self.last_bits = self.r.bit_pos();
                self.decode_i_mb(mbx, mby)?;
                // ⚠️ 顺序不能换：上游 `vc1_decode_i_blocks` 是
                // 「解宏块 → overlap → 写像素 → 环路滤波」。本实现写像素是立刻做的，
                // 所以只剩「解 → overlap → 环路滤波」，而环路滤波必须**在 overlap
                // 之后**（它滤的边可能刚被 overlap 改过）。
                self.i_overlap_filter(mbx, mby);
                if self.loop_filter {
                    self.i_loop_filter(mbx, mby);
                }
            }
        }
        Ok(())
    }

    /// `c_ac_table_index` -> `codingset2`（I / P 帧同一段逻辑）。
    fn coding_set2(&self) -> usize {
        match self.hdr.c_ac_table_index {
            0 => {
                if self.hdr.pqindex <= 8 {
                    tables::CS_HIGH_RATE_INTER as usize
                } else {
                    tables::CS_LOW_MOT_INTER as usize
                }
            }
            1 => tables::CS_HIGH_MOT_INTER as usize,
            _ => tables::CS_MID_RATE_INTER as usize,
        }
    }

    fn decode_i_mb(&mut self, mbx: usize, mby: usize) -> Result<()> {
        let cbp = self.vlc_intra.decode(&mut self.r)? as u32;
        let ac_pred = self.r.bit()? != 0;
        // ⚠️ 重叠平滑真的在跑的时候，I 帧的块值是**以 0 为中心**的残差
        // （写像素时要 +128）。上游 `vc1_decode_i_blocks`：
        //   if (overlap && pq >= 9) { overlap; vc1_put_blocks_clamped(v, 1); }
        //   else                    { vc1_put_blocks_clamped(v, 0); }
        // 漏掉这个 +128，整帧会整体暗 128 级 —— 而且只在 `pq >= 9` 的 I 帧里现形。
        let signed = self.seq.overlap && self.hdr.pq >= 9;
        for k in 0..6usize {
            let mut val = (cbp >> (5 - k)) & 1;
            let bi = self.blk(mbx, mby, k);
            self.grids.mb_type[bi] = 1;
            if k < 4 {
                // 亮度块的 CBP 要**异或**邻居的「编码块预测」。
                let pred = self.coded_block_pred(mbx, mby, k);
                val ^= pred;
                self.grids.coded_block[bi] = val as u8;
            }
            let block = self.decode_i_block(mbx, mby, k, val != 0, ac_pred)?;
            self.put_block(mbx, mby, k, block, signed);
        }
        Ok(())
    }

    // ================= P 帧 =================

    /// `vc1_decode_p_blocks()`。
    pub(crate) fn decode_p_blocks(&mut self) -> Result<()> {
        // ⚠️ P 帧两个码表都从 `c_ac_table_index` 来（上游就是这样，不是笔误）。
        self.codingset = match self.hdr.c_ac_table_index {
            0 => {
                if self.hdr.pqindex <= 8 {
                    tables::CS_HIGH_RATE_INTRA as usize
                } else {
                    tables::CS_LOW_MOT_INTRA as usize
                }
            }
            1 => tables::CS_HIGH_MOT_INTRA as usize,
            _ => tables::CS_MID_RATE_INTRA as usize,
        };
        self.codingset2 = self.coding_set2();
        self.vlc_ac1 = vlc_ac(self.codingset);
        self.vlc_ac2 = vlc_ac(self.codingset2);
        self.ac1 = crate::ac::ac_table(self.codingset);
        self.ac2 = crate::ac::ac_table(self.codingset2);
        self.tt_index = (self.hdr.pq > 4) as usize + (self.hdr.pq > 12) as usize;

        for mby in 0..self.mb_height {
            for mbx in 0..self.mb_width {
                *self.last_mb = (mbx, mby);
                *self.last_bits = self.r.bit_pos();
                self.decode_p_mb(mbx, mby)?;
                // 与 I 帧同理：overlap 必须在环路滤波之前（见 `decode_i_blocks`）。
                self.p_overlap_filter(mbx, mby);
                if self.loop_filter {
                    self.p_loop_filter(mbx, mby);
                }
            }
        }
        Ok(())
    }

    /// `GET_MVDATA`：P 帧的「宏块类型」不是一个单独的 VLC —— 它**从 mv_diff 的下标推出来**。
    ///
    /// 返回 `(dmv_x, dmv_y, mb_intra, mb_has_coeffs)`。
    fn get_mvdata(&mut self) -> Result<(i32, i32, bool, bool)> {
        let qs = self.quarter_sample();
        let mut index = 1 + self.vlc_mv_diff.decode(&mut self.r)? as i32;
        let mb_has_coeffs;
        if index > 36 {
            mb_has_coeffs = true;
            index -= 37;
        } else {
            mb_has_coeffs = false;
        }
        let mut mb_intra = false;
        let (mut dmv_x, mut dmv_y);
        if index == 0 {
            dmv_x = 0;
            dmv_y = 0;
        } else if index == 35 {
            dmv_x = self.r.u(self.k_x() - 1 + qs as u32)? as i32;
            dmv_y = self.r.u(self.k_y() - 1 + qs as u32)? as i32;
        } else if index == 36 {
            dmv_x = 0;
            dmv_y = 0;
            mb_intra = true;
        } else {
            let index1 = (index % 6) as usize;
            dmv_x = MV_OFFSET[index1] as i32;
            let mut val = MV_SIZE[index1] as i32 - (!qs && index1 == 5) as i32;
            if val > 0 {
                val = self.r.u(val as u32)? as i32;
                let sign = -(val & 1);
                dmv_x = (sign ^ ((val >> 1) + dmv_x)) - sign;
            }
            let index1 = (index / 6) as usize;
            dmv_y = MV_OFFSET[index1] as i32;
            let mut val = MV_SIZE[index1] as i32 - (!qs && index1 == 5) as i32;
            if val > 0 {
                val = self.r.u(val as u32)? as i32;
                let sign = -(val & 1);
                dmv_y = (sign ^ ((val >> 1) + dmv_y)) - sign;
            }
        }
        Ok((dmv_x, dmv_y, mb_intra, mb_has_coeffs))
    }

    fn k_x(&self) -> u32 {
        let mvrange = self.hdr.mvrange as u32;
        mvrange + 9 + (mvrange >> 1)
    }

    fn k_y(&self) -> u32 {
        self.hdr.mvrange as u32 + 8
    }

    /// `GET_MQUANT`：宏块级量化步长（`dquantfrm` 没开时就是帧级的 `pq`）。
    fn get_mquant(&mut self, mquant: i32, mbx: usize, mby: usize) -> Result<i32> {
        let Some(dq) = self.hdr.dquant.as_ref() else {
            return Ok(mquant);
        };
        let altpq = dq.altpq.unwrap_or(0) as i32;
        let mut mq = mquant;
        let mut edges = 0u32;
        if dq.dqprofile == tables::DQPROFILE_ALL_MBS {
            if dq.dqbilevel {
                mq = if self.r.bit()? != 0 { -altpq } else { self.hdr.pq as i32 };
            } else {
                let mqdiff = self.r.u(3)? as i32;
                if mqdiff != 7 {
                    mq = -(self.hdr.pq as i32) - mqdiff;
                } else {
                    mq = -(self.r.u(5)? as i32);
                }
            }
        }
        if dq.dqprofile == tables::DQPROFILE_SINGLE_EDGE {
            edges = 1 << dq.dqsbedge;
        } else if dq.dqprofile == tables::DQPROFILE_DOUBLE_EDGES {
            edges = (3 << dq.dqsbedge) % 15;
        } else if dq.dqprofile == tables::DQPROFILE_FOUR_EDGES {
            edges = 15;
        }
        if (edges & 1) != 0 && mbx == 0 {
            mq = -altpq;
        }
        if (edges & 2) != 0 && mby == 0 {
            mq = -altpq;
        }
        if (edges & 4) != 0 && mbx == self.mb_width - 1 {
            mq = -altpq;
        }
        if (edges & 8) != 0 && mby == self.mb_height - 1 {
            mq = -altpq;
        }
        if mq == 0 || mq > 31 || mq < -31 {
            // 上游在这里报错并强制成 1；本实现照做（不是「静默」—— 值本身就非法）。
            mq = 1;
        }
        Ok(mq)
    }

    /// `vc1_decode_p_mb()`（渐进式那一条路）。
    fn decode_p_mb(&mut self, mbx: usize, mby: usize) -> Result<()> {
        // ⚠️ 这里**不要** `self.hdr.p...clone()`：`PFrameHeader` 里带着两张位平面，
        // 一个宏块克隆一次就是 malloc + 几 KB memcpy。只要把标量取出来，
        // 位平面在**短作用域**里借一下（`self.hdr` 与 `self.r` 是不相交的字段，
        // 借用检查器允许同时存在）。
        let (fourmv, skipped) = {
            let p = self.hdr.p.as_ref().unwrap();
            let fourmv = match &p.mv_type_plane {
                Some(pl) if pl.raw => self.r.bit()? != 0,
                Some(pl) => pl.get(mbx, mby) != 0,
                None => false,
            };
            let skipped = if p.skip_plane.raw {
                self.r.bit()? != 0
            } else {
                p.skip_plane.get(mbx, mby) != 0
            };
            (fourmv, skipped)
        };
        let (tt, ttmbf) = {
            let p = self.hdr.p.as_ref().unwrap();
            (p.tt, p.ttmbf)
        };
        let mb_pos = self.mbidx(mbx, mby);
        // 本宏块六个块在 b8 网格上的下标与色度 DC 网格下标：循环里反复用，算一次。
        let base = self.blk(mbx, mby, 0);
        let b8s = self.b8_stride;
        let blks = [
            base,
            base + 1,
            base + b8s,
            base + b8s + 1,
            self.blk(mbx, mby, 4),
            self.blk(mbx, mby, 5),
        ];
        let ch = [self.cblk(mbx, mby, 0), self.cblk(mbx, mby, 1)];

        let mut mquant = self.hdr.pq as i32;
        let mut block_cbp = 0u32;
        let mut block_tt = 0u32;
        let mut block_intra = 0u8;

        if !fourmv {
            if !skipped {
                let (dmv_x, dmv_y, mb_intra, mb_has_coeffs) = self.get_mvdata()?;
                if mb_intra {
                    // 帧内宏块：色度 MV 清 0（上游存的是一份独立的色度 MV 面）。
                    self.grids.luma_mv[mb_pos] = [0, 0];
                }
                self.pred_mv(mbx, mby, 0, dmv_x, dmv_y, true, mb_intra)?;

                let mut ac_pred = false;
                let cbp;
                if mb_intra && !mb_has_coeffs {
                    mquant = self.get_mquant(mquant, mbx, mby)?;
                    ac_pred = self.r.bit()? != 0;
                    cbp = 0u32;
                } else if mb_has_coeffs {
                    if mb_intra {
                        ac_pred = self.r.bit()? != 0;
                    }
                    cbp = self.vlc_cbpc.decode(&mut self.r)? as u32;
                    mquant = self.get_mquant(mquant, mbx, mby)?;
                } else {
                    mquant = self.hdr.pq as i32;
                    cbp = 0;
                }
                self.mbp.qscale[mb_pos] = mquant;

                let mut ttmb: i32 = tt as i32;
                if !ttmbf && !mb_intra && mb_has_coeffs {
                    ttmb = self.vlc_ttmb.decode(&mut self.r)? as i32;
                }
                if !mb_intra {
                    self.mc_1mv(mbx, mby);
                }

                let mut first_block = true;
                for i in 0..6usize {
                    let bi = blks[i];
                    if i < 4 {
                        self.grids.dc_luma[bi] = 0;
                    } else {
                        self.grids.dc_chroma[ch[i - 4]] = 0;
                    }
                    let val = (cbp >> (5 - i)) & 1;
                    self.grids.mb_type[bi] = mb_intra as u8;
                    if mb_intra {
                        self.set_avail(mbx, mby, i);
                        let block = self.decode_intra_block(mbx, mby, i, val != 0, mquant, ac_pred)?;
                        self.put_block(mbx, mby, i, block, true);
                        block_cbp |= 0xF << (i << 2);
                        block_intra |= 1 << i;
                    } else if val != 0 {
                        let (pat, tt) =
                            self.decode_p_block(mbx, mby, i, mquant, ttmb, first_block)?;
                        block_cbp |= pat << (i << 2);
                        block_tt |= tt;
                        if !ttmbf && ttmb < 8 {
                            ttmb = -1;
                        }
                        first_block = false;
                    }
                }
            } else {
                // 跳过：整块 MV 预测 + 运动补偿，没有系数。
                for &bi in &blks {
                    self.grids.mb_type[bi] = 0;
                }
                for &bi in &blks[..4] {
                    self.grids.dc_luma[bi] = 0;
                }
                self.grids.dc_chroma[ch[0]] = 0;
                self.grids.dc_chroma[ch[1]] = 0;
                self.mbp.qscale[mb_pos] = 0;
                self.pred_mv(mbx, mby, 0, 0, 0, true, false)?;
                self.mc_1mv(mbx, mby);
            }
        } else {
            // ---- 4MV ----
            if !skipped {
                let mut intra_count = 0i32;
                let mut coded_inter = false;
                let mut is_intra = [false; 6];
                let mut is_coded = [false; 6];
                let cbp = self.vlc_cbpc.decode(&mut self.r)? as u32;
                for i in 0..6usize {
                    let val = (cbp >> (5 - i)) & 1;
                    if i < 4 {
                        self.grids.dc_luma[blks[i]] = 0;
                    } else {
                        self.grids.dc_chroma[ch[i - 4]] = 0;
                    }
                    if i < 4 {
                        let (mut dmv_x, mut dmv_y) = (0i32, 0i32);
                        let mut mb_intra = false;
                        let mut mb_has_coeffs = false;
                        if val != 0 {
                            let (x, y, intra, has) = self.get_mvdata()?;
                            dmv_x = x;
                            dmv_y = y;
                            mb_intra = intra;
                            mb_has_coeffs = has;
                        }
                        self.pred_mv(mbx, mby, i, dmv_x, dmv_y, false, mb_intra)?;
                        if !mb_intra {
                            self.mc_4mv_luma(mbx, mby, i);
                        }
                        intra_count += mb_intra as i32;
                        is_intra[i] = mb_intra;
                        is_coded[i] = mb_has_coeffs;
                    }
                    if i & 4 != 0 {
                        is_intra[i] = intra_count >= 3;
                        is_coded[i] = val != 0;
                    }
                    if i == 4 {
                        self.mc_4mv_chroma(mbx, mby);
                    }
                    let bi = blks[i];
                    self.grids.mb_type[bi] = is_intra[i] as u8;
                    if !coded_inter {
                        coded_inter = !is_intra[i] && is_coded[i];
                    }
                }
                if intra_count == 0 && !coded_inter {
                    // 没有任何编码块：宏块层到此为止。
                    self.mbp.cbp[mb_pos] = 0;
                    self.mbp.ttblk[mb_pos] = 0;
                    self.mbp.is_intra[mb_pos] = 0;
                    return Ok(());
                }
                mquant = self.get_mquant(mquant, mbx, mby)?;
                self.mbp.qscale[mb_pos] = mquant;

                // 帧内块有没有可用邻居 -> 决定 ac_pred 这一位读不读。
                let mut intrapred = false;
                for i in 0..6usize {
                    if is_intra[i] {
                        let bi = blks[i];
                        let wrap = self.block_wrap(i);
                        let a_ok = (mby != 0 || i == 2 || i == 3)
                            && self.grids.mb_type[bi - wrap] != 0;
                        let c_ok = (mbx != 0 || i == 1 || i == 3)
                            && self.grids.mb_type[bi - 1] != 0;
                        if a_ok || c_ok {
                            intrapred = true;
                            break;
                        }
                    }
                }
                let ac_pred = if intrapred { self.r.bit()? != 0 } else { false };

                let mut ttmb: i32 = tt as i32;
                if !ttmbf && coded_inter {
                    ttmb = self.vlc_ttmb.decode(&mut self.r)? as i32;
                }
                let mut first_block = true;
                for i in 0..6usize {
                    if is_intra[i] {
                        self.set_avail(mbx, mby, i);
                        let block =
                            self.decode_intra_block(mbx, mby, i, is_coded[i], mquant, ac_pred)?;
                        self.put_block(mbx, mby, i, block, true);
                        block_cbp |= 0xF << (i << 2);
                        block_intra |= 1 << i;
                    } else if is_coded[i] {
                        let (pat, tt) =
                            self.decode_p_block(mbx, mby, i, mquant, ttmb, first_block)?;
                        block_cbp |= pat << (i << 2);
                        block_tt |= tt;
                        if !ttmbf && ttmb < 8 {
                            ttmb = -1;
                        }
                        first_block = false;
                    }
                }
            } else {
                for &bi in &blks {
                    self.grids.mb_type[bi] = 0;
                }
                for &bi in &blks[..4] {
                    self.grids.dc_luma[bi] = 0;
                }
                self.grids.dc_chroma[ch[0]] = 0;
                self.grids.dc_chroma[ch[1]] = 0;
                for i in 0..4usize {
                    self.pred_mv(mbx, mby, i, 0, 0, false, false)?;
                    self.mc_4mv_luma(mbx, mby, i);
                }
                self.mc_4mv_chroma(mbx, mby);
                self.mbp.qscale[mb_pos] = 0;
            }
        }

        self.mbp.cbp[mb_pos] = block_cbp;
        self.mbp.ttblk[mb_pos] = block_tt;
        self.mbp.is_intra[mb_pos] = block_intra;
        Ok(())
    }

    // ================= B 帧 =================

    /// `vc1_decode_b_blocks()`。
    pub(crate) fn decode_b_blocks(&mut self) -> Result<()> {
        // ⚠️ 两张码表**都**从 `c_ac_table_index` 来（上游 `vc1_decode_b_blocks` 里
        // 是两个一模一样的 switch），与 P 帧同一套。
        self.codingset = match self.hdr.c_ac_table_index {
            0 => {
                if self.hdr.pqindex <= 8 {
                    tables::CS_HIGH_RATE_INTRA as usize
                } else {
                    tables::CS_LOW_MOT_INTRA as usize
                }
            }
            1 => tables::CS_HIGH_MOT_INTRA as usize,
            _ => tables::CS_MID_RATE_INTRA as usize,
        };
        self.codingset2 = self.coding_set2();
        self.vlc_ac1 = vlc_ac(self.codingset);
        self.vlc_ac2 = vlc_ac(self.codingset2);
        self.ac1 = crate::ac::ac_table(self.codingset);
        self.ac2 = crate::ac::ac_table(self.codingset2);
        self.tt_index = (self.hdr.pq > 4) as usize + (self.hdr.pq > 12) as usize;

        for mby in 0..self.mb_height {
            for mbx in 0..self.mb_width {
                *self.last_mb = (mbx, mby);
                *self.last_bits = self.r.bit_pos();
                self.decode_b_mb(mbx, mby)?;
                // ⚠️ B 帧用的是 **I 帧**那套环路滤波（上游 `ff_vc1_i_loop_filter`）：
                // 它不读 cbp / ttblk / is_intra，每条边都无条件滤 —— 换成 P 那套
                // 会按「边两侧的 MV 是否相同」跳过滤波，B 帧的 MV 面根本没有那个语义。
                if self.loop_filter {
                    self.i_loop_filter(mbx, mby);
                }
            }
        }
        Ok(())
    }

    /// `vc1_b_mc()`：按方向做运动补偿。
    fn b_mc(&mut self, mbx: usize, mby: usize, direct: bool, mvtype: BmvType) {
        if direct || mvtype == BmvType::Interpolated {
            // 前向先写进帧，后向再与它平均（上游 `mc_1mv(0)` + `interp_mc()`）。
            self.mc_1mv_dir(mbx, mby, 0, false);
            self.mc_1mv_dir(mbx, mby, 1, true);
        } else {
            let dir = (mvtype == BmvType::Backward) as usize;
            self.mc_1mv_dir(mbx, mby, dir, false);
        }
    }

    /// `vc1_decode_b_mb()`（渐进式）。
    ///
    /// 与 P 帧的差别集中在前半段：B 帧的宏块类型不是一张 VLC，而是
    /// **「直接预测位 + 跳过位 + MVDATA + 一个 012 的方向码」**四样拼出来的。
    /// 后半段（系数、逆变换、写像素）与 P 帧一模一样，所以复用同一批函数。
    fn decode_b_mb(&mut self, mbx: usize, mby: usize) -> Result<()> {
        self.decode_b_mb_inner(mbx, mby)
    }

    fn decode_b_mb_inner(&mut self, mbx: usize, mby: usize) -> Result<()> {
        let (direct, skipped) = {
            let b = self.hdr.b.as_ref().unwrap();
            let direct = if b.direct_plane.raw {
                self.r.bit()? != 0
            } else {
                b.direct_plane.get(mbx, mby) != 0
            };
            let skipped = if b.skip_plane.raw {
                self.r.bit()? != 0
            } else {
                b.skip_plane.get(mbx, mby) != 0
            };
            (direct, skipped)
        };
        let (tt, ttmbf) = {
            let b = self.hdr.b.as_ref().unwrap();
            (b.tt, b.ttmbf)
        };
        let bfrac = self.hdr.b.as_ref().map_or(0, |b| b.bfraction);
        let mb_pos = self.mbidx(mbx, mby);
        let base = self.blk(mbx, mby, 0);
        let b8s = self.b8_stride;
        let blks = [
            base,
            base + 1,
            base + b8s,
            base + b8s + 1,
            self.blk(mbx, mby, 4),
            self.blk(mbx, mby, 5),
        ];
        let ch = [self.cblk(mbx, mby, 0), self.cblk(mbx, mby, 1)];

        let mut mquant = self.hdr.pq as i32;
        let mut block_cbp = 0u32;
        let mut block_tt = 0u32;
        let mut block_intra = 0u8;
        let mut mb_intra = false;
        let mut mb_has_coeffs = false;
        let mut ac_pred = false;
        let mut dmv_x = [0i32; 2];
        let mut dmv_y = [0i32; 2];
        let mut bmvtype = BmvType::Backward;

        // 逐宏块的 qscale 初值是 0（上游 `qscale_table[mb_pos] = 0`），
        // 只有真的读到量化变化时才被改。
        self.mbp.qscale[mb_pos] = 0;

        if !direct {
            if !skipped {
                let (x, y, intra, has) = self.get_mvdata()?;
                dmv_x[0] = x;
                dmv_y[0] = y;
                dmv_x[1] = x;
                dmv_y[1] = y;
                mb_intra = intra;
                mb_has_coeffs = has;
            }
            if skipped || !mb_intra {
                // 方向码（`decode012`）。`bfraction >= 128` 时 0/1 的含义**互换** ——
                // 因为「前向」的定义跟着当前帧更靠近哪一侧而变。
                bmvtype = match self.decode012()? {
                    0 => {
                        if bfrac >= 128 {
                            BmvType::Backward
                        } else {
                            BmvType::Forward
                        }
                    }
                    1 => {
                        if bfrac >= 128 {
                            BmvType::Forward
                        } else {
                            BmvType::Backward
                        }
                    }
                    _ => {
                        // 双向：前向的差分被清掉，后向留着上面读到的那一份。
                        dmv_x[0] = 0;
                        dmv_y[0] = 0;
                        BmvType::Interpolated
                    }
                };
            }
        }
        for i in 0..6usize {
            let bi = blks[i];
            self.grids.mb_type[bi] = mb_intra as u8;
            if i < 4 {
                self.grids.dc_luma[bi] = 0;
            } else {
                self.grids.dc_chroma[ch[i - 4]] = 0;
            }
        }

        if skipped {
            let bmvtype = if direct {
                BmvType::Interpolated
            } else {
                bmvtype
            };
            self.pred_b_mv(mbx, mby, dmv_x, dmv_y, direct, bmvtype, false)?;
            self.b_mc(mbx, mby, direct, bmvtype);
            return Ok(());
        }

        if direct {
            let cbp = self.vlc_cbpc.decode(&mut self.r)? as u32;
            mquant = self.get_mquant(mquant, mbx, mby)?;
            self.mbp.qscale[mb_pos] = mquant;
            let mut ttmb: i32 = tt as i32;
            if !ttmbf {
                ttmb = self.vlc_ttmb.decode(&mut self.r)? as i32;
            }
            dmv_x = [0; 2];
            dmv_y = [0; 2];
            self.pred_b_mv(mbx, mby, dmv_x, dmv_y, true, bmvtype, false)?;
            self.b_mc(mbx, mby, true, bmvtype);

            let mut first_block = true;
            for i in 0..6usize {
                let val = (cbp >> (5 - i)) & 1;
                if val != 0 {
                    let (pat, t) = self.decode_p_block(mbx, mby, i, mquant, ttmb, first_block)?;
                    block_cbp |= pat << (i << 2);
                    block_tt |= t;
                    if !ttmbf && ttmb < 8 {
                        ttmb = -1;
                    }
                    first_block = false;
                }
            }
            self.mbp.cbp[mb_pos] = block_cbp;
            self.mbp.ttblk[mb_pos] = block_tt;
            self.mbp.is_intra[mb_pos] = 0;
            return Ok(());
        }

        // ---- 非 direct ----
        if !mb_has_coeffs && !mb_intra {
            // 没有编码块：等于跳过，宏块层到此为止。
            self.pred_b_mv(mbx, mby, dmv_x, dmv_y, false, bmvtype, false)?;
            self.b_mc(mbx, mby, false, bmvtype);
            return Ok(());
        }

        let cbp;
        if mb_intra && !mb_has_coeffs {
            mquant = self.get_mquant(mquant, mbx, mby)?;
            self.mbp.qscale[mb_pos] = mquant;
            ac_pred = self.r.bit()? != 0;
            cbp = 0u32;
            self.pred_b_mv(mbx, mby, dmv_x, dmv_y, false, bmvtype, true)?;
        } else {
            if bmvtype == BmvType::Interpolated {
                // 双向：**再读一次** MVDATA，这次给前向（后向留着第一次读到的）。
                let (x, y, intra, has) = self.get_mvdata()?;
                dmv_x[0] = x;
                dmv_y[0] = y;
                mb_intra = intra;
                mb_has_coeffs = has;
                if !mb_has_coeffs {
                    self.pred_b_mv(mbx, mby, dmv_x, dmv_y, false, bmvtype, mb_intra)?;
                    self.b_mc(mbx, mby, false, bmvtype);
                    return Ok(());
                }
            }
            self.pred_b_mv(mbx, mby, dmv_x, dmv_y, false, bmvtype, mb_intra)?;
            if !mb_intra {
                self.b_mc(mbx, mby, false, bmvtype);
            } else {
                ac_pred = self.r.bit()? != 0;
            }
            cbp = self.vlc_cbpc.decode(&mut self.r)? as u32;
            mquant = self.get_mquant(mquant, mbx, mby)?;
            self.mbp.qscale[mb_pos] = mquant;
        }

        let mut ttmb: i32 = tt as i32;
        if !ttmbf && !mb_intra && mb_has_coeffs {
            ttmb = self.vlc_ttmb.decode(&mut self.r)? as i32;
        }

        let mut first_block = true;
        for i in 0..6usize {
            let val = (cbp >> (5 - i)) & 1;
            let bi = blks[i];
            self.grids.mb_type[bi] = mb_intra as u8;
            if mb_intra {
                self.set_avail(mbx, mby, i);
                let block = self.decode_intra_block(mbx, mby, i, val != 0, mquant, ac_pred)?;
                self.put_block(mbx, mby, i, block, true);
                block_cbp |= 0xF << (i << 2);
                block_intra |= 1 << i;
            } else if val != 0 {
                let (pat, t) = self.decode_p_block(mbx, mby, i, mquant, ttmb, first_block)?;
                block_cbp |= pat << (i << 2);
                block_tt |= t;
                if !ttmbf && ttmb < 8 {
                    ttmb = -1;
                }
                first_block = false;
            }
        }
        self.mbp.cbp[mb_pos] = block_cbp;
        self.mbp.ttblk[mb_pos] = block_tt;
        self.mbp.is_intra[mb_pos] = block_intra;
        Ok(())
    }

    /// `s->block_wrap[n]`：亮度块是 b8 行距，色度块是宏块行距。
    pub(crate) fn block_wrap(&self, n: usize) -> usize {
        if n < 4 {
            self.b8_stride
        } else {
            self.mb_stride
        }
    }

    /// P 帧帧内块的邻居可用性（`v->a_avail` / `v->c_avail`）。
    fn set_avail(&mut self, mbx: usize, mby: usize, i: usize) {
        let mut a_avail = false;
        let mut c_avail = false;
        let bi = self.blk(mbx, mby, i);
        let wrap = self.block_wrap(i);
        if i == 2 || i == 3 || mby != 0 {
            a_avail = self.grids.mb_type[bi - wrap] != 0;
        }
        if i == 1 || i == 3 || mbx != 0 {
            c_avail = self.grids.mb_type[bi - 1] != 0;
        }
        self.a_avail = a_avail;
        self.c_avail = c_avail;
    }

    // ================= 块 =================

    fn decode012(&mut self) -> Result<u32> {
        if self.r.bit()? == 0 {
            Ok(0)
        } else {
            Ok(self.r.bit()? + 1)
        }
    }

    /// I 帧的帧内块（`vc1_decode_i_block()`）：DC 走 `vc1_i_pred_dc`，AC 扫描表按 `ac_pred` 选。
    fn decode_i_block(
        &mut self,
        mbx: usize,
        mby: usize,
        n: usize,
        coded: bool,
        ac_pred: bool,
    ) -> Result<[i16; 64]> {
        let mut block = [0i16; 64];
        let pq = self.hdr.pq as i32;
        let halfpq = self.hdr.halfpq as i32;
        let pquantizer = self.hdr.pquantizer;

        // ---- DC ----
        let dc_vlc = if n < 4 { self.vlc_dc_y } else { self.vlc_dc_c };
        let mut dcdiff = dc_vlc.decode(&mut self.r)? as i32;
        if dcdiff != 0 {
            let m = if pq == 1 || pq == 2 { 3 - pq } else { 0 };
            if dcdiff == 119 {
                dcdiff = self.r.u((8 + m) as u32)? as i32;
            } else if m != 0 {
                dcdiff = (dcdiff << m) + self.r.u(m as u32)? as i32 - ((1 << m) - 1);
            }
            if self.r.bit()? != 0 {
                dcdiff = -dcdiff;
            }
        }
        let (pred, dir) = self.i_pred_dc(mbx, mby, n);
        dcdiff += pred;
        self.set_dc(mbx, mby, n, dcdiff as i16);
        let scale = if n < 4 { self.y_dc_scale } else { self.c_dc_scale };
        block[0] = (dcdiff * scale) as i16;

        let ac_scale = pq * 2 + halfpq;
        let (base, wrap16) = self.ac_index(mbx, mby, n);
        let mut i = coded as usize;

        if coded {
            let zz: &[u8; 64] = if ac_pred {
                if !dir {
                    &self.scans.zz_8x8[2]
                } else {
                    &self.scans.zz_8x8[3]
                }
            } else {
                &self.scans.zz_8x8[1]
            };
            // ⚠️ 色度块走的是 `codingset2`（上游 `(k < 4) ? codingset : codingset2`）——
            // 两套码表在有些帧里恰好解出同一串符号，所以这条错了会「大部分时候看着对」。
            let cs = if n < 4 { self.codingset } else { self.codingset2 };
            let vlc = if n < 4 { self.vlc_ac1 } else { self.vlc_ac2 };
            let last_sym = tables::AC_SIZES[cs] as usize - 1;
            let idx_dec = &tables::AC_INDEX_DECODE[cs];
            let last_decode = tables::AC_LAST_DECODE[cs] as usize;
            let esc59 = self.esc59;
            let table = if n < 4 { self.ac1 } else { self.ac2 };
            let mut c = crate::ac::BitCache::new(self.r.data(), self.r.bit_pos());
            let mut last = false;
            while !last {
                let (l, skip, value) = next_ac!(
                    self, table, vlc, cs, last_sym, idx_dec, last_decode, esc59, c
                );
                last = l;
                i += skip as usize;
                if i >= 64 {
                    break;
                }
                block[(zz[i] as usize) & 63] = value as i16;
                i += 1;
            }
            self.r.set_pos(c.pos());
            if ac_pred {
                // 左：取邻居的 [1..8)；上：取邻居的 [8..16)。
                let ac = self.ac_plane(n);
                if dir {
                    let nb = base - 16;
                    for k in 1..8usize {
                        block[k] = (block[k] as i32 + ac[nb + k] as i32) as i16;
                    }
                } else {
                    let nb = base - wrap16 + 8;
                    for k in 1..8usize {
                        let o = k << 3;
                        block[o] = (block[o] as i32 + ac[nb + k] as i32) as i16;
                    }
                }
            }
            // 存回本块（供后面的块预测）。
            {
                let ac = self.ac_plane(n);
                for k in 1..8usize {
                    ac[base + k] = block[k]; // left_blk_sh = 0
                    ac[base + 8 + k] = block[k * 8]; // top_blk_sh = 3
                }
            }
            // 反量化（无分支，便于向量化）
            let q = if pquantizer { 0 } else { pq };
            for k in 1..64usize {
                let raw = block[k];
                let v = (i32::from(raw) * ac_scale) as i16;
                let nz = (raw != 0) as i32;
                let add = if v < 0 { -q } else { q };
                block[k] = (i32::from(v) + add * nz) as i16;
            }
        } else {
            let ac = self.ac_plane(n);
            ac[base..base + 16].fill(0);
            if ac_pred {
                let sh = if dir { 0 } else { 3 };
                let (dst_off, src_off) = if dir {
                    (base, base - 16)
                } else {
                    (base + 8, base - wrap16 + 8)
                };
                for k in 0..8usize {
                    ac[dst_off + k] = ac[src_off + k];
                }
                for k in 1..8usize {
                    let v = (ac[src_off + k] as i32 * ac_scale) as i16;
                    block[k << sh] = v;
                    if !pquantizer && v != 0 {
                        let add = if v < 0 { -pq } else { pq };
                        block[k << sh] = (v as i32 + add) as i16;
                    }
                }
            }
        }
        Ok(block)
    }

    /// P 帧的帧内块（`vc1_decode_intra_block()`）：DC 走 `ff_vc1_pred_dc`（带跨 pq 换算），
    /// AC 恒用 `zz_8x8[0]`，而且 AC 预测也要按 `qscale` 换算。
    fn decode_intra_block(
        &mut self,
        mbx: usize,
        mby: usize,
        n: usize,
        coded: bool,
        mquant: i32,
        ac_pred: bool,
    ) -> Result<[i16; 64]> {
        let mut block = [0i16; 64];
        let halfpq = self.hdr.halfpq as i32;
        let pquantizer = self.hdr.pquantizer;
        let mut quant = mquant.abs();
        quant = quant.min(31); // av_clip_uintp2(quant, 5)
        self.y_dc_scale = tables::DC_SCALE[quant as usize] as i32;
        self.c_dc_scale = c_dc_scale(self.y_dc_scale);

        // ---- DC ----
        let dc_vlc = if n < 4 { self.vlc_dc_y } else { self.vlc_dc_c };
        let mut dcdiff = dc_vlc.decode(&mut self.r)? as i32;
        if dcdiff != 0 {
            let m = if quant == 1 || quant == 2 { 3 - quant } else { 0 };
            if dcdiff == 119 {
                dcdiff = self.r.u((8 + m) as u32)? as i32;
            } else if m != 0 {
                dcdiff = (dcdiff << m) + self.r.u(m as u32)? as i32 - ((1 << m) - 1);
            }
            if self.r.bit()? != 0 {
                dcdiff = -dcdiff;
            }
        }
        let (pred, mut dir) = self.p_pred_dc(mbx, mby, n, quant);
        dcdiff += pred;
        self.set_dc(mbx, mby, n, dcdiff as i16);
        // 亮度与色度各用各的定标（`pq >= 9` 时两者不同，见 `C_DC_SCALE`）。
        let dc_scale = if n < 4 { self.y_dc_scale } else { self.c_dc_scale };
        block[0] = (dcdiff * dc_scale) as i16;

        let mut use_pred = ac_pred;
        if !self.a_avail {
            dir = true;
        }
        if !self.c_avail {
            dir = false;
        }
        if !self.a_avail && !self.c_avail {
            use_pred = false;
        }
        let ac_scale = quant * 2 + if mquant < 0 { 0 } else { halfpq };
        let (base, wrap16) = self.ac_index(mbx, mby, n);

        // AC 预测的换算：两边量化步长不同时按 `dqscale` 缩放。
        let q1 = self.mbp.qscale[self.mbidx(mbx, mby)];
        let mut q2 = 0i32;
        if dir && self.c_avail && mbx > 0 {
            q2 = self.mbp.qscale[self.mbidx(mbx, mby) - 1];
        }
        if !dir && self.a_avail && mby > 0 {
            q2 = self.mbp.qscale[self.mbidx(mbx, mby) - self.mb_stride];
        }
        if (dir && n == 1) || (!dir && n == 2) || n == 3 {
            q2 = q1;
        }

        if coded {
            let zz = &self.scans.zz_8x8[0];
            let cs = if n < 4 { self.codingset } else { self.codingset2 };
            let vlc = if n < 4 { self.vlc_ac1 } else { self.vlc_ac2 };
            let last_sym = tables::AC_SIZES[cs] as usize - 1;
            let idx_dec = &tables::AC_INDEX_DECODE[cs];
            let last_decode = tables::AC_LAST_DECODE[cs] as usize;
            let esc59 = self.esc59;
            let table = if n < 4 { self.ac1 } else { self.ac2 };
            let mut c = crate::ac::BitCache::new(self.r.data(), self.r.bit_pos());
            let mut i = 1usize;
            let mut last = false;
            while !last {
                let (l, skip, value) = next_ac!(
                    self, table, vlc, cs, last_sym, idx_dec, last_decode, esc59, c
                );
                last = l;
                i += skip as usize;
                if i >= 64 {
                    break;
                }
                block[(zz[i] as usize) & 63] = value as i16;
                i += 1;
            }
            self.r.set_pos(c.pos());
            if use_pred {
                let q1s = q1.abs() * 2 + if q1 < 0 { 0 } else { halfpq } - 1;
                if q1s < 1 {
                    return Err(Error::Bad("vc1: AC 预测的量化步长非法".into()));
                }
                let q2s = if q2 != 0 {
                    q2.abs() * 2 + if q2 < 0 { 0 } else { halfpq } - 1
                } else {
                    0
                };
                let ac = self.ac_plane(n);
                if dir {
                    let nb = base - 16;
                    if q2s != 0 && q1s != q2s {
                        let dq = tables::DQSCALE[(q1s - 1) as usize] as i32;
                        for k in 1..8usize {
                            let v = (ac[nb + k] as i32 * q2s * dq + 0x20000) >> 18;
                            block[k] = (block[k] as i32 + v) as i16;
                        }
                    } else {
                        for k in 1..8usize {
                            block[k] = (block[k] as i32 + ac[nb + k] as i32) as i16;
                        }
                    }
                } else if q2s != 0 && q1s != q2s {
                    let dq = tables::DQSCALE[(q1s - 1) as usize] as i32;
                    let nb = base - wrap16 + 8;
                    for k in 1..8usize {
                        let v = (ac[nb + k] as i32 * q2s * dq + 0x20000) >> 18;
                        let o = k << 3;
                        block[o] = (block[o] as i32 + v) as i16;
                    }
                } else {
                    let nb = base - wrap16 + 8;
                    for k in 1..8usize {
                        let o = k << 3;
                        block[o] = (block[o] as i32 + ac[nb + k] as i32) as i16;
                    }
                }
            }
            {
                let ac = self.ac_plane(n);
                for k in 1..8usize {
                    ac[base + k] = block[k];
                    ac[base + 8 + k] = block[k * 8];
                }
            }
            let q = if pquantizer { 0 } else { quant };
            for k in 1..64usize {
                let raw = block[k];
                let v = (i32::from(raw) * ac_scale) as i16;
                let nz = (raw != 0) as i32;
                let add = if v < 0 { -q } else { q };
                block[k] = (i32::from(v) + add * nz) as i16;
            }
        } else {
            let ac = self.ac_plane(n);
            ac[base..base + 16].fill(0);
            if use_pred {
                let (dst_off, src_off, sh) = if dir {
                    (base, base - 16, 0)
                } else {
                    (base + 8, base - wrap16 + 8, 3)
                };
                for k in 0..8usize {
                    ac[dst_off + k] = ac[src_off + k];
                }
                let q1s = q1.abs() * 2 + if q1 < 0 { 0 } else { halfpq } - 1;
                if q1s < 1 {
                    return Err(Error::Bad("vc1: AC 预测的量化步长非法".into()));
                }
                let q2s = if q2 != 0 {
                    q2.abs() * 2 + if q2 < 0 { 0 } else { halfpq } - 1
                } else {
                    0
                };
                let rescale = q2s != 0 && q1s != q2s;
                let dq = if rescale {
                    tables::DQSCALE[(q1s - 1) as usize] as i32
                } else {
                    0
                };
                for k in 1..8usize {
                    if rescale {
                        ac[dst_off + k] =
                            ((ac[dst_off + k] as i32 * q2s * dq + 0x20000) >> 18) as i16;
                    }
                    let v = (ac[dst_off + k] as i32 * ac_scale) as i16;
                    let mut out = v;
                    if !pquantizer && v != 0 {
                        let add = if v < 0 { -quant } else { quant };
                        out = (v as i32 + add) as i16;
                    }
                    block[k << sh] = out;
                }
            }
        }
        Ok(block)
    }

    /// `vc1_decode_p_block()`：帧间块的残差（含 ABT 的四种变换）。
    ///
    /// 返回 `(pat, ttblk)`：`pat` 是「这个 8×8 里哪些 4×4 有系数」（环路滤波要用），
    /// `ttblk` 是实际的变换类型（4 位）。
    fn decode_p_block(
        &mut self,
        mbx: usize,
        mby: usize,
        n: usize,
        mquant: i32,
        ttmb: i32,
        first_block: bool,
    ) -> Result<(u32, u32)> {
        // ⚠️ 只取这一个标量。原来是 `self.hdr.p...clone()` —— 这个函数**每块**都进一次
        // （一个宏块 6 次，ABT 更多），克隆会把两张位平面一起拷，代价是 malloc + 几 KB memcpy。
        let ttmbf = self.ttmbf();
        let pquantizer = self.hdr.pquantizer;
        let halfpq = self.hdr.halfpq as i32;
        let mut block = [0i16; 64];
        let mut ttblk = (ttmb & 7) as u32;
        let mut subblkpat = 0u32;
        if ttmb == -1 {
            let idx = self.vlc_ttblk.decode(&mut self.r)?;
            ttblk = tables::TTBLK_TO_TT[self.tt_index][idx] as u32;
        }
        if ttblk == tables::TT_4X4 as u32 {
            subblkpat = !(self.vlc_subblkpat.decode(&mut self.r)? as u32 + 1);
        }
        if ttblk != tables::TT_8X8 as u32
            && ttblk != tables::TT_4X4 as u32
            && (ttmbf || (ttmb != -1 && (ttmb & 8) != 0 && !first_block)
                || (!self.seq.res_rtm_flag && !first_block))
        {
            subblkpat = self.decode012()?;
            if subblkpat != 0 {
                subblkpat ^= 3;
            }
            if ttblk == tables::TT_8X4_TOP as u32 || ttblk == tables::TT_8X4_BOTTOM as u32 {
                ttblk = tables::TT_8X4 as u32;
            }
            if ttblk == tables::TT_4X8_RIGHT as u32 || ttblk == tables::TT_4X8_LEFT as u32 {
                ttblk = tables::TT_4X8 as u32;
            }
        }
        let quant = mquant.abs();
        let scale = quant * 2 + if mquant < 0 { 0 } else { halfpq };

        // 8×4 / 4×8 的「上下 / 左右」要先化成通用的「两半」。
        if ttblk == tables::TT_8X4_TOP as u32 || ttblk == tables::TT_8X4_BOTTOM as u32 {
            subblkpat = 2 - (ttblk == tables::TT_8X4_TOP as u32) as u32;
            ttblk = tables::TT_8X4 as u32;
        }
        if ttblk == tables::TT_4X8_RIGHT as u32 || ttblk == tables::TT_4X8_LEFT as u32 {
            subblkpat = 2 - (ttblk == tables::TT_4X8_LEFT as u32) as u32;
            ttblk = tables::TT_4X8 as u32;
        }

        // 像素目标：亮度块按 2×2 摆，色度块各一个 8×8。
        let (plane, px, py) = self.block_origin(mbx, mby, n);
        let stride = self.plane_stride(plane);
        let pat;
        let cs = self.codingset2;
        let vlc = self.vlc_ac2;
        let last_sym = tables::AC_SIZES[cs] as usize - 1;
        let idx_dec = &tables::AC_INDEX_DECODE[cs];
        let last_decode = tables::AC_LAST_DECODE[cs] as usize;
        let esc59 = self.esc59;

        match ttblk {
            t if t == tables::TT_8X8 as u32 => {
                pat = 0xF;
                let zz = &self.scans.zz_8x8[0];
                let table = self.ac2;
                let mut c = crate::ac::BitCache::new(self.r.data(), self.r.bit_pos());
                let mut i = 0usize;
                let mut last = false;
                while !last {
                    let (l, skip, value) = next_ac!(
                        self, table, vlc, cs, last_sym, idx_dec, last_decode, esc59, c
                    );
                    last = l;
                    i += skip as usize;
                    if i >= 64 {
                        break;
                    }
                    let idx = (zz[i] as usize) & 63;
                    i += 1;
                    let mut v = (value * scale) as i16;
                    if !pquantizer {
                        let add = if v < 0 { -quant } else { quant };
                        v = (v as i32 + add) as i16;
                    }
                    block[idx] = v;
                }
                self.r.set_pos(c.pos());
                let dst = self.plane_mut(plane);
                if i == 1 {
                    idct::inv_trans_8x8_dc(dst, stride, &block, px, py);
                } else {
                    idct::inv_trans_8x8_arr(&mut block);
                    idct::add_pixels_clamped(&block, dst, stride, px, py);
                }
            }
            t if t == tables::TT_4X4 as u32 => {
                pat = !subblkpat & 0xF;
                let zz = &self.scans.zz_4x4;
                for j in 0..4usize {
                    let mut last = subblkpat & (1 << (3 - j)) != 0;
                    let mut i = 0usize;
                    let off = (j & 1) * 4 + (j & 2) * 16;
                    let table = self.ac2;
                    let mut c = crate::ac::BitCache::new(self.r.data(), self.r.bit_pos());
                    while !last {
                        let (l, skip, value) = next_ac!(
                            self, table, vlc, cs, last_sym, idx_dec, last_decode, esc59, c
                        );
                        last = l;
                        i += skip as usize;
                        if i > 15 {
                            break;
                        }
                        let idx = (zz[i] as usize + off) & 63;
                        i += 1;
                        let mut v = (value * scale) as i16;
                        if !pquantizer {
                            let add = if v < 0 { -quant } else { quant };
                            v = (v as i32 + add) as i16;
                        }
                        block[idx] = v;
                    }
                    self.r.set_pos(c.pos());
                    if !(subblkpat & (1 << (3 - j)) != 0) {
                        let dst = self.plane_mut(plane);
                        let (ox, oy) = (px + (j & 1) * 4, py + (j & 2) * 2);
                        if i == 1 {
                            idct::inv_trans_4x4_dc(dst, stride, &block[off..], ox, oy);
                        } else {
                            idct::inv_trans_4x4(dst, stride, &mut block[off..], ox, oy);
                        }
                    }
                }
            }
            t if t == tables::TT_8X4 as u32 => {
                pat = !((subblkpat & 2) * 6 + (subblkpat & 1) * 3) & 0xF;
                let zz = &self.scans.zz_8x4;
                for j in 0..2usize {
                    let mut last = subblkpat & (1 << (1 - j)) != 0;
                    let mut i = 0usize;
                    let off = j * 32;
                    let table = self.ac2;
                    let mut c = crate::ac::BitCache::new(self.r.data(), self.r.bit_pos());
                    while !last {
                        let (l, skip, value) = next_ac!(
                            self, table, vlc, cs, last_sym, idx_dec, last_decode, esc59, c
                        );
                        last = l;
                        i += skip as usize;
                        if i > 31 {
                            break;
                        }
                        let idx = (zz[i] as usize + off) & 63;
                        i += 1;
                        let mut v = (value * scale) as i16;
                        if !pquantizer {
                            let add = if v < 0 { -quant } else { quant };
                            v = (v as i32 + add) as i16;
                        }
                        block[idx] = v;
                    }
                    self.r.set_pos(c.pos());
                    if !(subblkpat & (1 << (1 - j)) != 0) {
                        let dst = self.plane_mut(plane);
                        let (ox, oy) = (px, py + j * 4);
                        if i == 1 {
                            idct::inv_trans_8x4_dc(dst, stride, &block[off..], ox, oy);
                        } else {
                            idct::inv_trans_8x4(dst, stride, &mut block[off..], ox, oy);
                        }
                    }
                }
            }
            _ => {
                // TT_4X8
                pat = !(subblkpat * 5) & 0xF;
                let zz = &self.scans.zz_4x8;
                for j in 0..2usize {
                    let mut last = subblkpat & (1 << (1 - j)) != 0;
                    let mut i = 0usize;
                    let off = j * 4;
                    let table = self.ac2;
                    let mut c = crate::ac::BitCache::new(self.r.data(), self.r.bit_pos());
                    while !last {
                        let (l, skip, value) = next_ac!(
                            self, table, vlc, cs, last_sym, idx_dec, last_decode, esc59, c
                        );
                        last = l;
                        i += skip as usize;
                        if i > 31 {
                            break;
                        }
                        let idx = (zz[i] as usize + off) & 63;
                        i += 1;
                        let mut v = (value * scale) as i16;
                        if !pquantizer {
                            let add = if v < 0 { -quant } else { quant };
                            v = (v as i32 + add) as i16;
                        }
                        block[idx] = v;
                    }
                    self.r.set_pos(c.pos());
                    if !(subblkpat & (1 << (1 - j)) != 0) {
                        let dst = self.plane_mut(plane);
                        let (ox, oy) = (px + j * 4, py);
                        if i == 1 {
                            idct::inv_trans_4x8_dc(dst, stride, &block[off..], ox, oy);
                        } else {
                            idct::inv_trans_4x8(dst, stride, &mut block[off..], ox, oy);
                        }
                    }
                }
            }
        }
        Ok((pat, ttblk << (n * 4)))
    }

    /// 块 `n` 的像素目标：`(平面, x, y)`。
    pub(crate) fn block_origin(&self, mbx: usize, mby: usize, n: usize) -> (usize, usize, usize) {
        if n < 4 {
            (0, mbx * 16 + (n & 1) * 8, mby * 16 + (n & 2) * 4)
        } else {
            (n - 3, mbx * 8, mby * 8)
        }
    }

    /// 把解出来的块写进像素。
    ///
    /// `signed` 对应上游 `vc1_put_blocks_clamped()` 的 `put_signed` 参数：
    /// I 帧是 `false`（块值当像素）、P 帧的帧内块是 `true`（块值 + 128）。
    fn put_block(&mut self, mbx: usize, mby: usize, n: usize, mut b: [i16; 64], signed: bool) {
        // 按**值**收块：调用方拿到 `decode_intra_block` 的结果就不再用了，
        // 传引用会逼这里先 `*block` 拷 128 字节（每个块一次）。
        idct::inv_trans_8x8_arr(&mut b);
        let (plane, px, py) = self.block_origin(mbx, mby, n);
        let stride = self.plane_stride(plane);
        let dst = self.plane_mut(plane);
        if signed {
            idct::put_signed_pixels_clamped(&b, dst, stride, px, py);
        } else {
            idct::put_pixels_clamped(&b, dst, stride, px, py);
        }
    }

    // ================= 预测网格 =================

    /// 当前块在 AC 网格上的基址与行距（`i16` 计）。
    fn ac_index(&self, mbx: usize, mby: usize, n: usize) -> (usize, usize) {
        if n < 4 {
            (self.blk(mbx, mby, n) * 16, self.b8_stride * 16)
        } else {
            // 色度区前面留一个块（见 `Grids::ac_chroma` 的注释）。
            (16 + self.cblk(mbx, mby, n - 4) * 16, self.mb_stride * 16)
        }
    }

    fn ac_plane(&mut self, n: usize) -> &mut [i16] {
        if n < 4 {
            &mut self.grids.ac_luma
        } else {
            &mut self.grids.ac_chroma
        }
    }

    /// `vc1_coded_block_pred()`：`pred = (b == c) ? a : c`（a=左、b=左上、c=上）。
    fn coded_block_pred(&self, mbx: usize, mby: usize, n: usize) -> u32 {
        let xy = self.blk(mbx, mby, n);
        let wrap = self.b8_stride;
        let a = self.grids.coded_block[xy - 1] as u32;
        let b = self.grids.coded_block[xy - 1 - wrap] as u32;
        let c = self.grids.coded_block[xy - wrap] as u32;
        if b == c {
            a
        } else {
            c
        }
    }

    /// `vc1_i_pred_dc()`：返回 `(预测值, 方向)`。方向 `true` = 从左（`left_blk_sh`）。
    fn i_pred_dc(&self, mbx: usize, mby: usize, n: usize) -> (i32, bool) {
        let scale = if n < 4 { self.y_dc_scale } else { self.c_dc_scale } as usize;
        let (mut a, mut b, mut c) = self.dc_abc(mbx, mby, n);
        // 外边界值分两支（上游 `if (pq < 9 || !overlap) ... else ...`）：
        // **重叠平滑真的在跑**的时候，块边界会被滤成「以 0 为中心」，所以预测的
        // 外边界也得是 0；用 `DCPRED`（约等于 128 对应的 DC）会让第一行/第一列
        // 的整块偏亮 —— 而只在 `overlap && pq >= 9` 的帧里现形。
        let outer = if self.seq.overlap && self.hdr.pq >= 9 {
            0i16
        } else {
            DCPRED[scale] as i16
        };
        if mby == 0 && !(n == 2 || n == 3) {
            b = outer;
            a = b;
        }
        if mbx == 0 && !(n == 1 || n == 3) {
            b = outer;
            c = b;
        }
        if (a as i32 - b as i32).abs() <= (b as i32 - c as i32).abs() {
            (c as i32, true)
        } else {
            (a as i32, false)
        }
    }

    /// `ff_vc1_pred_dc()`（P 帧的帧内块）：带跨量化步长的换算与可用性判断。
    fn p_pred_dc(&self, mbx: usize, mby: usize, n: usize, quant: i32) -> (i32, bool) {
        let mb_pos = self.mbidx(mbx, mby);
        let q1 = self.mbp.qscale[mb_pos].abs();
        let dqscale_index = tables::DC_SCALE[q1.min(31) as usize] as i32 - 1;
        if dqscale_index < 0 {
            return (0, true);
        }
        let (a0, b0, c0) = self.dc_abc(mbx, mby, n);
        let mut a = a0 as i32;
        let mut b = b0 as i32;
        let mut c = c0 as i32;
        let _ = quant;
        if self.c_avail && !(n == 1 || n == 3) {
            let q2 = self.mbp.qscale[mb_pos - 1].abs();
            if q2 != 0 && q2 != q1 {
                c = dc_rescale(c, q2, dqscale_index);
            }
        }
        if self.a_avail && !(n == 2 || n == 3) {
            let q2 = self.mbp.qscale[mb_pos - self.mb_stride].abs();
            if q2 != 0 && q2 != q1 {
                a = dc_rescale(a, q2, dqscale_index);
            }
        }
        if self.a_avail && self.c_avail && n != 3 {
            let mut off = mb_pos;
            if n != 1 {
                off -= 1;
            }
            if n != 2 {
                off -= self.mb_stride;
            }
            let q2 = self.mbp.qscale[off].abs();
            if q2 != 0 && q2 != q1 {
                b = dc_rescale(b, q2, dqscale_index);
            }
        }
        if self.c_avail && (!self.a_avail || (a - b).abs() <= (b - c).abs()) {
            (c, true)
        } else if self.a_avail {
            (a, false)
        } else {
            (0, true)
        }
    }

    /// 邻居三元组 `(上 a, 左上 b, 左 c)`。越界时读 0（上游那几处**只在可用时才读**，
    /// 所以这里的 0 不会被用到）。
    fn dc_abc(&self, mbx: usize, mby: usize, n: usize) -> (i16, i16, i16) {
        let (base, wrap) = if n < 4 {
            (self.blk(mbx, mby, n), self.b8_stride)
        } else {
            (self.cblk(mbx, mby, n - 4), self.mb_stride)
        };
        let get = |off: isize| -> i16 {
            let idx = base as isize + off;
            if idx < 0 {
                return 0;
            }
            let g = if n < 4 {
                &self.grids.dc_luma
            } else {
                &self.grids.dc_chroma
            };
            *g.get(idx as usize).unwrap_or(&0)
        };
        (get(-(wrap as isize)), get(-(wrap as isize) - 1), get(-1))
    }

    fn set_dc(&mut self, mbx: usize, mby: usize, n: usize, v: i16) {
        if n < 4 {
            let idx = self.blk(mbx, mby, n);
            self.grids.dc_luma[idx] = v;
        } else {
            let idx = self.cblk(mbx, mby, n - 4);
            self.grids.dc_chroma[idx] = v;
        }
    }
}

/// P 帧的 `for (i = 0; i < 6; i++) s->dc_val[0][s->block_index[i]] = 0;`：
/// 帧间块会把 DC 预测值清零（**只清亮度那一份，色度不清** —— 上游也是这样）。
const _: () = ();

