//! MC 插值的 NEON 内核（**仅 aarch64**）。
//!
//! ## 为什么值得写
//!
//! 采样里 `mc_1mv`（¼ 像素插值）+ `chroma_mc` + `load_ref` 占解码 **~37%**，
//! 而这四条路径全是「固定系数 × 连续内存」——正是 NEON 的甜点区。
//!
//! ## 位精确是硬约束
//!
//! NEON 版本与标量版必须**逐位一致**（`tests/mc_neon.rs` 随机参数 A/B +
//! 真样本逐像素 0 差两道判据都在盯）：
//! - 合流竖直趟的中间结果**不夹取**（i16 直存，上游如此；夹了在陡边差 1）；
//! - 水平趟用 **i32** 累加（53 × 16320 远超 i16，标量就是 i32）；
//! - 取整/移位常数逐条对齐标量（`mspel_filter` 按 mode 分 `(bias, shift)`）。
//!
//! 统一 **8 通道**结构：`u8x8` 载入 → `u16`/`i32` 加宽 → 乘加 → 移位 → 夹取 →
//! 窄化回 `u8x8`。
#![allow(unsafe_code)]

use crate::mc::BUF_STRIDE;

/// 标量参照：`mc.rs::mspel_filter` 的同构（余量像素 / A/B 测试都用它）。
#[inline(always)]
fn mspel_scalar(s: impl Fn(isize) -> i32, mode: u32, r: i32) -> i32 {
    match mode {
        1 => (-4 * s(-1) + 53 * s(0) + 18 * s(1) - 3 * s(2) + 32 - r) >> 6,
        2 => (-1 * s(-1) + 9 * s(0) + 9 * s(1) - 1 * s(2) + 8 - r) >> 4,
        _ => (-3 * s(-1) + 18 * s(0) + 53 * s(1) - 4 * s(2) + 32 - r) >> 6,
    }
}

/// 模式系数：`(c0, c1, c2, c3)` —— mode 1/3 是 ¼ 位移那组、mode 2 是 ½ 位移。
#[inline(always)]
fn taps(mode: u32) -> (i32, i32, i32, i32) {
    match mode {
        1 => (-4, 53, 18, -3),
        2 => (-1, 9, 9, -1),
        _ => (-3, 18, 53, -4),
    }
}

/// `mspel_filter` 的 `(bias, shift)`：mode 2 是 `(8-r, 4)`，其余 `(32-r, 6)`。
#[inline(always)]
fn bias_shift(mode: u32, r: i32) -> (i32, i32) {
    if mode == 2 {
        (8 - r, 4)
    } else {
        (32 - r, 6)
    }
}

/// 4 抽头 i16 乘加：`acc = Σ c_k · x_k`（8 通道 i16；四抽头之和不会溢出 i16，见调用点）。
///
/// # Safety
/// 调用方保证 NEON 可用（aarch64）。
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mac4_i16(
    t: std::arch::aarch64::int16x8_t,
    u: std::arch::aarch64::int16x8_t,
    v: std::arch::aarch64::int16x8_t,
    w: std::arch::aarch64::int16x8_t,
    c: (std::arch::aarch64::int16x8_t, std::arch::aarch64::int16x8_t, std::arch::aarch64::int16x8_t, std::arch::aarch64::int16x8_t),
) -> std::arch::aarch64::int16x8_t {
    use std::arch::aarch64::*;
    let acc = vmulq_s16(t, c.0);
    let acc = vmlaq_s16(acc, u, c.1);
    let acc = vmlaq_s16(acc, v, c.2);
    vmlaq_s16(acc, w, c.3)
}

/// 合流两趟的**竖直趟**：`src` 4 行 × `n = w+3` 列 → i16 中间结果（**不夹取**）。
/// 对应标量：`tmp[j*(w+3)+i] = ((v + r) >> shift) as i16`。
///
/// `row0` 已含「整体左移一列」的偏移（见 `mc.rs` 调用点）。
#[cfg(target_arch = "aarch64")]
pub fn vertical_pass(
    src: &[u8],
    row0: usize,
    n: usize,
    vmode: u32,
    shift: i32,
    r: i32,
    tmp: &mut [i16],
) {
    vertical_pass_stride(src, row0, n, vmode, shift, r, tmp, BUF_STRIDE);
}

/// 同 [`vertical_pass`]，但源缓冲行距由调用方给（可直接读参考帧，省一次 load_ref 拷贝）。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn vertical_pass_stride(
    src: &[u8],
    row0: usize,
    n: usize,
    vmode: u32,
    shift: i32,
    r: i32,
    tmp: &mut [i16],
    sstride: usize,
) {
    vertical_pass_rows(src, row0, n, 1, vmode, shift, r, tmp, sstride);
}

/// 整块竖直趟：`rows` 行一次做完，系数/取整向量只建一次。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn vertical_pass_rows(
    src: &[u8],
    row0: usize,
    n: usize,
    rows: usize,
    vmode: u32,
    shift: i32,
    r: i32,
    tmp: &mut [i16],
    sstride: usize,
) {
    let (c0, c1, c2, c3) = taps(vmode);
    unsafe {
        use std::arch::aarch64::*;
        let cv = (
            vdupq_n_s16(c0 as i16),
            vdupq_n_s16(c1 as i16),
            vdupq_n_s16(c2 as i16),
            vdupq_n_s16(c3 as i16),
        );
        let r8 = vdupq_n_s16(r as i16);
        let sh = vdupq_n_s16(-shift as i16);
        for j in 0..rows {
            let rj = row0 + j * sstride;
            let p0 = src.as_ptr().add(rj);
            let p1 = p0.add(sstride);
            let p2 = p0.add(2 * sstride);
            let p3 = p0.add(3 * sstride);
            let out_ptr = tmp.as_mut_ptr().add(j * n);
            if n >= 8 {
                // 最后一个向量与前面重叠（写到 `n-8..n`）：末尾 3 个像素不必再走标量尾。
                // 四抽头之和（±18105 + r）在 i16 内，与标量 i32 逐位相同。
                let last = n - 8;
                let mut i = 0usize;
                loop {
                    let a = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p0.add(i))));
                    let b = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p1.add(i))));
                    let c = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p2.add(i))));
                    let d = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p3.add(i))));
                    let acc = mac4_i16(a, b, c, d, cv);
                    let out = vshlq_s16(vaddq_s16(acc, r8), sh);
                    vst1q_s16(out_ptr.add(i), out);
                    if i >= last {
                        break;
                    }
                    i = (i + 8).min(last);
                }
            } else {
                for i in 0..n {
                    let s = |k: isize| {
                        i32::from(src[(rj as isize + i as isize + k * sstride as isize) as usize])
                    };
                    let v = c0 * s(0) + c1 * s(1) + c2 * s(2) + c3 * s(3);
                    tmp[j * n + i] = ((v + r) >> shift) as i16;
                }
            }
        }
    }
}

/// 合流两趟的**水平趟**：tmp 4 列抽头 → u8 输出（clamp 0..255）。
/// 对应标量：`dst = ((h + r2) >> 7).clamp(0, 255)`，h 用 **i32** 累加。
///
/// `t` 是本行第一个输出的下标（抽头从 `t-1` 起，共 w 列）。
#[cfg(target_arch = "aarch64")]
pub fn horizontal_pass(
    tmp: &[i16],
    t: usize,
    w: usize,
    hmode: u32,
    r2: i32,
    dst: &mut [u8],
    drow: usize,
) {
    horizontal_pass_rows(tmp, t, 0, w, 1, hmode, r2, dst, drow, 0);
}

/// 整块水平趟：`rows` 行一次做完，系数/取整/夹取向量只建一次。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn horizontal_pass_rows(
    tmp: &[i16],
    t0: usize,
    tstep: usize,
    w: usize,
    rows: usize,
    hmode: u32,
    r2: i32,
    dst: &mut [u8],
    drow0: usize,
    dstride: usize,
) {
    let (c0, c1, c2, c3) = taps(hmode);
    unsafe {
        use std::arch::aarch64::*;
        let cv = (
            vdup_n_s16(c0 as i16),
            vdup_n_s16(c1 as i16),
            vdup_n_s16(c2 as i16),
            vdup_n_s16(c3 as i16),
        );
        let r4 = vdupq_n_s32(r2);
        for j in 0..rows {
            let t = t0 + j * tstep;
            let drow = drow0 + j * dstride;
            let mut i = 0usize;
            while i + 8 <= w {
                // ⚠️ 抽头从 `t-1` 起（标量是 `tmp[o-1..o+2]`）—— 第一版从 `t` 起
                // 差了一列，A/B 测试当场抓住（0 vs 255）。
                // t ≥ 1，`t + i + k` 恒非负 —— 用下标而不是 offset（顺带免 unsafe）。
                let ld = |k: isize| vld1q_s16(tmp.as_ptr().add((t as isize + i as isize + k) as usize));
                let (va, vb, vc, vd) = (ld(-1), ld(0), ld(1), ld(2));
                // 低 4 / 高 4 各用 i16×i16→i32 的乘加，免掉 i16→i32 宽化与运行时 vdup。
                let lo = vmlal_s16(
                    vmlal_s16(
                        vmlal_s16(
                            vmull_s16(vget_low_s16(va), cv.0),
                            vget_low_s16(vb),
                            cv.1,
                        ),
                        vget_low_s16(vc),
                        cv.2,
                    ),
                    vget_low_s16(vd),
                    cv.3,
                );
                let hi = vmlal_s16(
                    vmlal_s16(
                        vmlal_s16(
                            vmull_s16(vget_high_s16(va), cv.0),
                            vget_high_s16(vb),
                            cv.1,
                        ),
                        vget_high_s16(vc),
                        cv.2,
                    ),
                    vget_high_s16(vd),
                    cv.3,
                );
                let l = vshrq_n_s32(vaddq_s32(lo, r4), 7);
                let h = vshrq_n_s32(vaddq_s32(hi, r4), 7);
                let u = vqmovun_s16(vcombine_s16(vqmovn_s32(l), vqmovn_s32(h)));
                vst1_u8(dst.as_mut_ptr().add(drow + i), u);
                i += 8;
            }
            while i < w {
                let o = t + i;
                let (a, b, c, d) = (
                    i32::from(tmp[o - 1]),
                    i32::from(tmp[o]),
                    i32::from(tmp[o + 1]),
                    i32::from(tmp[o + 2]),
                );
                let h = match hmode {
                    1 => -4 * a + 53 * b + 18 * c - 3 * d,
                    2 => -1 * a + 9 * b + 9 * c - 1 * d,
                    _ => -3 * a + 18 * b + 53 * c - 4 * d,
                };
                dst[drow + i] = ((h + r2) >> 7).clamp(0, 255) as u8;
                i += 1;
            }
        }
    }
}

/// 单向竖直（hmode == 0）：4 行抽头 → u8（clamp 0..255）。
/// 对应标量 `mspel_filter(src, off, BUF_STRIDE, vmode, r)`，`r = 1 - rnd`。
#[cfg(target_arch = "aarch64")]
pub fn single_vertical(
    src: &[u8],
    row0: usize,
    w: usize,
    vmode: u32,
    r: i32,
    dst: &mut [u8],
    drow: usize,
) {
    single_vertical_stride(src, row0, w, vmode, r, dst, drow, BUF_STRIDE);
}

/// 同 [`single_vertical`]，但源缓冲行距由调用方给。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn single_vertical_stride(
    src: &[u8],
    row0: usize,
    w: usize,
    vmode: u32,
    r: i32,
    dst: &mut [u8],
    drow: usize,
    sstride: usize,
) {
    single_vertical_rows(src, row0, w, 1, vmode, r, dst, drow, 0, sstride);
}

/// 整块单向竖直：`rows` 行一次做完。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn single_vertical_rows(
    src: &[u8],
    row0: usize,
    w: usize,
    rows: usize,
    vmode: u32,
    r: i32,
    dst: &mut [u8],
    drow0: usize,
    dstride: usize,
    sstride: usize,
) {
    let (c0, c1, c2, c3) = taps(vmode);
    let (bias, shift) = bias_shift(vmode, r);
    unsafe {
        use std::arch::aarch64::*;
        let cv = (
            vdupq_n_s16(c0 as i16),
            vdupq_n_s16(c1 as i16),
            vdupq_n_s16(c2 as i16),
            vdupq_n_s16(c3 as i16),
        );
        let bias8 = vdupq_n_s16(bias as i16);
        let sh = vdupq_n_s16(-shift as i16);
        for j in 0..rows {
            let rj = row0 + j * sstride;
            let drow = drow0 + j * dstride;
            let p0 = src.as_ptr().add(rj);
            let pm = p0.sub(sstride);
            let p1 = p0.add(sstride);
            let p2 = p0.add(2 * sstride);
            let mut i = 0usize;
            while i + 8 <= w {
                // ⚠️ 系数 c0 打在 **s(-1)** 上：行基址要上移一行。
                let a = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(pm.add(i))));
                let b = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p0.add(i))));
                let c = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p1.add(i))));
                let d = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(p2.add(i))));
                let acc = mac4_i16(a, b, c, d, cv);
                let out = vshlq_s16(vaddq_s16(acc, bias8), sh);
                // 饱和窄化到 u8 恰好等于 clamp(0,255)。
                vst1_u8(dst.as_mut_ptr().add(drow + i), vqmovun_s16(out));
                i += 8;
            }
            while i < w {
                let off = (rj + i) as isize;
                let s = |k: isize| i32::from(src[(off + k * sstride as isize) as usize]);
                dst[drow + i] = mspel_scalar(s, vmode, r).clamp(0, 255) as u8;
                i += 1;
            }
        }
    }
}

/// 单向水平（vmode == 0）：一行内 4 列抽头 → u8。
/// 对应标量 `mspel_filter(src, off, 1, hmode, rnd)`。
#[cfg(target_arch = "aarch64")]
pub fn single_horizontal(
    src: &[u8],
    row: usize,
    w: usize,
    hmode: u32,
    rnd: i32,
    dst: &mut [u8],
    drow: usize,
) {
    single_horizontal_rows(src, row, w, 1, hmode, rnd, dst, drow, 0, 0);
}

/// 整块单向水平：`rows` 行一次做完。
/// `row0` 与 `drow0` 是首行的基址，`sstride` / `dstride` 是行距。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn single_horizontal_rows(
    src: &[u8],
    row0: usize,
    w: usize,
    rows: usize,
    hmode: u32,
    rnd: i32,
    dst: &mut [u8],
    drow0: usize,
    dstride: usize,
    sstride: usize,
) {
    let (c0, c1, c2, c3) = taps(hmode);
    let (bias, shift) = bias_shift(hmode, rnd);
    unsafe {
        use std::arch::aarch64::*;
        let cv = (
            vdupq_n_s16(c0 as i16),
            vdupq_n_s16(c1 as i16),
            vdupq_n_s16(c2 as i16),
            vdupq_n_s16(c3 as i16),
        );
        let bias8 = vdupq_n_s16(bias as i16);
        let sh = vdupq_n_s16(-shift as i16);
        for j in 0..rows {
            let row = row0 + j * sstride;
            let drow = drow0 + j * dstride;
            let mut i = 0usize;
            while i + 8 <= w {
                let base = row + i;
                let a = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src.as_ptr().add(base - 1))));
                let b = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src.as_ptr().add(base))));
                let c = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src.as_ptr().add(base + 1))));
                let d = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(src.as_ptr().add(base + 2))));
                let acc = mac4_i16(a, b, c, d, cv);
                let out = vshlq_s16(vaddq_s16(acc, bias8), sh);
                vst1_u8(dst.as_mut_ptr().add(drow + i), vqmovun_s16(out));
                i += 8;
            }
            while i < w {
                let off = (row + i) as isize;
                let s = |k: isize| i32::from(src[(off + k) as usize]);
                dst[drow + i] = mspel_scalar(s, hmode, rnd).clamp(0, 255) as u8;
                i += 1;
            }
        }
    }
}

/// 色度 8×8 双线性：`(a*o + b*(o+1) + c*(o+S) + d*(o+S+1) + bias) >> 6`。
/// 全程非负（u16 内不溢出：64×255 + 32 < 65536），一条 unsigned 流水到底。
#[cfg(target_arch = "aarch64")]
pub fn chroma_mc8(
    dst: &mut [u8],
    dstride: usize,
    dx: usize,
    dy: usize,
    src: &[u8],
    base: usize,
    a: i32,
    b: i32,
    c: i32,
    d: i32,
    bias: u32,
) {
    chroma_mc8_strided(
        dst,
        dstride,
        dx,
        dy,
        src,
        base,
        BUF_STRIDE,
        a,
        b,
        c,
        d,
        bias,
    );
}

/// 同 [`chroma_mc8`]，但源缓冲行距由调用方给（色度用更窄的 9×9 缓冲）。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn chroma_mc8_strided(
    dst: &mut [u8],
    dstride: usize,
    dx: usize,
    dy: usize,
    src: &[u8],
    base: usize,
    bstride: usize,
    a: i32,
    b: i32,
    c: i32,
    d: i32,
    bias: u32,
) {
    unsafe {
        use std::arch::aarch64::*;
        let va = vdup_n_u8(a as u8);
        let vb = vdup_n_u8(b as u8);
        let vc = vdup_n_u8(c as u8);
        let vd = vdup_n_u8(d as u8);
        let vbias = vdupq_n_u16(bias as u16);
        for j in 0..8usize {
            let o = base + j * bstride;
            let p0 = vld1_u8(src.as_ptr().add(o));
            let p1 = vld1_u8(src.as_ptr().add(o + 1));
            let p2 = vld1_u8(src.as_ptr().add(o + bstride));
            let p3 = vld1_u8(src.as_ptr().add(o + bstride + 1));
            let mut acc = vmull_u8(p0, va);
            acc = vmlal_u8(acc, p1, vb);
            acc = vmlal_u8(acc, p2, vc);
            acc = vmlal_u8(acc, p3, vd);
            acc = vaddq_u16(acc, vbias);
            let out = vshrn_n_u16(acc, 6);
            vst1_u8(dst.as_mut_ptr().add((dy + j) * dstride + dx), out);
        }
    }
}

/// hpel 半像素行：`(x + y + r2) >> 1`（r2 ∈ {0,1}，hadd / rhadd 一次到位）。
#[cfg(target_arch = "aarch64")]
pub fn hpel_avg2_row(src: &[u8], s: usize, dst: &mut [u8], d: usize, w: usize, round: bool) {
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0usize;
        while i + 16 <= w {
            let x = vld1q_u8(src.as_ptr().add(s + i));
            let y = vld1q_u8(src.as_ptr().add(s + i + 1));
            let o = if round {
                vrhaddq_u8(x, y)
            } else {
                vhaddq_u8(x, y)
            };
            vst1q_u8(dst.as_mut_ptr().add(d + i), o);
            i += 16;
        }
        while i < w {
            let r2 = i32::from(round);
            dst[d + i] = ((i32::from(src[s + i]) + i32::from(src[s + i + 1]) + r2) >> 1) as u8;
            i += 1;
        }
    }
}

/// hpel 四抽头行：`(a + b + c + d + r4) >> 2`（r4 ∈ {1,2}）。
/// u16 域求和（4×255 + 2 不溢出），右移两位再窄化 —— 与标量 i32 逐位一致。
#[cfg(target_arch = "aarch64")]
pub fn hpel_avg4_row(src: &[u8], s: usize, dst: &mut [u8], d: usize, w: usize, r4: u32) {
    hpel_avg4_row_stride(src, s, dst, d, w, r4, BUF_STRIDE);
}

/// 同 [`hpel_avg4_row`]，但源缓冲行距由调用方给。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn hpel_avg4_row_stride(
    src: &[u8],
    s: usize,
    dst: &mut [u8],
    d: usize,
    w: usize,
    r4: u32,
    sstride: usize,
) {
    unsafe {
        use std::arch::aarch64::*;
        let bias = vdupq_n_u16(r4 as u16);
        let mut i = 0usize;
        while i + 16 <= w {
            let t0 = vld1q_u8(src.as_ptr().add(s + i));
            let t1 = vld1q_u8(src.as_ptr().add(s + i + 1));
            let t2 = vld1q_u8(src.as_ptr().add(s + i + sstride));
            let t3 = vld1q_u8(src.as_ptr().add(s + i + sstride + 1));
            let ab = vaddl_u8(vget_low_u8(t0), vget_low_u8(t1));
            let cd = vaddl_u8(vget_low_u8(t2), vget_low_u8(t3));
            let abh = vaddl_high_u8(t0, t1);
            let cdh = vaddl_high_u8(t2, t3);
            let lo = vshrq_n_u16(vaddq_u16(vaddq_u16(ab, cd), bias), 2);
            let hi = vshrq_n_u16(vaddq_u16(vaddq_u16(abh, cdh), bias), 2);
            vst1q_u8(
                dst.as_mut_ptr().add(d + i),
                vcombine_u8(vmovn_u16(lo), vmovn_u16(hi)),
            );
            i += 16;
        }
        while i < w {
            let o = s + i;
            dst[d + i] = ((i32::from(src[o])
                + i32::from(src[o + 1])
                + i32::from(src[o + sstride])
                + i32::from(src[o + sstride + 1])
                + r4 as i32)
                >> 2) as u8;
            i += 1;
        }
    }
}

/// 整像素参考块拷贝：`w` ∈ {8, 16} 时每行一次向量载入/存储。
/// 调用方保证源、目的块都在各自平面内（`mc.rs` 的整像素快路已经判过）。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn copy_block_rows(
    dst: &mut [u8],
    dstride: usize,
    dx: usize,
    dy: usize,
    src: &[u8],
    sstride: usize,
    sx: usize,
    sy: usize,
    w: usize,
    h: usize,
) {
    unsafe {
        use std::arch::aarch64::*;
        if w == 16 {
            for j in 0..h {
                let sp = src.as_ptr().add((sy + j) * sstride + sx);
                let dp = dst.as_mut_ptr().add((dy + j) * dstride + dx);
                vst1q_u8(dp, vld1q_u8(sp));
            }
        } else if w == 8 {
            for j in 0..h {
                let sp = src.as_ptr().add((sy + j) * sstride + sx);
                let dp = dst.as_mut_ptr().add((dy + j) * dstride + dx);
                vst1_u8(dp, vld1_u8(sp));
            }
        } else {
            for j in 0..h {
                let sp = (sy + j) * sstride + sx;
                let dp = (dy + j) * dstride + dx;
                for i in 0..w {
                    dst[dp + i] = src[sp + i];
                }
            }
        }
    }
}

/// 整像素块平均：`dst = (dst + src + 1) >> 1`（`vrhadd` 与标量逐位一致）。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn avg_block_rows(
    dst: &mut [u8],
    dstride: usize,
    dx: usize,
    dy: usize,
    src: &[u8],
    sstride: usize,
    sx: usize,
    sy: usize,
    w: usize,
    h: usize,
) {
    unsafe {
        use std::arch::aarch64::*;
        if w == 16 {
            for j in 0..h {
                let sp = src.as_ptr().add((sy + j) * sstride + sx);
                let dp = dst.as_mut_ptr().add((dy + j) * dstride + dx);
                let a = vld1q_u8(dp);
                let b = vld1q_u8(sp);
                vst1q_u8(dp, vrhaddq_u8(a, b));
            }
        } else if w == 8 {
            for j in 0..h {
                let sp = src.as_ptr().add((sy + j) * sstride + sx);
                let dp = dst.as_mut_ptr().add((dy + j) * dstride + dx);
                let a = vld1_u8(dp);
                let b = vld1_u8(sp);
                vst1_u8(dp, vrhadd_u8(a, b));
            }
        } else {
            for j in 0..h {
                let sp = (sy + j) * sstride + sx;
                let dp = (dy + j) * dstride + dx;
                for i in 0..w {
                    dst[dp + i] = ((u32::from(dst[dp + i]) + u32::from(src[sp + i]) + 1) >> 1) as u8;
                }
            }
        }
    }
}


/// 8×4 逆变换（第二趟 + 写像素用 NEON；第一趟标量）。
/// 与 `idct::inv_trans_8x4` 逐像素一致：`>> 3` 落 i16 截断、`>> 7` 算术右移、
/// `add_clip` 先夹 [-255,255] 再与像素相加（等价于直接 clamp）。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn inv_trans_8x4_neon(
    dst: &mut [u8],
    stride: usize,
    block: &[i16],
    x: usize,
    y: usize,
) {
    unsafe {
        use std::arch::aarch64::*;
        let mut tmp = [[0i16; 8]; 4];
        for i in 0..4usize {
            let b = &block[i * 8..i * 8 + 8];
            let s = |k: usize| i32::from(b[k]);
            let (t1, t2, t3, t4) = (
                12 * (s(0) + s(4)) + 4,
                12 * (s(0) - s(4)) + 4,
                16 * s(2) + 6 * s(6),
                6 * s(2) - 16 * s(6),
            );
            let (t5, t6, t7, t8) = (t1 + t3, t2 + t4, t2 - t4, t1 - t3);
            let (u1, u2, u3, u4) = (
                16 * s(1) + 15 * s(3) + 9 * s(5) + 4 * s(7),
                15 * s(1) - 4 * s(3) - 16 * s(5) - 9 * s(7),
                9 * s(1) - 16 * s(3) + 4 * s(5) + 15 * s(7),
                4 * s(1) - 9 * s(3) + 15 * s(5) - 16 * s(7),
            );
            tmp[i][0] = ((t5 + u1) >> 3) as i16;
            tmp[i][1] = ((t6 + u2) >> 3) as i16;
            tmp[i][2] = ((t7 + u3) >> 3) as i16;
            tmp[i][3] = ((t8 + u4) >> 3) as i16;
            tmp[i][4] = ((t8 - u4) >> 3) as i16;
            tmp[i][5] = ((t7 - u3) >> 3) as i16;
            tmp[i][6] = ((t6 - u2) >> 3) as i16;
            tmp[i][7] = ((t5 - u1) >> 3) as i16;
        }
        let c17 = vdupq_n_s32(17);
        let c22 = vdupq_n_s32(22);
        let c10 = vdupq_n_s32(10);
        let c64 = vdupq_n_s32(64);
        // 一次吃两批（各 4 列）：s*_l 是列 0..3，s*_h 是列 4..7。
        let load = |k: usize| {
            let v = vld1q_s16((tmp.as_ptr() as *const i16).add(k * 8));
            (vmovl_s16(vget_low_s16(v)), vmovl_s16(vget_high_s16(v)))
        };
        let (s0l, s0h) = load(0);
        let (s1l, s1h) = load(1);
        let (s2l, s2h) = load(2);
        let (s3l, s3h) = load(3);
        let calc = |s0: int32x4_t, s1: int32x4_t, s2: int32x4_t, s3: int32x4_t| {
            let t1 = vaddq_s32(vmulq_s32(vaddq_s32(s0, s2), c17), c64);
            let t2 = vaddq_s32(vmulq_s32(vsubq_s32(s0, s2), c17), c64);
            let t3 = vaddq_s32(vmulq_s32(s1, c22), vmulq_s32(s3, c10));
            let t4 = vsubq_s32(vmulq_s32(s3, c22), vmulq_s32(s1, c10));
            (
                vshrq_n_s32(vaddq_s32(t1, t3), 7),
                vshrq_n_s32(vsubq_s32(t2, t4), 7),
                vshrq_n_s32(vaddq_s32(t2, t4), 7),
                vshrq_n_s32(vsubq_s32(t1, t3), 7),
            )
        };
        let (o0l, o0h, o1l, o1h);
        let (o2l, o2h, o3l, o3h);
        {
            let (a, b, c, d) = calc(s0l, s1l, s2l, s3l);
            o0l = a;
            o1l = b;
            o2l = c;
            o3l = d;
        }
        {
            let (a, b, c, d) = calc(s0h, s1h, s2h, s3h);
            o0h = a;
            o1h = b;
            o2h = c;
            o3h = d;
        }
        let rows_l = [o0l, o1l, o2l, o3l];
        let rows_h = [o0h, o1h, o2h, o3h];
        let neg255 = vdupq_n_s32(-255);
        let pos255 = vdupq_n_s32(255);
        for r in 0..4usize {
            let lo = vminq_s32(vmaxq_s32(rows_l[r], neg255), pos255);
            let hi = vminq_s32(vmaxq_s32(rows_h[r], neg255), pos255);
            let o16 = vcombine_s16(vmovn_s32(lo), vmovn_s32(hi));
            let off = (y + r) * stride + x;
            let d8 = vld1_u8(dst.as_ptr().add(off));
            let d16 = vreinterpretq_s16_u16(vmovl_u8(d8));
            let sum = vaddq_s16(o16, d16);
            vst1_u8(dst.as_mut_ptr().add(off), vqmovun_s16(sum));
        }
    }
}

/// 4×4 逆变换（第二趟 + 写像素用 NEON；第一趟标量）。
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
pub fn inv_trans_4x4_neon(
    dst: &mut [u8],
    stride: usize,
    block: &[i16],
    x: usize,
    y: usize,
) {
    unsafe {
        use std::arch::aarch64::*;
        let mut tmp = [[0i16; 4]; 4];
        for r in 0..4usize {
            let b = &block[r * 8..r * 8 + 4];
            let s = |k: usize| i32::from(b[k]);
            let (t1, t2) = (17 * (s(0) + s(2)) + 4, 17 * (s(0) - s(2)) + 4);
            let (t3, t4) = (22 * s(1) + 10 * s(3), 22 * s(3) - 10 * s(1));
            tmp[r][0] = ((t1 + t3) >> 3) as i16;
            tmp[r][1] = ((t2 - t4) >> 3) as i16;
            tmp[r][2] = ((t2 + t4) >> 3) as i16;
            tmp[r][3] = ((t1 - t3) >> 3) as i16;
        }
        let c17 = vdupq_n_s32(17);
        let c22 = vdupq_n_s32(22);
        let c10 = vdupq_n_s32(10);
        let c64 = vdupq_n_s32(64);
        let s0 = vmovl_s16(vld1_s16((tmp.as_ptr() as *const i16).add(0)));
        let s1 = vmovl_s16(vld1_s16((tmp.as_ptr() as *const i16).add(4)));
        let s2 = vmovl_s16(vld1_s16((tmp.as_ptr() as *const i16).add(8)));
        let s3 = vmovl_s16(vld1_s16((tmp.as_ptr() as *const i16).add(12)));
        let t1 = vaddq_s32(vmulq_s32(vaddq_s32(s0, s2), c17), c64);
        let t2 = vaddq_s32(vmulq_s32(vsubq_s32(s0, s2), c17), c64);
        let t3 = vaddq_s32(vmulq_s32(s1, c22), vmulq_s32(s3, c10));
        let t4 = vsubq_s32(vmulq_s32(s3, c22), vmulq_s32(s1, c10));
        let outs = [
            vshrq_n_s32(vaddq_s32(t1, t3), 7),
            vshrq_n_s32(vsubq_s32(t2, t4), 7),
            vshrq_n_s32(vaddq_s32(t2, t4), 7),
            vshrq_n_s32(vsubq_s32(t1, t3), 7),
        ];
        let neg255 = vdupq_n_s32(-255);
        let pos255 = vdupq_n_s32(255);
        for r in 0..4usize {
            let v = vminq_s32(vmaxq_s32(outs[r], neg255), pos255);
            let o16 = vcombine_s16(vmovn_s32(v), vdup_n_s16(0));
            let off = (y + r) * stride + x;
            let mut src = [0u8; 8];
            src[..4].copy_from_slice(&dst[off..off + 4]);
            let d8 = vld1_u8(src.as_ptr());
            let d16 = vreinterpretq_s16_u16(vmovl_u8(d8));
            let sum = vqmovun_s16(vaddq_s16(o16, d16));
            let out: [u8; 8] = std::mem::transmute(sum);
            dst[off..off + 4].copy_from_slice(&out[..4]);
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod inv_trans_tests {
    use super::*;

    fn add_clip(d: u8, v: i32) -> u8 {
        (i32::from(d) + v).clamp(0, 255) as u8
    }

    fn ref_8x4(dst: &mut [u8], stride: usize, block: &[i16], x: usize, y: usize) {
        let mut tmp = [[0i16; 8]; 4];
        for i in 0..4usize {
            let b = &block[i * 8..i * 8 + 8];
            let s = |k: usize| i32::from(b[k]);
            let (t1, t2, t3, t4) = (
                12 * (s(0) + s(4)) + 4,
                12 * (s(0) - s(4)) + 4,
                16 * s(2) + 6 * s(6),
                6 * s(2) - 16 * s(6),
            );
            let (t5, t6, t7, t8) = (t1 + t3, t2 + t4, t2 - t4, t1 - t3);
            let (u1, u2, u3, u4) = (
                16 * s(1) + 15 * s(3) + 9 * s(5) + 4 * s(7),
                15 * s(1) - 4 * s(3) - 16 * s(5) - 9 * s(7),
                9 * s(1) - 16 * s(3) + 4 * s(5) + 15 * s(7),
                4 * s(1) - 9 * s(3) + 15 * s(5) - 16 * s(7),
            );
            tmp[i][0] = ((t5 + u1) >> 3) as i16;
            tmp[i][1] = ((t6 + u2) >> 3) as i16;
            tmp[i][2] = ((t7 + u3) >> 3) as i16;
            tmp[i][3] = ((t8 + u4) >> 3) as i16;
            tmp[i][4] = ((t8 - u4) >> 3) as i16;
            tmp[i][5] = ((t7 - u3) >> 3) as i16;
            tmp[i][6] = ((t6 - u2) >> 3) as i16;
            tmp[i][7] = ((t5 - u1) >> 3) as i16;
        }
        let mut out = [[0i32; 8]; 4];
        for i in 0..8usize {
            let s = |k: usize| i32::from(tmp[k][i]);
            let (t1, t2) = (17 * (s(0) + s(2)) + 64, 17 * (s(0) - s(2)) + 64);
            let (t3, t4) = (22 * s(1) + 10 * s(3), 22 * s(3) - 10 * s(1));
            out[0][i] = (t1 + t3) >> 7;
            out[1][i] = (t2 - t4) >> 7;
            out[2][i] = (t2 + t4) >> 7;
            out[3][i] = (t1 - t3) >> 7;
        }
        for r in 0..4usize {
            let off = (y + r) * stride + x;
            for (c, &v) in out[r].iter().enumerate() {
                dst[off + c] = add_clip(dst[off + c], v);
            }
        }
    }

    fn ref_4x4(dst: &mut [u8], stride: usize, block: &[i16], x: usize, y: usize) {
        let mut tmp = [[0i16; 4]; 4];
        for r in 0..4usize {
            let b = &block[r * 8..r * 8 + 4];
            let s = |k: usize| i32::from(b[k]);
            let (t1, t2) = (17 * (s(0) + s(2)) + 4, 17 * (s(0) - s(2)) + 4);
            let (t3, t4) = (22 * s(1) + 10 * s(3), 22 * s(3) - 10 * s(1));
            tmp[r][0] = ((t1 + t3) >> 3) as i16;
            tmp[r][1] = ((t2 - t4) >> 3) as i16;
            tmp[r][2] = ((t2 + t4) >> 3) as i16;
            tmp[r][3] = ((t1 - t3) >> 3) as i16;
        }
        let mut out = [[0i32; 4]; 4];
        for i in 0..4usize {
            let s = |k: usize| i32::from(tmp[k][i]);
            let (t1, t2) = (17 * (s(0) + s(2)) + 64, 17 * (s(0) - s(2)) + 64);
            let (t3, t4) = (22 * s(1) + 10 * s(3), 22 * s(3) - 10 * s(1));
            out[0][i] = (t1 + t3) >> 7;
            out[1][i] = (t2 - t4) >> 7;
            out[2][i] = (t2 + t4) >> 7;
            out[3][i] = (t1 - t3) >> 7;
        }
        for r in 0..4usize {
            let off = (y + r) * stride + x;
            for (c, &v) in out[r].iter().enumerate() {
                dst[off + c] = add_clip(dst[off + c], v);
            }
        }
    }

    #[test]
    fn neon_abt_matches_scalar() {
        let mut seed = 0x1234_5678u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for case in 0..200 {
            let mut block = [0i16; 64];
            for (i, v) in block.iter_mut().enumerate() {
                let r = next();
                *v = if case % 7 == 0 {
                    if i % 2 == 0 { i16::MIN } else { i16::MAX }
                } else {
                    ((r >> 16) as i16) / 8
                };
            }
            let mut base = vec![0u8; 32 * 32];
            for p in base.iter_mut() {
                *p = next() as u8;
            }
            let xs = [0usize, 4, 8, 16, 24];
            for &x in &xs {
                for &y in &[0usize, 4, 8] {
                    let mut a = base.clone();
                    let mut b = base.clone();
                    inv_trans_8x4_neon(&mut a, 32, &block, x, y);
                    ref_8x4(&mut b, 32, &block, x, y);
                    assert_eq!(a, b, "8x4 case={case} x={x} y={y}");
                    let mut a = base.clone();
                    let mut b = base.clone();
                    inv_trans_4x4_neon(&mut a, 32, &block, x, y);
                    ref_4x4(&mut b, 32, &block, x, y);
                    assert_eq!(a, b, "4x4 case={case} x={x} y={y}");
                }
            }
        }
    }
}
