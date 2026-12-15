//! 运动补偿（渐进式）：亮度四分之一 / 半像素插值 + 色度双线性。
//!
//! 对照上游：`vc1_mc.c` 的 `ff_vc1_mc_1mv()` / `ff_vc1_mc_4mv_luma()` /
//! `ff_vc1_mc_4mv_chroma()`（各自只留渐进式那一支），插值核来自 `vc1dsp.c` 的
//! `vc1_mspel_*`，色度来自 `h264chroma` 与 `vc1dsp` 的 `put_no_rnd_vc1_chroma_*`。
//!
//! ## 越界：永远先拷进本地缓冲
//!
//! 上游分两条路（够用就直接指参考帧、越界才 `emulated_edge_mc` 拷一份）。这里
//! **一律**拷进本地缓冲并做边缘复制 —— 两者在「没越界」时逐像素相同，而统一之后
//! 少一条只在边界上才走、因而最难验的路径。缓冲的布局：源坐标 `(src_x - pad, src_y - pad)`
//! 落在 `(pad, pad)`，`pad = mspel`（插值核要往左上多读 `mspel` 个像素）。
//!
//! ## 取整位 `rnd`
//!
//! `rnd` 是**逐帧翻转**的一位（位流里没有它，见 `HeaderState::rnd`）：它同时决定
//! 亮度插值的取整偏置与色度走哪张表（`rnd=0` 走 h264 的 `+32`，`rnd=1` 走 VC-1 的 `+28`）。
//! 少一处就是「一半的帧偏半个像素」。

use v2v_kernel::mc::mid_pred;

use crate::decoder::Ctx;

/// 本地缓冲的边长（够放 16×16 块 + mspel 的余量）。
///
/// ⚠️ 这两个常数**不能随便调大**：`let mut buf = [0u8; BUF * BUF]` 是**每个块**都要
/// 清零一次的栈数组，而 MC 每个宏块至少进一次（4MV 是四次）。24 是「够用且最小」那一档：
/// mspel 时 `base = BUF_STRIDE + 1`、`k = 19`，最远读到 `(1+19)*BUF_STRIDE + 19 = 499 < 576`。
const BUF: usize = 24;
#[doc(hidden)]
pub const BUF_STRIDE: usize = BUF;

/// 色度只需 9×9（8×8 双线性 + 1 行 1 列抽头），单独用更窄的行距。
const CHROMA_BUF_STRIDE: usize = 9;
const CHROMA_BUF: usize = CHROMA_BUF_STRIDE * CHROMA_BUF_STRIDE;

/// `vc1_mspel_filter()`：单向插值（`stride` 是跨过边缘的方向）。
fn mspel_filter(src: &[u8], off: isize, stride: isize, mode: u32, r: i32) -> i32 {
    let s = |k: isize| src[(off + k * stride) as usize] as i32;
    match mode {
        0 => s(0),
        1 => (-4 * s(-1) + 53 * s(0) + 18 * s(1) - 3 * s(2) + 32 - r) >> 6,
        2 => (-1 * s(-1) + 9 * s(0) + 9 * s(1) - 1 * s(2) + 8 - r) >> 4,
        _ => (-3 * s(-1) + 18 * s(0) + 53 * s(1) - 4 * s(2) + 32 - r) >> 6,
    }
}

/// 拷贝 K 字节（`K` 编译期常量）：用 `zip` 逐字节写 —— 避免 `copy_from_slice` 在
/// 8/16/17/19 这种小尺寸上变成一次真正的 `memmove` 调用（仓里别处实测过：小尺寸
/// `copy_from_slice` 会落到 `memmove`，在解码/编码里占好几个百分点）。
#[inline(always)]
fn copy_row_k<const K: usize>(dst: &mut [u8], d: usize, src: &[u8], s: usize) {
    let d = &mut dst[d..d + K];
    let s = &src[s..s + K];
    for (a, b) in d.iter_mut().zip(s.iter()) {
        *a = *b;
    }
}

/// `OPNAME vc1_mspel_mc`：`W × W` 块的四分之一像素插值（`hmode` / `vmode` ∈ 0..4）。
///
/// `W` 走**常量泛型**而不是运行时参数：中间结果缓冲正好 `(W+3)*W` 个 i16，
/// 不必按最大尺寸（16）开一个再白清零一大半 —— 4MV 时每个宏块要进四次，
/// 那个 memset 是实打实的浪费。顺带每个 `W` 各自单态化，内层循环能完全展开。
#[allow(clippy::too_many_arguments)]
fn mspel_mc<const W: usize>(
    dst: &mut [u8],
    dstride: usize,
    dx: usize,
    dy: usize,
    src: &[u8],
    base: usize,
    sstride: usize,
    hmode: u32,
    vmode: u32,
    rnd: i32,
    // 调用方按 `(W+3)*W` 开（常量泛型不能在数组长度里做算术），这里只切片。
    tmp: &mut [i16],
) {
    let w = W;
    let b = base as isize;
    if vmode != 0 {
        if hmode != 0 {
            // 两趟：先竖直（出中间结果），再水平。
            const SHIFT_VALUE: [i32; 4] = [0, 5, 1, 5];
            let shift = (SHIFT_VALUE[hmode as usize] + SHIFT_VALUE[vmode as usize]) >> 1;
            let r = (1 << (shift - 1)) + rnd - 1;
            // ⚠️ 中间结果**不夹取**（上游就是 `int16_t` 直接存）——夹了会在
            // 陡边处差 1，而那种差只出现在少数像素上，最难查。
            //
            // 缓冲**正好** `(W+3)*W`：由调用方按常量开，不为 8×8 白开 16×16 的。
            let tmp = &mut tmp[..(W + 3) * W];
            // 竖直那一趟：4 个抽头是「上下 4 行、同一列」。把**行偏移**提到内层循环
            // 外面，`vmode` 的系数选择也跟着提出来 —— 原来每像素都要重新 match 一次
            // （走的是 `mspel_filter16`，那个 `match mode` 在函数里）。
            #[cfg(target_arch = "aarch64")]
            {
                let row0 = (b - sstride as isize - 1) as usize;
                crate::neon::vertical_pass_rows(
                    src, row0, w + 3, w, vmode, shift, r, tmp, sstride,
                );
            }
            #[cfg(not(target_arch = "aarch64"))]
            for j in 0..w {
                // `src -= 1`：竖直那一趟整体左移一列（与上游一致）。
                let row0 = (b + (j as isize - 1) * sstride as isize - 1) as usize;
                for i in 0..(w + 3) {
                    let o = row0 + i;
                    let (a, bb, c, d) = (
                        src[o] as i32,
                        src[o + sstride] as i32,
                        src[o + 2 * sstride] as i32,
                        src[o + 3 * sstride] as i32,
                    );
                    let v = match vmode {
                        1 => -4 * a + 53 * bb + 18 * c - 3 * d,
                        2 => -1 * a + 9 * bb + 9 * c - 1 * d,
                        _ => -3 * a + 18 * bb + 53 * c - 4 * d,
                    };
                    tmp[j * (w + 3) + i] = ((v + r) >> shift) as i16;
                }
            }
            let r2 = 64 - rnd;
            #[cfg(target_arch = "aarch64")]
            crate::neon::horizontal_pass_rows(
                tmp,
                1,
                w + 3,
                w,
                w,
                hmode,
                r2,
                dst,
                dy * dstride + dx,
                dstride,
            );
            #[cfg(not(target_arch = "aarch64"))]
            for j in 0..w {
                let t = j * (w + 3) + 1;
                let drow = (dy + j) * dstride + dx;
                for i in 0..w {
                    // ⚠️ 水平这一趟的系数**按 `hmode` 选**（1/4 位移那组系数只在
                    // `hmode == 1` 时才对）—— 写死成一组，平坦区就会整体偏亮/偏暗。
                    let o = t + i;
                    let (a, bb, c, d) = (
                        i32::from(tmp[o - 1]),
                        i32::from(tmp[o]),
                        i32::from(tmp[o + 1]),
                        i32::from(tmp[o + 2]),
                    );
                    let h = match hmode {
                        1 => -4 * a + 53 * bb + 18 * c - 3 * d,
                        2 => -1 * a + 9 * bb + 9 * c - 1 * d,
                        _ => -3 * a + 18 * bb + 53 * c - 4 * d,
                    };
                    dst[drow + i] = ((h + r2) >> 7).clamp(0, 255) as u8;
                }
            }
        } else {
            let r = 1 - rnd;
            #[cfg(target_arch = "aarch64")]
            crate::neon::single_vertical_rows(
                src,
                b as usize,
                w,
                w,
                vmode,
                r,
                dst,
                dy * dstride + dx,
                dstride,
                sstride,
            );
            #[cfg(not(target_arch = "aarch64"))]
            for j in 0..w {
                let drow = (dy + j) * dstride + dx;
                for i in 0..w {
                    let off = b + (j * sstride + i) as isize;
                    let v = mspel_filter(src, off, sstride as isize, vmode, r);
                    dst[drow + i] = v.clamp(0, 255) as u8;
                }
            }
        }
    } else {
        // 只有水平（含 hmode == 0 的整像素拷贝）。
        #[cfg(target_arch = "aarch64")]
        if hmode != 0 {
            crate::neon::single_horizontal_rows(
                src,
                b as usize,
                w,
                w,
                hmode,
                rnd,
                dst,
                dy * dstride + dx,
                dstride,
                sstride,
            );
            return;
        }
        for j in 0..w {
            let drow = (dy + j) * dstride + dx;
            for i in 0..w {
                let off = b + (j * sstride + i) as isize;
                let v = mspel_filter(src, off, 1, hmode, rnd);
                dst[drow + i] = v.clamp(0, 255) as u8;
            }
        }
    }
}

/// 半像素（hpel）插值：`dxy` 的位 0 = 水平、位 1 = 竖直。
#[allow(clippy::too_many_arguments)]
fn hpel_mc(
    dst: &mut [u8],
    dstride: usize,
    dx: usize,
    dy: usize,
    w: usize,
    src: &[u8],
    base: usize,
    sstride: usize,
    dxy: usize,
    rnd: bool,
) {
    let hm = dxy & 1 != 0;
    let vm = dxy & 2 != 0;
    // ⚠️ **反的**：上游是 `if (!v->rnd) put_pixels_tab`（**带**取整）`else put_no_rnd_pixels_tab` ——
    // 也就是 `rnd == 0` 走 `rnd_avg`（`(a+b+1)>>1`）、`rnd == 1` 走截断。写反了就是
    // 「一半的帧整体偏 1」，而且只在半像素（hpel）那条路上现形。
    // 取整常数**只算一次**：`rnd` 是整帧不变量，原来把它写进闭包里，
    // 等于每个像素再分一次支。
    let r2 = if rnd { 0 } else { 1 };
    let r4 = if rnd { 1 } else { 2 };
    let avg2 = |a: i32, b: i32| (a + b + r2) >> 1;
    #[cfg_attr(target_arch = "aarch64", allow(unused_variables))]
    let avg4 = |a: i32, b: i32, c: i32, d: i32| (a + b + c + d + r4) >> 2;
    // `(hm, vm)` 是**循环不变量**，四条路各自一个紧循环 —— 写在最内层等于每个像素
    // 再分一次支；顺手把目的行的起点也算到行首（省掉每像素一次乘法）。
    match (hm, vm) {
        (false, false) => {
            for j in 0..w {
                let s = base + j * sstride;
                let d = (dy + j) * dstride + dx;
                for (a, b) in dst[d..d + w].iter_mut().zip(src[s..s + w].iter()) {
                    *a = *b;
                }
            }
        }
        (true, false) => {
            for j in 0..w {
                let s = base + j * sstride;
                let d = (dy + j) * dstride + dx;
                #[cfg(target_arch = "aarch64")]
                crate::neon::hpel_avg2_row(src, s, dst, d, w, !rnd);
                #[cfg(not(target_arch = "aarch64"))]
                for i in 0..w {
                    dst[d + i] = avg2(src[s + i] as i32, src[s + i + 1] as i32) as u8;
                }
            }
        }
        (false, true) => {
            for j in 0..w {
                let s = base + j * sstride;
                let d = (dy + j) * dstride + dx;
                // 竖直方向的邻居跨行 —— 行拷到本地再走同一套横向内核最省事；
                // 但逐像素标量保留（这条在采样里占比小）。
                for i in 0..w {
                    dst[d + i] = avg2(src[s + i] as i32, src[s + i + sstride] as i32) as u8;
                }
            }
        }
        (true, true) => {
            for j in 0..w {
                let s = base + j * sstride;
                let d = (dy + j) * dstride + dx;
                #[cfg(target_arch = "aarch64")]
                crate::neon::hpel_avg4_row_stride(src, s, dst, d, w, r4 as u32, sstride);
                #[cfg(not(target_arch = "aarch64"))]
                for i in 0..w {
                    dst[d + i] = avg4(
                        src[s + i] as i32,
                        src[s + i + 1] as i32,
                        src[s + i + sstride] as i32,
                        src[s + i + sstride + 1] as i32,
                    ) as u8;
                }
            }
        }
    }
}


#[allow(clippy::too_many_arguments)]
fn interp_luma16(
    dst: &mut [u8],
    dstride: usize,
    dx: usize,
    dy: usize,
    src: &[u8],
    base: usize,
    sstride: usize,
    qspel: bool,
    mx: u32,
    my: u32,
    dxy_hpel: usize,
    rnd: i32,
    rnd_bit: bool,
) {
    if qspel {
        let mut tmp = [0i16; (16 + 3) * 16];
        mspel_mc::<16>(
            dst, dstride, dx, dy, src, base, sstride, mx & 3, my & 3, rnd, &mut tmp,
        );
    } else {
        hpel_mc(
            dst, dstride, dx, dy, 16, src, base, sstride, dxy_hpel, rnd_bit,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn interp_luma8(
    dst: &mut [u8],
    dstride: usize,
    dx: usize,
    dy: usize,
    src: &[u8],
    base: usize,
    sstride: usize,
    qspel: bool,
    mx: u32,
    my: u32,
    dxy_hpel: usize,
    rnd: i32,
    rnd_bit: bool,
) {
    if qspel {
        let mut tmp = [0i16; (8 + 3) * 8];
        mspel_mc::<8>(
            dst, dstride, dx, dy, src, base, sstride, mx & 3, my & 3, rnd, &mut tmp,
        );
    } else {
        hpel_mc(
            dst, dstride, dx, dy, 8, src, base, sstride, dxy_hpel, rnd_bit,
        );
    }
}

/// 色度插值：`rnd=0` 走 h264（`+32`），`rnd=1` 走 VC-1 的 no-rnd（`+28`）。
#[allow(clippy::too_many_arguments)]
fn chroma_mc(
    dst: &mut [u8],
    dstride: usize,
    dx: usize,
    dy: usize,
    src: &[u8],
    base: usize,
    bstride: usize,
    x: i32,
    y: i32,
    rnd: bool,
) {
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let d = x * y;
    let bias = if rnd { 32 - 4 } else { 32 };
    #[cfg(target_arch = "aarch64")]
    {
        crate::neon::chroma_mc8_strided(dst, dstride, dx, dy, src, base, bstride, a, b, c, d, bias as u32);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for j in 0..8usize {
        for i in 0..8usize {
            let o = base + j * bstride + i;
            let s = a * src[o] as i32
                + b * src[o + 1] as i32
                + c * src[o + bstride] as i32
                + d * src[o + bstride + 1] as i32;
            dst[(dy + j) * dstride + dx + i] = ((s + bias) >> 6) as u8;
        }
    }
}

/// `median4()`（`mathops.h`）：四个数的中值（取中间两个的平均）。
fn median4(a: i32, b: i32, c: i32, d: i32) -> i32 {
    if a < b {
        if c < d {
            (b.min(d) + a.max(c)) / 2
        } else {
            (b.min(c) + a.max(d)) / 2
        }
    } else if c < d {
        (a.min(d) + b.max(c)) / 2
    } else {
        (a.min(c) + b.max(d)) / 2
    }
}

/// `get_chroma_mv()` 里那张「两个有效块」的配对表。
static CHROMA_INDEX2: [u8; 16] = [
    0, 0, 0, 0x01, 0, 0x02, 0x12, 0, 0, 0x03, 0x13, 0, 0x23, 0, 0, 0,
];

impl Ctx<'_, '_> {
    /// 亮度补偿：把缓冲里那 `k × k` 个参考像素按 `luts` 映射一遍。
    ///
    /// 逐行交替用两张表（`[0]` / `[1]`）—— 上游对**隔行**的两场各有一张表，
    /// 渐进式下退化成「按行的奇偶交替」，但交替这件事本身是语义的一部分，不能省。
    ///
    /// `dir` 选哪一组表：0 = 前向参考（`last_*`），1 = 后向参考（`next_*`）。
    fn apply_ic(&self, dir: usize, plane: usize, buf: &mut [u8], k: usize, row_parity: i32, bstride: usize) {
        let (lut0, lut1) = match (dir, plane == 0) {
            (0, true) => (&self.luts.last_y[0], &self.luts.last_y[1]),
            (0, false) => (&self.luts.last_uv[0], &self.luts.last_uv[1]),
            (_, true) => (&self.luts.next_y[0], &self.luts.next_y[1]),
            (_, false) => (&self.luts.next_uv[0], &self.luts.next_uv[1]),
        };
        for j in 0..k {
            // 行 `j` 对应源行 `row_parity + j`（`row_parity = src_y - pad`）。
            let lut: &[u8; 256] = if (row_parity + j as i32) & 1 == 0 {
                lut0
            } else {
                lut1
            };
            for i in 0..k {
                // ⚠️ 与 `load_ref` **同一套下标**（缓冲的 (0,0) = 参考帧的 (src_x-pad, src_y-pad)）。
                let o = j * bstride + i;
                buf[o] = lut[buf[o] as usize];
            }
        }
    }

    /// 从参考帧取一块到本地缓冲（越界处边缘复制）。`dir` = 0 前向、1 后向。
    ///
    /// ⚠️ 缓冲的 **(0,0)** 对应参考帧的 `(src_x - pad, src_y - pad)`，而插值基准在
    /// `(pad, pad)` —— 与上游 `emulated_edge_mc` + `srcY += mspel*(1+linesize)` 同一套布局。
    /// 把源块放到 `(pad, pad)` 会让四分之一像素（`pad = 1`）整体错开一个像素：
    /// **平坦区看不出来，边缘才差 1** —— 最难查的那种。
    fn load_ref(
        &self,
        dir: usize,
        plane: usize,
        src_x: i32,
        src_y: i32,
        k: usize,
        pad: usize,
        bstride: usize,
        buf: &mut [u8],
    ) {
        let data = self.ref_plane(dir, plane);
        let stride = self.plane_stride(plane);
        let (w, h) = if plane == 0 {
            (self.mb_width * 16, self.mb_height * 16)
        } else {
            (self.mb_width * 8, self.mb_height * 8)
        };
        let (x0, y0) = (src_x - pad as i32, src_y - pad as i32);
        // **快路**：整块都在画面内（绝大多数宏块都在）—— 逐行拷，省掉每像素两次 `clamp`
        // 与一次边界检查。这是解码里调用次数最多的函数之一。
        // ⚠️ `k` 是运行时值（17/19 亮度 16×16、9/11 亮度 8×8/色度 8×8）—— 直接
        // `copy_from_slice` 是 `memmove` 调用；所以按常量 k 分支到 `copy_row_k`。
        if x0 >= 0 && y0 >= 0 && x0 + k as i32 <= w as i32 && y0 + k as i32 <= h as i32 {
            let (x0, y0) = (x0 as usize, y0 as usize);
            macro_rules! rows {
                ($n:literal) => {{
                    for j in 0..$n {
                        copy_row_k::<$n>(
                            buf,
                            j * bstride,
                            data,
                            (y0 + j) * stride + x0,
                        );
                    }
                    return;
                }};
            }
            match k {
                17 => rows!(17),
                19 => rows!(19),
                9 => rows!(9),
                11 => rows!(11),
                _ => {}
            }
            for j in 0..k {
                for i in 0..k {
                    buf[j * bstride + i] = data[(y0 + j) * stride + x0 + i];
                }
            }
            return;
        }
        // 慢路：越界处边缘复制。
        for j in 0..k {
            let sy = (y0 + j as i32).clamp(0, h as i32 - 1) as usize;
            for i in 0..k {
                let sx = (x0 + i as i32).clamp(0, w as i32 - 1) as usize;
                buf[j * bstride + i] = data[sy * stride + sx];
            }
        }
    }

    /// **整像素 MV**（任意方向）且无亮度补偿时的亮度快路：预测就是参考块本身，
    /// 直接按行从参考帧拷进当前帧，**不经过本地缓冲**。
    ///
    /// ## 为什么值得单开一条
    ///
    /// 通用路径是「`load_ref` 拷进 `buf`（`k = 17 + 2·mspel`，四分之一像素时 19×19）
    /// → 插值核再从 `buf` 拷出 16×16」。而 MV 落在整像素上时，那两趟拷贝搬的是
    /// **同一份字节**：插值核在 `hmode == vmode == 0` 时就是 `s(0)`，即原样复制。
    ///
    /// 已有的一条快路只管 `mv == (0, 0)`；这里把它推广到**任意整像素 MV**。
    ///
    /// ⚠️ **别把归因当收益**：`load_ref` 连同它里面的 `memmove` 一共占解码 10.4%，
    /// 但那 10.4% 里还包含**色度**（每个宏块两次 9×9）和**非整像素**的亮度块 ——
    /// 那些这一刀都吃不掉。本改动端到端实测 **−1.2%**（720p 全片、三轮交替：
    /// 4.21 → 4.16 ms/帧，三次都更低、分布不重叠）。
    ///
    /// ## 边界
    ///
    /// 只处理「16×16 源块整块在画面内」的情况。越界时 `load_ref` 要做边缘复制，
    /// 那条路**必须照旧走** —— 在这里重写一遍就等于把「只在边界上才走、因而最难验」
    /// 的那条路径复制成两份。
    ///
    /// 返回 `true` 表示亮度已经写完，调用方跳过亮度的通用路径。
    fn try_integer_luma(
        &mut self,
        dir: usize,
        dx: usize,
        dy: usize,
        mx: i32,
        my: i32,
        avg: bool,
    ) -> bool {
        // MV 一律是**四分之一像素单位**（两种 mspel 模式都是），所以「整像素」= 能被 4 整除。
        if mx & 3 != 0 || my & 3 != 0 {
            return false;
        }
        // 亮度补偿会改预测值 —— 那是 `apply_ic` 的活，不能省。
        if if dir == 0 { self.use_ic } else { self.use_ic_next } {
            return false;
        }
        let (ix, iy) = ((mx >> 2) as isize, (my >> 2) as isize);
        let (w, h) = (
            (self.mb_width * 16) as isize,
            (self.mb_height * 16) as isize,
        );
        let (sx, sy) = (dx as isize + ix, dy as isize + iy);
        if sx < 0 || sy < 0 || sx + 16 > w || sy + 16 > h {
            return false;
        }
        let (sx, sy) = (sx as usize, sy as usize);
        let stride = self.plane_stride(0);
        let (src, dst) = if dir == 0 {
            (&self.ref_planes.y, &mut self.planes.y)
        } else {
            (&self.next_planes.y, &mut self.planes.y)
        };
        #[cfg(target_arch = "aarch64")]
        {
            if avg {
                crate::neon::avg_block_rows(dst, stride, dx, dy, src, stride, sx, sy, 16, 16);
            } else {
                crate::neon::copy_block_rows(dst, stride, dx, dy, src, stride, sx, sy, 16, 16);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for j in 0..16 {
            let d = (dy + j) * stride + dx;
            let s = (sy + j) * stride + sx;
            if avg {
                for i in 0..16 {
                    dst[d + i] = ((dst[d + i] as u32 + src[s + i] as u32 + 1) >> 1) as u8;
                }
            } else {
                copy_row_k::<16>(dst, d, src, s);
            }
        }
        true
    }

    /// `ff_vc1_mc_1mv()`（渐进式）：P 帧的**前向**运动补偿。
    pub(crate) fn mc_1mv(&mut self, mbx: usize, mby: usize) {
        self.mc_1mv_dir(mbx, mby, 0, false);
    }

    /// `ff_vc1_mc_1mv(v, dir)` / `ff_vc1_interp_mc(v)` 合一（渐进式）。
    ///
    /// - `dir`：0 = 前向参考（`ref_planes`），1 = 后向参考（`next_planes`）。
    /// - `avg`：`false` = 直接把预测写进当前帧（`ff_vc1_mc_1mv`）；
    ///   `true` = 把预测与**已经写在帧里**的那一份取平均（`ff_vc1_interp_mc`）。
    ///
    /// 两者除了源帧不同，还有两处**必须照抄**的差异：
    /// 1. `fastuvmc` 的修正方向**相反**（上游 `interp_mc` 与 `mc_1mv` 写的就是反的）；
    /// 2. `interp_mc` 的亮度补偿用 `next_luty`（后向参考那一套表）。
    pub(crate) fn mc_1mv_dir(&mut self, mbx: usize, mby: usize, dir: usize, avg: bool) {
        if !self.has_dir(dir) {
            return;
        }
        let (mx, my) = if dir == 0 {
            self.mv_of(mbx, mby, 0)
        } else {
            let m = self.grids.mv_bwd[self.blk(mbx, mby, 0)];
            (m[0] as i32, m[1] as i32)
        };
        let use_ic = if dir == 0 { self.use_ic } else { self.use_ic_next };
        let mb_pos = self.mbidx(mbx, mby);
        // ⚠️ **P 帧在这里把自己的 MV 抄进 `motion_val[1]`**（上游 `ff_vc1_mc_1mv`
        // 里 `if (s->pict_type == P)` 那一段，四个块都写）。B 帧的 direct 模式
        // 读的就是后向参考帧的这一面 —— 不写的话 direct 预测恒等于「MV 全 0」，
        // 症状是 B 帧**大片**偏，但位游标完全正常。
        if dir == 0 && self.hdr.pict_type == crate::header::PictType::P {
            for i in 0..4usize {
                let bi = self.blk(mbx, mby, i);
                self.grids.mv_bwd[bi] = [mx as i16, my as i16];
            }
        }
        let mut uvmx = (mx + ((mx & 3) == 3) as i32) >> 1;
        let mut uvmy = (my + ((my & 3) == 3) as i32) >> 1;
        // `luma_mv` 只由**前向**那一次写（上游 `interp_mc` 不碰它）。
        if dir == 0 {
            self.grids.luma_mv[mb_pos] = [uvmx as i16, uvmy as i16];
        }

        let stride = self.plane_stride(0);
        let cstride = self.plane_stride(1);
        let (dx, dy) = (mbx * 16, mby * 16);
        let (cdx, cdy) = (dx / 2, dy / 2);

        // ---- 快路：整像素且无亮度补偿 ⇒ 输出就是参考块（或与已有像素平均） ----
        if mx == 0 && my == 0 && !use_ic {
            {
                let (src, dst) = if dir == 0 {
                    (&self.ref_planes.y, &mut self.planes.y)
                } else {
                    (&self.next_planes.y, &mut self.planes.y)
                };
                #[cfg(target_arch = "aarch64")]
                {
                    if avg {
                        crate::neon::avg_block_rows(dst, stride, dx, dy, src, stride, dx, dy, 16, 16);
                    } else {
                        crate::neon::copy_block_rows(dst, stride, dx, dy, src, stride, dx, dy, 16, 16);
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for j in 0..16 {
                    let o = (dy + j) * stride + dx;
                    if avg {
                        for i in 0..16 {
                            dst[o + i] = ((dst[o + i] as u32 + src[o + i] as u32 + 1) >> 1) as u8;
                        }
                    } else {
                        copy_row_k::<16>(dst, o, src, o);
                    }
                }
            }
            for plane in [1usize, 2] {
                let (src, dst) = match (dir, plane) {
                    (0, 1) => (&self.ref_planes.u, &mut self.planes.u),
                    (0, _) => (&self.ref_planes.v, &mut self.planes.v),
                    (_, 1) => (&self.next_planes.u, &mut self.planes.u),
                    (_, _) => (&self.next_planes.v, &mut self.planes.v),
                };
                #[cfg(target_arch = "aarch64")]
                {
                    if avg {
                        crate::neon::avg_block_rows(dst, cstride, cdx, cdy, src, cstride, cdx, cdy, 8, 8);
                    } else {
                        crate::neon::copy_block_rows(dst, cstride, cdx, cdy, src, cstride, cdx, cdy, 8, 8);
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for j in 0..8 {
                    let o = (cdy + j) * cstride + cdx;
                    if avg {
                        for i in 0..8 {
                            dst[o + i] = ((dst[o + i] as u32 + src[o + i] as u32 + 1) >> 1) as u8;
                        }
                    } else {
                        copy_row_k::<8>(dst, o, src, o);
                    }
                }
            }
            return;
        }
        if self.seq.fastuvmc {
            if avg {
                // `interp_mc` 的写法（与 `mc_1mv` 反号 —— 上游就是这样）。
                uvmx += if uvmx < 0 { -(uvmx & 1) } else { uvmx & 1 };
                uvmy += if uvmy < 0 { -(uvmy & 1) } else { uvmy & 1 };
            } else {
                uvmx += if uvmx < 0 { uvmx & 1 } else { -(uvmx & 1) };
                uvmy += if uvmy < 0 { uvmy & 1 } else { -(uvmy & 1) };
            }
        }
        let mspel = self.mspel() as usize;
        let mut src_x = mbx as i32 * 16 + (mx >> 2);
        let mut src_y = mby as i32 * 16 + (my >> 2);
        let mut uvsrc_x = mbx as i32 * 8 + (uvmx >> 2);
        let mut uvsrc_y = mby as i32 * 8 + (uvmy >> 2);
        // Simple/Main profile 的裁剪范围（Advanced 才是另一套）。
        src_x = src_x.clamp(-16, (self.mb_width * 16) as i32);
        src_y = src_y.clamp(-16, (self.mb_height * 16) as i32);
        uvsrc_x = uvsrc_x.clamp(-8, (self.mb_width * 8) as i32);
        uvsrc_y = uvsrc_y.clamp(-8, (self.mb_height * 8) as i32);

        let rnd = self.hdr.rnd as i32;
        let rnd_bit = self.hdr.rnd;
        // ---- 快路 2：整像素 MV（非零方向）⇒ 亮度同样不经本地缓冲 ----
        //
        // 上面那条只管 `mv == (0, 0)`；这里把同一个理由推广到任意整像素 MV。
        // 色度不走这条（它的 MV 是 `(mx + (mx&3==3)) >> 1`，整像素亮度照样可能出半像素色度）。
        if !self.try_integer_luma(dir, dx, dy, mx, my, avg) {
            let k = 17 + 2 * mspel;
            let x0 = src_x - mspel as i32;
            let y0 = src_y - mspel as i32;
            let pw = (self.mb_width * 16) as i32;
            let ph = (self.mb_height * 16) as i32;
            let direct = !use_ic && x0 >= 0 && y0 >= 0 && x0 + k as i32 <= pw && y0 + k as i32 <= ph;
            let qspel = mspel != 0;
            let dxy_hpel = ((my & 2) | ((mx & 2) >> 1)) as usize;
            let (hx, hy) = ((mx & 3) as u32, (my & 3) as u32);
            if avg {
                // 先算到临时块里，再与帧里已有的那一份平均（上游 `op_avg`：
                // `(a + b + 1) >> 1`，`b` 是**已经夹到 0..255** 的插值结果）。
                let mut tmp = [0u8; 16 * 16];
                if direct {
                    let src = if dir == 0 {
                        &self.ref_planes.y
                    } else {
                        &self.next_planes.y
                    };
                    let base = src_y as usize * stride + src_x as usize;
                    interp_luma16(
                        &mut tmp, 16, 0, 0, src, base, stride, qspel, hx, hy, dxy_hpel, rnd,
                        rnd_bit,
                    );
                } else {
                    let mut buf = [0u8; BUF * BUF];
                    self.load_ref(dir, 0, src_x, src_y, k, mspel, BUF_STRIDE, &mut buf);
                    if use_ic {
                        self.apply_ic(dir, 0, &mut buf, k, src_y - mspel as i32, BUF_STRIDE);
                    }
                    let base = mspel * BUF_STRIDE + mspel;
                    interp_luma16(
                        &mut tmp,
                        16,
                        0,
                        0,
                        &buf,
                        base,
                        BUF_STRIDE,
                        qspel,
                        hx,
                        hy,
                        dxy_hpel,
                        rnd,
                        rnd_bit,
                    );
                }
                let dst = self.plane_mut(0);
                #[cfg(target_arch = "aarch64")]
                crate::neon::avg_block_rows(dst, stride, dx, dy, &tmp, 16, 0, 0, 16, 16);
                #[cfg(not(target_arch = "aarch64"))]
                for j in 0..16 {
                    for i in 0..16 {
                        let o = (dy + j) * stride + dx + i;
                        dst[o] = ((dst[o] as u32 + tmp[j * 16 + i] as u32 + 1) >> 1) as u8;
                    }
                }
            } else if direct {
                let (src, dst) = if dir == 0 {
                    (&self.ref_planes.y, &mut self.planes.y)
                } else {
                    (&self.next_planes.y, &mut self.planes.y)
                };
                let base = src_y as usize * stride + src_x as usize;
                interp_luma16(
                    dst, stride, dx, dy, src, base, stride, qspel, hx, hy, dxy_hpel, rnd,
                    rnd_bit,
                );
            } else {
                let mut buf = [0u8; BUF * BUF];
                self.load_ref(dir, 0, src_x, src_y, k, mspel, BUF_STRIDE, &mut buf);
                if use_ic {
                    self.apply_ic(dir, 0, &mut buf, k, src_y - mspel as i32, BUF_STRIDE);
                }
                let base = mspel * BUF_STRIDE + mspel;
                let dst = self.plane_mut(0);
                interp_luma16(
                    dst,
                    stride,
                    dx,
                    dy,
                    &buf,
                    base,
                    BUF_STRIDE,
                    qspel,
                    hx,
                    hy,
                    dxy_hpel,
                    rnd,
                    rnd_bit,
                );
            }
        }

        // 色度：永远是「四分之一像素双线性」。
        let cdx_q = uvmx & 3;
        let cdy_q = uvmy & 3;
        if cdx_q == 0 && cdy_q == 0 && !use_ic && uvsrc_x >= 0 && uvsrc_y >= 0 {
            let (ux, uy) = (uvsrc_x as usize, uvsrc_y as usize);
            let (cw, ch) = (self.mb_width * 8, self.mb_height * 8);
            if ux + 8 <= cw && uy + 8 <= ch {
                for plane in [1usize, 2] {
                    let (src, dst) = match (dir, plane) {
                        (0, 1) => (&self.ref_planes.u, &mut self.planes.u),
                        (0, _) => (&self.ref_planes.v, &mut self.planes.v),
                        (_, 1) => (&self.next_planes.u, &mut self.planes.u),
                        (_, _) => (&self.next_planes.v, &mut self.planes.v),
                    };
                    #[cfg(target_arch = "aarch64")]
                    {
                        if avg {
                            crate::neon::avg_block_rows(dst, cstride, cdx, cdy, src, cstride, ux, uy, 8, 8);
                        } else {
                            crate::neon::copy_block_rows(dst, cstride, cdx, cdy, src, cstride, ux, uy, 8, 8);
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    for j in 0..8 {
                        let d = (cdy + j) * cstride + cdx;
                        let s = (uy + j) * cstride + ux;
                        if avg {
                            for i in 0..8 {
                                dst[d + i] =
                                    ((dst[d + i] as u32 + src[s + i] as u32 + 1) >> 1) as u8;
                            }
                        } else {
                            copy_row_k::<8>(dst, d, src, s);
                        }
                    }
                }
                return;
            }
        }
        if !use_ic && uvsrc_x >= 0 && uvsrc_y >= 0 {
            let (ux, uy) = (uvsrc_x as usize, uvsrc_y as usize);
            let (cw, ch) = (self.mb_width * 8, self.mb_height * 8);
            if ux + 9 <= cw && uy + 9 <= ch {
                let base = uy * cstride + ux;
                for plane in [1usize, 2] {
                    if avg {
                        let mut tmp = [0u8; 8 * 8];
                        {
                            let src = match (dir, plane) {
                                (0, 1) => &self.ref_planes.u,
                                (0, _) => &self.ref_planes.v,
                                (_, 1) => &self.next_planes.u,
                                (_, _) => &self.next_planes.v,
                            };
                            chroma_mc(
                                &mut tmp,
                                8,
                                0,
                                0,
                                src,
                                base,
                                cstride,
                                cdx_q << 1,
                                cdy_q << 1,
                                rnd_bit,
                            );
                        }
                        let dst = self.plane_mut(plane);
                        #[cfg(target_arch = "aarch64")]
                        crate::neon::avg_block_rows(dst, cstride, cdx, cdy, &tmp, 8, 0, 0, 8, 8);
                        #[cfg(not(target_arch = "aarch64"))]
                        for j in 0..8 {
                            for i in 0..8 {
                                let o = (cdy + j) * cstride + cdx + i;
                                dst[o] =
                                    ((dst[o] as u32 + tmp[j * 8 + i] as u32 + 1) >> 1) as u8;
                            }
                        }
                    } else {
                        let (src, dst) = match (dir, plane) {
                            (0, 1) => (&self.ref_planes.u, &mut self.planes.u),
                            (0, _) => (&self.ref_planes.v, &mut self.planes.v),
                            (_, 1) => (&self.next_planes.u, &mut self.planes.u),
                            (_, _) => (&self.next_planes.v, &mut self.planes.v),
                        };
                        chroma_mc(
                            dst,
                            cstride,
                            cdx,
                            cdy,
                            src,
                            base,
                            cstride,
                            cdx_q << 1,
                            cdy_q << 1,
                            rnd_bit,
                        );
                    }
                }
                return;
            }
        }
        let mut bufu = [0u8; CHROMA_BUF];
        let mut bufv = [0u8; CHROMA_BUF];
        self.load_ref(dir, 1, uvsrc_x, uvsrc_y, 9, 0, CHROMA_BUF_STRIDE, &mut bufu);
        self.load_ref(dir, 2, uvsrc_x, uvsrc_y, 9, 0, CHROMA_BUF_STRIDE, &mut bufv);
        if use_ic {
            self.apply_ic(dir, 1, &mut bufu, 9, uvsrc_y, CHROMA_BUF_STRIDE);
            self.apply_ic(dir, 2, &mut bufv, 9, uvsrc_y, CHROMA_BUF_STRIDE);
        }
        for (plane, b) in [(1usize, &bufu), (2usize, &bufv)] {
            if avg {
                let mut tmp = [0u8; 8 * 8];
                chroma_mc(&mut tmp, 8, 0, 0, b, 0, CHROMA_BUF_STRIDE, cdx_q << 1, cdy_q << 1, rnd_bit);
                let dst = self.plane_mut(plane);
                #[cfg(target_arch = "aarch64")]
                crate::neon::avg_block_rows(dst, cstride, cdx, cdy, &tmp, 8, 0, 0, 8, 8);
                #[cfg(not(target_arch = "aarch64"))]
                for j in 0..8 {
                    for i in 0..8 {
                        let o = (cdy + j) * cstride + cdx + i;
                        dst[o] = ((dst[o] as u32 + tmp[j * 8 + i] as u32 + 1) >> 1) as u8;
                    }
                }
            } else {
                let dst = self.plane_mut(plane);
                chroma_mc(dst, cstride, cdx, cdy, b, 0, CHROMA_BUF_STRIDE, cdx_q << 1, cdy_q << 1, rnd_bit);
            }
        }
    }

    /// `ff_vc1_mc_4mv_luma()`（渐进式）。
    pub(crate) fn mc_4mv_luma(&mut self, mbx: usize, mby: usize, n: usize) {
        if !self.has_ref {
            return;
        }
        let (mx, my) = self.mv_of(mbx, mby, n);
        let mspel = self.mspel() as usize;
        let (bx, by) = (
            mbx * 16 + (n & 1) * 8,
            mby * 16 + (n & 2) * 4,
        );
        // 快路：整像素且无亮度补偿 ⇒ 直接把参考块拷过来（与 `mc_1mv` 同一个理由）。
        // 与 `try_integer_luma` 一样推广到任意整像素 MV（不只在 (0,0)）。
        if mx & 3 == 0 && my & 3 == 0 && !self.use_ic {
            let (w, h) = (
                (self.mb_width * 16) as isize,
                (self.mb_height * 16) as isize,
            );
            let (sx, sy) = (bx as isize + (mx >> 2) as isize, by as isize + (my >> 2) as isize);
            if sx >= 0 && sy >= 0 && sx + 8 <= w && sy + 8 <= h {
                let (sx, sy) = (sx as usize, sy as usize);
                let ys = self.plane_stride(0);
                let (src, dst) = (&self.ref_planes.y, &mut self.planes.y);
                #[cfg(target_arch = "aarch64")]
                crate::neon::copy_block_rows(dst, ys, bx, by, src, ys, sx, sy, 8, 8);
                #[cfg(not(target_arch = "aarch64"))]
                for j in 0..8 {
                    let d = (by + j) * ys + bx;
                    let s = (sy + j) * ys + sx;
                    copy_row_k::<8>(dst, d, src, s);
                }
                return;
            }
        }
        let mut src_x = bx as i32 + (mx >> 2);
        let mut src_y = by as i32 + (my >> 2);
        src_x = src_x.clamp(-16, (self.mb_width * 16) as i32);
        src_y = src_y.clamp(-16, (self.mb_height * 16) as i32);
        let k = 9 + 2 * mspel;
        let stride = self.plane_stride(0);
        let dx = mbx * 16 + (n & 1) * 8;
        let dy = mby * 16 + (n & 2) * 4;
        let rnd = self.hdr.rnd as i32;
        let rnd_bit = self.hdr.rnd;
        let x0 = src_x - mspel as i32;
        let y0 = src_y - mspel as i32;
        let pw = (self.mb_width * 16) as i32;
        let ph = (self.mb_height * 16) as i32;
        let direct = !self.use_ic && x0 >= 0 && y0 >= 0 && x0 + k as i32 <= pw && y0 + k as i32 <= ph;
        let qspel = mspel != 0;
        let dxy_hpel = ((my & 2) | ((mx & 2) >> 1)) as usize;
        let (hx, hy) = ((mx & 3) as u32, (my & 3) as u32);
        if direct {
            let base = src_y as usize * stride + src_x as usize;
            let (src, dst) = (&self.ref_planes.y, &mut self.planes.y);
            interp_luma8(
                dst, stride, dx, dy, src, base, stride, qspel, hx, hy, dxy_hpel, rnd, rnd_bit,
            );
        } else {
            let mut buf = [0u8; BUF * BUF];
            self.load_ref(0, 0, src_x, src_y, k, mspel, BUF_STRIDE, &mut buf);
            if self.use_ic {
                self.apply_ic(0, 0, &mut buf, k, src_y - mspel as i32, BUF_STRIDE);
            }
            let base = mspel * BUF_STRIDE + mspel;
            let dst = self.plane_mut(0);
            interp_luma8(
                dst,
                stride,
                dx,
                dy,
                &buf,
                base,
                BUF_STRIDE,
                qspel,
                hx,
                hy,
                dxy_hpel,
                rnd,
                rnd_bit,
            );
        }
    }

    /// `get_chroma_mv()`：由四个亮度块的 MV 推色度 MV（返回 `(mvx, mvy, 有效块数)`）。
    fn get_chroma_mv(&self, mbx: usize, mby: usize) -> (i32, i32, u32) {
        let b = [
            self.blk(mbx, mby, 0),
            self.blk(mbx, mby, 1),
            self.blk(mbx, mby, 2),
            self.blk(mbx, mby, 3),
        ];
        let mut idx = 0u32;
        for (k, &bi) in b.iter().enumerate() {
            // `!mb_type` = 「这个块不是帧内」= 有效。
            if self.grids.mb_type[bi] == 0 {
                idx |= 1 << k;
            }
        }
        let valid_count = idx.count_ones();
        let mv = |k: usize| {
            let m = self.grids.mv[b[k]];
            (m[0] as i32, m[1] as i32)
        };
        let (tx, ty) = match valid_count {
            4 => (
                median4(mv(0).0, mv(1).0, mv(2).0, mv(3).0),
                median4(mv(0).1, mv(1).1, mv(2).1, mv(3).1),
            ),
            3 => {
                let i = idx as usize;
                (
                    mid_pred(
                        mv((i > 0xd) as usize).0,
                        mv(1 + (i > 0xb) as usize).0,
                        mv(2 + (i > 0x7) as usize).0,
                    ),
                    mid_pred(
                        mv((i > 0xd) as usize).1,
                        mv(1 + (i > 0xb) as usize).1,
                        mv(2 + (i > 0x7) as usize).1,
                    ),
                )
            }
            2 => {
                let i = CHROMA_INDEX2[idx as usize] as usize;
                (
                    (mv(i >> 4).0 + mv(i & 0xf).0) / 2,
                    (mv(i >> 4).1 + mv(i & 0xf).1) / 2,
                )
            }
            _ => return (0, 0, 0),
        };
        (tx, ty, valid_count)
    }

    /// `ff_vc1_mc_4mv_chroma()`（渐进式）。
    pub(crate) fn mc_4mv_chroma(&mut self, mbx: usize, mby: usize) {
        if !self.has_ref {
            return;
        }
        let (tx, ty, valid_count) = self.get_chroma_mv(mbx, mby);
        let mb_pos = self.mbidx(mbx, mby);
        // ⚠️ 4MV 宏块的 `motion_val[1]` **只写第 0 块**，写的是**色度 MV**
        // （上游 `ff_vc1_mc_4mv_chroma`；四个亮度块那几格保持 0 —— 渐进式下
        // `mc_4mv_luma` 不碰这一面）。B 帧 direct 读的是第 0 块，所以这里写错
        // 就等于「4MV 宏块后面那个 B 帧的 direct 预测」全偏。
        {
            let b0 = self.blk(mbx, mby, 0);
            self.grids.mv_bwd[b0] = [tx as i16, ty as i16];
        }
        if valid_count == 0 {
            self.grids.luma_mv[mb_pos] = [0, 0];
            return;
        }
        let mut uvmx = (tx + ((tx & 3) == 3) as i32) >> 1;
        let mut uvmy = (ty + ((ty & 3) == 3) as i32) >> 1;
        self.grids.luma_mv[mb_pos] = [uvmx as i16, uvmy as i16];
        if self.seq.fastuvmc {
            uvmx += if uvmx < 0 { uvmx & 1 } else { -(uvmx & 1) };
            uvmy += if uvmy < 0 { uvmy & 1 } else { -(uvmy & 1) };
        }
        let mut uvsrc_x = mbx as i32 * 8 + (uvmx >> 2);
        let mut uvsrc_y = mby as i32 * 8 + (uvmy >> 2);
        uvsrc_x = uvsrc_x.clamp(-8, (self.mb_width * 8) as i32);
        uvsrc_y = uvsrc_y.clamp(-8, (self.mb_height * 8) as i32);
        let (cx, cy) = ((uvmx & 3) << 1, (uvmy & 3) << 1);
        let cstride = self.plane_stride(1);
        let (dx, dy) = (mbx * 8, mby * 8);
        if cx == 0 && cy == 0 && !self.use_ic && uvsrc_x >= 0 && uvsrc_y >= 0 {
            let (ux, uy) = (uvsrc_x as usize, uvsrc_y as usize);
            let (cw, ch) = (self.mb_width * 8, self.mb_height * 8);
            if ux + 8 <= cw && uy + 8 <= ch {
                {
                    let (src, dst) = (&self.ref_planes.u, &mut self.planes.u);
                    #[cfg(target_arch = "aarch64")]
                    crate::neon::copy_block_rows(dst, cstride, dx, dy, src, cstride, ux, uy, 8, 8);
                    #[cfg(not(target_arch = "aarch64"))]
                    for j in 0..8 {
                        copy_row_k::<8>(dst, (dy + j) * cstride + dx, src, (uy + j) * cstride + ux);
                    }
                }
                {
                    let (src, dst) = (&self.ref_planes.v, &mut self.planes.v);
                    #[cfg(target_arch = "aarch64")]
                    crate::neon::copy_block_rows(dst, cstride, dx, dy, src, cstride, ux, uy, 8, 8);
                    #[cfg(not(target_arch = "aarch64"))]
                    for j in 0..8 {
                        copy_row_k::<8>(dst, (dy + j) * cstride + dx, src, (uy + j) * cstride + ux);
                    }
                }
                return;
            }
        }
        if !self.use_ic && uvsrc_x >= 0 && uvsrc_y >= 0 {
            let (ux, uy) = (uvsrc_x as usize, uvsrc_y as usize);
            let (cw, ch) = (self.mb_width * 8, self.mb_height * 8);
            if ux + 9 <= cw && uy + 9 <= ch {
                let base = uy * cstride + ux;
                let rnd_bit = self.hdr.rnd;
                {
                    let (src, dst) = (&self.ref_planes.u, &mut self.planes.u);
                    chroma_mc(dst, cstride, dx, dy, src, base, cstride, cx, cy, rnd_bit);
                }
                {
                    let (src, dst) = (&self.ref_planes.v, &mut self.planes.v);
                    chroma_mc(dst, cstride, dx, dy, src, base, cstride, cx, cy, rnd_bit);
                }
                return;
            }
        }
        let mut bufu = [0u8; CHROMA_BUF];
        let mut bufv = [0u8; CHROMA_BUF];
        self.load_ref(0, 1, uvsrc_x, uvsrc_y, 9, 0, CHROMA_BUF_STRIDE, &mut bufu);
        self.load_ref(0, 2, uvsrc_x, uvsrc_y, 9, 0, CHROMA_BUF_STRIDE, &mut bufv);
        if self.use_ic {
            self.apply_ic(0, 1, &mut bufu, 9, uvsrc_y, CHROMA_BUF_STRIDE);
            self.apply_ic(0, 2, &mut bufv, 9, uvsrc_y, CHROMA_BUF_STRIDE);
        }
        let rnd_bit = self.hdr.rnd;
        {
            let dst = self.plane_mut(1);
            chroma_mc(dst, cstride, dx, dy, &bufu, 0, CHROMA_BUF_STRIDE, cx, cy, rnd_bit);
        }
        let dst = self.plane_mut(2);
        chroma_mc(dst, cstride, dx, dy, &bufv, 0, CHROMA_BUF_STRIDE, cx, cy, rnd_bit);
    }
}
