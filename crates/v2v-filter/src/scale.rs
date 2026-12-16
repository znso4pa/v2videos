//! 缩放：**分离式**重采样（先水平、再垂直），像素中心对齐，缩小时核自动拉伸。
//!
//! ## 为什么分离式
//!
//! 二维直接卷积是 O(n²·dw·dh) 次乘加；分离成两遍是 O(n·dw·sh + n·dw·dh)，
//! 在「缩一半」这种 sh ≈ dh 的情形下差一倍。更重要的是**中间结果不落 u8** ——
//! 水平那一遍的结果存成 1/256 单位的 `u16`，垂直那遍才右移回 8 位。
//! 落 u8 会每遍各舍入一次，恒定色块上也能抖出 ±1 LSB。
//!
//! ## 坐标为什么用定点而不是浮点
//!
//! `(d + 0.5) * src / dst - 0.5` 用 f64 算，换个平台可能差 1 ulp；差在整数边界
//! （正好 0.5 的地方）就会翻成另一个抽头，输出差一整个像素 —— 那种差异看着像
//! 「算法不同」，其实是浮点。这里把式子整体乘 256，全程 `i64`：
//!
//! ```text
//! c(1/256 像素) = ((2d + 1) · src · 128) / dst − 128
//! ```
//!
//! 整数除法对负数要**向下取整**（`div_euclid`），不是向零取整 —— 缩小时 `d = 0`
//! 的采样位置会落在 `-0.25` 这种负数上，向零取整会让第一个像素少缩一点。
//!
//! ## 缩小时核必须拉伸（否则混叠）
//!
//! 放大的核半径是固定的（tent 1 像素、Catmull-Rom 2 像素）。缩小**不能**沿用：
//! 一个目标像素覆盖了多个源像素，只取固定 2 / 4 个抽头等于**点采样**，高频会
//! 折回低频（摩尔纹、锯齿）。正确做法是把核按 `src/dst` 拉伸，让它覆盖整个
//! 采样足迹，再归一化 —— 这也是 swscale 的做法。
//!
//! 实测（源 16→8、脉冲在 x=3）：ffmpeg 给出 `96 / 32`，正是拉伸到半径 2 的 tent
//! 核归一化后的 `0.375 / 0.125`。不拉伸的实现只会给 `128 / 0`（脉冲整个落进一个
//! 目标像素），对 `testsrc2` 的 2:1 缩小只有 **35.5 dB** —— 差距就是混叠。
//!
//! ## 两个核
//!
//! - [`Algo::Bilinear`]：tent 核（三角形）。快，边缘发糊。
//! - [`Algo::Bicubic`]：Catmull-Rom（`B = 0, C = 0.5`）。比 ffmpeg 的默认 bicubic
//!   （`B = 0, C = 0.6`）更锐一点，代价是振铃稍明显。

use v2v_kernel::error::{Error, Result};
use v2v_kernel::mc::Frame;

/// 重采样核。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algo {
    /// 双线性（tent 核）。快，边缘糊。
    Bilinear,
    /// 双三次，Catmull-Rom。锐，代价是振铃。
    Bicubic,
}

impl Algo {
    /// 命令行 / 报告里用的名字。
    pub fn name(self) -> &'static str {
        match self {
            Self::Bilinear => "bilinear",
            Self::Bicubic => "bicubic",
        }
    }

    /// 放大时核的半径（1/256 像素）。
    fn base_support(self) -> i64 {
        match self {
            Self::Bilinear => 256,
            Self::Bicubic => 512,
        }
    }
}

/// 把一帧 4:2:0 缩放到 `dw × dh`。
///
/// `dw` / `dh` 为 0、或源的平面长度与宽高对不上（不是 4:2:0）→ `Error::Bad`。
pub fn resize(src: &Frame, dw: u32, dh: u32, algo: Algo) -> Result<Frame> {
    let (sw, sh) = (src.width as usize, src.height as usize);
    if sw == 0 || sh == 0 {
        return Err(Error::Bad("源帧的宽或高是 0"));
    }
    if dw == 0 || dh == 0 {
        return Err(Error::Bad("目标宽或高是 0"));
    }
    // `>=`：解码器的平面在高度上按 16 对齐，尾部多出看不见的行（行距仍是 `sw`）。
    if src.y.len() < sw * sh {
        return Err(Error::Bad("亮度平面长度与宽高不符"));
    }
    let (cw, ch) = (chroma_len(sw), chroma_len(sh));
    if src.u.len() < cw * ch || src.v.len() < cw * ch {
        return Err(Error::Bad("色度平面长度与宽高不符（不是 4:2:0）"));
    }

    let (dw, dh) = (dw as usize, dh as usize);
    let (cdw, cdh) = (chroma_len(dw), chroma_len(dh));
    let (u, v) = scale_plane_pair(&src.u, &src.v, cw, ch, cdw, cdh, algo);
    Ok(Frame {
        width: dw as u32,
        height: dh as u32,
        y: scale_plane(&src.y, sw, sh, dw, dh, algo),
        u,
        v,
    })
}

/// 4:2:0 的平面边长：向上取整（`ceil(n/2)`）。
fn chroma_len(n: usize) -> usize {
    (n + 1) / 2
}

/// 一条轴上的抽头：每个目标位置的**起始索引**与**16 位定点权重**（每行和为 65536）。
struct Taps {
    first: Vec<isize>,
    /// 所有目标位置权重串成一条，`offsets[d]..offsets[d + 1]` 是第 d 个位置的抽头。
    weights: Vec<i32>,
    offsets: Vec<u32>,
    nonneg: bool,
}

impl Taps {
    /// `dst` 个目标位置在 `src` 长度上的抽头。
    fn new(dst: usize, src: usize, algo: Algo) -> Self {
        // 核半径：放大时是核本身的半径，缩小时按 src/dst 拉伸（抗混叠）。
        let scale = (src as i64 * 256 + dst as i64 / 2) / dst as i64; // src/dst，1/256
        let sup = algo.base_support().max(scale);

        let mut first = Vec::with_capacity(dst);
        let mut weights = Vec::new();
        let mut offsets = Vec::with_capacity(dst + 1);
        let mut row: Vec<i64> = Vec::new();
        let mut nonneg = algo == Algo::Bilinear;
        for d in 0..dst {
            let c = ((2 * d as i64 + 1) * src as i64) * 128 / dst as i64 - 128;
            // 抽头覆盖 [c − sup, c + sup]，两端都按 floor 取整（负数要向下）。
            let lo = (c - sup + 256).div_euclid(256);
            let hi = (c + sup).div_euclid(256);
            row.clear();
            row.extend((lo..=hi).map(|i| kernel(algo, (c - i * 256).abs(), sup)));
            normalize(&mut row);
            if nonneg && row.iter().any(|&x| x < 0) {
                nonneg = false;
            }
            first.push(lo as isize);
            offsets.push(weights.len() as u32);
            weights.extend(row.iter().map(|&x| x as i32));
        }
        offsets.push(weights.len() as u32);
        Self {
            first,
            weights,
            offsets,
            nonneg,
        }
    }
}

/// 归一化到 16 位定点、和恰为 65536。
///
/// 和必须**精确**是 65536：差一点的话恒定色块会被缩出 ±1 LSB 的波纹，而那种波纹
/// 看起来像「算法有噪声」，会把人往错的方向带。舍入残差补到权重最大那个抽头上。
fn normalize(w: &mut [i64]) {
    let sum: i64 = w.iter().sum();
    debug_assert!(sum > 0, "核权重全是 0：support 算错了");
    for x in w.iter_mut() {
        *x = (*x * 65536 + sum / 2) / sum;
    }
    let got: i64 = w.iter().sum();
    let mut max_at = 0;
    for (i, &v) in w.iter().enumerate() {
        if v > w[max_at] {
            max_at = i;
        }
    }
    w[max_at] += 65536 - got;
}

/// 核值（未归一化，单位 1/256 像素）。
///
/// `dist` 是到抽头的距离、`sup` 是半径，两者都是 1/256 像素 —— 所以 `dist/sup`
/// 就是核函数的自变量 `x`，与「拉伸」无关：拉伸体现在 `sup` 变大。
fn kernel(algo: Algo, dist: i64, sup: i64) -> i64 {
    if dist >= sup {
        return 0;
    }
    match algo {
        // tent：1 − |x|
        Algo::Bilinear => sup - dist,
        // Catmull-Rom：自变量是 `x = dist / (sup / 2)` —— 半径是 **2 像素**，
        // 不是 `dist / sup`。写成 `dist / sup` 等于把核压缩一半（实测掉到 33 dB）。
        //
        // 刻度用 **1/65536**，不能是 1/256：`u = dist·256/sup` 在放大时等于
        // `dist/2`，dist 为奇数时丢掉 0.5，核值就差一截。
        Algo::Bicubic => {
            let d = 65536i64; // x = 1.0
            let u = dist * 2 * d / sup;
            let u2 = u * u;
            let u3 = u2 * u;
            if u <= d {
                // 1.5x³ − 2.5x² + 1
                (3 * u3 - 5 * u2 * d + 2 * d * d * d) >> 33
            } else {
                // −0.5x³ + 2.5x² − 4x + 2
                (-u3 + 5 * u2 * d - 8 * u * d * d + 4 * d * d * d) >> 33
            }
        }
    }
}

/// 越界索引按边缘复制（clamp）。
fn at(i: isize, n: usize) -> usize {
    i.clamp(0, n as isize - 1) as usize
}

/// 单平面缩放。`csc` 里做 4:2:0 → 4:4:4 的色度上采样时也走这条（同一套坐标口径，
/// 免得「缩放」和「色度上采样」各有一套像素中心约定）。
pub(crate) fn scale_plane(
    src: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    algo: Algo,
) -> Vec<u8> {
    // 1:1 直接复制 —— 不是优化，是**判据**：缩放不动就该逐字节不变。
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    // 恰好 2× 放大的双线性：抽头恒为两组 1/4·3/4 相位（与 Taps::new 算出的权重
    // 逐位相同），展开成定系数并把中间结果压进 u32，省掉逐列抽头查找。
    if algo == Algo::Bilinear && dw == sw * 2 && dh == sh * 2 {
        return scale_plane_bilinear_2x(src, sw, sh);
    }
    let tx = Taps::new(dw, sw, algo);
    let ty = Taps::new(dh, sh, algo);
    scale_plane_tapped(src, sw, sh, dw, &tx, &ty)
}

/// 两个平面用**同一组**抽头各缩一遍：色度 U/V 尺寸相同，抽头表只算一次。
pub(crate) fn scale_plane_pair(
    a: &[u8],
    b: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    algo: Algo,
) -> (Vec<u8>, Vec<u8>) {
    if sw == dw && sh == dh {
        return (a.to_vec(), b.to_vec());
    }
    if algo == Algo::Bilinear && dw == sw * 2 && dh == sh * 2 {
        return (
            scale_plane_bilinear_2x(a, sw, sh),
            scale_plane_bilinear_2x(b, sw, sh),
        );
    }
    let tx = Taps::new(dw, sw, algo);
    let ty = Taps::new(dh, sh, algo);
    (
        scale_plane_tapped(a, sw, sh, dw, &tx, &ty),
        scale_plane_tapped(b, sw, sh, dw, &tx, &ty),
    )
}

fn scale_plane_tapped(
    src: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    tx: &Taps,
    ty: &Taps,
) -> Vec<u8> {
    let mid = h_conv(src, sw, sh, tx);
    v_conv(&mid, dw, sh, ty)
}

/// 恰好 2× 放大的双线性（两个方向都是）。与通用路径逐位等价：
/// `d = 2i` 的权重是 `(1/4, 3/4)`，`d = 2i+1` 是 `(3/4, 1/4)`。
///
/// 垂直方向用三行 `u16` 环形缓冲（上/中/下），不再落整幅中间平面。
fn scale_plane_bilinear_2x(src: &[u8], sw: usize, sh: usize) -> Vec<u8> {
    fn h_row(row: &[u8], dst: &mut [u16]) {
        let (pairs, _) = dst.as_chunks_mut::<2>();
        let prevs = std::iter::once(row[0]).chain(row[..row.len() - 1].iter().copied());
        let nexts = row[1..].iter().copied().chain(std::iter::once(row[row.len() - 1]));
        for ((pair, &cur), (prev, next)) in pairs
            .iter_mut()
            .zip(row.iter())
            .zip(prevs.zip(nexts))
        {
            pair[0] = u16::from(prev) * 64 + u16::from(cur) * 192;
            pair[1] = u16::from(cur) * 192 + u16::from(next) * 64;
        }
    }

    let dw = sw * 2;
    let dh = sh * 2;
    let mut r_up = vec![0u16; dw];
    let mut r_cur = vec![0u16; dw];
    let mut r_dn = vec![0u16; dw];
    h_row(&src[..sw], &mut r_up);
    h_row(&src[..sw], &mut r_cur);
    if sh > 1 {
        h_row(&src[sw..2 * sw], &mut r_dn);
    } else {
        r_dn.copy_from_slice(&r_cur);
    }
    let mut out = vec![0u8; dw * dh];
    for j in 0..sh {
        let (even_row, rest) = out[2 * j * dw..].split_at_mut(dw);
        let odd_row = &mut rest[..dw];
        for (((eo, oo), &up), (&cur, &down)) in even_row
            .iter_mut()
            .zip(odd_row.iter_mut())
            .zip(r_up.iter())
            .zip(r_cur.iter().zip(r_dn.iter()))
        {
            let su = 16384 * u32::from(up) + 49152 * u32::from(cur);
            let sd = 49152 * u32::from(cur) + 16384 * u32::from(down);
            *eo = ((su + (1 << 23)) >> 24) as u8;
            *oo = ((sd + (1 << 23)) >> 24) as u8;
        }
        if j + 1 < sh {
            std::mem::swap(&mut r_up, &mut r_cur);
            std::mem::swap(&mut r_cur, &mut r_dn);
            let next = (j + 2).min(sh - 1);
            h_row(&src[next * sw..(next + 1) * sw], &mut r_dn);
        }
    }
    out
}

/// 水平卷积 → 1/256 单位的中间平面。
fn h_conv(src: &[u8], sw: usize, sh: usize, t: &Taps) -> Vec<u16> {
    let dw = t.first.len();
    let mut out = vec![0u16; dw * sh];
    let len_at = |d: usize| (t.offsets[d + 1] - t.offsets[d]) as isize;
    // 把每行左右按边缘复制多垫几列：抽头索引就不用逐次 clamp，且每列的权重与
    // 像素都能按连续切片 zip（让内层点积可向量化）。
    let pad_l = t
        .first
        .iter()
        .map(|&f| (-f).max(0) as usize)
        .max()
        .unwrap_or(0);
    let pad_r = (0..dw)
        .map(|d| (t.first[d] + len_at(d) - sw as isize).max(0) as usize)
        .max()
        .unwrap_or(0);
    // 每列只算一次「补齐后的起点 + 权重切片」，源行循环里不再查 offsets。
    let cols: Vec<(usize, &[i32])> = (0..dw)
        .map(|d| {
            let lo = t.offsets[d] as usize;
            let hi = t.offsets[d + 1] as usize;
            ((t.first[d] + pad_l as isize) as usize, &t.weights[lo..hi])
        })
        .collect();
    let mut padded = vec![0u8; pad_l + sw + pad_r];
    for y in 0..sh {
        let row = &src[y * sw..y * sw + sw];
        padded[..pad_l].fill(row[0]);
        padded[pad_l..pad_l + sw].copy_from_slice(row);
        padded[pad_l + sw..].fill(row[sw - 1]);
        let dst = &mut out[y * dw..y * dw + dw];
        if t.nonneg {
            for (o, &(start, ws)) in dst.iter_mut().zip(cols.iter()) {
                // 双线性权重非负且和恰为 65536：255·65536 < 2²⁵，u32 就够。
                let mut sum = 0u32;
                for (&px, &wk) in padded[start..].iter().zip(ws) {
                    sum += u32::from(px) * wk as u32;
                }
                *o = ((sum + 128) >> 8) as u16;
            }
        } else {
            for (o, &(start, ws)) in dst.iter_mut().zip(cols.iter()) {
                let mut sum = 0i64;
                for (&px, &wk) in padded[start..].iter().zip(ws) {
                    sum += i64::from(px) * i64::from(wk);
                }
                // 权重 16 位 → 结果是 1/65536 像素；右移 8 得中间平面的 1/256 单位。
                // 负权重会让中间值越界（振铃），必须 clamp。
                *o = ((sum + 128) >> 8).clamp(0, 65280) as u16;
            }
        }
    }
    out
}

/// 垂直卷积：1/256 单位的中间平面 → 8 位。
fn v_conv(mid: &[u16], dw: usize, sh: usize, t: &Taps) -> Vec<u8> {
    let dh = t.first.len();
    let mut out = vec![0u8; dw * dh];
    // 抽头在外、像素在内：每行连续读 / 累加（旧写法按像素遍历抽头，每步跨一行）。
    // 第一根抽头直接写 acc，省掉清零与一趟加；其余抽头再累加（整数加法可交换，结果不变）。
    if t.nonneg {
        // 中间值 ≤ 65280、权重非负且和 65536：最大和 + 2²³ < 2³²，u32 精确。
        let mut acc = vec![0u32; dw];
        for (d, dst) in out.chunks_mut(dw).enumerate() {
            let lo = t.offsets[d] as usize;
            let hi = t.offsets[d + 1] as usize;
            let ws = &t.weights[lo..hi];
            if ws.is_empty() {
                continue;
            }
            let row = at(t.first[d], sh) * dw;
            let src = &mid[row..row + dw];
            let wk0 = ws[0] as u32;
            for (a, &v) in acc.iter_mut().zip(src.iter()) {
                *a = u32::from(v) * wk0;
            }
            for (k, &wk) in ws.iter().enumerate().skip(1) {
                let row = at(t.first[d] + k as isize, sh) * dw;
                let src = &mid[row..row + dw];
                let wk = wk as u32;
                for (a, &v) in acc.iter_mut().zip(src.iter()) {
                    *a += u32::from(v) * wk;
                }
            }
            for (o, &sum) in dst.iter_mut().zip(acc.iter()) {
                *o = ((sum + (1 << 23)) >> 24) as u8;
            }
        }
    } else {
        let mut acc = vec![0i64; dw];
        for (d, dst) in out.chunks_mut(dw).enumerate() {
            let lo = t.offsets[d] as usize;
            let hi = t.offsets[d + 1] as usize;
            let ws = &t.weights[lo..hi];
            if ws.is_empty() {
                continue;
            }
            let row = at(t.first[d], sh) * dw;
            let src = &mid[row..row + dw];
            let wk0 = i64::from(ws[0]);
            for (a, &v) in acc.iter_mut().zip(src.iter()) {
                *a = i64::from(v) * wk0;
            }
            for (k, &wk) in ws.iter().enumerate().skip(1) {
                let row = at(t.first[d] + k as isize, sh) * dw;
                let src = &mid[row..row + dw];
                let wk = i64::from(wk);
                for (a, &v) in acc.iter_mut().zip(src.iter()) {
                    *a += i64::from(v) * wk;
                }
            }
            for (o, &sum) in dst.iter_mut().zip(acc.iter()) {
                // 中间平面是 1/256 单位、权重 16 位 → 合计 2²⁴，右移 24 回到 8 位。
                *o = ((sum + (1 << 23)) >> 24).clamp(0, 255) as u8;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 造一帧 4:2:0，平面内容由闭包给（方便做解析函数）。
    fn frame(w: u32, h: u32, f: impl Fn(u32, u32) -> u8) -> Frame {
        let (cw, ch) = (chroma_len(w as usize), chroma_len(h as usize));
        Frame {
            width: w,
            height: h,
            y: (0..h)
                .flat_map(|y| (0..w).map(move |x| (x, y)))
                .map(|(x, y)| f(x, y))
                .collect(),
            u: vec![128; cw * ch],
            v: vec![128; cw * ch],
        }
    }

    /// 1:1 缩放必须**逐字节**不变 —— 连舍入都不许有。
    #[test]
    fn same_size_is_byte_identical() {
        let src = frame(37, 23, |x, y| ((x * 7 + y * 13) % 256) as u8);
        for algo in [Algo::Bilinear, Algo::Bicubic] {
            let out = resize(&src, 37, 23, algo).unwrap();
            assert_eq!(out.y, src.y, "{algo:?} 1:1 改动了亮度");
            assert_eq!(out.u, src.u, "{algo:?} 1:1 改动了色度");
            assert_eq!((out.width, out.height), (37, 23));
        }
    }

    /// 3:1 缩小时脉冲必须落进**正确的那个**目标像素，峰值 = `255 / 3`。
    ///
    /// 缩小时不能要求「精确命中原像素」—— 抗混叠的代价就是混邻居（3 个源像素
    /// 合成 1 个，脉冲被摊成 `1/3`）。所以这里验两件事：
    ///
    /// 1. **位置**：源 x=7 的采样位置是 `d=2`（`(2.5)·3 − 0.5 = 7.0`），脉冲只该
    ///    出现在那一格 —— 差半个像素的实现会把它分到 d=1 / d=3；
    /// 2. **能量**：`255/3 = 85`，说明核被正确归一化（没归一化会得到 255 或更小）。
    #[test]
    fn three_to_one_shrink_puts_the_pulse_in_the_right_bucket() {
        let mut src = frame(24, 2, |_, _| 0);
        src.y[7] = 255;
        let out = resize(&src, 8, 2, Algo::Bilinear).unwrap();
        let row = &out.y[..8];
        assert!(
            (i32::from(row[2]) - 85).abs() <= 1,
            "峰值在 d=2 应是 85，实际 {}",
            row[2]
        );
        for (d, &v) in row.iter().enumerate() {
            if d != 2 {
                assert_eq!(v, 0, "d={d} 不该有脉冲能量");
            }
        }
    }

    /// 2× 放大的**解析值**：目标像素中心落在源像素之间的 1/4 处。
    ///
    /// `d = 2i + 1` 的采样位置是 `i + 0.25` → 双线性给 `(3A + B) / 4`；
    /// `d = 2i` 是 `i − 0.25` → `(A(i−1) + 3A(i)) / 4`。**不是 1/2** ——
    /// 差半个像素的实现会给出 `(A+B)/2`，正好差一个相位。
    #[test]
    fn bilinear_doubling_uses_quarter_phase() {
        // 垂直方向是常数，把水平相位单独隔离出来。
        let src = frame(16, 4, |x, _| (x * 16) as u8);
        let out = resize(&src, 32, 8, Algo::Bilinear).unwrap();
        let row = &out.y[..32];
        for i in 0..15usize {
            let a = i32::from(src.y[i]);
            let b = i32::from(src.y[i + 1]);
            assert_eq!(row[2 * i + 1] as i32, (3 * a + b + 2) / 4, "i={i} 的 1/4 点");
            let prev = if i == 0 { a } else { i32::from(src.y[i - 1]) };
            assert_eq!(row[2 * i] as i32, (prev + 3 * a + 2) / 4, "i={i} 的 3/4 点");
        }
    }

    /// 恒定色块缩放之后必须还是那个常数（任何抽头、任何尺寸）。
    #[test]
    fn constant_planes_stay_constant() {
        let src = frame(30, 18, |_, _| 137);
        for (w, h) in [(60u32, 36u32), (15, 9), (7, 5), (31, 19)] {
            for algo in [Algo::Bilinear, Algo::Bicubic] {
                let out = resize(&src, w, h, algo).unwrap();
                assert!(
                    out.y.iter().all(|&v| v == 137),
                    "{algo:?} {w}x{h} 把常数 137 缩成了 {}..{}",
                    out.y.iter().min().unwrap(),
                    out.y.iter().max().unwrap()
                );
            }
        }
    }

    /// 2:1 缩小的脉冲响应必须与「拉伸到半径 2 的 tent 核」一致。
    ///
    /// 实测 ffmpeg 在这个输入上给 `96 / 32`（`0.375 / 0.125`）。不拉伸核的实现
    /// 会把脉冲整个塞进一个目标像素（`128 / 0`）—— 那正是混叠的样子。
    #[test]
    fn shrink_stretches_the_kernel() {
        let mut src = frame(16, 2, |_, _| 0);
        src.y[3] = 255;
        let out = resize(&src, 8, 2, Algo::Bilinear).unwrap();
        let row = &out.y[..8];
        // 允许 ±1 LSB 的定点舍入。
        assert!((i32::from(row[1]) - 96).abs() <= 1, "左侧抽头是 {}", row[1]);
        assert!((i32::from(row[2]) - 32).abs() <= 1, "右侧抽头是 {}", row[2]);
        assert_eq!(row[0], 0);
        assert_eq!(row[3], 0);
    }

    /// 每个目标位置的权重和必须恰为 65536（否则恒定色块会抖）。
    #[test]
    fn tap_weights_sum_to_one() {
        for (dst, src) in [(32usize, 16usize), (8, 16), (10, 30), (7, 5), (1920, 480)] {
            for algo in [Algo::Bilinear, Algo::Bicubic] {
                let t = Taps::new(dst, src, algo);
                assert_eq!(t.first.len(), dst);
                assert_eq!(t.offsets.len(), dst + 1);
                for d in 0..dst {
                    let lo = t.offsets[d] as usize;
                    let hi = t.offsets[d + 1] as usize;
                    let sum: i32 = t.weights[lo..hi].iter().sum();
                    assert_eq!(sum, 65536, "{algo:?} {src}->{dst} 第 {d} 个位置的权重和 {sum}");
                }
            }
        }
    }

    /// 尺寸不对要明确报错，不猜。
    #[test]
    fn bad_input_is_rejected() {
        let src = frame(16, 8, |_, _| 0);
        assert!(resize(&src, 0, 8, Algo::Bilinear).is_err());
        assert!(resize(&src, 16, 0, Algo::Bilinear).is_err());
        let mut broken = frame(16, 8, |_, _| 0);
        broken.u.pop();
        assert!(resize(&broken, 32, 16, Algo::Bilinear).is_err());
    }
}
