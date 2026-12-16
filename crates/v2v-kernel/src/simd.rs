//! **共享的 SIMD 内核**（NEON + 标量回退）。
//!
//! ⚠️ **这是本仓唯一允许 `unsafe` 的地方。** crate 根上挂着 `#![deny(unsafe_code)`，
//! 只有本模块显式放开 —— 「别处不许写 unsafe」由编译器保证，不靠人记。
//!
//! ## 默认是纯标量，NEON 要显式开
//!
//! 整块 NEON 代码挂在 **`unsafe-kernels`** feature 后面（`crates/v2v-kernel/Cargo.toml`）。
//! 不打开时本模块只有标量实现，**一条 `unsafe` 都不编译** —— 于是「依赖闭包里零
//! unsafe」这句话对只吃安全路径的 crate（`v2v-mpeg12`）是真的，不是靠人记。
//!
//! ⚠️ Cargo 的 feature 是**并集**：同一次构建里只要有一个 crate 打开它
//! （`v2v-msmpeg4` 就是，它的运动估计靠这个内核），整个 `v2v-kernel` 都会带上。
//! 所以这条保证是**按依赖闭包**成立的 —— `crates/v2v-kernel/tests/feature_gate.rs`
//! 拿 `cargo tree` 把它钉住。
//!
//! ## 为什么这一个值得写（而解码器那批不值得）
//!
//! 解码器上试过一轮（半像素平均那几个内核），只快 1.3% —— 那边的热点是**串行位解析**，
//! 且内核按**行**调、一行 16 像素就是一条 NEON 指令。**编码器的运动估计正好相反**：
//! `sad_luma16_capped` 每个候选都是**一个 16×16 整块**（16 行 × 16 字节），每个宏块要评
//! 150+ 个候选 —— 调用开销被 16 行摊掉，向量宽度是真收益。
//!
//! ## 口径
//!
//! - **逐位等价**是硬要求：SAD 的值直接决定运动矢量，差 1 就是编码结果不同。
//!   所有实现（NEON / 标量）对同一输入必须给同一答案，测试里逐个对齐比。
//! - **提前退出的语义必须一字不差**：原实现每行算完就查一次 `cap`，命中就返回 `cap`。
//!   调用方只做 `s < best` 的比较、`best ≤ cap` 恒成立，所以「返回真值」与「返回 cap」
//!   等价 —— 但**绝不能返回小于真值的数**（那会让本该输的候选赢）。这里保持
//!   「每行查一次、命中返回 cap」的原语义，行为与旧实现逐位相同。
//! - 只在 `aarch64` + `unsafe-kernels` 上走 NEON；别的组合一律落标量。

#![allow(unsafe_code)]

#[cfg(all(feature = "unsafe-kernels", target_arch = "aarch64"))]
pub(crate) mod fft;

/// 一条 16×16 候选的 SAD（含半像素相位，插值在寄存器里做，不出临时数组）。
///
/// - `cur`：当前宏块（行优先 16×16，256 字节）。
/// - `refp`：参考平面；`base` 是参考块 (0,0) 的字节偏移，`pw` 是行距。
/// - `dxy`：bit0 = 水平半像素、bit1 = 垂直半像素（与 `put_pixels` 同一套约定）。
/// - `no_rounding`：`true` ⇒ 半像素用 `(a+b)>>1`（截断），`false` ⇒ `(a+b+1)>>1`；
///   全像素相位用 `(a+b+c+d+r2)>>2`，`r2` 取 1 / 2。
/// - `cap`：累计值一到就停、直接返回 `cap`（与旧实现同一语义）。
pub fn sad_block16(
    cur: &[u8; 256],
    refp: &[u8],
    pw: usize,
    base: usize,
    dxy: usize,
    no_rounding: bool,
    cap: u32,
) -> u32 {
    #[cfg(all(feature = "unsafe-kernels", target_arch = "aarch64"))]
    {
        // SAFETY: 调用方保证半像素相位最多读到 `base + (15+1)*pw + 16 + 1`，
        // 与旧实现的切片范围完全一致；`cur` 是定长 256。
        unsafe { neon::sad_block16(cur.as_ptr(), refp.as_ptr(), pw, base, dxy, no_rounding, cap) }
    }
    #[cfg(not(all(feature = "unsafe-kernels", target_arch = "aarch64")))]
    {
        scalar::sad_block16(cur, refp, pw, base, dxy, no_rounding, cap)
    }
}

/// 标量参考实现 —— **默认就是它**在跑（NEON 要开 feature），测试里也拿它当判据。
///
/// ⚠️ 开了 `unsafe-kernels` 且是 aarch64 时，生产路径走 NEON，本模块只剩测试在用
/// —— 那种组合下才允许 `dead_code`，别无条件 `allow`（会把「没人用」的真相盖掉）。
#[cfg_attr(
    all(feature = "unsafe-kernels", target_arch = "aarch64"),
    allow(dead_code)
)]
mod scalar {
    pub fn sad_block16(
        cur: &[u8; 256],
        refp: &[u8],
        pw: usize,
        base: usize,
        dxy: usize,
        no_rounding: bool,
        cap: u32,
    ) -> u32 {
        let (hx, hy) = (dxy & 1 != 0, dxy & 2 != 0);
        let r1 = if no_rounding { 0u32 } else { 1u32 };
        let r2 = if no_rounding { 1u32 } else { 2u32 };
        let mut acc = 0u32;
        for r in 0..16usize {
            let row = base + r * pw;
            let crow = &cur[r * 16..r * 16 + 16];
            let mut rv = [0u8; 16];
            match (hx, hy) {
                (false, false) => rv.copy_from_slice(&refp[row..row + 16]),
                (true, false) => {
                    let t = &refp[row..row + 17];
                    for i in 0..16 {
                        rv[i] = ((t[i] as u32 + t[i + 1] as u32 + r1) >> 1) as u8;
                    }
                }
                (false, true) => {
                    let (t, b) = (&refp[row..row + 16], &refp[row + pw..row + pw + 16]);
                    for i in 0..16 {
                        rv[i] = ((t[i] as u32 + b[i] as u32 + r1) >> 1) as u8;
                    }
                }
                (true, true) => {
                    let t = &refp[row..row + 17];
                    let b = &refp[row + pw..row + pw + 17];
                    for i in 0..16 {
                        rv[i] = ((t[i] as u32
                            + t[i + 1] as u32
                            + b[i] as u32
                            + b[i + 1] as u32
                            + r2)
                            >> 2) as u8;
                    }
                }
            }
            for i in 0..16 {
                acc += crow[i].abs_diff(rv[i]) as u32;
            }
            if acc >= cap {
                return cap;
            }
        }
        acc
    }
}

#[cfg(all(feature = "unsafe-kernels", target_arch = "aarch64"))]
mod neon {
    use core::arch::aarch64::*;

    /// 一行的 16 通道绝对差之和（NEON 值进、标量出）。
    #[inline(always)]
    unsafe fn row_sad_v(cur: uint8x16_t, interp: uint8x16_t) -> u32 {
        // `vaddlvq_u8`：16 个 u8 直接横向求和成 u16（单行最多 16×255=4080，不溢出）。
        unsafe { vaddlvq_u8(vabdq_u8(cur, interp)) as u32 }
    }

    /// 半像素插值在**寄存器里**做：旧实现先写 `rv[16]` 再读一遍，这里省掉两趟内存。
    /// `vhaddq`（截断）/`vrhaddq`（+1 舍入）与 `(a+b+r1)>>1` 逐位相同。
    #[inline(always)]
    unsafe fn hpel2(a: uint8x16_t, b: uint8x16_t, no_rounding: bool) -> uint8x16_t {
        unsafe {
            if no_rounding {
                vhaddq_u8(a, b)
            } else {
                vrhaddq_u8(a, b)
            }
        }
    }

    /// 全像素相位：`(a+b+c+d+r2)>>2`。
    ///
    /// ⚠️ 四个数的平均**必须用 16 位宽算**：两次 `vrhadd` 会差 1
    /// （`((a+b+1)>>1 + (c+d+1)>>1 + 1)>>1 != (a+b+c+d+2)>>2`）。
    #[inline(always)]
    unsafe fn hpel4(
        a: uint8x16_t,
        b: uint8x16_t,
        c: uint8x16_t,
        d: uint8x16_t,
        r2: uint16x8_t,
    ) -> uint8x16_t {
        unsafe {
            let lo = vaddq_u16(
                vaddq_u16(
                    vaddl_u8(vget_low_u8(a), vget_low_u8(b)),
                    vaddl_u8(vget_low_u8(c), vget_low_u8(d)),
                ),
                r2,
            );
            let hi = vaddq_u16(vaddq_u16(vaddl_high_u8(a, b), vaddl_high_u8(c, d)), r2);
            vcombine_u8(
                vmovn_u16(vshrq_n_u16::<2>(lo)),
                vmovn_u16(vshrq_n_u16::<2>(hi)),
            )
        }
    }

    pub unsafe fn sad_block16(
        cur: *const u8,
        refp: *const u8,
        pw: usize,
        base: usize,
        dxy: usize,
        no_rounding: bool,
        cap: u32,
    ) -> u32 {
        let (hx, hy) = (dxy & 1 != 0, dxy & 2 != 0);
        let r2 = vdupq_n_u16(if no_rounding { 1 } else { 2 });
        let mut acc = 0u32;
        let mut p = refp.add(base);
        let mut c = cur;
        match (hx, hy) {
            (false, false) => {
                for _ in 0..16usize {
                    acc += row_sad_v(vld1q_u8(c), vld1q_u8(p));
                    if acc >= cap {
                        return cap;
                    }
                    p = p.add(pw);
                    c = c.add(16);
                }
            }
            (true, false) => {
                for _ in 0..16usize {
                    let ip = hpel2(vld1q_u8(p), vld1q_u8(p.add(1)), no_rounding);
                    acc += row_sad_v(vld1q_u8(c), ip);
                    if acc >= cap {
                        return cap;
                    }
                    p = p.add(pw);
                    c = c.add(16);
                }
            }
            (false, true) => {
                for _ in 0..16usize {
                    let ip = hpel2(vld1q_u8(p), vld1q_u8(p.add(pw)), no_rounding);
                    acc += row_sad_v(vld1q_u8(c), ip);
                    if acc >= cap {
                        return cap;
                    }
                    p = p.add(pw);
                    c = c.add(16);
                }
            }
            (true, true) => {
                for _ in 0..16usize {
                    let ip = hpel4(
                        vld1q_u8(p),
                        vld1q_u8(p.add(1)),
                        vld1q_u8(p.add(pw)),
                        vld1q_u8(p.add(pw + 1)),
                        r2,
                    );
                    acc += row_sad_v(vld1q_u8(c), ip);
                    if acc >= cap {
                        return cap;
                    }
                    p = p.add(pw);
                    c = c.add(16);
                }
            }
        }
        acc
    }

    // ---- 正向 8×8 DCT ----
    //
    // 结构是「两次 8×8 转置 + 两次逐元素蝶形」：转置一次把行趟变成 8 个向量之间的
    // 逐元素运算（车道 = 行号），再转回来让列趟同样逐元素。蝶形的算式与
    // `fdct.rs` 的标量版**逐项相同**；`descale(x, n)` 正是 `vrshrq_n_s32`
    // （加 2^(n-1) 再算术右移），所以两边逐位一致，不是近似。

    use crate::fdct as fd;

    /// 8 个 i32 车道 = 两个 `int32x4_t`。蝶形全是逐元素的，用一对寄存器表示
    /// 「8 车道向量」后，标量版可以照抄成方法调用。
    #[derive(Clone, Copy)]
    struct V8(int32x4_t, int32x4_t);

    impl V8 {
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            unsafe { V8(vaddq_s32(self.0, o.0), vaddq_s32(self.1, o.1)) }
        }
        #[inline(always)]
        unsafe fn sub(self, o: Self) -> Self {
            unsafe { V8(vsubq_s32(self.0, o.0), vsubq_s32(self.1, o.1)) }
        }
        #[inline(always)]
        unsafe fn mul(self, k: i32) -> Self {
            unsafe {
                let k = vdupq_n_s32(k);
                V8(vmulq_s32(self.0, k), vmulq_s32(self.1, k))
            }
        }
        #[inline(always)]
        unsafe fn shl<const N: i32>(self) -> Self {
            unsafe { V8(vshlq_n_s32::<N>(self.0), vshlq_n_s32::<N>(self.1)) }
        }
        #[inline(always)]
        unsafe fn rshr<const N: i32>(self) -> Self {
            unsafe { V8(vrshrq_n_s32::<N>(self.0), vrshrq_n_s32::<N>(self.1)) }
        }
        #[inline(always)]
        unsafe fn ashr<const N: i32>(self) -> Self {
            unsafe { V8(vshrq_n_s32::<N>(self.0), vshrq_n_s32::<N>(self.1)) }
        }
        #[inline(always)]
        unsafe fn splat(k: i32) -> Self {
            unsafe {
                let v = vdupq_n_s32(k);
                V8(v, v)
            }
        }
    }

    /// 一行 8 个 i16 系数 -> 8 个 i32 车道（低 4 列 / 高 4 列）。
    #[inline(always)]
    unsafe fn load_row8(block: *const i16, j: usize) -> V8 {
        unsafe {
            let v = vld1q_s16(block.add(j * 8));
            V8(vmovl_s16(vget_low_s16(v)), vmovl_high_s16(v))
        }
    }

    /// 列方向 8 点 IDCT —— 算术与 `idct.rs::idct_columns_scalar` 逐项相同
    /// （wrapping 乘法/加减 + 算术右移 20），只是 8 列同时做。
    pub unsafe fn idct_columns(block: *const i16, mask: u8, rows: *mut i32) {
        use crate::idct::{COL_SHIFT, W1, W2, W3, W4, W5, W6, W7};
        unsafe {
            let bias = ((1 << (COL_SHIFT - 1)) / W4) as i32;
            let bias_term = W4.wrapping_mul(bias as u32) as i32;
            let nz = |j: usize| mask & (1 << j) != 0;
            let init = if nz(0) {
                load_row8(block, 0)
                    .add(V8::splat(bias))
                    .mul(W4 as i32)
            } else {
                V8::splat(bias_term)
            };
            let zero = V8::splat(0);
            let (mut a0, mut a1, mut a2, mut a3) = (init, init, init, init);
            if nz(2) {
                let r2 = load_row8(block, 2);
                let (t2a, t2b) = (r2.mul(W2 as i32), r2.mul(W6 as i32));
                a0 = a0.add(t2a);
                a1 = a1.add(t2b);
                a2 = a2.sub(t2b);
                a3 = a3.sub(t2a);
            }
            let (mut b0, mut b1, mut b2, mut b3) = if nz(1) {
                let r1 = load_row8(block, 1);
                (
                    r1.mul(W1 as i32),
                    r1.mul(W3 as i32),
                    r1.mul(W5 as i32),
                    r1.mul(W7 as i32),
                )
            } else {
                (zero, zero, zero, zero)
            };
            if nz(3) {
                let r3 = load_row8(block, 3);
                b0 = b0.add(r3.mul(W3 as i32));
                b1 = b1.sub(r3.mul(W7 as i32));
                b2 = b2.sub(r3.mul(W1 as i32));
                b3 = b3.sub(r3.mul(W5 as i32));
            }
            if nz(4) {
                let t4 = load_row8(block, 4).mul(W4 as i32);
                a0 = a0.add(t4);
                a1 = a1.sub(t4);
                a2 = a2.sub(t4);
                a3 = a3.add(t4);
            }
            if nz(5) {
                let r5 = load_row8(block, 5);
                b0 = b0.add(r5.mul(W5 as i32));
                b1 = b1.sub(r5.mul(W1 as i32));
                b2 = b2.add(r5.mul(W7 as i32));
                b3 = b3.add(r5.mul(W3 as i32));
            }
            if nz(6) {
                let r6 = load_row8(block, 6);
                let t6 = r6.mul(W6 as i32);
                let t2 = r6.mul(W2 as i32);
                a0 = a0.add(t6);
                a1 = a1.sub(t2);
                a2 = a2.add(t2);
                a3 = a3.sub(t6);
            }
            if nz(7) {
                let r7 = load_row8(block, 7);
                b0 = b0.add(r7.mul(W7 as i32));
                b1 = b1.sub(r7.mul(W5 as i32));
                b2 = b2.add(r7.mul(W3 as i32));
                b3 = b3.sub(r7.mul(W1 as i32));
            }
            let sum = [
                a0.add(b0),
                a1.add(b1),
                a2.add(b2),
                a3.add(b3),
                a3.sub(b3),
                a2.sub(b2),
                a1.sub(b1),
                a0.sub(b0),
            ];
            for (j, v) in sum.into_iter().enumerate() {
                let v = v.ashr::<{ COL_SHIFT as i32 }>();
                vst1q_s32(rows.add(j * 8), v.0);
                vst1q_s32(rows.add(j * 8 + 4), v.1);
            }
        }
    }

    /// 4×4 i32 转置（输入 4 行，输出 4 列）。
    #[inline(always)]
    unsafe fn tr4(a: int32x4_t, b: int32x4_t, c: int32x4_t, d: int32x4_t) -> [int32x4_t; 4] {
        unsafe {
            let t0 = vtrn1q_s32(a, b);
            let t1 = vtrn2q_s32(a, b);
            let t2 = vtrn1q_s32(c, d);
            let t3 = vtrn2q_s32(c, d);
            [
                vcombine_s32(vget_low_s32(t0), vget_low_s32(t2)),
                vcombine_s32(vget_low_s32(t1), vget_low_s32(t3)),
                vcombine_s32(vget_high_s32(t0), vget_high_s32(t2)),
                vcombine_s32(vget_high_s32(t1), vget_high_s32(t3)),
            ]
        }
    }

    /// 8×8 转置：入参每项是 (列 0..3, 列 4..7)，出参每项是 (行 0..3, 行 4..7)。
    #[inline(always)]
    unsafe fn tr8(r: [V8; 8]) -> [V8; 8] {
        unsafe {
            let a = tr4(r[0].0, r[1].0, r[2].0, r[3].0);
            let b = tr4(r[0].1, r[1].1, r[2].1, r[3].1);
            let c = tr4(r[4].0, r[5].0, r[6].0, r[7].0);
            let d = tr4(r[4].1, r[5].1, r[6].1, r[7].1);
            [
                V8(a[0], c[0]),
                V8(a[1], c[1]),
                V8(a[2], c[2]),
                V8(a[3], c[3]),
                V8(b[0], d[0]),
                V8(b[1], d[1]),
                V8(b[2], d[2]),
                V8(b[3], d[3]),
            ]
        }
    }

    /// 行趟：含 `PASS1_BITS` 的放大（下标 0/4）。
    #[inline(always)]
    unsafe fn bfly_row(d: [V8; 8]) -> [V8; 8] {
        unsafe {
            let (t0, t7) = (d[0].add(d[7]), d[0].sub(d[7]));
            let (t1, t6) = (d[1].add(d[6]), d[1].sub(d[6]));
            let (t2, t5) = (d[2].add(d[5]), d[2].sub(d[5]));
            let (t3, t4) = (d[3].add(d[4]), d[3].sub(d[4]));
            let t10 = t0.add(t3);
            let t13 = t0.sub(t3);
            let t11 = t1.add(t2);
            let t12 = t1.sub(t2);
            let mut o = [d[0]; 8];
            o[0] = t10.add(t11).shl::<{ fd::PASS1_BITS as i32 }>();
            o[4] = t10.sub(t11).shl::<{ fd::PASS1_BITS as i32 }>();
            let z1 = t12.add(t13).mul(fd::FIX_0_541196100);
            o[2] = z1
                .add(t13.mul(fd::FIX_0_765366865))
                .rshr::<{ (fd::CONST_BITS - fd::PASS1_BITS) as i32 }>();
            o[6] = z1
                .add(t12.mul(-fd::FIX_1_847759065))
                .rshr::<{ (fd::CONST_BITS - fd::PASS1_BITS) as i32 }>();
            let z1 = t4.add(t7);
            let z2 = t5.add(t6);
            let z3 = t4.add(t6);
            let z4 = t5.add(t7);
            let z5 = z3.add(z4).mul(fd::FIX_1_175875602);
            let m4 = t4.mul(fd::FIX_0_298631336);
            let m5 = t5.mul(fd::FIX_2_053119869);
            let m6 = t6.mul(fd::FIX_3_072711026);
            let m7 = t7.mul(fd::FIX_1_501321110);
            let z1 = z1.mul(-fd::FIX_0_899976223);
            let z2 = z2.mul(-fd::FIX_2_562915447);
            let z3 = z3.mul(-fd::FIX_1_961570560).add(z5);
            let z4 = z4.mul(-fd::FIX_0_390180644).add(z5);
            o[7] = m4.add(z1).add(z3).rshr::<{ (fd::CONST_BITS - fd::PASS1_BITS) as i32 }>();
            o[5] = m5.add(z2).add(z4).rshr::<{ (fd::CONST_BITS - fd::PASS1_BITS) as i32 }>();
            o[3] = m6.add(z2).add(z3).rshr::<{ (fd::CONST_BITS - fd::PASS1_BITS) as i32 }>();
            o[1] = m7.add(z1).add(z4).rshr::<{ (fd::CONST_BITS - fd::PASS1_BITS) as i32 }>();
            o
        }
    }

    /// 列趟：不含 `PASS1_BITS` 的放大（`OUT_SHIFT` 里已经收了那 3 位）。
    #[inline(always)]
    unsafe fn bfly_col(d: [V8; 8]) -> [V8; 8] {
        unsafe {
            let (t0, t7) = (d[0].add(d[7]), d[0].sub(d[7]));
            let (t1, t6) = (d[1].add(d[6]), d[1].sub(d[6]));
            let (t2, t5) = (d[2].add(d[5]), d[2].sub(d[5]));
            let (t3, t4) = (d[3].add(d[4]), d[3].sub(d[4]));
            let t10 = t0.add(t3);
            let t13 = t0.sub(t3);
            let t11 = t1.add(t2);
            let t12 = t1.sub(t2);
            let mut o = [d[0]; 8];
            o[0] = t10.add(t11).rshr::<{ fd::OUT_SHIFT as i32 }>();
            o[4] = t10.sub(t11).rshr::<{ fd::OUT_SHIFT as i32 }>();
            let z1 = t12.add(t13).mul(fd::FIX_0_541196100);
            o[2] = z1
                .add(t13.mul(fd::FIX_0_765366865))
                .rshr::<{ (fd::CONST_BITS + fd::OUT_SHIFT) as i32 }>();
            o[6] = z1
                .add(t12.mul(-fd::FIX_1_847759065))
                .rshr::<{ (fd::CONST_BITS + fd::OUT_SHIFT) as i32 }>();
            let z1 = t4.add(t7);
            let z2 = t5.add(t6);
            let z3 = t4.add(t6);
            let z4 = t5.add(t7);
            let z5 = z3.add(z4).mul(fd::FIX_1_175875602);
            let m4 = t4.mul(fd::FIX_0_298631336);
            let m5 = t5.mul(fd::FIX_2_053119869);
            let m6 = t6.mul(fd::FIX_3_072711026);
            let m7 = t7.mul(fd::FIX_1_501321110);
            let z1 = z1.mul(-fd::FIX_0_899976223);
            let z2 = z2.mul(-fd::FIX_2_562915447);
            let z3 = z3.mul(-fd::FIX_1_961570560).add(z5);
            let z4 = z4.mul(-fd::FIX_0_390180644).add(z5);
            o[7] = m4.add(z1).add(z3).rshr::<{ (fd::CONST_BITS + fd::OUT_SHIFT) as i32 }>();
            o[5] = m5.add(z2).add(z4).rshr::<{ (fd::CONST_BITS + fd::OUT_SHIFT) as i32 }>();
            o[3] = m6.add(z2).add(z3).rshr::<{ (fd::CONST_BITS + fd::OUT_SHIFT) as i32 }>();
            o[1] = m7.add(z1).add(z4).rshr::<{ (fd::CONST_BITS + fd::OUT_SHIFT) as i32 }>();
            o
        }
    }

    /// 8×8 正向 DCT。调用方负责保证 8 行 × 8 列都落在 `pix` 内。
    pub unsafe fn fdct_llm(pix: *const i32, stride: usize, out: *mut i32) {
        unsafe {
            let mut r = [V8(vdupq_n_s32(0), vdupq_n_s32(0)); 8];
            for y in 0..8usize {
                let p = pix.add(y * stride);
                r[y] = V8(vld1q_s32(p), vld1q_s32(p.add(4)));
            }
            let f = bfly_col(tr8(bfly_row(tr8(r))));
            for v in 0..8usize {
                let q = out.add(v * 8);
                vst1q_s32(q, f[v].0);
                vst1q_s32(q.add(4), f[v].1);
            }
        }
    }

    /// 行方向 8 点 IDCT。把 a0..a3 / b0..b3 放进 4 个 i32 车道的向量里，
    /// 每个系数只做一次 `dup + mul + add`；DC-only 行保留标量的 `<< DC_SHIFT` 捷径。
    pub unsafe fn idct_rows(block: *mut i16) -> u8 {
        use crate::idct::{DC_SHIFT, ROW_SHIFT, W1, W2, W3, W4, W5, W6, W7};
        const C2: [i32; 4] = [W2 as i32, W6 as i32, -(W6 as i32), -(W2 as i32)];
        const C1: [i32; 4] = [W1 as i32, W3 as i32, W5 as i32, W7 as i32];
        const C3: [i32; 4] = [W3 as i32, -(W7 as i32), -(W1 as i32), -(W5 as i32)];
        const C4: [i32; 4] = [W4 as i32, -(W4 as i32), -(W4 as i32), W4 as i32];
        const C5: [i32; 4] = [W5 as i32, -(W1 as i32), W7 as i32, W3 as i32];
        const C6: [i32; 4] = [W6 as i32, -(W2 as i32), W2 as i32, -(W6 as i32)];
        const C7: [i32; 4] = [W7 as i32, -(W5 as i32), W3 as i32, -(W1 as i32)];
        unsafe {
            let bias = vdupq_n_s32(1 << (ROW_SHIFT - 1));
            let w4v = vdupq_n_s32(W4 as i32);
            let c2 = vld1q_s32(C2.as_ptr());
            let c1 = vld1q_s32(C1.as_ptr());
            let c3 = vld1q_s32(C3.as_ptr());
            let c4 = vld1q_s32(C4.as_ptr());
            let c5 = vld1q_s32(C5.as_ptr());
            let c6 = vld1q_s32(C6.as_ptr());
            let c7 = vld1q_s32(C7.as_ptr());
            let mut mask = 0u8;
            for y in 0..8usize {
                let row = block.add(y * 8);
                let r0 = *row as i32;
                let r1 = *row.add(1) as i32;
                let r2 = *row.add(2) as i32;
                let r3 = *row.add(3) as i32;
                let r4 = *row.add(4) as i32;
                let r5 = *row.add(5) as i32;
                let r6 = *row.add(6) as i32;
                let r7 = *row.add(7) as i32;
                if r1 == 0 && r2 == 0 && r3 == 0 && r4 == 0 && r5 == 0 && r6 == 0 && r7 == 0 {
                    let t = ((r0 << DC_SHIFT) as u16) as i16;
                    vst1q_s16(row, vdupq_n_s16(t));
                    if t != 0 {
                        mask |= 1 << y;
                    }
                    continue;
                }
                let mut a = vaddq_s32(vmulq_s32(vdupq_n_s32(r0), w4v), bias);
                a = vaddq_s32(a, vmulq_s32(vdupq_n_s32(r2), c2));
                let mut b = vmulq_s32(vdupq_n_s32(r1), c1);
                b = vaddq_s32(b, vmulq_s32(vdupq_n_s32(r3), c3));
                if (r4 | r5 | r6 | r7) != 0 {
                    a = vaddq_s32(a, vmulq_s32(vdupq_n_s32(r4), c4));
                    b = vaddq_s32(b, vmulq_s32(vdupq_n_s32(r5), c5));
                    a = vaddq_s32(a, vmulq_s32(vdupq_n_s32(r6), c6));
                    b = vaddq_s32(b, vmulq_s32(vdupq_n_s32(r7), c7));
                }
                let s = vshrq_n_s32::<{ ROW_SHIFT as i32 }>(vaddq_s32(a, b));
                let d = vshrq_n_s32::<{ ROW_SHIFT as i32 }>(vsubq_s32(a, b));
                let drev = vextq_s32::<2>(vrev64q_s32(d), vrev64q_s32(d));
                let s16 = vmovn_s32(s);
                let d16 = vmovn_s32(drev);
                let out = vcombine_s16(s16, d16);
                vst1q_s16(row, out);
                if vmaxvq_u16(vreinterpretq_u16_s16(out)) != 0 {
                    mask |= 1 << y;
                }
            }
            mask
        }
    }

    /// 8 行 IDCT 输出：i32 夹到 0..255 再压成 u8；`add` 为 true 时加到已有像素上。
    #[inline(always)]
    pub unsafe fn idct_output_rows(
        rows: *const i32,
        dest: *mut u8,
        stride: usize,
        add: bool,
    ) {
        unsafe {
            let zero = vdupq_n_s32(0);
            let maxv = vdupq_n_s32(255);
            for y in 0..8usize {
                let sp = rows.add(y * 8);
                let dp = dest.add(y * stride);
                let lo0 = vld1q_s32(sp);
                let hi0 = vld1q_s32(sp.add(4));
                let (lo, hi) = if add {
                    let d8 = vld1_u8(dp);
                    let d16 = vmovl_u8(d8);
                    let dlo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(d16)));
                    let dhi = vreinterpretq_s32_u32(vmovl_high_u16(d16));
                    (vaddq_s32(lo0, dlo), vaddq_s32(hi0, dhi))
                } else {
                    (lo0, hi0)
                };
                let lo = vminq_s32(vmaxq_s32(lo, zero), maxv);
                let hi = vminq_s32(vmaxq_s32(hi, zero), maxv);
                let s16 = vcombine_s16(vmovn_s32(lo), vmovn_s32(hi));
                let u8x = vmovn_s16(s16);
                vst1_u8(dp, vreinterpret_u8_s8(u8x));
            }
        }
    }

    // ---- 半像素搬运（put_pixels 的 NEON 版）----

    /// 8 px 宽一行：半像素双抽头平均（`vhadd`/`vrhadd` 与标量公式逐位一致）。
    #[inline(always)]
    unsafe fn hpel2_8(a: uint8x8_t, b: uint8x8_t, no_rounding: bool) -> uint8x8_t {
        unsafe {
            if no_rounding {
                vhadd_u8(a, b)
            } else {
                vrhadd_u8(a, b)
            }
        }
    }

    /// 8 px 宽一行：四抽头平均 `(a+b+c+d+r2)>>2`（16 位宽算，避免两次舍入差 1）。
    #[inline(always)]
    unsafe fn hpel4_8(
        a: uint8x8_t,
        b: uint8x8_t,
        c: uint8x8_t,
        d: uint8x8_t,
        r2: uint16x8_t,
    ) -> uint8x8_t {
        unsafe {
            let s = vaddq_u16(vaddq_u16(vaddl_u8(a, b), vaddl_u8(c, d)), r2);
            vmovn_u16(vshrq_n_u16::<2>(s))
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn put_rows_fixed16(
        dst: *mut u8,
        dstride: usize,
        dx: usize,
        dy: usize,
        src: *const u8,
        sstride: usize,
        sx: usize,
        sy: usize,
        h: usize,
        hx: bool,
        hy: bool,
        no_rounding: bool,
        r2: u16,
    ) {
        unsafe {
            let r2v = vdupq_n_u16(r2);
            let mut dp = dst.add(dy * dstride + dx);
            let mut sp = src.add(sy * sstride + sx);
            match (hx, hy) {
                (false, false) => {
                    for _ in 0..h {
                        vst1q_u8(dp, vld1q_u8(sp));
                        dp = dp.add(dstride);
                        sp = sp.add(sstride);
                    }
                }
                (true, false) => {
                    for _ in 0..h {
                        let v = hpel2(vld1q_u8(sp), vld1q_u8(sp.add(1)), no_rounding);
                        vst1q_u8(dp, v);
                        dp = dp.add(dstride);
                        sp = sp.add(sstride);
                    }
                }
                (false, true) => {
                    for _ in 0..h {
                        let v = hpel2(vld1q_u8(sp), vld1q_u8(sp.add(sstride)), no_rounding);
                        vst1q_u8(dp, v);
                        dp = dp.add(dstride);
                        sp = sp.add(sstride);
                    }
                }
                (true, true) => {
                    for _ in 0..h {
                        let v = hpel4(
                            vld1q_u8(sp),
                            vld1q_u8(sp.add(1)),
                            vld1q_u8(sp.add(sstride)),
                            vld1q_u8(sp.add(sstride + 1)),
                            r2v,
                        );
                        vst1q_u8(dp, v);
                        dp = dp.add(dstride);
                        sp = sp.add(sstride);
                    }
                }
            }
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn put_rows_fixed8(
        dst: *mut u8,
        dstride: usize,
        dx: usize,
        dy: usize,
        src: *const u8,
        sstride: usize,
        sx: usize,
        sy: usize,
        h: usize,
        hx: bool,
        hy: bool,
        no_rounding: bool,
        r2: u16,
    ) {
        unsafe {
            let r2v = vdupq_n_u16(r2);
            let mut dp = dst.add(dy * dstride + dx);
            let mut sp = src.add(sy * sstride + sx);
            match (hx, hy) {
                (false, false) => {
                    for _ in 0..h {
                        vst1_u8(dp, vld1_u8(sp));
                        dp = dp.add(dstride);
                        sp = sp.add(sstride);
                    }
                }
                (true, false) => {
                    for _ in 0..h {
                        let v = hpel2_8(vld1_u8(sp), vld1_u8(sp.add(1)), no_rounding);
                        vst1_u8(dp, v);
                        dp = dp.add(dstride);
                        sp = sp.add(sstride);
                    }
                }
                (false, true) => {
                    for _ in 0..h {
                        let v = hpel2_8(vld1_u8(sp), vld1_u8(sp.add(sstride)), no_rounding);
                        vst1_u8(dp, v);
                        dp = dp.add(dstride);
                        sp = sp.add(sstride);
                    }
                }
                (true, true) => {
                    for _ in 0..h {
                        let v = hpel4_8(
                            vld1_u8(sp),
                            vld1_u8(sp.add(1)),
                            vld1_u8(sp.add(sstride)),
                            vld1_u8(sp.add(sstride + 1)),
                            r2v,
                        );
                        vst1_u8(dp, v);
                        dp = dp.add(dstride);
                        sp = sp.add(sstride);
                    }
                }
            }
        }
    }
}

/// 正向 8×8 DCT 的 NEON 入口。
///
/// 前置条件在这里验（8 行 × 8 列都得在切片内），不满足就返回 `false` 让调用方
/// 走标量 —— 内核不赌调用方有没有把边缘块补齐。
#[cfg(all(feature = "unsafe-kernels", target_arch = "aarch64"))]
pub fn fdct_llm_fast(pix: &[i32], stride: usize, out: &mut [i32; 64]) -> bool {
    if stride < 8 || pix.len() < 7 * stride + 8 {
        return false;
    }
    // SAFETY: 上面两条就是 NEON 版读写的全部前置条件；`out` 是定长 64 个 i32。
    unsafe { neon::fdct_llm(pix.as_ptr(), stride, out.as_mut_ptr()) };
    true
}

/// NEON 8 行像素落盘（`idct_put`）。`dest` 不够 8 行 x 8 列时返回 false 交回标量。
#[cfg(all(feature = "unsafe-kernels", target_arch = "aarch64"))]
#[inline]
pub(crate) fn idct_put_rows(rows: &[[i32; 8]; 8], dest: &mut [u8], stride: usize) -> bool {
    if stride < 8 || dest.len() < 7 * stride + 8 {
        return false;
    }
    // SAFETY: 上面已确认 8 行的最大写偏移在 dest 内；rows 是定长 8x8。
    unsafe {
        neon::idct_output_rows(
            rows.as_ptr().cast::<i32>(),
            dest.as_mut_ptr(),
            stride,
            false,
        );
    }
    true
}

/// NEON 8 行像素落盘（`idct_add`）。
#[cfg(all(feature = "unsafe-kernels", target_arch = "aarch64"))]
#[inline]
pub(crate) fn idct_add_rows(rows: &[[i32; 8]; 8], dest: &mut [u8], stride: usize) -> bool {
    if stride < 8 || dest.len() < 7 * stride + 8 {
        return false;
    }
    // SAFETY: 上面已确认 8 行的最大写偏移在 dest 内；rows 是定长 8x8。
    unsafe {
        neon::idct_output_rows(
            rows.as_ptr().cast::<i32>(),
            dest.as_mut_ptr(),
            stride,
            true,
        );
    }
    true
}

/// NEON 定宽（8/16）半像素搬运。调用方先确认跨度覆盖所有读写，
/// 返回 `false` 表示不能安全走指针路径（交回标量实现）。
#[cfg(all(feature = "unsafe-kernels", target_arch = "aarch64"))]
#[inline]
pub(crate) fn put_pixels_fixed<const W: usize>(
    dst: &mut [u8],
    dstride: usize,
    dx: usize,
    dy: usize,
    src: &[u8],
    sstride: usize,
    sx: usize,
    sy: usize,
    h: usize,
    hx: bool,
    hy: bool,
    r1: u32,
    r2: u32,
) -> bool {
    if W != 8 && W != 16 {
        return false;
    }
    if h == 0 {
        return true;
    }
    let need = W + usize::from(hx);
    let src_last_row = sy + (h - 1) + usize::from(hy);
    let src_end = src_last_row
        .checked_mul(sstride)
        .and_then(|v| v.checked_add(sx))
        .and_then(|v| v.checked_add(need));
    let dst_end = (dy + (h - 1))
        .checked_mul(dstride)
        .and_then(|v| v.checked_add(dx))
        .and_then(|v| v.checked_add(W));
    let (Some(se), Some(de)) = (src_end, dst_end) else {
        return false;
    };
    if se > src.len() || de > dst.len() {
        return false;
    }
    // SAFETY: 上面已经把源/目标所有行的最大访问偏移与切片长度比过；常量宽度只有 8/16。
    unsafe {
        match W {
            8 => neon::put_rows_fixed8(
                dst.as_mut_ptr(),
                dstride,
                dx,
                dy,
                src.as_ptr(),
                sstride,
                sx,
                sy,
                h,
                hx,
                hy,
                r1 == 0,
                r2 as u16,
            ),
            _ => neon::put_rows_fixed16(
                dst.as_mut_ptr(),
                dstride,
                dx,
                dy,
                src.as_ptr(),
                sstride,
                sx,
                sy,
                h,
                hx,
                hy,
                r1 == 0,
                r2 as u16,
            ),
        }
    }
    true
}

/// NEON 行方向 8 点 IDCT（每个非 DC 行在 4 个 i32 车道上并行算 a0..a3 / b0..b3）。
#[cfg(all(feature = "unsafe-kernels", target_arch = "aarch64"))]
pub(crate) fn idct_rows(block: &mut [i16; 64]) -> u8 {
    // SAFETY: `block` 是定长 64 的数组，NEON 只按 8 行 × 8 个 i16 读写。
    unsafe { neon::idct_rows(block.as_mut_ptr()) }
}

/// NEON 列方向 8 点 IDCT（4 列 x 2 组，逐位对齐标量 `idct_columns_scalar`）。
#[cfg(all(feature = "unsafe-kernels", target_arch = "aarch64"))]
pub(crate) fn idct_columns(block: &[i16; 64], mask: u8, rows: &mut [[i32; 8]; 8]) {
    // SAFETY: `block` 定长 64、`rows` 定长 8x8，指针都在各自范围内。
    unsafe {
        neon::idct_columns(block.as_ptr(), mask, rows.as_mut_ptr().cast::<i32>());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 便宜、确定的 PRNG（xorshift64）—— 测试里不引依赖。
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn sad_block16_matches_scalar() {
        let mut rng = Rng(0x1234_5678_9abc_def0);
        // 平面故意开得比块大、行距不是 16 的倍数 —— 行距不对齐才是真实情况。
        let (pw, ph) = (37usize, 24usize);
        let mut plane = vec![0u8; pw * ph];
        for b in plane.iter_mut() {
            *b = rng.next() as u8;
        }
        let mut cur = [0u8; 256];
        for b in cur.iter_mut() {
            *b = rng.next() as u8;
        }
        for dxy in 0usize..4 {
            for no_rounding in [false, true] {
                for (bx, by) in [(0usize, 0usize), (5usize, 3usize), (20usize, 7usize)] {
                    let base = by * pw + bx;
                    let got = sad_block16(&cur, &plane, pw, base, dxy, no_rounding, u32::MAX);
                    let want =
                        scalar::sad_block16(&cur, &plane, pw, base, dxy, no_rounding, u32::MAX);
                    assert_eq!(got, want, "dxy={dxy} nr={no_rounding} base=({bx},{by})");
                }
            }
        }
    }

    #[test]
    fn sad_block16_cap_semantics_match_scalar() {
        // cap 命中时**必须**返回 cap 本身（不是真值）—— 与旧实现同一语义。
        let mut rng = Rng(0xdead_beef_cafe_0001);
        let (pw, ph) = (33usize, 20usize);
        let mut plane = vec![0u8; pw * ph];
        for b in plane.iter_mut() {
            *b = rng.next() as u8;
        }
        let cur = [200u8; 256]; // 与随机平面差得远，保证提前退出真的发生
        for dxy in 0usize..4 {
            for cap in [10u32, 100u32, 1000u32, u32::MAX] {
                let got = sad_block16(&cur, &plane, pw, 0, dxy, false, cap);
                let want = scalar::sad_block16(&cur, &plane, pw, 0, dxy, false, cap);
                assert_eq!(got, want, "dxy={dxy} cap={cap}");
            }
        }
    }
}
