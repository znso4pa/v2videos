//! MS-MPEG-4 v3（MP43）**编码器**。
//!
//! I 帧（帧内）+ P 帧（运动估计 + 帧间残差）。P 帧逐宏块做**帧内/帧间判决**：
//! 运动估计 + 残差与「直接帧内编码」都算一遍位数，取小的 —— 画面切换时残差
//! 会大到帧间不划算，判决自动退回帧内，画质不崩。
//!
//! 位流按 MS-MPEG-4 v3 的语法写：帧头 + 宏块类型 + 系数编码。
//! **熵编码必须严格按语法**（差一位 ffmpeg 就解不开 —— 这也是最硬的验证），
//! 但**量化器不必**：码流只需要「合法且质量好」，不必和别的编码器编出的字节相同。
//!
//! ## 几个「必须知道」的点
//!
//! - **DC 走单独一趟**（帧内）：`level = round(F(0,0) / dc_scale)`，且要减去邻居预测
//!   （`dc_predict`，和解码端同一个函数）。AC 走 RL 表。**帧间没有 DC 一趟**，
//!   DC 是普通系数混在 RL 里。
//! - **P 帧里的帧内宏块语法和 I 帧不一样**（对照 `msmpeg4enc.c` 的
//!   `ff_msmpeg4_encode_mb` 与 `msmpeg4dec.c` 的 `msmpeg4v34_decode_mb`）：
//!   MB 类型用**同一张** `MB_NON_INTRA` 表 —— 符号下标 `bit6=0` 是帧内（下标 = cbp，
//!   **不做 CBP 预测**），`bit6=1` 是帧间（下标 = cbp + 64）；后面照读 1 位 `ac_pred`；
//!   色度 RL 表 = `rl_table_index`（P 帧头只写这一个下标，解码端
//!   `rl_chroma_table_index = rl_table_index`）。帧内宏块**不写 MV、不动 MV 网格**
//!   （解码端留着初值 (0,0)，后面的中值预测按这个来）。
//! - **level 的 8 位上限**：第三 escape 用 8 位有符号写 level，所以 |level| ≤ 127。
//!   I 帧 `qscale` 会自动抬高来保证这一点（见 `pick_qscale`）。

use v2v_kernel::bitwriter::BitWriter;
use crate::block::rl_table_cached;
use v2v_kernel::rl::RlTable;
use v2v_kernel::error::{Error, Result};
use v2v_kernel::fdct::{fdct, fdct_i};
use crate::version::Version;
use crate::frame::pred_motion;
use v2v_kernel::predict::dc_unscale;
use v2v_kernel::mc::{mc_mb, mc_params, sad_luma16_capped, Frame, Planes, ZIGZAG};
use v2v_kernel::idct::{idct_add, idct_put};
use crate::grid::Grid;
use crate::predict::dc_predict;
use v2v_kernel::predict::coded_block_predict;
use crate::tables;
use std::sync::OnceLock;

/// `DC_MAX`：DC VLC 的 escape 符号（超过它就用 8 位明文）。
const DC_MAX: i32 = 119;
/// 第三 escape 的 level 是 8 位有符号，所以量化后的 level 必须落在这个范围里。
const MAX_ESCAPE_LEVEL: i32 = 127;
/// MV VLC 的真值个数；这个下标就是 escape（差分要用 6+6 位明文补）。
const MV_ESCAPE: usize = 1099;
/// 运动矢量差分相对预测值的可表示范围（模 64 回绕之前）。
const MV_DIFF_MAX: i32 = 31;

/// 一帧编码的配置。默认值取 V3 最常用的那几个下标。
#[derive(Debug, Clone, Copy)]
pub struct EncoderConfig {
    /// 目标 qscale（1..=31）。太小会被 `pick_qscale` 自动抬高。
    pub qscale: u8,
    /// 帧内亮度 RL 表下标（0..=2）。
    pub rl_table_index: u8,
    /// 帧内色度 RL 表下标（0..=2）。
    pub rl_chroma_table_index: u8,
    /// DC 表下标（0/1）。
    pub dc_table_index: u8,
    /// MV 表下标（0/1）。
    pub mv_table_index: u8,
    /// P 帧要不要写「skip 宏块」标志位（ffmpeg 的编码器恒写 1）。
    pub use_skip_mb_code: bool,
    /// **周期 I 帧间隔**（帧数）。`0` = 只首帧是 I（默认，与之前行为一致）。
    ///
    /// 长序列必须开：P 帧只参考前一帧，误差会累积（漂移）；周期 I 帧还能让
    /// 播放器 seek。转换工具按秒数换算后传进来。
    pub keyframe_interval: usize,
    /// 编码**速度档**：`0` = 质量优先（默认、逐字节不变）；越大越快、画质越让。
    ///
    /// 只放宽「帧内试编」的闸门（把 `intra_floor` 放大 → 更少宏块去试帧内），
    /// **不动运动估计**（实测砍 ME 会让残差变大、下游更重，反而更慢）。
    /// 见 `encode_p_frame_at` 里的 `intra_floor`。
    pub speed: u8,
}

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            qscale: 8,
            rl_table_index: 0,
            rl_chroma_table_index: 0,
            dc_table_index: 0,
            mv_table_index: 1,
            use_skip_mb_code: true,
            keyframe_interval: 0,
            speed: 0,
        }
    }
}

/// MP43 编码器。有状态：DC 预测与编码块图都要跨宏块累积（和编码器对称）。
pub struct Encoder {
    cfg: EncoderConfig,
    /// DC 预测器（存的是 `level * dc_scale`，与解码端同口径）。
    dc_luma: Grid<i16>,
    dc_cb: Grid<i16>,
    dc_cr: Grid<i16>,
    /// 编码块图（`val`，预测前的真值）。
    coded: Grid<u8>,
    /// MV 预测网格（P 帧用，边框 0）。
    mv_grid: Grid<(i32, i32)>,
    /// 上一帧的**重建**（P 帧运动补偿的参考）。`None` = 还没编过 I 帧。
    ref_planes: Option<Planes>,
    /// 待复用的重建帧缓冲（上一帧参考被替换下来后留着，下一帧直接用）。
    spare_planes: Option<Planes>,
    /// 补齐到宏块对齐的 Y/U/V 缓冲（跨帧复用，省每帧分配与清零）。
    pad_y: Vec<u8>,
    pad_u: Vec<u8>,
    pad_v: Vec<u8>,
    /// I 帧第一趟存系数用的 scratch（跨帧复用）。
    coeff_scratch: Vec<[i32; 64]>,
    /// 上一帧实际用的 qscale（`pick_qscale` 抬高过的话会不一样）。
    pub last_qscale: u8,
    /// **上一帧里走了帧内路径的宏块数**（P 帧判决的结果；I 帧恒为全部）。
    /// 测试与调用方用它确认「画面切换时帧内真的接管了」。
    pub intra_mbs_last: usize,
    /// **上一帧是不是关键帧（I 帧）** —— 封装器写载荷的关键帧位要用。
    pub last_key_frame: bool,
    /// 距上一个 I 帧编了多少帧（周期 I 帧用）。
    frames_since_i: usize,
}

impl Encoder {
    pub fn new(cfg: EncoderConfig) -> Self {
        Self {
            cfg,
            dc_luma: Grid::with_init(1, 1, 1024),
            dc_cb: Grid::with_init(1, 1, 1024),
            dc_cr: Grid::with_init(1, 1, 1024),
            coded: Grid::new(1, 1),
            mv_grid: Grid::new(1, 1),
            ref_planes: None,
            spare_planes: None,
            pad_y: Vec::new(),
            pad_u: Vec::new(),
            pad_v: Vec::new(),
            coeff_scratch: Vec::new(),
            last_qscale: cfg.qscale,
            intra_mbs_last: 0,
            last_key_frame: false,
            frames_since_i: 0,
        }
    }

    /// 把一帧编成 MP43 的**一个** I 帧位流。
    ///
    /// `frame` 是裁剪过的 YUV420P；内部会按宏块补齐（边缘复制）再编。
    pub fn encode_i_frame(&mut self, frame: &Frame) -> Result<Vec<u8>> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        if w == 0 || h == 0 || w % 2 != 0 || h % 2 != 0 {
            return Err(Error::Bad("尺寸必须是正的偶数（YUV420P）"));
        }
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let (pw, ph) = (mb_w * 16, mb_h * 16);

        // ---- 补齐到宏块对齐（边缘复制，和 MC 的边缘处理同思路）----
        // 尺寸本来对齐时直接借用输入帧，省掉整帧拷贝。
        let aligned = pw == w && ph == h;
        if !aligned {
            let (py, pu, pv) = (&mut self.pad_y, &mut self.pad_u, &mut self.pad_v);
            pad_planes_into(frame, pw, ph, py, pu, pv);
        }

        // ---- 逐块正向 DCT（qscale 要等看完系数极值才能定，所以先存下来）----
        let mut coeffs = std::mem::take(&mut self.coeff_scratch);
        coeffs.clear();
        coeffs.reserve(mb_w * mb_h * 6);
        let mut max_ac = 0i32;
        {
            let (y, u, v): (&[u8], &[u8], &[u8]) = if aligned {
                (&frame.y, &frame.u, &frame.v)
            } else {
                (&self.pad_y, &self.pad_u, &self.pad_v)
            };
            for mby in 0..mb_h {
                for mbx in 0..mb_w {
                    for n in 0..6usize {
                        let (plane, stride, px, py) = block_at(y, u, v, pw, mbx, mby, n);
                        let mut c = [0i32; 64];
                        fdct(&plane[py * stride + px..], stride, &mut c);
                        for k in 1..64 {
                            max_ac = max_ac.max(c[k].abs());
                        }
                        coeffs.push(c);
                    }
                }
            }
        }

        // ---- 定 qscale：保证量化后的 |level| 不会超出 8 位 escape ----
        let qscale = pick_qscale(self.cfg.qscale, max_ac);
        self.last_qscale = qscale;
        let q = qscale as i32;
        let qmul = q << 1;
        let qadd = (q - 1) | 1;
        let ac_quant = AcQuantizer::new(qmul, qadd);
        let y_dc_scale = tables::OLD_Y_DC_SCALE[qscale as usize] as i32;
        let c_dc_scale = tables::C_DC_SCALE[qscale as usize] as i32;
        let y_dc_div = DivRound::new(y_dc_scale);
        let c_dc_div = DivRound::new(c_dc_scale);

        // ---- 帧头（`ff_msmpeg4_encode_picture_header` 的 I 帧分支）----
        let mut wtr = BitWriter::new();
        wtr.put(0, 2); // pict_type - 1 = 0 → I
        wtr.put(qscale as u32, 5);
        // slice_code：slice_height == mb_height 时是 0x17（一个 slice 覆盖整帧）
        wtr.put(0x17, 5);
        code012(&mut wtr, self.cfg.rl_chroma_table_index);
        code012(&mut wtr, self.cfg.rl_table_index);
        wtr.put(self.cfg.dc_table_index as u32, 1);

        // ---- 表 ----
        let rl_luma = rl_table_cached(self.cfg.rl_table_index as usize)?;
        let rl_chroma = rl_table_cached(3 + self.cfg.rl_chroma_table_index as usize)?;
        let dc_vlc = &tables::DC[self.cfg.dc_table_index as usize][0];
        let dc_vlc_c = &tables::DC[self.cfg.dc_table_index as usize][1];
        let mb_intra_vlc = &tables::MB_INTRA;

        self.dc_luma = Grid::with_init(2 * mb_w, 2 * mb_h, 1024);
        self.dc_cb = Grid::with_init(mb_w, mb_h, 1024);
        self.dc_cr = Grid::with_init(mb_w, mb_h, 1024);
        self.coded = Grid::new(2 * mb_w, 2 * mb_h);

        // 重建缓冲：P 帧运动补偿参考的是**重建后**的帧，不是原图 ——
        // 有损编码里解码端只能拿到重建值，参考它才不会漂移。
        // 缓冲跨帧复用（每个像素都会被覆盖，不必清零）。
        let mut cur = match self.spare_planes.take() {
            Some(p) if p.pw == pw && p.ph == ph => p,
            _ => Planes::new(pw, ph),
        };

        // 系数缓冲跨宏块复用：每个块在写之前都会被完整赋值，不必每宏块重建。
        let mut qb = [[0i32; 64]; 6];
        // slice_height = mb_height → 只有第 0 行是片首行
        for mby in 0..mb_h {
            let first_slice_line = mby == 0;
            for mbx in 0..mb_w {
                let base = (mby * mb_w + mbx) * 6;

                // ---- 先量化，才知道 cbp ----
                let mut cbp = 0u32;
                for n in 0..6usize {
                    let luma = n < 4;
                    let dc_div = if luma { &y_dc_div } else { &c_dc_div };
                    let c = &coeffs[base + n];
                    let mut blk = [0i32; 64];
                    // DC 单独：level = round(F(0,0) / dc_scale)
                    blk[0] = dc_div.div_pos(c[0]);
                    // AC：反量化是 `level*qmul ± qadd`，反过来取最接近的那个 level
                    let mut has_ac = false;
                    for k in 1..64 {
                        let l = ac_quant.quantize(c[k]);
                        let l = l.clamp(-MAX_ESCAPE_LEVEL, MAX_ESCAPE_LEVEL);
                        blk[k] = l;
                        if l != 0 {
                            has_ac = true;
                        }
                    }
                    qb[n] = blk;
                    // cbp 的 bit n = 这个块**有 AC**（DC 无论如何都要传）
                    if has_ac {
                        cbp |= 1 << (5 - n);
                    }
                }

                // ---- MB 类型：帧内 + CBP 预测 ----
                let mut coded_cbp = cbp & 0x3;
                for i in 0..4usize {
                    let gx = 2 * mbx + (i & 1);
                    let gy = 2 * mby + (i >> 1);
                    let xy = self.coded.idx(gx, gy);
                    let a = self.coded.data[xy - 1];
                    let b = self.coded.data[xy - 1 - self.coded.w];
                    let c = self.coded.data[xy - self.coded.w];
                    let pred = coded_block_predict(a, b, c);
                    let val = (cbp >> (5 - i)) & 1;
                    self.coded.data[xy] = val as u8;
                    coded_cbp |= (val ^ pred as u32) << (5 - i);
                }
                let &[code, len] = mb_intra_vlc
                    .get(coded_cbp as usize)
                    .ok_or(Error::Bad("CBP 超出帧内 MB 类型表"))?;
                wtr.put(code, len);
                wtr.put(0, 1); // ac_pred = 0（我们不做 AC 预测）

                // ---- 6 个块：DC 一趟 + 帧内 AC（与 P 帧里的帧内宏块共用一个函数）----
                write_intra_blocks(
                    &mut wtr,
                    &mut self.dc_luma,
                    &mut self.dc_cb,
                    &mut self.dc_cr,
                    dc_vlc,
                    dc_vlc_c,
                    rl_luma,
                    rl_chroma,
                    &qb,
                    cbp,
                    mbx,
                    mby,
                    first_slice_line,
                    y_dc_scale,
                    c_dc_scale,
                )?;

                // ---- 重建（P 帧的参考）----
                // 帧内反量化：DC 乘 dc_scale，AC 是 level*qmul ± qadd，然后 idct_put。
                for n in 0..6usize {
                    let scale = if n < 4 { y_dc_scale } else { c_dc_scale };
                    let (plane, stride, _px, _py) = recon_at(&mut cur, n, mbx, mby);
                    let mut rb = [0i16; 64];
                    rb[0] = (qb[n][0] * scale) as i16;
                    for k in 1..64 {
                        rb[k] = dequant(qb[n][k], qmul, qadd);
                    }
                    idct_put(&mut rb, plane, stride);
                }
            }
        }

        self.spare_planes = self.ref_planes.replace(cur);
        self.coeff_scratch = coeffs;
        Ok(wtr.finish())
    }

    // ==================== P 帧 ====================

    /// 编一帧：第一帧是 I；之后按 `keyframe_interval` 周期性插 I，其余是 P。
    ///
    /// 编完看 `last_key_frame` —— 封装器要用它写载荷的关键帧位。
    pub fn encode_frame(&mut self, frame: &Frame) -> Result<Vec<u8>> {
        // 先把**当前帧**记进「距上个 I 帧多远」—— 否则间隔会整整多一帧。
        if self.ref_planes.is_some() {
            self.frames_since_i += 1;
        }
        let force_i = self.ref_planes.is_none()
            || (self.cfg.keyframe_interval > 0
                && self.frames_since_i >= self.cfg.keyframe_interval);
        let out = if force_i {
            self.encode_i_frame(frame)
        } else {
            self.encode_p_frame(frame)
        };
        self.last_key_frame = force_i;
        if force_i {
            self.frames_since_i = 0;
        }
        out
    }

    /// 编一帧 **P 帧**（帧间）。必须先编过一帧 I。
    ///
    /// 每个宏块做**帧内/帧间判决**：运动估计 + 帧间残差与「直接帧内编码」
    /// 都算一遍位数，取小的 —— 画面切换时残差大到帧间不划算，自动退回帧内。
    /// 残差为零且运动矢量为零时退化成 skip（1 位，永远最便宜）。
    ///
    /// 帧内宏块在 P 帧里的语法与 I 帧不同（见模块注释）：`MB_NON_INTRA[cbp]`
    /// （不加 64、不做 CBP 预测）+ 1 位 `ac_pred` + 帧内块语法；**不写 MV、
    /// 不动 MV 网格** —— 解码端留着初值 (0,0)，后面的中值预测按这个来。
    ///
    /// ⚠️ 半像素取整：P 帧用不用带舍入的插值由 `flipflop_rounding` 决定，而它只从
    /// I 帧尾部的 ext header 读。我们（与 ffmpeg 的编码器一样）**不写** ext header，
    /// 所以解码端恒得 `flipflop_rounding = 0` → P 帧恒用**带舍入**的插值。
    ///
    /// **qscale 自动抬高**（与 I 帧的 `pick_qscale` 同一个目标）：量化后的 |level|
    /// 超出 8 位 escape 会被截断 —— 截断是**一致**的质量损失（编解码两边用同一个
    /// 截断值，不会错位），但既然能避免就避免。P 帧的 max 系数要等整帧运动估计
    /// 完才知道，所以用「先编一遍、发现截断就按 `pick_qscale` 的公式抬高重编」
    /// —— ME 与 qscale 无关，截断也罕见，实践里最多重编一两次。
    pub fn encode_p_frame(&mut self, frame: &Frame) -> Result<Vec<u8>> {
        let mut q = self.cfg.qscale;
        // 每次尝试都读取同一份参考帧，并重新初始化 MV、DC 网格。
        // 只有被接纳的重建才成为下一帧的参考。
        loop {
            let (stream, reconstructed, clamped, max_coef) = self.encode_p_frame_at(frame, q)?;
            if !clamped || q >= 31 {
                self.spare_planes = self.ref_planes.replace(reconstructed);
                self.last_qscale = q;
                return Ok(stream);
            }
            self.spare_planes = Some(reconstructed);
            let need = ((max_coef as f64) / (2.0 * MAX_ESCAPE_LEVEL as f64)).ceil() as i64;
            q = q.max(need.clamp(1, 31) as u8);
        }
    }

    /// 在**指定 qscale** 下编一帧 P。
    /// 返回位流、重建帧、是否发生 level 截断以及参与量化的最大系数幅值。
    fn encode_p_frame_at(
        &mut self,
        frame: &Frame,
        q_target: u8,
    ) -> Result<(Vec<u8>, Planes, bool, i32)> {
        let w = frame.width as usize;
        let h = frame.height as usize;
        let mb_w = w.div_ceil(16);
        let mb_h = h.div_ceil(16);
        let (pw, ph) = (mb_w * 16, mb_h * 16);

        let refp = self
            .ref_planes
            .as_ref()
            .ok_or(Error::Bad("P 帧需要参考帧（先编一帧 I）"))?;
        if refp.pw != pw || refp.ph != ph {
            return Err(Error::Bad("参考帧尺寸与当前帧不一致"));
        }

        let aligned = pw == w && ph == h;
        if !aligned {
            let (py, pu, pv) = (&mut self.pad_y, &mut self.pad_u, &mut self.pad_v);
            pad_planes_into(frame, pw, ph, py, pu, pv);
        }
        let (y, u, v): (&[u8], &[u8], &[u8]) = if aligned {
            (&frame.y, &frame.u, &frame.v)
        } else {
            (&self.pad_y, &self.pad_u, &self.pad_v)
        };

        let q = q_target as i32;
        let qmul = q << 1;
        let qadd = (q - 1) | 1;
        let ac_quant = AcQuantizer::new(qmul, qadd);
        // P 帧里帧内宏块的 DC 缩放（与 I 帧/解码端同表：亮度用 OLD 表）。
        let y_dc_scale = tables::OLD_Y_DC_SCALE[q_target as usize] as i32;
        let c_dc_scale = tables::C_DC_SCALE[q_target as usize] as i32;
        let y_dc_div = DivRound::new(y_dc_scale);
        let c_dc_div = DivRound::new(c_dc_scale);

        let rl_inter = rl_table_cached(3 + self.cfg.rl_table_index as usize)?;
        // P 帧里的帧内宏块：亮度用帧内表（下标即 `rl_table_index`），色度用
        // `3 + rl_table_index`（P 帧头只写一个下标，解码端 `rl_chroma_table_index`
        // 直接抄它 —— 见 `msmpeg4dec.c` 的 P 分支）。
        let rl_intra_luma = rl_table_cached(self.cfg.rl_table_index as usize)?;
        let mb_non_intra_vlc = &tables::MB_NON_INTRA;
        let dc_vlc = &tables::DC[self.cfg.dc_table_index as usize][0];
        let dc_vlc_c = &tables::DC[self.cfg.dc_table_index as usize][1];
        let mv_tab = MvIndex::get(self.cfg.mv_table_index as usize);

        // P 帧恒用带舍入的插值，理由见上面的函数注释。
        let no_rounding = false;

        let mut cur = match self.spare_planes.take() {
            Some(p) if p.pw == pw && p.ph == ph => p,
            _ => Planes::new(pw, ph),
        };
        self.mv_grid = Grid::new(mb_w, mb_h);
        // **DC 网格每帧重置 1024**（与解码端同款：P 帧里帧内宏块的 DC 预测
        // 从这张网格读 —— 不重置会把上一帧的 DC 带进来，预测全偏）。
        self.dc_luma = Grid::with_init(2 * mb_w, 2 * mb_h, 1024);
        self.dc_cb = Grid::with_init(mb_w, mb_h, 1024);
        self.dc_cr = Grid::with_init(mb_w, mb_h, 1024);

        // 帧内路径的**位数下限**：MB 类型（cbp=0 的码）+ 1 位 ac_pred + 6 个全 0 的
        // DC 码。帧间路径比这还便宜时，帧内不可能赢，直接跳过评估。
        let mb0_len = mb_non_intra_vlc[0][1];
        let dc0_len = dc_vlc[0][1];
        // 速度档：放大 `intra_floor` → 只有帧间明显更贵时才去试帧内（少试 = 快）。
        // speed 0 → ×1（默认、逐字节不变）、1 → ×2、2 及以上 → **永不试**（usize::MAX）。
        // 注：实测「×2/×4」在真样本上几乎不改变判决（帧间代价远大于这个 floor），
        // 只有「永不试」才真的省下帧内那一趟。
        let intra_floor = match self.cfg.speed {
            0 => mb0_len as usize + 1 + 6 * dc0_len as usize,
            1 => (mb0_len as usize + 1 + 6 * dc0_len as usize) * 2,
            _ => usize::MAX,
        };

        let mut wtr = BitWriter::new();
        wtr.put(1, 2); // pict_type - 1 = 1 → P
        wtr.put(q_target as u32, 5);
        wtr.put(u32::from(self.cfg.use_skip_mb_code), 1);
        code012(&mut wtr, self.cfg.rl_table_index);
        wtr.put(self.cfg.dc_table_index as u32, 1);
        wtr.put(self.cfg.mv_table_index as u32, 1);

        let mut intra_count = 0usize;
        // 帧内试编的 scratch 写入器：按宏块复用（`rewind` 清空），省掉每宏块一次分配。
        let mut w_i = BitWriter::new();
        let w_i_empty = w_i.mark();
        // level 截断追踪：`clamped` = 本次尝试里任何量化后的 level 被夹到 ±127；
        // `max_coef` = 走量化器的系数最大幅值 —— 重编时按 `pick_qscale` 的公式
        // 用它直接跳到够用的 qscale。
        let mut clamped = false;
        let mut max_coef = 0i32;
        // 系数缓冲跨宏块复用（清一次 1.5KB 而不是每宏块一次）；
        // cbp 位为 0 的块不会被位流/重建读取，可以留着上一宏块的旧值。
        let mut qb = [[0i32; 64]; 6];
        let mut qb_intra = [[0i32; 64]; 6];
        for mby in 0..mb_h {
            let first_slice_line = mby == 0;
            for mbx in 0..mb_w {
                // ---- 运动估计 + MC 预测 ----
                let pred = pred_motion(&self.mv_grid, mbx, mby, first_slice_line);
                let mv = motion_estimate(refp, &y, pw, mbx, mby, pred, no_rounding);
                // ---- 运动补偿**只做一次**：直接铺进重建平面 `cur` ----
                //
                // 旧版先把预测搬到 `pred16`/`predu`/`predv` 算残差，稍后再 `mc_mb`
                // 往 `cur` 铺一遍 —— 同一份插值（含边缘复制）算了两遍。
                // 现在残差直接从 `cur` 读：`res = 源 − 预测` 与原来逐位相同，
                // 而帧内路径赢了会 `idct_put` **覆盖**整块，所以早铺没有副作用。
                mc_mb(&mut cur, refp, mbx, mby, mv, no_rounding);

                // ---- 帧间路径：残差 → 正向 DCT → 量化 → cbp ----
                let mut cbp = 0u32;
                for n in 0..6usize {
                    let mut res = [0i32; 64];
                    let mut diff_or = 0u8;
                    if n < 4 {
                        let ox = mbx * 16 + (n & 1) * 8;
                        let oy = mby * 16 + (n >> 1) * 8;
                        // 按行切好切片再迭代：每行只查一次边界，内层是纯乘加，
                        // 编译器能向量化。逐下标写法每轮要做两次边界检查。
                        for r in 0..8usize {
                            let base = (oy + r) * pw + ox;
                            let src = &y[base..base + 8];
                            let prd = &cur.y[base..base + 8];
                            for (o, (&s, &d)) in res[r * 8..r * 8 + 8]
                                .iter_mut()
                                .zip(src.iter().zip(prd.iter()))
                            {
                                *o = s as i32 - d as i32;
                                diff_or |= s ^ d;
                            }
                        }
                    } else {
                        let cw = pw / 2;
                        let (plane, prd) = if n == 4 { (&u, &cur.u) } else { (&v, &cur.v) };
                        for r in 0..8usize {
                            let base = (mby * 8 + r) * cw + mbx * 8;
                            let src = &plane[base..base + 8];
                            let pre = &prd[base..base + 8];
                            for (o, (&s, &d)) in res[r * 8..r * 8 + 8]
                                .iter_mut()
                                .zip(src.iter().zip(pre.iter()))
                            {
                                *o = s as i32 - d as i32;
                                diff_or |= s ^ d;
                            }
                        }
                    }
                    // 残差全零的块：DCT 与量化都给全零系数，直接跳过两趟。
                    // `qb[n]` 初值就是零，`clamped`/`max_coef`/cbp 都不受影响。
                    if diff_or == 0 {
                        continue;
                    }
                    let mut coef = [0i32; 64];
                    fdct_i(&res, 8, &mut coef);
                    let mut blk = [0i32; 64];
                    let mut has = false;
                    for k in 0..64usize {
                        let l_raw = ac_quant.quantize(coef[k]);
                        let l = l_raw.clamp(-MAX_ESCAPE_LEVEL, MAX_ESCAPE_LEVEL);
                        if l != l_raw {
                            clamped = true;
                        }
                        if coef[k].abs() > max_coef {
                            max_coef = coef[k].abs();
                        }
                        blk[k] = l;
                        if l != 0 {
                            has = true;
                        }
                    }
                    qb[n] = blk;
                    // 帧间的 cbp：**有任何系数**（含 DC）就置位 —— 帧间没有单独的 DC 一趟
                    if has {
                        cbp |= 1 << (5 - n);
                    }
                }

                // ---- skip：没有残差且不动（1 位，两条路径都赢不了它）----
                if self.cfg.use_skip_mb_code && cbp == 0 && mv == (0, 0) {
                    wtr.put(1, 1);
                    let g = self.mv_grid.idx(mbx, mby);
                    self.mv_grid.data[g] = (0, 0);
                    // MC 已经铺进 `cur` 了（上面那一次），这里不用再来一遍。
                    continue;
                }

                // ---- 帧间路径的位流：直接写进正式位流（先记回退点）----
                //
                // 帧间是绝大多数宏块的赢家，所以不再写进临时缓冲再 `append` 一遍；
                // 帧间若输给帧内，回退到这个点再接上 `w_i`。
                if self.cfg.use_skip_mb_code {
                    wtr.put(0, 1); // mb coded
                }
                let mark = wtr.mark();
                let inter_base = mark.bit_pos();
                let &[code, len] = mb_non_intra_vlc
                    .get((cbp + 64) as usize)
                    .ok_or(Error::Bad("CBP 超出帧间 MB 类型表"))?;
                wtr.put(code, len);
                mv_tab.write(&mut wtr, mv.0 - pred.0, mv.1 - pred.1)?;
                for n in 0..6usize {
                    // cbp 位没置 = 该块全零系数（`write_ac` 扫完也会直接返回）。
                    if cbp & (1 << (5 - n)) != 0 {
                        write_ac(&mut wtr, rl_inter, &qb[n], false, 1);
                    }
                }
                let inter_len = wtr.bit_pos() - inter_base;

                // ---- 帧内路径：原始像素（不是残差）→ fdct → 量化 ----
                //
                // 只有真的去试帧内时才建 `qb_intra`（绝大多数宏块不试，省每宏块
                // 1.5KB 的清零）；试赢了就地重建并 `continue`，不走帧间路径。
                if inter_len > intra_floor {
                    let mut cbp_intra = 0u32;
                    for n in 0..6usize {
                        let luma = n < 4;
                        let dc_div = if luma { &y_dc_div } else { &c_dc_div };
                        let (plane, stride, px, py) = block_at(y, u, v, pw, mbx, mby, n);
                        let mut coef = [0i32; 64];
                        fdct(&plane[py * stride + px..], stride, &mut coef);
                        let mut blk = [0i32; 64];
                        blk[0] = dc_div.div_pos(coef[0]);
                        let mut has_ac = false;
                        for k in 1..64usize {
                            let l_raw = ac_quant.quantize(coef[k]);
                            let l = l_raw.clamp(-MAX_ESCAPE_LEVEL, MAX_ESCAPE_LEVEL);
                            if l != l_raw {
                                clamped = true;
                            }
                            if coef[k].abs() > max_coef {
                                max_coef = coef[k].abs();
                            }
                            blk[k] = l;
                            if l != 0 {
                                has_ac = true;
                            }
                        }
                        qb_intra[n] = blk;
                        // 帧内的 cbp bit 只表示「有 AC」（DC 无论如何都要传）
                        if has_ac {
                            cbp_intra |= 1 << (5 - n);
                        }
                    }

                    // scratch 写一遍：DC 网格会被写，先拍快照，输了再还原。
                    let snap = DcSnap::take(
                        &self.dc_luma,
                        &self.dc_cb,
                        &self.dc_cr,
                        mbx,
                        mby,
                    );
                    w_i.rewind(w_i_empty);
                    let &[code, len] = mb_non_intra_vlc
                        .get(cbp_intra as usize)
                        .ok_or(Error::Bad("CBP 超出 MB 类型表（帧内）"))?;
                    w_i.put(code, len);
                    w_i.put(0, 1); // ac_pred = 0（我们不做 AC 预测）
                    write_intra_blocks(
                        &mut w_i,
                        &mut self.dc_luma,
                        &mut self.dc_cb,
                        &mut self.dc_cr,
                        dc_vlc,
                        dc_vlc_c,
                        rl_intra_luma,
                        rl_inter,
                        &qb_intra,
                        cbp_intra,
                        mbx,
                        mby,
                        first_slice_line,
                        y_dc_scale,
                        c_dc_scale,
                    )?;
                    if w_i.bit_pos() < inter_len {
                        // DC 网格的更新在 scratch 里已经发生 —— 帧内赢了，保留它。
                        intra_count += 1;
                        wtr.rewind(mark);
                        wtr.append(&w_i);
                        // 重建：帧内 = 反量化后 idct_put **覆盖**
                        for n in 0..6usize {
                            let (plane, stride, _px, _py) = recon_at(&mut cur, n, mbx, mby);
                            let mut rb = [0i16; 64];
                            let scale = if n < 4 { y_dc_scale } else { c_dc_scale };
                            rb[0] = (qb_intra[n][0] * scale) as i16;
                            for k in 1..64usize {
                                rb[k] = dequant(qb_intra[n][k], qmul, qadd);
                            }
                            idct_put(&mut rb, plane, stride);
                        }
                        continue;
                    }
                    snap.restore(&mut self.dc_luma, &mut self.dc_cb, &mut self.dc_cr);
                }

                // ---- 帧间：位流已经在 `wtr` 里，不用再搬一遍 ----
                // 帧间才写 MV 网格；帧内宏块留着 (0,0)（与解码端一致）。
                let g = self.mv_grid.idx(mbx, mby);
                self.mv_grid.data[g] = mv;
                // 只在 CBP 标出的块上叠残差，其余块保留 MC 预测。
                for (n, block) in qb.iter().enumerate() {
                    if cbp & (1 << (5 - n)) == 0 {
                        continue;
                    }
                    let (plane, stride, _px, _py) = recon_at(&mut cur, n, mbx, mby);
                    let mut rb = [0i16; 64];
                    for k in 0..64usize {
                        rb[k] = dequant(block[k], qmul, qadd);
                    }
                    idct_add(&mut rb, plane, stride);
                }
            }
        }

        self.intra_mbs_last = intra_count;
        Ok((wtr.finish(), cur, clamped, max_coef))
    }
}

/// 帧内/帧间判决用的 DC 网格快照：帧内路径先写进临时位流，网格也被顺手更新；
/// 输了就靠它还原。只拍**当前宏块会写的那 6 个槽**（亮度 4 + 色度 2）。
struct DcSnap {
    luma: [(usize, i16); 4],
    cb: (usize, i16),
    cr: (usize, i16),
}

impl DcSnap {
    fn take(
        dc_luma: &Grid<i16>,
        dc_cb: &Grid<i16>,
        dc_cr: &Grid<i16>,
        mbx: usize,
        mby: usize,
    ) -> Self {
        let mut luma = [(0usize, 0i16); 4];
        for (i, slot) in luma.iter_mut().enumerate() {
            let gx = 2 * mbx + (i & 1);
            let gy = 2 * mby + (i >> 1);
            let xy = dc_luma.idx(gx, gy);
            *slot = (xy, dc_luma.data[xy]);
        }
        let xy = dc_cb.idx(mbx, mby);
        let cb = (xy, dc_cb.data[xy]);
        let xy = dc_cr.idx(mbx, mby);
        let cr = (xy, dc_cr.data[xy]);
        Self { luma, cb, cr }
    }

    fn restore(&self, dc_luma: &mut Grid<i16>, dc_cb: &mut Grid<i16>, dc_cr: &mut Grid<i16>) {
        for (xy, v) in &self.luma {
            dc_luma.data[*xy] = *v;
        }
        dc_cb.data[self.cb.0] = self.cb.1;
        dc_cr.data[self.cr.0] = self.cr.1;
    }
}

/// 帧内 6 块的位流：逐块 DC 一趟（读网格做预测、写回 `total * scale`）+ 帧内 AC。
///
/// I 帧与 P 帧里的帧内宏块**共用这一个函数** —— DC 预测是跨宏块的有状态逻辑，
/// 写两份一定会漂。与 `frame.rs` 解码端的帧内块语法逐位对称：
/// 预测比较用 `<=`、缩放用**截断**除法、片首行且 `n` 的 bit1 为 0 时上/右上取 1024。
#[allow(clippy::too_many_arguments)]
fn write_intra_blocks(
    w: &mut BitWriter,
    dc_luma: &mut Grid<i16>,
    dc_cb: &mut Grid<i16>,
    dc_cr: &mut Grid<i16>,
    dc_vlc: &[[u32; 2]],
    dc_vlc_c: &[[u32; 2]],
    rl_luma: &RlTable,
    rl_chroma: &RlTable,
    qb: &[[i32; 64]; 6],
    cbp: u32,
    mbx: usize,
    mby: usize,
    first_slice_line: bool,
    y_dc_scale: i32,
    c_dc_scale: i32,
) -> Result<()> {
    for n in 0..6usize {
        let luma = n < 4;
        let scale = if luma { y_dc_scale } else { c_dc_scale };
        let (dc_grid, dcv, rl) = if luma {
            (&mut *dc_luma, dc_vlc, rl_luma)
        } else if n == 4 {
            (&mut *dc_cb, dc_vlc_c, rl_chroma)
        } else {
            (&mut *dc_cr, dc_vlc_c, rl_chroma)
        };
        let (gx, gy) = if luma {
            (2 * mbx + (n & 1), 2 * mby + (n >> 1))
        } else {
            (mbx, mby)
        };
        let xy = dc_grid.idx(gx, gy);

        let mut a = dc_grid.data[xy - 1] as i32;
        let mut b = dc_grid.data[xy - 1 - dc_grid.w] as i32;
        let mut c = dc_grid.data[xy - dc_grid.w] as i32;
        if first_slice_line && (n & 2) == 0 {
            b = 1024;
            c = 1024;
        }
        // ⚠️ **必须走解码端同一份**（`dc_unscale`）—— 它分两条路：`scale == 8` 是
        // C 的 `/`（向零取整），其余是 `FASTDIV`（对负数**向下取整**）。
        // 编码器自己写一份「看起来一样」的除法，只要哪边改了就会**静默**漂 ——
        // 重建帧与解码器差 1，整条 P 帧链跟着跑偏。
        a = dc_unscale(a, scale);
        b = dc_unscale(b, scale);
        c = dc_unscale(c, scale);
        let (pred, _dir) = dc_predict(a, b, c, Version::V3);

        let total = qb[n][0];
        dc_grid.data[xy] = (total * scale) as i16;
        write_dc(w, dcv, total - pred);
        // cbp 位为 0 = 该块没有 AC，`write_ac` 扫完也会直接返回。
        if cbp & (1 << (5 - n)) != 0 {
            write_ac(w, rl, &qb[n], true, 0);
        }
    }
    Ok(())
}

/// 当前帧**重建**平面上第 `n` 个块的 `(平面切片, 行距, x, y)`。
fn recon_at(cur: &mut Planes, n: usize, mbx: usize, mby: usize) -> (&mut [u8], usize, usize, usize) {
    let pw = cur.pw;
    if n < 4 {
        let px = mbx * 16 + (n & 1) * 8;
        let py = mby * 16 + (n >> 1) * 8;
        let at = py * pw + px;
        (&mut cur.y[at..], pw, px, py)
    } else if n == 4 {
        let at = mby * 8 * (pw / 2) + mbx * 8;
        (&mut cur.u[at..], pw / 2, mbx * 8, mby * 8)
    } else {
        let at = mby * 8 * (pw / 2) + mbx * 8;
        (&mut cur.v[at..], pw / 2, mbx * 8, mby * 8)
    }
}

/// 反量化（帧内 AC 与帧间通用）：`level > 0 → level*qmul + qadd`，反之减。
fn dequant(level: i32, qmul: i32, qadd: i32) -> i16 {
    if level > 0 {
        (level * qmul + qadd) as i16
    } else if level < 0 {
        (level * qmul - qadd) as i16
    } else {
        0
    }
}

/// 运动矢量的反查表：`(dx+32) << 6 | (dy+32)` → 符号下标。
///
/// 解码表给的是「符号 → (x, y) 偏移（偏 +32）」，编码要反过来：把 1099 个真值
/// 铺进一张 64×64 的表，没铺到的格子就是 escape（差分用 6+6 位明文补）。
struct MvIndex {
    table: Vec<u16>,
    code: &'static [u16],
    len: &'static [u8],
}

impl MvIndex {
    fn get(index: usize) -> &'static Self {
        static TABLES: [OnceLock<MvIndex>; 2] = [const { OnceLock::new() }; 2];
        let index = usize::from(index != 0);
        TABLES[index].get_or_init(|| Self::new(index))
    }

    fn new(mv_table_index: usize) -> Self {
        let (code, len, xs, ys) = if mv_table_index == 0 {
            (
                &tables::MV0_CODE[..],
                &tables::MV0_LEN[..],
                &tables::MV0_X[..],
                &tables::MV0_Y[..],
            )
        } else {
            (
                &tables::MV1_CODE[..],
                &tables::MV1_LEN[..],
                &tables::MV1_X[..],
                &tables::MV1_Y[..],
            )
        };
        let mut table = vec![MV_ESCAPE as u16; 64 * 64];
        for i in 0..xs.len() {
            table[(xs[i] as usize) << 6 | ys[i] as usize] = i as u16;
        }
        Self { table, code, len }
    }

    /// 写一个运动矢量**差分**（相对预测值，半像素单位）。
    ///
    /// 先按这个格式的怪规矩回绕（不是真正的模 64），再加 32 落进 `[0,63]` 查表；
    /// 查不到就是 escape，后面明文写 6+6 位。
    fn write(&self, w: &mut BitWriter, dx: i32, dy: i32) -> Result<()> {
        let mut mx = dx;
        let mut my = dy;
        if mx <= -64 {
            mx += 64;
        } else if mx >= 64 {
            mx -= 64;
        }
        if my <= -64 {
            my += 64;
        } else if my >= 64 {
            my -= 64;
        }
        let mx = mx + 32;
        let my = my + 32;
        if !(0..64).contains(&mx) || !(0..64).contains(&my) {
            return Err(Error::Bad("运动矢量差分超出可表示范围"));
        }
        let code = self.table[(mx as usize) << 6 | my as usize] as usize;
        w.put(u32::from(self.code[code]), u32::from(self.len[code]));
        if code == MV_ESCAPE {
            w.put(mx as u32, 6);
            w.put(my as u32, 6);
        }
        Ok(())
    }
}

/// 运动估计：整像素方形粗搜（围绕 (0,0) 与预测的整像素位置各 ±4）+ 半像素细化。
///
/// SAD 一律「先把预测块搬进临时缓冲再比」—— 这样估计用的插值与真正 MC 的
/// **完全一致**，残差才不会对得上号却解出别的东西。
/// 返回半像素单位的 MV，并保证它与预测的差能被 MV 编码表示。
fn motion_estimate(
    refp: &Planes,
    cur_y: &[u8],
    cstride: usize,
    mbx: usize,
    mby: usize,
    pred: (i32, i32),
    no_rounding: bool,
) -> (i32, i32) {
    let (pw, ph) = (refp.pw, refp.ph);
    let ox = mbx * 16;
    let oy = mby * 16;

    let mut cur = [0u8; 256];
    // 逐行拷贝（每行 16 字节正好是 `copy_from_slice`）—— 值不变，少一层带边界检查的内层循环。
    for r in 0..16usize {
        cur[r * 16..r * 16 + 16]
            .copy_from_slice(&cur_y[(oy + r) * cstride + ox..(oy + r) * cstride + ox + 16]);
    }
    let mut tmp = [0u8; 256];
    // `cap` = 当前最优：**超过它就没必要算完**（调用方只做 `s < best` 比较，
    // 所以提前退出返回 `cap` 与算完再比等价）。一个宏块要评 150+ 个候选，
    // 绝大多数在前几行就注定输了 —— 这一条是运动估计里最便宜的那笔收益。
    // ⚠️ **候选一生成就夹进「相对预测可编码」的范围**（不是评 SAD 时才夹）。
    // 两种错法都踩过：不夹 → 搜索（尤其带时间预测之后）会走到远处、按没夹过的 MV 比出「最优」，
    // 而写进位流的是夹过的那个（720p 那份 PSNR 掉 12 dB）；
    // 只在 `sad_of` 里夹 → `best` 存的还是没夹的候选，交出去直接报
    // 「运动矢量差分超出可表示范围」。
    // 两个约束**同时**要满足，而且是「取交集」不是「先后各夹一次」：
    //   1) 差分 `mv − pred` 在 ±31 内 —— 位流能表示（编码端就是对**差分**回绕的）；
    //   2) **绝对值**在 (−64, 64) 内 —— ⚠️ 解码端 `decode_motion` 是对 `dx + pred` 回绕的
    //      （`frame.rs` 里那个「怪规矩」），超出这个范围它会把 MV 改写成**另一个值**。
    // 只夹 1) 的话，|MV| ≥ 64（32 像素）时编解码就分叉：误差顺着 MV 预测网格**扇开**。
    // 这个坑是加时间预测（能走到远处）才暴露的 —— 实测 720p 那份样本 PSNR 掉 12 dB，
    // 坏宏块聚成一个从 (26,62) 向右下扩散的扇形。交集一定非空（`d = 0` 即 `mv = pred` 总可行）。
    // 上下界只取决于预测值，提前算好；每候选省一次 max/min。
    let lo_x = (-63).max(pred.0 - MV_DIFF_MAX);
    let hi_x = 63.min(pred.0 + MV_DIFF_MAX);
    let lo_y = (-63).max(pred.1 - MV_DIFF_MAX);
    let hi_y = 63.min(pred.1 + MV_DIFF_MAX);
    let clamp2 = |mv: (i32, i32)| -> (i32, i32) {
        (mv.0.clamp(lo_x, hi_x), mv.1.clamp(lo_y, hi_y))
    };
    let mut sad_of = |mv: (i32, i32), cap: u32| -> u32 {
        // 插值与 SAD **融合**（共享内核 `sad_luma16`）：省掉「先 `mc_luma16` 搬进
        // 缓冲、再读出来求和」的两趟内存流量。公式与 `mc_luma16` 逐字相同 → 值逐位相同。
        let p = mc_params(mbx, mby, mv, pw, ph);
        sad_luma16_capped(&cur, refp, &p, no_rounding, &mut tmp, cap)
    };

    // 初始候选也得夹（零 MV 本身可能超出「相对预测可编码」的范围 —— 起点没夹过就漏了）。
    let mut best = clamp2((0i32, 0i32));
    let mut best_sad = sad_of(best, u32::MAX);
    if best_sad == 0 {
        return best;
    }
    // ---- 三层搜索：宽范围粗搜 → 逐级细化 ----
    //
    // 旧版是「两个中心各 ±4 **半像素**（= ±2 像素）全密搜」+ ±1 半像素细化 ——
    // **窄而密**。真样本里 MV 经常打到窗口边缘（(0,6) 这种 3 像素的位移很常见），
    // 那个窗口本身就在限制质量。
    //
    // 现在：先按 2 像素步长搜 ±4 像素（够得着更远的运动），再按半像素步长在
    // ±1.5 像素内细化，最后 ±1 半像素收尾。候选数与旧版相当，实测三份样本
    // **都快 6–8%**、PSNR 持平或更好、体积整体 −4.4%（单样本最差 +5%）。
    //
    // 两个中心重叠时**跳过**落在第一个盒子里的候选。旧版用一个 `HashSet` 去重 ——
    // 实测那一个 `HashSet` 就占了整条 `.wmv` 链路的 **12%**，现在只要两次区间比较。
    // ---- 粗搜：**区域（菱形）搜索**，不是固定网格 ----
    //
    // 旧版是「两个中心各一个 2 像素网格 × ±4 像素」= 最多 50 个候选，而且范围**钉死**在
    // ±4 像素。现在从预测点出发按 2 像素步长走菱形（每次 4 个点），走到不再改善为止：
    // 候选数少一半以上，**够得着的范围反而没有上限**（能一直走出去）。
    //
    // 起点两个：`(0,0)` 与空间预测（中值）。先评起点本身，再各自走菱形。
    // 两个起点：零、空间预测（中值，**缩一半** —— 与旧版一致）。
    //
    // ⚠️ 试过加**第三个起点：时间预测**（上一帧同位置的 MV，EPZS 的做法）—— 撤掉了：
    // 修好下面的 MV 夹之后它不再崩（那份样本 49.94 对 49.92），但**速度忽好忽坏**
    // （六份样本 0.874~1.161×，三份更慢），只换来体积 −0.39% —— 我们要的是速度，不值。
    let centers = [(0i32, 0i32), (pred.0 >> 1, pred.1 >> 1)];
    // `converged`：当前 `best` 的 4 个 2 像素邻点都刚在同一个 `best_sad` 下评过且没赢。
    // 这时再走同一个菱形是纯重复（同样的候选、同样的上限，必然还是不赢）。
    let mut converged = false;
    for (i, c) in centers.into_iter().enumerate() {
        if i > 0 && centers[..i].contains(&c) {
            continue; // 起点重合时别走两遍
        }
        let c = clamp2(c);
        // `c == best` 时结果必是 `best_sad`（同一个候选、上限不高于精确值），省一次 SAD。
        let s = if c == best { best_sad } else { sad_of(c, best_sad) };
        if s < best_sad {
            best_sad = s;
            best = c;
            converged = false;
        }
        if converged {
            continue;
        }
        // 菱形：每次只看上下左右四个 2 像素步长的点，谁最好就从谁继续走。
        let mut cur = best;
        let mut stopped = false;
        for _ in 0..DIAMOND_STEPS {
            let base = cur;
            let mut improved = false;
            for (dx, dy) in [(2i32, 0i32), (-2, 0), (0, 2), (0, -2)] {
                let cand = clamp2((base.0 + dx, base.1 + dy));
                if cand == best {
                    continue;
                }
                let s = sad_of(cand, best_sad);
                if s < best_sad {
                    best_sad = s;
                    best = cand;
                    improved = true;
                }
            }
            if !improved {
                stopped = true;
                break;
            }
            cur = best;
        }
        converged = stopped;
    }
    // 细化一：**八邻域步进**（半像素步长 2 = 1 像素粒度），走到不再改善。
    //
    // 原来是最优周围 ±1.5 像素的一个 4×4 固定网格（16 个候选）。改成八邻域步进：
    // 候选更少，而且**覆盖对角线**（4 邻域菱形不覆盖 (±2,±2)，那正是固定网格多出来的那几个）。
    if !converged {
        let mut cur = best;
        for _ in 0..DIAMOND_STEPS {
            let base = cur;
            let mut improved = false;
            for (dx, dy) in [(2i32, 0i32), (-2, 0), (0, 2), (0, -2)] {
                let cand = clamp2((base.0 + dx, base.1 + dy));
                if cand == best {
                    continue;
                }
                let s = sad_of(cand, best_sad);
                if s < best_sad {
                    best_sad = s;
                    best = cand;
                    improved = true;
                }
            }
            if !improved {
                break;
            }
            cur = best;
        }
    }
    // 细化二：±0.5 像素收尾
    let base = best;
    for dy in -1..=1i32 {
        for dx in -1..=1i32 {
            let cand = clamp2((base.0 + dx, base.1 + dy));
            if cand == best || cand == base {
                continue;
            }
            let s = sad_of(cand, best_sad);
            if s < best_sad {
                best_sad = s;
                best = cand;
            }
        }
    }

    // `best` 里的 MV 早就夹过了（`sad_of` 里那一步），这里只是原样交出去。
    best
}

/// 菱形搜索最多走几步（每步 2 像素）—— 上限只是防跑飞，实际都在「不再改善」处就停。
const DIAMOND_STEPS: usize = 8;

/// 补齐到宏块对齐的 YUV420P 平面（边缘复制），写进可复用的缓冲。
fn pad_planes_into(
    frame: &Frame,
    pw: usize,
    ph: usize,
    out_y: &mut Vec<u8>,
    out_u: &mut Vec<u8>,
    out_v: &mut Vec<u8>,
) {
    let (w, h) = (frame.width as usize, frame.height as usize);
    // 逐行 `copy_from_slice` + 只把**右边那一列**补成最后一列像素 ——
    // 值与原版逐像素 `min()` 完全相同（`c.min(sw-1)` 对 c ≥ sw 就是 `sw-1`），
    // 但内层不再是带 `min` 的标量循环，是一行 memcpy。
    let pad = |src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize, out: &mut Vec<u8>| {
        let need = dw * dh;
        if out.len() != need {
            out.resize(need, 0);
        }
        // 尺寸本来就是 16 的倍数时（常见：1280×720 / 1920×1080）不需要补边，
        // 整平面一次拷贝；逐行 memcpy 会为每一行付一次调用开销。
        if dw == sw && dh == sh {
            out.copy_from_slice(src);
            return;
        }
        for r in 0..dh {
            let sr = r.min(sh - 1);
            let row = &mut out[r * dw..(r + 1) * dw];
            row[..sw].copy_from_slice(&src[sr * sw..sr * sw + sw]);
            if dw > sw {
                row[sw..].fill(src[sr * sw + sw - 1]);
            }
        }
    };
    pad(&frame.y, w, h, pw, ph, out_y);
    pad(&frame.u, w / 2, h / 2, pw / 2, ph / 2, out_u);
    pad(&frame.v, w / 2, h / 2, pw / 2, ph / 2, out_v);
}

/// 宏块里第 `n` 个块在平面上的 `(平面, 行距, x, y)`。
#[allow(clippy::type_complexity)]
fn block_at<'a>(
    y: &'a [u8],
    u: &'a [u8],
    v: &'a [u8],
    pw: usize,
    mbx: usize,
    mby: usize,
    n: usize,
) -> (&'a [u8], usize, usize, usize) {
    if n < 4 {
        (y, pw, mbx * 16 + (n & 1) * 8, mby * 16 + (n >> 1) * 8)
    } else if n == 4 {
        (u, pw / 2, mbx * 8, mby * 8)
    } else {
        (v, pw / 2, mbx * 8, mby * 8)
    }
}

/// 取整除法（`b > 0`，`a` 可负）—— 四舍五入、远离零。只给测试当参照。
#[cfg(test)]
fn div_round(a: i32, b: i32) -> i32 {
    debug_assert!(b > 0);
    if a >= 0 {
        (a + b / 2) / b
    } else {
        -((-a + b / 2) / b)
    }
}

/// 帧内 DC 的四舍五入除法（`b > 0`，被除数 ≥ 0）。
/// 倒数乘法替掉 sdiv：`a + b/2` 最大约 2060、`b` 在 8..=39，穷举验证与 `/` 逐值相同。
struct DivRound {
    half: u32,
    reciprocal: u64,
}

impl DivRound {
    fn new(b: i32) -> Self {
        Self {
            half: (b / 2) as u32,
            reciprocal: (1u64 << 32).div_ceil(b as u64),
        }
    }

    #[inline]
    fn div_pos(&self, a: i32) -> i32 {
        let numerator = u64::from(a as u32 + self.half);
        ((numerator * self.reciprocal) >> 32) as i32
    }
}

/// 帧内 AC 和帧间系数共用的量化参数，每次编码一帧时计算一次。
struct AcQuantizer {
    reciprocal: u64,
    bias: u32,
}

impl AcQuantizer {
    fn new(qmul: i32, qadd: i32) -> Self {
        Self {
            reciprocal: (1u64 << 32).div_ceil(qmul as u64),
            bias: (qmul / 2 - qadd) as u32,
        }
    }

    #[inline]
    fn quantize(&self, coefficient: i32) -> i32 {
        // |f| <= qadd 时两种公式都给零。其余情况把四舍五入的 qmul/2 合并进偏移。
        // 倒数乘法在 n*qmul < 2^32 时精确。8 位像素或残差的 8×8 DCT 系数远小于此界。
        let numerator = u64::from(coefficient.unsigned_abs() + self.bias);
        let level = ((numerator * self.reciprocal) >> 32) as i32;
        if coefficient < 0 { -level } else { level }
    }
}

/// 保证量化后的 AC level 不超 8 位 escape：`|level| ≈ |F| / (2*qscale) ≤ 127`。
fn pick_qscale(requested: u8, max_ac: i32) -> u8 {
    let need = (max_ac as f64 / (2.0 * MAX_ESCAPE_LEVEL as f64)).ceil() as i64;
    let q = (requested as i64).max(need).clamp(1, 31);
    q as u8
}

/// `ff_msmpeg4_code012`：0 → `0`；1 → `10`；2 → `11`。
fn code012(w: &mut BitWriter, n: u8) {
    if n == 0 {
        w.put(0, 1);
    } else {
        w.put(1, 1);
        w.put(u32::from(n >= 2), 1);
    }
}

/// `msmpeg4_encode_dc`：符号 + 可选 escape + 符号位。
fn write_dc(w: &mut BitWriter, dc_vlc: &[[u32; 2]], level: i32) {
    let sign = u32::from(level < 0);
    let a = level.abs();
    let code = a.min(DC_MAX);
    if let Some(&[c, n]) = dc_vlc.get(code as usize) {
        w.put(c, n);
    }
    if code == DC_MAX {
        w.put(a as u32, 8);
    }
    if a != 0 {
        w.put(sign, 1);
    }
}

/// 一个块的 AC 部分：三种 escape 按语法逐位写。
fn write_ac(w: &mut BitWriter, rl: &RlTable, block: &[i32; 64], intra: bool, run_diff: i32) {
    let start = if intra { 1 } else { 0 };
    // 反向找最后一个非零：4 个扫描位一组先看按位或，尾部大段零时分支数降到 1/4。
    let mut i = 64usize;
    let mut last_index = None;
    while i >= start + 4 {
        let i0 = i - 1;
        let i1 = i - 2;
        let i2 = i - 3;
        let i3 = i - 4;
        let any = block[(ZIGZAG[i0] & 63) as usize]
            | block[(ZIGZAG[i1] & 63) as usize]
            | block[(ZIGZAG[i2] & 63) as usize]
            | block[(ZIGZAG[i3] & 63) as usize];
        if any != 0 {
            last_index = Some(if block[(ZIGZAG[i0] & 63) as usize] != 0 {
                i0
            } else if block[(ZIGZAG[i1] & 63) as usize] != 0 {
                i1
            } else if block[(ZIGZAG[i2] & 63) as usize] != 0 {
                i2
            } else {
                i3
            });
            break;
        }
        i -= 4;
    }
    if last_index.is_none() {
        while i > start {
            i -= 1;
            if block[(ZIGZAG[i] & 63) as usize] != 0 {
                last_index = Some(i);
                break;
            }
        }
    }
    let last_index = match last_index {
        Some(i) => i,
        None => return,
    };
    let esc = rl.escape_symbol();
    let mut last_non_zero = start as i32 - 1;

    for i in start..=last_index {
        let level = block[ZIGZAG[i] as usize];
        if level == 0 {
            continue;
        }
        let run = (i as i32 - last_non_zero - 1) as usize;
        let last = i == last_index;
        let sign = u32::from(level < 0);
        let lvl = level.abs();

        let code = rl.index_of(usize::from(last), run, lvl);
        if code != esc {
            if let Some((c, n)) = rl.code_len(code) {
                w.put(c, n);
            }
            w.put(sign, 1);
        } else {
            // 先写 escape 码
            if let Some((c, n)) = rl.code_len(esc) {
                w.put(c, n);
            }
            // 第一 escape：level 减掉该 (last,run) 的上界后还能在表里找到
            let level1 = lvl - rl.max_level_at(usize::from(last), run);
            let mut done = false;
            if level1 >= 1 {
                let c1 = rl.index_of(usize::from(last), run, level1);
                if c1 != esc {
                    w.put(1, 1);
                    if let Some((c, n)) = rl.code_len(c1) {
                        w.put(c, n);
                    }
                    w.put(sign, 1);
                    done = true;
                }
            }
            if !done {
                w.put(0, 1); // escape 的第一位 = 0
                // 第二 escape：run 减掉该 (last,level) 的上界后还能在表里找到
                let mut second = None;
                if lvl <= 63 {
                    let run1 = run as i32 - rl.max_run_at(usize::from(last), lvl) - run_diff;
                    if run1 >= 0 {
                        let c2 = rl.index_of(usize::from(last), run1 as usize, lvl);
                        if c2 != esc {
                            second = Some(c2);
                        }
                    }
                }
                match second {
                    Some(c2) => {
                        w.put(1, 1);
                        if let Some((c, n)) = rl.code_len(c2) {
                            w.put(c, n);
                        }
                        w.put(sign, 1);
                    }
                    None => {
                        // 第三 escape：last(1) + run(6) + level(8 位有符号)
                        w.put(0, 1);
                        w.put(u32::from(last), 1);
                        w.put(run as u32, 6);
                        w.put_signed(level, 8);
                    }
                }
            }
        }
        last_non_zero = i as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_inverts_the_decoder_dequant() {
        // 解码：level>0 → level*qmul+qadd；level<0 → level*qmul-qadd；level==0 → 0
        for q in 1..=31i32 {
            let (qmul, qadd) = (q << 1, (q - 1) | 1);
            let ac_quant = AcQuantizer::new(qmul, qadd);
            for f in -(1 << 13)..=1 << 13 {
                let l = ac_quant.quantize(f);
                let exact = div_round(f.abs() - qadd, qmul).max(0) * f.signum();
                assert_eq!(l, exact, "q={q} f={f}");
                let back = if l > 0 {
                    l * qmul + qadd
                } else if l < 0 {
                    l * qmul - qadd
                } else {
                    0
                };
                // 最优 level 的重建误差不该超过一个量化步长
                assert!(
                    (back - f).abs() <= qmul,
                    "q={q} f={f} level={l} 重建={back} 误差太大"
                );
            }
        }
    }

    #[test]
    fn pick_qscale_keeps_levels_in_range() {
        assert_eq!(pick_qscale(1, 0), 1);
        assert_eq!(pick_qscale(8, 100), 8);
        // |F|=254*8=2032 → 至少要 qscale=8 才能压到 127 以内
        assert_eq!(pick_qscale(1, 254 * 8), 8);
        assert_eq!(pick_qscale(1, i32::MAX), 31);
    }
}
