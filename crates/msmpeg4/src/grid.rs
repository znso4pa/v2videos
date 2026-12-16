//! 一条「每块一格、带 1 格边框」的状态网格。
//!
//! 编解码都要用：DC 预测、AC 预测、编码块图、运动矢量，都是这种形状 ——
//! 带一圈边框就省掉了到处判边界。`idx(gx, gy)` 里 `gx`/`gy` 可以是「宏块坐标」，
//! 取左邻就是 `xy - 1`、上邻 `xy - w`、右上 `xy - w + 1`。
//!
//! 边框的值由调用方定：DC 预测要 **1024**（不是 0），运动矢量要 0。

/// 一条块级的 DC/AC 预测状态网格（带 1 格边框，方便取左/上邻居）。
#[derive(Debug, Clone)]
pub(crate) struct Grid<T> {
    pub(crate) w: usize,
    pub(crate) data: Vec<T>,
}

impl<T> Default for Grid<T> {
    fn default() -> Self {
        Self {
            w: 0,
            data: Vec::new(),
        }
    }
}

impl<T: Copy + Default> Grid<T> {
    pub(crate) fn new(w: usize, h: usize) -> Self {
        Self::with_init(w, h, T::default())
    }
    pub(crate) fn with_init(w: usize, h: usize, init: T) -> Self {
        Self {
            w: w + 2,
            data: vec![init; (w + 2) * (h + 2)],
        }
    }
    /// 复用已有缓冲重设尺寸与初值（省每帧一次分配）。
    pub(crate) fn reset(&mut self, w: usize, h: usize, init: T) {
        self.w = w + 2;
        let len = (w + 2) * (h + 2);
        if self.data.len() != len {
            self.data.resize(len, init);
        }
        self.data.fill(init);
    }
    pub(crate) fn idx(&self, gx: usize, gy: usize) -> usize {
        (gy + 1) * self.w + (gx + 1)
    }
}

/// 带「本帧是否写过」标记的网格 —— 给 AC 预测用。
///
/// 旧做法每帧 `fill(0)` 整张 `AcVal` 网格（一个 720p 帧约 720 KB），但大多数帧
/// 根本没有任何 `ac_pred` 块（真样本里是 0），那些初始化全是白写。
/// 现在只清 `valid`（每格 1 字节，约 23 KB），读邻居时未写过的格子直接给默认零值 ——
/// 与「整网格清零再逐块写」**逐位等价**。
#[derive(Debug, Clone)]
pub(crate) struct MaskedGrid<T> {
    pub(crate) w: usize,
    pub(crate) data: Vec<T>,
    pub(crate) valid: Vec<u8>,
}

impl<T> Default for MaskedGrid<T> {
    fn default() -> Self {
        Self {
            w: 0,
            data: Vec::new(),
            valid: Vec::new(),
        }
    }
}

impl<T: Copy + Default> MaskedGrid<T> {
    pub(crate) fn reset(&mut self, w: usize, h: usize) {
        self.w = w + 2;
        let len = (w + 2) * (h + 2);
        if self.data.len() != len {
            self.data.resize(len, T::default());
            self.valid.resize(len, 0);
        }
        self.valid.fill(0);
    }
    #[inline]
    pub(crate) fn get_or_default(&self, xy: usize) -> T {
        if self.valid[xy] != 0 {
            self.data[xy]
        } else {
            T::default()
        }
    }
    #[inline]
    pub(crate) fn slot_mut(&mut self, xy: usize) -> &mut T {
        self.valid[xy] = 1;
        &mut self.data[xy]
    }
}
