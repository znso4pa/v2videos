//! v2video 的转码核心：**解封装 → 解码 → 编码 → 封装**。
//!
//! 命令行（`main.rs`）只是它的壳；这里能被测试直接调用，也能被别的程序当库用。
//!
//! ## 现状
//!
//! - 输入：**ASF（`.wmv`）/ AVI（`.avi`）/ MP4 / Ogg（`.ogg`）** —— 容器按魔数自动认。
//!   视频轨认 **MP42 / MP43 / WMV1 / WMV2 / WMV3 / mp4v / avc1（仅硬件）**；
//!   音频轨认 **WMA / AAC-LC / MP3 / Vorbis / 16 位 PCM**。别的会明确报
//!   `Unsupported`，不猜、不静默跳过。
//! - 输出：**三种容器**（`ConvertOptions::format`）
//!
//!   | | 视频 | 音频 |
//!   |---|---|---|
//!   | `OutputFormat::Asf`（`.wmv`） | MP43 **重编码** | WMA **直通**（载荷原样搬） |
//!   | `OutputFormat::Mp4`（`.mp4`） | **MPEG-4 Part 2** 重编码（`v2v-mp4v`） | WMA / MP3 / Vorbis **解码** → AAC 或 PCM |
//!   | `OutputFormat::Wav`（`.wav`） | **没有视频** | 解码成 PCM16（抽轨） |
//!
//! ⚠️ **`.wav` 是唯一不要求视频轨的路**。这不是「顺手加的」：`.ogg` 里通常只有
//! 音频，而 `.wmv` / `.mp4` 两条路都要视频轨（要写 VOL / 定帧率），于是 Vorbis
//! 解码器即使写对了也一条路都走不通。抽轨是「解码器能出声」最短的那条链。
//!
//! ## `.mp4` 那条路为什么必须重编码
//!
//! 不是因为「想换个编码器」，而是**没得选**：MP4 / 3GP 容器不收 MP43
//! （`mp4`/`3gp`/`3g2` 三个 muxer 都报 `codec not currently supported in container`），
//! `mov` 收但是单向街 —— 写出来的东西 ffmpeg 自己读不回来。所以视频必须过一遍
//! MPEG-4 Part 2 编码器（见 `crates/mp4v`）。
//!
//! 音频那边不用写编码器：**PCM（`sowt`）** 塞进 `isom` 品牌的文件里 ffmpeg 读得好好的
//! （见 `crates/v2v-mp4` 的模块文档）。代价是文件变大（44.1 kHz 立体声约 176 KB/s）。
//!
//! ## `.mp4` 的校验为什么是「未实现」
//!
//! `verify` 的做法是「把编出来的码流解回来和源帧比 PSNR」。`.wmv` 那条路接了，
//! 因为我们自己就有 MP43 解码器；`.mp4` 这条路**没接** —— 注意不是「没有解码器」：
//! `v2v-mp4v` 的 `decode` 早就在了（`open_video_decoder` 就认 `mp4v`），只是 CLI 还
//! 没把产物解回来比 PSNR。所以 `psnr_db` 是 `None`，报告里显示「未实现」。
//!
//! 这不是「没测」：编码器的正确性由 `crates/mp4v/tests/ffmpeg_roundtrip.rs` 钉着
//! （ffmpeg 解得开、PSNR 与 ffmpeg 自己的 mpeg4 编码器同档、`esds` 里的 VOL 完整）。
//! 只是那条判据需要 ffmpeg，不能进 CLI 的运行时。

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

pub use v2v_asf::{AsfDemuxer, AsfMuxer, StreamKind, VideoStreamInfo};
pub use v2v_avi::AviDemuxer;
pub use v2v_container::{fourcc_string, AudioFormat, Sample};
pub use v2v_msmpeg4::{Decoder, Encoder, EncoderConfig, Version};
use v2v_kernel::mc::Frame;

/// `v2v bench`：把测量写成 TSV，可选对着基线卡回归。
///
/// 它是**唯一**往 `bench/baseline/` 写文件的地方，也是唯一读 `--check` 的地方。
/// 各 crate 自己的 bench（`vc1/tests/decode_bench.rs` 那些）不依赖这个模块 ——
/// 它们只需要 `v2v-bench` 那个格式库，不需要把整个转码器拖进来。
pub mod bench;

/// 无损剪切 / 拼接：只搬样本，不解码、不重编码。
pub mod lossless;
pub use lossless::{concat, trim, ConcatReport, TrimReport};

/// 扫描器：递归扫目录，**只读头部**，说出哪些能转、能转成什么。
pub mod scan;
pub use scan::{format_table, format_tsv, scan, ScanEntry, Verdict};

/// RIFF/WAVE 头 —— `OutputFormat::Wav` 用，只写不读。
mod wav;

/// 认 FourCC → 版本，**只放逐像素对账过的版本进来**。
///
/// ⚠️ 解码器内部已经认五种版本，但经过**逐帧对 ffmpeg 逐像素 0 差**验证的只有：
///
/// | 版本 | 状态 |
/// |---|---|
/// | `MP43`（V3） | ✅ 多份真样本逐帧 0 差 |
/// | `WMV1` | ✅ 四份真样本逐帧 0 差 |
/// | `WMV2` | ✅ 三份真样本逐帧 0 差（含 `mspel` / ABT / 环路滤波那些分支） |
/// | `MP42`（V2） | ✅ 自造样本逐帧 0 差（`crates/msmpeg4/tests/v2.rs`，扫了 q=2/6/10/15 四档 —— 低 qscale 分不出 DC 缩放表，必须带高档） |
/// | `MP41`（V1） | ❌ 代码分支在，但**没有可造的流**（ffmpeg 只有 `msmpeg4v2`/`msmpeg4v3` 编码器，没有 v1），拿不到对账样本 |
///
/// `WMV3` 不走这里 —— 它不是 MS-MPEG-4 的版本，是**另一套骨架**（`v2v-vc1`），
/// 见 [`open_video_decoder`]。
///
/// 宁可明确拒绝，也不能静默产出错误画面 —— 那比不支持糟得多。
fn verified_version(fourcc: u32) -> Result<Version, Error> {
    match Version::from_fourcc(fourcc) {
        Some(v @ (Version::V2 | Version::V3 | Version::Wmv1 | Version::Wmv2)) => Ok(v),
        _ => Err(Error::Unsupported(format!(
            "输入视频是 {}，本工具目前只解 MP42 / MP43 / WMV1 / WMV2 / WMV3 / mp4v（MP41 没有可对账的样本，暂不支持）",
            v2v_asf::fourcc_string(fourcc)
        ))),
    }
}

/// 按版本建解码器。
///
/// ⚠️ **WMV2 要 `extradata`** —— 它的能力位（`mspel` / `abt` / `j_type` …）不在位流里，
/// 只在容器的编解码器私有数据里。别的版本只用 FourCC 就够。
fn make_decoder(version: Version, extra: &[u8]) -> Result<Decoder, Error> {
    Ok(match version {
        Version::Wmv2 => Decoder::with_wmv2(extra)?,
        _ => Decoder::with_version(version),
    })
}

/// MP43 的 FourCC（`.wmv` 输出用的编码）。
pub const MP43: u32 = u32::from_le_bytes(*b"MP43");

/// MPEG-4 Part 2 的四个别名（见 [`open_video_decoder`]）。
const FMP4: u32 = u32::from_le_bytes(*b"FMP4");
const MP4V: u32 = u32::from_le_bytes(*b"mp4v");
const DIVX: u32 = u32::from_le_bytes(*b"DIVX");
const XVID: u32 = u32::from_le_bytes(*b"XVID");

/// WMV3（VC-1）的 FourCC —— **只做输入**，不做出编码。
///
/// 不是因为不想：ffmpeg 里根本没有 VC-1 编码器，本仓也没有可对账的 oracle。
pub const WMV3: u32 = u32::from_le_bytes(*b"WMV3");

/// H.264 的 sample entry FourCC（MP4 的 `avc1`）。`extra` 是 avcC。
const AVC1: u32 = u32::from_le_bytes(*b"avc1");

/// MPEG-1/2 的**合成** FourCC。
///
/// MPEG program stream 里视频轨没有 FourCC，只有流号（`0xE0..=0xEF`）—— 但本文件
/// 的管线是按「`VideoTrack.fourcc` → 解码器」分派的，`VideoSource` 的实现要往里
/// 填一个值。这里自己造一个：`mpg2` 不是任何真实 FourCC，不会和别的容器撞上，
/// 而 [`fourcc_string`] 会把它渲染成 `mpg2`（扫描器/日志里可读）。
///
/// 它与真实 FourCC 的区别只在「从哪来」，之后完全一样：进 [`classify_video`]，
/// 走同一条分派。
pub const MPEG12: u32 = u32::from_le_bytes(*b"mpg2");

/// 输入视频解码器。
///
/// 存在的理由：VC-1 与 MS-MPEG-4 **不是同一套骨架**（帧头、宏块层、变换、MC 全不同），
/// 没法共用一个实现；但**下游只认一种形状** —— 所以这里只做「出口归一」：
/// 两种解码器都吐 `v2v_kernel::mc::Frame`（已裁到显示尺寸的 YUV420P），
/// 编码器与封装器一行都不用改。
///
/// ⚠️ **不要**为了「省一次拷贝」让下游认 `v2v_vc1::Frame` —— 那会把 VC-1 的类型
/// 漏进 MP43 / mp4v 的编码路径，等于让编码器知道输入是什么编解码器。
pub enum VideoDecoder {
    /// MP43 / WMV1 / WMV2。
    Msmpeg4(Decoder),
    /// VC-1（WMV3）。
    Vc1(v2v_vc1::Decoder),
    /// MPEG-4 Part 2（`mp4v`）—— I / P、H.263 量化。
    Mp4v(v2v_mp4v::Decoder),
    /// H.264 —— 只有 macOS 的**硬件**解码器（VideoToolbox）。
    ///
    /// 它与上面三个的形状不一样：**异步 + 重排**，见 [`H264HwDecoder`]。
    #[cfg(target_os = "macos")]
    H264Hw(H264HwDecoder),
    /// MPEG-1/2（program stream 里的视频轨）。
    ///
    /// 它与上面四个的形状也不一样：**解码序 ≠ 显示序**，喂进去一张 picture
    /// 可能一帧都吐不出来（B 帧要等后面的参考帧），也可能一次吐出整个 GOP。
    /// 那套「一段一段摊平」的逻辑住在 `v2v_mpeg12::picture::PictureDecoder`，
    /// 与播放器共用同一份实现。
    Mpeg12(v2v_mpeg12::picture::PictureDecoder),
}

/// H.264 硬件解码器 + **重排缓冲**。
///
/// ## 为什么必须重排
///
/// VT 交出来的是**解码顺序**，不是显示顺序（实测：一段 60 帧、`-bf 3` 的流，
/// 出帧的 pts 序列不是升序）。拿它直接往编码器里灌，得到的文件「能放、
/// 帧数也对」，只是画面顺序错 —— 最难发现的那种错。
///
/// ## 缓冲多深
///
/// **16 帧** = H.264 允许的最大重排深度（VUI 的 `max_num_reorder_frames` 上限，
/// 也是 DPB 尺寸的上限）。攒到 17 帧才吐最小的那个，就保证了「不会有更小的
/// 在后面」。
///
/// 万一真有比 16 还深的重排（不合规的流），吐出来的 pts 会倒退 —— 那种情况
/// **明确报错**，不产出一个顺序错的文件。
#[cfg(target_os = "macos")]
pub struct H264HwDecoder {
    d: v2v_android::vt::VideoToolboxDecoder,
    /// 已解出、还没定序的帧（按 pts 取最小）。
    buf: Vec<(i64, Frame)>,
    /// 上一个**交出去**的 pts（毫秒）—— 用来抓「重排深度超限」。
    last_out: Option<i64>,
}

/// H.264 重排深度上限（见 [`H264HwDecoder`]）。
#[cfg(target_os = "macos")]
const REORDER_MAX: usize = 16;

#[cfg(target_os = "macos")]
impl H264HwDecoder {
    fn new(avcc: &[u8]) -> Result<Self, Error> {
        let d = v2v_android::vt::VideoToolboxDecoder::open(avcc)
            .map_err(|e| Error::Unsupported(format!("H.264 硬件解码会话建不起来：{e}")))?;
        Ok(Self {
            d,
            buf: Vec::with_capacity(REORDER_MAX + 1),
            last_out: None,
        })
    }

    /// 把缓冲里「已经能定序」的帧按 pts 升序交出去。
    fn drain(&mut self, force: bool) -> Result<Vec<(Frame, i64)>, Error> {
        let mut out = Vec::new();
        while !self.buf.is_empty() && (force || self.buf.len() > REORDER_MAX) {
            // 缓冲最多 17 项，每次线性取最小就够（排序反而更慢）。
            let mut best = 0;
            for i in 1..self.buf.len() {
                if self.buf[i].0 < self.buf[best].0 {
                    best = i;
                }
            }
            let (pts_ms, f) = self.buf.swap_remove(best);
            if let Some(prev) = self.last_out {
                if pts_ms <= prev {
                    return Err(Error::Unsupported(format!(
                        "H.264 的出帧顺序在 {} ms 处倒退（上一个 {} ms）—— 这段流的重排深度超过 \
                         {REORDER_MAX} 帧，本工具的重排缓冲不够，宁可报错也不产出顺序错的文件",
                        pts_ms, prev
                    )));
                }
            }
            self.last_out = Some(pts_ms);
            out.push((f, pts_ms));
        }
        Ok(out)
    }
}

impl VideoDecoder {
    /// 解一个样本，返回**显示顺序**的帧（可能 0 帧，也可能多帧）与各自的 pts（毫秒）。
    ///
    /// 为什么不是「一帧进一帧出」：H.264 的硬件解码器是异步的、还会重排 ——
    /// 喂进去的这一包可能一帧都出不来（要等后面的参考帧），也可能一次吐出好几帧。
    /// 软件解码器（MP43 / VC-1 / mp4v）没有这个问题，恒返回一帧。
    ///
    /// `pts_ms` 只有 H.264 那条路用得上（VT 靠它定显示顺序）；别的一包一帧，
    /// 原样把它带回去。
    pub fn decode(
        &mut self,
        data: &[u8],
        w: u32,
        h: u32,
        pts_ms: i64,
    ) -> Result<Vec<(Frame, i64)>, Error> {
        match self {
            Self::Msmpeg4(d) => Ok(vec![(d.decode(data, w, h)?, pts_ms)]),
            Self::Vc1(d) => {
                d.decode_frame(data)?;
                let f = d.frame();
                Ok(vec![(
                    Frame {
                        width: f.width,
                        height: f.height,
                        y: f.y,
                        u: f.u,
                        v: f.v,
                    },
                    pts_ms,
                )])
            }
            Self::Mp4v(d) => Ok(vec![(d.decode(data)?, pts_ms)]),
            Self::Mpeg12(d) => {
                // `data` 是**一张 picture 的 ES**（含起始码）—— `MpegSource` 一个样本
                // 给一张。图像头要在这里再解析一次：`Sample` 只装字节，装不下头。
                let units = v2v_mpeg12::split_units(data);
                let Some((_, payload)) = units.iter().find(|(code, _)| *code == 0x00) else {
                    return Err(Error::Unsupported(
                        "这个样本里没有 picture start code（MPEG-PS 的包被切坏了？）".into(),
                    ));
                };
                let header = v2v_mpeg12::PictureHeader::parse(payload).ok_or_else(|| {
                    Error::Unsupported("picture header 解析失败（不是 MPEG-1/2？）".into())
                })?;
                let got = d
                    .push(header, data)
                    .map_err(|e| Error::Unsupported(format!("MPEG 解码失败：{e:?}")))?;
                // 解码序里 B 帧排在参考帧后面 —— 这一张往往**一帧都吐不出来**，
                // 也可能把整个 GOP 一次摊平。所以是 Vec 不是 Option。
                Ok(mpeg12_frames(got))
            }
            #[cfg(target_os = "macos")]
            Self::H264Hw(hw) => {
                let got = hw
                    .d
                    .feed(data, pts_ms * 1000)
                    .map_err(|e| Error::Hw(e.to_string()))?;
                for f in got {
                    hw.buf.push((
                        f.pts_us.div_euclid(1000),
                        Frame {
                            width: f.width,
                            height: f.height,
                            y: f.y,
                            u: f.u,
                            v: f.v,
                        },
                    ));
                }
                hw.drain(false)
            }
        }
    }

    /// 样本喂完了：把解码器里剩下的帧全部取出来（按显示顺序）。
    ///
    /// 软件解码器上恒为空 —— 它们没有延迟帧。H.264 那条路**必须**调：
    /// 重排缓冲在 EOF 时还压着最多 [`REORDER_MAX`] 帧，不排空就整块丢。
    /// 实测（90 帧的样本）**少了 16 帧**，90 → 74，而且不报任何错。
    ///
    /// ⚠️ 这里面有两件事，别混为一谈：① 排空**我们自己的**重排缓冲 —— 上面那个
    /// 90→74 就是它；② 调 VT 的 `VTDecompressionSessionCompleteFrames` ——
    /// **这一条的必要性没验过**（实测不调也能拿到全部帧，见 `crates/v2v-android`
    /// 的 `vt.rs`）。留着是按 VT 协议（销毁会话前要等异步帧回来）。
    pub fn flush(&mut self) -> Result<Vec<(Frame, i64)>, Error> {
        match self {
            #[cfg(target_os = "macos")]
            Self::H264Hw(hw) => {
                let got = hw.d
                    .flush()
                    .map_err(|e| Error::Hw(e.to_string()))?;
                for f in got {
                    hw.buf.push((
                        f.pts_us.div_euclid(1000),
                        Frame {
                            width: f.width,
                            height: f.height,
                            y: f.y,
                            u: f.u,
                            v: f.v,
                        },
                    ));
                }
                hw.drain(true)
            }
            // ⚠️ MPEG-1/2 **必须**调：最后一个 GOP 还压在里面（没有下一个 I 帧来
            // 触发摊平）。不排空就整块丢 —— 与 H.264 那条 90→74 是同一类坑。
            Self::Mpeg12(d) => {
                let got = d
                    .finish()
                    .map_err(|e| Error::Unsupported(format!("MPEG 解码失败：{e:?}")))?;
                Ok(mpeg12_frames(got))
            }
            _ => Ok(Vec::new()),
        }
    }
}

/// [`v2v_mpeg12::picture::DecodedFrame`] → 管线认识的 `(Frame, pts_ms)`。
///
/// 那边的 `Frame` 已经裁到**可见高度**（`truncate_visible`），所以这里的
/// `width` / `height` 与平面长度是自洽的。
fn mpeg12_frames(got: Vec<v2v_mpeg12::picture::DecodedFrame>) -> Vec<(Frame, i64)> {
    got.into_iter()
        .map(|f| {
            (
                Frame {
                    width: f.frame.width,
                    height: f.frame.height,
                    y: f.frame.y,
                    u: f.frame.u,
                    v: f.frame.v,
                },
                f.pts_ms,
            )
        })
        .collect()
}

/// 「这个 FourCC 走哪个解码器」—— 全仓**唯一**一张输入编码表。
///
/// 存在的理由：扫描器（[`scan`]）要在**不解码**的前提下说「这个文件我们能转」，
/// 而 [`open_video_decoder`] 要真的把解码器建起来。两处各写一份白名单，迟早会漂，
/// 而「扫描说能转、转的时候报不支持」是最难查的一类不一致 —— 它不报错，只是白等。
/// 所以两边都查这一张：**能进这里 = 真能建**。
enum InputCodec {
    /// MPEG-4 Part 2（`mp4v` / `FMP4` / `DIVX` / `XVID` 四个别名同一条语法）。
    Mp4v,
    /// VC-1（`WMV3`）。
    Vc1,
    /// H.264（`avc1`）—— 只有 macOS 的硬件路径。
    ///
    /// 非 macOS 上这个变体**永远不会被构造**（[`classify_video`] 直接报不支持），
    /// 但 [`input_codec_name`] 的 `match` 还得列出它 —— 于是 `dead_code` 会认为它
    /// 没人用过。这不是死代码，是「这个平台上没这条腿」。
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    H264,
    /// MS-MPEG-4（MP42 / MP43 / WMV1 / WMV2）。
    Msmpeg4(Version),
    /// MPEG-1/2（program stream 里的视频轨；合成 FourCC [`MPEG12`]）。
    Mpeg12,
}

/// 非 macOS 上 `avc1` 的拒绝理由 —— [`classify_video`] 与 [`open_video_decoder`]
/// 共用这一份，免得两处文案漂成两种说法。
#[cfg(not(target_os = "macos"))]
const NO_H264: &str =
    "H.264 解码目前只有 macOS 的硬件路径（VideoToolbox）；这个平台上没有可用的解码器";

/// FourCC → 解码器类别。认不出（或这个平台上没有解码器）就明确报错。
fn classify_video(fourcc: u32) -> Result<InputCodec, Error> {
    // MPEG-1/2 用**我们自己造的** FourCC（见 [`MPEG12`]）—— 它只会由
    // [`MpegSource`] 填进来，别的容器不会给出这个值。
    if fourcc == MPEG12 {
        return Ok(InputCodec::Mpeg12);
    }
    // MPEG-4 Part 2 的 FourCC 有一堆别名：AVI 里 ffmpeg 写 `FMP4`，MP4 里是 `mp4v`，
    // DivX / Xvid 编码器写 `DIVX` / `XVID` —— 都是同一条语法，交给同一个解码器。
    if matches!(fourcc, FMP4 | MP4V | DIVX | XVID) {
        return Ok(InputCodec::Mp4v);
    }
    if fourcc == WMV3 {
        return Ok(InputCodec::Vc1);
    }
    if fourcc == AVC1 {
        // H.264 **只有硬件解码器**（macOS VideoToolbox）。别处明确报不支持 ——
        // 纯 Rust 的 H.264 解码器没有计划（README「还没做（解码侧）」）。
        #[cfg(target_os = "macos")]
        return Ok(InputCodec::H264);
        #[cfg(not(target_os = "macos"))]
        return Err(Error::Unsupported(NO_H264.into()));
    }
    Ok(InputCodec::Msmpeg4(verified_version(fourcc)?))
}

/// 输入编码的显示名；`None` = 我们解不了。
///
/// 给扫描器用 —— 与 [`classify_video`] 查同一张表，所以不会出现
/// 「扫描器说有名字、建解码器时说不支持」。
pub fn input_codec_name(fourcc: u32) -> Option<&'static str> {
    match classify_video(fourcc) {
        Ok(InputCodec::Mp4v) => Some("mp4v"),
        Ok(InputCodec::Vc1) => Some("WMV3"),
        Ok(InputCodec::H264) => Some("H.264"),
        Ok(InputCodec::Mpeg12) => Some("MPEG-1/2"),
        Ok(InputCodec::Msmpeg4(v)) => Some(v.name()),
        Err(_) => None,
    }
}

/// 按 FourCC 建解码器。`extra` 是容器的编解码器私有数据，`w` / `h` 是显示尺寸。
///
/// 认哪个 FourCC 由 [`classify_video`] 决定（扫描器查的是同一张表）；这里只负责
/// 「照类别把解码器建起来」。
fn open_video_decoder(fourcc: u32, extra: &[u8], w: u32, h: u32) -> Result<VideoDecoder, Error> {
    match classify_video(fourcc)? {
        InputCodec::Mp4v => {
            // ⚠️ **extradata 可能是空的**：AVI 的 `strf` 常只有 40 字节，ffmpeg 把 VOL
            // 写在第一个样本的 VOP 前面。所以拿不到 VOL 时不报错，改成「等流里的 VOL」
            // —— 第一个样本到了自然就配上尺寸了（`Decoder::new_from_stream`）。
            match v2v_mp4v::Vol::parse(extra) {
                Ok(vol) => {
                    let dec = v2v_mp4v::Decoder::new(vol)
                        .map_err(|e| Error::Unsupported(format!("mp4v 解码器建不起来：{e}")))?;
                    Ok(VideoDecoder::Mp4v(dec))
                }
                Err(_) => Ok(VideoDecoder::Mp4v(v2v_mp4v::Decoder::new_from_stream())),
            }
        }
        InputCodec::Vc1 => {
            let seq = v2v_vc1::SeqHeader::parse(extra)
                .map_err(|e| Error::Unsupported(format!("VC-1 序列头解析失败：{e}")))?;
            let dec = v2v_vc1::Decoder::new(seq, w, h)
                .map_err(|e| Error::Unsupported(format!("VC-1 解码器建不起来：{e}")))?;
            Ok(VideoDecoder::Vc1(dec))
        }
        // 非 macOS 上 [`classify_video`] 根本不会给出 `H264`（它直接报不支持），
        // 但 `match` 仍要穷尽所有变体 —— 那边这个分支只是把同一句拒绝理由再说一遍。
        InputCodec::H264 => {
            #[cfg(target_os = "macos")]
            {
                if extra.is_empty() {
                    return Err(Error::Unsupported(
                        "H.264 输入缺 avcC（MP4 的 `avcC` box 没解出来？）".into(),
                    ));
                }
                Ok(VideoDecoder::H264Hw(H264HwDecoder::new(extra)?))
            }
            #[cfg(not(target_os = "macos"))]
            Err(Error::Unsupported(NO_H264.into()))
        }
        InputCodec::Msmpeg4(version) => Ok(VideoDecoder::Msmpeg4(make_decoder(version, extra)?)),
        InputCodec::Mpeg12 => {
            // `extra` 是 sequence header 那一小段 ES（[`MpegSource`] 在打开时切出来的）。
            let sequence = mpeg12_sequence(extra)?;
            // ⚠️ **这里恒用 1**，不接 `--threads`。
            //
            // `--threads` 的文档语义是「**编码**线程数」。把它顺手接到解码上，实测
            // 是负优化：500 帧 720×576 上 `--threads 4` 比 1 **慢 26%**
            // （2.40 → 3.02 s user）。原因是 MPEG-1/2 的切片并行本身只有 1.5×，
            // 而它每帧要 spawn 一次、还多拷两趟整帧 —— 在「解码只占这条链路三成」
            // 的场景下，那些开销比并行省下来的多。
            //
            // 真要开，得先有独立开关 + 先把切片并行的扩展性做上去（见 TODO），
            // 别偷偷借编码的线程数。
            Ok(VideoDecoder::Mpeg12(
                v2v_mpeg12::picture::PictureDecoder::new(sequence, 1),
            ))
        }
    }
}

/// 从 `extra`（sequence header 那一小段 ES）里把 [`SequenceHeader`] 解出来。
///
/// ⚠️ **MPEG-2 的序列扩展必须一起应用**：`SequenceHeader::parse` 只认
/// sequence header 本身，帧率扩展 / 色度格式 / 隔行这些都在后面的
/// `sequence extension`（起始码 `0xB5`）里。不应用的话会把 MPEG-2 当 MPEG-1 解
/// —— 表选错、色度格式错，输出「看着像那么回事」但对不上。
fn mpeg12_sequence(extra: &[u8]) -> Result<v2v_mpeg12::SequenceHeader, Error> {
    let units = v2v_mpeg12::split_units(extra);
    let mut sequence = units
        .iter()
        .find(|(code, _)| *code == 0xB3)
        .and_then(|(_, payload)| v2v_mpeg12::SequenceHeader::parse(payload))
        .ok_or_else(|| Error::Unsupported("MPEG 视频流里没有 sequence header".into()))?;
    sequence.mpeg2 = v2v_mpeg12::has_sequence_extension(extra);
    if sequence.mpeg2 {
        if let Some(ext) = units
            .iter()
            .find(|(code, _)| *code == 0xB5)
            .and_then(|(_, payload)| v2v_mpeg12::SequenceExtension::parse(payload))
        {
            sequence.apply_sequence_extension(&ext);
        }
    }
    Ok(sequence)
}

/// 输出容器。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    /// MP43 in ASF（`.wmv`）。
    Asf,
    /// MPEG-4 Part 2（`mp4v`）in MP4（`.mp4`）。
    Mp4,
    /// 只有音频的 **WAV**（PCM16LE）—— 「抽轨」，不解视频、不重编码。
    ///
    /// 为什么要有它：`.ogg` 这类**纯音频**输入没有视频轨，`Asf` / `Mp4` 两条路
    /// 都要求有视频轨（要写 VOL / 定帧率），于是 Vorbis 解码器即使写对了也
    /// 用不出来。WAV 不需要任何编码器，是「解码器能出声」最短的那条路。
    Wav,
    /// **Ogg 重封装**（`.ogg` → `.ogg`）：只搬页、不改码流。
    ///
    /// 为什么只有「重封装」而不是「编码成 Vorbis」：本仓**没有 Vorbis 编码器**。
    /// 所以这条路的价值在「规范化」—— 重新算 CRC、按规范重写页头与段表，
    /// 把 CRC 坏掉 / 分页不规范的 `.ogg` 修成合规文件。码流**逐字节不变**。
    ///
    /// 输入必须是 Ogg（别的容器进来会明确报「没有 Vorbis 编码器」）。
    Ogg,
}

impl OutputFormat {
    pub fn extension(self) -> &'static str {
        match self {
            OutputFormat::Asf => "wmv",
            OutputFormat::Mp4 => "mp4",
            OutputFormat::Wav => "wav",
            OutputFormat::Ogg => "ogg",
        }
    }

    /// 这条路是不是**只要音频**（不看视频轨）。
    pub fn audio_only(self) -> bool {
        matches!(self, OutputFormat::Wav | OutputFormat::Ogg)
    }
}

/// 转码参数。
#[derive(Debug, Clone)]
pub struct ConvertOptions {
    /// 目标 qscale（1..=31）。越大越小越糊。
    ///
    /// ⚠️ **两种输出容器的含义不完全一样**：`.wmv` 走 MP43，量化后的 level 必须塞进
    /// 8 位 escape，编码器会自己往上抬；`.mp4` 走 MPEG-4 Part 2，ESC3 是 12 位、没有这个约束。
    pub qscale: u8,
    /// 输出容器。
    pub format: OutputFormat,
    /// 周期 I 帧间隔（帧数）。`0` = 只首帧是 I。
    ///
    /// ⚠️ 两种容器共用同一个默认值：**50**。`-g 0` = 全 I 帧（文件大但每帧都能
    /// 独立解）；给 `.mp4` 传非零值就会真的编 P 帧 —— 低运动素材能压到 1/10 左右。
    ///
    /// ## 为什么默认是 50 而不是 250（2026-11-30 实测）
    ///
    /// **`--threads > 1` 时并行度上限就是 GOP 数**（每个 GOP 一个独立编码器）。
    /// 250 帧的 GOP 在 500 帧样本上只有 2 个 GOP —— 8 线程等于白开。
    ///
    /// | `-g` | 1 线程 | 8 线程 | 加速 | 体积 |
    /// |---|---:|---:|---:|---:|
    /// | 250 | 3.67 s | 3.22 s | 1.14× | 10.23 MB |
    /// | 100 | 3.33 s | 1.81 s | 1.84× | 10.31 MB（+0.8%） |
    /// | **50** | 3.80 s | **1.39 s** | **2.73×** | 10.47 MB（+2.3%） |
    /// | 25 | 3.82 s | 1.18 s | 3.24× | 10.79 MB（+5.5%） |
    ///
    /// 取 50：相对 250 **快 2.64×** 而体积只多 **2.3%**（I 帧每 2 秒一个，
    /// 播放器 seek 也更细）。25 再多 3 个百分点体积只换来 1.18×，不划算。
    /// **想换回省体积的旧行为就显式给 `-g 250`。**
    pub keyframe_interval: usize,
    /// 转完把输出**解码回来**与源帧比 PSNR（慢一倍，但能证明「转出来的东西真能放」）。
    ///
    /// 只对 `.wmv` 有效；`.mp4` 这条路还没接校验（解码器是有的），见模块文档。
    pub verify: bool,
    /// 最多转多少帧（`None` = 全部）。做局部转换/预览用 —— 也让真样本的
    /// 端到端验证能在几秒内跑完。
    pub max_frames: Option<usize>,
    /// **音频直通**（默认开）：把源的音频载荷**原样**搬进输出，不重编码。
    ///
    /// 只对 `.wmv` 有效（输入输出都是 WMA 才有意义）。`.mp4` 里 WMA 装不进去，
    /// 这一项被忽略、音频一律解成 PCM。
    pub copy_audio: bool,
    /// `.mp4` 的帧率分子（写进 VOL 的 `vop_time_increment_resolution`）。
    /// `None` = 从视频样本的时间戳推。
    pub fps: Option<u32>,
    /// `.mp4` 的音频轨怎么走。
    ///
    /// 只对 `.mp4` 有效 —— `.wmv` 那条路的音频是**直通**（ASF 载荷原样搬）。
    pub audio: Mp4Audio,
    /// `.mp4` 走 AAC 时的目标码率（bit/s）。
    ///
    /// 这是**目标**不是保证：编码器不做码率控制，实际码率在它附近浮动。
    pub aac_bitrate: u32,
    /// 双声道 AAC 允不允许用 **M/S 立体声**（默认开）。
    ///
    /// 逐帧决策（两个声道相关时才用）。关掉它只为对比测量 —— 正常都该开着。
    pub ms_stereo: bool,
    /// **编码时用几个线程**（默认 **1** = 不并行）。
    ///
    /// `> 1` 时两条输出路都走 **GOP 并行编码**：视频按 GOP 切块、各起一个编码器。
    /// `.wmv` 的产物仍与 1 线程**逐字节相同**；`.mp4` 不相同（GOP 边界重置运动估计
    /// 与码控，差几个字节到几十 KB），质量基本不变。
    ///
    /// **并行解码**对 `.mp4` 和 `.wmv` **两条路** + **WMV3 输入**都开：每条 GOP 一条全新
    /// 解码器、从 I 帧独立解（前提「从 I 帧起解 == 整条链」由 `v2v-vc1` 的 `gop_start` 测试钉着）。
    /// `.wmv` 路上解码池占 `n_dec` 个核、剩下给编码 worker；产物仍与 1 线程逐字节相同。
    /// MP43 也验证过等价（`v2v-msmpeg4` 的 `gop_start`），但**开着更慢**（解码只有 VC-1 的
    /// 1/3 工作量，串行解码本来就与编码 worker 重叠），所以没开；WMV1/WMV2 的跨帧状态
    /// （WMV2 的 `IntraX8.prediction_table`）会让新解码器解出不同像素，更不开。
    /// 并行度的上限是 **GOP 数** —— 短视频或默认大 GOP 下 GOP 数 < 线程数，加速就封顶；
    /// 想要更多并行就把 `-g` 调小或喂长视频。AAC 仍按声道并行（双声道 → 2；封顶到声道数）。
    /// 默认 1：CLI 不替用户猜「这台机器现在还有多少算力」—— 要快就显式给 `--threads 2`。
    pub threads: usize,
    /// `.mp4` 的**视频**目标码率（bit/s）。`None` = 按固定的 `qscale` 编（默认）。
    ///
    /// 开着的时候 `qscale` 只当**起步值**，编码器逐帧调它去够目标码率。
    /// 只对 `.mp4` 有效 —— `.wmv` 那条路（MP43）还没有码率控制。
    pub video_bitrate: Option<u32>,
    /// `.mp4` 的**帧间**系数级 RD（trellis）。默认关。
    ///
    /// 开了之后编码器在扫描序上做一遍 DP，逐系数在 `{L, L∓1}` 里挑「失真 + λ·位数」
    /// 最小的那个 —— 也就是把「省一个 bit」和「多一份失真」放在同一个尺度上算。
    /// 代价是**慢**（每个非零系数一次 DP），换的是平坦频谱内容（噪声、高频细节）上的
    /// 画质。本仓的 A/B 实测：噪声语料上同体积差 ffmpeg 1.2 dB，trellis 是第一个该试的旋钮。
    /// 只对 `.mp4` 有效。
    pub trellis: bool,
    /// 编码**速度档**（`0` = 质量优先/默认；`1..=3` 越大越快、画质越让）。
    ///
    /// 用于「PSNR 相对 ffmpeg 掉不超过预算」的前提下换速度：少试帧内候选、缩运动估计
    /// （见 `v2v_mp4v::EncoderConfig::speed`）。默认 0 = 旧行为。
    pub speed: u8,
}

/// `.mp4` 的音频轨编码方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mp4Audio {
    /// **AAC-LC 编码**（默认）。体积能压到 PCM 的 1/10 上下。
    Aac,
    /// **未压缩 PCM**（`sowt`）。文件大，但一定能放、而且零编解码延迟。
    Pcm,
}

impl Default for Mp4Audio {
    fn default() -> Self {
        // 默认走 AAC —— 真样本里 PCM 占了整个 `.mp4` 的 3/4，
        // 而 AAC 解码器在哪儿都有（浏览器、手机、ffmpeg）。
        Self::Aac
    }
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            qscale: 6,
            format: OutputFormat::Asf,
            // 50 而不是 250：并行度上限就是 GOP 数，见 `keyframe_interval` 的说明。
            keyframe_interval: 50,
            verify: true,
            max_frames: None,
            copy_audio: true,
            fps: None,
            audio: Mp4Audio::default(),
            aac_bitrate: 128_000,
            ms_stereo: true,
            threads: 1,
            video_bitrate: None,
            trellis: false,
            speed: 0,
        }
    }
}

/// 一次转换的结果。
#[derive(Debug, Clone)]
pub struct ConvertReport {
    pub frames: usize,
    /// 关键帧数（含首帧）。`.wmv` 恒等于 `frames`（MP43 那条路全 I 帧）；
    /// `.mp4` 是编码器**真正标了**关键帧的帧数（`-g 0` 时才是全 I 帧）。
    pub key_frames: usize,
    /// 写进输出的音频样本数。
    ///
    /// ⚠️ 三种容器的单位不同：`.wmv` 是**载荷数**（一个 ASF 载荷可能含多帧）；
    /// `.mp4` 是 **PCM 采样点**数（一个采样点 = 一条 `stsz` 记录，见 `crates/v2v-mp4`）；
    /// `.wav` 也是 **PCM 采样点**数（全声道算一个），且已经按 `granule` 裁掉了尾巴。
    pub audio_payloads: usize,
    /// 没搬的音频样本数（`copy_audio = false`）。
    pub skipped_audio: usize,
    pub bytes_in: u64,
    pub bytes_out: u64,
    /// `verify` 打开时的平均 PSNR（dB，YUV 三平面合计）。
    ///
    /// `.mp4` 恒为 `None` —— 那条路的 CLI 校验还没接（解码器是有的），见模块文档。
    pub psnr_db: Option<f64>,
    /// `.mp4` 视频轨的**实际**平均码率（kbps）。开了 `--video-bitrate` 才有。
    ///
    /// 码率控制唯一值得看的数就是它 —— 落在目标附近才算真的生效了。
    pub video_kbps: Option<f64>,
}

/// 转码错误。
#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Asf(v2v_asf::Error),
    /// 编解码错误。**MP43 / MPEG-4 Part 2 / VC-1 共用这一个** ——
    /// 它们的 `Error` 都是 `v2v_kernel::Error`（共享内核里那一份）。
    Codec(v2v_kernel::Error),
    Avi(v2v_avi::Error),
    Mp4(v2v_mp4::Error),
    Wma(v2v_wma::Error),
    Ogg(v2v_ogg::Error),
    Vorbis(v2v_vorbis::Error),
    /// 硬件解码器（VideoToolbox）报的错。它有自己的 `Error` 类型（带 `Io`），
    /// 与 `v2v_kernel::Error` 不通用 —— 这里只留消息，反正 CLI 不做分类重试。
    Hw(String),
    Unsupported(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Io(e) => write!(f, "IO 错误：{e}"),
            Error::Asf(e) => write!(f, "容器错误：{e}"),
            Error::Codec(e) => write!(f, "编解码错误：{e}"),
            Error::Avi(e) => write!(f, "AVI 错误：{e}"),
            Error::Mp4(e) => write!(f, "MP4 封装错误：{e}"),
            Error::Wma(e) => write!(f, "WMA 解码错误：{e}"),
            Error::Ogg(e) => write!(f, "Ogg 解封装错误：{e}"),
            Error::Vorbis(e) => write!(f, "Vorbis 解码错误：{e}"),
            Error::Hw(s) => write!(f, "硬件解码错误：{s}"),
            Error::Unsupported(s) => write!(f, "不支持：{s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
impl From<v2v_asf::Error> for Error {
    fn from(e: v2v_asf::Error) -> Self {
        Error::Asf(e)
    }
}
impl From<v2v_kernel::Error> for Error {
    fn from(e: v2v_kernel::Error) -> Self {
        Error::Codec(e)
    }
}
impl From<v2v_avi::Error> for Error {
    fn from(e: v2v_avi::Error) -> Self {
        Error::Avi(e)
    }
}
impl From<v2v_mp4::Error> for Error {
    fn from(e: v2v_mp4::Error) -> Self {
        Error::Mp4(e)
    }
}
impl From<v2v_wma::Error> for Error {
    fn from(e: v2v_wma::Error) -> Self {
        Error::Wma(e)
    }
}
impl From<v2v_ogg::Error> for Error {
    fn from(e: v2v_ogg::Error) -> Self {
        Error::Ogg(e)
    }
}
impl From<v2v_vorbis::Error> for Error {
    fn from(e: v2v_vorbis::Error) -> Self {
        Error::Vorbis(e)
    }
}

/// 视频轨的入口信息。
///
/// `extra`（编解码器私有数据）**不是可有可无的**：WMV2 的**能力位**
/// （`mspel` / `abt` / `j_type` …）就在里面 —— 少了它连帧头都读不出来。
struct VideoTrack {
    number: u8,
    width: u32,
    height: u32,
    fourcc: u32,
    extra: Vec<u8>,
}

/// 「能吐视频样本的东西」—— ASF / AVI 解封装器都实现它。
///
/// 存在的理由：转码管线只关心「视频流是谁、多大、什么 codec」和「下一个样本」，
/// 不该为每种容器写一份管线。加容器 = 加一个实现，管线不动。
trait VideoSource {
    /// 容器名（`"ASF"` / `"AVI"` / `"MP4"`）—— 扫描器报告用。
    fn container_name(&self) -> &'static str;
    /// 容器声明的时长（毫秒）；`None` = 文件没写，**不猜**。
    fn duration_ms(&self) -> Option<u64>;
    /// 视频轨；没有视频轨就 `None`。
    fn video_stream(&self) -> Option<VideoTrack>;
    /// `(流号, WAVEFORMATEX)`；没有音频轨就 `None`。
    fn audio_stream(&self) -> Option<(u8, AudioFormat)>;
    fn next(&mut self) -> Result<Option<Sample>, Error>;
    /// 源里**声明的**音频总采样数（`None` = 容器没写，不猜）。
    ///
    /// 只有 Ogg 有这个东西（末页的 `granule_position` 就是权威值），别的容器
    /// 返回 `None`。用途是**裁掉编码器标了可丢弃的尾巴** —— Vorbis 每块输出
    /// `Np/4 + N/4` 个采样，最后一个块会超出真实长度几十个采样，不裁的话
    /// 输出比 `ffmpeg` 长一丁点（实测 44 个采样）。
    fn audio_total_samples(&self) -> Option<u64> {
        None
    }
    /// 源里**有**音频、但我们解不了时的说明（`None` = 没有这种情况）。
    ///
    /// 存在的理由：`audio_stream()` 返回 `None` 有两个截然不同的含义 ——
    /// 「本来就没有音轨」和「有，但解不了」。前者照常转，后者**必须说出来**，
    /// 否则用户拿到一个没声音的文件还以为我们转对了。目前只有 MPEG-PS 会给出
    /// `Some`（MP2 / AC-3 没有解码器）。
    fn undecodable_audio(&self) -> Option<&'static str> {
        None
    }
}

struct AsfSource(v2v_asf::AsfDemuxer<BufReader<File>>);

impl VideoSource for AsfSource {
    fn container_name(&self) -> &'static str {
        "ASF"
    }
    fn duration_ms(&self) -> Option<u64> {
        Some(self.0.info().duration_ms())
    }
    fn video_stream(&self) -> Option<VideoTrack> {
        let v = self
            .0
            .streams()
            .iter()
            .find(|s| s.kind == StreamKind::Video)?;
        let vf = v.video.as_ref()?;
        Some(VideoTrack {
            number: v.number,
            width: vf.width,
            height: vf.height,
            fourcc: vf.fourcc,
            extra: vf.extra.clone(),
        })
    }
    fn audio_stream(&self) -> Option<(u8, AudioFormat)> {
        let a = self
            .0
            .streams()
            .iter()
            .find(|s| s.kind == StreamKind::Audio)?;
        Some((a.number, a.audio.clone()?))
    }
    fn next(&mut self) -> Result<Option<Sample>, Error> {
        Ok(self.0.next_sample()?)
    }
}

struct Mp4Source(v2v_mp4::Mp4Demuxer<BufReader<File>>);

impl VideoSource for Mp4Source {
    fn container_name(&self) -> &'static str {
        "MP4"
    }
    fn duration_ms(&self) -> Option<u64> {
        self.0.duration_ms()
    }
    fn video_stream(&self) -> Option<VideoTrack> {
        let v = self.0.streams().iter().find(|s| s.kind == StreamKind::Video)?;
        let vf = v.video.as_ref()?;
        Some(VideoTrack {
            number: v.number,
            width: vf.width,
            height: vf.height,
            fourcc: vf.fourcc,
            extra: vf.extra.clone(),
        })
    }
    fn audio_stream(&self) -> Option<(u8, AudioFormat)> {
        let a = self.0.streams().iter().find(|s| s.kind == StreamKind::Audio)?;
        Some((a.number, a.audio.clone()?))
    }
    fn next(&mut self) -> Result<Option<Sample>, Error> {
        Ok(self.0.next_sample()?)
    }
}

struct AviSource(v2v_avi::AviDemuxer<BufReader<File>>);

impl VideoSource for AviSource {
    fn container_name(&self) -> &'static str {
        "AVI"
    }
    fn duration_ms(&self) -> Option<u64> {
        self.0.duration_ms()
    }
    fn video_stream(&self) -> Option<VideoTrack> {
        let v = self
            .0
            .streams()
            .iter()
            .find(|s| s.kind == StreamKind::Video)?;
        let vf = v.video.as_ref()?;
        Some(VideoTrack {
            number: v.number,
            width: vf.width,
            height: vf.height,
            fourcc: vf.fourcc,
            extra: vf.extra.clone(),
        })
    }
    fn audio_stream(&self) -> Option<(u8, AudioFormat)> {
        let a = self
            .0
            .streams()
            .iter()
            .find(|s| s.kind == StreamKind::Audio)?;
        Some((a.number, a.audio.clone()?))
    }
    fn next(&mut self) -> Result<Option<Sample>, Error> {
        Ok(self.0.next_sample()?)
    }
}

/// Ogg（`.ogg` / `.oga`）—— **只有音频**。
///
/// 本仓的 Ogg 解封装只认 Vorbis，不认 Theora，所以 `video_stream` 恒为 `None`。
/// 这也是 `OutputFormat::Wav` 存在的直接原因：`.ogg` 没有视频轨，`.wmv` / `.mp4`
/// 两条路都要视频轨（要写 VOL / 定帧率），不抽轨就一点都用不出来。
struct OggSource {
    d: v2v_ogg::OggDemuxer<BufReader<File>>,
    /// 打开时从**尾页**扫出来的时长（`duration_ms` 需要 seek，所以单独开个句柄）。
    duration_ms: Option<u64>,
    /// 同一个 granule 换算出的**总采样数** —— 末页的 `granule_position` 是权威值。
    ///
    /// ⚠️ 必须**开箱就有**：`audio_total_samples` 的契约是「源里声明的总数」，
    /// 而 `OggDemuxer::total_samples()` 返回的是「**读到现在**的末页 granule」——
    /// 读之前是 `None`。拿它当截尾上限就会一声不响地不裁（实测：`.ogg → .mp4 --pcm`
    /// 多出 640 个采样点）。
    total_samples: Option<u64>,
}

impl VideoSource for OggSource {
    fn container_name(&self) -> &'static str {
        "Ogg"
    }
    fn duration_ms(&self) -> Option<u64> {
        self.duration_ms
    }
    fn video_stream(&self) -> Option<VideoTrack> {
        None
    }
    fn audio_stream(&self) -> Option<(u8, AudioFormat)> {
        let a = self
            .d
            .streams()
            .iter()
            .find(|s| s.kind == StreamKind::Audio)?;
        Some((a.number, a.audio.clone()?))
    }
    fn next(&mut self) -> Result<Option<Sample>, Error> {
        Ok(self.d.next_sample()?)
    }
    fn audio_total_samples(&self) -> Option<u64> {
        self.total_samples
    }
}

/// MPEG program stream（`.mpg` / `.mpeg` / `.dat` / `.vob`）—— **只有视频**。
///
/// 与别的 `VideoSource` 不同，这里一个 `Sample` 是**一张 picture 的 ES**
/// （含它自己的 picture start code），不是容器包。理由：MPEG-1/2 的解码单位就是
/// picture，而 PS 的包边界与 picture 边界毫无关系 —— 按包喂进去还得在解码器里
/// 重新攒一遍，等于把同一件事拆成两半做。切 picture 用的是 `split_pictures`，
/// 与播放器同一份。
///
/// ## 音频
///
/// **不解**：MPEG-1 的音轨是 MP2（Layer II），本仓没有它的解码器。
/// `audio_stream()` 恒为 `None`，但 [`VideoSource::undecodable_audio`] 会告诉调用方
/// 「源里其实有音频，只是解不了」—— 让上层**明确报错或明确跳过**，而不是悄悄丢掉。
struct MpegSource {
    /// 还没交出去的 picture（解码序）。
    pictures: VecDeque<(v2v_mpeg12::PictureHeader, Vec<u8>)>,
    /// sequence header 那一小段 ES（从 `0xB3` 到第一张 picture）—— 建解码器要用。
    head: Vec<u8>,
    width: u32,
    height: u32,
    frame_ms: f64,
    /// 已经交出多少个样本（PTS 就是 `index × frame_ms`）。
    index: u64,
    /// 源里有没有音频包。
    has_audio: bool,
}

impl MpegSource {
    fn open(path: &Path) -> Result<Self, Error> {
        let bytes = std::fs::read(path)?;
        let mut demux = v2v_mpegps::PsDemuxer::new(bytes);
        let mut es: Vec<u8> = Vec::new();
        let mut has_audio = false;
        while let Some(packet) = demux.next_packet() {
            if packet.is_video() {
                es.extend_from_slice(&demux.data()[packet.range.clone()]);
            } else if packet.is_audio() {
                has_audio = true;
            }
        }
        if es.is_empty() {
            return Err(Error::Unsupported(
                "MPEG program stream 里没有视频（只有音频的 PS？）".into(),
            ));
        }
        let pictures = v2v_mpeg12::split_pictures(&es);
        let Some((_, first)) = pictures.first() else {
            return Err(Error::Unsupported(
                "MPEG 视频流里没有 picture start code".into(),
            ));
        };
        // `head` 必须在把 `pictures` 变成 owned 之前切出来（它借的是 `es`）。
        let first_off = first.as_ptr() as usize - es.as_ptr() as usize;
        let head = es[..first_off].to_vec();
        let sequence = mpeg12_sequence(&head)?;
        let frame_ms = if sequence.frame_rate_milli > 0 {
            1000.0 / (sequence.frame_rate_milli as f64 / 1000.0)
        } else {
            1000.0 / 30.0
        };
        Ok(Self {
            pictures: pictures
                .into_iter()
                .map(|(header, data)| (header, data.to_vec()))
                .collect(),
            head,
            width: sequence.width,
            height: sequence.height,
            frame_ms,
            index: 0,
            has_audio,
        })
    }
}

impl VideoSource for MpegSource {
    fn container_name(&self) -> &'static str {
        "MPEG-PS"
    }
    fn duration_ms(&self) -> Option<u64> {
        Some((self.pictures.len() as f64 * self.frame_ms).round() as u64)
    }
    fn video_stream(&self) -> Option<VideoTrack> {
        Some(VideoTrack {
            // PS 里视频是流号 `0xE0..=0xEF`；下游只需要一个**稳定的**编号。
            number: 1,
            width: self.width,
            height: self.height,
            fourcc: MPEG12,
            extra: self.head.clone(),
        })
    }
    fn audio_stream(&self) -> Option<(u8, AudioFormat)> {
        None
    }
    fn undecodable_audio(&self) -> Option<&'static str> {
        self.has_audio.then_some(
            "MPEG-PS 里的音轨是 MP2 / AC-3，本仓没有这两种解码器；加 `--no-audio` 只转视频",
        )
    }
    fn next(&mut self) -> Result<Option<Sample>, Error> {
        let Some((header, data)) = self.pictures.pop_front() else {
            return Ok(None);
        };
        let timestamp_ms = (self.index as f64 * self.frame_ms).round() as i64;
        self.index += 1;
        Ok(Some(Sample {
            stream: 1,
            key_frame: matches!(header.picture_type, v2v_mpeg12::PictureType::I),
            timestamp_ms,
            data,
        }))
    }
}

/// 按**魔数**选解封装器（不看扩展名 —— 扩展名会骗人，字节不会）。
fn open_source(path: &Path) -> Result<Box<dyn VideoSource>, Error> {
    use std::io::{Read, Seek, SeekFrom};

    let mut f = BufReader::new(File::open(path)?);
    let mut head = [0u8; 16];
    let n = f.read(&mut head)?;
    // ⚠️ 探测读掉了开头 16 字节，必须倒回去 —— 解封装器都假设自己从 0 开始读。
    f.seek(SeekFrom::Start(0))?;

    if v2v_avi::is_avi(&head[..n]) {
        return Ok(Box::new(AviSource(v2v_avi::AviDemuxer::new(f)?)));
    }
    if v2v_asf::is_asf(&head[..n]) {
        return Ok(Box::new(AsfSource(v2v_asf::AsfDemuxer::new(f)?)));
    }
    // MP4 / ISOBMFF：`ftyp` 在偏移 4..8（前 4 字节是 box 尺寸）。
    if n >= 8 && &head[4..8] == b"ftyp" {
        return Ok(Box::new(Mp4Source(v2v_mp4::Mp4Demuxer::new(f)?)));
    }
    // MPEG program stream：`00 00 01 BA`（pack header 的起始码）。
    // 放在最后不影响别的分支 —— 这四字节不会和 ASF / AVI / ftyp / OggS 撞上。
    if n >= 4 && head[..4] == [0x00, 0x00, 0x01, 0xBA] {
        return Ok(Box::new(MpegSource::open(path)?));
    }
    // Ogg：头 4 字节是 `OggS`。
    if n >= 4 && &head[..4] == b"OggS" {
        // 总长度只体现在**最后一页**的 granule 上，顺序读要读完整份文件才知道；
        // 这里用第二个句柄从尾部扫一次（`stream_length` 自己会 seek）。
        let len = File::open(path)
            .ok()
            .and_then(|mut tail| v2v_ogg::stream_length(&mut tail).ok().flatten());
        let total_samples = len.map(|(samples, _)| samples);
        let duration_ms = len.map(|(samples, rate)| samples * 1000 / rate.max(1) as u64);
        return Ok(Box::new(OggSource {
            d: v2v_ogg::OggDemuxer::open(f)?,
            duration_ms,
            total_samples,
        }));
    }
    Err(Error::Unsupported(
        "认不出容器（目前支持 ASF/.wmv、AVI/.avi、MP4/.mp4、Ogg/.ogg 与 MPEG-PS/.mpg）".into(),
    ))
}

/// WAV（PCM16LE）那条路：**只有音频**，不解视频、不重编码。
///
/// 这是「解码器能不能出声」最短的一条链：解封装 → 解码 → 写 44 字节头。
/// 它也是唯一一条**不要求视频轨**的路 —— `.ogg` 这类纯音频输入只有它能走。
fn convert_to_wav(
    input: &Path,
    output: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertReport, Error> {
    // WAV 这条路没有任何可调参数（qscale / GOP / 码率都是视频的），
    // 但 `--no-audio` 在这里是**自相矛盾**的：抽轨就是把音频拿出来。
    if !opts.copy_audio {
        return Err(Error::Unsupported(
            "WAV 输出就是抽音频，`--no-audio` 与它矛盾".into(),
        ));
    }
    let bytes_in = std::fs::metadata(input)?.len();
    let mut demux = open_source(input)?;

    let (anum, af) = demux
        .audio_stream()
        .ok_or_else(|| Error::Unsupported("文件里没有音频轨".into()))?;
    let (channels, sample_rate) = (af.channels, af.sample_rate);
    if channels == 0 {
        return Err(Error::Unsupported("音频声道数是 0".into()));
    }
    // 一个「采样点」= 所有声道各一个 16 位样本。
    let point = channels as usize * 2;
    let plan = plan_audio(demux.as_ref(), true, false)?
        .ok_or_else(|| Error::Unsupported("文件里没有音频轨".into()))?;

    let mut pcm: Vec<u8> = Vec::new();
    let mut decoder = match plan.kind {
        AudioSource::Decode(d) => Some(d),
        // 源本来就是 16 位 PCM：原样搬。
        AudioSource::Pcm => None,
        // `aac_copy_ok` 传的是 false，这条路不会出现。
        AudioSource::AacCopy => {
            return Err(Error::Unsupported("WAV 输出不能直通 AAC".into()));
        }
    };
    while let Some(s) = demux.next()? {
        if s.stream != anum {
            continue;
        }
        match decoder.as_mut() {
            Some(d) => {
                let chunk = d
                    .decode_to_pcm(&s.data)
                    .map_err(|e| Error::Unsupported(format!("音频解码失败：{e}")))?;
                pcm.extend_from_slice(&chunk);
            }
            None => pcm.extend_from_slice(&s.data),
        }
    }

    // 裁掉编码器标了「可丢弃」的尾巴。Vorbis 每块输出 `Np/4 + N/4` 个采样，
    // 最后一块会越过真实长度；`granule_position` 才是权威值。不裁的表现是
    // 「文件比 ffmpeg 的长几十个采样」—— 不报错，只是多一点尾巴。
    let mut samples = pcm.len() / point;
    if let Some(total) = demux.audio_total_samples() {
        let total = total as usize;
        if samples > total {
            samples = total;
            pcm.truncate(samples * point);
        }
    }

    let bytes = wav::wrap_pcm16(channels, sample_rate, &pcm);
    std::fs::write(output, &bytes)?;
    Ok(ConvertReport {
        frames: 0, // 这条路不解视频
        key_frames: 0,
        audio_payloads: samples,
        skipped_audio: 0,
        bytes_in,
        bytes_out: bytes.len() as u64,
        psnr_db: None,
        video_kbps: None,
    })
}

/// 把一个文件转成 `opts.format` 指定的容器。
///
/// 逐帧流式：读一帧 → 解码 → 编码 → 写进封装器（封装器内部缓冲，最后一次性落盘）。
pub fn convert_file(
    input: &Path,
    output: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertReport, Error> {
    if !(1..=31).contains(&opts.qscale) {
        return Err(Error::Unsupported(format!(
            "qscale {} 不在 1..=31",
            opts.qscale
        )));
    }
    match opts.format {
        OutputFormat::Asf => convert_to_asf(input, output, opts),
        OutputFormat::Mp4 => convert_to_mp4(input, output, opts),
        OutputFormat::Wav => convert_to_wav(input, output, opts),
        OutputFormat::Ogg => convert_to_ogg(input, output),
    }
}

/// Ogg **重封装**：页进页出，码流一个字节都不动。
///
/// 判据是「产物与原文件**逐字节相同**」（`crates/v2v-ogg/tests/remux_real.rs`）——
/// 所以这条路的正确性不靠「听起来没问题」，靠字节。
///
/// ⚠️ 只做重封装，**不做剪切**：无损剪切要改 `granule` 的**基准**（每页的
/// `granule_position` 是绝对采样位置，剪掉开头之后要整体减去偏移），
/// 而 Vorbis 每个包的采样数不解码是推不出来的。那是下一步的事。
fn convert_to_ogg(input: &Path, output: &Path) -> Result<ConvertReport, Error> {
    let bytes_in = std::fs::metadata(input)?.len();
    let file = File::open(input)?;
    let mut reader = std::io::BufReader::new(file);
    // 先看魔数：不是 Ogg 的话下面的 `PageReader` 会报「不是合法 Ogg」，
    // 但那样说不清「为什么不能把 `.wmv` 转成 `.ogg`」。
    {
        use std::io::Read;
        let mut head = [0u8; 4];
        let n = reader.read(&mut head)?;
        if n < 4 || &head != v2v_ogg::CAPTURE {
            return Err(Error::Unsupported(
                "`.ogg` 输出只做**重封装**，而本仓没有 Vorbis 编码器 —— \
                 输入必须是 Ogg（别的容器转不成 Vorbis）"
                    .into(),
            ));
        }
        use std::io::{Seek, SeekFrom};
        reader.seek(SeekFrom::Start(0))?;
    }

    let mut pages = v2v_ogg::PageReader::new(reader);
    let mut mux: Option<v2v_ogg::OggMuxer> = None;
    let mut payloads = 0usize;
    let mut page_count = 0usize;
    while let Some(p) = pages.next_page()? {
        let m = mux.get_or_insert_with(|| v2v_ogg::OggMuxer::new(p.serial));
        payloads += p.packet_count();
        m.write_page(&p.segments, &p.body, p.granule, p.flags.continued())?;
        page_count += 1;
    }
    let bytes = match mux {
        Some(m) => m.finish(),
        None => {
            return Err(Error::Unsupported(
                "文件里一页都没有（不是合法 Ogg）".into(),
            ))
        }
    };
    if page_count == 0 {
        return Err(Error::Unsupported("文件里一页都没有".into()));
    }
    std::fs::write(output, &bytes)?;
    Ok(ConvertReport {
        frames: 0,
        key_frames: 0,
        audio_payloads: payloads,
        skipped_audio: 0,
        bytes_in,
        bytes_out: bytes.len() as u64,
        psnr_db: None,
        video_kbps: None,
    })
}

/// 并行那条路**最多攒多少字节的帧**在内存里（`--threads > 1` 时）。
///
/// 通道按 GOP 数限量是不够的：720p 一个 GOP 是 12 帧 × 1.38 MB ≈ 17 MB，
/// `2 × 10` 个 GOP 就是 330 MB —— 桌面（16 GB）无所谓，**Android 上这个量级会被 LMK 杀**。
/// 所以再加一道字节预算：排队 + 正在编的一起算，超了就压到预算之内（至少留 2 个 GOP，
/// 否则 worker 会饿死）。
const INFLIGHT_BUDGET_BYTES: usize = 128 << 20;

/// 编一帧 MP43、写进 ASF、可选地解回来算 PSNR。
///
/// 抽出来是因为调用点有**两处**（正常路径 + `flush` 的尾巴），而「编 → 写 → 解回来比」
/// 这三步必须两边一模一样 —— 两处各写一遍，迟早只改一边。
///
/// 返回 `(是不是关键帧, 平方误差, 像素数)`；没开 `verify` 时后两个是 0。
fn encode_and_verify(
    enc: &mut Encoder,
    mux: &mut AsfMuxer,
    vdec: &mut Option<Decoder>,
    frame: &Frame,
    pts: u32,
) -> Result<(bool, f64, u64), Error> {
    let stream = enc.encode_frame(frame)?;
    let key = enc.last_key_frame;
    mux.write_video(&stream, key, pts)?;
    let (mut se, mut np) = (0f64, 0u64);
    if let Some(vd) = vdec.as_mut() {
        let back = vd.decode(&stream, frame.width, frame.height)?;
        for (a, b) in [(&frame.y, &back.y), (&frame.u, &back.u), (&frame.v, &back.v)] {
            for (&x, &y) in a.iter().zip(b.iter()) {
                let d = x as f64 - y as f64;
                se += d * d;
            }
            np += a.len() as u64;
        }
    }
    Ok((key, se, np))
}

/// `.wmv`（MP43 in ASF）那条路。
fn convert_to_asf(
    input: &Path,
    output: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertReport, Error> {
    let bytes_in = std::fs::metadata(input)?.len();

    let mut demux = open_source(input)?;

    // ---- 找视频轨；只认 MP43 ----
    let track = demux
        .video_stream()
        .ok_or_else(|| Error::Unsupported("文件里没有视频轨（或没有格式信息）".into()))?;
    let (vnum, w, h) = (track.number, track.width, track.height);

    let mut dec = open_video_decoder(track.fourcc, &track.extra, w, h)?;
    let mut enc = Encoder::new(EncoderConfig {
        qscale: opts.qscale,
        keyframe_interval: opts.keyframe_interval,
        speed: opts.speed,
        ..Default::default()
    });
    // 音频：直通（只支持 WMA，因为输出要写同样的 WAVEFORMATEX）
    let audio = if opts.copy_audio {
        match demux.audio_stream() {
            Some((_, af)) if af.format_tag == 0x0160 || af.format_tag == 0x0161 => Some(af),
            Some((_, af)) => {
                return Err(Error::Unsupported(format!(
                    "音频是 0x{:04X}，`.wmv` 的音频是**直通**（只支持 WMA 0x0160/0x0161）\
                     —— 换成 `--mp4`（输出 MP4 时才重编码音频），或者 `--no-audio` 只转视频",
                    af.format_tag
                )))
            }
            None => None,
        }
    } else {
        None
    };
    let audio_num = demux.audio_stream().map(|(n, _)| n);
    let mut mux = AsfMuxer::with_audio(
        VideoStreamInfo {
            width: w,
            height: h,
            fourcc: MP43,
        },
        audio,
    );
    // 校验用的第二个解码器（与解码源帧的那个分开 —— 状态独立）。
    let mut vdec = if opts.verify {
        Some(Decoder::new())
    } else {
        None
    };

    let mut frames = 0usize;
    let mut key_frames = 0usize;
    let mut audio_payloads = 0usize;
    let mut skipped_audio = 0usize;
    let mut sq_err = 0f64;
    let mut n_px = 0u64;

    // ---- 视频：GOP 并行（只在 `--threads > 1` 时；否则走下面那条串行老路）----
    //
    // 单线程**逐字节不变**。并行时每个 GOP 起一个新编码器 —— MP43 编码器**没有跨 GOP
    // 的状态**（MV / DC 网格每帧重置，`ref_planes` 只在 GOP 内部有用，我们不写 ext header
    // 所以 `flipflop_rounding` 恒 0），所以这条也逐字节不变（有测试钉）。
    //
    // 解码（参考链，天然串行）留在主线程当生产者，编码交给 worker 池；结果带 GOP 序号回来。
    // ASF 是「攒载荷、按写入顺序打包」，所以并行这条路最后要按**源样本的写入顺序**
    // 归并视频与音频再写 —— **不是按 pts**。
    //
    // ⚠️ 这里踩过坑（2026-11-06）：早先按 pts 归并，注释还写着「实测与串行完全一致」。
    // 那是**错的**，而且只在「没有音频」的合成样本上验过 —— 一上真样本，
    // `--threads 2` 的 `.wmv` 与串行连**文件大小**都不同（74159 vs 70959 字节）。
    // 原因是 pts 排不出源的顺序：视频包常含多帧、音频包更细，先写进去的样本
    // 其 pts 反而可能更大；`V(33)` 与 `A(33)` 谁先谁后由「相等时取视频」那条
    // 硬规则定，与源无关。现在主线程给每个写入单元编一个全局序号（`seq`），
    // 归并按它排 —— 那就是串行路径的写顺序，一条不差。
    //
    // 并行度**上限就是 GOP 数**：`-g 12` 时 300 帧 = 25 个 GOP，8 线程够用；
    // `-g 250` 时 300 帧只有 2 个 GOP，再多的线程也白搭（这是格式约束，不是实现问题）。
    //
    // ⚠️ **这条路隐含一个前提：能同时开 N 个编码器实例。** 桌面上的软件编码器成立，
    // **Android 上不成立** —— MediaCodec 的并发实例数有限、硬件编码器通常一个编解码器一份，
    // 而且真机是 big.LITTLE（8 核里常常只有 2 个大的），线程数 ≠ 倍数。
    // 所以：`--threads 1`（下面那条串行老路）必须始终是第一等的，
    // 它是唯一在「只有一个编码器」时也成立的形状；并行只是**可选加速**，不是架构。
    if opts.threads > 1 {
        let gop_len = if opts.keyframe_interval == 0 {
            1
        } else {
            opts.keyframe_interval
        };
        // WMV3 + threads>1：解码也并行（见下面解码池）。解码池占 `n_dec` 个核、剩下的给
        // 编码 worker（不超订）—— 同 `.mp4` 那条路的配比（解码 2 路就压到编码之下）。
        let par_decode = track.fourcc == WMV3 && gop_len > 1;
        let n_dec = if par_decode {
            2.min(opts.threads.saturating_sub(1).max(1))
        } else {
            0
        };
        let nthreads = if par_decode {
            opts.threads.saturating_sub(n_dec).max(1)
        } else {
            opts.threads
        };
        let cfg = EncoderConfig {
            qscale: opts.qscale,
            keyframe_interval: opts.keyframe_interval,
            speed: opts.speed,
            ..Default::default()
        };
        let verify = opts.verify;

        // 在途帧的上限：GOP 数与字节预算取小（见 `INFLIGHT_BUDGET_BYTES` 的说明）。
        let gop_bytes = gop_len * w as usize * h as usize * 3 / 2;
        let queued = (INFLIGHT_BUDGET_BYTES / gop_bytes.max(1))
            .clamp(2, 2 * nthreads);
        let (jtx, jrx) = std::sync::mpsc::sync_channel::<(usize, Vec<(u32, Frame, usize)>)>(queued);
        let jrx = std::sync::Arc::new(std::sync::Mutex::new(jrx));
        let (rtx, rrx) = std::sync::mpsc::channel::<(
            usize,
            Vec<(u32, Vec<u8>, bool, usize)>,
            f64,
            u64,
        )>();

        // 一个 worker 的活：不停从队列领 GOP、编完把结果发回去。
        // 抽成闭包是为了**主线程也能跑它** —— 8 核上开 8 个 worker 再加一个解码线程
        // 会超订，所以 worker 数 = `threads - 1`，主线程喂完最后一个 GOP 就下场补上。
        let work = move |jrx: &std::sync::Arc<
            std::sync::Mutex<std::sync::mpsc::Receiver<(usize, Vec<(u32, Frame, usize)>)>>,
        >,
                         rtx: &std::sync::mpsc::Sender<(
            usize,
            Vec<(u32, Vec<u8>, bool, usize)>,
            f64,
            u64,
        )>|
              -> std::result::Result<(), v2v_kernel::Error> {
            loop {
                let job = {
                    let rx = jrx
                        .lock()
                        .map_err(|_| v2v_kernel::Error::Bad("worker 接收端锁坏了"))?;
                    rx.recv()
                };
                let Ok((idx, gop)) = job else { break };
                let mut e = Encoder::new(cfg);
                let mut out = Vec::with_capacity(gop.len());
                let (mut se, mut np) = (0f64, 0u64);
                let mut vd = if verify { Some(Decoder::new()) } else { None };
                for (pts, f, seq) in &gop {
                    let st = e.encode_frame(f)?;
                    if let Some(v) = vd.as_mut() {
                        let back = v.decode(&st, w, h)?;
                        for (a, b) in [(&f.y, &back.y), (&f.u, &back.u), (&f.v, &back.v)] {
                            for (&x, &y) in a.iter().zip(b.iter()) {
                                let d = x as f64 - y as f64;
                                se += d * d;
                            }
                            np += a.len() as u64;
                        }
                    }
                    out.push((*pts, st, e.last_key_frame, *seq));
                }
                if rtx.send((idx, out, se, np)).is_err() {
                    break;
                }
            }
            Ok(())
        };

        // ⚠️ worker 数 = `nthreads`（不是 `nthreads - 1`）：主线程在读循环期间要解码、
        // 拿不到编码活，少起一个 worker 就等于少一个核。实测 `--threads 2` 因此只有
        // 1.17× 加速（10.19 vs 11.88 s），改成 2 个 worker 后接近 2×。
        let mut workers = Vec::with_capacity(nthreads);
        for _ in 0..nthreads {
            let jrx = std::sync::Arc::clone(&jrx);
            let rtx = rtx.clone();
            workers.push(std::thread::spawn(move || work(&jrx, &rtx)));
        }

        // ---- WMV3 + `threads>1`：把 VC-1 解码也并行（解码池）----
        //
        // 这条路上编码已按 GOP 并行，但解码原先压在**主线程** —— 实测 `--fast`
        // （8 线程）下主线程的 VC-1 解码成了临界路径（编码 worker 只有 ~59% 忙）。
        // 解法照 `.mp4` 那条路：按**源关键帧**切 GOP 派给解码池，每条 GOP 一把全新
        // 解码器（`crates/vc1/tests/gop_start.rs` 证「从任意 I 帧起解 == 整条链」），
        // collector 按轮转顺序收、再按**编码器的 GOP 长度**重新切块送编码 worker。
        // 每个样本恰一帧（VC-1 软解、无重排），所以 `seq` 仍由主线程按写入顺序给。
        let mut dec_txs: Vec<std::sync::mpsc::SyncSender<Vec<(usize, Vec<u8>, u32)>>> = Vec::new();
        let mut dec_workers: Vec<std::thread::JoinHandle<()>> = Vec::new();
        let mut collector: Option<std::thread::JoinHandle<std::result::Result<usize, String>>> =
            None;
        if par_decode {
            let extra = track.extra.clone();
            let mut res_rxs = Vec::new();
            for _ in 0..n_dec {
                let extra = extra.clone();
                let (dtx, drx) = std::sync::mpsc::sync_channel::<Vec<(usize, Vec<u8>, u32)>>(2);
                let (rtx2, rrx2) = std::sync::mpsc::sync_channel::<
                    std::result::Result<Vec<(usize, Frame, u32)>, String>,
                >(2);
                res_rxs.push(rrx2);
                dec_txs.push(dtx);
                dec_workers.push(std::thread::spawn(move || {
                    while let Ok(gop) = drx.recv() {
                        let r = (|| -> std::result::Result<Vec<(usize, Frame, u32)>, String> {
                            let seqh =
                                v2v_vc1::SeqHeader::parse(&extra).map_err(|e| e.to_string())?;
                            let mut d = v2v_vc1::Decoder::new(seqh, w, h)
                                .map_err(|e| e.to_string())?;
                            let mut out = Vec::with_capacity(gop.len());
                            for (seq, data, pts) in gop {
                                d.decode_frame(&data).map_err(|e| e.to_string())?;
                                let f = d.frame();
                                out.push((
                                    seq,
                                    Frame {
                                        width: f.width,
                                        height: f.height,
                                        y: f.y,
                                        u: f.u,
                                        v: f.v,
                                    },
                                    pts,
                                ));
                            }
                            Ok(out)
                        })();
                        let failed = r.is_err();
                        if rtx2.send(r).is_err() || failed {
                            break;
                        }
                    }
                }));
            }
            let jtx_c = jtx.clone();
            collector = Some(std::thread::spawn(
                move || -> std::result::Result<usize, String> {
                    let mut batch: Vec<(u32, Frame, usize)> = Vec::with_capacity(gop_len);
                    let mut n_gop_c = 0usize;
                    let mut cur = 0usize;
                    loop {
                        match res_rxs[cur].recv() {
                            Ok(Ok(gop)) => {
                                for (seq, frame, pts) in gop {
                                    batch.push((pts, frame, seq));
                                    if batch.len() >= gop_len {
                                        jtx_c
                                            .send((n_gop_c, std::mem::take(&mut batch)))
                                            .map_err(|_| "视频 worker 池提前退出".to_string())?;
                                        n_gop_c += 1;
                                        batch = Vec::with_capacity(gop_len);
                                    }
                                }
                                cur = (cur + 1) % n_dec;
                            }
                            Ok(Err(e)) => return Err(e),
                            Err(_) => break,
                        }
                    }
                    if !batch.is_empty() {
                        jtx_c
                            .send((n_gop_c, batch))
                            .map_err(|_| "视频 worker 池提前退出".to_string())?;
                        n_gop_c += 1;
                    }
                    Ok(n_gop_c)
                },
            ));
        }

        // 主线程：解封装 + 解码（par_decode 时只派发样本、解码在池里）→ 攒够一个 GOP 就发出去；
        // 音频载荷先按序收着。
        //
        // ⚠️ `seq` 是**写入顺序的全局序号**，不是 pts。并行这条路最后要按它归并，
        // 因为串行那条路写的是**源样本展开顺序**：一个视频包可能含好几帧，音频样本
        // 又夹在包与包之间 —— 这个顺序**不是按 pts 排的**（实测源里 `V(0), A(0),
        // V(139), A(33)…`，视频包的 pts 跳得比音频粗）。曾经按 pts 归并，
        // 结果 `--threads 2` 的 `.wmv` 与串行**大小都不同**（包结构变了）。
        let mut audio_buf: Vec<(u32, Vec<u8>, usize)> = Vec::new();
        let mut gop: Vec<(u32, Frame, usize)> = Vec::new();
        let mut sample_gop: Vec<(usize, Vec<u8>, u32)> = Vec::with_capacity(gop_len);
        let mut n_gop = 0usize;
        let mut sample_gop_seq = 0usize;
        let mut seq = 0usize;
        while let Some(s) = demux.next()? {
            if Some(s.stream) == audio_num {
                if opts.copy_audio {
                    let pts = u32::try_from(s.timestamp_ms.max(0)).unwrap_or(0);
                    audio_buf.push((pts, s.data, seq));
                    seq += 1;
                    audio_payloads += 1;
                } else {
                    skipped_audio += 1;
                }
                continue;
            }
            if s.stream != vnum {
                continue;
            }
            if par_decode {
                // 派发样本 GOP：新 GOP 从**源关键帧**起（每条 GOP 一把全新解码器）。
                if s.key_frame && !sample_gop.is_empty() {
                    let g = std::mem::take(&mut sample_gop);
                    dec_txs[sample_gop_seq % n_dec]
                        .send(g)
                        .map_err(|_| Error::Unsupported("解码 worker 池提前退出".into()))?;
                    sample_gop_seq += 1;
                    sample_gop = Vec::with_capacity(gop_len);
                }
                let pts = u32::try_from(s.timestamp_ms.max(0)).map_err(|_| {
                    Error::Unsupported(format!("时间戳 {} ms 超出 u32", s.timestamp_ms))
                })?;
                sample_gop.push((seq, s.data, pts));
                seq += 1;
                frames += 1;
                if let Some(max) = opts.max_frames {
                    if frames >= max {
                        break;
                    }
                }
                continue;
            }
            // 一包可能出 0 帧（H.264 在等参考帧）也可能出多帧 —— 逐帧派活。
            // pts 用**帧自己的**，不是这一包的：重排之后两者常常不是同一个值。
            for (frame, fpts) in dec.decode(&s.data, w, h, s.timestamp_ms)? {
                let pts = u32::try_from(fpts.max(0)).map_err(|_| {
                    Error::Unsupported(format!("时间戳 {fpts} ms 超出 u32"))
                })?;
                gop.push((pts, frame, seq));
                seq += 1;
                frames += 1;
                if gop.len() >= gop_len {
                    jtx.send((n_gop, std::mem::take(&mut gop)))
                        .map_err(|_| Error::Unsupported("视频 worker 池提前退出".into()))?;
                    n_gop += 1;
                }
            }
            if let Some(max) = opts.max_frames {
                if frames >= max {
                    break;
                }
            }
        }
        if par_decode {
            if !sample_gop.is_empty() {
                dec_txs[sample_gop_seq % n_dec]
                    .send(std::mem::take(&mut sample_gop))
                    .map_err(|_| Error::Unsupported("解码 worker 池提前退出".into()))?;
            }
            drop(dec_txs);
            drop(jtx);
            match collector.take().unwrap().join() {
                Ok(Ok(n)) => n_gop = n,
                Ok(Err(e)) => return Err(Error::Unsupported(format!("解码失败: {e}"))),
                Err(_) => return Err(Error::Unsupported("解码采集线程 panic".into())),
            }
            for h in dec_workers {
                if h.join().is_err() {
                    return Err(Error::Unsupported("解码 worker 线程 panic".into()));
                }
            }
        } else {
            // 解码器的尾巴（H.264 的重排缓冲）也要派出去 —— 不 flush 会整块丢。
            // ⚠️ 但 `--max-frames` 仍然有效：缓冲里那十几帧不能全灌出去。
            for (frame, fpts) in dec.flush()? {
                if let Some(max) = opts.max_frames {
                    if frames >= max {
                        break;
                    }
                }
                let pts = u32::try_from(fpts.max(0))
                    .map_err(|_| Error::Unsupported(format!("时间戳 {fpts} ms 超出 u32")))?;
                gop.push((pts, frame, seq));
                seq += 1;
                frames += 1;
                if gop.len() >= gop_len {
                    jtx.send((n_gop, std::mem::take(&mut gop)))
                        .map_err(|_| Error::Unsupported("视频 worker 池提前退出".into()))?;
                    n_gop += 1;
                }
            }
            if !gop.is_empty() {
                jtx.send((n_gop, gop))
                    .map_err(|_| Error::Unsupported("视频 worker 池提前退出".into()))?;
                n_gop += 1;
            }
            drop(jtx);
        }

        // 主线程下场编（队列已经封口，跑完自然退出）。
        let main_res = work(&jrx, &rtx);
        drop(rtx);
        for w in workers {
            match w.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => return Err(Error::Codec(e)),
                Err(_) => return Err(Error::Unsupported("视频 worker 线程 panic".into())),
            }
        }
        main_res.map_err(Error::Codec)?;

        // 结果乱序回来 → 按 GOP 序号归位，再**按写入序号**归并视频与音频。
        //
        // 用 `seq` 而不是 pts：串行那条路写的是源样本的展开顺序，而 pts 排不出那个
        // 顺序（一个视频包含多帧、音频样本夹在包之间）。按 pts 归并时，`V(33)` 与
        // `A(33)` 谁先谁后是由「相等时取视频」这条硬规则定的，与源无关 —— 于是
        // `--threads 2` 的产物连**文件大小**都和串行不同（ASF 按写入顺序攒包）。
        let mut gops: Vec<Vec<(u32, Vec<u8>, bool, usize)>> = vec![Vec::new(); n_gop];
        for (idx, out, se, np) in rrx {
            if idx < gops.len() {
                gops[idx] = out;
                sq_err += se;
                n_px += np;
            }
        }
        let mut vid: Vec<(usize, u32, &Vec<u8>, bool)> = Vec::with_capacity(frames);
        for g in &gops {
            for (pts, st, key, s) in g {
                vid.push((*s, *pts, st, *key));
            }
        }
        vid.sort_by_key(|(s, _, _, _)| *s);
        let mut aud: Vec<(usize, u32, &Vec<u8>)> = audio_buf.iter().map(|(p, d, s)| (*s, *p, d)).collect();
        aud.sort_by_key(|(s, _, _)| *s);
        // `seq` 全局唯一（视频帧与音频样本共用同一个计数器），所以不会有并列。
        let (mut i, mut j) = (0usize, 0usize);
        while i < vid.len() || j < aud.len() {
            let take_video = j >= aud.len() || (i < vid.len() && vid[i].0 < aud[j].0);
            if take_video {
                mux.write_video(vid[i].2, vid[i].3, vid[i].1)?;
                if vid[i].3 {
                    key_frames += 1;
                }
                i += 1;
            } else {
                mux.write_audio(aud[j].2, aud[j].1)?;
                j += 1;
            }
        }
        let wmv = mux.finish();
        write_out(output, &wmv)?;
        let psnr_db = if opts.verify && n_px > 0 {
            Some(psnr(sq_err, n_px))
        } else {
            None
        };
        return Ok(ConvertReport {
            frames,
            key_frames,
            audio_payloads,
            skipped_audio,
            bytes_in,
            bytes_out: wmv.len() as u64,
            psnr_db,
            video_kbps: None,
        });
    }

    while let Some(s) = demux.next()? {
        // 音频：直通（原样写载荷，时间戳照搬）
        if Some(s.stream) == audio_num {
            if opts.copy_audio {
                let pts = u32::try_from(s.timestamp_ms.max(0)).unwrap_or(0);
                mux.write_audio(&s.data, pts)?;
                audio_payloads += 1;
            } else {
                skipped_audio += 1;
            }
            continue;
        }
        if s.stream != vnum {
            continue;
        }
        // 一包可能出 0 帧也可能出多帧（H.264）；软件解码器恒一帧。
        let outs = dec.decode(&s.data, w, h, s.timestamp_ms)?;
        for (frame, fpts) in outs {
            let pts = u32::try_from(fpts.max(0))
                .map_err(|_| Error::Unsupported(format!("时间戳 {fpts} ms 超出 u32")))?;
            let (key, se, np) = encode_and_verify(&mut enc, &mut mux, &mut vdec, &frame, pts)?;
            key_frames += usize::from(key);
            sq_err += se;
            n_px += np;
            frames += 1;
            if let Some(max) = opts.max_frames {
                if frames >= max {
                    break;
                }
            }
        }
        if let Some(max) = opts.max_frames {
            if frames >= max {
                break;
            }
        }
    }
    // 解码器的尾巴（H.264 的重排缓冲）—— 不 flush 会整块丢。
    for (frame, fpts) in dec.flush()? {
        if let Some(max) = opts.max_frames {
            if frames >= max {
                break;
            }
        }
        let pts = u32::try_from(fpts.max(0))
            .map_err(|_| Error::Unsupported(format!("时间戳 {fpts} ms 超出 u32")))?;
        let (key, se, np) = encode_and_verify(&mut enc, &mut mux, &mut vdec, &frame, pts)?;
        key_frames += usize::from(key);
        sq_err += se;
        n_px += np;
        frames += 1;
    }

    let wmv = mux.finish();
    write_out(output, &wmv)?;

    let psnr_db = if opts.verify && n_px > 0 {
        Some(psnr(sq_err, n_px as u64))
    } else {
        None
    };

    Ok(ConvertReport {
        frames,
        key_frames,
        audio_payloads,
        skipped_audio,
        bytes_in,
        bytes_out: wmv.len() as u64,
        psnr_db,
        // `.wmv`（MP43）那条路还没有码率控制。
        video_kbps: None,
    })
}

// ==================== .mp4（MPEG-4 Part 2）那条路 ====================

/// 音频怎么进 `.mp4`。
///
/// 必须在读到第一个样本**之前**定下来 —— MP4 的 `stsd`（音频 sample entry）是
/// 封装器构造时就写死的，中途换不了。
struct AudioPlan {
    /// 源里的流号。
    stream: u8,
    /// 一个 PCM 采样点占多少字节（`声道数 × 2`）。
    ///
    /// ⚠️ MP4 的 `sowt` 轨里**一个采样点就是一条样本记录**（`stsz` 靠
    /// `default_sample_size` 压缩，`stts` 是一条 `(N, 1)`），所以写的时候要一个点一次。
    /// 见 `crates/v2v-mp4` 的模块文档。
    point: usize,
    /// 开头要丢掉的样本数（编码器延迟：WMA 两帧 / AAC 一帧）。直通时不用。
    skip: usize,
    /// 走哪条路（见 [`AudioSource`]）。
    kind: AudioSource,
}

#[cfg(feature = "mp3-ffi")]
use v2v_audio_ffi::Mp3Decoder;
#[cfg(not(feature = "mp3-ffi"))]
use v2v_mp3::Decoder as Mp3Decoder;

#[derive(Clone, Copy)]
enum AudioKind {
    Wma(u8),
    Aac,
    Mp3,
    Vorbis,
    Pcm,
}

fn classify_audio(af: &AudioFormat) -> Option<AudioKind> {
    match af.format_tag {
        0x0160 => Some(AudioKind::Wma(1)),
        0x0161 => Some(AudioKind::Wma(2)),
        0x00FF => Some(AudioKind::Aac),
        v2v_mp3::FORMAT_TAG => Some(AudioKind::Mp3),
        // Ogg 没有 WAVEFORMATEX，`v2v-ogg` 借 AVI 里 Vorbis 的那个 wFormatTag 来标识。
        v2v_ogg::VORBIS_FORMAT_TAG => Some(AudioKind::Vorbis),
        0x0001 if af.bits_per_sample == 16 => Some(AudioKind::Pcm),
        _ => None,
    }
}

/// 音频解码器 —— 源里那几种压缩音频。
///
/// 各解码器都吐同一种东西：**交织的小端 16 位 PCM**，值域 ±32768（不是 ±1）。
/// 下游（AAC 编码 / PCM 直通）只认这一个口径，所以差异收在这里。
pub enum AudioDecoder {
    /// WMA v1 / v2。一个 ASF 载荷里常装好几帧（superframe）。
    Wma(v2v_wma::WmaDecoder),
    /// AAC-LC（MP4 的 `mp4a`）。一个样本就是**一帧**，1024 个采样点。
    Aac(v2v_aac::Decoder),
    Mp3(Box<Mp3Decoder>),
    /// Vorbis（Ogg）。一个样本就是一个包，输出长度不固定
    /// （`Np/4 + N/4`，第一个包只 priming、输出 0 个）。
    Vorbis(Box<v2v_vorbis::Decoder>),
}

impl AudioDecoder {
    /// 解一个容器样本，返回交织 PCM。
    fn decode_to_pcm(&mut self, data: &[u8]) -> Result<Vec<u8>, String> {
        match self {
            Self::Wma(d) => {
                let frames = d.decode_superframe(data).map_err(|e| e.to_string())?;
                Ok(audio_frames_to_pcm(frames))
            }
            // AAC 的 `decode_frame` 返回「每声道一串 f32」—— 与 WMA 的一帧同形，
            // 包一层就能复用同一个交织函数。
            Self::Aac(d) => {
                let planes = d.decode_frame(data).map_err(|e| e.to_string())?;
                Ok(audio_frames_to_pcm(vec![planes]))
            }
            Self::Mp3(d) => d.feed(data).map(audio_frames_to_pcm).map_err(|e| e.to_string()),
            // ⚠️ Vorbis 吐的是 **±1 归一化**的 f32，而 `audio_frames_to_pcm` 的口径是
            // **±32768**（WMA / AAC 那两个解码器就是那么吐的）。差一个 32768 倍的
            // 单位差在听感上就是「一片死寂」或「满幅噪声」，而且不会报任何错 ——
            // 所以这里走 `planar_to_s16`（它自己负责定标、夹紧与四舍五入）。
            Self::Vorbis(d) => {
                // `decode_planes` 返回解码器**内部**的缓冲（零分配），`None` 表示
                // 这个包没有输出 —— 第一个包只 priming。别用 `decode`：那是它的
                // 拷贝版，会把每包 4 KiB × 声道数再复制一遍。
                let Some(planes) = d.decode_planes(data).map_err(|e| e.to_string())? else {
                    return Ok(Vec::new()); // 第一个包只 priming
                };
                let s16 = v2v_vorbis::planar_to_s16(planes);
                let mut out = Vec::with_capacity(s16.len() * 2);
                for v in s16 {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                Ok(out)
            }
        }
    }
}

/// 音频轨走哪条路。
pub enum AudioSource {
    /// 源本来就是 16 位 PCM：按采样点切块直接搬。
    Pcm,
    /// 源是 **AAC 且输出也是 AAC**：**原样搬帧**，完全不解码。
    ///
    /// 为什么要有这条：我们的 AAC 解码器还缺 PNS / 强度立体声（明确报
    /// `Unsupported`），而 ffmpeg 默认就会用 PNS —— 拿它解码再编码，等于
    /// 把「本来能无损搬过去」的音频卡在一个不支持的语法上。顺带还省掉
    /// 一次有损重编码。
    AacCopy,
    /// 要解成 PCM（WMA 源，或者 AAC 源但要输出 PCM）。
    Decode(AudioDecoder),
}

/// 决定音频轨怎么走。返回 `None` = 输出不带音频。
///
/// `aac_copy_ok`：输出也是 AAC 时能不能直通（由 `copy_audio` + 输出音频编码决定）。
fn plan_audio(
    demux: &dyn VideoSource,
    enabled: bool,
    aac_copy_ok: bool,
) -> Result<Option<AudioPlan>, Error> {
    if !enabled {
        return Ok(None);
    }
    let Some((num, af)) = demux.audio_stream() else {
        return Ok(None);
    };
    let point = af.channels as usize * 2;
    let plan = |kind, skip| AudioPlan {
        stream: num,
        point,
        skip,
        kind,
    };
    match classify_audio(&af) {
        Some(AudioKind::Wma(version)) => {
            let params = v2v_wma::WmaParams::new(
                version,
                af.channels as usize,
                af.sample_rate,
                af.avg_bytes_per_sec * 8,
                af.block_align as usize,
                &af.extra,
            )?;
            let decoder = v2v_wma::WmaDecoder::new(params.clone())?;
            // ⚠️ **编码器延迟**：WMA 编码器开头灌了两帧的静音，ffmpeg 的解码器
            // `skip_samples = frame_len * 2` 把它丢掉。不跟着丢，音频会整体晚
            // 两帧（44.1 kHz、帧长 2048 → 约 93 ms），与视频明显对不上。
            Ok(Some(plan(
                AudioSource::Decode(AudioDecoder::Wma(decoder)),
                params.frame_len * 2,
            )))
        }
        // AAC-LC（MP4 的 `mp4a`，`esds` 里的 AudioSpecificConfig 在 `extra`）。
        Some(AudioKind::Aac) => {
            if aac_copy_ok {
                return Ok(Some(plan(AudioSource::AacCopy, 0)));
            }
            let decoder = v2v_aac::Decoder::new(&af.extra)?;
            // ⚠️ **AAC 也有编码器延迟**，而且和 WMA 一样必须丢：
            // 第一帧交出的 1024 个样本是上一帧（全零）的重叠尾巴，不是原始波形
            // 的起点（`v2v_aac::Decoder::decode_frame` 的文档写死了这点）。
            // ffmpeg 靠 MP4 的 `edts`/`elst` 声明这个延迟，我们的解封装器不读 edts，
            // 所以按 AAC-LC 的定值 **1024** 丢。丢错了的表现是「音画差 23 ms」——
            // 画质、帧数、能不能解这些判据全都不会报警。
            let skip = decoder.frame_len;
            Ok(Some(plan(AudioSource::Decode(AudioDecoder::Aac(decoder)), skip)))
        }
        // 本来就是 16 位 PCM：不用解，直接搬。
        Some(AudioKind::Pcm) => Ok(Some(plan(AudioSource::Pcm, 0))),
        Some(AudioKind::Mp3) => {
            let decoder = Mp3Decoder::new(af.channels.into(), af.sample_rate)?;
            Ok(Some(plan(AudioSource::Decode(AudioDecoder::Mp3(Box::new(decoder))), 0)))
        }
        // Vorbis（Ogg）。`extra` 里是**三个头包原样拼接**，解码器要的是第 1 个
        // （识别头）和第 3 个（setup 头）—— 中间那个注释头得按长度字段跳过去。
        Some(AudioKind::Vorbis) => {
            let (id, _comment, setup) = v2v_ogg::split_vorbis_headers(&af.extra)?;
            let decoder = v2v_vorbis::Decoder::new(id, setup)?;
            // **不需要 skip**：Vorbis 的 priming 在解码器内部就处理掉了
            // （第一个块只做叠加准备、不吐样本），不像 WMA / AAC 那样要外部丢一帧。
            Ok(Some(plan(
                AudioSource::Decode(AudioDecoder::Vorbis(Box::new(decoder))),
                0,
            )))
        }
        None => Err(Error::Unsupported(format!(
            "音频是 0x{:04X}，`.mp4` 这条路支持 WMA、AAC-LC、MP3、Vorbis 与 16 位 PCM；\
             用 --no-audio 只转视频", af.format_tag
        ))),
    }
}

/// 把解出的逐声道 f32 交织成小端 16 位 PCM。
///
/// ⚠️ 解码器给的是**已经落在 `[-32768, 32767]` 的浮点**，不是 `[-1, 1)` ——
/// 直接截断即可，**不要**再乘 32768（乘了会整体溢出成噪声）。
/// 口径与 `crates/wma/tests/pcm.rs` 的对账测试一致。
fn audio_frames_to_pcm(frames: Vec<Vec<Vec<f32>>>) -> Vec<u8> {
    let mut out = Vec::new();
    for f in frames {
        let n = f.first().map_or(0, |p| p.len());
        out.reserve(n * f.len() * 2);
        for i in 0..n {
            for plane in &f {
                let v = plane[i].clamp(-32768.0, 32767.0) as i16;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    out
}

/// 一个「将要写进 muxer 的载荷」+ 它的**交错序号**。
///
/// 序号 = `(样本序号, 样本内序号)`。串行版里「来自样本 i 的事件」全部排在
/// 「来自样本 i+1 的事件」之前，所以这个键与串行版的事件顺序**逐一对齐** ——
/// 排序回放之后 `mdat` 的排布就与原版逐字节相同。
/// 音频尾巴（`flush_aac`）排在所有样本之后，用 `usize::MAX`。
struct Pending {
    key: (usize, usize),
    kind: PendingKind,
}

enum PendingKind {
    Video {
        data: Vec<u8>,
        key_frame: bool,
        duration: u32,
    },
    Audio {
        data: Vec<u8>,
        duration: u32,
    },
}

/// 编**一个 GOP** 的帧，返回（载荷, 关键帧数, 码控统计）。
///
/// `all_i` 对应 `-g 0`：那条路上每一帧都是独立的 I 帧（见 `ConvertOptions` 的说明），
/// 所以调 `encode_i_frame` 而不是 `encode_frame`（后者的 `0` 含义是「无 GOP、全 P」）。
fn encode_items(
    enc: &mut v2v_mp4v::Encoder,
    items: Vec<(usize, Frame, u32)>,
    all_i: bool,
) -> std::result::Result<(Vec<Pending>, usize, (u64, u64)), String> {
    let mut out = Vec::with_capacity(items.len());
    let mut key_frames = 0usize;
    for (idx, frame, duration) in items {
        let stream = if all_i {
            enc.encode_i_frame(&frame)
        } else {
            enc.encode_frame(&frame)
        }
        .map_err(|e| e.to_string())?;
        // 关键帧位来自编码器 —— 全 I 帧时 `stss` 会被整个省掉。
        if enc.last_key_frame {
            key_frames += 1;
        }
        out.push(Pending {
            key: (idx, 0),
            kind: PendingKind::Video {
                data: stream,
                key_frame: enc.last_key_frame,
                duration,
            },
        });
    }
    Ok((out, key_frames, enc.rate_control_stats().unwrap_or((0, 0))))
}

/// `.mp4` 那条路的**纯音频**分支：输入没有视频轨（`.ogg` / `.m4a` / 抽出来的音轨）。
///
/// 由 [`convert_to_mp4`] 在「没有视频轨、但有音频轨」时分派过来，**解封装器已经开着**
/// —— 这里不重开一遍文件。
///
/// 与两轨路径的差别只有三处：
/// 1. 没有视频编码器、没有 GOP 并行、没有 PSNR —— 整条链就是「解 → 编 → 写」；
/// 2. 封装器用 [`v2v_mp4::Mp4Muxer::audio_only`]，`moov` 里只有一个 `trak`；
/// 3. 时长只由音频决定。
///
/// ## 尾巴怎么处理
///
/// - **PCM**：一个采样点一条样本，所以按 [`VideoSource::audio_total_samples`]
///   （末页 granule / 索引里的真实长度）**逐点截断**，多一个点都不写 —— 精确。
/// - **AAC**：一帧必须是 1024 个采样点，最后一帧只能补零。声明在 `edts`/`elst`
///   里的时长是按样本数算的，所以解码出来会比源多**不到 1024 个点（< 23 ms）**。
///   要精确就得让 `elst.segment_duration` 用 granule 的值 —— 见 `TODO.md`。
/// - **AAC 直通**：帧本来就是源的，不动。
///
/// ## `max_frames` / `qscale` 这些参数
///
/// 都是**视频**的旋钮，这条路一概不用。`--no-audio` 在这里是自相矛盾
/// （纯音频输出不写音频 = 空文件），直接报错。
fn convert_audio_to_mp4(
    output: &Path,
    opts: &ConvertOptions,
    bytes_in: u64,
    mut demux: Box<dyn VideoSource>,
) -> Result<ConvertReport, Error> {
    if !opts.copy_audio {
        return Err(Error::Unsupported(
            "输入没有视频轨，`.mp4` 输出就只有音频 —— `--no-audio` 会得到一个空文件".into(),
        ));
    }
    let (_, af) = demux
        .audio_stream()
        .ok_or_else(|| Error::Unsupported("文件里既没有视频轨也没有音频轨".into()))?;
    let (channels, sample_rate) = (af.channels, af.sample_rate);
    if channels == 0 || sample_rate == 0 {
        return Err(Error::Unsupported(
            "音频格式信息不完整（声道数或采样率为 0）".into(),
        ));
    }

    // 输出也是 AAC 时，AAC 源可以**原样搬帧** —— 与两轨路径同一条理由：
    // 我们的 AAC 解码器还缺 PNS / 强度立体声（明确报 `Unsupported`），而 ffmpeg
    // 默认就会用 PNS。拿它解码再编码，等于把本来能无损搬过去的音频卡住。
    let aac_copy_ok = opts.audio == Mp4Audio::Aac;
    let plan = plan_audio(demux.as_ref(), true, aac_copy_ok)?
        .ok_or_else(|| Error::Unsupported("文件里没有音频轨".into()))?;
    let aac_copy = matches!(plan.kind, AudioSource::AacCopy);
    let point = plan.point;

    // 编码器必须先建 —— `AudioSpecificConfig` 是它吐出来的，而 `stsd` 建好就改不了。
    let mut aac = match (&plan.kind, opts.audio) {
        (AudioSource::AacCopy, _) => None,
        (_, Mp4Audio::Aac) => Some(v2v_aac::Encoder::new(v2v_aac::EncoderConfig {
            channels: channels as u8,
            sample_rate,
            bitrate: opts.aac_bitrate,
            threads: opts.threads,
            ms_stereo: opts.ms_stereo,
            kb_window: false,
        })?),
        (_, Mp4Audio::Pcm) => None,
    };

    // 真实采样点数（末页 granule）—— 只有 Ogg 有。两个用途：
    // ① `elst` 的 `segment_duration`（去掉末帧补零）；② PCM 逐点截断。
    let total_samples = demux.audio_total_samples();

    // 时间基一律取采样率：AAC 一帧 1024 个 tick，PCM 一个点 1 个 tick，
    // 两种都能正好落在秒上，不用管帧率。
    let track = match (aac_copy, aac.as_ref()) {
        (true, _) => v2v_mp4::AudioTrack {
            channels,
            sample_rate,
            timescale: sample_rate,
            avg_bitrate: af.avg_bytes_per_sec * 8,
            codec: v2v_mp4::AudioCodec::Es {
                object_type: 0x40, // MPEG-4 Audio
                // 直通时 DSI 必须用**源**的 AudioSpecificConfig。
                decoder_specific_info: af.extra.clone(),
            },
            // 源的 priming 还在帧里（不解码就没法丢），照两轨路径声明 1024。
            priming: 1024,
            // 直通时不知道源的真实长度（`stts` 的样本数含预热与补零，
            // 而我们不解码、也就没法反推）。让它退回「样本数 − 预热」。
            presentation_samples: None,
        },
        (false, Some(enc)) => v2v_mp4::AudioTrack {
            channels,
            sample_rate,
            timescale: sample_rate,
            avg_bitrate: opts.aac_bitrate,
            codec: v2v_mp4::AudioCodec::Es {
                object_type: 0x40,
                decoder_specific_info: enc.audio_specific_config().to_bytes(),
            },
            // AAC 编解码链的净延迟 = 一帧。不声明音频整体晚 23 ms，而所有
            // 「能不能解 / 帧数 / 时长」的判据都不会报警。
            priming: 1024,
            // **末尾那点补零要靠它去掉**：一帧必须 1024 个点，最后一帧只能补零，
            // 而 `stts` 把补零也算进样本数。声明真实长度，播放器才不会多放那点静音。
            presentation_samples: total_samples,
        },
        (false, None) => v2v_mp4::AudioTrack {
            channels,
            sample_rate,
            timescale: sample_rate,
            avg_bitrate: sample_rate * channels as u32 * 16,
            codec: v2v_mp4::AudioCodec::Pcm {
                bits: 16,
                big_endian: false,
            },
            // PCM 没有编码器延迟。
            priming: 0,
            // 一个采样点一条样本，没有补零 —— 时长天然精确，不需要额外声明。
            presentation_samples: None,
        },
    };
    let mut mux = v2v_mp4::Mp4Muxer::audio_only(track);

    let anum = plan.stream;
    let mut decoder = match plan.kind {
        AudioSource::Decode(d) => Some(d),
        _ => None,
    };
    let mut skip_left = plan.skip;
    // 真实长度（末页 granule）—— PCM 用它逐点截断。
    let limit = total_samples;
    let mut written = 0usize;
    let mut pending: Vec<Vec<f32>> = Vec::new();
    let mut marks: Vec<usize> = Vec::new();

    while let Some(s) = demux.next()? {
        if s.stream != anum {
            continue;
        }
        if aac_copy {
            // 一个样本就是一帧，时间基是采样率 —— 时长写 1024。
            mux.write_audio(&s.data, AAC_FRAME_SAMPLES as u32)?;
            written += AAC_FRAME_SAMPLES;
            continue;
        }
        let mut pcm = match decoder.as_mut() {
            Some(d) => d
                .decode_to_pcm(&s.data)
                .map_err(|e| Error::Unsupported(format!("音频解码失败：{e}")))?,
            None => s.data,
        };
        if skip_left > 0 {
            let drop = (skip_left * point).min(pcm.len());
            pcm.drain(..drop);
            skip_left -= drop / point;
        }
        if pcm.is_empty() {
            continue;
        }

        if let Some(enc) = aac.as_mut() {
            push_aac_pcm(&mut pending, &mut marks, &pcm, point, channels as usize, 0);
            // `emit` 的回调签名不带 `Result`（串行版和并行版共用同一份实现），
            // 所以写失败先存下来，出了闭包再报 —— 不要吞掉。
            let mut err: Option<Error> = None;
            {
                let mut emit = |d: &[u8], dur: u32, _at: usize| {
                    if err.is_none() {
                        if let Err(e) = mux.write_audio(d, dur) {
                            err = Some(Error::Mp4(e));
                        }
                    }
                };
                drain_aac_frames(enc, &mut pending, &mut marks, &mut emit, &mut written)?;
            }
            if let Some(e) = err {
                return Err(e);
            }
        } else {
            // PCM：一个采样点一条样本。超过真实长度的点直接不写。
            for c in pcm.chunks_exact(point) {
                if limit.is_some_and(|t| written as u64 >= t) {
                    break;
                }
                mux.write_audio(c, 1)?;
                written += 1;
            }
        }
    }

    // AAC 的尾巴：不足一帧的补零编出去（不编就丢掉最多 1023 个点）。
    if let Some(enc) = aac.as_mut() {
        let mut err: Option<Error> = None;
        {
            let mut emit = |d: &[u8], dur: u32, _at: usize| {
                if err.is_none() {
                    if let Err(e) = mux.write_audio(d, dur) {
                        err = Some(Error::Mp4(e));
                    }
                }
            };
            flush_aac(enc, &mut pending, &mut marks, &mut emit, &mut written)?;
        }
        if let Some(e) = err {
            return Err(e);
        }
    }

    let bytes = mux.finish();
    std::fs::write(output, &bytes)?;
    Ok(ConvertReport {
        frames: 0, // 这条路不解视频
        key_frames: 0,
        audio_payloads: written,
        skipped_audio: 0,
        bytes_in,
        bytes_out: bytes.len() as u64,
        psnr_db: None,
        video_kbps: None,
    })
}

/// `.mp4`（MPEG-4 Part 2 in MP4）那条路。
///
/// 与 `.wmv` 那条的三个实质差别：
///
/// 1. **视频必须重编码**成 MPEG-4 Part 2（MP43 进不了 MP4，见模块文档），而且目前是**全 I 帧**；
/// 2. **音频解成 PCM**（WMA 也进不了 MP4）；
/// 3. **没有校验** —— `.mp4` 这条路的 CLI 校验还没接（`mp4v` 解码器是有的）。
///
/// ## 帧率与时间基
///
/// 帧率必须在**建编码器之前**知道（要写进 VOL 的 `vop_time_increment_resolution`），
/// 而解封装器是单向流式的 —— 所以先预读开头几个样本定帧率，再把它们喂回去处理。
///
/// 视频轨的时间基取 **1000（毫秒）**，`stts` 里写**真实的帧间隔**。这样 29.97 / 23.976
/// 这类非整数帧率也不用去找最小公倍数，播放节奏就是源文件的节奏。
///
/// ⚠️ **但 VOL 里的整数帧率不是「只影响记账」** —— 早期这里是这么以为的，代价是一个
/// 真 bug：VOP 头的 `time_mod` 按**帧号**记（`frame_index % fps_num`），等于声明恒定
/// 帧率；`stts` 却写真实间隔。源是变帧率时两者对不上，ffmpeg 读回来会按 VOL 重排帧
/// （实测 300 帧 → 435 帧）。现在：不给 `--fps` 就**报错**，给了就按它重定时。
fn convert_to_mp4(
    input: &Path,
    output: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertReport, Error> {
    let bytes_in = std::fs::metadata(input)?.len();
    let mut demux = open_source(input)?;

    // 没有视频轨 —— 纯音频输入（`.ogg` / `.m4a` / 抽出来的音轨）。
    //
    // 这条路以前直接报错，于是 `.ogg` 只能 `--wav`：Vorbis 解码器写得再对，
    // 也进不了 MP4。现在分派到专门的分支，**复用已经打开的解封装器**。
    let Some(track) = demux.video_stream() else {
        return convert_audio_to_mp4(output, opts, bytes_in, demux);
    };
    let (vnum, w, h) = (track.number, track.width, track.height);

    // 源里那条音频轨的格式（有没有音频、采样率多少）—— 封装器的 `stsd` 要用。
    let src_audio = demux.audio_stream().map(|(_, af)| af);
    // ⚠️ `audio_stream() == None` 有两种意思：「本来就没音轨」和「有，但解不了」。
    // 后者不能悄悄跳过 —— 用户会拿到一个没声音的文件还以为转对了。目前只有
    // MPEG-PS 会落到这里（MP2 / AC-3 没有解码器），报错里直接给做法。
    if let Some(note) = demux.undecodable_audio() {
        if opts.copy_audio {
            return Err(Error::Unsupported(note.into()));
        }
    }
    // 「输出也是 AAC」才谈得上直通：源是 AAC、输出要 PCM 的话还是得解码。
    let aac_copy_ok = opts.copy_audio && opts.audio == Mp4Audio::Aac;
    let mut audio = plan_audio(demux.as_ref(), opts.copy_audio, aac_copy_ok)?;
    if src_audio.is_none() {
        audio = None; // 没有音频轨就别留下一个「以为有」的 plan
    }
    let aac_copy = matches!(audio.as_ref().map(|a| &a.kind), Some(AudioSource::AacCopy));
    let audio_num = audio.as_ref().map(|a| a.stream);
    // `--no-audio` 时源里的音频样本要计数，报告里说清楚跳过了多少。
    let skipped_num = if audio_num.is_none() {
        demux.audio_stream().map(|(n, _)| n)
    } else {
        None
    };

    // ---- 预读：攒够几个视频样本就能定帧率 ----
    //
    // 队列里存的是**原样**的样本，处理时按同样的顺序吐出来（用 VecDeque 的
    // `pop_front` —— 用 `Vec::pop` 会倒着放，那是个很难看出来的坑）。
    let mut queue: VecDeque<Sample> = VecDeque::new();
    let mut vts: Vec<i64> = Vec::new();
    while let Some(s) = demux.next()? {
        if s.stream == vnum {
            vts.push(s.timestamp_ms);
        }
        let enough = vts.len() >= FPS_PROBE_SAMPLES;
        queue.push_back(s);
        if enough {
            break;
        }
    }
    let fps = opts
        .fps
        .or_else(|| fps_from_timestamps(&vts))
        .unwrap_or(DEFAULT_FPS)
        .clamp(1, 120);

    // ---- 视频编码器配置：MPEG-4 Part 2 ----
    //
    // 编码器**实例**在 worker 线程里建（见下面「视频 GOP 并行」）——
    // 配置是 `Copy` 的，每个线程各拿一份。
    let mp4v_cfg = v2v_mp4v::EncoderConfig {
        width: w,
        height: h,
        fps_num: fps,
        qscale: opts.qscale,
        bitrate: opts.video_bitrate,
        keyframe_interval: opts.keyframe_interval,
        trellis: opts.trellis,
        speed: opts.speed,
        ..Default::default()
    };
    // `esds` 要的 DSI（VOS + 视觉对象 + VOL + 用户数据）与编码器**状态**无关，
    // 用一个临时实例取一次就够 —— 编码器实例现在归 worker 线程所有。
    let dsi = v2v_mp4v::Encoder::new(mp4v_cfg)?.decoder_specific_info();

    // ---- 封装器 ----
    //
    // ⚠️ `decoder_specific_info()` 必须在 `Mp4Muxer::new` 时给出去，之后改不了；
    // 它是「VOS + 视觉对象 + VOL + 用户数据」整段，`ffprobe` 靠它报 profile / level。
    const VTS: u32 = 1000;
    let vtrack = v2v_mp4::VideoTrack {
        width: w as u16,
        height: h as u16,
        timescale: VTS,
        codec: v2v_mp4::VideoCodec::Mp4v {
            decoder_specific_info: dsi,
        },
        avg_bitrate: 0,
    };
    // ---- 音频编码器（只在 `.mp4` + `Mp4Audio::Aac` + **不直通**时建）----
    //
    // ⚠️ AAC 的**每一帧必须是 1024 个采样点**（长窗），而 WMA 解码器吐出来的
    // 是一段一段不等长的 PCM。所以中间要有个「攒够 1024 再编」的缓冲 ——
    // 见下面的 `aac_pending`。
    let mut aac = match (&audio, &src_audio, opts.audio) {
        (Some(_), Some(af), Mp4Audio::Aac) if !aac_copy => {
            Some(v2v_aac::Encoder::new(v2v_aac::EncoderConfig {
                channels: af.channels as u8,
                sample_rate: af.sample_rate,
                bitrate: opts.aac_bitrate,
                threads: opts.threads,
                ms_stereo: opts.ms_stereo,
                kb_window: false,
            })?)
        }
        _ => None,
    };

    let mut mux = match (src_audio.as_ref(), aac.as_ref()) {
        // AAC 直通：编码方式与参数全部沿用**源**的，只搬帧。
        (Some(af), None) if aac_copy => v2v_mp4::Mp4Muxer::with_audio(
            vtrack,
            v2v_mp4::AudioTrack {
                channels: af.channels,
                sample_rate: af.sample_rate,
                timescale: af.sample_rate,
                avg_bitrate: af.avg_bytes_per_sec * 8,
                codec: v2v_mp4::AudioCodec::Es {
                    object_type: 0x40, // MPEG-4 Audio
                    // 直通时 DSI 必须用**源**的 AudioSpecificConfig —— 自己另写一份
                    // 就等于声明了一个和码流不符的配置。
                    decoder_specific_info: af.extra.clone(),
                },
                // 源流的 priming 还在帧里（我们不解码，也就没法「丢掉」它），
                // 所以输出照样要声明。AAC-LC 的编码器延迟固定是一个帧。
                // ⚠️ 我们的解封装器还不读源的 `edts`/`elst`，拿不到它声明的真实值；
                // 1024 是 AAC-LC 的定值，也是 ffmpeg 自己的写法。
                priming: 1024,
                // 直通时不知道源的真实长度（`stts` 的样本数含预热与补零，不解码就反推不出来）。
                presentation_samples: None,
            },
        ),
        (Some(af), Some(a)) => {
            v2v_mp4::Mp4Muxer::with_audio(
                vtrack,
                v2v_mp4::AudioTrack {
                    channels: af.channels,
                    sample_rate: af.sample_rate,
                    // AAC 的时间基取采样率：一帧 1024 个样本，`stts` 里写 1024。
                    // 这样「样本时长 × 时间基」正好落在秒上，不用管帧率。
                    timescale: af.sample_rate,
                    avg_bitrate: opts.aac_bitrate,
                    codec: v2v_mp4::AudioCodec::Es {
                        object_type: 0x40, // MPEG-4 Audio
                        decoder_specific_info: a.audio_specific_config().to_bytes(),
                    },
                    // **1024** —— AAC 编解码链的**净延迟**（一个 AAC 帧的编码器前瞻）。
                    // 不声明它，音频整体晚 23 ms —— 而画质、帧数、能不能解开这些判据
                    // 全都不会报警，只有对齐偏移看得见。
                    //
                    // 用 `edts`/`elst` 声明（让解码器跳过去），**不是**把输入开头剪掉 ——
                    // 剪掉的是真内容，而且时长会跟着短。
                    //
                    // ⚠️ 这里曾经是 `0`，理由是「实测没有延迟」—— 那次测量是**错的**：
                    // 对齐搜索的包络粒度太粗，周期性素材上真峰被假峰盖过。
                    // 换成**逐样本**互相关（真峰必须显著地赢）才量准。细节见 `TODO.md`。
                    priming: 1024,
                    // 两轨这条路拿不到源的**真实采样数**（ASF / AVI 没有 granule），
                    // 所以时长仍按「样本数 − 预热」估 —— 与加这个字段之前逐字节相同。
                    presentation_samples: None,
                },
            )
        }
        (Some(af), None) => v2v_mp4::Mp4Muxer::with_audio(
            vtrack,
            v2v_mp4::AudioTrack {
                channels: af.channels,
                sample_rate: af.sample_rate,
                // `sowt` 的时间基就是采样率（一个采样点 = 一个 tick）。
                timescale: af.sample_rate,
                avg_bitrate: af.sample_rate * af.channels as u32 * 16,
                codec: v2v_mp4::AudioCodec::Pcm {
                    bits: 16,
                    big_endian: false,
                },
                // PCM 没有编码器延迟（样本就是裸采样）。
                priming: 0,
                // 一个采样点一条样本，没有补零 —— 时长天然精确。
                presentation_samples: None,
            },
        ),
        _ => v2v_mp4::Mp4Muxer::new(vtrack),
    };

    let mut dec = open_video_decoder(track.fourcc, &track.extra, w, h)?;
    let mut frames = 0usize;
    let mut key_frames = 0usize;
    let mut skipped_audio = 0usize;

    // ---- 音频 worker：把「解 WMA + 编 AAC」整条链挪到另一个线程 ----
    //
    // 为什么能并行：AAC-LC **逐帧独立** —— 偏移搜索是「二分到最小可行偏移」，
    // `sf_offset_prev` 只决定从哪儿开始探、不决定答案（`v2v-aac` 的注释写死了这点），
    // WMA 解码也是逐帧流式的。所以音频那条链与视频那条互不依赖。
    //
    // ⚠️ **两边都不直接写 muxer**：`mdat` 是按 `write_video` / `write_audio` 的
    // **调用顺序**铺出来的（`finish()` 只补长度 + 追加 `moov`），所以并行之后必须
    // 把交错顺序**原样复现**。做法：给每个载荷记一个 `(样本序号, 样本内序号)`，
    // 收齐后按这个键排序回放 —— 与串行版的事件顺序逐一对齐。
    let a_point = audio.as_ref().map_or(0, |a| a.point);
    let a_channels = src_audio.as_ref().map_or(0, |af| af.channels as usize);
    // ---- 音频**两级流水线**：WMA 解码 → AAC 编码各占一个线程 ----
    //
    // 为什么拆：原来「WMA 解码 + AAC 编码」串在**同一个** worker 里，它的耗时是
    // **两者之和**。视频侧并行到 8 线程之后已经跑到 ~0.24 s，音频这条 0.47 s
    // 就成了 wall 的下界 —— 实测 `--pcm`（省掉 AAC 编码）wall 0.497 → **0.235**。
    // 拆成两级之后音频那条变成 **max(解码, 编码)**，与视频侧并列：
    // **wall = max(视频, 解码, 编码)**。
    //
    // ⚠️ **AAC 编码器是有状态的**（`sf_offset_prev` / `window_seq_prev` / 重叠历史），
    // 所以第二级必须是**单线程顺序**的 —— 这里正是，不要把它也拆开。
    let (tx_audio, rx_audio) = std::sync::mpsc::channel::<(usize, Vec<u8>)>();
    let (tx_pcm, rx_pcm) = std::sync::mpsc::channel::<(usize, Vec<u8>)>();
    let mut skip_left = audio.as_ref().map_or(0, |a| a.skip);
    // 把解码器从 plan 里拿出来（worker 需要 `'static` 的所有权）。
    // `AacCopy` / `Pcm` 没有解码器 —— 前者原样搬帧，后者原样搬采样点。
    let mut audio_dec = match audio.take() {
        Some(AudioPlan {
            kind: AudioSource::Decode(d),
            ..
        }) => Some(d),
        _ => None,
    };
    // 第一级：音频解码（直通时不解）+ 跳过编码器延迟。
    let check_audio_eof = opts.max_frames.is_none();
    let decode_worker = std::thread::spawn(move || -> std::result::Result<(), String> {
        while let Ok((idx, data)) = rx_audio.recv() {
            if aac_copy {
                // AAC 直通：帧原样往后传。**不丢 priming** —— 它已经在帧里了，
                // 丢掉等于把源的时间轴改短。
                if tx_pcm.send((idx, data)).is_err() {
                    break;
                }
                continue;
            }
            let mut pcm = match audio_dec.as_mut() {
                Some(d) => d.decode_to_pcm(&data)?,
                None => data,
            };
            if skip_left > 0 {
                let drop = (skip_left * a_point).min(pcm.len());
                pcm.drain(..drop);
                skip_left -= drop / a_point;
            }
            if tx_pcm.send((idx, pcm)).is_err() {
                break; // 编码侧已退出（出错），由下面的 join 报出来
            }
        }
        if check_audio_eof {
            if let Some(AudioDecoder::Mp3(d)) = audio_dec.as_ref() {
                d.finish().map_err(|e| e.to_string())?;
            }
        }
        Ok(())
    });
    // 第二级：AAC 编码（或 PCM / AAC 帧直通）。
    let mut aac_enc = aac.take();
    let audio_worker = std::thread::spawn(move || -> std::result::Result<(Vec<Pending>, usize), String> {
        let mut out: Vec<Pending> = Vec::new();
        let mut pending: Vec<Vec<f32>> = Vec::new();
        // 每帧「攒够时的载荷序号」—— 见 `push_aac_pcm` 的说明。
        let mut marks: Vec<usize> = Vec::new();
        let mut audio_points = 0usize;
        while let Ok((idx, pcm)) = rx_pcm.recv() {
            if aac_copy {
                // AAC 直通：一个样本就是一帧（1024 个采样点 = 1024 个 tick）。
                out.push(Pending {
                    key: (idx, 0),
                    kind: PendingKind::Audio {
                        data: pcm,
                        duration: 1024,
                    },
                });
                audio_points += 1024;
                continue;
            }
            if let Some(enc) = aac_enc.as_mut() {
                // ---- AAC：攒够 1024 个采样点再编一帧 ----
                //
                // 源 PCM 是「交织的小端 16 位」，AAC 编码器要的是
                // 「每声道一条、f32、范围 ±32768」——所以要先拆开、归一。
                push_aac_pcm(&mut pending, &mut marks, &pcm, a_point, a_channels, idx);
                {
                    // ⚠️ key 的「样本序号」用 `emit` 传进来的那个（不是外层的 `idx`）：
                    // 批量编码时一帧可能跨好几个载荷，用同一个 idx 会让 `mdat` 的
                    // 交错顺序变掉 —— 而 `mdat` 是按写入调用顺序铺的。
                    let mut emit = |d: &[u8], dur: u32, at: usize| {
                        out.push(Pending {
                            key: (at, 0),
                            kind: PendingKind::Audio {
                                data: d.to_vec(),
                                duration: dur,
                            },
                        });
                    };
                    drain_aac_frames(enc, &mut pending, &mut marks, &mut emit, &mut audio_points)
                        .map_err(|e| e.to_string())?;
                }
                continue;
            }
            for (j, c) in pcm.chunks_exact(a_point).enumerate() {
                out.push(Pending {
                    key: (idx, j),
                    kind: PendingKind::Audio {
                        data: c.to_vec(),
                        duration: 1,
                    },
                });
                audio_points += 1;
            }
        }
        // 收尾：把 AAC 的尾巴（不足 1024 个采样点）补零编出去。
        if let Some(enc) = aac_enc.as_mut() {
            {
                let mut emit = |d: &[u8], dur: u32, at: usize| {
                    out.push(Pending {
                        key: (at, 0),
                        kind: PendingKind::Audio {
                            data: d.to_vec(),
                            duration: dur,
                        },
                    });
                };
                flush_aac(enc, &mut pending, &mut marks, &mut emit, &mut audio_points)
                    .map_err(|e| e.to_string())?;
            }
        }
        Ok((out, audio_points))
    });

    // ---- 视频 worker 池：GOP 并行 ----
    //
    // ⚠️ **这条不是逐字节不变的**（与上面音频 worker 不同）：`mv_prev`（运动估计的
    // 第三个起点）与码控的 `cur_qscale` 都**跨 GOP 延续**，按 GOP 并行就必须重置它们 ——
    // 代价是每个 GOP 的第一个 P 帧少一个搜索起点、码控从头收敛。
    // 所以**单线程（默认）仍沿用同一个编码器**、跨 GOP 连续，与老行为逐字节相同；
    // 只有 `--threads > 1` 才每个 GOP 起一个全新编码器。
    //
    // GOP 边界与编码器内部的判据一致（`frames_since_i >= keyframe_interval`，
    // 首帧恒 I）—— 所以按 `gop_len` 切出来的每一块，第一帧正好是 I 帧。
    // `-g 0`（全 I 帧）时每帧独立，`gop_len = 1`。
    let all_i = opts.keyframe_interval == 0;
    let gop_len = if all_i { 1 } else { opts.keyframe_interval };
    // 解码池与编码池**分核**。实测 1080p 上「解码 : 编码」约 **1 : 3**
    // （每帧解码 ~10 ms、mp4v 编码 ~30 ms），所以解码拿 1/4 的核才均衡 ——
    // 给多了反而把编码饿死（实测 6 解 / 2 编比 2 解 / 6 编慢一倍多）。
    // 并行解码的前提是「从任意 I 帧起解 == 整条链解到那里」，逐个编码器验证过：
    // - **WMV3（VC-1）**：`crates/vc1/tests/gop_start.rs`（真样本 278 个关键帧全查，0 差）→ **开**。
    // - **MP43**：`crates/msmpeg4/tests/gop_start.rs`（自编 6 条 GOP 全查，0 差）→ **也正确，
    //   但不开**：实测开了更慢（300 帧 8 线程：串行解码 2.09/2.24 s，池 2.58/2.93 s，
    //   产物 md5 相同）。原因是 MP43 的解码只有 VC-1 的 1/3 工作量 —— 串行解码本来就
    //   在**主线程**上与编码 worker 重叠着跑，再抽核出来反而把编码饿死。
    //   要开就把它加进下面这行（代码路径是通的，`DecKind::Mp43` 就是它）。
    // - **WMV1 / WMV2**：WMV2 挂着 `IntraX8.prediction_table`（上游只在初始化清一次、
    //   **跨帧累积**），新解码器是全零表，j_type 流会解出不同像素；WMV1 的 `bit_rate`
    //   有可能不在 I 帧上出现（`br == 0` 时延续旧值）—— 两者都没有可验证的流，串行。
    // - **mp4v（MPEG-4 Part 2）**：等价性已验（`crates/mp4v/tests/ffmpeg_roundtrip.rs`
    //   的 `decoding_from_a_later_i_frame_matches_the_whole_chain`，逐字节 0 差），
    //   但**不开**：实测比串行还慢（500 帧 8 线程，串行 1.36 s vs 池 1.45~1.81 s）。
    //   原因和 MP43 那条一样 —— 解码只占这条链路 25%，而它**本来就在主线程上与
    //   编码 worker 重叠着跑**，抽核出来建池只是把重叠变成排队。
    let dec_can_parallel = track.fourcc == WMV3;
    let par_decode = opts.threads > 1 && dec_can_parallel && gop_len > 1;
    // 解码**恒给 2 路**，剩下的全给编码。这不符合「按工作量比例分核」的直觉，
    // 但两个阶段的可伸缩性差一个量级（`crates/vc1/tests/decode_parallel_bench.rs`，
    // 500 帧 / 720p / GOP 12）：VC-1 解码 1 worker 1.086 s，2 worker **0.553 s（1.96×）**，
    // 4 worker 0.297 s（3.65×），8 worker 0.213 s（5.11×）。2 路就把它压到编码之下；
    // 而编码是这条链的真瓶颈（纯编码 500 帧约 4.75 s，除以编码 worker 数）——
    // 再给解码多分核纯粹是浪费。旧写法 `threads / 4` 是拿「1080p 解码 10 ms、
    // 编码 30 ms」估的 1:3，那是**串行**链路上的单帧耗时，并行后不成立。
    //
    // 720p / 500 帧 / `-g 50`，各 3~4 轮取中位数：
    //
    // | 线程 | n_dec=2 | n_dec=4 |
    // |---|---:|---:|
    // | 4 | **1.90 s** | 3.70 s |
    // | 6 | **1.55 s** | 2.06 s |
    // | 8 | 1.62 s | 1.52 s |
    //
    // 4 / 6 线程上 2 路明显更优（4 线程那档差了近一倍）；8 线程时两者打平。
    // `n_dec=1` 反而更差（8 线程 1.73 s）—— **1 路解码自己就成了瓶颈**，
    // 这也印证了「解码不是不需要并行，而是不需要很多并行」。
    let n_dec = if par_decode {
        2.min(opts.threads.saturating_sub(1).max(1))
    } else {
        0
    };
    let nthreads = if par_decode {
        opts.threads.saturating_sub(n_dec).max(1)
    } else {
        opts.threads.max(1)
    };
    // 有界通道：解码（主线程）领先编码（worker）最多 `2 * nthreads` 个 GOP，
    // 解码帧就不会堆在内存里（一帧 320×240 的 YUV 是 115 KB）。
    let (vtx, vrx) = std::sync::mpsc::sync_channel::<Vec<(usize, Frame, u32)>>(2 * nthreads);
    let vrx = std::sync::Arc::new(std::sync::Mutex::new(vrx));
    let (otx, orx) = std::sync::mpsc::channel::<(Vec<Pending>, usize, (u64, u64))>();

    // 一个 worker 的活：不停从队列领一块 GOP、编完把结果发回去。
    //
    // 抽成闭包是为了**主线程也能跑它** —— 主线程解码那一趟约占全程 6%，跑完就闲着了，
    // 8 核上等于白丢一个核。所以 worker 数 = `threads − 1`，主线程喂完最后一块就下场补上。
    // （`.wmv` 那条路一开始就是这么写的；这条是补上的。）
    let work = move |vrx: &std::sync::Arc<
        std::sync::Mutex<std::sync::mpsc::Receiver<Vec<(usize, Frame, u32)>>>,
    >,
                     otx: &std::sync::mpsc::Sender<(Vec<Pending>, usize, (u64, u64))>|
          -> std::result::Result<(), String> {
        // 单线程时只建一次编码器，跨 GOP 连续（= 老行为）。
        let mut keep = if nthreads == 1 {
            Some(v2v_mp4v::Encoder::new(mp4v_cfg).map_err(|e| e.to_string())?)
        } else {
            None
        };
        loop {
            let job = {
                let rx = vrx.lock().map_err(|e| e.to_string())?;
                rx.recv()
            };
            let Ok(items) = job else { break };
            let (out, kf, stats) = match keep.as_mut() {
                Some(enc) => encode_items(enc, items, all_i)?,
                None => {
                    let mut enc =
                        v2v_mp4v::Encoder::new(mp4v_cfg).map_err(|e| e.to_string())?;
                    encode_items(&mut enc, items, all_i)?
                }
            };
            otx.send((out, kf, stats)).map_err(|e| e.to_string())?;
        }
        Ok(())
    };

    // ⚠️ **至少留一个 worker**：`threads == 1` 时 `nthreads - 1` 是 0，而 GOP 通道是
    // **有界**的（容量 `2 × nthreads`）—— 没有消费者时主线程喂到第 3 块就永久阻塞。
    // （`.wmv` 那条只在 `threads > 1` 时进，所以没这个坑；这条两条都要成立。）
    // ⚠️ **worker 数 = nthreads**（不是 nthreads-1）。
    //
    // 原来留一个核给主线程「最后下场编」，但主线程在**读循环期间**要解码、拿不到活 ——
    // 实测 `--threads 2` 只跑 1 个编码线程（7.31 → 7.14 s，等于没加速）。改成按
    // `nthreads` 起 worker 之后，2 线程才真的是 2 个编码线程。
    // `nthreads == 1` 时仍至少留一个 worker —— 否则有界通道没人消费，读循环会死锁。
    // 输出不受影响：`nthreads > 1` 时每个 GOP 本来就是全新编码器，worker 数不参与判决。
    let nworkers = nthreads.max(1);
    let mut vworkers = Vec::with_capacity(nworkers);
    for _ in 0..nworkers {
        let vrx = std::sync::Arc::clone(&vrx);
        let otx = otx.clone();
        vworkers.push(std::thread::spawn(move || work(&vrx, &otx)));
    }

    // 上一帧的视频时间戳（毫秒）—— `stts` 写的是**真实间隔**。
    let mut prev_vts: Option<i64> = None;
    // 名义帧时长：`stts` 里第一帧没有前驱可比，用它兜底。
    //
    // ⚠️ 不能用「样本时间戳的差」兜底 —— MP4 的样本是**解码顺序**、时间戳是 PTS，
    // 带 B 帧时第一帧的差值可能是 167 ms（实测），那一帧的时长就被写坏了。
    let nominal_dur = (VTS as f64 / f64::from(fps)).round().max(1.0) as u32;
    let mut last_dur = nominal_dur;
    // 帧间隔的分布 —— 用来判「源是不是变帧率」。
    //
    // ⚠️ **为什么必须判**：`.mp4` 这条路的 VOP 头里 `time_mod` 是按**帧号**记的
    // （`frame_index % fps_num`），等于声明「恒定帧率」；而 `stts` 写的是**真实间隔**。
    // 源是变帧率时这两件事对不上 —— 实测 ffmpeg 读回来会把 300 帧展开成 435 帧
    // （见 TODO 的「MP43/WMV1 封装时间戳」）。所以：**没显式给 `--fps` 就不许静默
    // 产出这种自相矛盾的文件**；给了 `--fps` 就按它重定时，让两边一致。
    //
    // ⚠️ **量的是「会写进 `stts` 的那个数」**，不是样本时间戳的差。两者只在
    // 「解码顺序 == 显示顺序」时一致；H.264 有重排，样本的差是脏的（见 `fps_from_timestamps`
    // 的注释）。所以这条路在下面按**出帧 pts** 记，只有并行解码那条路（没有重排的
    // VC-1 / MP43）才用样本的差。
    let explicit_fps = opts.fps.is_some();
    let (mut dur_min, mut dur_max) = (u32::MAX, 0u32);
    let mut stop = false;
    let mut sample_idx = 0usize;
    // 攒够一个 GOP 就派给 worker。
    let mut gop_buf: Vec<(usize, Frame, u32)> = Vec::with_capacity(gop_len);
    // 上一个**交出去**的帧的 pts（毫秒）。时长按它算 —— H.264 重排之后
    // 「样本的时间戳」和「帧的显示时间」不是一回事。
    let mut prev_out_pts: Option<i64> = None;

    // ---- 视频**解码池**：按 GOP 独立解 ----
    //
    // 前提是「从任意 I 帧起解 == 整条链解到那里」，由 `crates/vc1/tests/gop_start.rs`
    // 钉着（真样本上抽查 50 个关键帧，逐像素 0 差）。
    //
    // ⚠️ **只对 VC-1 开**：MS-MPEG-4 那套的跨帧状态（`flipflop_rounding` / `Stats` /
    // WMV2 的 IntraX8）还没验过，别顺手打开。
    // ⚠️ `par_decode == false` 时**走下面那条串行老路，一个字节都不变**。
    let mut sample_gop: Vec<(usize, Vec<u8>, u32)> = Vec::with_capacity(gop_len);
    let mut gop_seq = 0usize;
    let mut dec_txs: Vec<std::sync::mpsc::SyncSender<Vec<(usize, Vec<u8>, u32)>>> = Vec::new();
    let mut dec_workers: Vec<std::thread::JoinHandle<()>> = Vec::new();
    let mut collector: Option<std::thread::JoinHandle<std::result::Result<(), String>>> = None;
    if par_decode {
        #[derive(Clone)]
        enum DecKind {
            Vc1,
            Mp43,
        }
        let kind = if track.fourcc == WMV3 { DecKind::Vc1 } else { DecKind::Mp43 };
        let extra = track.extra.clone();
        // 每个 worker 一条**专用**结果通道：派活与取活都是轮转，收端按同样的轮转顺序
        // 取就天然保持了全局顺序 —— 不需要重排缓冲。
        let mut res_rxs = Vec::new();
        for _ in 0..n_dec {
            let kind = kind.clone();
            let extra = extra.clone();
            let (jtx, jrx) = std::sync::mpsc::sync_channel::<Vec<(usize, Vec<u8>, u32)>>(2);
            let (rtx, rrx) =
                std::sync::mpsc::sync_channel::<std::result::Result<Vec<(usize, Frame, u32)>, String>>(2);
            res_rxs.push(rrx);
            dec_txs.push(jtx);
            dec_workers.push(std::thread::spawn(move || {
                while let Ok(gop) = jrx.recv() {
                    let r = (|| -> std::result::Result<Vec<(usize, Frame, u32)>, String> {
                        // 每条 GOP 一条**全新的**解码器（前提就是它和串行链等价）。
                        let mut out = Vec::with_capacity(gop.len());
                        match kind {
                            DecKind::Vc1 => {
                                let seq = v2v_vc1::SeqHeader::parse(&extra)
                                    .map_err(|e| e.to_string())?;
                                let mut d =
                                    v2v_vc1::Decoder::new(seq, w, h).map_err(|e| e.to_string())?;
                                for (idx, data, dur) in gop {
                                    d.decode_frame(&data).map_err(|e| e.to_string())?;
                                    let f = d.frame();
                                    out.push((
                                        idx,
                                        Frame {
                                            width: f.width,
                                            height: f.height,
                                            y: f.y,
                                            u: f.u,
                                            v: f.v,
                                        },
                                        dur,
                                    ));
                                }
                            }
                            DecKind::Mp43 => {
                                let mut d = Decoder::with_version(Version::V3);
                                for (idx, data, dur) in gop {
                                    let f = d.decode(&data, w, h).map_err(|e| e.to_string())?;
                                    out.push((
                                        idx,
                                        Frame {
                                            width: f.width,
                                            height: f.height,
                                            y: f.y,
                                            u: f.u,
                                            v: f.v,
                                        },
                                        dur,
                                    ));
                                }
                            }
                        }
                        Ok(out)
                    })();
                    let failed = r.is_err();
                    if rtx.send(r).is_err() || failed {
                        break;
                    }
                }
            }));
        }
        // 收端：按轮转顺序取，再把帧**重新按编码器的 GOP 长度**切块 ——
        // 这样编码器看到的分批与串行版完全一样，输出不受影响。
        let vtx_c = vtx.clone();
        collector = Some(std::thread::spawn(move || -> std::result::Result<(), String> {
            let mut batch: Vec<(usize, Frame, u32)> = Vec::with_capacity(gop_len);
            let mut cur = 0usize;
            loop {
                match res_rxs[cur].recv() {
                    Ok(Ok(gop)) => {
                        for it in gop {
                            batch.push(it);
                            if batch.len() >= gop_len {
                                vtx_c
                                    .send(std::mem::take(&mut batch))
                                    .map_err(|_| "视频线程提前退出".to_string())?;
                                batch = Vec::with_capacity(gop_len);
                            }
                        }
                        cur = (cur + 1) % n_dec;
                    }
                    Ok(Err(e)) => return Err(e),
                    Err(_) => break,
                }
            }
            if !batch.is_empty() {
                vtx_c.send(batch).map_err(|_| "视频线程提前退出".to_string())?;
            }
            Ok(())
        }));
    }

    loop {
        let s = match queue.pop_front() {
            Some(s) => Some(s),
            None if !stop => demux.next()?,
            None => None,
        };
        let Some(s) = s else { break };
        let idx = sample_idx;
        sample_idx += 1;

        // 最后一个已收视频样本的结束时刻（毫秒）。还没收到视频时给 `i64::MAX`，
        // 这样开头的音频不会被误裁。
        let video_end_ms = prev_vts.map_or(i64::MAX, |p| p + i64::from(last_dur));

        // ---- 音频：原样转给 worker（它自己解 WMA、编 AAC）----
        if Some(s.stream) == audio_num {
            // ⚠️ **`-n` 到了之后，队列里预读的音频样本不能无条件转发。**
            //
            // 上面为了探帧率预读了 8 个样本（见下面的注释）。`-n` 触发后主循环
            // 只是「不再解视频」，队列里那 8 个样本还会被走一遍 —— 其中音频会被
            // 照常转给 worker。实测后果：**10 s 的视频配了 12.1 s 的音频**，
            // 产物多出约 2 s，播放器尾部会多一段声音（视频已停）。
            //
            // 正解是按**时间戳**裁：只放行仍落在视频时长之内的音频样本。
            // `video_end_ms` 是最后一个已收视频样本的「起点 + 时长」，
            // 在 `stop` 置位之后就固定了（stop 后不再更新 `prev_vts` / `last_dur`）。
            if stop && s.timestamp_ms >= video_end_ms {
                continue;
            }
            if tx_audio.send((idx, s.data)).is_err() {
                break; // worker 已退出（出错），由下面的 join 报出来
            }
            continue;
        }
        if Some(s.stream) == skipped_num {
            skipped_audio += 1;
            continue;
        }
        if s.stream != vnum {
            continue;
        }

        // `--max-frames` 到了就**不再解视频**，但队列里剩下的音频还要转给 worker。
        //
        // ⚠️ 这一句是必需的，不是防御性代码：上面为了探帧率**预读了 8 个样本**，
        // 那 8 个在 `stop` 之后仍然躺在 `queue` 里 —— 少了这句，`-n 6` 会产出 8 帧
        // （实测过，`.mp4` 那条路；`.wmv` 那条路没有预读，所以不受影响）。
        if stop {
            continue;
        }

        // ---- 视频 ----
        //
        // 样本时间戳的差 —— **只对没有重排的解码器成立**（解码顺序 == 显示顺序）。
        // 并行解码那条路（VC-1 / MP43）走这里；带 B 帧的 H.264 由下面按出帧 pts 算。
        if let Some(p) = prev_vts {
            let d = s.timestamp_ms - p;
            if d > 0 {
                last_dur = d.min(u32::MAX as i64) as u32;
                if par_decode {
                    dur_min = dur_min.min(last_dur);
                    dur_max = dur_max.max(last_dur);
                }
            }
        }
        prev_vts = Some(s.timestamp_ms);
        // 显式给了 `--fps`：按它**重定时**（`stts` 与 VOL 的 `time_mod` 才对得上）。
        // 不给就保留源的真实间隔 —— 这是本仓「不改写源时间轴」的立场。
        if explicit_fps {
            last_dur = nominal_dur;
        }

        if par_decode {
            // ---- 并行解码：把**样本**攒成 GOP 派给解码池，本线程不解 ----
            // 新 GOP 的边界：当前样本是关键帧、且手上已经攒了东西。
            if s.key_frame && !sample_gop.is_empty() {
                let gop = std::mem::take(&mut sample_gop);
                dec_txs[gop_seq % dec_txs.len()]
                    .send(gop)
                    .map_err(|_| Error::Io(std::io::Error::other("解码线程提前退出")))?;
                gop_seq += 1;
                sample_gop = Vec::with_capacity(gop_len);
            }
            sample_gop.push((idx, s.data, last_dur));
            frames += 1;
        } else {
            // 一包可能出 0 帧也可能出多帧（H.264）；软件解码器恒一帧。
            let outs = dec.decode(&s.data, w, h, s.timestamp_ms)?;
            // ⚠️ **`-g 0` 在 `.mp4` 这条路上就是「全 I 帧」** ——
            // 这条路的默认值是 0（每个 I 帧都独立可解，见 `ConvertOptions` 的说明），
            // 所以 worker 那边不能直接调 `encode_frame`（在 `mp4v` 里 `0` 的含义是
            // 「无 GOP」，会编 P 帧、而且第一个 P 帧会因为没有参考帧而报错）——
            // `all_i` 就是为这个传进去的。
            for (frame, fpts) in outs {
                // 时长按**帧自己的 pts** 算（`stts` 写真实间隔）：H.264 重排之后
                // 「这一包的时间戳」和「这一帧的显示时间」不是一回事，用样本的会错位。
                let measured = if explicit_fps {
                    None
                } else {
                    frame_dur(&mut prev_out_pts, fpts)
                };
                let dur = if explicit_fps {
                    last_dur
                } else {
                    measured.unwrap_or(nominal_dur)
                };
                // 变帧率只看**量到的**间隔 —— 第一帧的时长是兜底值，计进去会污染极差。
                if let Some(d) = measured {
                    dur_min = dur_min.min(d);
                    dur_max = dur_max.max(d);
                }
                gop_buf.push((idx, frame, dur));
                frames += 1;
                if gop_buf.len() >= gop_len {
                    vtx.send(std::mem::take(&mut gop_buf))
                        .map_err(|_| Error::Io(std::io::Error::other("视频线程提前退出")))?;
                }
            }
        }
        if let Some(max) = opts.max_frames {
            if frames >= max {
                stop = true;
                // 已经预读进队列的音频还要写完，所以不能直接 break。
            }
        }
    }
    // 最后一块不满一个 GOP 也要发出去。
    if par_decode {
        if !sample_gop.is_empty() {
            let gop = std::mem::take(&mut sample_gop);
            dec_txs[gop_seq % dec_txs.len()]
                .send(gop)
                .map_err(|_| Error::Io(std::io::Error::other("解码线程提前退出")))?;
        }
        // 关掉派活端 → worker 收工 → 收端取完最后一块也收工。
        drop(dec_txs);
        for h in dec_workers {
            let _ = h.join();
        }
        if let Some(c) = collector {
            match c.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    return Err(Error::Io(std::io::Error::other(format!("视频解码线程：{e}"))))
                }
                Err(_) => return Err(Error::Io(std::io::Error::other("视频解码线程 panic"))),
            }
        }
    } else {
        // 解码器的尾巴（H.264 的重排缓冲）—— 不排空会整块丢，而且丢的正是结尾。
        //
        // ⚠️ key 要给**递增**的：`mdat` 是按 key 的交错顺序铺的，所有尾帧共用一个
        // `sample_idx` 会让它们挤在同一个位置上（顺序靠稳定排序兜住，但交错就散了）。
        // 尾帧的显示时间本来就是最后，放在最后是对的。
        let mut tail_key = sample_idx;
        for (frame, fpts) in dec.flush()? {
            if let Some(max) = opts.max_frames {
                if frames >= max {
                    break;
                }
            }
            let measured = if explicit_fps {
                None
            } else {
                frame_dur(&mut prev_out_pts, fpts)
            };
            let dur = if explicit_fps {
                last_dur
            } else {
                measured.unwrap_or(nominal_dur)
            };
            if let Some(d) = measured {
                dur_min = dur_min.min(d);
                dur_max = dur_max.max(d);
            }
            gop_buf.push((tail_key, frame, dur));
            tail_key += 1;
            frames += 1;
            if gop_buf.len() >= gop_len {
                vtx.send(std::mem::take(&mut gop_buf))
                    .map_err(|_| Error::Io(std::io::Error::other("视频线程提前退出")))?;
            }
        }
        if !gop_buf.is_empty() {
            vtx.send(std::mem::take(&mut gop_buf))
                .map_err(|_| Error::Io(std::io::Error::other("视频线程提前退出")))?;
        }
    }
    drop(vtx);

    // 关掉发送端：worker 把剩下的样本处理完、编掉 AAC 的尾巴之后退出。
    drop(tx_audio);

    // **主线程下场编**（队列已经封口，跑完自然退出）。音频那两条线程一直在并行跑着，
    // 这里不用等它们 —— 等它们会白白空出一个核。
    //
    // ⚠️ **只有 `nthreads > 1` 才能下场**：`nthreads == 1`（`--threads 1`，以及并行解码
    // 时 `threads - n_dec == 1`）时那个唯一的 worker 用的是**跨 GOP 的持久编码器**
    // （`keep = Some(...)`），而主线程如果也跑 `work` 就会**再建一个**持久编码器 ——
    // 两个 encoder 抢同一个 GOP 队列，谁拿到哪批由调度决定：主线程那份 `frame_index`
    // 从 0 起（VOP 的 `time_mod`/`time_incr` 与全局帧号对不上）、`mv_prev` 也是空的
    // （首帧 ME 少一个时间预测起点）→ 产物不是逐字节确定、VOP 时间轴也不对。
    // （`nthreads > 1` 时每个 GOP 本来就是全新编码器，主线程帮忙是安全且确定的。）
    let main_res = if nthreads > 1 { work(&vrx, &otx) } else { Ok(()) };
    drop(otx);

    // 解码线程退出 → 它的 `tx_pcm` 随之 drop → 编码线程收完尾巴后自然退出。
    match decode_worker.join() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(Error::Io(std::io::Error::other(format!("音频解码线程：{e}")))),
        Err(_) => return Err(Error::Io(std::io::Error::other("音频解码线程 panic"))),
    }
    // worker 报的累计值只用来交叉检查，报告里的数在裁剪之后重新数（见下面）。
    let (mut audio_events, worker_points) = match audio_worker.join() {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => return Err(Error::Io(std::io::Error::other(format!("音频编码线程：{e}")))),
        Err(_) => return Err(Error::Io(std::io::Error::other("音频编码线程 panic"))),
    };

    // 视频 worker 收尾：等全部退出，再把结果收齐（`orx.iter()` 在所有 `otx`
    // 都随线程一起 drop 之后自然结束）。
    for wk in vworkers {
        match wk.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(Error::Io(std::io::Error::other(format!("视频线程：{e}")))),
            Err(_) => return Err(Error::Io(std::io::Error::other("视频线程 panic"))),
        }
    }
    if let Err(e) = main_res {
        return Err(Error::Io(std::io::Error::other(format!("视频（主线程）：{e}"))));
    }
    let mut video_events: Vec<Pending> = Vec::with_capacity(frames);
    let mut rate_stats = (0u64, 0u64);
    for (out, kf, st) in orx.iter() {
        video_events.extend(out);
        key_frames += kf;
        rate_stats.0 += st.0;
        rate_stats.1 += st.1;
    }

    // ---- 音频裁到视频时长 ----
    //
    // ⚠️ `-n N` 只限**视频帧**，但音频载荷是按 ASF 包送来的，落在预读队列里的
    // 那部分会被照常解码、编码。实测后果：**10 s 的视频配了 12.1 s 的音频**
    // （570 个 AAC 帧对 480 个），产物多出约 2 s 尾巴。
    //
    // 修法：在回放前按**采样点数**裁掉超出视频时长的音频。目标采样点数 =
    // `frames / fps` 秒 × 采样率。`duration` 对 AAC 帧是 1024（采样点）、
    // 对 PCM 是 1（每采样点），单位一致，可以累计。
    //
    // 整帧裁掉（不拆帧）：AAC 的粒度是 1024 采样点 ≈ 21 ms，够细了。
    if let Some(af) = src_audio.as_ref() {
        let want = (u64::try_from(frames).unwrap_or(0) * u64::from(af.sample_rate) + fps as u64 - 1) / fps as u64;
        let mut acc = 0u64;
        audio_events.retain(|p| match &p.kind {
            PendingKind::Audio { duration, .. } => {
                if acc >= want {
                    return false;
                }
                acc += u64::from(*duration);
                true
            }
            PendingKind::Video { .. } => true,
        });
    }

    // 报告里的「音频样本数」取**真正写进文件**的数目。
    //
    // ⚠️ 不能直接用 worker 的累计值：它在裁剪**之前**统计，报的是「编出来多少」而不是
    // 「文件里有多少」。实测 `-n 6` 报 31744 个采样点，而产物只有 9216 个 —— 差 3.4 倍，
    // 拿去当判据会得出「音频整条没被裁」的错结论。
    let audio_points: usize = audio_events
        .iter()
        .map(|p| match &p.kind {
            PendingKind::Audio { duration, .. } => *duration as usize,
            PendingKind::Video { .. } => 0,
        })
        .sum();
    debug_assert!(audio_points <= worker_points, "裁完之后不该比编出来的还多");

    // ---- 按**原交错顺序**回放：`mdat` 的排布必须与串行版逐字节相同 ----
    let mut all: Vec<Pending> = Vec::with_capacity(video_events.len() + audio_events.len());
    all.extend(video_events);
    all.extend(audio_events);
    all.sort_by_key(|p| p.key); // 稳定排序；键本来就互不相同
    for p in all {
        match p.kind {
            PendingKind::Video {
                data,
                key_frame,
                duration,
            } => mux.write_video(&data, key_frame, duration)?,
            PendingKind::Audio { data, duration } => mux.write_audio(&data, duration)?,
        }
    }

    // ---- 变帧率：宁可报错，也不要交出一个「时间轴自相矛盾」的 MP4 ----
    //
    // 判据是**帧间隔的极差**：`stts` 会照抄真实间隔，而 VOP 头的 `time_mod` 按帧号
    // 记（= 恒定帧率）。两者只在「源本来就恒定」时一致。
    //
    // 容差 2 ms：29.97 / 23.976 这类非整数帧率按毫秒取整后本来就会在 33/34、41/42
    // 之间跳 —— 那是**取整噪声，不是变帧率**，不能拿它报错。
    const VFR_TOL_MS: u32 = 2;
    if !explicit_fps && dur_max.saturating_sub(dur_min) > VFR_TOL_MS {
        return Err(Error::Unsupported(format!(
            "源是变帧率（帧间隔 {}~{} ms），而 MPEG-4 Part 2 的 VOP 头只能声明恒定帧率 —— \
             硬写会得到一个「stts 与 VOL 对不上」的文件（ffmpeg 读回来会重排帧）。\
             两个选择：① `--fps N` 显式给一个帧率，按它重定时（会改写时间轴）；\
             ② 输出 `.wmv`（ASF 索引保留原时间轴）。",
            dur_min, dur_max
        )));
    }

    let mp4 = mux.finish();
    write_out(output, &mp4)?;

    // 码率控制开着时把**实际**码率报出去 —— 这是唯一能证明它生效的数。
    // 多线程时每个 worker 各有一份统计，这里按 (帧数, 位数) 求和。
    let video_kbps = {
        let (n, bits) = rate_stats;
        (n > 0).then(|| bits as f64 / n as f64 * f64::from(fps) / 1000.0)
    };

    Ok(ConvertReport {
        frames,
        key_frames,
        audio_payloads: audio_points,
        skipped_audio,
        bytes_in,
        bytes_out: mp4.len() as u64,
        // 没有 mp4v 解码器可比，见模块文档。
        psnr_db: None,
        video_kbps,
    })
}

/// 把一段「交织的小端 16 位 PCM」拆进 AAC 的待编缓冲。
///
/// ⚠️ 两个口径都要转：
///
/// 1. **交织 → 分声道**：源是 `L R L R ...`，AAC 编码器要 `[L...], [R...]`；
/// 2. **int16 → f32**：`crates/wma` 解出来的是 int16 量级，而 `v2v-aac` 要的是
///    同量级的 f32（**不归一化到 ±1**，因为 AAC 的 sf 定标本来就吸收整帧幅度）。
///
/// 尾部不足一个采样点的字节直接丢掉 —— `plan.point` 是「一个采样点的字节数」，
/// 只可能是 2 或 4，不会有半个点的残渣。
fn push_aac_pcm(
    pending: &mut Vec<Vec<f32>>,
    marks: &mut Vec<usize>,
    pcm: &[u8],
    point: usize,
    channels: usize,
    idx: usize,
) {
    if pending.is_empty() {
        pending.resize(channels, Vec::new());
    }
    for c in pcm.chunks_exact(point) {
        for (ch, p) in pending.iter_mut().enumerate() {
            let o = ch * 2;
            let v = i16::from_le_bytes([c[o], c[o + 1]]);
            p.push(f32::from(v));
        }
    }
    // ⚠️ **逐帧记「攒够时的载荷序号」**：`emit` 的 key 要用它才能和串行版的事件
    // 顺序对齐（`mdat` 是按写入调用顺序铺的）。攒批之后一帧可能是在**更早**的
    // 载荷就攒够的 —— 用「当前载荷」会让交错顺序漂掉。
    let have = pending.first().map_or(0, |p| p.len());
    while (marks.len() + 1) * AAC_FRAME_SAMPLES <= have {
        marks.push(idx);
    }
}

/// 从待编缓冲里尽量多地编出 AAC 帧（每帧 1024 个采样点）并**交给 `emit`**。
///
/// ⚠️ **不足 1024 的部分要留着**，不能提前编 —— 提前编会补零，
/// 而补进去的零会在输出里变成一小段可听的静音（每 1024 个点补一次就够听出来）。
/// 剩下的尾巴由 `flush_aac` 在收尾时补零编出去。
///
/// ⚠️ 参数是 `emit` 回调而**不是** `&mut Mp4Muxer`：音频那条链现在跑在
/// **另一个线程**上（见 `convert_to_mp4` 的音频 worker），不能直接碰 muxer ——
/// 而 `mdat` 是按写入**调用顺序**铺的，并行后必须把交错顺序原样复现。
/// 交给回调，串行与并行两条路就共用同一份实现，不会漂出第二份。
fn drain_aac_frames(
    enc: &mut v2v_aac::Encoder,
    pending: &mut Vec<Vec<f32>>,
    marks: &mut Vec<usize>,
    emit: &mut dyn FnMut(&[u8], u32, usize),
    audio_samples: &mut usize,
) -> Result<(), Error> {
    /// 一批攒多少帧。
    ///
    /// ⚠️ **块要长**：`encode_frames` 把批按连续区间切给各线程，而**每个块的首帧
    /// 只能冷启动**偏移搜索（拿不到上一帧的种子）—— 块越长，冷启动的占比越低。
    /// 64 帧 ≈ 1.5 秒音频、内存里最多堆 64 × 2 × 1024 × 4 B = 512 KB PCM，可以接受。
    const BATCH: usize = 64;
    loop {
        let ready = marks.len().min(BATCH);
        if ready == 0 {
            return Ok(());
        }
        let mut frames: Vec<v2v_aac::Frame> = Vec::with_capacity(ready);
        let mut at: Vec<usize> = Vec::with_capacity(ready);
        for _ in 0..ready {
            let planes: Vec<Vec<f32>> = pending
                .iter_mut()
                .map(|p| p.drain(..AAC_FRAME_SAMPLES).collect())
                .collect();
            frames.push(v2v_aac::Frame { planes });
            at.push(marks.remove(0));
        }
        // ⚠️ `encode_frames` **按帧并行**（内部先预扫窗序列、再分块编）。
        // 输出与逐帧 `encode_frame` **不是**逐字节相同：`plan_group` 的三级细化
        // （12→3→1）是以「上一帧留下的 `sf_offset`」为锚的**近似搜索**，换锚点就
        // 会落到不同格点 —— 实测 350 帧里差 2 帧、合计 14 字节（SNR 相同）。
        // `v2v-aac` 的测试钉的是「帧数相同 + 每帧体积差 ≤ 16 字节」。
        let streams = enc.encode_frames(&frames)?;
        for (stream, idx) in streams.iter().zip(&at) {
            // AAC 一帧就是 1024 个采样点，时间基是采样率 —— 所以时长写 1024。
            emit(stream, AAC_FRAME_SAMPLES as u32, *idx);
            // 计数用**输出侧的采样点数**（与 PCM 那条路同单位，报告里好对比）。
            *audio_samples += AAC_FRAME_SAMPLES;
        }
    }
}

/// 收尾：把不足一帧的尾巴补零编出去，**再推一帧全零把最后一帧挤出来**。
///
/// ## 为什么必须多推一帧
///
/// 我们的 AAC 编码器是 **MDCT + 50% 重叠**，有**恰好一帧的前瞻**：
/// 喂进去第 k 个输入块，吐出来的是第 k−1 个块（`output[k] = input[k-1]`，
/// 而 `output[0]` 是预热，解码出来接近全零）。所以喂完最后一个输入块之后，
/// **它的内容还在编码器里**，必须再喂一帧（零）才能把它推出来。
///
/// 不多推这一帧的后果是**尾巴丢最多 1024 个真样本**（23 ms）：
/// 实测 20 秒的样本源里 `882048` 个点，输出只覆盖到 `881664`，**少 384 个**；
/// 长度正好是 1024 的整数倍时会丢满 1024 个。而「能不能解 / 帧数 / 码率」
/// 这些判据**全都不报警** —— 只有「解码出来的采样点数」对得上才看得见。
///
/// 补完零之后 `stts` 的总样本数会比真实长度多（预热 1024 + 尾部补零），
/// 那部分由 `elst` 的 `segment_duration`（`presentation_samples`）去掉。
fn flush_aac(
    enc: &mut v2v_aac::Encoder,
    pending: &mut Vec<Vec<f32>>,
    marks: &mut Vec<usize>,
    emit: &mut dyn FnMut(&[u8], u32, usize),
    audio_samples: &mut usize,
) -> Result<(), Error> {
    let have = pending.first().map_or(0, |p| p.len());
    // 一个采样点都没喂过（空音频）—— 没有「最后一帧」要挤，也别凭空造一帧。
    // `pending.len()` 是声道数：`push_aac_pcm` 第一次进来就 resize 好，
    // 之后 `drain` 只清空每个声道的 Vec、不动外层长度。
    if pending.is_empty() {
        return Ok(());
    }
    // ① 残留的尾巴补零到 1024 编出去（这是最后一个**有内容**的输入块）。
    if have > 0 {
        let planes: Vec<Vec<f32>> = pending
            .iter_mut()
            .map(|p| {
                let mut v = std::mem::take(p);
                v.resize(AAC_FRAME_SAMPLES, 0.0);
                v
            })
            .collect();
        let streams = enc.encode_frames(&[v2v_aac::Frame { planes }])?;
        // 尾巴排在所有样本之后 —— 串行版用 `usize::MAX` 作载荷序号，这里沿用。
        marks.clear();
        emit(&streams[0], AAC_FRAME_SAMPLES as u32, usize::MAX);
        *audio_samples += AAC_FRAME_SAMPLES;
    }
    // ② 再推一帧**全零**：把上面那一块（或本来就填满的最后一块）从编码器里挤出来。
    //
    // ⚠️ 这一帧**无条件**要发 —— `have == 0`（长度正好是 1024 的整数倍）时
    // 最后那个满块同样还卡在编码器里，漏了它就是整整 1024 个真样本。
    let ch = pending.len().max(1);    let zeros: Vec<v2v_aac::Frame> = vec![v2v_aac::Frame {
        planes: vec![vec![0.0f32; AAC_FRAME_SAMPLES]; ch],
    }];
    let streams = enc.encode_frames(&zeros)?;
    emit(&streams[0], AAC_FRAME_SAMPLES as u32, usize::MAX);
    *audio_samples += AAC_FRAME_SAMPLES;
    Ok(())
}

/// AAC 长窗一帧的采样点数。
const AAC_FRAME_SAMPLES: usize = 1024;

/// 默认帧率 —— 推不出来时用（WMV 绝大多数是 25 或 30）。
const DEFAULT_FPS: u32 = 25;

/// 定帧率前预读多少个视频样本。
///
/// 只取前两个不够 —— ASF 里可能有**两条视频轨**，
/// 首两个样本的间隔可能落在两条轨的边界上，或者干脆是 0。
const FPS_PROBE_SAMPLES: usize = 8;

/// 一帧的时长（毫秒）—— 按**相邻两帧的 pts 差**算。`None` = 还没有上一帧可比，
/// 兜底值由调用方给（这里不猜，猜了就会写进 `stts`）。
///
/// 为什么不能直接用「这一包的样本间隔」：H.264 的硬件解码器会**重排**，交出来的
/// 这一帧常常不是刚喂进去的那一包，用样本的间隔会让 `stts` 整体错位
/// （症状是「能放、但播放节奏轻微发飘」，不报任何错）。
fn frame_dur(prev: &mut Option<i64>, pts: i64) -> Option<u32> {
    let d = match *prev {
        Some(p) if pts > p => Some((pts - p).min(i64::from(u32::MAX)) as u32),
        _ => None,
    };
    *prev = Some(pts);
    d
}

/// 从视频样本的时间戳推帧率。
///
/// 取**间隔的中位数**而不是第一个间隔 —— 时间戳偶尔会有一个不规整的
/// （ASF 的分组边界、重复帧），只看第一个会被带跑。
///
/// ⚠️ **必须先排序再算差**：MP4 的样本按**解码顺序**出，时间戳却是 **PTS**，
/// 带 B 帧时这个序列是跳的（实测某 30 fps 文件的头 8 个：66/200/133/100/166/333/
/// 266/233）。直接取相邻差会得到 134/167 这种数，帧率被推成 **7 fps**
/// —— 而且不报错，只是编码器按 7 fps 去声明 VOL。排序之后 34/33/33/34/33/33/67
/// 才对（末尾那个 67 是预读窗口截断造成的，中位数能吃掉它）。
///
/// ⚠️ 这里推的是**整数**帧率（要写进 VOL 的 `vop_time_increment_resolution`，
/// 那个字段是整数）。12.5 fps 这种会被推成 12 或 13 —— 但**播放节奏不受影响**：
/// 真正决定节奏的是 `stts` 里逐帧写的**真实毫秒间隔**，这里只影响
/// `ffprobe` 报的 `r_frame_rate` 那个数。非整数帧率想声明准，得改成
/// 「时间基 = 1001 × 帧率」那一套，目前没做。
fn fps_from_timestamps(ts: &[i64]) -> Option<u32> {
    let mut ts: Vec<i64> = ts.to_vec();
    ts.sort_unstable();
    ts.dedup();
    let mut ds: Vec<i64> = ts
        .windows(2)
        .map(|w| w[1] - w[0])
        .filter(|&d| d > 0)
        .collect();
    if ds.is_empty() {
        return None;
    }
    ds.sort_unstable();
    let d = ds[ds.len() / 2];
    let fps = (1000.0 / d as f64).round() as i64;
    Some(fps.clamp(1, 120) as u32)
}

fn psnr(sq_err: f64, n: u64) -> f64 {
    let mse = sq_err / n as f64;
    if mse == 0.0 {
        f64::INFINITY
    } else {
        10.0 * (255.0 * 255.0 / mse).log10()
    }
}

fn write_out(path: &Path, data: &[u8]) -> Result<(), Error> {
    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(data)?;
    f.flush()?;
    Ok(())
}

/// 批量：逐个转，返回每个文件的 `(输入, 结果)`。**一个失败不影响其他**。
pub fn convert_batch(
    inputs: &[PathBuf],
    out_dir: &Path,
    opts: &ConvertOptions,
) -> Vec<(PathBuf, Result<(PathBuf, ConvertReport), Error>)> {
    inputs
        .iter()
        .map(|input| {
            let out = output_path_for(input, out_dir, opts.format);
            let r = convert_file(input, &out, opts).map(|rep| (out, rep));
            (input.clone(), r)
        })
        .collect()
}

/// 输出路径：`<out_dir>/<输入文件名去扩展>.<容器扩展名>`；与输入同路径时插一个 `.conv`。
pub fn output_path_for(input: &Path, out_dir: &Path, format: OutputFormat) -> PathBuf {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "out".into());
    let ext = format.extension();
    let out = out_dir.join(format!("{stem}.{ext}"));
    if out == input {
        out_dir.join(format!("{stem}.conv.{ext}"))
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 实测过的「MP4 视频样本时间戳」序列（30 fps、带 B 帧，**解码顺序**）。
    ///
    /// 这串数就是踩坑的现场：解封装按解码顺序出样本，时间戳却是 **PTS**，
    /// 于是相邻差里混进 134 / 167 这种值 —— 帧率被推成 **7 fps**，而且**不报错**，
    /// 只是 VOL 里声明错了（`ffprobe` 报 `7/1`）。排序之后才是
    /// 34/33/33/34/33/33/67（末尾的 67 是预读窗口截断造成的，中位数能吃掉）。
    #[test]
    fn fps_probe_sorts_before_diffing() {
        let ts = [66, 200, 133, 100, 166, 333, 266, 233];
        assert_eq!(
            fps_from_timestamps(&ts),
            Some(30),
            "带 B 帧的 30 fps 流被推成了别的帧率（排序漏了？）"
        );
    }

    /// 单调序列（ASF、或没有 B 帧的 MP4）行为不变。
    #[test]
    fn fps_probe_keeps_working_on_monotonic_timestamps() {
        let ts: Vec<i64> = (0..8).map(|i| i * 40).collect();
        assert_eq!(fps_from_timestamps(&ts), Some(25));
    }

    /// 重复时间戳（ASF 分组边界上会出现）不能把间隔算成 0。
    #[test]
    fn fps_probe_ignores_duplicate_timestamps() {
        let ts = [0, 33, 33, 67, 100, 100, 133, 167];
        assert_eq!(fps_from_timestamps(&ts), Some(30));
    }

    /// `frame_dur` 第一帧没有前驱时给 `None` —— 兜底值必须由调用方给。
    ///
    /// ⚠️ 这条不是形式主义：早先的版本在这里返回 `fallback`，而 `fallback` 来自
    /// **样本时间戳的差**；带 B 帧时那个数可能是 167 ms，于是第一帧的 `stts`
    /// 时长被写坏，症状是「能放、但开头节奏不对」，不报任何错。
    #[test]
    fn frame_dur_refuses_to_guess_the_first_frame() {
        let mut prev = None;
        assert_eq!(frame_dur(&mut prev, 66), None, "第一帧不该猜时长");
        assert_eq!(frame_dur(&mut prev, 100), Some(34));
        assert_eq!(frame_dur(&mut prev, 133), Some(33));
        // pts 倒退（B 帧重排没排干净）也不能当成一个负的时长。
        assert_eq!(frame_dur(&mut prev, 120), None);
    }
}
