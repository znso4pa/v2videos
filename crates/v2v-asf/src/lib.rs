//! 纯 Rust 的 ASF（`.wmv` / `.wma`）解封装。
//!
//! 目标：把 ASF 容器拆开，逐条吐出**裸基本流样本**（视频一帧 / 音频一帧，带时间戳与
//! 关键帧标志）。后面接解码器（MS-MPEG-4 / WMA…）就得到 YUV / PCM。
//!
//! ```text
//!   .wmv/.wma ──► [本 crate] ──► Sample { stream, key_frame, timestamp_ms, data }
//!                  解封装
//!
//! 反方向（封装）也有：`AsfMuxer` 把裸样本写回 `.wmv`（目前单视频流）。
//! ```
//!
//! 无 C、无 FFI、零依赖。数据包布局按 ASF 规范实现；行为与 `ffprobe` 交叉验证
//! （见 `tests/oracle.rs`：轨道、尺寸、包数、关键帧数逐字段对）。
//!
//! ## 用法
//!
//! ```no_run
//! # fn main() -> Result<(), v2v_asf::Error> {
//! let file = std::fs::File::open("sample.wmv")?;
//! let mut d = v2v_asf::AsfDemuxer::new(file)?;
//! for s in d.streams() {
//!     println!("stream {} {:?}", s.number, s.kind);
//! }
//! while let Some(sample) = d.next_sample()? {
//!     let _ = sample.data.len();
//! }
//! # Ok(()) }
//! ```

mod cursor;
mod error;
mod guid;
mod header;
mod mux;
mod types;

pub use error::{Error, Result};
pub use mux::{AsfMuxer, VideoStreamInfo};
pub use types::{
    fourcc_string, AudioFormat, FileInfo, Sample, Stream, StreamKind, VideoFormat,
};

use std::collections::VecDeque;
use std::io::{Read, Seek};

use cursor::{Cursor, StreamReader};
use types::PayloadExt;

/// 建议的读缓冲大小。
///
/// ASF 包很小（几 KB 一个），`BufReader::new` 的 8 KiB 默认值会让「一个包一次 `read`」
/// 退化成「每个包都撞系统调用」—— 138 MB 的样本实测要打一万七千次。256 KiB 装得下
/// 几十个包，系统调用数掉到 1/32。只是读取粒度，**不改变任何字节语义**。
pub const READ_BUFFER_SIZE: usize = 256 * 1024;

/// 一帧 payload 头的最小长度。
const FRAME_HEADER_SIZE: i64 = 6;

/// 按魔数判断是不是 ASF（给「自动选解封装器」用）。
pub fn is_asf(head: &[u8]) -> bool {
    head.len() >= 16 && head[..16] == guid::HEADER
}

/// 每条流的重组状态。
struct StreamState {
    /// 正在拼装的样本缓冲（按需增长，写完的字节数 = `buf.len()`）。
    buf: Vec<u8>,
    /// 当前对象的声明长度（`packet_obj_size`；0 = 还没开始 / 刚交出样本）。
    ///
    /// 等价于原来固定长度 `buf.len()` 的角色，但缓冲不用先清零整块再覆盖 ——
    /// 典型的连续分片直接 `extend_from_slice` 写进去。
    alloc_len: usize,
    frag_offset: usize,
    timestamp_ms: i64,
    key_frame: bool,
    payload_exts: Vec<PayloadExt>,
}

/// ASF 解封装器。
pub struct AsfDemuxer<R: Read> {
    reader: StreamReader<R>,
    info: FileInfo,
    streams: Vec<Stream>,
    states: Vec<StreamState>,
    /// 按流编号标记该流是否在 Stream Properties 里声明过。
    known: Vec<bool>,
    packet_size: usize,
    /// 数据区的**块缓冲**：一次从底层读一大块，包从里面切。
    ///
    /// ⚠️ 不要退回「每个包一次 `read_exact`」。底层是 `BufReader`，而它的 `read`
    /// 在**请求长度小于缓冲容量**时会把数据先从内部缓冲 `copy_from_slice` 出来 ——
    /// 于是每个字节都被搬两遍（内核 → BufReader，BufReader → 包缓冲）。实测
    /// 700 MB 的样本：`read` 62 ms + `memmove` 35 ms，占整条音频解码的 **40%**。
    /// 请求 ≥ 缓冲容量时 `BufReader` 才直接读进调用方的缓冲（只搬一遍）。
    block: Vec<u8>,
    block_pos: usize,
    block_filled: usize,
    min_packet_size: u32,
    preroll_ms: u32,
    total_packets: u64,
    /// 第 0 个数据包在文件里的绝对偏移（seek 用，见 `seek_to_packet`）。
    data_start: u64,
    /// 数据对象的结尾（读 Simple Index 用，见 `simple_index`）。
    data_end: u64,
    packets_read: u64,
    queue: VecDeque<Sample>,
    done: bool,
}

impl<R: Read> AsfDemuxer<R> {
    /// 解析 Header Object，准备读数据包。
    pub fn new(reader: R) -> Result<Self> {
        let mut reader = StreamReader::new(reader);
        let h = header::parse(&mut reader)?;

        let mut known = vec![false; 128];
        for s in &h.streams {
            if (s.number as usize) < known.len() {
                known[s.number as usize] = true;
            }
        }
        let states = h
            .payload_exts
            .iter()
            .map(|e| StreamState {
                buf: Vec::new(),
                alloc_len: 0,
                frag_offset: 0,
                timestamp_ms: 0,
                key_frame: false,
                payload_exts: e.clone(),
            })
            .collect();

        Ok(Self {
            reader,
            packet_size: h.info.max_packet_size.max(1) as usize,
            block: Vec::new(),
            block_pos: 0,
            block_filled: 0,
            min_packet_size: h.info.min_packet_size,
            preroll_ms: h.info.preroll_ms,
            total_packets: h.total_packets,
            data_start: h.data_start,
            data_end: h.data_end,
            info: h.info,
            streams: h.streams,
            states,
            known,
            packets_read: 0,
            queue: VecDeque::new(),
            done: false,
        })
    }

    pub fn info(&self) -> &FileInfo {
        &self.info
    }

    pub fn streams(&self) -> &[Stream] {
        &self.streams
    }

    /// 只重组并返回这一轨的样本，保留所有轨的头部信息。
    pub fn retain_stream(mut self, stream: u8) -> Self {
        for (number, known) in self.known.iter_mut().enumerate() {
            *known &= number == usize::from(stream);
        }
        self.queue.retain(|sample| sample.stream == stream);
        self
    }

    /// 下一条完整样本；`None` = 到文件尾。
    pub fn next_sample(&mut self) -> Result<Option<Sample>> {
        loop {
            if let Some(s) = self.queue.pop_front() {
                return Ok(Some(s));
            }
            if self.done {
                return Ok(None);
            }
            self.read_one_packet()?;
        }
    }

    fn is_audio(&self, stream: usize) -> bool {
        self.streams
            .iter()
            .any(|s| s.number as usize == stream && s.kind == StreamKind::Audio)
    }

    /// 读一个 ASF 数据包并把它内部的 payload 全部处理进队列。
    fn read_one_packet(&mut self) -> Result<()> {
        if self.packets_read >= self.total_packets {
            self.done = true;
            return Ok(());
        }
        if self.block_filled - self.block_pos < self.packet_size {
            self.refill_block()?;
        }
        let avail = self.block_filled - self.block_pos;
        // 尾部不完整的包：**按文件结束处理，不报错**。真实世界里截断/残缺的文件很常见，
        // ffmpeg 也是容忍的；把它当致命错误会让「文件差最后几字节」整个读不出来。
        let truncated = avail < self.packet_size;
        if avail == 0 {
            self.done = true;
            return Ok(());
        }
        let n = avail.min(self.packet_size);
        self.packets_read += 1;
        // `process_packet` 要 `&mut self`，所以把块**借出去**（与原来 `packet_buf`
        // 的 `mem::take` 同一个手法）。
        let block = std::mem::take(&mut self.block);
        let start = self.block_pos;
        let r = self.process_packet(&block[start..start + n]);
        self.block = block;
        self.block_pos += n;
        if truncated {
            // 残缺的尾巴解到一半失败是预期的：已经拿到的东西都留下了。
            self.done = true;
            return Ok(());
        }
        r
    }

    /// 把块缓冲补满：未消费的尾巴挪到开头，再一次读一大块。
    fn refill_block(&mut self) -> Result<()> {
        let rest = self.block_filled - self.block_pos;
        if self.block_pos > 0 {
            self.block.copy_within(self.block_pos..self.block_filled, 0);
            self.block_pos = 0;
            self.block_filled = rest;
        }
        // 请求量要**大于 `BufReader` 的容量**，否则它又会先拷一遍（见 `block` 字段）。
        // 上限按「还剩多少个包」截，避免读到索引区去。
        //
        // ⚠️ 全程 `saturating_*`：`total_packets` 来自文件头，被改坏的文件里是任意 u64
        // —— 这里乘出溢出会让「残缺文件绝不 panic」那条判据红掉（实测过一次）。
        let left = (self.total_packets.saturating_sub(self.packets_read) as usize)
            .saturating_mul(self.packet_size);
        let want = self
            .packet_size
            .saturating_mul(64)
            .max(1 << 20)
            .min(left);
        if self.block.len() < rest + want {
            self.block.resize(rest + want, 0);
        }
        let n = self.reader.read_full(&mut self.block[rest..rest + want])?;
        self.block_filled = rest + n;
        Ok(())
    }

    fn process_packet(&mut self, buf: &[u8]) -> Result<()> {
        let preroll = self.preroll_ms as i64;
        let mut c = Cursor::new(buf);

        // ---- Error Correction Flags ----
        let ec = c.u8()?;
        if ec & 0x80 != 0 {
            if ec & 0x60 != 0 {
                return Err(Error::Unsupported(
                    "non-standard ASF error correction flags".into(),
                ));
            }
            let ec_len = (ec & 0x0f) as usize;
            if ec_len < 2 {
                return Err(Error::Bad("error correction data length < 2"));
            }
            c.skip(ec_len)?;
        }

        let packet_flags = c.u8()?;
        let packet_property = c.u8()?;

        let packet_length = read_2bits(&mut c, packet_flags >> 5)?
            .unwrap_or(self.packet_size as u32);
        let _sequence = read_2bits(&mut c, packet_flags >> 1)?;
        let mut padsize = read_2bits(&mut c, packet_flags >> 3)?.unwrap_or(0);

        let packet_timestamp = c.u32()? as i64;
        let _duration = c.u16()?;

        let (mut packet_segments, segsizetype) = if packet_flags & 0x01 != 0 {
            let s = c.u8()?;
            ((s & 0x3f) as i64, s)
        } else {
            (1i64, 0x80u8)
        };

        if packet_length == 0 || packet_length >= (1 << 29) {
            return Err(Error::Bad("invalid packet length"));
        }
        if padsize >= packet_length {
            // 读到垃圾的**典型原因**是「包的步长与 File Properties 里声明的不符」——
            // 也就是文件本身畸形（实测一份畸形样本：前两个包 1250 字节、之后变成 2048，
            // 而 File Properties 里写死 1250）。
            //
            // ⚠️ 这里**明确拒绝**，不学「跳过坏包继续走」：后者会静默产出错误画面。
            // 同一份样本上 ffmpeg 报了 360 次 `Skip due to FRAME_HEADER_SIZE`，
            // 然后吐出三倍于声明帧数的东西 —— 那种「能跑完」比报错更糟。
            return Err(Error::Bad(
                "包头部不像包头（padding ≥ 包长）—— 多半是包的步长与 File Properties 声明的不符；\
                 本工具拒绝静默产出错误画面（要那份残缺结果请用 ffmpeg）",
            ));
        }
        let header_len = c.pos();
        if header_len as u32 > packet_length - padsize {
            return Err(Error::Bad("packet header longer than packet"));
        }
        let mut size_left = (packet_length - padsize) as i64 - header_len as i64;
        if packet_length < self.min_packet_size {
            padsize += self.min_packet_size - packet_length;
        }
        let _ = padsize;

        // ---- payloads ----
        let mut time_start: i64 = 0;
        let mut time_delta: u8 = 0;
        let mut multi_size: i64 = 0;

        // 跨迭代保留的当前帧头状态。
        let mut cur_stream: usize = 0;
        let mut cur_key = false;
        let mut cur_replic: usize = 0;
        let mut obj_size: usize = 0;
        let mut have_obj = false;
        let mut cur_ts: i64 = packet_timestamp;

        loop {
            if size_left < FRAME_HEADER_SIZE || (packet_segments < 1 && time_start == 0) {
                break;
            }

            let mut frag_offset: usize;
            let mut frag_size: usize;

            if time_start == 0 {
                let fh_start = c.pos();
                let num = c.u8()?;
                packet_segments -= 1;
                cur_key = (num >> 7) != 0;
                cur_stream = (num & 0x7f) as usize;

                let _seq = read_2bits(&mut c, packet_property >> 4)?;
                frag_offset = read_2bits(&mut c, packet_property >> 2)?.unwrap_or(0) as usize;
                cur_replic = read_2bits(&mut c, packet_property)?.unwrap_or(0) as usize;
                obj_size = 0;
                have_obj = false;

                if cur_replic >= 8 {
                    let end = c.pos() + cur_replic;
                    if end > buf.len() {
                        return Err(Error::Bad("replicated data past packet end"));
                    }
                    obj_size = c.u32()? as usize;
                    cur_ts = c.u32()? as i64;
                    have_obj = true;

                    if cur_stream < 128 {
                        let exts = std::mem::take(&mut self.states[cur_stream].payload_exts);
                        for p in &exts {
                            let mut sz = p.size as usize;
                            if p.size == 0xFFFF {
                                sz = c.u16()? as usize;
                            }
                            let pay_end = c.pos() + sz;
                            if pay_end > end {
                                break;
                            }
                            if p.type_byte == 0x2A {
                                c.skip(8)?;
                                let ts0 = c.u64()?;
                                let _ts1 = c.u64()?;
                                if ts0 != u64::MAX {
                                    cur_ts = (ts0 / 10_000) as i64;
                                }
                            }
                            c.seek(pay_end)?;
                        }
                        self.states[cur_stream].payload_exts = exts;
                    }
                    c.seek(end)?;
                } else if cur_replic == 1 {
                    // 压缩载荷：frag_offset 这个字段在这里当「起始时间戳」用。
                    time_start = frag_offset as i64;
                    frag_offset = 0;
                    cur_ts = packet_timestamp;
                    time_delta = c.u8()?;
                } else if cur_replic != 0 {
                    return Err(Error::Bad("unexpected replicated data length"));
                }

                let rsize = c.pos() - fh_start;
                if rsize as i64 > size_left {
                    break;
                }

                if packet_flags & 0x01 != 0 {
                    let v = read_2bits(&mut c, segsizetype >> 6)?.unwrap_or(0) as usize;
                    if v == 0 {
                        break;
                    }
                    frag_size = v;
                } else {
                    frag_size = (size_left - rsize as i64) as usize;
                }
                if cur_replic == 1 {
                    multi_size = frag_size as i64;
                }
                size_left -= rsize as i64;
            } else {
                // 压缩载荷的后续子载荷：帧头只在第一段读一次。
                frag_offset = 0;
                frag_size = 0;
            }

            // 压缩载荷（replic_size == 1）：每个子载荷自带一字节长度与递推时间戳。
            if cur_replic == 1 {
                cur_ts = time_start;
                time_start += time_delta as i64;
                // ⚠️ 先读长度字节，**发现「池子已经空了」必须把它退回去** ——
                // 与 ffmpeg 一致：它读完长度字节后做 `avio_skip(pb, packet_multi_size)`，
                // 此时 multi_size 是负数，等于**后退**一个字节。
                //
                // 不退的后果（真样本实测）：同一个包里**后面那个常规载荷**（视频）
                // 的流号字节会被当成「子载荷长度」吃掉 → 位流从此错位 → 读到包尾之外。
                // 触发条件是「压缩载荷（音频）+ 常规载荷（视频）混在一个包」，
                // 我们原来那个纯视频样本走不到这条路，所以一直没暴露。
                let sz = c.u8()? as usize;
                obj_size = sz;
                frag_size = sz;
                have_obj = true;
                size_left -= 1;
                multi_size -= 1;
                if multi_size < obj_size as i64 {
                    time_start = 0;
                    // 退回刚读的那一字节（multi_size 至多 -1），并把 size_left 补回来。
                    let back = (-multi_size).clamp(0, 1) as usize;
                    if back > 0 {
                        let p = c.pos() - back;
                        c.seek(p)?;
                    }
                    size_left -= multi_size;
                    continue;
                }
                multi_size -= obj_size as i64;
            }

            // 未知流：整段跳过。
            if cur_stream >= 128 || !self.known[cur_stream] {
                c.skip(frag_size.min(c.remaining()))?;
                size_left -= frag_size as i64;
                continue;
            }

            if !have_obj {
                obj_size = frag_size;
            }

            // 重组。
            let is_audio = self.is_audio(cur_stream);
            let complete = {
                let st = &mut self.states[cur_stream];
                if st.alloc_len != obj_size || st.frag_offset + frag_size > st.alloc_len {
                    st.buf.clear();
                    st.buf.reserve(obj_size);
                    st.alloc_len = obj_size;
                    st.frag_offset = 0;
                    st.timestamp_ms = cur_ts - preroll;
                    st.key_frame = cur_key;
                }
                if frag_offset >= st.alloc_len || frag_size > st.alloc_len - frag_offset {
                    // 片段位置非法（真样本里会遇到：载荷声明的对象长为 0，ffmpeg 也为此
                    // 打 `packet fragment position invalid` 的日志）。
                    //
                    // ⚠️ 这里**必须把这个片段的数据吃掉**再继续：载荷长度是已知的，
                    // 跳过它才能保住后面的载荷头对齐。第一版直接 `None` 走人、
                    // 一个字节都不消费 —— 下一个载荷头就会从数据中间开始读，
                    // 位流错位到包尾之外（实测：一个 22 kbps 的 WMA 样本读到第 393
                    // 个样本就 `unexpected end of data`）。
                    let n = frag_size.min(c.remaining());
                    c.skip(n)?;
                    size_left -= n as i64;
                    None
                } else {
                    let data = c.take(frag_size)?;
                    let end = frag_offset + frag_size;
                    if frag_offset >= st.buf.len() {
                        if frag_offset > st.buf.len() {
                            st.buf.resize(frag_offset, 0);
                        }
                        st.buf.extend_from_slice(data);
                    } else {
                        if end > st.buf.len() {
                            st.buf.resize(end, 0);
                        }
                        st.buf[frag_offset..end].copy_from_slice(data);
                    }
                    size_left -= frag_size as i64;
                    st.frag_offset = end;
                    if st.frag_offset == st.alloc_len {
                        let sample = Sample {
                            stream: cur_stream as u8,
                            key_frame: st.key_frame || is_audio,
                            timestamp_ms: st.timestamp_ms,
                            data: std::mem::take(&mut st.buf),
                        };
                        st.frag_offset = 0;
                        st.alloc_len = 0;
                        Some(sample)
                    } else {
                        None
                    }
                }
            };
            if let Some(s) = complete {
                self.queue.push_back(s);
            }
        }

        Ok(())
    }
}

/// ASF 的 2-bit 长度类型：`0` = 无字段（用默认值），`1` = u8，`2` = u16，`3` = u32。
fn read_2bits(c: &mut Cursor, bits: u8) -> Result<Option<u32>> {
    Ok(match bits & 3 {
        3 => Some(c.u32()?),
        2 => Some(c.u16()? as u32),
        1 => Some(c.u8()? as u32),
        _ => None,
    })
}

impl<R: Read + Seek> AsfDemuxer<R> {
    /// 文件大小（seek 到尾拿一次；不缓存）。
    fn file_end(&mut self) -> u64 {
        self.reader.seek_from_end(0).unwrap_or(0)
    }
}

/// Simple Index 解出来的东西：槽的时间粒度 + 每槽的起始包号。
///
/// 槽 `i` 的语义（与 muxer 写入时、ffmpeg 的 `asf_write_index` 一致）：
/// **seek 到第 `i` 槽该从哪个包起读** —— 是「已见过的、不晚于它」的那个关键帧的包。
#[derive(Debug, Clone)]
pub struct SimpleIndex {
    /// 每槽覆盖的时长（100 ns 单位；通常 = 1 秒）。
    pub interval_100ns: u64,
    /// 槽 → 起始包号。
    pub packet_numbers: Vec<u32>,
}

/// 从一整段对象字节里解出索引。
fn parse_simple_index(obj: &[u8]) -> Result<SimpleIndex> {
    let mut c = Cursor::new(obj);
    c.skip(24)?; // 对象头：GUID(16) + size(8)
    let _file_id = c.take(16)?;
    let interval = c.u64()?;
    let _max_packet = c.u32()?;
    let count = c.u32()?;
    if obj.len() < 24 + 32 + 6 * count as usize {
        return Err(Error::Bad("Simple Index 条目数与对象长度不符"));
    }
    let mut packet_numbers = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let n = c.u32()?;
        let _count = c.u16()?;
        packet_numbers.push(n);
    }
    Ok(SimpleIndex {
        interval_100ns: interval,
        packet_numbers,
    })
}

impl<R: Read + Seek> AsfDemuxer<R> {
    /// 跳到第 `index` 个数据包（0 起）。
    ///
    /// ⚠️ 解封装状态要一起重置：未拼完的碎片缓冲、队列、包计数 —— 否则 seek 之后
    /// 读到的第一个样本会带着上一个位置残留下来的半截数据。
    pub fn seek_to_packet(&mut self, index: u64) -> Result<()> {
        let n = index.min(self.total_packets);
        self.queue.clear();
        for st in &mut self.states {
            st.buf.clear();
            st.alloc_len = 0;
            st.frag_offset = 0;
            st.timestamp_ms = 0;
            st.key_frame = false;
        }
        self.packets_read = n;
        self.done = false;
        // 块缓冲跟着作废：游标已经跳走，里面的字节是旧位置的。
        self.block_pos = 0;
        self.block_filled = 0;
        self.reader
            .seek_to(self.data_start + n * self.packet_size as u64)
    }

    /// 读文件尾部的 Simple Index；没有就 `None`（那就没法 seek，调用方自己兜）。
    ///
    /// ⚠️ 只认「索引是**最后一个对象**」的布局 —— 我们的 muxer 与 ffmpeg 都是这么
    /// 写的（实测两个真样本也都是：索引紧跟数据区、紧贴文件尾）。
    /// 索引在别处的文件会返回 `None`，宁可少一个能力也不猜。
    pub fn simple_index(&mut self) -> Result<Option<SimpleIndex>> {
        // 从**数据对象的结尾**开始往后走对象 —— 索引在数据区之后，
        // 但中间可能还隔着别的对象，而且它的**头在索引开头**（不在文件尾）。
        //
        // ⚠️ 文件大小要先拿（`seek_from_end(0)` 会把游标挪到文件尾，
        // 放在循环里会把遍历位置毁掉 —— 实测踩过，症状是 UnexpectedEof）。
        let end = self.file_end();
        self.reader.seek_to(self.data_end)?;
        loop {
            let g = match self.reader.guid() {
                Ok(g) => g,
                Err(_) => return Ok(None), // 尾部不完整：当没有索引
            };
            let size = match self.reader.u64() {
                Ok(v) => v,
                Err(_) => return Ok(None),
            };
            if size < 24 || self.reader.pos().saturating_sub(24) + size > end {
                return Ok(None);
            }
            if g == guid::SIMPLE_INDEX {
                // 对象体 = size - 24 头，已经读进了 24，再读剩下的。
                let body = size as usize - 24;
                let mut obj = Vec::with_capacity(body);
                obj.extend_from_slice(&guid::SIMPLE_INDEX);
                obj.extend_from_slice(&size.to_le_bytes());
                obj.extend_from_slice(&self.reader.vec(body)?);
                return Ok(Some(parse_simple_index(&obj)?));
            }
            let payload = size as usize - 24;
            self.reader.vec(payload)?;
        }
    }
}
