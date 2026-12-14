//! `v2v` —— WMV/ASF 批量转码 + 无损剪切 / 拼接 + 扫描 + 基准测量命令行。
//!
//! ```text
//! v2v convert [选项] <输入>...
//! v2v trim    --start <秒> [--end <秒>] -o <输出> <输入>
//! v2v concat  -o <输出> <输入>...
//! v2v scan    [--all] [--tsv] <路径>...
//! v2v bench   [选项] <样本>...
//!
//! convert 的选项：
//!   -o, --out-dir <DIR>   输出目录（默认：输入所在目录）
//!   -q, --qscale <1..31>  量化尺度（默认 6；越大越小越糊）
//!       --threads <N>     编码线程数（默认 1）
//!       --fast            一条命令要快 = `--threads <本机并行度> --speed 2`
//!       --mp4             输出 MP4（MPEG-4 Part 2）；默认是 WMV（MP43 in ASF）
//!       --video-bitrate N 只对 --mp4 有效：视频目标码率（bit/s），逐帧调 qscale 去够它
//!       --fps <N>         只对 --mp4 有效：VOL 里声明的帧率（默认从时间戳推）
//!   -g, --gop <N>         周期 I 帧间隔，0=只首帧（默认 50）
//!   -n, --max-frames <N>  最多转多少帧（默认全部；预览/局部转换用）
//!       --no-audio        不搬/不转音频
//!       --no-verify       不校验输出（默认会解码回来比 PSNR；只对 WMV 有效）
//!   -h, --help            帮助
//!
//! trim / concat **不重编码**（只搬样本，画质与源逐字节相同），所以只能切在关键帧上。
//! scan 只读头部，不读样本（见 `SCAN_USAGE`）。
//! bench 的选项见 `BENCH_USAGE`。
//! ```
//!
//! 退出码：全部成功 0；有失败 / 有超过门限的性能回归 1；用法错误 2。

use std::path::PathBuf;
use std::process::ExitCode;

use v2v_cli::bench::{self, Options as BenchOptions};
use v2v_cli::{
    concat, convert_batch, format_table, format_tsv, scan, trim, ConvertOptions, Mp4Audio,
    OutputFormat,
};

const USAGE: &str = "\
v2v —— 批量转码（纯 Rust：解封装 → 解码 → 编码 → 封装）

用法：
  v2v convert [选项] <输入>...
  v2v trim    --start <秒> [--end <秒>] -o <输出> <输入>
  v2v concat  -o <输出> <输入>...
  v2v scan    [--all] [--tsv] <路径>...   （递归找能转的视频，只读头部）
  v2v bench   [选项] <样本>...   （性能测量：打 TSV、可选对着基线卡回归）

选项：
  -o, --out-dir <DIR>   输出目录（默认：与输入同目录）
  -q, --qscale <1..31>  量化尺度（默认 6；越大文件越小、越糊）
      --mp4             输出 .mp4（MPEG-4 Part 2 + AAC），默认输出 .wmv（MP43 in ASF）。
                        输入**没有视频轨**时（`.ogg` / `.m4a`）走纯音频 MP4：
                        `moov` 里只有一条 `soun` 轨，没有视频编码器
      --wav             只抽音频成 .wav（PCM16）。不看视频轨 —— 纯音频输入最省的一条路
      --ogg             重封装成 .ogg（只搬页、重算 CRC，码流逐字节不变）。
                        输入必须是 Ogg —— 本仓没有 Vorbis 编码器
      --pcm             .mp4 的音频用未压缩 PCM（sowt）而不是 AAC
      --aac-bitrate N   .mp4 走 AAC 时的目标码率（默认 128000 bit/s）
      --no-ms           关掉 AAC 的 M/S 立体声（默认开；只为对比测量）
      --threads N       编码线程数（默认 1）。`>1` 时两条输出路都走 **GOP 并行编码**：
                        每个 GOP 一个独立编码器（.wmv 产物仍与 1 线程逐字节相同；.mp4
                        不相同——GOP 边界重置运动估计/码控，差几字节到几十 KB）。
                        .mp4 且输入是 WMV3 时**解码也并行**（每条 GOP 一条全新解码器、
                        从 I 帧独立解）。MP43 也验证过等价，但它解码便宜、开池实测更慢，
                        所以仍是串行（与编码 worker 重叠着跑）；WMV1/WMV2 有跨帧状态，不开。
                        并行度上限是 **GOP 数**——短视频或默认大 GOP 下 GOP 数 < 线程数时
                        加速封顶（要更多并行就把 `-g` 调小或喂长视频）。AAC 仍按声道并行。
      --fast            一条命令要「快」：= `--threads <本机并行度> --speed 2`。
                        线程并行的产物**同 speed 档下跨线程逐字节相同**（确定）；但比默认档
                        （speed 0）画质略低（speed2，PSNR 相对 ffmpeg 仍在 2% 内）。显式
                        `--threads` / `--speed` 优先于 `--fast` 的对应项。`.mp4` 另不保证跨线程可复现。
      --speed N         编码速度档（`.wmv` / `.mp4` 都生效；默认 0 = 质量优先、逐字节旧行为）：
                        1/2 越大越快、画质越让，在「PSNR 相对 ffmpeg 仍在 2% 内」的前提下换速度。
                        只动**帧内试编**（`.mp4` speed1 闸门 2×、speed2 完全不试；`.wmv` speed2 不试）；
                        **不动运动估计**（砍 ME 反而更慢，见 README §10.9）。体积会略大。
      --trellis         .mp4 的帧间系数级 RD（默认关）。慢，但平坦频谱内容（噪声 /
                        高频细节）上画质更好 —— 它是「省一位 vs 多一份失真」的 DP 选择
      --video-bitrate N .mp4 的**视频**目标码率（bit/s；也可写 500k / 1.5M）。
                        开了就逐帧调 qscale 去够它，`-q` 退化成起步值。
                        不传 = 按固定的 -q 编（旧行为）。
      --fps <N>         --mp4 专用：VOL 里声明的帧率（默认从样本时间戳推）
  -g, --gop <N>         周期 I 帧间隔（默认 50；0 = 只首帧是 I）
                        对 .mp4 也有效 —— 传 0 就是全 I 帧（大但每帧独立可解）
  -n, --max-frames <N>  最多转多少帧（默认全部）
      --no-audio        不搬/不转音频
      --no-verify       跳过输出校验（默认解码回来与源比 PSNR）—— 只对 .wmv 有效
  -h, --help            显示帮助

输入容器（按**魔数**认，不看扩展名）：ASF / AVI / MP4 / Ogg / MPEG-PS（.mpg）。
  前四种可能是纯音频；MPEG-PS 的音轨是 MP2 / AC-3，本仓**没有解码器** ——
  这类文件必须加 `--no-audio` 只转视频，否则明确报错（不会悄悄丢音轨）。

trim / concat（**不重编码**，只搬样本 —— 画质与源逐字节相同）：
  v2v trim --start <秒> [--end <秒>] -o <输出> <输入>
      只能切在**关键帧**上。起点会**向后**对齐到第一个时间戳 >= --start 的关键帧，
      实际起点会报出来（向前对齐会把你要删掉的内容留在文件里）。
      --end 是开区间（不含）；不给就剪到结尾。
  v2v concat -o <输出> <输入>...
      各段的视频四要素（FourCC / 宽高 / 私有数据）与音频格式必须**完全一致**，
      且每段的第一个视频样本必须是关键帧 —— 不满足就明确报错，不产出坏文件。

输入支持（按**魔数**认容器，不看扩展名）：
  ASF（.wmv）  MP42 / MP43 / WMV1 / WMV2 / WMV3（VC-1）视频 + WMA 音频
  AVI（.avi）  同上（ffmpeg 写 mp4v 时 FourCC 是 FMP4 / DIVX / XVID）
  MP4（.mp4）  mp4v（MPEG-4 Part 2）或 avc1（H.264，**仅 macOS** 硬解）+ AAC / PCM
  Ogg（.ogg）  只有 Vorbis 音频（不认 Theora）—— 纯音频输入
  纯 Rust 能解的视频：MP42 / MP43 / WMV1 / WMV2 / WMV3 / mp4v；
  H.264 只有 macOS 的 VideoToolbox 一条路（别的平台上明确报不支持）。

两条输出路：
  .wmv  视频重编码成 MP43，音频**直通**（零损失）。会做 PSNR 校验。**必须有视频轨**。
  .mp4  视频重编码成 MPEG-4 Part 2（I+P，GOP 由 -g 控制），
        音频 WMA / MP3 / Vorbis → PCM → **AAC-LC**（默认；`--pcm` 可退回未压缩 PCM）。
        MP43 / WMA 都进不了 MP4 容器，所以这条路**必须**重编码；
        我们只有 mp4v 编码器没有解码器，所以这条路**不做** PSNR 校验。
        -g 0 会编成全 I 帧（文件大得多，但每帧独立可解、适合剪辑）。
        **没有视频轨的输入**（`.ogg`）走纯音频 MP4 —— 只有一条 `soun` 轨，
        解 → 编 → 写，没有视频编码器、没有 GOP 并行。
";

/// `v2v bench` 的帮助。**单独一份**，因为它和 convert 的选项一个都不重叠 ——
/// 混在一个 USAGE 里会让人以为 `--out-dir` 对 bench 也有意义。
const BENCH_USAGE: &str = "\
v2v bench —— 性能测量：把结果写成 TSV，可选对着基线卡回归

用法：
  v2v bench [选项] <样本>...        （.wmv = VC-1 / WMV3；.mpg = MPEG-1/2）

选项：
      --out <FILE>          TSV 写到文件（默认 stdout）
      --check <BASELINE>    跑完与这份基线比；有超过门限的**比值**回归就退出码 1
      --baseline-dir <DIR>  把这次结果写成 <DIR>/<机器指纹>.tsv（目录不存在会建）
      --ratio-tolerance P   比值恶化的门限百分比（默认 15）—— 这条**会拦住人**
      --abs-tolerance P     绝对量恶化的提醒阈值（默认 30）—— 这条**只提醒**
      --reps N              每个用例跑 N 遍取最快（默认 3；大样本转码建议 1）
      --frames N            每个用例最多处理 N 个单位（默认全部）
      --cases LIST          只跑 case 名以这些前缀开头的（逗号分隔，如 decode,transcode）
      --no-ref              不跑 ffmpeg 参考实现（TSV 里 ref_per_unit 会留空）
  -h, --help                显示本帮助

用例（TSV 的 `case` 列）：
  decode/video/<样本>/<w>x<h>       VC-1 解码（Player::open 在计时之外）
  decode/audio/<样本>/<rate>hz      WMA 解码（单位是**每声道样本数**）
  transcode/mp4/<样本>              整条 .wmv → .mp4（-g 12、AAC 128k、不校验）
  decode/mpeg12/<样本>/<w>x<h>      MPEG-1/2 解码

为什么分「门」和「提醒」：
  绝对毫秒在 CI runner 上没有意义（同一份代码换台机器差 2×），只有
  「我们 / 参考实现」的比值对机器不敏感。所以比值恶化超过 --ratio-tolerance
  才失败；绝对量只打印提醒。基线按机器指纹分文件，换机器就不比 —— 见
  `bench/baseline/` 与 `crates/v2v-bench` 的模块文档。

例：
  # 量一遍，存成基线
  v2v bench --baseline-dir bench/baseline testing/sample.wmv
  # 改完代码再量，对着基线看有没有退化
  v2v bench --check bench/baseline/$(...).tsv testing/sample.wmv
";

/// `v2v scan` 的帮助。与 convert 的选项**一个都不重叠**，单独一份。
const SCAN_USAGE: &str = "\
v2v scan —— 递归找「我们能转的」视频，并说出能转成什么

用法：
  v2v scan [选项] <路径>...

选项：
      --all    连不能转的也列出来（默认只列能转的）
      --tsv    输出 TSV（第一行是表头，可管道给 awk / cut）
  -h, --help   显示本帮助

列：
  CONT      容器（ASF / AVI / MP4）—— 按**魔数**认，不看扩展名
  VIDEO     视频 FourCC；SIZE 是显示宽高
  AUDIO     音频编解码器 + 声道数 / 采样率（kHz）
  DURATION  容器声明的时长；`-` = 文件没写
  TARGET    能去的输出容器：wmv（MP43 in ASF）/ mp4（mp4v in MP4）
  `└` 开头的缩进行是**前提**（例如「音频不认识，只能 --no-audio」）

⚠️ 只读头部（容器头 / MP4 的 moov / AVI 的 hdrl+idx1），**一个样本都不读**。
   所以 TARGET 的意思是「容器声称的编解码器我们有解码器」，不是「真的解得开」——
   头部完好但帧数据烂掉的文件这里照样报能转。要确认得真跑一遍 convert。

目录会递归展开，**跳过符号链接**（防环、防同一个文件被数两遍）；命令行上直接
点名的符号链接照扫。读不动的子目录跳过不报。
";

/// 解析码率：纯数字按 bit/s 算，也接受 `k` / `M` 后缀（`500k`、`1.5M`）。
fn parse_bitrate(s: &str) -> Result<u32, String> {
    let t = s.trim();
    let (num, mul) = match t.chars().last() {
        Some('k') | Some('K') => (&t[..t.len() - 1], 1_000.0),
        Some('m') | Some('M') => (&t[..t.len() - 1], 1_000_000.0),
        _ => (t, 1.0),
    };
    let v: f64 = num
        .parse()
        .map_err(|_| format!("--video-bitrate 看不懂 `{s}`（要 bit/s，也可写 500k / 1.5M）"))?;
    let bits = v * mul;
    if !(bits >= 1.0 && bits <= f64::from(u32::MAX)) {
        return Err(format!("--video-bitrate `{s}` 超出范围"));
    }
    Ok(bits.round() as u32)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(msg) => {
            eprintln!("用法错误：{msg}\n\n{USAGE}");
            ExitCode::from(2)
        }
    }
}

/// `Ok(true)` = 全部成功（或没有超过门限的回归）；`Ok(false)` = 有文件失败 / 有回归。
fn run(args: &[String]) -> Result<bool, String> {
    let mut it = args.iter();
    let cmd = it.next().ok_or("缺少子命令（convert / trim / concat / scan / bench）")?;
    match cmd.as_str() {
        "-h" | "--help" => {
            print!("{USAGE}");
            Ok(true)
        }
        "convert" => run_convert(&mut it),
        "trim" => run_trim(&mut it),
        "concat" => run_concat(&mut it),
        "scan" => run_scan(&mut it),
        "bench" => run_bench(&mut it),
        other => Err(format!(
            "未知子命令 `{other}`（有 convert / trim / concat / scan / bench）"
        )),
    }
}

/// `v2v scan`：递归扫路径，只读头部，报出能转的（以及能转成什么）。
///
/// 结果走 **stdout**（它是一份报告，要能重定向 / 管道），统计走 stderr。
fn run_scan(it: &mut std::slice::Iter<'_, String>) -> Result<bool, String> {
    let mut all = false;
    let mut tsv = false;
    let mut paths: Vec<PathBuf> = Vec::new();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--all" => all = true,
            "--tsv" => tsv = true,
            "-h" | "--help" => {
                print!("{SCAN_USAGE}");
                return Ok(true);
            }
            other if other.starts_with('-') => return Err(format!("scan 不认 `{other}`")),
            other => paths.push(PathBuf::from(other)),
        }
    }
    if paths.is_empty() {
        return Err("scan 至少要给一个路径".into());
    }

    // 路径不存在是**运行期**错误（不是用法错误）：报一行、退出码 1，别糊一脸帮助。
    let entries = match scan(&paths) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("  ✗ {e}");
            return Ok(false);
        }
    };
    let out = if tsv {
        format_tsv(&entries, all)
    } else {
        format_table(&entries, all)
    };
    print!("{out}");

    let convertible = entries.iter().filter(|e| e.verdict.is_convertible()).count();
    eprintln!("  {convertible} / {} 个文件能转", entries.len());
    // 扫描本身成功就是 0 —— 「有些文件不能转」是**扫描的结论**，不是失败。
    Ok(true)
}

/// `v2v trim`：无损剪切（只搬样本，不解码、不重编码）。
fn run_trim(it: &mut std::slice::Iter<'_, String>) -> Result<bool, String> {
    let mut start: Option<f64> = None;
    let mut end: Option<f64> = None;
    let mut output: Option<PathBuf> = None;
    let mut input: Option<PathBuf> = None;
    while let Some(a) = it.next() {
        match a.as_str() {
            "-o" | "--out" => {
                output = Some(PathBuf::from(it.next().ok_or("-o 后面要跟输出文件")?));
            }
            "--start" => start = Some(parse_secs(it.next(), "--start")?),
            "--end" => end = Some(parse_secs(it.next(), "--end")?),
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(true);
            }
            other if other.starts_with('-') => return Err(format!("trim 不认 `{other}`")),
            other => {
                if input.is_some() {
                    return Err("trim 只接一个输入文件（多段用 concat）".into());
                }
                input = Some(PathBuf::from(other));
            }
        }
    }
    let input = input.ok_or("trim 要给一个输入文件")?;
    let output = output.ok_or("trim 要给 -o <输出文件>")?;
    let start = start.ok_or("trim 要给 --start <秒>")?;
    if start < 0.0 {
        return Err("--start 不能是负数".into());
    }
    let start_ms = (start * 1000.0).round() as u64;
    let end_ms = match end {
        Some(e) if e < 0.0 => return Err("--end 不能是负数".into()),
        Some(e) => Some((e * 1000.0).round() as u64),
        None => None,
    };

    match trim(&input, &output, start_ms, end_ms) {
        Ok(r) => {
            eprintln!(
                "  ✓ {} → {}：{} 帧（{} 关键帧）+ {} 个音频样本，{} → {} 字节",
                input.display(),
                output.display(),
                r.video_samples,
                r.key_frames,
                r.audio_samples,
                r.bytes_in,
                r.bytes_out
            );
            eprintln!(
                "      实际区间 {} ms ~ {} ms（请求起点 {start_ms} ms，已向后对齐到关键帧）",
                r.actual_start_ms, r.end_ms
            );
            Ok(true)
        }
        Err(e) => {
            eprintln!("  ✗ {}：{e}", input.display());
            Ok(false)
        }
    }
}

/// `v2v concat`：无损拼接（各段格式必须完全一致）。
fn run_concat(it: &mut std::slice::Iter<'_, String>) -> Result<bool, String> {
    let mut output: Option<PathBuf> = None;
    let mut inputs: Vec<PathBuf> = Vec::new();
    while let Some(a) = it.next() {
        match a.as_str() {
            "-o" | "--out" => {
                output = Some(PathBuf::from(it.next().ok_or("-o 后面要跟输出文件")?));
            }
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(true);
            }
            other if other.starts_with('-') => return Err(format!("concat 不认 `{other}`")),
            other => inputs.push(PathBuf::from(other)),
        }
    }
    let output = output.ok_or("concat 要给 -o <输出文件>")?;
    if inputs.len() < 2 {
        return Err("concat 至少要两个输入文件".into());
    }

    match concat(&inputs, &output) {
        Ok(r) => {
            eprintln!(
                "  ✓ {} 段 → {}：{} 帧 + {} 个音频样本，{} ms，{} 字节",
                r.segments,
                output.display(),
                r.video_samples,
                r.audio_samples,
                r.duration_ms,
                r.bytes_out
            );
            Ok(true)
        }
        Err(e) => {
            eprintln!("  ✗ {}：{e}", output.display());
            Ok(false)
        }
    }
}

/// 把「秒」（可带小数）解析成 f64。
///
/// 为什么不用 `parse::<u64>()`：`--start 12.5` 是最自然的写法，而按整秒取会静默把
/// 12.5 变成 12 —— 剪出来的东西比要的早半秒，还不报错。
fn parse_secs(raw: Option<&String>, flag: &str) -> Result<f64, String> {
    let raw = raw.ok_or(format!("{flag} 后面要跟秒数"))?;
    let n: f64 = raw
        .trim()
        .parse()
        .map_err(|_| format!("{flag} 要一个秒数（可带小数，如 12.5），读到 `{raw}`"))?;
    if !n.is_finite() {
        return Err(format!("{flag} 要一个有限数，读到 `{raw}`"));
    }
    Ok(n)
}

/// `v2v bench`：解析参数后交给 `v2v_cli::bench`。
///
/// 这里只做**参数**的事 —— 测量、写 TSV、比基线全在库里，那样它才能被测试直接调用
/// （见 `crates/v2v-cli/src/bench.rs` 的 `mod tests`）。
fn run_bench(it: &mut std::slice::Iter<'_, String>) -> Result<bool, String> {
    let mut opts = BenchOptions::default();
    let mut samples: Vec<PathBuf> = Vec::new();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => {
                opts.out = Some(PathBuf::from(it.next().ok_or("--out 后面要跟文件")?));
            }
            "--check" => {
                opts.check = Some(PathBuf::from(it.next().ok_or("--check 后面要跟基线文件")?));
            }
            "--baseline-dir" => {
                opts.baseline_dir = Some(PathBuf::from(
                    it.next().ok_or("--baseline-dir 后面要跟目录")?,
                ));
            }
            "--ratio-tolerance" => {
                opts.thresholds.ratio_pct = parse_pct(it.next(), "--ratio-tolerance")?;
            }
            "--abs-tolerance" => {
                opts.thresholds.abs_pct = parse_pct(it.next(), "--abs-tolerance")?;
            }
            "--reps" => {
                let v: usize = it
                    .next()
                    .ok_or("--reps 后面要跟数字")?
                    .parse()
                    .map_err(|_| "--reps 要正整数".to_string())?;
                if v == 0 {
                    return Err("--reps 要正整数".into());
                }
                opts.reps = v;
            }
            "--frames" => {
                let v: usize = it
                    .next()
                    .ok_or("--frames 后面要跟数字")?
                    .parse()
                    .map_err(|_| "--frames 要正整数".to_string())?;
                if v == 0 {
                    return Err("--frames 要正整数".into());
                }
                opts.frames = Some(v);
            }
            "--cases" => {
                let v = it.next().ok_or("--cases 后面要跟逗号分隔的前缀")?;
                opts.cases = v
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect();
                if opts.cases.is_empty() {
                    return Err("--cases 给了一串空前缀".into());
                }
            }
            "--no-ref" => opts.with_ref = false,
            "-h" | "--help" => {
                print!("{BENCH_USAGE}");
                return Ok(true);
            }
            other if other.starts_with('-') => {
                return Err(format!("未知选项 `{other}`"));
            }
            _ => samples.push(PathBuf::from(a)),
        }
    }
    bench::run(&samples, &opts)
}

/// 解析一个百分比（`15` / `15%` 都收）。
fn parse_pct(v: Option<&String>, flag: &str) -> Result<f64, String> {
    let raw = v.ok_or_else(|| format!("{flag} 后面要跟百分比"))?;
    let t = raw.trim().trim_end_matches('%');
    let n: f64 = t
        .parse()
        .map_err(|_| format!("{flag} 要一个非负数（可以带 %），读到 `{raw}`"))?;
    if !(n >= 0.0 && n.is_finite()) {
        return Err(format!("{flag} 要一个非负数，读到 `{raw}`"));
    }
    Ok(n)
}

/// `v2v convert`：解析参数后交给 `v2v_cli::convert_batch`。
fn run_convert(it: &mut std::slice::Iter<'_, String>) -> Result<bool, String> {
    let mut opts = ConvertOptions::default();
    let mut out_dir: Option<PathBuf> = None;
    let mut inputs: Vec<PathBuf> = Vec::new();
    // `--fast` 只是「把线程数设成本机并行度」的糖；显式 `--threads` 优先于它。
    let mut fast = false;
    let mut threads_set = false;
    let mut speed_set = false;

    while let Some(a) = it.next() {
        match a.as_str() {
            "-o" | "--out-dir" => {
                out_dir = Some(PathBuf::from(it.next().ok_or("--out-dir 后面要跟目录")?));
            }
            "-q" | "--qscale" => {
                let v: u8 = it
                    .next()
                    .ok_or("--qscale 后面要跟数字")?
                    .parse()
                    .map_err(|_| "--qscale 要 1..=31 的整数".to_string())?;
                opts.qscale = v;
            }
            "--mp4" => opts.format = OutputFormat::Mp4,
            "--wav" => opts.format = OutputFormat::Wav,
            "--ogg" => opts.format = OutputFormat::Ogg,
            "--pcm" => opts.audio = Mp4Audio::Pcm,
            "--aac-bitrate" => {
                opts.aac_bitrate = it
                    .next()
                    .ok_or("--aac-bitrate 后面要跟数字")?
                    .parse()
                    .map_err(|_| "--aac-bitrate 要正整数（bit/s）".to_string())?;
            }
            "--no-ms" => opts.ms_stereo = false,
            "--trellis" => opts.trellis = true,
            "--threads" => {
                let v: usize = it
                    .next()
                    .ok_or("--threads 后面要跟数字")?
                    .parse()
                    .map_err(|_| "--threads 要正整数".to_string())?;
                if v == 0 {
                    return Err("--threads 要正整数".into());
                }
                opts.threads = v;
                threads_set = true;
            }
            "--fast" => fast = true,
            "--speed" => {
                let v: u8 = it
                    .next()
                    .ok_or("--speed 后面要跟数字")?
                    .parse()
                    .map_err(|_| "--speed 要 0..=2 的整数".to_string())?;
                if v > 3 {
                    return Err("--speed 要 0..=2".into());
                }
                opts.speed = v;
                speed_set = true;
            }
            "--video-bitrate" => {
                let v = it.next().ok_or("--video-bitrate 后面要跟数字")?;
                let n = parse_bitrate(v)?;
                opts.video_bitrate = Some(n);
            }
            "--fps" => {
                let v: u32 = it
                    .next()
                    .ok_or("--fps 后面要跟数字")?
                    .parse()
                    .map_err(|_| "--fps 要正整数".to_string())?;
                if v == 0 {
                    return Err("--fps 要正整数".into());
                }
                opts.fps = Some(v);
            }
            "-g" | "--gop" => {
                opts.keyframe_interval = it
                    .next()
                    .ok_or("--gop 后面要跟数字")?
                    .parse()
                    .map_err(|_| "--gop 要非负整数".to_string())?;
            }
            "-n" | "--max-frames" => {
                let v: usize = it
                    .next()
                    .ok_or("--max-frames 后面要跟数字")?
                    .parse()
                    .map_err(|_| "--max-frames 要非负整数".to_string())?;
                opts.max_frames = if v == 0 { None } else { Some(v) };
            }
            "--no-audio" => opts.copy_audio = false,
            "--no-verify" => opts.verify = false,
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(true);
            }
            other if other.starts_with('-') => {
                return Err(format!("未知选项 `{other}`"));
            }
            _ => inputs.push(PathBuf::from(a)),
        }
    }

    if fast && !threads_set {
        // 本机并行度（`available_parallelism` 已经考虑了 cgroup/亲和性）。
        // 并行度上限本来就是 GOP 数，短视频/大 GOP 下多起的 worker 会自己空转，无害。
        opts.threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
    }
    // `--fast` 同时带速度档（少试帧内候选、缩运动估计）。档位选在「PSNR 相对 ffmpeg
    // 仍在 2% 以内」的最快一档（见 README 的速度档实测）；显式 `--speed` 优先。
    const FAST_SPEED: u8 = 2;
    if fast && !speed_set {
        opts.speed = FAST_SPEED;
    }

    if inputs.is_empty() {
        return Err("至少给一个输入文件".into());
    }
    if !(1..=31).contains(&opts.qscale) {
        return Err(format!("--qscale {} 不在 1..=31", opts.qscale));
    }

    // 输出目录：默认取第一个输入所在目录
    let out_dir = match out_dir {
        Some(d) => d,
        None => inputs[0]
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from(".")),
    };
    if !out_dir.is_dir() {
        std::fs::create_dir_all(&out_dir)
            .map_err(|e| format!("建不了输出目录 {}：{e}", out_dir.display()))?;
    }

    let verify = match opts.format {
        OutputFormat::Asf if opts.verify => "开",
        OutputFormat::Asf => "关",
        // `.mp4` 这条路**还没接**校验（不是「没有解码器」—— `v2v-mp4v` 有解码器，
        // 只是 CLI 没把产物解回来比 PSNR）。见 lib.rs 的模块文档。
        OutputFormat::Mp4 => "未实现（.mp4 这条路没接 PSNR 校验）",
        // 抽轨没有视频，也就没有 PSNR 可算。
        OutputFormat::Wav => "不适用（WAV 只有音频）",
        OutputFormat::Ogg => "不适用（重封装，不改码流）",
    };
    let vbr = match opts.video_bitrate {
        Some(b) => format!("，视频目标 {} kbps", b / 1000),
        None => String::new(),
    };
    eprintln!(
        "v2v：{} 个文件 → {}（{}，qscale {}，GOP {}，校验 {}{}）",
        inputs.len(),
        out_dir.display(),
        match opts.format {
            OutputFormat::Asf => ".wmv / MP43 + 音频直通".to_string(),
            OutputFormat::Mp4 => match opts.audio {
                // 「纯音频输入」要提一句：那条路没有 MPEG-4 Part 2 轨，只有音频。
                Mp4Audio::Aac => format!(
                    ".mp4 / MPEG-4 Part 2 + AAC {}（无视频轨的输入只有音频轨）",
                    opts.aac_bitrate
                ),
                Mp4Audio::Pcm => {
                    ".mp4 / MPEG-4 Part 2 + PCM（无视频轨的输入只有音频轨）".to_string()
                }
            },
            OutputFormat::Wav => ".wav / PCM16（只抽音频，不转视频）".to_string(),
            OutputFormat::Ogg => ".ogg / 重封装（只搬页，码流逐字节不变）".to_string(),
        },
        opts.qscale,
        if opts.keyframe_interval == 0 {
            "关（全 I 帧）".into()
        } else {
            opts.keyframe_interval.to_string()
        },
        verify,
        vbr
    );

    let results = convert_batch(&inputs, &out_dir, &opts);
    let mut failed = 0usize;
    for (input, r) in &results {
        match r {
            Ok((out, rep)) => {
                let psnr = match rep.psnr_db {
                    Some(p) if p.is_finite() => format!("{p:.2} dB"),
                    Some(_) => "无损".into(),
                    None => "未校验".into(),
                };
                eprintln!(
                    "  ✓ {} → {}：{} 帧（{} 关键帧）+ {} 个音频样本，{} → {} 字节，PSNR {}{}",
                    input.display(),
                    out.display(),
                    rep.frames,
                    rep.key_frames,
                    rep.audio_payloads,
                    rep.bytes_in,
                    rep.bytes_out,
                    psnr,
                    match rep.video_kbps {
                        // 码率控制开着才有 —— 这是「有没有够到目标」的唯一凭据。
                        Some(k) => format!("，视频实际 {k:.0} kbps"),
                        None => String::new(),
                    }
                );
                if rep.skipped_audio > 0 {
                    eprintln!(
                        "      （跳过 {} 个音频样本：--no-audio）",
                        rep.skipped_audio
                    );
                }
            }
            Err(e) => {
                failed += 1;
                eprintln!("  ✗ {}：{e}", input.display());
            }
        }
    }
    eprintln!("完成：{} 成功 / {} 失败", results.len() - failed, failed);
    Ok(failed == 0)
}

#[cfg(test)]
mod tests {
    use super::parse_bitrate;

    #[test]
    fn parses_bitrate_with_optional_suffix() {
        assert_eq!(parse_bitrate("300000").unwrap(), 300_000);
        assert_eq!(parse_bitrate("500k").unwrap(), 500_000);
        assert_eq!(parse_bitrate("1.5M").unwrap(), 1_500_000);
        assert_eq!(parse_bitrate(" 2K ").unwrap(), 2_000);
        assert_eq!(parse_bitrate("128k").unwrap(), 128_000);
    }

    #[test]
    fn rejects_garbage_and_out_of_range() {
        for bad in ["", "abc", "12x", "0", "-5", "999999M"] {
            assert!(
                parse_bitrate(bad).is_err(),
                "`{bad}` 不该被接受，却解析成了 {:?}",
                parse_bitrate(bad)
            );
        }
    }
}
