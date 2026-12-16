//! `mp4v` 解码基准：只解视频、量 ms/帧，并打产物字节的 FNV 校验和。
//!
//! 用法（release 下才有意义）：
//!
//! ```text
//!   bench_decode <in.mp4> [reps]
//! ```
//!
//! 输入是带 `mp4v` 轨的 `.mp4` —— 例如我们自己 `v2v convert --mp4` 的产物
//! （ffmpeg 编的 mpeg4 可能用了我们没做的工具，解不动）。每次 `reps` 都换一个
//! 全新解码器解全部样本并算 **Y+U+V 的 FNV 校验和**：优化前后校验和必须一致
//! （判据是「同语义更快」，不是「跑通了」）。

use std::fs::File;
use std::io::BufReader;
use std::time::Instant;

use v2v_mp4::Mp4Demuxer;

fn fnv(bytes: &[u8], mut h: u64) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 1 {
        eprintln!("用法：bench_decode <in.mp4> [reps]");
        std::process::exit(2);
    }
    let path = &args[0];
    let reps: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(3);

    let mut demux = Mp4Demuxer::new(BufReader::new(File::open(path).expect("打不开输入")))
        .expect("Mp4Demuxer");
    let streams = demux.streams().to_vec();
    let st = streams
        .iter()
        .find(|s| s.video.is_some())
        .expect("没有视频轨");
    let vnum = st.number;
    let vf = st.video.as_ref().unwrap();
    let vol = v2v_mp4v::Vol::parse(&vf.extra).expect("VOL");
    let mut samples = Vec::new();
    while let Some(s) = demux.next_sample().expect("解封装") {
        if s.stream == vnum {
            samples.push(s.data);
        }
    }

    // 计时轮：只解码（`black_box` 产物，别让编译器把整趟优化掉）。
    let mut best = f64::MAX;
    for _ in 0..reps {
        let mut dec = v2v_mp4v::Decoder::new(vol).expect("建解码器");
        let t = Instant::now();
        for s in &samples {
            let f = dec.decode(s).expect("解码");
            std::hint::black_box(&f);
        }
        best = best.min(t.elapsed().as_secs_f64());
    }

    // 校验和轮（不计时）：Y+U+V 全部字节的 FNV —— 优化前后必须一致。
    let mut dec = v2v_mp4v::Decoder::new(vol).expect("建解码器");
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for s in &samples {
        let f = dec.decode(s).expect("解码");
        h = fnv(&f.y, h);
        h = fnv(&f.u, h);
        h = fnv(&f.v, h);
    }
    println!(
        "frames={} best={:.3} ms ({:.3} ms/frame) hash={:016x}",
        samples.len(),
        best * 1000.0,
        best * 1000.0 / samples.len() as f64,
        h
    );
}
