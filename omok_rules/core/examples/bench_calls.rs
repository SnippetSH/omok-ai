//! 실제 탐색이 부른 find_vcf / find_vct 호출 기록 (scratch/rust_mcts/dump_calls.py) 을 다시 돌려
//! 예전 구현 (reference) 과 새 구현의 결과가 같은지 확인하고 시간을 잰다.
//!
//!     cargo run --release -p omok-rules-core --features reference --example bench_calls -- calls.txt [--new-only] [--limit N]

use std::collections::BTreeMap;
use std::time::Instant;

use omok_rules_core::{self as rules, reference, Board};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = &args[1];
    let new_only = args.iter().any(|a| a == "--new-only");
    let limit = args.iter().position(|a| a == "--limit").map(|i| args[i + 1].parse::<usize>().unwrap());
    let text = std::fs::read_to_string(path).unwrap();
    // 그룹 → (호출 수, 예전 초, 새 초, 찾은 수)
    let mut groups: BTreeMap<String, (usize, f64, f64, usize)> = BTreeMap::new();
    let mut mismatch = 0;
    let mut new_times: Vec<(String, f64)> = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if limit.is_some_and(|l| n >= l) {
            break;
        }
        let f: Vec<&str> = line.split(' ').collect();
        let (kind, att, depth, nodes, vdepth, place) =
            (f[0], f[1].parse::<i32>().unwrap(), f[2].parse::<u32>().unwrap(), f[3].parse::<u32>().unwrap(),
             f[4].parse::<u32>().unwrap(), f[5]);
        let cells: Vec<i32> = f[6].bytes().map(|c| match c { b'x' => 1, b'o' => -1, _ => 0 }).collect();
        let b = Board::from_slice(&cells).unwrap();
        let run_new = || if kind == "vcf" { rules::find_vcf(&b, att, depth, nodes) } else { rules::find_vct(&b, att, depth, nodes, vdepth) };
        let run_old = || if kind == "vcf" { reference::vcf::find_vcf(&b, att, depth, nodes) } else { reference::vct::find_vct(&b, att, depth, nodes, vdepth) };
        let t = Instant::now();
        let new = run_new();
        let tn = t.elapsed().as_secs_f64();
        let (old, to) = if new_only {
            (None, 0.0)
        } else {
            let t = Instant::now();
            let o = run_old();
            (o, t.elapsed().as_secs_f64())
        };
        if !new_only && old != new {
            mismatch += 1;
            if mismatch <= 5 {
                eprintln!("불일치 #{n}: {kind} {att} d{depth} n{nodes}\n  old {old:?}\n  new {new:?}");
            }
        }
        let key = format!("{kind} {place} d{depth} n{nodes}");
        let g = groups.entry(key.clone()).or_default();
        g.0 += 1;
        g.1 += to;
        g.2 += tn;
        g.3 += usize::from(new.is_some());
        new_times.push((key, tn));
    }
    println!("{:28} {:>7} {:>10} {:>10} {:>7} {:>6}", "그룹", "호출", "예전 ms", "새 ms", "배", "찾음");
    let (mut to, mut tn) = (0.0, 0.0);
    for (k, (c, o, nw, found)) in &groups {
        println!("{k:28} {c:7} {:10.4} {:10.4} {:7.1} {found:6}", o / *c as f64 * 1e3, nw / *c as f64 * 1e3,
                 if *nw > 0.0 { o / nw } else { 0.0 });
        to += o;
        tn += nw;
    }
    println!("합계: 예전 {to:.3}초, 새 {tn:.3}초 ({:.1}배), 불일치 {mismatch}", if tn > 0.0 { to / tn } else { 0.0 });
    // 판 만들기 (Pos::new) 만의 시간: VCF 호출 하나당 고정 비용
    let boards: Vec<Board> = text.lines().take(5000).map(|line| {
        let f: Vec<&str> = line.split(' ').collect();
        let cells: Vec<i32> = f[6].bytes().map(|c| match c { b'x' => 1, b'o' => -1, _ => 0 }).collect();
        Board::from_slice(&cells).unwrap()
    }).collect();
    let t = Instant::now();
    let mut acc = 0;
    for b in &boards {
        acc += rules::win_points(b, 1).len();
    }
    println!("win_points (판 만들기 포함) 호출당 {:.4} ms ({acc})", t.elapsed().as_secs_f64() / boards.len() as f64 * 1e3);
    // 새 구현 VCT 호출 시간 분포 (중앙값)
    for k in groups.keys().filter(|k| k.starts_with("vct")) {
        let mut v: Vec<f64> = new_times.iter().filter(|(g, _)| g == k).map(|(_, t)| *t).collect();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("{k}: 새 중앙값 {:.3} ms, 평균 {:.3} ms", v[v.len() / 2] * 1e3, v.iter().sum::<f64>() / v.len() as f64 * 1e3);
    }
}
