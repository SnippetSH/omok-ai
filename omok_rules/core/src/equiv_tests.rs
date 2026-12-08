//! 새 구현과 예전 구현 (reference) 이 같은 결과를 내는지 무작위 판으로 비교한다.

use crate::reference as old;
use crate::*;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// 판 전체에 고르게 뿌린 판 (밀도 다양)
fn uniform(r: &mut Rng) -> Board {
    let fill = 5 + r.below(55);
    let black = 30 + r.below(41);
    let mut b = Board::empty();
    for y in 0..SIZE as i32 {
        for x in 0..SIZE as i32 {
            if r.below(100) < fill {
                b.set(x, y, if r.below(100) < black { BLACK } else { WHITE });
            }
        }
    }
    b
}

/// 실제 대국처럼 한 곳에 모인 판 (흑백 번갈아, 이미 둔 돌 근처에 둠)
fn clustered(r: &mut Rng) -> Board {
    let mut b = Board::empty();
    let n = 6 + r.below(50) as usize;
    let (cx, cy) = (3 + r.below(9) as i32, 3 + r.below(9) as i32);
    b.set(cx, cy, BLACK);
    let mut stones = vec![(cx, cy)];
    let mut color = WHITE;
    while stones.len() < n {
        let (sx, sy) = stones[r.below(stones.len() as u64) as usize];
        let (x, y) = (sx + r.below(5) as i32 - 2, sy + r.below(5) as i32 - 2);
        if b.get(x, y) == Some(EMPTY) {
            b.set(x, y, color);
            stones.push((x, y));
            color = -color;
        }
    }
    b
}

/// 다른 테스트용: 실제 대국처럼 모인 판만 (위협이 많아 VCT 가 실제로 돈다)
pub(crate) fn sample_boards(seed: u64, n: usize) -> Vec<Board> {
    let mut r = Rng(seed);
    (0..n).map(|_| clustered(&mut r)).collect()
}

fn boards(seed: u64, n: usize) -> Vec<Board> {
    let mut r = Rng(seed);
    (0..n).map(|i| if i % 2 == 0 { uniform(&mut r) } else { clustered(&mut r) }).collect()
}

#[test]
fn point_checks_match_reference() {
    for b in boards(0x1234_5678, 600) {
        for y in 0..SIZE {
            for x in 0..SIZE {
                // 빈칸은 흑 / 백을 놓아 보고, 돌이 있는 칸은 그대로
                let mut variants = vec![];
                if b.get(x as i32, y as i32) == Some(EMPTY) {
                    for c in [BLACK, WHITE] {
                        let mut bb = b.clone();
                        bb.set(x as i32, y as i32, c);
                        variants.push(bb);
                    }
                } else {
                    variants.push(b.clone());
                }
                for v in &variants {
                    assert_eq!(check_win(v, x, y), old::check_win(v, x, y), "check_win {x},{y}");
                    assert_eq!(check_33(v, x, y), old::check_33(v, x, y), "check_33 {x},{y}");
                    assert_eq!(check_44(v, x, y), old::check_44(v, x, y), "check_44 {x},{y}");
                    assert_eq!(check_overline(v, x, y), old::check_overline(v, x, y), "overline {x},{y}");
                    assert_eq!(is_forbidden(v, x, y), old::is_forbidden(v, x, y), "is_forbidden {x},{y}");
                }
            }
        }
        assert_eq!(forbidden_points(&b), old::forbidden_points(&b));
        for c in [BLACK, WHITE] {
            assert_eq!(win_points(&b, c), old::vcf::win_points(&b, c));
        }
    }
}

#[test]
fn vcf_matches_reference() {
    for (i, b) in boards(0x9E37_79B9, 800).iter().enumerate() {
        for c in [BLACK, WHITE] {
            for (d, n) in [(4, 500), (20, 500), (20, 5_000)] {
                assert_eq!(find_vcf(b, c, d, n), old::vcf::find_vcf(b, c, d, n), "board {i} color {c} d{d} n{n}");
            }
        }
    }
}

#[test]
fn staged_vcf_matches_two_calls() {
    // 얕게 (4) → 깊게 (20) 두 번 부르는 것과, 깊이 제한에 안 걸렸으면 두 번째를 건너뛰는 것이 같은 결과
    for (i, b) in boards(0x5151_7272, 1500).iter().enumerate() {
        for c in [BLACK, WHITE] {
            for n in [500, 3_000] {
                let two = old::vcf::find_vcf(b, c, 4, n).or_else(|| old::vcf::find_vcf(b, c, 20, n));
                assert_eq!(crate::vcf::staged_vcf_board(b, c, 4, 20, n), two, "board {i} color {c} n{n}");
            }
        }
    }
}

#[test]
fn vct_matches_reference() {
    // 예전 VCT 가 느려서 판 수를 줄인다 (모인 판 위주: 위협이 많아 탐색이 실제로 돈다)
    let mut r = Rng(0xDEAD_BEEF);
    for i in 0..160 {
        let b = if i % 4 == 0 { uniform(&mut r) } else { clustered(&mut r) };
        for c in [BLACK, WHITE] {
            for (d, n, v) in [(2, 2_000, 8), (4, 3_000, 8)] {
                assert_eq!(find_vct(&b, c, d, n, v), old::vct::find_vct(&b, c, d, n, v), "board {i} color {c} d{d}");
            }
        }
    }
}
