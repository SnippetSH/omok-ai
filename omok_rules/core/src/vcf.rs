//! VCF (Victory by Continuous Fours) 탐색.
//!
//! 공격자가 매 수 사(四)를 만들어 상대가 막을 수밖에 없게 하면서 5목에 도달하는 수순을 찾는다.
//! - 공격자가 흑이면 금수 자리는 둘 수 없다 (5목은 금수보다 우선).
//! - 방어자가 막아야 할 자리가 흑 금수면 막을 수 없으므로 공격 성공.
//! - 방어자가 막은 수로 반대로 사(반격 사)가 생기면, 공격자는 그 자리를 막으면서 동시에 사를 만들어야 한다.
//! - 공격자가 사를 만들었는데 방어자에게 이미 5목 자리가 있으면 방어자가 먼저 이기므로 실패.

use super::*;

/// (x, y) 가 빈칸일 때, color 가 두면 승리(흑 정확히 5, 백 5 이상)인지
pub(crate) fn wins_at(b: &mut Board, x: i32, y: i32, color: i32) -> bool {
    b.set(x, y, color);
    let win = DIRS.iter().any(|&d| {
        let r = run_len(b, x, y, d, color);
        if color == BLACK { r == 5 } else { r >= 5 }
    });
    b.set(x, y, EMPTY);
    win
}

/// color 가 (x, y) 에 둘 수 있는지 (흑은 금수 불가, 단 5목은 허용)
pub(crate) fn legal(b: &mut Board, x: i32, y: i32, color: i32) -> bool {
    if color != BLACK {
        return true;
    }
    b.set(x, y, BLACK);
    let ok = !forbidden_at(b, x, y);
    b.set(x, y, EMPTY);
    ok
}

/// 판의 모든 5칸 구간 중 상대 돌 없이 color 돌이 `stones` 개인 구간의 빈칸들 (중복 제거, 순서 고정)
pub(crate) fn window_empties(b: &Board, color: i32, stones: usize) -> Vec<(i32, i32)> {
    let mut mark = [false; CELLS];
    let mut out = Vec::new();
    let n = SIZE as i32;
    for &(dx, dy) in &DIRS {
        for y in 0..n {
            for x in 0..n {
                let (ex, ey) = (x + dx * 4, y + dy * 4);
                if !(0..n).contains(&ex) || !(0..n).contains(&ey) {
                    continue;
                }
                let (mut own, mut empty) = (0, 0);
                for k in 0..5 {
                    match b.get(x + dx * k, y + dy * k) {
                        Some(c) if c == color => own += 1,
                        Some(EMPTY) => empty += 1,
                        _ => break,
                    }
                }
                if own == stones && own + empty == 5 {
                    for k in 0..5 {
                        let (px, py) = (x + dx * k, y + dy * k);
                        let i = py as usize * SIZE + px as usize;
                        if b.get(px, py) == Some(EMPTY) && !mark[i] {
                            mark[i] = true;
                            out.push((px, py));
                        }
                    }
                }
            }
        }
    }
    out
}

/// color 가 한 수에 이길 수 있는 빈칸 전체 (5칸 구간에 4개 있는 곳만 실제 검사)
pub(crate) fn all_win_points(b: &mut Board, color: i32) -> Vec<(i32, i32)> {
    let mut out: Vec<(i32, i32)> = window_empties(b, color, 4)
        .into_iter()
        .filter(|&(x, y)| wins_at(b, x, y, color))
        .collect();
    out.sort_by_key(|&(x, y)| (y, x));
    out
}

/// color 가 두면 사(四)가 될 수 있는 후보 칸 (5칸 구간에 3개 있는 곳)
fn four_candidates(b: &Board, color: i32) -> Vec<(i32, i32)> {
    window_empties(b, color, 3)
}

/// (x, y) 에 방금 color 를 둔 뒤, 그 수를 지나는 4개 줄 위에 생긴 color 의 승리 칸
pub(crate) fn new_win_points(b: &mut Board, x: i32, y: i32, color: i32) -> Vec<(i32, i32)> {
    let mut out: Vec<(i32, i32)> = Vec::new();
    for &(dx, dy) in &DIRS {
        for t in -4..=4 {
            let (qx, qy) = (x + dx * t, y + dy * t);
            if t != 0 && b.get(qx, qy) == Some(EMPTY) && !out.contains(&(qx, qy)) && wins_at(b, qx, qy, color) {
                out.push((qx, qy));
            }
        }
    }
    out
}

pub(crate) struct Search {
    pub(crate) nodes: u32,
    pub(crate) max_nodes: u32,
}

impl Search {
    /// 공격자 차례. 성공하면 공격자 수부터 시작하는 수순 (공격, 방어, 공격, ..., 마지막 공격)
    pub(crate) fn attack(&mut self, b: &mut Board, att: i32, depth: u32) -> Option<Vec<(i32, i32)>> {
        self.nodes += 1;
        if self.nodes > self.max_nodes {
            return None;
        }
        let def = -att;

        // 바로 이기는 수
        if let Some(&p) = all_win_points(b, att).first() {
            return Some(vec![p]);
        }
        if depth == 0 {
            return None;
        }

        // 상대에게 5목 자리가 있으면 그 자리를 막아야만 함 (두 곳 이상이면 못 막음)
        let def_threats = all_win_points(b, def);
        let candidates: Vec<(i32, i32)> = match def_threats.len() {
            0 => four_candidates(b, att),
            1 => def_threats,
            _ => return None,
        };

        for (x, y) in candidates {
            b.set(x, y, att);
            let threats = new_win_points(b, x, y, att);
            // 사가 아니면 건너뜀. 금수 판정(비쌈)은 사가 되는 수에만 한다.
            if threats.is_empty() || (att == BLACK && forbidden_at(b, x, y)) {
                b.set(x, y, EMPTY);
                continue;
            }
            let result = match threats.len() {
                0 => None,
                1 => {
                    let (qx, qy) = threats[0];
                    if def == BLACK && !legal(b, qx, qy, BLACK) {
                        Some(vec![]) // 막을 자리가 흑 금수
                    } else {
                        b.set(qx, qy, def);
                        let r = self.attack(b, att, depth - 1).map(|rest| {
                            let mut v = vec![(qx, qy)];
                            v.extend(rest);
                            v
                        });
                        b.set(qx, qy, EMPTY);
                        r
                    }
                }
                _ => {
                    // 승리 칸이 둘 이상 (열린 사 / 4-4): 방어자가 금수 아닌 칸으로 하나만 막을 수 있음 → 다음 수에 승리
                    let mut rest = threats.clone();
                    let blockable: Vec<_> = threats.iter().copied().filter(|&(qx, qy)| def != BLACK || legal(b, qx, qy, BLACK)).collect();
                    if let Some(&q) = blockable.first() {
                        rest.retain(|&p| p != q);
                        Some(vec![q, rest[0]])
                    } else {
                        Some(vec![])
                    }
                }
            };
            b.set(x, y, EMPTY);
            if let Some(rest) = result {
                let mut v = vec![(x, y)];
                v.extend(rest);
                return Some(v);
            }
        }
        None
    }
}

/// attacker(1 흑 / -1 백) 차례에서 VCF 수순을 찾는다.
/// 반환: Some(수순 [(x, y), ...]) — 짝수 번째(0, 2, ..) 가 공격자 수, 홀수 번째가 방어자의 강제 응수.
///       수순이 비어 있지 않으면 첫 수가 지금 둘 수. None 이면 (depth / node 제한 안에서) VCF 없음.
pub fn find_vcf(board: &Board, attacker: i32, max_depth: u32, max_nodes: u32) -> Option<Vec<(usize, usize)>> {
    let mut b = board.clone();
    let mut s = Search { nodes: 0, max_nodes };
    s.attack(&mut b, attacker, max_depth)
        .map(|v| v.into_iter().map(|(x, y)| (x as usize, y as usize)).collect())
}

/// color 가 한 수에 이길 수 있는 칸 목록 (흑은 정확히 5목, 백은 5목 이상)
pub fn win_points(board: &Board, color: i32) -> Vec<(usize, usize)> {
    let mut b = board.clone();
    all_win_points(&mut b, color).into_iter().map(|(x, y)| (x as usize, y as usize)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn board(stones: &[(i32, i32, i32)]) -> Board {
        let mut b = Board::empty();
        for &(x, y, c) in stones {
            b.set(x, y, c);
        }
        b
    }

    /// 수순 검증: 공격자 수는 모두 합법이고 사 이상, 방어자 수는 유일한 승리 칸 차단, 마지막은 승리
    fn check_sequence(b0: &Board, att: i32, seq: &[(usize, usize)]) {
        let mut b = b0.clone();
        for (i, &(x, y)) in seq.iter().enumerate() {
            let (x, y) = (x as i32, y as i32);
            assert_eq!(b.get(x, y), Some(EMPTY), "move {i} on occupied cell");
            let color = if i % 2 == 0 { att } else { -att };
            if i % 2 == 0 {
                assert!(legal(&mut b, x, y, color), "attacker move {i} illegal");
            }
            b.set(x, y, color);
            if i == seq.len() - 1 {
                assert!(check_win(&b, x as usize, y as usize).unwrap(), "last move does not win");
            } else if i % 2 == 0 {
                assert!(!all_win_points(&mut b, att).is_empty(), "attacker move {i} is not a four");
            }
        }
    }

    #[test]
    fn white_double_four_in_one() {
        // 백: 가로 (5,7)(6,7)(7,7) 왼쪽 흑 막힘, 세로 (8,4)(8,5)(8,6) 위쪽 흑 막힘 → (8,7) 4-4
        let b = board(&[(5, 7, WHITE), (6, 7, WHITE), (7, 7, WHITE), (4, 7, BLACK),
                        (8, 4, WHITE), (8, 5, WHITE), (8, 6, WHITE), (8, 3, BLACK)]);
        let seq = find_vcf(&b, WHITE, 10, 100_000).expect("vcf");
        assert_eq!(seq[0], (8, 7));
        check_sequence(&b, WHITE, &seq);
    }

    #[test]
    fn black_double_four_is_forbidden() {
        // 같은 모양을 흑으로: 4-4 는 금수라 VCF 아님
        let b = board(&[(5, 7, BLACK), (6, 7, BLACK), (7, 7, BLACK), (4, 7, WHITE),
                        (8, 4, BLACK), (8, 5, BLACK), (8, 6, BLACK), (8, 3, WHITE)]);
        assert_eq!(find_vcf(&b, BLACK, 10, 100_000), None);
    }

    #[test]
    fn two_step_vcf() {
        // 백: 세로 (7,4)(7,5)(7,6) 위 흑 막힘 → (7,7) 사, 흑 (7,8) 강제 → (6,7) 가로 열린 사
        let b = board(&[(7, 4, WHITE), (7, 5, WHITE), (7, 6, WHITE), (7, 3, BLACK),
                        (4, 7, WHITE), (5, 7, WHITE)]);
        let seq = find_vcf(&b, WHITE, 10, 100_000).expect("vcf");
        assert_eq!(&seq[..3], &[(7, 7), (7, 8), (6, 7)]);
        check_sequence(&b, WHITE, &seq);
    }

    #[test]
    fn open_three_is_vcf_but_blocked_three_is_not() {
        // 열린 삼 → 열린 사를 만들면 승리 칸 2개 → VCF
        let b = board(&[(5, 7, BLACK), (6, 7, BLACK), (7, 7, BLACK)]);
        let seq = find_vcf(&b, BLACK, 10, 100_000).expect("vcf");
        check_sequence(&b, BLACK, &seq);
        // 한쪽이 막힌 삼 → 사를 만들어도 한 번 막으면 끝
        let b = board(&[(4, 7, WHITE), (5, 7, BLACK), (6, 7, BLACK), (7, 7, BLACK)]);
        assert_eq!(find_vcf(&b, BLACK, 10, 100_000), None);
    }

    #[test]
    fn immediate_win_and_win_points() {
        let b = board(&[(3, 7, WHITE), (4, 7, WHITE), (5, 7, WHITE), (6, 7, WHITE)]);
        assert_eq!(find_vcf(&b, WHITE, 10, 100_000), Some(vec![(2, 7)]));
        assert_eq!(win_points(&b, WHITE), vec![(2, 7), (7, 7)]);
        // 흑 장목 자리는 승리 칸이 아님
        let b = board(&[(1, 7, BLACK), (3, 7, BLACK), (4, 7, BLACK), (5, 7, BLACK), (6, 7, BLACK)]);
        assert_eq!(win_points(&b, BLACK), vec![(7, 7)]);
    }

    #[test]
    fn black_cannot_block_on_forbidden_point() {
        // 백 사의 막을 자리 (7,7) 이 흑에게 3-3 금수 → 백 사가 곧 승리
        let b = board(&[(7, 3, WHITE), (7, 4, WHITE), (7, 5, WHITE), (7, 2, BLACK),   // 백 세로, (7,6) 에 두면 사, 막을 자리 (7,7)
                        (5, 7, BLACK), (6, 7, BLACK), (5, 5, BLACK), (6, 6, BLACK)]);  // (7,7) 은 흑 가로 + 대각선 열린 삼 → 3-3
        let mut bb = b.clone();
        bb.set(7, 6, WHITE);
        assert!(!legal(&mut bb, 7, 7, BLACK), "test setup: (7,7) should be forbidden for black");
        let seq = find_vcf(&b, WHITE, 10, 100_000).expect("vcf");
        assert_eq!(seq, vec![(7, 6)]);
    }

    #[test]
    fn edges_no_panic() {
        let b = board(&[(0, 0, WHITE), (14, 14, WHITE), (0, 14, BLACK), (14, 0, BLACK)]);
        assert_eq!(find_vcf(&b, WHITE, 10, 100_000), None);
        assert_eq!(find_vcf(&b, BLACK, 10, 100_000), None);
    }
}
