//! VCF (Victory by Continuous Fours) 탐색.
//!
//! 공격자가 매 수 사(四)를 만들어 상대가 막을 수밖에 없게 하면서 5목에 도달하는 수순을 찾는다.
//! - 공격자가 흑이면 금수 자리는 둘 수 없다 (5목은 금수보다 우선).
//! - 방어자가 막아야 할 자리가 흑 금수면 막을 수 없으므로 공격 성공.
//! - 방어자가 막은 수로 반대로 사(반격 사)가 생기면, 공격자는 그 자리를 막으면서 동시에 사를 만들어야 한다.
//! - 공격자가 사를 만들었는데 방어자에게 이미 5목 자리가 있으면 방어자가 먼저 이기므로 실패.
//!
//! 판은 증분식 (`pos::Pos`): 5칸 구간별 돌 수를 들고 다녀서, 승리 칸 / 사 후보를 판 전체를 훑지 않고 구한다.
//! 후보 순서와 노드 수 세기는 예전 구현과 같아서 같은 판에서 같은 수순을 낸다.

use crate::pos::{List, Pos};
use crate::{Board, BLACK};

pub(crate) struct Search {
    pub(crate) nodes: u32,
    pub(crate) max_nodes: u32,
    /// 깊이 제한 때문에 더 보지 못한 노드가 있었는지. 없었다면 더 깊게 다시 찾아도 같은 노드를 똑같이 돌아 결과가 같다
    pub(crate) depth_cut: bool,
}

impl Search {
    pub(crate) fn new(max_nodes: u32) -> Self {
        Search { nodes: 0, max_nodes, depth_cut: false }
    }
}

impl Search {
    /// 공격자 차례. 성공하면 공격자 수부터 시작하는 수순 (공격, 방어, 공격, ..., 마지막 공격)
    pub(crate) fn attack(&mut self, b: &mut Pos, att: i32, depth: u32) -> Option<Vec<usize>> {
        self.nodes += 1;
        if self.nodes > self.max_nodes {
            return None;
        }
        let def = -att;

        // 바로 이기는 수
        if let Some(p) = b.first_win(att) {
            return Some(vec![p]);
        }
        if depth == 0 {
            self.depth_cut = true;
            return None;
        }

        // 상대에게 5목 자리가 있으면 그 자리를 막아야만 함 (두 곳 이상이면 못 막음)
        let def_threats = b.win_points2(def);
        let candidates = match def_threats.len() {
            0 => b.window_empties(att, 3),
            1 => {
                let mut l = List::new();
                l.push(def_threats.get(0));
                l
            }
            _ => return None,
        };

        for p in candidates.iter() {
            b.put(p, att);
            let threats = b.new_win_points(p, att);
            // 사가 아니면 건너뜀. 금수 판정(비쌈)은 사가 되는 수에만 한다.
            if threats.is_empty() || (att == BLACK && b.forbidden_at(p)) {
                b.take(p);
                continue;
            }
            let result = if threats.len() == 1 {
                let q = threats.get(0);
                if def == BLACK && !b.legal(q, BLACK) {
                    Some(vec![]) // 막을 자리가 흑 금수
                } else {
                    b.put(q, def);
                    let r = self.attack(b, att, depth - 1).map(|rest| {
                        let mut v = vec![q];
                        v.extend(rest);
                        v
                    });
                    b.take(q);
                    r
                }
            } else {
                // 승리 칸이 둘 이상 (열린 사 / 4-4): 방어자가 금수 아닌 칸으로 하나만 막을 수 있음 → 다음 수에 승리
                match threats.iter().find(|&q| def != BLACK || b.legal(q, BLACK)) {
                    Some(q) => Some(vec![q, threats.iter().find(|&r| r != q).unwrap()]),
                    None => Some(vec![]),
                }
            };
            b.take(p);
            if let Some(rest) = result {
                let mut v = vec![p];
                v.extend(rest);
                return Some(v);
            }
        }
        None
    }
}

/// VCF 를 먼저 얕게 (shallow) 찾고, 없으면 depth 까지 다시 찾는다 (각각 노드 제한 max_nodes).
/// search.py / engine.py 의 "얕게 먼저" 와 같은 결과. 얕은 탐색이 깊이 제한에 한 번도 걸리지 않았으면
/// 깊은 탐색은 같은 노드를 똑같이 돌므로 (결과 없음) 건너뛴다
pub(crate) fn staged_vcf(b: &mut Pos, att: i32, shallow: u32, depth: u32, max_nodes: u32) -> Option<Vec<usize>> {
    let mut s = Search::new(max_nodes);
    let seq = s.attack(b, att, shallow);
    if seq.is_some() || depth <= shallow || !s.depth_cut {
        return seq;
    }
    Search::new(max_nodes).attack(b, att, depth)
}

#[cfg(test)]
pub(crate) fn staged_vcf_board(board: &Board, att: i32, shallow: u32, depth: u32, max_nodes: u32) -> Option<Vec<(usize, usize)>> {
    staged_vcf(&mut Pos::new(board), att, shallow, depth, max_nodes).map(to_xy)
}

pub(crate) fn to_xy(v: Vec<usize>) -> Vec<(usize, usize)> {
    v.into_iter().map(|i| (i % crate::SIZE, i / crate::SIZE)).collect()
}

/// attacker(1 흑 / -1 백) 차례에서 VCF 수순을 찾는다.
/// 반환: Some(수순 [(x, y), ...]) — 짝수 번째(0, 2, ..) 가 공격자 수, 홀수 번째가 방어자의 강제 응수.
///       수순이 비어 있지 않으면 첫 수가 지금 둘 수. None 이면 (depth / node 제한 안에서) VCF 없음.
pub fn find_vcf(board: &Board, attacker: i32, max_depth: u32, max_nodes: u32) -> Option<Vec<(usize, usize)>> {
    let mut b = Pos::new(board);
    Search::new(max_nodes).attack(&mut b, attacker, max_depth).map(to_xy)
}

/// color 가 한 수에 이길 수 있는 칸 목록 (흑은 정확히 5목, 백은 5목 이상)
pub fn win_points(board: &Board, color: i32) -> Vec<(usize, usize)> {
    to_xy(Pos::new(board).win_points(color))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{check_win, EMPTY, WHITE};

    fn board(stones: &[(i32, i32, i32)]) -> Board {
        let mut b = Board::empty();
        for &(x, y, c) in stones {
            b.set(x, y, c);
        }
        b
    }

    /// 수순 검증: 공격자 수는 모두 합법이고 사 이상, 방어자 수는 유일한 승리 칸 차단, 마지막은 승리
    fn check_sequence(b0: &Board, att: i32, seq: &[(usize, usize)]) {
        let mut b = Pos::new(b0);
        for (i, &(x, y)) in seq.iter().enumerate() {
            let p = y * 15 + x;
            assert_eq!(b.get(p), EMPTY, "move {i} on occupied cell");
            let color = if i % 2 == 0 { att } else { -att };
            if i % 2 == 0 {
                assert!(b.legal(p, color), "attacker move {i} illegal");
            }
            b.put(p, color);
            if i == seq.len() - 1 {
                assert!(check_win(&b.to_board(), x, y).unwrap(), "last move does not win");
            } else if i % 2 == 0 {
                assert!(!b.win_points(att).is_empty(), "attacker move {i} is not a four");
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
        let mut bb = Pos::new(&b);
        bb.put(6 * 15 + 7, WHITE);
        assert!(!bb.legal(7 * 15 + 7, BLACK), "test setup: (7,7) should be forbidden for black");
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
