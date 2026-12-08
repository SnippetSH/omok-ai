//! 예전 VCF (기준 구현)
//!
//! 공격자가 매 수 사(四)를 만들어 상대가 막을 수밖에 없게 하면서 5목에 도달하는 수순을 찾는다.
//! - 공격자가 흑이면 금수 자리는 둘 수 없다 (5목은 금수보다 우선).
//! - 방어자가 막아야 할 자리가 흑 금수면 막을 수 없으므로 공격 성공.
//! - 방어자가 막은 수로 반대로 사(반격 사)가 생기면, 공격자는 그 자리를 막으면서 동시에 사를 만들어야 한다.
//! - 공격자가 사를 만들었는데 방어자에게 이미 5목 자리가 있으면 방어자가 먼저 이기므로 실패.

use super::*;
use crate::{Board, BLACK, CELLS, DIRS, EMPTY, SIZE};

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
    /// 깊이 제한 때문에 더 보지 못한 노드가 있었는지 (새 구현 vcf::Search 와 같은 뜻)
    pub(crate) depth_cut: bool,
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
            self.depth_cut = true;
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
    let mut s = Search { nodes: 0, max_nodes, depth_cut: false };
    s.attack(&mut b, attacker, max_depth)
        .map(|v| v.into_iter().map(|(x, y)| (x as usize, y as usize)).collect())
}

/// color 가 한 수에 이길 수 있는 칸 목록 (흑은 정확히 5목, 백은 5목 이상)
pub fn win_points(board: &Board, color: i32) -> Vec<(usize, usize)> {
    let mut b = board.clone();
    all_win_points(&mut b, color).into_iter().map(|(x, y)| (x as usize, y as usize)).collect()
}

