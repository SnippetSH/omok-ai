//! VCT (Victory by Continuous Threats) 탐색.
//!
//! 공격자가 매 수 위협(사 또는 삼급 위협)을 두어 상대가 막느라 다른 수를 둘 수 없게 하면서 이기는 수순을 찾는다.
//! VCF 는 사(四)만 쓰므로 방어자의 응수가 하나뿐이지만, VCT 는 삼처럼 "다음 수에 VCF 가 생기는" 수도 쓴다.
//!
//! 위협의 정의 (모양이 아니라 결과로 본다)
//! - 사: 공격자에게 5목 자리가 생김 → 방어자는 그 자리를 막아야 한다 (응수 하나)
//! - 삼급 위협: 공격자가 한 번 더 두면 VCF 가 있음 → 방어자는 그 VCF 를 깨야 한다 (응수 여러 개)
//!
//! 방어자의 응수 후보 (삼급 위협에 대해)
//! - 어떤 방어든 공격자의 VCF 수순 하나 S 를 깨야 한다. 그래서 판의 모든 빈칸에 대해 "방어자가 거기 두면
//!   S 가 그대로 통하는가" 를 S 를 다시 두어 보는 것으로 판정하고, 깨지는 칸만 응수로 본다.
//!   (S 의 칸 차지, 방어자의 반격 사, 방어 돌이 S 진행 중 강제 차단과 이어져 사가 되는 경우가 모두 잡힌다)
//! - 방어자에게 VCF 가 있으면 위협은 실패 (방어자가 먼저 이김)
//! 제한의 처리 (모두 "놓치는 쪽" 으로만 틀린다 — 제한 때문에 거짓 승리가 나오지 않는다)
//! - 응수 뒤 공격자의 승리를 제한 (깊이 / 노드 / 내부 VCF 깊이) 안에서 못 찾으면 "막힘" 으로 본다
//! - 방어자의 VCF 는 깊이 DEF_VCF_DEPTH (끝까지) 로 찾고, 깊이나 노드 제한에 걸려 "없음" 을 확인하지 못하면
//!   (모름) 방어자에게 VCF 가 있는 것으로 보고 위협을 실패로 친다
//! 남은 오류 가능성은 구현 실수뿐이라, 루트에서 실제로 둘 수는 verify_vct_move 로 한 번 더 확인할 수 있다
//!
//! 깊이: 공격자의 자유 위협 수 (상대 사를 막는 강제 수는 세지 않음). 깊이 0 = VCF 만.
//! 노드 제한: VCT 노드와 그 안에서 부른 VCF 의 노드를 합해서 센다. 깊이는 0 부터 하나씩 늘려 찾는다 (반복 심화).
//!
//! 판은 증분식 (`pos::Pos`). 후보 순서와 노드 수 세기는 예전 구현과 같아서 같은 판에서 같은 수순을 낸다.

use std::collections::HashMap;

use super::vcf::{to_xy, Search as VcfSearch};
use crate::pos::{ci, CellSet, Pos};
use crate::{line, Board, BLACK, CELLS, EMPTY};

type Line = Vec<usize>;

/// 방어자 VCF 검사 깊이 (공격 수 개수). 20 = 사실상 끝까지 (판 안에서 이보다 긴 VCF 는 드묾).
/// 이 깊이나 노드 제한에 걸리면 "모름" 이고, 모름은 공격 실패로 본다 (Vct::def_may_vcf)
pub(crate) const DEF_VCF_DEPTH: u32 = 20;

struct Vct {
    nodes: u32,
    max_nodes: u32,
    vcf_depth: u32,
    /// (판 해시, 공격자) → 그 판에서 이 깊이까지는 VCT 가 없음이 확인된 깊이
    failed: HashMap<(u64, i32), u32>,
}

impl Vct {
    fn out(&self) -> bool {
        self.nodes > self.max_nodes
    }

    /// att 차례라고 보고 VCF 를 찾는다 (노드는 전체 제한에서 깎음)
    fn vcf(&mut self, b: &mut Pos, att: i32) -> Option<Line> {
        if self.out() {
            return None;
        }
        let mut s = VcfSearch::new(self.max_nodes - self.nodes);
        let r = s.attack(b, att, self.vcf_depth);
        self.nodes += s.nodes;
        r
    }

    /// 방어자 def 의 VCF 가 "확실히 없음" 이 아니면 true (찾았거나, 깊이 / 노드 제한에 걸려 모름).
    /// 모름을 없음으로 치면 제한보다 긴 방어자 VCF 를 놓쳐 거짓 승리가 되므로, 모름은 위협 실패 쪽으로 본다.
    /// 깊이는 공격자 쪽 VCF 깊이와 따로 DEF_VCF_DEPTH (끝까지) 를 쓴다
    fn def_may_vcf(&mut self, b: &mut Pos, def: i32) -> bool {
        if self.out() {
            return true;
        }
        let mut s = VcfSearch::new(self.max_nodes - self.nodes);
        let r = s.attack(b, def, DEF_VCF_DEPTH);
        self.nodes += s.nodes;
        r.is_some() || s.depth_cut || s.nodes > s.max_nodes
    }

    /// 공격 후보: 상대 돌 없는 5칸 구간에 공격자 돌이 2개 이상인 곳의 빈칸 (두면 삼 / 사 모양이 됨).
    /// 구간마다 (돌 수)² 를 더한 점수가 높은 순 — 여러 줄이 겹치는 칸, 사를 만드는 칸이 먼저
    fn threat_candidates(b: &Pos, att: i32) -> Vec<usize> {
        let mut score = [0u32; CELLS];
        let k = ci(att);
        for own in 2..=4u32 {
            for w in b.windows(k, own as usize) {
                for &c in b.window_cells(w) {
                    if b.get(c as usize) == EMPTY {
                        score[c as usize] += own * own;
                    }
                }
            }
        }
        let mut cells: Vec<usize> = (0..CELLS).filter(|&i| score[i] > 0).collect();
        cells.sort_by_key(|&i| (std::cmp::Reverse(score[i]), i));
        cells
    }

    /// 공격자 차례. 성공하면 공격자 수부터 시작하는 수순 하나 (방어자 응수는 첫 번째 후보 기준)
    fn att_turn(&mut self, b: &mut Pos, att: i32, depth: u32) -> Option<Line> {
        self.nodes += 1;
        if self.out() {
            return None;
        }
        let def = -att;
        if let Some(p) = b.first_win(att) {
            return Some(vec![p]);
        }
        let def_wins = b.win_points(def);
        if def_wins.len() >= 2 {
            return None;
        }
        let key = (b.hash, att);
        if self.failed.get(&key).is_some_and(|&d| d >= depth) {
            return None;
        }
        let forced = def_wins.len() == 1;
        let cands = if forced {
            def_wins // 상대 사를 막는 수만 가능. 막는 수가 위협이어야 계속된다
        } else {
            if let Some(seq) = self.vcf(b, att) {
                return Some(seq);
            }
            if depth == 0 {
                return None;
            }
            Self::threat_candidates(b, att)
        };
        let next = if forced { depth } else { depth - 1 };
        for p in cands {
            if !b.legal(p, att) {
                continue;
            }
            b.put(p, att);
            let r = if !b.new_win_points(p, att).is_empty() {
                self.def_turn(b, att, next, None) // 사
            } else if let Some(s) = self.vcf(b, att) {
                self.def_turn(b, att, next, Some(s)) // 삼급 위협
            } else {
                None // 위협이 아님
            };
            b.take(p);
            if let Some(rest) = r {
                let mut v = vec![p];
                v.extend(rest);
                return Some(v);
            }
            if self.out() {
                return None;
            }
        }
        let e = self.failed.entry(key).or_insert(depth);
        *e = (*e).max(depth);
        None
    }

    /// 방어자 차례 (공격자가 방금 위협을 둠). 공격자가 모든 응수에 이기면 Some(첫 응수부터의 수순).
    /// threat: 삼급 위협일 때 공격자의 VCF 수순 (사면 None)
    fn def_turn(&mut self, b: &mut Pos, att: i32, depth: u32, threat: Option<Line>) -> Option<Line> {
        self.nodes += 1;
        if self.out() {
            return None;
        }
        let def = -att;
        if b.first_win(def).is_some() {
            return None; // 방어자가 바로 5목
        }
        let att_wins = b.win_points(att);
        if !att_wins.is_empty() {
            let Some(q) = att_wins.iter().copied().find(|&q| def != BLACK || b.legal(q, BLACK)) else {
                return Some(vec![]); // 막을 자리가 모두 흑 금수
            };
            if att_wins.len() >= 2 {
                let w = att_wins.iter().copied().find(|&p| p != q).unwrap();
                return Some(vec![q, w]); // 하나만 막을 수 있음
            }
            b.put(q, def);
            let r = self.att_turn(b, att, depth);
            b.take(q);
            return r.map(|rest| {
                let mut v = vec![q];
                v.extend(rest);
                v
            });
        }
        let s = threat?;
        if self.def_may_vcf(b, def) {
            return None; // 방어자가 먼저 VCF 로 이김 (또는 제한 안에서 없다고 확인 못 함)
        }
        // 응수 후보: 방어자가 둘 수 있는 모든 칸 중, 두고 나면 공격자 VCF 수순 s 가 더 이상 통하지 않는 칸.
        // (s 를 다시 두어 보는 것만으로 판정 — 수순의 칸 차지, 방어자의 사(반격), 수순 중 강제 차단이 사가 되는 경우 모두 잡힘)
        // s 가 그대로 통하는 칸은 공격자가 s 로 이기므로 볼 필요가 없다. s 의 칸부터 본다
        let mut order: Vec<usize> = s.iter().copied().filter(|&p| b.get(p) == EMPTY).collect();
        let mut seen = CellSet::default();
        for &p in &order {
            seen.insert(p);
        }
        for i in 0..CELLS {
            if !seen.contains(i) && b.get(i) == EMPTY {
                order.push(i);
            }
        }
        // line_holds 를 빈칸마다 다 해 보는 대신: s 를 방어 돌 없이 한 번 다시 두면서 "방어 돌이 놓이면 결과가 바뀔 수 있는 칸"
        // (deps) 을 모은다. deps 밖의 칸은 결과가 방어 돌 없을 때 (base) 와 같고, 방어자의 사가 생기는 칸만 예외다 (line_deps 참고)
        let mut deps = CellSet::default();
        let base = line_deps(b, att, &s, &mut deps);
        let fours = b.three_window_empties(def); // 방어자가 두면 사가 될 수 있는 칸
        let mut cands = Vec::new();
        let mut mark = CellSet::default();
        for p in order {
            if mark.contains(p) {
                continue;
            }
            mark.insert(p);
            self.nodes += 1;
            let holds = if deps.contains(p) {
                line_holds(b, att, p, &s)
            } else if fours.contains(p) && b.makes_four(p, def) {
                false
            } else {
                base
            };
            debug_assert_eq!(holds, line_holds(b, att, p, &s), "line_deps 가 놓친 칸 {p}");
            if !holds {
                cands.push(p);
            }
        }
        let mut line: Option<Line> = None;
        for p in cands {
            if !b.legal(p, def) {
                continue;
            }
            b.put(p, def);
            let r = self.att_turn(b, att, depth);
            b.take(p);
            let rest = r?; // 이 응수로 막힘
            if line.is_none() {
                let mut v = vec![p];
                v.extend(rest);
                line = Some(v);
            }
        }
        Some(line.unwrap_or_default()) // 둘 수 있는 응수가 없으면 공격 성공
    }
}

/// 방어자가 d 에 둔 뒤에도 공격자의 VCF 수순 s 가 그대로 통하는지 (탐색 없이 수순을 다시 두어 본다).
/// 공격자 수가 막히거나 금수가 되거나 사가 아니게 되면, 또는 방어자의 사가 생겨 수순과 다르게 흘러가면 false
fn line_holds(b: &mut Pos, att: i32, d: usize, s: &[usize]) -> bool {
    let def = -att;
    let mut placed = vec![d];
    b.put(d, def);
    let ok = (|| {
        if !b.new_win_points(d, def).is_empty() {
            return false; // 방어자의 사: 공격자가 먼저 막아야 함
        }
        let mut i = 0;
        while i < s.len() {
            let p = s[i];
            if b.get(p) != EMPTY || !b.legal(p, att) {
                return false;
            }
            if b.wins_at(p, att) {
                return true;
            }
            b.put(p, att);
            placed.push(p);
            let wp = b.new_win_points(p, att);
            if wp.is_empty() {
                return false; // 더 이상 사가 아님
            }
            if wp.len() >= 2 {
                return true; // 하나만 막을 수 있음
            }
            let q = wp.get(0);
            if def == BLACK && !b.legal(q, BLACK) {
                return true; // 막을 자리가 흑 금수
            }
            if s.get(i + 1) != Some(&q) {
                return false; // 수순과 다른 응수 → 이 수순으로는 판단 불가
            }
            b.put(q, def);
            placed.push(q);
            let dw = b.new_win_points(q, def);
            // 방어자의 막는 수가 사가 되면, 다음 공격 수가 정확히 그 자리를 막아야 수순대로 흘러간다
            if !dw.is_empty() && (dw.len() >= 2 || s.get(i + 2) != Some(&dw.get(0))) {
                return false;
            }
            i += 2;
        }
        false
    })();
    for &p in placed.iter().rev() {
        b.take(p);
    }
    ok
}

/// line_holds 를 방어 돌 없이 (d 없이) 해 본 결과를 돌려주고, d 가 결과를 바꿀 수 있는 칸을 deps 에 모은다.
///
/// d 는 방어자 돌이다. 수순을 다시 두는 동안 각 판정이 d 에 따라 달라질 수 있는 칸만 모은다 (그 단계의 판 기준).
/// - 공격 수 p 의 칸 차지: p
/// - 공격자 (흑) 의 금수 판정: 백 돌은 흑 연속 길이를 바꾸지 않고 ±4 안의 빈칸 여부만 바꾼다 → p 의 네 줄 ±4
/// - 공격자의 5목 자리 (wins_at / new_win_points): 상대 색 돌은 승리 칸을 없애기만 한다 → 지금 승리 칸과 그 승리 구간의 칸
/// - 방어자 (흑) 의 막는 자리 금수 판정: q 의 네 줄 ±9
/// - 막는 수 q 뒤 방어자의 사 (new_win_points(q, 방어자)): 같은 색이라 늘 수도 줄 수도 있다
///   → 지금 승리 칸과 그 구간 (흑이면 구간 앞뒤 칸까지, 장목이 되어 없어질 수 있음) + q 주변에 빈칸이 있는 방어자 3개 구간의 빈칸
/// d 자체가 방어자의 사가 되는 경우 (line_holds 의 첫 검사) 는 부르는 쪽이 따로 본다.
/// 그 판에서 방어자에게 5목 자리가 없어야 한다 (def_turn 이 먼저 확인)
fn line_deps(b: &mut Pos, att: i32, s: &[usize], deps: &mut CellSet) -> bool {
    let def = -att;
    let mut placed = Vec::new();
    let ok = (|| {
        let mut i = 0;
        while i < s.len() {
            let p = s[i];
            deps.insert(p);
            if b.get(p) != EMPTY {
                return false;
            }
            if att == BLACK {
                b.add_lines(deps, p, 4);
                if !b.legal(p, att) {
                    return false;
                }
            }
            if b.wins_at(p, att) {
                b.add_win_windows(deps, p, att, false);
                return true;
            }
            b.put(p, att);
            placed.push(p);
            let wp = b.new_win_points(p, att);
            for q in wp.iter() {
                b.add_win_windows(deps, q, att, false);
            }
            if wp.is_empty() {
                return false;
            }
            if wp.len() >= 2 {
                return true;
            }
            let q = wp.get(0);
            if def == BLACK {
                b.add_lines(deps, q, line::R);
                if !b.legal(q, BLACK) {
                    return true;
                }
            }
            if s.get(i + 1) != Some(&q) {
                return false;
            }
            b.put(q, def);
            placed.push(q);
            let dw = b.new_win_points(q, def);
            for r in dw.iter() {
                b.add_win_windows(deps, r, def, def == BLACK);
            }
            b.add_three_windows_near(deps, q, def);
            if !dw.is_empty() && (dw.len() >= 2 || s.get(i + 2) != Some(&dw.get(0))) {
                return false;
            }
            i += 2;
        }
        false
    })();
    for &p in placed.iter().rev() {
        b.take(p);
    }
    ok
}

/// attacker(1 흑 / -1 백) 차례에서 VCT 수순을 찾는다.
/// max_depth: 공격자의 자유 위협 수 상한 (0 = VCF 만), max_nodes: VCT + 내부 VCF 노드 합 상한,
/// vcf_depth: 내부 VCF 의 깊이 (공격 수 개수).
/// 반환: Some(수순) — 짝수 번째가 공격자 수, 홀수 번째가 방어자 응수 (여러 응수 중 하나). 첫 수가 지금 둘 수.
/// 없거나 제한 안에서 못 찾으면 None.
pub fn find_vct(board: &Board, attacker: i32, max_depth: u32, max_nodes: u32, vcf_depth: u32) -> Option<Vec<(usize, usize)>> {
    find_vct_pos(&mut Pos::new(board), attacker, max_depth, max_nodes, vcf_depth).map(to_xy)
}

/// find_vct 와 같지만 탐색용 판 (Pos) 을 그대로 받고 칸 번호로 돌려준다 (판은 원래대로 돌려놓음)
pub(crate) fn find_vct_pos(b: &mut Pos, attacker: i32, max_depth: u32, max_nodes: u32, vcf_depth: u32) -> Option<Vec<usize>> {
    let mut s = Vct { nodes: 0, max_nodes, vcf_depth, failed: HashMap::new() };
    // 반복 심화: 깊이 우선이라 큰 깊이로 바로 찾으면 깊은 갈래에서 노드를 다 써서 얕은 승리를 놓친다.
    // 깊이 0 (VCF) 부터 하나씩 늘리며 같은 노드 제한을 나눠 쓴다 (실패한 판은 해시로 기억되어 다음 깊이에서 재사용)
    for depth in 0..=max_depth {
        if let Some(v) = s.att_turn(b, attacker, depth) {
            return Some(v);
        }
        if s.out() {
            break;
        }
    }
    None
}

/// 루트 안전장치: attacker 가 (x, y) 에 두면 이기는지 VCT 탐색과 다른 방식으로 한 번 더 확인한다.
///
/// 둔 수가 사면 방어자의 강제 응수를 두고 공격자의 다음 수 (find_vct 로 다시 찾음) 로 넘어가 같은 확인을 이어 간다.
/// 둔 수가 삼급 위협이면 응수 후보를 줄이지 않고 방어자가 둘 수 있는 모든 칸에 두어 보고, 그 뒤마다 공격자에게
/// 다시 VCT (max_depth, 응수마다 노드 max_nodes) 가 있어야 통과한다. 위협이 아니거나 하나라도 막히면 false.
/// VCT 탐색의 방어 응수 추리기 (line_holds / line_deps) 를 거치지 않으므로, 그 부분의 구현 실수를 잡는다
pub fn verify_vct_move(board: &Board, attacker: i32, x: usize, y: usize, max_depth: u32, max_nodes: u32, vcf_depth: u32) -> bool {
    let mut b = Pos::new(board);
    let (att, def) = (attacker, -attacker);
    let mut p = y * crate::SIZE + x;
    for _ in 0..CELLS {
        if b.get(p) != EMPTY || !b.legal(p, att) {
            return false;
        }
        if b.wins_at(p, att) {
            return true;
        }
        b.put(p, att);
        if b.first_win(def).is_some() {
            return false; // 방어자가 먼저 5목
        }
        let wins = b.win_points(att);
        if !wins.is_empty() {
            // 사: 방어자는 5목 자리를 막아야 한다
            let blocks: Vec<usize> = wins.iter().copied().filter(|&q| def != BLACK || b.legal(q, BLACK)).collect();
            if blocks.is_empty() || wins.len() >= 2 {
                return true; // 막을 수 없음 (흑 금수뿐이거나 5목 자리가 둘 이상)
            }
            b.put(blocks[0], def);
            match find_vct_pos(&mut b, att, max_depth, max_nodes, vcf_depth) {
                Some(seq) => {
                    p = seq[0];
                    continue;
                }
                None => return false,
            }
        }
        // 삼급 위협이어야 한다: 공격자가 한 번 더 두면 VCF
        let mut s = VcfSearch::new(max_nodes);
        if s.attack(&mut b, att, vcf_depth).is_none() {
            return false;
        }
        for d in 0..CELLS {
            if b.get(d) != EMPTY || !b.legal(d, def) {
                continue;
            }
            if b.wins_at(d, def) {
                return false;
            }
            b.put(d, def);
            let ok = find_vct_pos(&mut b, att, max_depth, max_nodes, vcf_depth).is_some();
            b.take(d);
            if !ok {
                return false;
            }
        }
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{find_vcf, win_points, WHITE};

    fn board(stones: &[(i32, i32, i32)]) -> Board {
        let mut b = Board::empty();
        for &(x, y, c) in stones {
            b.set(x, y, c);
        }
        b
    }

    #[test]
    fn white_double_three() {
        // 백: 가로 (6,7)(7,7), 세로 (8,5)(8,6) → (8,7) 에 두면 열린 삼 두 개 (백은 3-3 금수 없음). VCF 는 없음
        let b = board(&[(6, 7, WHITE), (7, 7, WHITE), (8, 5, WHITE), (8, 6, WHITE)]);
        assert_eq!(find_vcf(&b, WHITE, 20, 200_000), None);
        let seq = find_vct(&b, WHITE, 2, 200_000, 12).expect("vct");
        let mut bb = b.clone();
        bb.set(seq[0].0 as i32, seq[0].1 as i32, WHITE);
        // 첫 수 뒤 백은 (위협) VCF 를 가진다
        assert!(find_vcf(&bb, WHITE, 20, 200_000).is_some());
        assert_eq!(find_vct(&b, WHITE, 0, 200_000, 12), None, "깊이 0 은 VCF 만");
    }

    #[test]
    fn black_double_three_is_forbidden() {
        // 같은 모양을 흑으로: (8,7) 은 3-3 금수라 그 수로는 못 이김. 탐색 결과가 있다면 첫 수가 (8,7) 이 아니어야 함
        let b = board(&[(6, 7, BLACK), (7, 7, BLACK), (8, 5, BLACK), (8, 6, BLACK)]);
        if let Some(seq) = find_vct(&b, BLACK, 2, 200_000, 12) {
            assert_ne!(seq[0], (8, 7));
        }
    }

    #[test]
    fn single_open_three_is_not_vct() {
        // 열린 삼 하나만으로는 이미 VCF (열린 사) → VCT 도 찾아야 함. 막힌 둘 하나는 VCT 아님
        let b = board(&[(5, 7, WHITE), (6, 7, WHITE), (7, 7, WHITE)]);
        assert!(find_vct(&b, WHITE, 2, 100_000, 12).is_some());
        let b = board(&[(4, 7, BLACK), (5, 7, WHITE), (6, 7, WHITE)]);
        assert_eq!(find_vct(&b, WHITE, 3, 100_000, 12), None);
    }

    #[test]
    fn defender_counter_vcf_refutes() {
        // 백이 3-3 을 만들 수 있지만 흑에게 이미 VCF (열린 삼) 가 있으면 백의 삼급 위협은 통하지 않는다
        let b = board(&[(6, 7, WHITE), (7, 7, WHITE), (8, 5, WHITE), (8, 6, WHITE),
                        (2, 12, BLACK), (3, 12, BLACK), (4, 12, BLACK)]);
        if let Some(seq) = find_vct(&b, WHITE, 2, 200_000, 12) {
            // 찾았다면 백의 사로 시작해야 함 (흑 VCF 를 무시할 수 있는 수)
            let mut bb = b.clone();
            bb.set(seq[0].0 as i32, seq[0].1 as i32, WHITE);
            assert!(!win_points(&bb, WHITE).is_empty(), "first move must be a four: {seq:?}");
        }
    }

    #[test]
    fn defender_block_that_becomes_four_refutes() {
        // 실제 대국 국면 (백 차례). 예전 탐색은 백 (9,9) 사 → (8,7) 삼급 위협으로 이긴다고 봤지만
        // 흑 (7,5) 등이 막는다 (그 뒤 흑의 강제 차단 (7,6) 이 세로 사가 되어 백 VCF 가 깨짐)
        let b = board(&[(7, 7, BLACK), (8, 9, BLACK), (5, 10, BLACK), (7, 9, BLACK), (10, 8, BLACK), (9, 5, BLACK),
                        (8, 8, WHITE), (6, 9, WHITE), (9, 8, WHITE), (9, 7, WHITE), (9, 6, WHITE)]);
        let mut bb = b.clone();
        bb.set(9, 9, WHITE);
        bb.set(9, 10, BLACK);
        if let Some(seq) = find_vct(&bb, WHITE, 4, 100_000, 12) {
            assert_ne!(seq[0], (8, 7), "{seq:?}");
        }
    }

    #[test]
    fn verify_vct_move_basics() {
        let b = board(&[(6, 7, WHITE), (7, 7, WHITE), (8, 5, WHITE), (8, 6, WHITE)]);
        let seq = find_vct(&b, WHITE, 2, 200_000, 12).expect("vct");
        assert!(verify_vct_move(&b, WHITE, seq[0].0, seq[0].1, 2, 200_000, 12), "찾은 첫 수는 검증을 통과해야 함: {seq:?}");
        assert!(!verify_vct_move(&b, WHITE, 0, 0, 2, 200_000, 12), "위협이 아닌 수");
        assert!(!verify_vct_move(&b, WHITE, 7, 7, 2, 200_000, 12), "이미 돌이 있는 칸");
        // 흑 3-3 금수 자리는 검증도 거절
        let b = board(&[(6, 7, BLACK), (7, 7, BLACK), (8, 5, BLACK), (8, 6, BLACK)]);
        assert!(!verify_vct_move(&b, BLACK, 8, 7, 2, 200_000, 12));
    }

    #[test]
    fn unknown_defender_vcf_is_not_a_win() {
        // 방어자 VCF 를 "없다" 고 확인할 노드가 없으면 삼급 위협은 통하지 않는다 (예전에는 통한다고 봤다).
        // 노드를 아주 적게 주면 사로만 이기는 수순 (VCF) 외에는 찾지 못해야 한다
        let b = board(&[(6, 7, WHITE), (7, 7, WHITE), (8, 5, WHITE), (8, 6, WHITE)]);
        for n in [5, 10, 20, 40] {
            if let Some(seq) = find_vct(&b, WHITE, 2, n, 12) {
                assert!(verify_vct_move(&b, WHITE, seq[0].0, seq[0].1, 2, 200_000, 12), "노드 {n}: {seq:?}");
            }
        }
    }

    #[test]
    fn found_vct_first_moves_pass_verification() {
        // 무작위로 모인 판에서 찾은 VCT 첫 수가 모두 (응수를 줄이지 않는) 검증을 통과해야 한다
        let mut checked = 0;
        for (i, b) in crate::equiv_tests::sample_boards(0x5EED, 120).iter().enumerate() {
            for c in [BLACK, WHITE] {
                if find_vcf(b, c, 20, 200_000).is_some() {
                    continue;
                }
                if let Some(seq) = find_vct(b, c, 3, 30_000, 12) {
                    checked += 1;
                    assert!(verify_vct_move(b, c, seq[0].0, seq[0].1, 3, 100_000, 12), "board {i} color {c}: {seq:?}");
                }
            }
        }
        assert!(checked > 0, "검증할 VCT 가 하나도 없음");
    }

    #[test]
    fn node_limit_and_edges() {
        let b = board(&[(0, 0, WHITE), (14, 14, WHITE), (0, 14, BLACK), (14, 0, BLACK)]);
        assert_eq!(find_vct(&b, WHITE, 4, 100_000, 12), None);
        let b = board(&[(6, 7, WHITE), (7, 7, WHITE), (8, 5, WHITE), (8, 6, WHITE)]);
        assert_eq!(find_vct(&b, WHITE, 2, 1, 12), None, "노드 1 개로는 못 찾음");
    }
}
