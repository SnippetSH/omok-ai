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
//! 남은 근사
//! - 응수 뒤 공격자의 승리를 제한 (깊이 / 노드 / 내부 VCF 깊이) 안에서 못 찾으면 "막힘" 으로 본다 (놓치는 쪽)
//! - 방어자의 VCF 를 제한 안에서 못 찾으면 위협이 통한다고 본다 (거짓 승리 쪽 — 긴 방어자 VCF 가 있을 때만)
//!
//! 깊이: 공격자의 자유 위협 수 (상대 사를 막는 강제 수는 세지 않음). 깊이 0 = VCF 만.
//! 노드 제한: VCT 노드와 그 안에서 부른 VCF 의 노드를 합해서 센다. 깊이는 0 부터 하나씩 늘려 찾는다 (반복 심화).

use std::collections::HashMap;

use super::vcf::{all_win_points, legal, new_win_points, wins_at, Search as VcfSearch};
use super::*;

type Line = Vec<(i32, i32)>;

struct Vct {
    nodes: u32,
    max_nodes: u32,
    vcf_depth: u32,
    zobrist: Vec<u64>, // [cell * 2 + (흑 0 / 백 1)]
    hash: u64,
    /// (판 해시, 공격자) → 그 판에서 이 깊이까지는 VCT 가 없음이 확인된 깊이
    failed: HashMap<(u64, i32), u32>,
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl Vct {
    fn new(b: &Board, max_nodes: u32, vcf_depth: u32) -> Self {
        let mut seed = 0x0123_4567_89AB_CDEF;
        let zobrist: Vec<u64> = (0..CELLS * 2).map(|_| splitmix64(&mut seed)).collect();
        let mut s = Vct { nodes: 0, max_nodes, vcf_depth, zobrist, hash: 0, failed: HashMap::new() };
        for (i, &c) in b.as_slice().iter().enumerate() {
            if c != EMPTY {
                s.hash ^= s.z(i, c);
            }
        }
        s
    }

    fn z(&self, cell: usize, color: i32) -> u64 {
        self.zobrist[cell * 2 + usize::from(color != BLACK)]
    }

    fn out(&self) -> bool {
        self.nodes > self.max_nodes
    }

    fn put(&mut self, b: &mut Board, x: i32, y: i32, color: i32) {
        b.set(x, y, color);
        self.hash ^= self.z(y as usize * SIZE + x as usize, color);
    }

    fn take(&mut self, b: &mut Board, x: i32, y: i32, color: i32) {
        b.set(x, y, EMPTY);
        self.hash ^= self.z(y as usize * SIZE + x as usize, color);
    }

    /// att 차례라고 보고 VCF 를 찾는다 (노드는 전체 제한에서 깎음)
    fn vcf(&mut self, b: &mut Board, att: i32) -> Option<Line> {
        if self.out() {
            return None;
        }
        let mut s = VcfSearch { nodes: 0, max_nodes: self.max_nodes - self.nodes };
        let r = s.attack(b, att, self.vcf_depth);
        self.nodes += s.nodes;
        r
    }

    /// 공격 후보: 상대 돌 없는 5칸 구간에 공격자 돌이 2개 이상인 곳의 빈칸 (두면 삼 / 사 모양이 됨).
    /// 구간마다 (돌 수)² 를 더한 점수가 높은 순 — 여러 줄이 겹치는 칸, 사를 만드는 칸이 먼저
    fn threat_candidates(b: &Board, att: i32) -> Vec<(i32, i32)> {
        let mut score = [0u32; CELLS];
        let n = SIZE as i32;
        for &(dx, dy) in &DIRS {
            for y in 0..n {
                for x in 0..n {
                    let (ex, ey) = (x + dx * 4, y + dy * 4);
                    if !(0..n).contains(&ex) || !(0..n).contains(&ey) {
                        continue;
                    }
                    let mut own = 0;
                    let mut blocked = false;
                    for k in 0..5 {
                        match b.get(x + dx * k, y + dy * k) {
                            Some(c) if c == att => own += 1,
                            Some(EMPTY) => {}
                            _ => blocked = true,
                        }
                    }
                    if blocked || own < 2 {
                        continue;
                    }
                    for k in 0..5 {
                        let (px, py) = (x + dx * k, y + dy * k);
                        if b.get(px, py) == Some(EMPTY) {
                            score[py as usize * SIZE + px as usize] += own * own;
                        }
                    }
                }
            }
        }
        let mut cells: Vec<usize> = (0..CELLS).filter(|&i| score[i] > 0).collect();
        cells.sort_by_key(|&i| (std::cmp::Reverse(score[i]), i));
        cells.into_iter().map(|i| ((i % SIZE) as i32, (i / SIZE) as i32)).collect()
    }

    /// 공격자 차례. 성공하면 공격자 수부터 시작하는 수순 하나 (방어자 응수는 첫 번째 후보 기준)
    fn att_turn(&mut self, b: &mut Board, att: i32, depth: u32) -> Option<Line> {
        self.nodes += 1;
        if self.out() {
            return None;
        }
        let def = -att;
        if let Some(&p) = all_win_points(b, att).first() {
            return Some(vec![p]);
        }
        let def_wins = all_win_points(b, def);
        if def_wins.len() >= 2 {
            return None;
        }
        let key = (self.hash, att);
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
        for (x, y) in cands {
            if !legal(b, x, y, att) {
                continue;
            }
            self.put(b, x, y, att);
            let r = if !new_win_points(b, x, y, att).is_empty() {
                self.def_turn(b, att, next, None) // 사
            } else if let Some(s) = self.vcf(b, att) {
                self.def_turn(b, att, next, Some(s)) // 삼급 위협
            } else {
                None // 위협이 아님
            };
            self.take(b, x, y, att);
            if let Some(rest) = r {
                let mut v = vec![(x, y)];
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
    fn def_turn(&mut self, b: &mut Board, att: i32, depth: u32, threat: Option<Line>) -> Option<Line> {
        self.nodes += 1;
        if self.out() {
            return None;
        }
        let def = -att;
        if !all_win_points(b, def).is_empty() {
            return None; // 방어자가 바로 5목
        }
        let att_wins = all_win_points(b, att);
        if !att_wins.is_empty() {
            let blockable: Vec<_> = att_wins.iter().copied().filter(|&(x, y)| def != BLACK || legal(b, x, y, BLACK)).collect();
            let Some(&q) = blockable.first() else {
                return Some(vec![]); // 막을 자리가 모두 흑 금수
            };
            if att_wins.len() >= 2 {
                let w = att_wins.iter().copied().find(|&p| p != q).unwrap();
                return Some(vec![q, w]); // 하나만 막을 수 있음
            }
            self.put(b, q.0, q.1, def);
            let r = self.att_turn(b, att, depth);
            self.take(b, q.0, q.1, def);
            return r.map(|rest| {
                let mut v = vec![q];
                v.extend(rest);
                v
            });
        }
        let s = threat?;
        if self.vcf(b, def).is_some() {
            return None; // 방어자가 먼저 VCF 로 이김
        }
        // 응수 후보: 방어자가 둘 수 있는 모든 칸 중, 두고 나면 공격자 VCF 수순 s 가 더 이상 통하지 않는 칸.
        // (s 를 다시 두어 보는 것만으로 판정 — 수순의 칸 차지, 방어자의 사(반격), 수순 중 강제 차단이 사가 되는 경우 모두 잡힘)
        // s 가 그대로 통하는 칸은 공격자가 s 로 이기므로 볼 필요가 없다. s 의 칸부터 본다
        let mut order: Vec<(i32, i32)> = s.iter().copied().filter(|&(x, y)| b.get(x, y) == Some(EMPTY)).collect();
        let mut seen = [false; CELLS];
        for &(x, y) in &order {
            seen[y as usize * SIZE + x as usize] = true;
        }
        for i in 0..CELLS {
            if !seen[i] && b.as_slice()[i] == EMPTY {
                order.push(((i % SIZE) as i32, (i / SIZE) as i32));
            }
        }
        let mut cands = Vec::new();
        let mut mark = [false; CELLS];
        for (x, y) in order {
            let i = y as usize * SIZE + x as usize;
            if mark[i] {
                continue;
            }
            mark[i] = true;
            self.nodes += 1;
            if !line_holds(b, att, (x, y), &s) {
                cands.push((x, y));
            }
        }
        let mut line: Option<Line> = None;
        for (x, y) in cands {
            if !legal(b, x, y, def) {
                continue;
            }
            self.put(b, x, y, def);
            let r = self.att_turn(b, att, depth);
            self.take(b, x, y, def);
            let rest = r?; // 이 응수로 막힘
            if line.is_none() {
                let mut v = vec![(x, y)];
                v.extend(rest);
                line = Some(v);
            }
        }
        Some(line.unwrap_or_default()) // 둘 수 있는 응수가 없으면 공격 성공
    }
}

/// 방어자가 d 에 둔 뒤에도 공격자의 VCF 수순 s 가 그대로 통하는지 (탐색 없이 수순을 다시 두어 본다).
/// 공격자 수가 막히거나 금수가 되거나 사가 아니게 되면, 또는 방어자의 사가 생겨 수순과 다르게 흘러가면 false
fn line_holds(b: &mut Board, att: i32, d: (i32, i32), s: &[(i32, i32)]) -> bool {
    let def = -att;
    let mut placed = vec![d];
    b.set(d.0, d.1, def);
    let ok = (|| {
        if !new_win_points(b, d.0, d.1, def).is_empty() {
            return false; // 방어자의 사: 공격자가 먼저 막아야 함
        }
        let mut i = 0;
        while i < s.len() {
            let (x, y) = s[i];
            if b.get(x, y) != Some(EMPTY) || !legal(b, x, y, att) {
                return false;
            }
            if wins_at(b, x, y, att) {
                return true;
            }
            b.set(x, y, att);
            placed.push((x, y));
            let wp = new_win_points(b, x, y, att);
            if wp.is_empty() {
                return false; // 더 이상 사가 아님
            }
            if wp.len() >= 2 {
                return true; // 하나만 막을 수 있음
            }
            let q = wp[0];
            if def == BLACK && !legal(b, q.0, q.1, BLACK) {
                return true; // 막을 자리가 흑 금수
            }
            if s.get(i + 1) != Some(&q) {
                return false; // 수순과 다른 응수 → 이 수순으로는 판단 불가
            }
            b.set(q.0, q.1, def);
            placed.push(q);
            let dw = new_win_points(b, q.0, q.1, def);
            // 방어자의 막는 수가 사가 되면, 다음 공격 수가 정확히 그 자리를 막아야 수순대로 흘러간다
            if !dw.is_empty() && (dw.len() >= 2 || s.get(i + 2) != Some(&dw[0])) {
                return false;
            }
            i += 2;
        }
        false
    })();
    for &(x, y) in &placed {
        b.set(x, y, EMPTY);
    }
    ok
}

/// attacker(1 흑 / -1 백) 차례에서 VCT 수순을 찾는다.
/// max_depth: 공격자의 자유 위협 수 상한 (0 = VCF 만), max_nodes: VCT + 내부 VCF 노드 합 상한,
/// vcf_depth: 내부 VCF 의 깊이 (공격 수 개수).
/// 반환: Some(수순) — 짝수 번째가 공격자 수, 홀수 번째가 방어자 응수 (여러 응수 중 하나). 첫 수가 지금 둘 수.
/// 없거나 제한 안에서 못 찾으면 None.
pub fn find_vct(board: &Board, attacker: i32, max_depth: u32, max_nodes: u32, vcf_depth: u32) -> Option<Vec<(usize, usize)>> {
    let mut b = board.clone();
    let mut s = Vct::new(&b, max_nodes, vcf_depth);
    // 반복 심화: 깊이 우선이라 큰 깊이로 바로 찾으면 깊은 갈래에서 노드를 다 써서 얕은 승리를 놓친다.
    // 깊이 0 (VCF) 부터 하나씩 늘리며 같은 노드 제한을 나눠 쓴다 (실패한 판은 해시로 기억되어 다음 깊이에서 재사용)
    for depth in 0..=max_depth {
        if let Some(v) = s.att_turn(&mut b, attacker, depth) {
            return Some(v.into_iter().map(|(x, y)| (x as usize, y as usize)).collect());
        }
        if s.out() {
            break;
        }
    }
    None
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
    fn node_limit_and_edges() {
        let b = board(&[(0, 0, WHITE), (14, 14, WHITE), (0, 14, BLACK), (14, 0, BLACK)]);
        assert_eq!(find_vct(&b, WHITE, 4, 100_000, 12), None);
        let b = board(&[(6, 7, WHITE), (7, 7, WHITE), (8, 5, WHITE), (8, 6, WHITE)]);
        assert_eq!(find_vct(&b, WHITE, 2, 1, 12), None, "노드 1 개로는 못 찾음");
    }
}
