//! 탐색용 판 (증분식). 돌을 놓고 뗄 때마다 5칸 구간 (window) 별 흑 / 백 돌 수를 고쳐 둔다.
//!
//! - 구간 번호는 예전 구현의 판 훑기 순서와 같다 (방향 → y → x). 그래서 "구간 순서로 빈칸 모으기" 가 예전과 같은 순서를 낸다
//! - wbits[색][k]: 상대 돌 없이 그 색 돌이 k 개인 구간들 (비트셋)
//! - c4[색][칸]: 그 칸을 포함하고 상대 돌 없이 그 색 돌이 4 개인 구간 수 (> 0 이어야 그 칸이 5목 자리일 수 있음)
//! - hash: Zobrist 해시

use std::sync::OnceLock;

use crate::line;
use crate::{Board, BLACK, CELLS, DIRS, EMPTY, SIZE, WHITE};

pub(crate) const NW: usize = 572; // 가로 165 + 세로 165 + 대각선 121 × 2
const WB: usize = NW.div_ceil(64);
pub(crate) const NO_CELL: u16 = u16::MAX;

pub(crate) struct Tables {
    /// 구간의 5칸 (판 순서대로)
    pub win_cells: [[u16; 5]; NW],
    /// 구간 앞뒤 바깥 칸 (판 밖이면 NO_CELL)
    pub flank: [[u16; 2]; NW],
    /// 칸이 속한 구간들
    pub cell_wins: Vec<Vec<u16>>,
    pub zobrist: [[u64; 2]; CELLS],
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(crate) fn tables() -> &'static Tables {
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let n = SIZE as i32;
        let idx = |x: i32, y: i32| -> u16 {
            if (0..n).contains(&x) && (0..n).contains(&y) { (y * n + x) as u16 } else { NO_CELL }
        };
        let mut win_cells = [[0u16; 5]; NW];
        let mut flank = [[NO_CELL; 2]; NW];
        let mut cell_wins = vec![Vec::new(); CELLS];
        let mut w = 0;
        for &(dx, dy) in &DIRS {
            for y in 0..n {
                for x in 0..n {
                    let (ex, ey) = (x + dx * 4, y + dy * 4);
                    if !(0..n).contains(&ex) || !(0..n).contains(&ey) {
                        continue;
                    }
                    for k in 0..5 {
                        let c = idx(x + dx * k, y + dy * k);
                        win_cells[w][k as usize] = c;
                        cell_wins[c as usize].push(w as u16);
                    }
                    flank[w] = [idx(x - dx, y - dy), idx(x + dx * 5, y + dy * 5)];
                    w += 1;
                }
            }
        }
        assert_eq!(w, NW);
        // 예전 VCT 와 같은 씨앗 / 순서 ([칸 * 2 + (흑 0 / 백 1)])
        let mut seed = 0x0123_4567_89AB_CDEF;
        let mut zobrist = [[0u64; 2]; CELLS];
        for z in zobrist.iter_mut() {
            z[0] = splitmix64(&mut seed);
            z[1] = splitmix64(&mut seed);
        }
        Tables { win_cells, flank, cell_wins, zobrist }
    })
}

#[inline]
pub(crate) fn ci(color: i32) -> usize {
    usize::from(color != BLACK)
}

/// 225 칸 비트셋
#[derive(Clone, Copy, Default)]
pub(crate) struct CellSet([u64; 4]);

impl CellSet {
    #[inline]
    pub fn insert(&mut self, i: usize) {
        self.0[i >> 6] |= 1 << (i & 63);
    }
    #[inline]
    pub fn contains(&self, i: usize) -> bool {
        self.0[i >> 6] >> (i & 63) & 1 != 0
    }
    /// 오름차순
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.0.iter().enumerate().flat_map(|(k, &w)| BitIter(w).map(move |b| k * 64 + b))
    }
}

/// 칸 번호 목록 (최대 N 개, 힙 할당 없음). 칸 번호는 0..225 라 u8 에 들어간다
#[derive(Clone, Copy)]
pub(crate) struct List<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> List<N> {
    #[inline]
    pub fn new() -> Self {
        List { buf: [0; N], len: 0 }
    }
    #[inline]
    pub fn push(&mut self, i: usize) {
        self.buf[self.len] = i as u8;
        self.len += 1;
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    pub fn get(&self, k: usize) -> usize {
        self.buf[..self.len][k] as usize
    }
    #[inline]
    pub fn contains(&self, i: usize) -> bool {
        self.buf[..self.len].contains(&(i as u8))
    }
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.buf[..self.len].iter().map(|&c| c as usize)
    }
}

struct BitIter(u64);

impl Iterator for BitIter {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let b = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(b)
    }
}

/// 금수 판정용 테두리 판: 가로세로 9칸씩 벽을 둘러 줄을 떼어 낼 때 범위 검사를 하지 않는다
const PAD: usize = line::R as usize;
const PW: usize = SIZE + 2 * PAD;
/// 방향별 테두리 판 보폭 (DIRS 순서)
const PSTEP: [isize; 4] = [1, PW as isize, PW as isize + 1, 1 - PW as isize];

#[inline]
fn pidx(i: usize) -> usize {
    (i / SIZE + PAD) * PW + i % SIZE + PAD
}

#[derive(Clone)]
pub(crate) struct Pos {
    pub cells: [i32; CELLS],
    /// 구간별 [흑, 백] 돌 수
    cnt: [[u8; 2]; NW],
    /// [색][k]: 상대 돌 없이 그 색 돌이 k 개인 구간. k = 2, 3, 4 만 관리한다 (나머지는 쓰지 않음)
    wbits: [[[u64; WB]; 5]; 2],
    c4: [[u8; CELLS]; 2],
    /// 테두리 판 (0 빈칸, 1 흑, 2 백 / 벽)
    pad: [u8; PW * PW],
    pub hash: u64,
    t: &'static Tables,
}

impl Pos {
    pub fn new(b: &Board) -> Self {
        let t = tables();
        let mut p = Pos {
            cells: [EMPTY; CELLS],
            cnt: [[0; 2]; NW],
            wbits: [[[0; WB]; 5]; 2],
            c4: [[0; CELLS]; 2],
            pad: [2; PW * PW],
            hash: 0,
            t,
        };
        for i in 0..CELLS {
            p.pad[pidx(i)] = 0;
        }
        for (i, &c) in b.as_slice().iter().enumerate() {
            if c != EMPTY {
                p.put(i, c);
            }
        }
        p
    }

    #[inline]
    pub fn get(&self, i: usize) -> i32 {
        self.cells[i]
    }

    #[inline]
    pub fn xy(i: usize) -> (i32, i32) {
        ((i % SIZE) as i32, (i / SIZE) as i32)
    }

    /// 구간 상태 (그 색 기준): 상대 돌이 없으면 Some(내 돌 수)
    #[inline]
    fn state(c: [u8; 2], k: usize) -> Option<u8> {
        if c[1 - k] == 0 { Some(c[k]) } else { None }
    }

    #[inline]
    fn set_bit(&mut self, k: usize, n: u8, w: usize, on: bool) {
        if (2..=4).contains(&n) {
            let word = &mut self.wbits[k][n as usize][w >> 6];
            if on {
                *word |= 1 << (w & 63);
            } else {
                *word &= !(1 << (w & 63));
            }
        }
        if n == 4 {
            let t = self.t;
            for &c in &t.win_cells[w] {
                if on {
                    self.c4[k][c as usize] += 1;
                } else {
                    self.c4[k][c as usize] -= 1;
                }
            }
        }
    }

    pub fn put(&mut self, i: usize, color: i32) {
        debug_assert_eq!(self.cells[i], EMPTY);
        self.cells[i] = color;
        let k = ci(color);
        self.pad[pidx(i)] = 1 + k as u8;
        self.hash ^= self.t.zobrist[i][k];
        let t = self.t;
        for &w in &t.cell_wins[i] {
            let w = w as usize;
            let [a, o] = [self.cnt[w][k], self.cnt[w][1 - k]];
            self.cnt[w][k] = a + 1;
            if o == 0 {
                // 내 색: a → a + 1
                self.set_bit(k, a, w, false);
                self.set_bit(k, a + 1, w, true);
            }
            if a == 0 {
                // 상대 색: 상대 돌 없던 구간에 내 돌이 들어감 → 상대 기준 상태가 사라짐
                self.set_bit(1 - k, o, w, false);
            }
        }
    }

    pub fn take(&mut self, i: usize) {
        let color = self.cells[i];
        debug_assert_ne!(color, EMPTY);
        self.cells[i] = EMPTY;
        let k = ci(color);
        self.pad[pidx(i)] = 0;
        self.hash ^= self.t.zobrist[i][k];
        let t = self.t;
        for &w in &t.cell_wins[i] {
            let w = w as usize;
            let [a, o] = [self.cnt[w][k], self.cnt[w][1 - k]];
            self.cnt[w][k] = a - 1;
            if o == 0 {
                self.set_bit(k, a, w, false);
                self.set_bit(k, a - 1, w, true);
            }
            if a == 1 {
                self.set_bit(1 - k, o, w, true);
            }
        }
    }

    /// i 를 지나는 네 줄 (가운데는 흑으로 봄, 흑 기준 값: 0 빈칸 / 1 흑 / 2 막힘)
    #[inline]
    pub fn lines(&self, i: usize) -> [line::Line; 4] {
        let base = pidx(i) as isize;
        let mut out = [[0u8; line::L]; 4];
        for (d, l) in out.iter_mut().enumerate() {
            let st = PSTEP[d];
            let mut j = base - line::R as isize * st;
            for c in l.iter_mut() {
                *c = self.pad[j as usize];
                j += st;
            }
            l[line::R as usize] = 1;
        }
        out
    }

    #[cfg(test)]
    pub fn to_board(&self) -> Board {
        Board::from_slice(&self.cells).unwrap()
    }

    /// 빈칸 i 에 color 를 두면 이기는지 (흑 정확히 5, 백 5 이상)
    #[inline]
    pub fn wins_at(&self, i: usize, color: i32) -> bool {
        if self.c4[ci(color)][i] == 0 {
            return false;
        }
        if color == WHITE {
            return true;
        }
        let (x, y) = Self::xy(i);
        DIRS.iter().any(|&(dx, dy)| {
            let mut r = 1;
            for s in [1, -1] {
                let (mut cx, mut cy) = (x + dx * s, y + dy * s);
                while (0..SIZE as i32).contains(&cx) && (0..SIZE as i32).contains(&cy)
                    && self.cells[(cy * SIZE as i32 + cx) as usize] == BLACK {
                    r += 1;
                    cx += dx * s;
                    cy += dy * s;
                }
            }
            r == 5
        })
    }

    /// 그 색이 한 수에 이기는 빈칸 전체 (칸 번호 오름차순 = (y, x) 순)
    pub fn win_points(&self, color: i32) -> Vec<usize> {
        let k = ci(color);
        let mut set = CellSet::default();
        for w in self.windows(k, 4) {
            for &c in &self.t.win_cells[w] {
                if self.cells[c as usize] == EMPTY {
                    set.insert(c as usize);
                }
            }
        }
        set.iter().filter(|&i| self.wins_at(i, color)).collect()
    }

    /// 승리 칸 앞의 최대 2 개 (칸 번호 순) 와 전체가 2 개 이상인지. win_points 의 앞부분과 같다
    pub fn win_points2(&self, color: i32) -> List<2> {
        let k = ci(color);
        let mut set = CellSet::default();
        for w in self.windows(k, 4) {
            for &c in &self.t.win_cells[w] {
                if self.cells[c as usize] == EMPTY {
                    set.insert(c as usize);
                }
            }
        }
        let mut out = List::new();
        for i in set.iter() {
            if self.wins_at(i, color) {
                out.push(i);
                if out.len() == 2 {
                    break;
                }
            }
        }
        out
    }

    /// 그 색이 한 수에 이기는 빈칸이 있는지 / 첫 칸
    pub fn first_win(&self, color: i32) -> Option<usize> {
        let k = ci(color);
        let mut best: Option<usize> = None;
        for w in self.windows(k, 4) {
            for &c in &self.t.win_cells[w] {
                let c = c as usize;
                if self.cells[c] == EMPTY && best.is_none_or(|b| c < b) && self.wins_at(c, color) {
                    best = Some(c);
                }
            }
        }
        best
    }

    /// 상대 돌 없이 그 색 (k = 0 흑 / 1 백) 돌이 n 개인 구간 (번호 순)
    #[inline]
    pub fn windows(&self, k: usize, n: usize) -> impl Iterator<Item = usize> + '_ {
        self.wbits[k][n].iter().enumerate().flat_map(|(j, &w)| BitIter(w).map(move |b| j * 64 + b))
    }

    #[inline]
    pub fn window_cells(&self, w: usize) -> &[u16; 5] {
        &self.t.win_cells[w]
    }

    /// 상대 돌 없이 color 돌이 stones 개인 구간의 빈칸들 (구간 순서, 중복 제거) — 예전 window_empties 와 같은 순서
    pub fn window_empties(&self, color: i32, stones: usize) -> List<CELLS> {
        let mut mark = CellSet::default();
        let mut out = List::new();
        for w in self.windows(ci(color), stones) {
            for &c in &self.t.win_cells[w] {
                let c = c as usize;
                if self.cells[c] == EMPTY && !mark.contains(c) {
                    mark.insert(c);
                    out.push(c);
                }
            }
        }
        // 예전 구현은 방향 → y → x → k 순으로 훑었다. 구간 번호가 그 순서라 그대로 같다
        out
    }

    /// i 에 방금 color 를 둔 뒤, i 를 지나는 4개 줄의 ±4 칸 중 color 의 승리 칸 (예전 new_win_points 와 같은 순서)
    pub fn new_win_points(&self, i: usize, color: i32) -> List<32> {
        let mut out = List::new();
        let (x, y) = Self::xy(i);
        let n = SIZE as i32;
        let k = ci(color);
        for &(dx, dy) in &DIRS {
            for t in -4..=4 {
                let (qx, qy) = (x + dx * t, y + dy * t);
                if t == 0 || !(0..n).contains(&qx) || !(0..n).contains(&qy) {
                    continue;
                }
                let q = (qy * n + qx) as usize;
                if self.cells[q] == EMPTY && self.c4[k][q] > 0 && !out.contains(q) && self.wins_at(q, color) {
                    out.push(q);
                }
            }
        }
        out
    }

    /// i 에 color 를 두면 사 (새 승리 칸) 가 생기는지만 (new_win_points 가 비어 있지 않은지와 같음, i 는 빈칸)
    pub fn makes_four(&mut self, i: usize, color: i32) -> bool {
        self.put(i, color);
        let r = !self.new_win_points(i, color).is_empty();
        self.take(i);
        r
    }

    /// 흑이 i 에 있다고 볼 때 금수인지 (5목 우선)
    #[inline]
    pub fn forbidden_at(&self, i: usize) -> bool {
        line::forbidden_lines(self.lines(i))
    }

    /// color 가 빈칸 i 에 둘 수 있는지 (흑은 금수 불가, 5목은 허용)
    #[inline]
    pub fn legal(&self, i: usize, color: i32) -> bool {
        color != BLACK || !self.forbidden_at(i)
    }

    // ── line_holds 의존 칸 모으기 (vct.rs) 용 ──

    /// i 를 지나는 네 줄의 ±r 칸 (판 안, i 포함) 을 deps 에 더한다
    pub fn add_lines(&self, deps: &mut CellSet, i: usize, r: i32) {
        let (x, y) = Self::xy(i);
        let n = SIZE as i32;
        for &(dx, dy) in &DIRS {
            for t in -r..=r {
                let (cx, cy) = (x + dx * t, y + dy * t);
                if (0..n).contains(&cx) && (0..n).contains(&cy) {
                    deps.insert((cy * n + cx) as usize);
                }
            }
        }
    }

    /// 빈칸 q 를 포함하고 상대 돌 없이 color 돌이 4 개인 구간 (= q 를 승리 칸으로 만드는 구간) 의 칸들을 deps 에 더한다.
    /// flanks: 구간 앞뒤 바깥 칸도 더함 (흑 장목 판정이 그 칸을 봄)
    pub fn add_win_windows(&self, deps: &mut CellSet, q: usize, color: i32, flanks: bool) {
        let k = ci(color);
        deps.insert(q);
        for &w in &self.t.cell_wins[q] {
            let w = w as usize;
            if Self::state(self.cnt[w], k) == Some(4) {
                for &c in &self.t.win_cells[w] {
                    deps.insert(c as usize);
                }
                if flanks {
                    for &c in &self.t.flank[w] {
                        if c != NO_CELL {
                            deps.insert(c as usize);
                        }
                    }
                }
            }
        }
    }

    /// 상대 돌 없이 color 돌이 3 개인 구간들의 빈칸 (color 가 거기 두면 그 구간이 4 가 되는 칸)
    pub fn three_window_empties(&self, color: i32) -> CellSet {
        let mut out = CellSet::default();
        for w in self.windows(ci(color), 3) {
            for &c in &self.t.win_cells[w] {
                if self.cells[c as usize] == EMPTY {
                    out.insert(c as usize);
                }
            }
        }
        out
    }

    /// 상대 돌 없이 color 돌이 3 개인 구간 중, 빈칸 하나가 q 를 지나는 줄의 ±4 안에 있는 구간들의 빈칸을 deps 에 더한다
    pub fn add_three_windows_near(&self, deps: &mut CellSet, q: usize, color: i32) {
        let mut near = CellSet::default();
        self.add_lines(&mut near, q, 4);
        for w in self.windows(ci(color), 3) {
            let cells = &self.t.win_cells[w];
            if cells.iter().any(|&c| self.cells[c as usize] == EMPTY && near.contains(c as usize)) {
                for &c in cells {
                    if self.cells[c as usize] == EMPTY {
                        deps.insert(c as usize);
                    }
                }
            }
        }
    }
}
