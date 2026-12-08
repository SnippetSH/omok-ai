//! 금수 / 승리 판정을 한 줄 (19칸) 단위로 한다.
//!
//! (x, y) 를 지나는 d 방향 줄에서 ±9 칸만 떼어 낸 배열로 계산한다. 판정이 읽는 범위가 그 안이라
//! 판 전체를 복사하지 않아도 결과가 같다 (사 / 삼 판정은 ±4 칸에 돌을 놓고, 거기서 연속 길이를 5 와 6 이상으로만 가르므로
//! ±4 + 5 = ±9 칸이면 충분하다. 줄 끝에 닿는 연속은 이미 6 이상).
//! 칸 값: 0 빈칸, 1 흑, 2 막힘 (백 또는 판 밖 — 흑 기준 판정에서는 둘이 같다).

use crate::{BLACK, DIRS, EMPTY, SIZE};

pub(crate) const R: i32 = 9;
pub(crate) const L: usize = 2 * R as usize + 1;
const C: usize = R as usize;

pub(crate) type Line = [u8; L];

/// cells (길이 225) 에서 (x, y) 를 지나는 d 방향 줄. 가운데 칸은 흑으로 본다
#[inline]
pub(crate) fn line_of(cells: &[i32], x: i32, y: i32, d: (i32, i32)) -> Line {
    let n = SIZE as i32;
    let mut l = [2u8; L];
    for k in -R..=R {
        let (cx, cy) = (x + d.0 * k, y + d.1 * k);
        if (0..n).contains(&cx) && (0..n).contains(&cy) {
            l[(k + R) as usize] = match cells[(cy * n + cx) as usize] {
                EMPTY => 0,
                BLACK => 1,
                _ => 2,
            };
        }
    }
    l[C] = 1;
    l
}

/// i 칸 (흑으로 봄) 을 지나는 연속 흑 개수
#[inline]
fn run(l: &Line, i: usize) -> u32 {
    let mut n = 1;
    let mut j = i + 1;
    while j < L && l[j] == 1 {
        n += 1;
        j += 1;
    }
    let mut j = i;
    while j > 0 && l[j - 1] == 1 {
        n += 1;
        j -= 1;
    }
    n
}

/// 가운데 칸이 속한 줄에서, 빈칸 하나에 흑을 두면 가운데를 포함한 정확히 5목이 되는 오프셋들 (오름차순).
/// 반환: (개수, 오프셋들)
#[inline]
fn five_points(l: &mut Line) -> (usize, [i32; 8]) {
    let mut pts = [0i32; 8];
    let mut n = 0;
    for t in -4i32..=4 {
        if t == 0 {
            continue;
        }
        let q = (C as i32 + t) as usize;
        if l[q] != 0 {
            continue;
        }
        let step = t.signum();
        if (1..t.abs()).any(|i| l[(C as i32 + step * i) as usize] != 1) {
            continue;
        }
        l[q] = 1;
        if run(l, q) == 5 {
            pts[n] = t;
            n += 1;
        }
        l[q] = 0;
    }
    (n, pts)
}

/// 가운데 칸이 속한 사의 개수 (열린 사는 1개)
#[inline]
pub(crate) fn fours(l: &mut Line) -> u32 {
    let (n, p) = five_points(l);
    if n == 2 && (p[1] - p[0]).abs() == 5 {
        1
    } else {
        n as u32
    }
}

#[inline]
fn is_open_four(l: &mut Line) -> bool {
    let (n, p) = five_points(l);
    (0..n).any(|i| (0..n).any(|j| p[j] - p[i] == 5))
}

/// 가운데 칸을 포함한 삼 (빈칸 하나에 흑을 두면 열린 사) 인지. 사가 있는 줄은 삼이 아님
pub(crate) fn is_three(l: &mut Line) -> bool {
    if fours(l) > 0 {
        return false;
    }
    for t in -4i32..=4 {
        if t == 0 {
            continue;
        }
        let q = (C as i32 + t) as usize;
        if l[q] != 0 {
            continue;
        }
        l[q] = 1;
        let open = is_open_four(l);
        l[q] = 0;
        if open {
            return true;
        }
    }
    false
}

#[inline]
pub(crate) fn center_run(l: &Line) -> u32 {
    run(l, C)
}

/// (x, y) 를 지나는 네 줄 (가운데는 흑)
#[inline]
pub(crate) fn lines(cells: &[i32], x: i32, y: i32) -> [Line; 4] {
    DIRS.map(|d| line_of(cells, x, y, d))
}

/// 금수가 되려면 네 줄의 ±4칸 안에 흑돌이 4개 이상 있어야 한다
/// (3-3: 두 줄에 2개씩, 한 줄 4-4: 4개, 두 줄 4-4: 6개, 장목: 5개 중 ±4 안에 4개 이상)
#[inline]
fn enough_black(ls: &[Line; 4]) -> bool {
    let mut n = 0;
    for l in ls {
        for k in (C - 4)..=(C + 4) {
            if k != C && l[k] == 1 {
                n += 1;
            }
        }
    }
    n >= 4
}

/// (x, y) 에 흑이 있다고 볼 때 금수인지 (5목 우선). cells 의 (x, y) 칸 값은 보지 않는다
pub(crate) fn forbidden(cells: &[i32], x: i32, y: i32) -> bool {
    forbidden_lines(lines(cells, x, y))
}

/// lines (가운데 칸의 네 줄, 가운데는 흑) 로 금수 판정
pub(crate) fn forbidden_lines(mut ls: [Line; 4]) -> bool {
    if !enough_black(&ls) {
        return false;
    }
    let mut over = false;
    for l in &ls {
        match center_run(l) {
            5 => return false,
            r if r >= 6 => over = true,
            _ => {}
        }
    }
    if over {
        return true;
    }
    let mut f = 0;
    for l in ls.iter_mut() {
        f += fours(l);
        if f >= 2 {
            return true;
        }
    }
    let mut t = 0;
    for l in ls.iter_mut() {
        if is_three(l) {
            t += 1;
            if t >= 2 {
                return true;
            }
        }
    }
    false
}
