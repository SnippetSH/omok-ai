//! 예전 (증분식 보드 이전) 구현을 그대로 둔 것. 새 구현과 결과가 같은지 비교하는 기준 (테스트 / 벤치 전용).
#![allow(dead_code)]

use crate::{Board, RuleError, BLACK, DIRS, EMPTY, SIZE, WHITE};

pub mod vcf;
pub mod vct;

// ───────────────────────── 기본 헬퍼 ─────────────────────────

/// (x, y) 를 지나는 d 방향 연속 color 돌 개수 ((x, y) 포함, 해당 칸은 color 라고 가정)
pub(crate) fn run_len(b: &Board, x: i32, y: i32, d: (i32, i32), color: i32) -> u32 {
    let mut n = 1;
    for s in [1, -1] {
        let (mut cx, mut cy) = (x + d.0 * s, y + d.1 * s);
        while b.get(cx, cy) == Some(color) {
            n += 1;
            cx += d.0 * s;
            cy += d.1 * s;
        }
    }
    n
}

/// p 를 지나는 d 방향 줄에서, 빈칸 하나에 흑을 두면 p 를 포함한 "정확히 5목"이 되는 지점들.
/// 반환값은 p 기준 오프셋 t (해당 칸 = p + t·d). p 에는 흑이 놓여 있다고 가정.
pub(crate) fn five_points(b: &Board, x: i32, y: i32, d: (i32, i32)) -> Vec<i32> {
    let mut pts = Vec::new();
    for t in -4..=4 {
        if t == 0 {
            continue;
        }
        let (qx, qy) = (x + d.0 * t, y + d.1 * t);
        if b.get(qx, qy) != Some(EMPTY) {
            continue;
        }
        // q 와 p 사이가 모두 흑이어야 둘이 같은 연속 줄에 속함
        let step = t.signum();
        if (1..t.abs()).any(|i| b.get(x + d.0 * step * i, y + d.1 * step * i) != Some(BLACK)) {
            continue;
        }
        let mut nb = b.clone();
        nb.set(qx, qy, BLACK);
        if run_len(&nb, qx, qy, d, BLACK) == 5 {
            pts.push(t);
        }
    }
    pts
}

/// d 방향에서 p 가 속한 사(四)의 개수. 열린 사(`_XXXX_`)는 1개로 센다.
pub(crate) fn fours_in_dir(b: &Board, x: i32, y: i32, d: (i32, i32)) -> u32 {
    let pts = five_points(b, x, y, d);
    if pts.len() == 2 && (pts[1] - pts[0]).abs() == 5 {
        1
    } else {
        pts.len() as u32
    }
}

/// d 방향에 p 를 포함한 열린 사(양쪽 모두 정확히 5목으로 완성 가능)가 있는지
pub(crate) fn is_open_four_in_dir(b: &Board, x: i32, y: i32, d: (i32, i32)) -> bool {
    let pts = five_points(b, x, y, d);
    pts.iter().any(|&a| pts.iter().any(|&c| c - a == 5))
}

/// d 방향에 p 를 포함한 삼(三)이 있는지: 빈칸 q 에 흑을 두면 열린 사가 됨.
/// (q 자체가 금수인지는 보지 않음 — 거짓 금수 규칙 미적용)
pub(crate) fn is_three_in_dir(b: &Board, x: i32, y: i32, d: (i32, i32)) -> bool {
    // 이미 사가 있는 줄은 삼이 아님
    if fours_in_dir(b, x, y, d) > 0 {
        return false;
    }
    for t in -4..=4 {
        if t == 0 {
            continue;
        }
        let (qx, qy) = (x + d.0 * t, y + d.1 * t);
        if b.get(qx, qy) != Some(EMPTY) {
            continue;
        }
        let mut nb = b.clone();
        nb.set(qx, qy, BLACK);
        if is_open_four_in_dir(&nb, x, y, d) {
            return true;
        }
    }
    false
}

pub(crate) fn makes_five(b: &Board, x: i32, y: i32) -> bool {
    DIRS.iter().any(|&d| run_len(b, x, y, d, BLACK) == 5)
}

pub(crate) fn makes_overline(b: &Board, x: i32, y: i32) -> bool {
    DIRS.iter().any(|&d| run_len(b, x, y, d, BLACK) >= 6)
}

pub(crate) fn count_fours(b: &Board, x: i32, y: i32) -> u32 {
    DIRS.iter().map(|&d| fours_in_dir(b, x, y, d)).sum()
}

pub(crate) fn count_threes(b: &Board, x: i32, y: i32) -> u32 {
    DIRS.iter().filter(|&&d| is_three_in_dir(b, x, y, d)).count() as u32
}

/// (x, y) 에 흑이 놓인 판에서 그 수가 금수인지 (5목 우선)
pub(crate) fn forbidden_at(b: &Board, x: i32, y: i32) -> bool {
    if makes_five(b, x, y) {
        return false;
    }
    makes_overline(b, x, y) || count_fours(b, x, y) >= 2 || count_threes(b, x, y) >= 2
}

// ───────────────────────── 공개 API ─────────────────────────

/// 좌표 검증 후 그 칸의 돌 색을 반환
fn stone_at(b: &Board, x: usize, y: usize) -> Result<i32, RuleError> {
    if x >= SIZE || y >= SIZE {
        return Err(RuleError::OutOfRange);
    }
    match b.get(x as i32, y as i32) {
        Some(EMPTY) | None => Err(RuleError::EmptyPosition),
        Some(c) => Ok(c),
    }
}

/// (x, y) 의 돌로 승리했는지. 흑: 정확히 5목, 백: 5목 이상.
pub fn check_win(b: &Board, x: usize, y: usize) -> Result<bool, RuleError> {
    let c = stone_at(b, x, y)?;
    let (x, y) = (x as i32, y as i32);
    Ok(if c == BLACK {
        makes_five(b, x, y)
    } else {
        DIRS.iter().any(|&d| run_len(b, x, y, d, WHITE) >= 5)
    })
}

/// 흑 3-3 패턴인지 (5목 우선 여부는 고려하지 않음, 백이면 false)
pub fn check_33(b: &Board, x: usize, y: usize) -> Result<bool, RuleError> {
    let c = stone_at(b, x, y)?;
    Ok(c == BLACK && count_threes(b, x as i32, y as i32) >= 2)
}

/// 흑 4-4 패턴인지 (한 줄 4-4 포함, 5목 우선 여부는 고려하지 않음, 백이면 false)
pub fn check_44(b: &Board, x: usize, y: usize) -> Result<bool, RuleError> {
    let c = stone_at(b, x, y)?;
    Ok(c == BLACK && count_fours(b, x as i32, y as i32) >= 2)
}

/// 흑 장목(6목 이상)인지 (백이면 false)
pub fn check_overline(b: &Board, x: usize, y: usize) -> Result<bool, RuleError> {
    let c = stone_at(b, x, y)?;
    Ok(c == BLACK && makes_overline(b, x as i32, y as i32))
}

/// 흑의 금수인지: 장목 / 4-4 / 3-3 중 하나이고 5목이 아님 (백이면 false)
pub fn is_forbidden(b: &Board, x: usize, y: usize) -> Result<bool, RuleError> {
    let c = stone_at(b, x, y)?;
    Ok(c == BLACK && forbidden_at(b, x as i32, y as i32))
}

/// 금수가 되려면 (x, y) 를 지나는 네 줄의 ±4칸 안에 흑돌이 4개 이상 있어야 한다
/// (3-3: 두 줄에 2개씩, 한 줄 4-4: 4개, 두 줄 4-4: 6개, 장목: 5개). 비싼 판정 전에 거르는 필터.
fn enough_black_nearby(b: &Board, x: i32, y: i32) -> bool {
    let mut n = 0;
    for &(dx, dy) in &DIRS {
        for t in [-4, -3, -2, -1, 1, 2, 3, 4] {
            if b.get(x + dx * t, y + dy * t) == Some(BLACK) {
                n += 1;
            }
        }
    }
    n >= 4
}

/// 흑이 두면 금수인 빈칸 전체 (장목 / 4-4 / 3-3, 5목이 되는 칸은 제외). 순서는 y*15+x 오름차순.
/// 빈칸마다 `is_forbidden` 을 부르는 것과 결과가 같다.
pub fn forbidden_points(board: &Board) -> Vec<(usize, usize)> {
    let mut b = board.clone();
    let n = SIZE as i32;
    let mut out = Vec::new();
    for y in 0..n {
        for x in 0..n {
            if b.get(x, y) != Some(EMPTY) || !enough_black_nearby(&b, x, y) {
                continue;
            }
            b.set(x, y, BLACK);
            if forbidden_at(&b, x, y) {
                out.push((x as usize, y as usize));
            }
            b.set(x, y, EMPTY);
        }
    }
    out
}

