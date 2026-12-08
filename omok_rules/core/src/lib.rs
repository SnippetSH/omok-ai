//! 렌주(Renju) 규칙 기반 오목 판정.
//!
//! ref/omok_rules 원본의 문제를 고친 재구현.
//! - 보드: 15×15, 인덱스 = y * 15 + x, 흑 = 1, 백 = -1, 빈칸 = 0
//! - 판정 함수는 원본과 같이 "(x, y) 에 이미 돌이 놓여 있다"고 가정한다.
//!
//! 규칙
//! - 승리: 흑은 정확히 5목, 백은 5목 이상(장목 포함).
//! - 흑 금수: 장목(6목 이상), 4-4, 3-3. 단, 5목을 만드는 수는 금수보다 우선(승리).
//! - 사(四): 한 수 더 두면 정확히 5목이 되는 형태. 한 줄에서 5목 완성점이 2개라도
//!   `_XXXX_`(열린 사)는 사 1개, `X_XXX_X` 처럼 서로 다른 5목이면 사 2개(한 줄 4-4).
//! - 삼(三): 한 수 더 두면 열린 사가 되는 형태 (모양만 본다).
//!   공식 렌주의 "거짓 금수"(열린 사를 만드는 그 한 수가 금수면 삼이 아님)는 적용하지 않는다.
//!   즉 연장점이 금수여도 삼으로 센다.
//! - 판 가장자리는 상대 돌과 똑같이 막힌 것으로 취급한다.

pub const SIZE: usize = 15;
pub const CELLS: usize = SIZE * SIZE;
pub const BLACK: i32 = 1;
pub const WHITE: i32 = -1;
pub const EMPTY: i32 = 0;

/// 가로, 세로, ↘ 대각선, ↗ 대각선
const DIRS: [(i32, i32); 4] = [(1, 0), (0, 1), (1, 1), (1, -1)];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleError {
    /// 길이가 225 가 아니거나 -1, 0, 1 이외의 값이 있음
    InvalidBoard,
    /// x 또는 y 가 0..15 범위 밖
    OutOfRange,
    /// 판정 좌표에 돌이 없음
    EmptyPosition,
}

impl std::fmt::Display for RuleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            RuleError::InvalidBoard => "board is invalid",
            RuleError::OutOfRange => "x or y is out of range",
            RuleError::EmptyPosition => "no stone at this position",
        };
        f.write_str(s)
    }
}

impl std::error::Error for RuleError {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Board {
    cells: [i32; CELLS],
}

impl Board {
    pub fn empty() -> Self {
        Board { cells: [EMPTY; CELLS] }
    }

    pub fn from_slice(v: &[i32]) -> Result<Self, RuleError> {
        if v.len() != CELLS || v.iter().any(|&c| c != BLACK && c != WHITE && c != EMPTY) {
            return Err(RuleError::InvalidBoard);
        }
        let mut cells = [EMPTY; CELLS];
        cells.copy_from_slice(v);
        Ok(Board { cells })
    }

    pub fn as_slice(&self) -> &[i32] {
        &self.cells
    }

    /// 판 밖이면 None
    pub fn get(&self, x: i32, y: i32) -> Option<i32> {
        if (0..SIZE as i32).contains(&x) && (0..SIZE as i32).contains(&y) {
            Some(self.cells[y as usize * SIZE + x as usize])
        } else {
            None
        }
    }

    pub fn set(&mut self, x: i32, y: i32, v: i32) {
        self.cells[y as usize * SIZE + x as usize] = v;
    }
}

// ───────────────────────── 기본 헬퍼 ─────────────────────────
// 금수 판정은 line.rs (한 줄 19칸 단위), 탐색용 증분식 판은 pos.rs

/// (x, y) 를 지나는 d 방향 연속 color 돌 개수 ((x, y) 포함, 해당 칸은 color 라고 가정)
fn run_len(b: &Board, x: i32, y: i32, d: (i32, i32), color: i32) -> u32 {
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

fn makes_five(b: &Board, x: i32, y: i32) -> bool {
    DIRS.iter().any(|&d| run_len(b, x, y, d, BLACK) == 5)
}

fn makes_overline(b: &Board, x: i32, y: i32) -> bool {
    DIRS.iter().any(|&d| run_len(b, x, y, d, BLACK) >= 6)
}

fn count_fours(b: &Board, x: i32, y: i32) -> u32 {
    line::lines(b.as_slice(), x, y).iter_mut().map(line::fours).sum()
}

fn count_threes(b: &Board, x: i32, y: i32) -> u32 {
    line::lines(b.as_slice(), x, y).iter_mut().map(|l| u32::from(line::is_three(l))).sum()
}

/// (x, y) 에 흑이 놓인 판에서 그 수가 금수인지 (5목 우선)
fn forbidden_at(b: &Board, x: i32, y: i32) -> bool {
    line::forbidden(b.as_slice(), x, y)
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

/// 흑이 두면 금수인 빈칸 전체 (장목 / 4-4 / 3-3, 5목이 되는 칸은 제외). 순서는 y*15+x 오름차순.
/// 빈칸마다 `is_forbidden` 을 부르는 것과 결과가 같다.
pub fn forbidden_points(board: &Board) -> Vec<(usize, usize)> {
    let p = pos::Pos::new(board);
    (0..CELLS)
        .filter(|&i| p.get(i) == EMPTY && p.forbidden_at(i))
        .map(|i| (i % SIZE, i / SIZE))
        .collect()
}

mod line;
/// PUCT 탐색 트리 (신경망 평가는 부르는 쪽이 맡음)
pub mod mcts;
mod pos;
mod vcf;
mod vct;
/// 예전 구현 (결과 비교 기준). 테스트와 `reference` 기능을 켠 벤치에서만 쓴다
#[cfg(any(test, feature = "reference"))]
#[doc(hidden)]
pub mod reference;
pub use vct::{find_vct, verify_vct_move};
pub use vcf::{find_vcf, win_points};

#[cfg(test)]
pub(crate) mod harness {
    use super::*;

    /// 원본 테스트(common/cases.rs)가 쓰는 인터페이스에 맞춘 래퍼
    pub struct Check {
        b: Board,
        x: usize,
        y: usize,
    }

    impl Check {
        pub fn check_win(&self) -> Result<bool, RuleError> { check_win(&self.b, self.x, self.y) }
        pub fn check_33(&self) -> Result<bool, RuleError> { check_33(&self.b, self.x, self.y) }
        pub fn check_44(&self) -> Result<bool, RuleError> { check_44(&self.b, self.x, self.y) }
        pub fn check_overline(&self) -> Result<bool, RuleError> { check_overline(&self.b, self.x, self.y) }
        pub fn is_forbidden(&self) -> Result<bool, RuleError> { is_forbidden(&self.b, self.x, self.y) }
    }

    pub fn build(stones: &[(usize, usize, i32)], x: usize, y: usize) -> Check {
        let mut b = Board::empty();
        for &(sx, sy, c) in stones {
            b.set(sx as i32, sy as i32, c);
        }
        Check { b, x, y }
    }
}

/// ref/omok_rules 원본 검증에 썼던 테스트 케이스 (모두 통과해야 함)
#[cfg(test)]
mod legacy_cases;

#[cfg(test)]
mod renju_tests;

/// 새 구현 (증분식 판 / 줄 단위 판정) 과 예전 구현 (reference) 의 결과가 같은지 무작위 판으로 비교
#[cfg(test)]
mod equiv_tests;
