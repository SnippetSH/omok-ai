// 렌주 규칙 추가 테스트 (원본에는 없던 규칙 / 경계 케이스)

use crate::harness::build;
use crate::RuleError;

const B: i32 = 1;
const W: i32 = -1;

fn h(x0: usize, x1: usize, y: usize, c: i32) -> Vec<(usize, usize, i32)> {
    (x0..=x1).map(|x| (x, y, c)).collect()
}

fn v(x: usize, y0: usize, y1: usize, c: i32) -> Vec<(usize, usize, i32)> {
    (y0..=y1).map(|y| (x, y, c)).collect()
}

#[test]
fn overline_is_forbidden_not_win() {
    let c = build(&h(2, 7, 7, B), 7, 7);
    assert_eq!(c.check_win(), Ok(false));
    assert_eq!(c.check_overline(), Ok(true));
    assert_eq!(c.is_forbidden(), Ok(true));
}

#[test]
fn white_overline_wins_and_never_forbidden() {
    let c = build(&h(1, 7, 7, W), 7, 7);
    assert_eq!(c.check_win(), Ok(true));
    assert_eq!(c.check_overline(), Ok(false));
    assert_eq!(c.is_forbidden(), Ok(false));
}

#[test]
fn same_line_double_four() {
    // X _ X P X _ X  (x=4..10) : 5, 9 어느 쪽을 채워도 서로 다른 5목 → 한 줄 4-4
    let s = vec![(4, 7, B), (6, 7, B), (7, 7, B), (8, 7, B), (10, 7, B)];
    let c = build(&s, 7, 7);
    assert_eq!(c.check_44(), Ok(true));
    assert_eq!(c.is_forbidden(), Ok(true));
}

#[test]
fn open_four_counts_as_one_four() {
    // _XXXP_ 하나만 → 사 1개 → 4-4 아님
    let c = build(&h(4, 7, 7, B), 7, 7);
    assert_eq!(c.check_44(), Ok(false));
    assert_eq!(c.is_forbidden(), Ok(false));
}

#[test]
fn four_three_is_allowed() {
    // 가로 사 + 세로 열린 삼 → 4-3 은 금수 아님
    let mut s = h(4, 7, 7, B);
    s.extend(v(7, 5, 6, B));
    let c = build(&s, 7, 7);
    assert_eq!(c.check_44(), Ok(false));
    assert_eq!(c.check_33(), Ok(false));
    assert_eq!(c.is_forbidden(), Ok(false));
}

#[test]
fn five_takes_priority_over_double_three() {
    // 가로 5목 + 세로/대각 열린 삼 2개 → 5목이 우선 (승리, 금수 아님)
    let mut s = h(3, 7, 7, B);
    s.extend(v(7, 5, 6, B));
    s.extend(vec![(5, 5, B), (6, 6, B)]);
    let c = build(&s, 7, 7);
    assert_eq!(c.check_win(), Ok(true));
    assert_eq!(c.is_forbidden(), Ok(false));
}

#[test]
fn five_takes_priority_over_overline_elsewhere() {
    // 가로 정확히 5목 + 세로 장목 → 5목 우선
    let mut s = h(3, 7, 7, B);
    s.extend(v(7, 2, 6, B));
    let c = build(&s, 7, 7);
    assert_eq!(c.check_win(), Ok(true));
    assert_eq!(c.check_overline(), Ok(true));
    assert_eq!(c.is_forbidden(), Ok(false));
}

#[test]
fn three_whose_four_would_be_overline_is_not_three() {
    // 가로 X _ X X P _ (x=3..8): 4 를 채우면 5목(사가 아님), 8 을 채우면 4 쪽 완성이 장목 → 열린 사 불가
    // + 세로 열린 삼 → 3-3 아님
    let mut s = vec![(3, 7, B), (5, 7, B), (6, 7, B), (7, 7, B)];
    s.extend(v(7, 5, 6, B));
    let c = build(&s, 7, 7);
    assert_eq!(c.check_33(), Ok(false));
}

/// 거짓 금수 판에 쓰는 돌: 가로 _XXP_ (5,6,P=7) + 세로 열린 삼 + x=4, x=8 세로 삼
fn false_33_stones(with_right_column: bool) -> Vec<(usize, usize, i32)> {
    let mut s = h(5, 7, 7, B);
    s.extend(v(7, 5, 6, B));
    s.extend(v(4, 4, 6, B)); // (4,7) 에 두면 가로 사 + 세로 사 → 4-4 금수
    if with_right_column {
        s.extend(v(8, 4, 6, B)); // (8,7) 에 두면 가로 사 + 세로 사 → 4-4 금수
    }
    s
}

#[test]
fn false_double_three_is_still_double_three() {
    // 가로 삼을 열린 사로 만드는 두 점 (4,7), (8,7) 이 모두 4-4 금수.
    // 공식 렌주라면 거짓 금수(3-3 아님)지만, 이 구현은 거짓 금수를 적용하지 않으므로 3-3.
    let c = build(&false_33_stones(true), 7, 7);
    assert_eq!(c.check_33(), Ok(true));
    assert_eq!(c.is_forbidden(), Ok(true));
}

#[test]
fn double_three_when_one_extension_point_ok() {
    // (8,7) 은 금수가 아니게 두면 당연히 3-3
    let c = build(&false_33_stones(false), 7, 7);
    assert_eq!(c.check_33(), Ok(true));
    assert_eq!(c.is_forbidden(), Ok(true));
}

#[test]
fn corner_and_edges_never_panic() {
    // 네 모서리와 각 변에 돌을 놓고 모든 판정이 정상 반환되는지
    for &(x, y) in &[(0, 0), (14, 0), (0, 14), (14, 14), (7, 0), (7, 14), (0, 7), (14, 7)] {
        let c = build(&[(x, y, B)], x, y);
        assert_eq!(c.check_win(), Ok(false));
        assert_eq!(c.check_33(), Ok(false));
        assert_eq!(c.check_44(), Ok(false));
        assert_eq!(c.is_forbidden(), Ok(false));
    }
}

#[test]
fn errors() {
    let c = build(&[], 7, 7);
    assert_eq!(c.check_33(), Err(RuleError::EmptyPosition));
    let c = build(&[], 15, 0);
    assert_eq!(c.check_win(), Err(RuleError::OutOfRange));
}
