// py / js 공통 테스트 케이스.
//
// 좌표: (x, y), 인덱스 = y * 15 + x. 흑 = 1, 백 = -1.
// 각 테스트는 "올바른(렌주 기준) 기대값"을 assert 한다.
//   - ok_*  : 대조군. 통과해야 정상.
//   - bug_* : 지적한 정확성 문제. 실패하면 문제가 실제로 재현된 것.
// 원본 로직이 무한 루프/패닉에 빠질 수 있으므로 별도 스레드에서 2초 타임아웃으로 실행한다.

use crate::harness::{build, Check};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

const B: i32 = 1;
const W: i32 = -1;

#[derive(Debug, PartialEq, Clone, Copy)]
enum Outcome {
    Ok(bool),
    Err,   // 함수가 Err 반환
    Panic, // 스레드 패닉 (인덱스 범위 초과 등)
    Hang,  // 2초 내 반환 없음 (무한 루프)
}

fn res<E>(r: Result<bool, E>) -> Outcome {
    match r {
        Ok(v) => Outcome::Ok(v),
        Err(_) => Outcome::Err,
    }
}

fn run(stones: Vec<(usize, usize, i32)>, x: usize, y: usize, f: fn(&Check) -> Outcome) -> Outcome {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let c = build(&stones, x, y);
        let o = f(&c);
        let _ = tx.send(o);
    });
    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(o) => o,
        Err(mpsc::RecvTimeoutError::Timeout) => Outcome::Hang,
        Err(mpsc::RecvTimeoutError::Disconnected) => Outcome::Panic,
    }
}

fn win(c: &Check) -> Outcome { res(c.check_win()) }
fn f33(c: &Check) -> Outcome { res(c.check_33()) }
fn f44(c: &Check) -> Outcome { res(c.check_44()) }

/// (x0..=x1, y) 가로줄에 color 돌 배치
fn hline(x0: usize, x1: usize, y: usize, color: i32) -> Vec<(usize, usize, i32)> {
    (x0..=x1).map(|x| (x, y, color)).collect()
}

/// P=(7,7) 에 세로 열린 삼 (7,5),(7,6),P — 3-3 의 두 번째 축으로 사용 (양 끝 (7,4),(7,8) 비어 있음)
fn vertical_open_three() -> Vec<(usize, usize, i32)> {
    vec![(7, 5, B), (7, 6, B), (7, 7, B)]
}

/// P=(7,7) 에 세로 사(四) (7,4),(7,5),(7,6),P
fn vertical_four() -> Vec<(usize, usize, i32)> {
    vec![(7, 4, B), (7, 5, B), (7, 6, B), (7, 7, B)]
}

macro_rules! expect {
    ($name:expr, $got:expr, $want:expr) => {{
        let got = $got;
        println!("[{}] got={:?} want={:?}", $name, got, $want);
        assert_eq!(got, $want, "{}", $name);
    }};
}

// ───────────────────────── 승리 판정 ─────────────────────────

#[test]
fn ok_win_black_exact_five() {
    // 흑 정확히 5목 → 승리
    expect!("흑 5목", run(hline(3, 7, 7, B), 7, 7, win), Outcome::Ok(true));
}

#[test]
fn ok_win_black_overline_not_win() {
    // 흑 6목 → 승리 아님 (렌주 기준 정상)
    expect!("흑 6목", run(hline(2, 7, 7, B), 7, 7, win), Outcome::Ok(false));
}

#[test]
fn ok_win_white_six() {
    // 백 6목 → 승리
    expect!("백 6목", run(hline(2, 7, 7, W), 7, 7, win), Outcome::Ok(true));
}

#[test]
fn bug_win_white_seven_not_win() {
    // 백 7목 → 렌주 기준 승리여야 함. 원본은 5·6목만 승리로 처리.
    expect!("백 7목", run(hline(1, 7, 7, W), 7, 7, win), Outcome::Ok(true));
}

// ───────────────────────── 3-3 ─────────────────────────

#[test]
fn ok_33_two_open_threes() {
    // 가로 _XXP_ + 세로 _XXP_ → 3-3
    let mut s = hline(5, 7, 7, B);
    s.extend(vertical_open_three());
    expect!("열린 삼 2개", run(s, 7, 7, f33), Outcome::Ok(true));
}

#[test]
fn ok_33_blocked_far_end_not_counted() {
    // 가로 O X X P _ (막힌 삼) + 세로 열린 삼 → 3-3 아님
    let mut s = vec![(4, 7, W)];
    s.extend(hline(5, 7, 7, B));
    s.extend(vertical_open_three());
    expect!("먼 쪽이 백으로 막힌 삼", run(s, 7, 7, f33), Outcome::Ok(false));
}

#[test]
fn bug_33_blocked_next_to_placed_stone() {
    // 가로 _ X X P O : 둔 돌 바로 옆이 백 → 막힌 삼. + 세로 열린 삼 → 3-3 아님
    let mut s = hline(5, 7, 7, B);
    s.push((8, 7, W));
    s.extend(vertical_open_three());
    expect!("둔 돌 옆이 백으로 막힌 삼", run(s, 7, 7, f33), Outcome::Ok(false));
}

#[test]
fn bug_33_blocked_by_wall() {
    // 가로 |X X P _ : 왼쪽 벽에 막힌 삼 (x=0,1 흑, P=(2,7)). + 세로 열린 삼 → 3-3 아님
    let s = vec![(0, 7, B), (1, 7, B), (2, 7, B), (2, 5, B), (2, 6, B)];
    expect!("벽에 막힌 삼", run(s, 2, 7, f33), Outcome::Ok(false));
}

#[test]
fn bug_33_two_gaps_x_p_x() {
    // 가로 X _ P _ X : 빈칸 두 개 → 한 수로 열린 사가 될 수 없음 → 삼 아님. + 세로 열린 삼 → 3-3 아님
    let mut s = vec![(5, 7, B), (7, 7, B), (9, 7, B)];
    s.extend(vertical_open_three());
    expect!("X_P_X", run(s, 7, 7, f33), Outcome::Ok(false));
}

#[test]
fn bug_33_cannot_become_open_four() {
    // 가로 O _ X X P _ O : 어느 쪽을 채워도 막힌 사 → 삼 아님. + 세로 열린 삼 → 3-3 아님
    let mut s = vec![(3, 7, W), (9, 7, W)];
    s.extend(hline(5, 7, 7, B));
    s.extend(vertical_open_three());
    expect!("열린 사가 될 수 없는 삼", run(s, 7, 7, f33), Outcome::Ok(false));
}

// ───────────────────────── 4-4 ─────────────────────────

#[test]
fn ok_44_two_fours() {
    // 가로 XXXP + 세로 XXXP → 4-4
    let mut s = hline(4, 7, 7, B);
    s.extend(vertical_four());
    expect!("사 2개", run(s, 7, 7, f44), Outcome::Ok(true));
}

#[test]
fn ok_44_blocked_four_still_counts() {
    // 가로 O X X X P _ (막힌 사도 사) + 세로 사 → 4-4
    let mut s = vec![(3, 7, W)];
    s.extend(hline(4, 7, 7, B));
    s.extend(vertical_four());
    expect!("막힌 사 포함", run(s, 7, 7, f44), Outcome::Ok(true));
}

#[test]
fn bug_44_two_gaps_not_four() {
    // 가로 X _ P _ X X : 한 수로 5목 불가 → 사 아님. + 세로 사 → 4-4 아님
    let mut s = vec![(5, 7, B), (7, 7, B), (9, 7, B), (10, 7, B)];
    s.extend(vertical_four());
    expect!("X_P_XX", run(s, 7, 7, f44), Outcome::Ok(false));
}

// ─────────────── 판 끝(아래/오른쪽 가장자리) 처리 ───────────────

#[test]
fn bug_edge_33_bottom_row() {
    // 세로로 P=(7,12), (7,13), (7,14) 흑 → 아래 방향 탐색이 y=15 로 넘어감. 정상이면 false 반환.
    let s = vec![(7, 12, B), (7, 13, B), (7, 14, B)];
    expect!("3-3 아래 가장자리", run(s, 7, 12, f33), Outcome::Ok(false));
}

#[test]
fn bug_edge_44_bottom_row() {
    let s = vec![(7, 11, B), (7, 12, B), (7, 13, B), (7, 14, B)];
    expect!("4-4 아래 가장자리", run(s, 7, 11, f44), Outcome::Ok(false));
}

#[test]
fn bug_edge_33_bottom_right_corner_row() {
    // 맨 아래 줄 가로로 P=(12,14), (13,14), (14,14) → x=15,y=14 (인덱스 225) 로 넘어감
    let s = vec![(12, 14, B), (13, 14, B), (14, 14, B)];
    expect!("3-3 맨 아래 줄 오른쪽 끝", run(s, 12, 14, f33), Outcome::Ok(false));
}

#[test]
fn bug_edge_33_single_stone_bottom_row() {
    // 빈 판에서 흑 한 개를 맨 아래 줄 (7,14) 에 둠 → 3-3 검사가 곧바로 y=15 로 넘어감
    expect!("흑 1개 맨 아래 줄 3-3", run(vec![(7, 14, B)], 7, 14, f33), Outcome::Ok(false));
}

#[test]
fn bug_edge_44_single_stone_bottom_row() {
    expect!("흑 1개 맨 아래 줄 4-4", run(vec![(7, 14, B)], 7, 14, f44), Outcome::Ok(false));
}

#[test]
fn ok_edge_33_right_column_mid_row() {
    // 대조군: 오른쪽 끝(x=14) 이지만 y<14 → 인덱스가 225 미만이라 정상 종료돼야 함
    let s = vec![(12, 7, B), (13, 7, B), (14, 7, B)];
    expect!("3-3 오른쪽 끝 중간 줄", run(s, 12, 7, f33), Outcome::Ok(false));
}
