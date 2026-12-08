//! Python 바인딩. 판은 1차원(길이 225, 인덱스 = y*15+x) 또는 2차원(board[y][x]) 리스트 모두 받는다.
use omok_rules_core as rules;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn to_board(board: &Bound<'_, PyAny>) -> PyResult<rules::Board> {
    let flat: Vec<i32> = if let Ok(v) = board.extract::<Vec<i32>>() {
        v
    } else if let Ok(rows) = board.extract::<Vec<Vec<i32>>>() {
        if rows.len() != rules::SIZE || rows.iter().any(|r| r.len() != rules::SIZE) {
            return Err(PyValueError::new_err("2D board must be 15x15"));
        }
        rows.concat()
    } else {
        return Err(PyValueError::new_err("board must be a list of 225 ints or a 15x15 list"));
    };
    rules::Board::from_slice(&flat).map_err(err)
}

fn err(e: rules::RuleError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// (x, y) 의 돌로 승리했는지. 흑: 정확히 5목, 백: 5목 이상.
#[pyfunction]
fn check_win(board: &Bound<'_, PyAny>, x: usize, y: usize) -> PyResult<bool> {
    rules::check_win(&to_board(board)?, x, y).map_err(err)
}

/// 흑 3-3 패턴인지 (백이면 False)
#[pyfunction]
fn check_33(board: &Bound<'_, PyAny>, x: usize, y: usize) -> PyResult<bool> {
    rules::check_33(&to_board(board)?, x, y).map_err(err)
}

/// 흑 4-4 패턴인지 (한 줄 4-4 포함, 백이면 False)
#[pyfunction]
fn check_44(board: &Bound<'_, PyAny>, x: usize, y: usize) -> PyResult<bool> {
    rules::check_44(&to_board(board)?, x, y).map_err(err)
}

/// 흑 장목(6목 이상)인지 (백이면 False)
#[pyfunction]
fn check_overline(board: &Bound<'_, PyAny>, x: usize, y: usize) -> PyResult<bool> {
    rules::check_overline(&to_board(board)?, x, y).map_err(err)
}

/// 흑 금수인지: 장목 / 4-4 / 3-3 중 하나이고 5목이 아님 (백이면 False)
#[pyfunction]
fn is_forbidden(board: &Bound<'_, PyAny>, x: usize, y: usize) -> PyResult<bool> {
    rules::is_forbidden(&to_board(board)?, x, y).map_err(err)
}

/// 흑이 두면 금수인 빈칸 전체 [(x, y), ...] (장목 / 4-4 / 3-3, 5목이 되는 칸은 제외). y*15+x 오름차순.
/// 빈칸마다 흑을 놓고 is_forbidden 을 부르는 것과 결과가 같고, 판을 한 번만 넘기므로 훨씬 빠르다.
#[pyfunction]
fn forbidden_points(board: &Bound<'_, PyAny>) -> PyResult<Vec<(usize, usize)>> {
    Ok(rules::forbidden_points(&to_board(board)?))
}

fn check_color(color: i32) -> PyResult<i32> {
    if color == rules::BLACK || color == rules::WHITE {
        Ok(color)
    } else {
        Err(PyValueError::new_err("color must be 1 (black) or -1 (white)"))
    }
}

/// color 가 한 수에 이길 수 있는 칸 [(x, y), ...] (흑은 정확히 5목, 백은 5목 이상)
#[pyfunction]
fn win_points(board: &Bound<'_, PyAny>, color: i32) -> PyResult<Vec<(usize, usize)>> {
    Ok(rules::win_points(&to_board(board)?, check_color(color)?))
}

/// attacker 차례의 VCF 수순 [(x, y), ...] (짝수 번째 = 공격, 홀수 번째 = 강제 방어). 없으면 None.
#[pyfunction]
#[pyo3(signature = (board, attacker, max_depth = 20, max_nodes = 200_000))]
fn find_vcf(py: Python<'_>, board: &Bound<'_, PyAny>, attacker: i32, max_depth: u32, max_nodes: u32)
    -> PyResult<Option<Vec<(usize, usize)>>> {
    let b = to_board(board)?;
    let att = check_color(attacker)?;
    Ok(py.detach(|| rules::find_vcf(&b, att, max_depth, max_nodes)))
}

/// attacker 차례의 VCT 수순 [(x, y), ...] (짝수 = 공격, 홀수 = 방어 응수 중 하나). 없으면 None.
/// max_depth: 자유 위협 수 상한 (0 = VCF 만), max_nodes: VCT + 내부 VCF 노드 합 상한, vcf_depth: 내부 VCF 깊이
#[pyfunction]
#[pyo3(signature = (board, attacker, max_depth = 4, max_nodes = 100_000, vcf_depth = 12))]
fn find_vct(py: Python<'_>, board: &Bound<'_, PyAny>, attacker: i32, max_depth: u32, max_nodes: u32, vcf_depth: u32)
    -> PyResult<Option<Vec<(usize, usize)>>> {
    let b = to_board(board)?;
    let att = check_color(attacker)?;
    Ok(py.detach(|| rules::find_vct(&b, att, max_depth, max_nodes, vcf_depth)))
}

#[pymodule]
fn omok_rules(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(win_points, m)?)?;
    m.add_function(wrap_pyfunction!(find_vcf, m)?)?;
    m.add_function(wrap_pyfunction!(find_vct, m)?)?;
    m.add("BLACK", rules::BLACK)?;
    m.add("WHITE", rules::WHITE)?;
    m.add("EMPTY", rules::EMPTY)?;
    m.add("SIZE", rules::SIZE)?;
    m.add_function(wrap_pyfunction!(check_win, m)?)?;
    m.add_function(wrap_pyfunction!(check_33, m)?)?;
    m.add_function(wrap_pyfunction!(check_44, m)?)?;
    m.add_function(wrap_pyfunction!(check_overline, m)?)?;
    m.add_function(wrap_pyfunction!(is_forbidden, m)?)?;
    m.add_function(wrap_pyfunction!(forbidden_points, m)?)?;
    Ok(())
}
