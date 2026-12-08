//! Python 바인딩. 판은 1차원(길이 225, 인덱스 = y*15+x) 또는 2차원(board[y][x]) 리스트 모두 받는다.
use omok_rules_core as rules;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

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

/// attacker 가 (x, y) 에 두면 이기는지 한 번 더 확인 (루트 안전장치). 사면 강제 응수 뒤 다음 수로 이어 가고,
/// 삼급 위협이면 방어자의 모든 응수 뒤에 공격자에게 VCT (max_depth, 응수마다 노드 max_nodes) 가 남아야 True
#[pyfunction]
#[pyo3(signature = (board, attacker, x, y, max_depth = 4, max_nodes = 100_000, vcf_depth = 12))]
fn verify_vct_move(py: Python<'_>, board: &Bound<'_, PyAny>, attacker: i32, x: usize, y: usize, max_depth: u32,
                   max_nodes: u32, vcf_depth: u32) -> PyResult<bool> {
    let b = to_board(board)?;
    let att = check_color(attacker)?;
    if x >= rules::SIZE || y >= rules::SIZE {
        return Err(PyValueError::new_err(format!("좌표가 판 밖입니다: ({x}, {y})")));
    }
    Ok(py.detach(|| rules::verify_vct_move(&b, att, x, y, max_depth, max_nodes, vcf_depth)))
}

/// PUCT 탐색 트리 (train/search.py 의 Search 를 Rust 로 옮긴 것). 신경망 평가는 Python 이 한다.
///
/// 쓰는 법: Mcts(board, to_move, ...설정) → 반복 { boards, sides = select(n); evals = 신경망(boards, sides); feed(evals) }
/// - select: 평가할 잎 판들을 bytes (판마다 225 바이트, int8 실제 색 흑 1 / 백 -1 / 빈칸 0) 와 둘 차례 목록으로 준다.
///   루트가 아직 평가 전이면 루트 판 하나만 준다. 판이 없어도 feed 를 불러야 한다
/// - feed: 판마다 float32 226 개 (정책 logit 225 개 + 가치 1 개, 둘 차례 기준, 가치는 -1 ~ 1) 를 이어 붙인 bytes.
///   반환: 끝낸 시뮬레이션 수
#[pyclass(module = "omok_rules")]
struct Mcts {
    tree: rules::mcts::Tree,
}

#[pymethods]
impl Mcts {
    #[new]
    #[pyo3(signature = (board, to_move, *, c_puct = 1.5, fpu_reduction = 0.2, top_k = 30, vcf_nodes = 500,
                        vcf_shallow_depth = 4, vcf_depth = 20, vct_depth = 0, vct_visits = 16.0, vct_nodes = 6_000,
                        vct_vcf_depth = 8, max_collisions = 3, near_radius = 2, near_until_stones = 7))]
    #[allow(clippy::too_many_arguments)]
    fn new(board: &Bound<'_, PyAny>, to_move: i32, c_puct: f64, fpu_reduction: f64, top_k: usize, vcf_nodes: u32,
           vcf_shallow_depth: u32, vcf_depth: u32, vct_depth: u32, vct_visits: f64, vct_nodes: u32, vct_vcf_depth: u32,
           max_collisions: usize, near_radius: i32, near_until_stones: usize) -> PyResult<Self> {
        let b = to_board(board)?;
        let me = check_color(to_move)?;
        let params = rules::mcts::Params {
            c_puct, fpu_reduction, top_k, vcf_nodes, vcf_shallow_depth, vcf_depth, vct_depth, vct_visits, vct_nodes,
            vct_vcf_depth, max_collisions, near_radius, near_until_stones,
        };
        Ok(Mcts { tree: rules::mcts::Tree::new(&b, me, params) })
    }

    /// 루트가 모델 평가를 기다리는지 (첫 select 가 루트 판을 줌)
    #[getter]
    fn root_pending(&self) -> bool {
        self.tree.root_pending()
    }

    /// 루트 확정 결과 (둘 차례 기준 1 / -1 / 0, 미확정이면 None)
    #[getter]
    fn root_proven(&self) -> Option<i8> {
        self.tree.root_proven()
    }

    #[getter]
    fn expanded(&self) -> u64 {
        self.tree.expanded
    }

    #[getter]
    fn vct_calls(&self) -> u64 {
        self.tree.vct_calls
    }

    #[getter]
    fn vct_hits(&self) -> u64 {
        self.tree.vct_hits
    }

    /// 잎을 최대 n 개 모은다 → (판 bytes, 둘 차례 목록)
    fn select<'py>(&mut self, py: Python<'py>, n: usize) -> (Bound<'py, PyBytes>, Vec<i32>) {
        let tree = &mut self.tree;
        let (boards, sides) = py.detach(|| tree.select(n));
        let bytes: Vec<u8> = boards.into_iter().map(|c| c as u8).collect();
        (PyBytes::new(py, &bytes), sides)
    }

    /// select 가 준 판들의 평가 결과를 넣는다 (판마다 float32 226 개, 리틀 엔디언 bytes). 반환: 끝낸 시뮬레이션 수
    fn feed(&mut self, py: Python<'_>, evals: &[u8]) -> PyResult<usize> {
        let want = self.tree.waiting_len() * (rules::CELLS + 1) * 4;
        if evals.len() != want {
            return Err(PyValueError::new_err(format!(
                "evals must be {want} bytes (float32 x 226 per board from select()), got {}", evals.len())));
        }
        let v: Vec<f32> = evals.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let tree = &mut self.tree;
        Ok(py.detach(|| tree.feed(&v)))
    }

    /// Rust 쪽 걸린 시간 (초): dict(vcf, vct, mask, select, feed) — vcf / vct / mask 는 select 안에 포함
    #[getter]
    fn timings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let t = &self.tree.timings;
        let d = PyDict::new(py);
        d.set_item("vcf", t.vcf)?;
        d.set_item("vct", t.vct)?;
        d.set_item("mask", t.mask)?;
        d.set_item("select", t.select)?;
        d.set_item("feed", t.feed)?;
        d.set_item("vcf_cache_hits", self.tree.vcf_cache_hits as f64)?;
        d.set_item("expanded", self.tree.expanded as f64)?;
        Ok(d)
    }

    /// 루트 자식별 통계: dict(proven, win_move, v0, moves, priors, visits, values, dead)
    fn root_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.tree.root_stats();
        let d = PyDict::new(py);
        d.set_item("proven", s.proven)?;
        d.set_item("win_move", s.win_move)?;
        d.set_item("v0", s.v0)?;
        d.set_item("moves", s.moves)?;
        d.set_item("priors", s.priors)?;
        d.set_item("visits", s.visits)?;
        d.set_item("values", s.values)?;
        d.set_item("dead", s.dead)?;
        Ok(d)
    }

    /// 루트 자식마다 확정 수순의 길이 (반 수 단위, search.Search.loss_length 와 같음. 자식이 없으면 0)
    fn loss_lengths(&self) -> Vec<u32> {
        self.tree.loss_lengths()
    }

    /// 지금까지 방문한 루트 수 → 방문 횟수 (진행 표시용)
    fn root_visits(&self) -> Vec<(usize, u64)> {
        let s = self.tree.root_stats();
        s.moves.iter().zip(&s.visits).filter(|(_, &n)| n > 0.0).map(|(&m, &n)| (m, n as u64)).collect()
    }
}

#[pymodule]
fn omok_rules(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Mcts>()?;
    m.add_function(wrap_pyfunction!(win_points, m)?)?;
    m.add_function(wrap_pyfunction!(find_vcf, m)?)?;
    m.add_function(wrap_pyfunction!(find_vct, m)?)?;
    m.add_function(wrap_pyfunction!(verify_vct_move, m)?)?;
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
