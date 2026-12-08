//! PUCT 탐색 트리 (train/search.py 의 Search 를 옮긴 것). 신경망은 부르는 쪽 (Python) 이 맡는다.
//!
//! 나누는 경계
//! - 이 모듈: 트리, 규칙 (5목 자리 / 강제 막기 / VCF / 트리 안 VCT), MCTS-Solver 전파, 가상 패배 묶음, 정책 마스킹과 상위 K 수
//! - 부르는 쪽: 잎 판 (`select` 가 내준 판들) 을 신경망으로 평가해 판마다 "정책 logit 225 개 + 가치 1 개" 를 `feed` 로 돌려준다.
//!   logit 은 둘 차례 기준 (칸 번호 y*15+x), 가치는 둘 차례 기준 -1 ~ 1. 모델 구조 / 입력 인코딩이 바뀌어도 이 형식만 맞으면 된다.
//! - 수 고르기 (온도 / margin 뽑기, 확정 패배 시 버티는 수) 는 부르는 쪽이 `root_stats` / `loss_lengths` 로 한다 (난수를 그쪽이 가짐)
//!
//! 동작은 search.py 와 같게 맞췄다 (값의 방향, FPU, 가상 패배, 충돌 처리, 상대 VCF / VCT 수순 칸을 후보에 더하기,
//! VCT_VISITS 번 이상 지나간 노드에서 VCT 한 번, 초반 후보 제한, 흑 금수 제외).

use crate::pos::{CellSet, Pos};
use crate::vcf::staged_vcf;
use crate::vct::find_vct_pos;
use crate::{Board, BLACK, CELLS, EMPTY, SIZE};

/// search.Search 의 설정값 (Python 쪽이 그대로 넘긴다)
#[derive(Clone, Debug)]
pub struct Params {
    pub c_puct: f64,
    pub fpu_reduction: f64,
    pub top_k: usize,
    pub vcf_nodes: u32,
    pub vcf_shallow_depth: u32,
    /// VCF 를 공격 수 몇 개까지 볼지 (0 = 안 봄)
    pub vcf_depth: u32,
    /// 트리 안 VCT 의 자유 위협 수 (0 = 안 봄)
    pub vct_depth: u32,
    pub vct_visits: f64,
    pub vct_nodes: u32,
    pub vct_vcf_depth: u32,
    pub max_collisions: usize,
    /// 초반 후보 제한: 돌이 near_until_stones 개보다 적으면 기존 돌에서 near_radius 칸 (체비셰프 거리) 이내만
    pub near_radius: i32,
    pub near_until_stones: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            c_puct: 1.5,
            fpu_reduction: 0.2,
            top_k: 30,
            vcf_nodes: 500,
            vcf_shallow_depth: 4,
            vcf_depth: 20,
            vct_depth: 0,
            vct_visits: 16.0,
            vct_nodes: 6_000,
            vct_vcf_depth: 8,
            max_collisions: 3,
            near_radius: 2,
            near_until_stones: 7,
        }
    }
}

const NONE: u32 = u32::MAX;

struct Node {
    to_move: i32,
    /// 둘 차례 기준 확정 결과: 1 승 / -1 패 / 0 무승부
    proven: Option<i8>,
    win_move: Option<usize>,
    /// VCF / VCT 로 승리 확정된 경우 그 수순의 칸들
    refutation: Vec<usize>,
    /// 상대 5목 자리를 막는 수만 있는 노드 (모델을 부르지 않음)
    forced: bool,
    /// 모델 평가를 기다리는 중
    pending: bool,
    v0: Option<f64>,
    /// 흑 차례일 때 금수 칸
    forbidden: CellSet,
    vct_checked: bool,
    moves: Vec<usize>,
    p: Vec<f64>,
    n: Vec<f64>,
    w: Vec<f64>,
    dead: Vec<bool>,
    children: Vec<u32>,
}

impl Node {
    fn new(to_move: i32) -> Self {
        Node {
            to_move,
            proven: None,
            win_move: None,
            refutation: Vec::new(),
            forced: false,
            pending: false,
            v0: None,
            forbidden: CellSet::default(),
            vct_checked: false,
            moves: Vec::new(),
            p: Vec::new(),
            n: Vec::new(),
            w: Vec::new(),
            dead: Vec::new(),
            children: Vec::new(),
        }
    }

    fn set_children(&mut self, moves: Vec<usize>, priors: Vec<f64>) {
        let k = moves.len();
        self.moves = moves;
        self.p = priors;
        self.n = vec![0.0; k];
        self.w = vec![0.0; k];
        self.dead = vec![false; k];
        self.children = vec![NONE; k];
    }

    fn visits(&self) -> f64 {
        self.n.iter().sum()
    }
}

type Path = Vec<(u32, usize)>;

/// 평가를 기다리는 잎
struct Waiting {
    path: Path,
    leaf: u32,
    /// 둘 수 없는 칸 (돌 / 초반 제한 밖 / 흑 금수)
    illegal: CellSet,
    /// 흑 금수 칸 (흑 차례일 때)
    forbidden: CellSet,
}

pub struct Tree {
    nodes: Vec<Node>,
    pos: Pos,
    pub params: Params,
    /// 규칙으로 만든 노드 수 (search.py 의 expanded)
    pub expanded: u64,
    pub vct_calls: u64,
    pub vct_hits: u64,
    waiting: Vec<Waiting>,
    dropped: Vec<Path>,
    /// 이번 묶음에서 규칙으로 바로 끝난 시뮬레이션 수
    done: usize,
    /// 걸린 시간 (초): 트리 안 VCF / VCT / 잎 마스킹 (금수 / 초반 제한) / select 전체 / feed 전체
    pub timings: Timings,
    /// 트리 안 VCF 결과 (판 해시, 공격자) → 수순. 같은 판이 다른 수순으로 다시 나오면 (전치) 그대로 쓴다
    vcf_cache: std::collections::HashMap<(u64, i32), Option<Vec<usize>>>,
    pub vcf_cache_hits: u64,
}

#[derive(Default, Clone, Debug)]
pub struct Timings {
    pub vcf: f64,
    pub vct: f64,
    pub mask: f64,
    pub select: f64,
    pub feed: f64,
}

/// 결과: 루트 자식별 통계
pub struct RootStats {
    pub proven: Option<i8>,
    pub win_move: Option<usize>,
    pub v0: Option<f64>,
    pub moves: Vec<usize>,
    pub priors: Vec<f64>,
    pub visits: Vec<f64>,
    pub values: Vec<f64>,
    pub dead: Vec<bool>,
}

impl Tree {
    /// board (실제 색) 에서 to_move 차례의 루트를 규칙으로 만든다. 모델 평가가 필요하면 첫 select 가 루트 판을 내준다
    pub fn new(board: &Board, to_move: i32, params: Params) -> Self {
        let mut t = Tree {
            nodes: Vec::new(),
            pos: Pos::new(board),
            params,
            expanded: 0,
            vct_calls: 0,
            vct_hits: 0,
            waiting: Vec::new(),
            dropped: Vec::new(),
            done: 0,
            timings: Timings::default(),
            vcf_cache: std::collections::HashMap::new(),
            vcf_cache_hits: 0,
        };
        t.expand_rules(to_move);
        t
    }

    pub fn root_pending(&self) -> bool {
        self.nodes[0].pending
    }

    /// 마지막 select 가 내준 (평가를 기다리는) 판 수
    pub fn waiting_len(&self) -> usize {
        self.waiting.len()
    }

    pub fn root_proven(&self) -> Option<i8> {
        self.nodes[0].proven
    }

    // ── 규칙 ──

    fn vcf(&mut self, me: i32) -> Option<Vec<usize>> {
        let depth = self.params.vcf_depth;
        if depth == 0 {
            return None;
        }
        let shallow = self.params.vcf_shallow_depth.min(depth);
        let nodes = self.params.vcf_nodes;
        let key = (self.pos.hash, me);
        if let Some(r) = self.vcf_cache.get(&key) {
            self.vcf_cache_hits += 1;
            return r.clone();
        }
        let t = std::time::Instant::now();
        let r = staged_vcf(&mut self.pos, me, shallow, depth, nodes);
        self.timings.vcf += t.elapsed().as_secs_f64();
        self.vcf_cache.insert(key, r.clone());
        r
    }

    /// 지금 판 (me 차례) 의 노드를 규칙만으로 만든다. 확정이면 proven, 강제 수면 forced, 아니면 pending
    fn expand_rules(&mut self, me: i32) -> u32 {
        let mut node = Node::new(me);
        self.expanded += 1;
        if let Some(p) = self.pos.first_win(me) {
            node.proven = Some(1);
            node.win_move = Some(p);
        } else {
            let theirs = self.pos.win_points(-me);
            if !theirs.is_empty() {
                let blocks: Vec<usize> = theirs.iter().copied().filter(|&p| me != BLACK || self.pos.legal(p, BLACK)).collect();
                if theirs.len() >= 2 || blocks.is_empty() {
                    node.proven = Some(-1);
                } else {
                    node.forced = true;
                    node.set_children(blocks, vec![1.0]);
                }
            } else if let Some(seq) = self.vcf(me) {
                node.proven = Some(1);
                node.win_move = Some(seq[0]);
                node.refutation = seq;
            } else {
                node.pending = true;
            }
        }
        self.nodes.push(node);
        (self.nodes.len() - 1) as u32
    }

    /// 지금 판 (잎) 에서 둘 수 없는 칸: 돌, 초반이면 기존 돌에서 먼 칸, 흑이면 금수
    fn illegal_cells(&mut self, me: i32) -> (CellSet, CellSet) {
        let t = std::time::Instant::now();
        let r = self.illegal_cells_inner(me);
        self.timings.mask += t.elapsed().as_secs_f64();
        r
    }

    fn illegal_cells_inner(&self, me: i32) -> (CellSet, CellSet) {
        let mut illegal = CellSet::default();
        let mut forbidden = CellSet::default();
        let stones = (0..CELLS).filter(|&i| self.pos.get(i) != EMPTY).count();
        let early = 0 < stones && stones < self.params.near_until_stones;
        let mut near = CellSet::default();
        if early {
            let (r, n) = (self.params.near_radius, SIZE as i32);
            for i in 0..CELLS {
                if self.pos.get(i) != EMPTY {
                    let (x0, y0) = Pos::xy(i);
                    for y in (y0 - r).max(0)..=(y0 + r).min(n - 1) {
                        for x in (x0 - r).max(0)..=(x0 + r).min(n - 1) {
                            near.insert((y * n + x) as usize);
                        }
                    }
                }
            }
        }
        for i in 0..CELLS {
            if self.pos.get(i) != EMPTY {
                illegal.insert(i);
                continue;
            }
            // 흑 금수 칸은 후보 추가 (add_candidates) 에서도 빼야 해서 따로 기억한다 (search.py: forbidden_points 결과)
            if me == BLACK && self.pos.forbidden_at(i) {
                forbidden.insert(i);
                illegal.insert(i);
            }
            if early && !near.contains(i) {
                illegal.insert(i);
            }
        }
        (illegal, forbidden)
    }

    /// 정책 logit (둘 차례 기준 225 개) → 둘 수 있는 칸 중 확률 상위 top_k (확률 > 0) 와 그 사전 확률 (합 1)
    fn policy(&self, logits: &[f32], illegal: &CellSet) -> (Vec<usize>, Vec<f64>) {
        let mut m = f32::NEG_INFINITY;
        for i in 0..CELLS {
            if !illegal.contains(i) && logits[i] > m {
                m = logits[i];
            }
        }
        if m == f32::NEG_INFINITY || m.is_nan() {
            return (Vec::new(), Vec::new());
        }
        let mut e = [0f32; CELLS];
        let mut sum = 0f32;
        for i in 0..CELLS {
            if !illegal.contains(i) {
                e[i] = (logits[i] - m).exp();
                sum += e[i];
            }
        }
        let mut order: Vec<usize> = (0..CELLS).filter(|&i| !illegal.contains(i)).collect();
        let prob = |i: usize| e[i] / sum;
        order.sort_by(|&a, &b| prob(b).partial_cmp(&prob(a)).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
        let moves: Vec<usize> = order.into_iter().take(self.params.top_k).filter(|&i| prob(i) > 0.0).collect();
        let raw: Vec<f64> = moves.iter().map(|&i| prob(i) as f64).collect();
        let total: f64 = raw.iter().sum();
        (moves, raw.into_iter().map(|p| p / total).collect())
    }

    fn fill(&mut self, id: u32, moves: Vec<usize>, priors: Vec<f64>, v0: f64, forbidden: CellSet) {
        let node = &mut self.nodes[id as usize];
        node.pending = false;
        node.v0 = Some(v0);
        node.forbidden = forbidden;
        if moves.is_empty() {
            node.proven = Some(0); // 둘 곳이 없음
        } else {
            node.set_children(moves, priors);
        }
    }

    // ── 트리 ──

    fn select_child(&self, id: u32) -> usize {
        let node = &self.nodes[id as usize];
        let n = node.visits();
        let wsum: f64 = node.w.iter().sum();
        let q_node = match node.v0 {
            Some(v0) => (v0 + wsum) / (n + 1.0),
            None => if n != 0.0 { wsum / n } else { 0.0 },
        };
        let sq = (n + 1.0).sqrt();
        let mut best = (f64::NEG_INFINITY, 0usize);
        let mut first = true;
        for k in 0..node.moves.len() {
            let score = if node.dead[k] {
                f64::NEG_INFINITY
            } else {
                let q = if node.n[k] > 0.0 { node.w[k] / node.n[k].max(1.0) } else { q_node - self.params.fpu_reduction };
                q + self.params.c_puct * node.p[k] * sq / (1.0 + node.n[k])
            };
            // np.argmax: 가장 큰 값의 첫 번째 (전부 -inf 면 0 번)
            if first || score > best.0 {
                best = (score, k);
                first = false;
            }
        }
        best.1
    }

    /// 상대 승리 수순의 칸을 노드의 후보로 추가 (이미 있거나 둘 수 없는 칸 제외). 사전 확률은 기존 최솟값.
    /// 지금 판이 그 노드의 판이어야 한다
    fn add_candidates(&mut self, id: u32, cells: &[usize]) {
        let node = &self.nodes[id as usize];
        let mut seen = CellSet::default();
        let mut new = Vec::new();
        for &p in cells {
            if seen.contains(p) {
                continue;
            }
            seen.insert(p);
            if !node.moves.contains(&p) && !node.forbidden.contains(p) && self.pos.get(p) == EMPTY {
                new.push(p);
            }
        }
        if new.is_empty() {
            return;
        }
        let node = &mut self.nodes[id as usize];
        let pmin = node.p.iter().copied().fold(f64::INFINITY, f64::min);
        for p in new {
            node.moves.push(p);
            node.children.push(NONE);
            node.p.push(pmin);
            node.n.push(0.0);
            node.w.push(0.0);
            node.dead.push(false);
        }
    }

    /// 루트에서 잎까지 한 번 내려간다 (지나간 수에 가상 패배). self.pos 는 잎의 판이 된 채로 돌아온다 (undo 로 되돌림).
    /// 반환: (지나간 (노드, 자식 번호) 들, 도착한 노드 — pending 이거나 proven, 이미 평가 대기 중인 잎에 닿으면 None)
    fn descend(&mut self) -> (Path, Option<u32>) {
        let mut path: Path = Vec::new();
        let mut id = 0u32;
        loop {
            let node = &self.nodes[id as usize];
            if node.proven.is_some() || node.pending {
                break;
            }
            if !path.is_empty() && self.params.vct_depth > 0 && !node.vct_checked && !node.forced
                && node.visits() >= self.params.vct_visits {
                let to_move = node.to_move;
                self.nodes[id as usize].vct_checked = true;
                self.vct_calls += 1;
                let p = &self.params;
                let t = std::time::Instant::now();
                let found = find_vct_pos(&mut self.pos, to_move, p.vct_depth, p.vct_nodes, p.vct_vcf_depth);
                self.timings.vct += t.elapsed().as_secs_f64();
                if let Some(seq) = found {
                    // 둘 차례의 승리 확정. 부모의 후보에 그 수순의 칸을 더한다 (상대 VCF 반박과 같은 처리)
                    self.vct_hits += 1;
                    let node = &mut self.nodes[id as usize];
                    node.proven = Some(1);
                    node.win_move = Some(seq[0]);
                    node.refutation = seq.clone();
                    let (parent, k) = *path.last().unwrap();
                    let par = &self.nodes[parent as usize];
                    if !par.forced {
                        let (mv, color) = (par.moves[k], par.to_move);
                        self.pos.take(mv);
                        self.add_candidates(parent, &seq);
                        self.pos.put(mv, color);
                    }
                    break;
                }
            }
            let k = self.select_child(id);
            let node = &self.nodes[id as usize];
            let (mv, child, to_move, forced) = (node.moves[k], node.children[k], node.to_move, node.forced);
            if child != NONE && self.nodes[child as usize].pending {
                return (path, None);
            }
            path.push((id, k));
            let node = &mut self.nodes[id as usize];
            node.n[k] += 1.0; // 가상 패배: 이번 묶음의 다음 내려가기가 다른 갈래로 가게
            node.w[k] -= 1.0;
            self.pos.put(mv, to_move);
            let child = if child == NONE {
                let c = self.expand_rules(-to_move);
                self.nodes[id as usize].children[k] = c;
                if !self.nodes[c as usize].refutation.is_empty() && !forced {
                    // 이 수는 상대 VCF 로 반박됨 → 그 수순의 칸을 후보로
                    let cells = self.nodes[c as usize].refutation.clone();
                    self.pos.take(mv);
                    self.add_candidates(id, &cells);
                    self.pos.put(mv, to_move);
                }
                c
            } else {
                child
            };
            id = child;
        }
        (path, Some(id))
    }

    fn undo(&mut self, path: &Path) {
        for &(parent, k) in path.iter().rev() {
            let mv = self.nodes[parent as usize].moves[k];
            self.pos.take(mv);
        }
    }

    /// 잎의 값 v (잎에서 둘 차례 기준) 를 루트까지 올린다. 가상 패배를 실제 값으로 바꾸고, 확정 결과를 전파
    fn backup(&mut self, path: &Path, mut v: f64) {
        for &(parent, k) in path.iter().rev() {
            v = -v;
            let child = self.nodes[parent as usize].children[k];
            let child_proven = self.nodes[child as usize].proven;
            let node = &mut self.nodes[parent as usize];
            node.w[k] += 1.0 + v; // 방문 횟수는 내려갈 때 이미 올렸다
            if node.proven.is_none() {
                match child_proven {
                    Some(-1) => {
                        // 이 수를 두면 상대 패배 확정
                        node.proven = Some(1);
                        node.win_move = Some(node.moves[k]);
                    }
                    Some(1) if !node.dead[k] => {
                        node.dead[k] = true;
                        if node.dead.iter().all(|&d| d) {
                            // 강제 노드면 엄밀한 패배 확정. 모델 노드면 "살펴본 후보 전부가 확정 패배" (탐색에서는 패배로 취급)
                            node.proven = Some(-1);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(p) = node.proven {
                v = p as f64;
            }
        }
    }

    /// 잎을 최대 n 개 모은다. 평가가 필요한 잎 판들 (실제 색, 판마다 225 칸) 과 그 둘 차례를 돌려준다.
    /// 규칙으로 확정된 잎은 바로 값을 올린다. 루트가 아직 평가 전이면 루트 판 하나만 내준다.
    /// 다음에 반드시 feed 를 불러야 한다 (평가할 판이 없어도)
    pub fn select(&mut self, n: usize) -> (Vec<i8>, Vec<i32>) {
        let t = std::time::Instant::now();
        let r = self.select_inner(n);
        self.timings.select += t.elapsed().as_secs_f64();
        r
    }

    fn select_inner(&mut self, n: usize) -> (Vec<i8>, Vec<i32>) {
        self.waiting.clear();
        self.dropped.clear();
        self.done = 0;
        let mut boards: Vec<i8> = Vec::new();
        let mut sides = Vec::new();
        if self.nodes[0].pending {
            let me = self.nodes[0].to_move;
            let (illegal, forbidden) = self.illegal_cells(me);
            self.waiting.push(Waiting { path: Vec::new(), leaf: 0, illegal, forbidden });
            boards.extend(self.pos.cells.iter().map(|&c| c as i8));
            sides.push(me);
            return (boards, sides);
        }
        while self.done + self.waiting.len() < n && self.dropped.len() < self.params.max_collisions
            && self.nodes[0].proven.is_none() {
            let (path, leaf) = self.descend();
            match leaf {
                None => self.dropped.push(path.clone()), // 충돌: 가상 패배는 묶음이 끝날 때까지 남겨 둔다
                Some(id) if self.nodes[id as usize].pending => {
                    let me = self.nodes[id as usize].to_move;
                    let (illegal, forbidden) = self.illegal_cells(me);
                    boards.extend(self.pos.cells.iter().map(|&c| c as i8));
                    sides.push(me);
                    self.waiting.push(Waiting { path: path.clone(), leaf: id, illegal, forbidden });
                }
                Some(id) => {
                    let v = self.nodes[id as usize].proven.unwrap() as f64;
                    self.backup(&path, v);
                    self.done += 1;
                }
            }
            self.undo(&path);
        }
        (boards, sides)
    }

    /// select 가 내준 판들의 평가 결과 (판마다 logit 225 개 + 가치 1 개, 둘 차례 기준) 를 넣고 값을 올린다.
    /// 반환: 이번 묶음에서 끝낸 시뮬레이션 수 (루트 평가는 세지 않음)
    pub fn feed(&mut self, evals: &[f32]) -> usize {
        let t = std::time::Instant::now();
        let r = self.feed_inner(evals);
        self.timings.feed += t.elapsed().as_secs_f64();
        r
    }

    fn feed_inner(&mut self, evals: &[f32]) -> usize {
        const ROW: usize = CELLS + 1;
        assert_eq!(evals.len(), self.waiting.len() * ROW, "평가 결과 크기가 select 가 내준 판 수와 다름");
        let waiting = std::mem::take(&mut self.waiting);
        let mut done = self.done;
        for (i, w) in waiting.iter().enumerate() {
            let row = &evals[i * ROW..(i + 1) * ROW];
            let (moves, priors) = self.policy(&row[..CELLS], &w.illegal);
            self.fill(w.leaf, moves, priors, row[CELLS] as f64, w.forbidden);
            let node = &self.nodes[w.leaf as usize];
            let v = node.proven.map_or(node.v0.unwrap(), |p| p as f64);
            self.backup(&w.path, v);
            if !w.path.is_empty() {
                done += 1;
            }
        }
        for path in std::mem::take(&mut self.dropped) {
            for (parent, k) in path {
                let node = &mut self.nodes[parent as usize];
                node.n[k] -= 1.0;
                node.w[k] += 1.0;
            }
        }
        self.done = 0;
        done
    }

    pub fn root_stats(&self) -> RootStats {
        let r = &self.nodes[0];
        RootStats {
            proven: r.proven,
            win_move: r.win_move,
            v0: r.v0,
            moves: r.moves.clone(),
            priors: r.p.clone(),
            visits: r.n.clone(),
            values: r.w.clone(),
            dead: r.dead.clone(),
        }
    }

    /// 루트 자식마다 확정 수순의 길이 (search.Search.loss_length, 자식이 없으면 0)
    pub fn loss_lengths(&self) -> Vec<u32> {
        let mut memo: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        self.nodes[0].children.iter().map(|&c| if c == NONE { 0 } else { self.loss_length(c, &mut memo) }).collect()
    }

    fn loss_length(&self, id: u32, memo: &mut std::collections::HashMap<u32, u32>) -> u32 {
        if let Some(&v) = memo.get(&id) {
            return v;
        }
        memo.insert(id, 0);
        let node = &self.nodes[id as usize];
        let n = match node.proven {
            Some(1) => {
                if !node.refutation.is_empty() {
                    node.refutation.len() as u32
                } else if let Some(k) = node.win_move.and_then(|m| node.moves.iter().position(|&x| x == m)) {
                    let c = node.children[k];
                    if c != NONE && self.nodes[c as usize].proven == Some(-1) { 1 + self.loss_length(c, memo) } else { 1 }
                } else {
                    1
                }
            }
            Some(-1) => {
                let lens: Vec<u32> = node.children.iter()
                    .filter(|&&c| c != NONE && self.nodes[c as usize].proven == Some(1))
                    .map(|&c| self.loss_length(c, memo))
                    .collect();
                lens.iter().max().map_or(2, |m| 1 + m)
            }
            _ => 0,
        };
        memo.insert(id, n);
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WHITE;

    /// 모든 칸 logit 0, 가치 0 인 평가기로 n 회 탐색
    fn run(b: &Board, me: i32, sims: usize, params: Params) -> Tree {
        let mut t = Tree::new(b, me, params);
        let mut done = 0;
        let mut guard = 0;
        while t.root_proven().is_none() && done < sims && guard < 10 * sims {
            let (boards, sides) = t.select(8);
            assert_eq!(boards.len(), sides.len() * CELLS);
            let evals = vec![0f32; sides.len() * (CELLS + 1)];
            done += t.feed(&evals);
            guard += 1;
        }
        t
    }

    #[test]
    fn finds_vcf_at_root_without_model() {
        // 백 열린 삼 → 루트가 VCF 로 바로 승리 확정 (모델 평가 없이)
        let mut b = Board::empty();
        for x in 5..8 {
            b.set(x, 7, WHITE);
        }
        b.set(7, 8, BLACK);
        b.set(8, 9, BLACK);
        let t = Tree::new(&b, WHITE, Params::default());
        assert!(!t.root_pending());
        assert_eq!(t.root_proven(), Some(1));
    }

    #[test]
    fn search_runs_and_respects_rules() {
        // 흑 차례, 흑 금수 칸은 후보에 없어야 함
        let mut b = Board::empty();
        for &(x, y, c) in &[(7, 7, BLACK), (8, 7, BLACK), (7, 8, BLACK), (7, 9, WHITE), (6, 6, WHITE), (9, 9, WHITE), (5, 9, BLACK), (10, 10, WHITE)] {
            b.set(x, y, c);
        }
        let t = run(&b, BLACK, 400, Params { vct_depth: 4, ..Params::default() });
        let s = t.root_stats();
        assert!(!s.moves.is_empty());
        let forb = crate::forbidden_points(&b);
        for &m in &s.moves {
            assert_eq!(b.as_slice()[m], EMPTY);
            assert!(!forb.contains(&(m % SIZE, m / SIZE)), "forbidden move {m} in candidates");
        }
        let total: f64 = s.visits.iter().sum();
        assert!(total >= 300.0, "visits {total}");
        assert_eq!(t.loss_lengths().len(), s.moves.len());
    }

    #[test]
    fn early_game_candidates_stay_near_stones() {
        let mut b = Board::empty();
        b.set(7, 7, BLACK);
        let t = run(&b, WHITE, 50, Params::default());
        for &m in &t.root_stats().moves {
            let (x, y) = ((m % SIZE) as i32, (m / SIZE) as i32);
            assert!((x - 7).abs() <= 2 && (y - 7).abs() <= 2, "move {m} too far");
        }
    }
}
