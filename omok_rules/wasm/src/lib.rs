// 시각화용 wasm 바인딩. 함수 이름은 원본 blom-logic 과 맞춤 (+ check_overline, is_forbidden).
use omok_rules_core as rules;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Check {
    board: rules::Board,
    x: usize,
    y: usize,
}

fn js(e: rules::RuleError) -> JsError {
    JsError::new(&e.to_string())
}

#[wasm_bindgen]
pub fn init_obj(board: &[i32], x: usize, y: usize) -> Result<Check, JsError> {
    if x >= rules::SIZE || y >= rules::SIZE {
        return Err(js(rules::RuleError::OutOfRange));
    }
    let board = rules::Board::from_slice(board).map_err(js)?;
    Ok(Check { board, x, y })
}

#[wasm_bindgen]
pub fn check_win(c: &Check) -> Result<bool, JsError> {
    rules::check_win(&c.board, c.x, c.y).map_err(js)
}

#[wasm_bindgen]
pub fn check_33(c: &Check) -> Result<bool, JsError> {
    rules::check_33(&c.board, c.x, c.y).map_err(js)
}

#[wasm_bindgen]
pub fn check_44(c: &Check) -> Result<bool, JsError> {
    rules::check_44(&c.board, c.x, c.y).map_err(js)
}

#[wasm_bindgen]
pub fn check_overline(c: &Check) -> Result<bool, JsError> {
    rules::check_overline(&c.board, c.x, c.y).map_err(js)
}

#[wasm_bindgen]
pub fn is_forbidden(c: &Check) -> Result<bool, JsError> {
    rules::is_forbidden(&c.board, c.x, c.y).map_err(js)
}
