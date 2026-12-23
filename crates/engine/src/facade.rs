
use crate::eval::Evaluator;
use crate::learn::select::{with_eval, EvalRun, EvalSpec};
use crate::geometry::Geometry;
use crate::movegen::{generate, perft as perft_gen, ListSink, Move, MoveList, PathMove, PathSink};
use crate::position::{FrisianEnd, Position, Side};
use crate::rules::{
    American, Brazilian, Czech, Diagonal, Giveaway, International, Italian, Numbering, Rules, Russian, Spanish, Thai, Turkish,
    TurkishQc,
};
use crate::search::{search_tt_db_recall, RootLine, SearchInfo, SearchLimits, MATE, MATE_BOUND};
use crate::tt::Tt;
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VariantId {
    Russian,
    Brazilian,
    International,
    American,
    Italian,
    Spanish,
    Czech,
    Thai,
    Turkish,
    #[serde(rename = "turkish-qc", alias = "turkish_qc")]
    TurkishQc,
    Giveaway,
    Frisian,
    Diagonal,
}

impl VariantId {
    pub fn name(&self) -> &'static str {
        match self {
            VariantId::Russian => "russian",
            VariantId::Brazilian => "brazilian",
            VariantId::International => "international",
            VariantId::American => "american",
            VariantId::Italian => "italian",
            VariantId::Spanish => "spanish",
            VariantId::Czech => "czech",
            VariantId::Thai => "thai",
            VariantId::Turkish => "turkish",
            VariantId::TurkishQc => "turkish-qc",
            VariantId::Giveaway => "giveaway",
            VariantId::Frisian => "frisian",
            VariantId::Diagonal => "diagonal",
        }
    }
    pub fn parse(s: &str) -> Option<VariantId> {
        Some(match s {
            "russian" => VariantId::Russian,
            "brazilian" => VariantId::Brazilian,
            "international" => VariantId::International,
            "american" => VariantId::American,
            "italian" => VariantId::Italian,
            "spanish" => VariantId::Spanish,
            "czech" => VariantId::Czech,
            "thai" => VariantId::Thai,
            "turkish" => VariantId::Turkish,
            "turkish-qc" | "turkish_qc" => VariantId::TurkishQc,
            "giveaway" => VariantId::Giveaway,
            "frisian" => VariantId::Frisian,
            "diagonal" => VariantId::Diagonal,
            _ => return None,
        })
    }
    pub fn has_free(&self) -> bool {
        !matches!(self, VariantId::Giveaway | VariantId::Frisian)
    }
    pub fn modes(&self) -> &'static [bool] {
        if self.has_free() {
            &[true, false]
        } else {
            &[true]
        }
    }
    pub fn misere(&self) -> bool {
        matches!(self, VariantId::Giveaway)
    }
}

impl GameConfig {
    pub fn check(&self) -> Result<(), String> {
        if !self.forced_capture && !self.variant.has_free() {
            return Err(format!("{}: режима «взятие необязательно» у этого варианта нет — взятие в нём обязательно", self.variant.name()));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameConfig {
    pub variant: VariantId,
    pub forced_capture: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MoveInfo {
    pub notation: String,
    #[serde(default)]
    pub notation_official: Option<String>,
    pub from: u8,
    pub to: u8,
    pub path: Vec<u8>,
    pub captured: Vec<u8>,
    pub promotes: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BoardInfo {
    pub size: usize,
    pub squares: Vec<u8>,
    #[serde(default)]
    pub numbers: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LineOut {
    #[serde(rename = "move")]
    pub notation: String,
    pub from: u8,
    pub to: u8,
    pub path: Vec<u8>,
    pub score: i32,
    pub mate: Option<i32>,
    pub pv: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wdl: Option<[f32; 3]>,
}

pub fn wdl_for_score(cfg: &GameConfig, score: i32) -> Option<[f32; 3]> {
    let a = crate::learn::registry::active(cfg);
    let (w, _d, l) = crate::learn::wdl::probs(a.wdl.as_ref()?, score);
    let (w, l) = (w as f32, l as f32);
    Some([w, (1.0 - w - l).max(0.0), l])
}

pub fn fill_wdl(cfg: &GameConfig, lines: &mut [LineOut], exact_draw: bool) {
    for l in lines.iter_mut() {
        l.wdl = wdl_for_score(cfg, l.score).map(|w| if exact_draw && l.mate.is_none() && l.score == 0 { [0.0, 1.0, 0.0] } else { w });
    }
}

pub fn mate_plies_r<R: Rules>(score: i32) -> Option<i32> {
    mate_plies(score).map(|m| if R::MISERE { m - m.signum() } else { m })
}

pub fn mate_plies(score: i32) -> Option<i32> {
    if score > MATE_BOUND {
        Some(MATE - score)
    } else if score < -MATE_BOUND {
        Some(-(MATE + score))
    } else {
        None
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchInfoOut {
    pub depth: u32,
    pub score: i32,
    pub nodes: u64,
    pub nps: u64,
    pub time_ms: u64,
    #[serde(default)]
    pub hashfull: u32,
    pub pv: Vec<String>,
    #[serde(default)]
    pub lines: Vec<LineOut>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SearchResultOut {
    pub best_move: Option<String>,
    pub score: i32,
    pub pv: Vec<String>,
    pub depth: u32,
    pub nodes: u64,
    pub time_ms: u64,
    #[serde(default)]
    pub lines: Vec<LineOut>,
    #[serde(default)]
    pub eval_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub early: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hist_dep: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PositionCheck {
    #[serde(default)]
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PosFacts {
    pub canonical: String,
    pub legal: usize,
    pub egdb_exact: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Ongoing,
    WhiteWins,
    BlackWins,
    Draw,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GameStatus {
    pub outcome: Outcome,
    pub reason: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DrawRules {
    #[default]
    Legacy,
    Minsport,
}

impl DrawRules {
    pub fn parse(s: &str) -> Option<DrawRules> {
        match s {
            "legacy" | "default" => Some(DrawRules::Legacy),
            "minsport" | "fshr" => Some(DrawRules::Minsport),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DrawClock {
    pub plies: u32,
    pub limit: u32,
    pub seen: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VariantInfo {
    pub id: VariantId,
    pub name: String,
    pub size: usize,
    pub available: bool,
    #[serde(default = "yes")]
    pub free: bool,
}

fn yes() -> bool {
    true
}

pub fn variants() -> Vec<VariantInfo> {
    use VariantId::*;
    [
        (Russian, "Русские", 8),
        (Brazilian, "Бразильские", 8),
        (International, "Международные", 10),
        (American, "Английские", 8),
        (Italian, "Итальянские", 8),
        (Spanish, "Испанские", 8),
        (Czech, "Чешские", 8),
        (Thai, "Тайские", 8),
        (Turkish, "Турецкие", 8),
        (TurkishQc, "Турецкие (QC)", 8),
        (Giveaway, "Поддавки", 8),
        (Frisian, "Фризские фигур", 10),
        (Diagonal, "Диагональные фигур", 8),
    ]
    .into_iter()
    .map(|(id, name, size)| VariantInfo { id, name: name.into(), size, available: variant_available(id), free: id.has_free() })
    .collect()
}

#[derive(Default)]
pub struct TtHandle(Option<(GameConfig, usize, String, Tt)>, Option<Vec<String>>);

impl TtHandle {
    pub fn new() -> Self {
        TtHandle(None, None)
    }
    fn same_game(&mut self, dfen: &str, history: &[String], on: bool) -> bool {
        let prev = self.1.take();
        if !on {
            return true;
        }
        let cont = prev.is_some_and(|p| p.len() <= history.len() + 1 && p.iter().zip(history.iter().map(String::as_str).chain(std::iter::once(dfen))).all(|(a, b)| a == b));
        self.1 = Some(history.iter().cloned().chain(std::iter::once(dfen.to_string())).collect());
        cont
    }
    fn take(&mut self, cfg: &GameConfig, mb: usize, ev: &str) -> Tt {
        if let Some((c, m, e, t)) = self.0.take() {
            if c == *cfg && m == mb && e == ev {
                return t;
            }
            drop(t);
        }
        Tt::new(mb)
    }
    fn put(&mut self, cfg: &GameConfig, mb: usize, ev: String, t: Tt) {
        self.0 = Some((*cfg, mb, ev, t));
    }
}

pub fn eval_tt_key(spec: &crate::learn::select::EvalSpec) -> String {
    use crate::learn::select::EvalSpec;
    let id = match spec {
        EvalSpec::Simple => 0,
        EvalSpec::File(p) => crate::learn::select::load_cached(p).map_or(0, |l| l.eval_id),
    };
    format!("{spec:?}#{id:08x}")
}

pub fn variant_available(v: VariantId) -> bool {
    board_info(&GameConfig { variant: v, forced_capture: true }).is_ok()
}

type G<R> = <R as Rules>::Geo;

pub(crate) mod imp {
    use super::*;

    pub fn mode_ok<R: Rules>() -> Result<(), String> {
        if R::FRISIAN && !R::FORCED {
            return Err(format!("{}: взятие обязательно, режим free (необязательное взятие) не поддерживается", R::NAME));
        }
        Ok(())
    }

    pub fn parse<R: Rules>(dfen: &str) -> Result<Position<R>, String> {
        mode_ok::<R>()?;
        Position::<R>::from_dfen(dfen)
    }

    pub fn sq_of_bit<R: Rules>(bit: u8) -> u8 {
        let (r, f) = G::<R>::coords(bit as u32);
        (r * G::<R>::N + f) as u8
    }

    fn bits_to_sqs<R: Rules>(mut x: u64) -> Vec<u8> {
        let mut v = vec![];
        while x != 0 {
            v.push(sq_of_bit::<R>(x.trailing_zeros() as u8));
            x &= x - 1;
        }
        v.sort_unstable();
        v
    }

    pub fn number_of<R: Rules>(bit: u32) -> Option<u32> {
        let n = G::<R>::N;
        let mut k = 0;
        let rows: Vec<usize> = match R::NUMBERING {
            Numbering::None => return None,
            Numbering::TopDown => (0..n).rev().collect(),
            Numbering::BottomUpRightToLeft => (0..n).collect(),
        };
        for r in rows {
            let files: Vec<usize> = if R::NUMBERING == Numbering::TopDown { (0..n).collect() } else { (0..n).rev().collect() };
            for f in files {
                if let Some(b) = G::<R>::bit(r, f) {
                    k += 1;
                    if b == bit {
                        return Some(k);
                    }
                }
            }
        }
        None
    }

    pub fn bit_of_number<R: Rules>(num: u32) -> Option<u32> {
        (0..64u32).find(|b| G::<R>::VALID >> b & 1 != 0 && number_of::<R>(*b) == Some(num))
    }

    pub fn numeric_text<R: Rules>(pm: &PathMove, all: &[PathMove]) -> String {
        let sep = if pm.mv.captured != 0 { "x" } else { "-" };
        let num = |b: u8| number_of::<R>(b as u32).map(|n| n.to_string()).unwrap_or_default();
        let ambiguous = pm.mv.captured != 0
            && all.iter().any(|o| o.mv.from == pm.mv.from && o.mv.to == pm.mv.to && o.mv != pm.mv);
        let mut s = num(pm.mv.from);
        if ambiguous {
            for b in &pm.path {
                s.push_str(sep);
                s.push_str(&num(*b));
            }
        } else {
            s.push_str(sep);
            s.push_str(&num(pm.mv.to));
        }
        s
    }

    pub fn notation<R: Rules>(pm: &PathMove, all: &[PathMove]) -> String {
        if R::NUMERIC_NOTATION {
            return numeric_text::<R>(pm, all);
        }
        let sep = if pm.mv.captured != 0 { ":" } else { "-" };
        let mut s = Position::<R>::square_name(pm.mv.from as u32);
        for b in &pm.path {
            s.push_str(sep);
            s.push_str(&Position::<R>::square_name(*b as u32));
        }
        s
    }

    fn parse_token<R: Rules>(s: &str) -> Result<u32, String> {
        let s = s.trim();
        if s.as_bytes().first().is_some_and(|c| c.is_ascii_digit()) {
            let n: u32 = s.parse().map_err(|_| format!("bad square '{s}'"))?;
            return bit_of_number::<R>(n).ok_or_else(|| format!("bad square number '{s}'"));
        }
        Position::<R>::parse_square(s)
    }

    pub fn egdb_max_pieces<R: Rules>() -> u32 {
        crate::egdb::shared::<R>().map_or(0, |d| d.max_pieces())
    }

    pub fn color_mirror_dfen<R: Rules>(dfen: &str) -> Result<Option<String>, String> {
        let p = parse::<R>(dfen)?;
        Ok(crate::recall::color_mirror(&p).map(|m| m.to_dfen()))
    }

    pub fn all_paths<R: Rules>(pos: &Position<R>) -> Vec<PathMove> {
        let mut s = PathSink::default();
        generate(pos, &mut s);
        s.out
    }

    pub fn move_notation<R: Rules>(pos: &Position<R>, mv: &Move) -> String {
        let all = all_paths(pos);
        all.iter()
            .find(|pm| pm.mv == *mv)
            .map(|pm| notation::<R>(pm, &all))
            .unwrap_or_else(|| "?".to_string())
    }

    pub fn start_position<R: Rules>() -> Result<String, String> {
        mode_ok::<R>()?;
        Ok(Position::<R>::start().to_dfen())
    }

    pub fn legal_moves<R: Rules>(dfen: &str) -> Result<Vec<MoveInfo>, String> {
        let pos = parse::<R>(dfen)?;
        let all = all_paths(&pos);
        Ok(all
            .iter()
            .map(|pm| MoveInfo {
                notation: notation::<R>(pm, &all),
                notation_official: if R::NUMBERING != Numbering::None { Some(numeric_text::<R>(pm, &all)) } else { None },
                from: sq_of_bit::<R>(pm.mv.from),
                to: sq_of_bit::<R>(pm.mv.to),
                path: pm.path.iter().map(|b| sq_of_bit::<R>(*b)).collect(),
                captured: bits_to_sqs::<R>(pm.mv.captured),
                promotes: pm.mv.promo,
            })
            .collect())
    }

    pub fn find_move<R: Rules>(pos: &Position<R>, text: &str) -> Result<Move, String> {
        let mut sqs = vec![];
        for part in text.trim().split(|c| c == '-' || c == ':' || c == 'x') {
            sqs.push(parse_token::<R>(part)? as u8);
        }
        if sqs.len() < 2 {
            return Err(format!("bad move notation '{text}'"));
        }
        let all = all_paths(pos);
        let full: Vec<&PathMove> = all
            .iter()
            .filter(|pm| pm.mv.from == sqs[0] && pm.path.len() == sqs.len() - 1 && pm.path[..] == sqs[1..])
            .collect();
        if let Some(pm) = full.first() {
            return Ok(pm.mv);
        }
        let turns = |v: &[u8]| -> Vec<u8> {
            let dir = |a: u8, b: u8| {
                let ((ra, fa), (rb, fb)) = (G::<R>::coords(a as u32), G::<R>::coords(b as u32));
                ((rb as i64 - ra as i64).signum(), (fb as i64 - fa as i64).signum())
            };
            (0..v.len()).filter(|&i| i == 0 || i + 1 == v.len() || dir(v[i - 1], v[i]) != dir(v[i], v[i + 1])).map(|i| v[i]).collect()
        };
        let written = turns(&sqs);
        let fits = |pm: &PathMove| {
            if sqs.len() == 2 {
                return pm.mv.to == sqs[1];
            }
            let route = [&[pm.mv.from][..], &pm.path[..]].concat();
            let mut walk = vec![route[0]];
            for w in route.windows(2) {
                let ((ra, fa), (rb, fb)) = (G::<R>::coords(w[0] as u32), G::<R>::coords(w[1] as u32));
                let (dr, df) = ((rb as i64 - ra as i64).signum(), (fb as i64 - fa as i64).signum());
                let (mut r, mut f, mut jumped) = (ra as i64, fa as i64, false);
                loop {
                    (r, f) = (r + dr, f + df);
                    match G::<R>::bit(r as usize, f as usize) {
                        Some(b) if b as u8 != w[1] => {
                            if pm.mv.captured >> b & 1 != 0 {
                                jumped = true;
                            } else if jumped {
                                walk.push(b as u8);
                            }
                        }
                        _ => break,
                    }
                }
                walk.push(w[1]);
            }
            let mut it = walk.iter();
            sqs.iter().all(|s| it.any(|r| r == s)) && turns(&route) == written
        };
        let mut res: Vec<Move> = vec![];
        for pm in all.iter().filter(|pm| pm.mv.from == sqs[0] && fits(pm)) {
            if !res.contains(&pm.mv) {
                res.push(pm.mv);
            }
        }
        match res.len() {
            1 => Ok(res[0]),
            0 => Err(format!("illegal move '{text}'")),
            _ => Err(format!("ambiguous move '{text}': give the full path")),
        }
    }

    pub fn apply_move<R: Rules>(dfen: &str, text: &str) -> Result<String, String> {
        let pos = parse::<R>(dfen)?;
        let mv = find_move(&pos, text)?;
        Ok(pos.make(&mv).to_dfen())
    }

    pub fn perft<R: Rules>(dfen: &str, depth: u32, dedup: bool) -> Result<u64, String> {
        let pos = parse::<R>(dfen)?;
        Ok(if dedup { perft_gen::<R, true>(&pos, depth) } else { perft_gen::<R, false>(&pos, depth) })
    }

    pub fn perft_divide<R: Rules>(dfen: &str, depth: u32, dedup: bool) -> Result<Vec<(String, u64)>, String> {
        let pos = parse::<R>(dfen)?;
        let mut out = vec![];
        let mut seen: Vec<Move> = vec![];
        let all = all_paths(&pos);
        for pm in all.iter().cloned() {
            if dedup {
                if seen.contains(&pm.mv) {
                    continue;
                }
                seen.push(pm.mv);
            }
            let child = pos.make(&pm.mv);
            let n = if depth <= 1 {
                1
            } else if dedup {
                perft_gen::<R, true>(&child, depth - 1)
            } else {
                perft_gen::<R, false>(&child, depth - 1)
            };
            out.push((notation::<R>(&pm, &all), n));
        }
        Ok(out)
    }

    pub fn board_info<R: Rules>() -> Result<BoardInfo, String> {
        let n = G::<R>::N;
        let mut squares = vec![];
        let mut numbers = vec![];
        for r in 0..n {
            for f in 0..n {
                if let Some(b) = G::<R>::bit(r, f) {
                    squares.push((r * n + f) as u8);
                    if let Some(k) = number_of::<R>(b) {
                        numbers.push(k as u8);
                    }
                }
            }
        }
        Ok(BoardInfo { size: n, squares, numbers })
    }

    pub fn validate_position<R: Rules>(dfen: &str) -> Result<PositionCheck, String> {
        let pos = parse::<R>(dfen).map_err(|e| format!("Неверная запись позиции: {e}"))?;
        let n = G::<R>::N;
        let st = Position::<R>::start();
        let max = st.white.count_ones().max(st.black.count_ones());
        for (name, set, who) in [("белых", pos.white, "белая"), ("чёрных", pos.black, "чёрная")] {
            if set == 0 {
                return Err(format!("У {name} нет ни одной фигуры."));
            }
            if set.count_ones() > max {
                return Err(format!("У {name} {} фигур — больше максимума ({max}) для этого варианта.", set.count_ones()));
            }
            let promo_row = if who == "белая" { n - 1 } else { 0 };
            let mut men = set & !pos.kings;
            while men != 0 {
                let b = men.trailing_zeros();
                men &= men - 1;
                if G::<R>::coords(b).0 == promo_row {
                    return Err(format!(
                        "Простая фигура ({who}) на поле {} стоит на последнем ряду — поставьте сильную фигуру.",
                        Position::<R>::square_name(b)
                    ));
                }
            }
        }
        pos.check_invariants()?;
        Ok(PositionCheck { warnings: unreachable_warnings::<R>(&pos) })
    }

    fn unreachable_warnings<R: Rules>(pos: &Position<R>) -> Vec<String> {
        let n = G::<R>::N;
        let st = Position::<R>::start();
        let row_mask = |row: u32| -> u64 {
            let mut m = 0u64;
            for f in 0..n {
                if let Some(b) = G::<R>::bit(row as _, f) {
                    m |= 1u64 << b;
                }
            }
            m
        };
        let mut out = vec![];
        let sides = [
            ("белых", "чёрных", pos.white, pos.black, st.black, (n - 1) as u32),
            ("чёрных", "белых", pos.black, pos.white, st.white, 0u32),
        ];
        for (who, opp, own, opp_set, opp_start, promo_row) in sides {
            if own & pos.kings == 0 {
                continue;
            }
            let opp_men = opp_set & !pos.kings;
            if opp_set == opp_start && opp_men == opp_set {
                out.push(format!(
                    "У {who} есть сильная фигура, а лагерь {opp} полностью в начальной расстановке: сильной фигуре неоткуда было взяться."
                ));
                continue;
            }
            let promo = row_mask(promo_row);
            if promo != 0 && promo & opp_men == promo && promo & !opp_start == 0 {
                out.push(format!(
                    "У {who} есть сильная фигура, хотя все поля последнего ряда заняты нетронутыми фигурами {opp} на исходных местах."
                ));
            }
        }
        if all_paths(pos).is_empty() {
            let who = if pos.side == Side::White { "белых" } else { "чёрных" };
            out.push(format!("У {who} нет ходов, а очередь их: в настоящей партии она уже окончена."));
        }
        out
    }

    fn fen_square<R: Rules>(bit: u32) -> (u32, String) {
        if R::NUMERIC_NOTATION {
            let k = number_of::<R>(bit).unwrap_or(0);
            (k, k.to_string())
        } else {
            (bit, Position::<R>::square_name(bit))
        }
    }

    pub fn dfen_to_fen<R: Rules>(dfen: &str) -> Result<String, String> {
        let pos = parse::<R>(dfen)?;
        let list = |set: u64| -> String {
            let mut v: Vec<(u32, String)> = vec![];
            let mut x = set;
            while x != 0 {
                let b = x.trailing_zeros();
                x &= x - 1;
                let (key, name) = fen_square::<R>(b);
                v.push((key, if pos.kings >> b & 1 != 0 { format!("K{name}") } else { name }));
            }
            v.sort();
            v.into_iter().map(|(_, s)| s).collect::<Vec<_>>().join(",")
        };
        let mut fen = format!("{}:W{}:B{}", if pos.side == Side::White { "W" } else { "B" }, list(pos.white), list(pos.black));
        if pos.ext != 0 {
            for tok in pos.to_dfen().split_whitespace().skip(2) {
                fen.push(' ');
                fen.push_str(tok);
            }
        }
        Ok(fen)
    }

    pub fn fen_to_dfen<R: Rules>(fen: &str) -> Result<String, String> {
        mode_ok::<R>()?;
        let (s, state) = match fen.trim().split_once(char::is_whitespace) {
            Some((a, b)) if R::FRISIAN => (a, b.trim()),
            _ => (fen.trim(), ""),
        };
        let s = s.trim_end_matches('.');
        let mut parts = s.split(':');
        let side = match parts.next().map(str::trim) {
            Some("W") | Some("w") => Side::White,
            Some("B") | Some("b") => Side::Black,
            _ => return Err("PDN-FEN: строка должна начинаться с W или B (чья очередь), например W:W31-50:B1-20".into()),
        };
        let (mut white, mut black, mut kings) = (0u64, 0u64, 0u64);
        for seg in parts {
            let seg = seg.trim();
            if seg.is_empty() {
                continue;
            }
            let mut chars = seg.chars();
            let first = chars.next().unwrap_or(' ');
            let c = &seg[..first.len_utf8()];
            let rest = chars.as_str();
            let is_white = match c {
                "W" => true,
                "B" => false,
                _ => return Err(format!("PDN-FEN: ожидался цвет W или B, а не '{c}'")),
            };
            for item in rest.split(',') {
                let item = item.trim();
                if item.is_empty() {
                    continue;
                }
                let (king, tok) = match item.strip_prefix('K') {
                    Some(t) => (true, t),
                    None => (false, item),
                };
                let mut bits = vec![];
                match tok.split_once('-') {
                    Some((a, b)) if a.bytes().all(|c| c.is_ascii_digit()) && b.bytes().all(|c| c.is_ascii_digit()) && !a.is_empty() && !b.is_empty() => {
                        let (a, b): (u32, u32) = (a.parse().map_err(|_| "PDN-FEN: плохой диапазон")?, b.parse().map_err(|_| "PDN-FEN: плохой диапазон")?);
                        for k in a..=b {
                            bits.push(bit_of_number::<R>(k).ok_or_else(|| format!("PDN-FEN: нет поля с номером {k}"))?);
                        }
                    }
                    _ => bits.push(parse_token::<R>(tok).map_err(|e| format!("PDN-FEN: {e}"))?),
                }
                for b in bits {
                    let m = 1u64 << b;
                    if (white | black) & m != 0 {
                        return Err(format!("PDN-FEN: поле {} указано дважды", fen_square::<R>(b).1));
                    }
                    if is_white { white |= m } else { black |= m }
                    if king { kings |= m }
                }
            }
        }
        let d = Position::<R>::new(white, black, kings, side).to_dfen();
        if state.is_empty() {
            return Ok(d);
        }
        Ok(Position::<R>::from_dfen(&format!("{d} {state}")).map_err(|e| format!("PDN-FEN: {e}"))?.to_dfen())
    }

    pub fn game_status<R: Rules>(dfen: &str, history: &[String]) -> Result<GameStatus, String> {
        game_status_rules::<R>(dfen, history, false)
    }

    fn quiet_plies<R: Rules>(pos: &Position<R>, history: &[String]) -> Result<u32, String> {
        let men = |p: &Position<R>| (p.white | p.black) & !p.kings;
        let cnt = |p: &Position<R>| (p.white | p.black).count_ones();
        let mut plies = 0u32;
        let mut cur = *pos;
        for h in history.iter().rev() {
            let prev = parse::<R>(h)?;
            if cnt(&prev) != cnt(&cur) || men(&prev) != men(&cur) {
                break;
            }
            plies += 1;
            cur = prev;
        }
        Ok(plies)
    }

    pub fn draw_clock<R: Rules>(dfen: &str, history: &[String]) -> Result<DrawClock, String> {
        let pos = parse::<R>(dfen)?;
        let mut seen = 1;
        for h in history {
            if parse::<R>(h)? == pos {
                seen += 1;
            }
        }
        let plies = if R::DRAW_MOVES > 0 { quiet_plies::<R>(&pos, history)? } else { 0 };
        Ok(DrawClock { plies, limit: 2 * R::DRAW_MOVES, seen })
    }

    fn main_road<R: Rules>() -> u64 {
        if G::<R>::N != 8 {
            return 0;
        }
        ["a1", "b2", "c3", "d4", "e5", "f6", "g7", "h8"]
            .iter()
            .filter_map(|s| Position::<R>::parse_square(s).ok())
            .fold(0u64, |m, b| m | 1u64 << b)
    }

    fn minsport_draw<R: Rules>(pos: &Position<R>, history: &[String]) -> Result<Option<String>, String> {
        let mat = |p: &Position<R>| {
            [(p.white & !p.kings).count_ones(), (p.white & p.kings).count_ones(), (p.black & !p.kings).count_ones(), (p.black & p.kings).count_ones()]
        };
        let m = mat(pos);
        let total: u32 = m.iter().sum();
        let mut span = vec![*pos];
        for h in history.iter().rev() {
            let prev = parse::<R>(h)?;
            if mat(&prev) != m {
                break;
            }
            span.push(prev);
        }
        let road = main_road::<R>();
        for strong in [Side::White, Side::Black] {
            let side_bits = |p: &Position<R>| match strong {
                Side::White => (p.white, p.black),
                Side::Black => (p.black, p.white),
            };
            let (own, opp) = side_bits(pos);
            let lone_king = opp.count_ones() == 1 && opp & pos.kings != 0;
            if !lone_king {
                continue;
            }
            let own_kings = (own & pos.kings).count_ones();
            let own_n = own.count_ones();
            let strong_moves = |cond: &dyn Fn(&Position<R>) -> bool| -> u32 {
                let mut k = 0;
                for i in 0..span.len() - 1 {
                    if !cond(&span[i]) || !cond(&span[i + 1]) {
                        break;
                    }
                    if span[i + 1].side == strong {
                        k += 1;
                    }
                }
                k
            };
            let r3 = own_n == 3 && own_kings == 3 && own & road != 0;
            let r4 = own_n >= 4 && own_kings >= 3;
            if (r3 || r4) && strong_moves(&|_| true) >= 15 {
                let p = if r3 { "6.1.8.3" } else { "6.1.8.4" };
                return Ok(Some(format!("{p}: 15 moves without capturing the lone king")));
            }
            if own_n == 3 && road != 0 {
                let cond = |p: &Position<R>| {
                    let (o, x) = side_bits(p);
                    o & road == 0 && x & road != 0
                };
                if cond(pos) && strong_moves(&cond) >= 5 {
                    return Ok(Some("6.1.8.5: 5 moves against the lone king on the main road".into()));
                }
            }
        }
        if m[1] > 0 && m[3] > 0 {
            let n = match total {
                2..=3 => 5,
                4..=5 => 30,
                6..=7 => 60,
                _ => 0,
            };
            if n > 0 && (span.len() as u32 - 1) >= 2 * n {
                return Ok(Some(format!("6.1.8.6: {n} moves without change of material")));
            }
        }
        let n = match total {
            4..=5 => 15,
            6..=7 => 25,
            _ => 0,
        };
        if n > 0 && quiet_plies::<R>(pos, history)? >= 2 * n {
            return Ok(Some(format!("6.1.8.8: {n} moves by kings only")));
        }
        Ok(None)
    }

    pub fn game_status_rules<R: Rules>(dfen: &str, history: &[String], minsport: bool) -> Result<GameStatus, String> {
        let pos = parse::<R>(dfen)?;
        if R::ONE_V_ONE_DRAW && pos.white.count_ones() == 1 && pos.black.count_ones() == 1 {
            return Ok(GameStatus { outcome: Outcome::Draw, reason: "one piece each".into() });
        }
        let mut l = MoveList::new();
        generate(&pos, &mut ListSink::<true>(&mut l));
        if l.len == 0 {
            let (outcome, who) = match (pos.side, R::MISERE) {
                (Side::White, false) => (Outcome::BlackWins, "white"),
                (Side::Black, false) => (Outcome::WhiteWins, "black"),
                (Side::White, true) => (Outcome::WhiteWins, "white"),
                (Side::Black, true) => (Outcome::BlackWins, "black"),
            };
            let own = if pos.side == Side::White { pos.white } else { pos.black };
            if R::MISERE && own == 0 {
                return Ok(GameStatus { outcome, reason: format!("{who} gave away all pieces") });
            }
            return Ok(GameStatus { outcome, reason: format!("{who} has no legal moves") });
        }
        if R::FRISIAN {
            let cap = l.iter().any(|m| m.captured != 0);
            match pos.frisian_end(true, cap) {
                Some(FrisianEnd::Loss) => {
                    let outcome = if pos.side == Side::White { Outcome::BlackWins } else { Outcome::WhiteWins };
                    return Ok(GameStatus { outcome, reason: "kings on 5 and 46".into() });
                }
                Some(FrisianEnd::SevenMoves) => return Ok(GameStatus { outcome: Outcome::Draw, reason: "seven-move rule".into() }),
                Some(FrisianEnd::OneKingEach) => return Ok(GameStatus { outcome: Outcome::Draw, reason: "one king each".into() }),
                None => {}
            }
        }
        let mut count = 1;
        for h in history {
            if parse::<R>(h)? == pos {
                count += 1;
            }
        }
        if R::REPETITION_DRAW && count >= 3 {
            return Ok(GameStatus { outcome: Outcome::Draw, reason: "threefold repetition".into() });
        }
        if minsport {
            if let Some(reason) = minsport_draw::<R>(&pos, history)? {
                return Ok(GameStatus { outcome: Outcome::Draw, reason });
            }
        } else if R::DRAW_MOVES > 0 {
            let plies = quiet_plies::<R>(&pos, history)?;
            if plies >= 2 * R::DRAW_MOVES {
                return Ok(GameStatus {
                    outcome: Outcome::Draw,
                    reason: format!("{} moves by each side without capture or man move", R::DRAW_MOVES),
                });
            }
        }
        Ok(GameStatus { outcome: Outcome::Ongoing, reason: String::new() })
    }

    pub fn history_risk<R: Rules>(dfen: &str, history: &[String], notation: Option<&str>) -> Result<HistoryRisk, String> {
        history_risk_rules::<R>(dfen, history, notation, false)
    }

    pub fn history_risk_rules<R: Rules>(dfen: &str, history: &[String], notation: Option<&str>, minsport: bool) -> Result<HistoryRisk, String> {
        let pos = parse::<R>(dfen)?;
        let child = match notation {
            Some(n) => parse::<R>(&apply_move::<R>(dfen, n)?)?,
            None => pos,
        };
        let mut cur_repeated = false;
        let mut child_repeats = notation.is_some() && child == pos;
        for h in history {
            let p = parse::<R>(h)?;
            cur_repeated |= p == pos;
            child_repeats |= notation.is_some() && p == child;
        }
        if !R::REPETITION_DRAW {
            (child_repeats, cur_repeated) = (false, false);
        }
        let men = |p: &Position<R>| (p.white | p.black) & !p.kings;
        let cnt = |p: &Position<R>| (p.white | p.black).count_ones();
        let mut plies = 0u32;
        let tail;
        {
            let mut c = pos;
            for h in history.iter().rev() {
                let prev = parse::<R>(h)?;
                if crate::search::clock_between(&prev, &c, 0) == 0 {
                    break;
                }
                plies += 1;
                c = prev;
            }
            tail = plies > 0;
        }
        plies = if R::DRAW_MOVES == 0 || cnt(&pos) != cnt(&child) || men(&pos) != men(&child) { 0 } else { plies + 1 };
        if minsport && crate::search::ms_active::<R>() {
            use crate::search::{clock_between, ms_clocks, ms_nearest, ms_next, ms_road};
            let hist = history.iter().map(|h| parse::<R>(h)).collect::<Result<Vec<_>, _>>()?;
            let road = ms_road::<R>();
            let (q, mc) = ms_clocks(&hist, &pos);
            let (plies_after, draw_plies) = ms_nearest(&child, clock_between(&pos, &child, q), ms_next(&pos, &child, mc, road), road);
            return Ok(HistoryRisk { child_repeats, cur_repeated, plies_after, draw_plies, kings: child.kings != 0, tail });
        }
        Ok(HistoryRisk { child_repeats, cur_repeated, plies_after: plies, draw_plies: 2 * R::DRAW_MOVES, kings: child.kings != 0, tail })
    }

    fn pv_notation<R: Rules>(pos: &Position<R>, pv: &[Move]) -> Vec<String> {
        let mut p = *pos;
        let mut out = vec![];
        for m in pv {
            out.push(move_notation::<R>(&p, m));
            p = p.make(m);
        }
        out
    }

    fn line_out<R: Rules>(pos: &Position<R>, all: &[PathMove], l: &RootLine) -> LineOut {
        let pm = all.iter().find(|pm| pm.mv == l.mv);
        LineOut {
            notation: pm.map(|pm| notation::<R>(pm, all)).unwrap_or_else(|| "?".into()),
            from: sq_of_bit::<R>(l.mv.from),
            to: sq_of_bit::<R>(l.mv.to),
            path: pm.map(|pm| pm.path.iter().map(|b| sq_of_bit::<R>(*b)).collect()).unwrap_or_else(|| vec![sq_of_bit::<R>(l.mv.to)]),
            score: l.score,
            mate: mate_plies_r::<R>(l.score),
            pv: pv_notation(pos, &l.pv),
            wdl: None,
        }
    }

    pub fn facts<R: Rules>(dfen: &str) -> Result<PosFacts, String> {
        let pos = parse::<R>(dfen)?;
        let mut l = MoveList::new();
        generate(&pos, &mut ListSink::<true>(&mut l));
        let egdb_exact = crate::egdb::shared::<R>().is_some_and(|d| pos.occ().count_ones() <= d.max_pieces() && d.probe(&pos).is_some());
        Ok(PosFacts { canonical: pos.to_dfen(), legal: l.len, egdb_exact })
    }

    pub fn children<R: Rules>(dfen: &str) -> Result<Vec<(String, String)>, String> {
        let pos = parse::<R>(dfen)?;
        let all = all_paths(&pos);
        Ok(all.iter().map(|pm| (notation::<R>(pm, &all), pos.make(&pm.mv).to_dfen())).collect())
    }

    pub fn pass_turn<R: Rules>(dfen: &str) -> Result<Option<String>, String> {
        let pos = parse::<R>(dfen)?;
        let q = Position::<R>::with_ext(pos.white, pos.black, pos.kings, pos.side.other(), pos.ext);
        if q.check_invariants().is_err() {
            return Ok(None);
        }
        let mut l = MoveList::new();
        generate(&q, &mut ListSink::<true>(&mut l));
        Ok(if l.len == 0 { None } else { Some(q.to_dfen()) })
    }

    pub fn search<R: Rules>(
        dfen: &str,
        history: &[String],
        limits: &SearchLimits,
        spec: &EvalSpec,
        stop: &AtomicBool,
        on_info: &mut dyn FnMut(&SearchInfoOut, bool),
        tt: &mut Tt,
        seeds: &[RecallSeed],
    ) -> Result<SearchResultOut, String> {
        let pos = parse::<R>(dfen)?;
        let hist: Vec<Position<R>> = history.iter().map(|h| parse::<R>(h)).collect::<Result<_, _>>()?;
        let all = all_paths(&pos);
        let hinted;
        let limits = match limits.root_hint {
            Some((a, b)) => {
                let bits = all.iter().find(|pm| sq_of_bit::<R>(pm.mv.from) == a && sq_of_bit::<R>(pm.mv.to) == b).map(|pm| (pm.mv.from, pm.mv.to));
                hinted = SearchLimits { root_hint: bits, ..limits.clone() };
                &hinted
            }
            None => limits,
        };
        let mut cb = |i: &SearchInfo| {
            on_info(&SearchInfoOut {
                depth: i.depth,
                score: i.score,
                nodes: i.nodes,
                nps: i.nps,
                time_ms: i.time_ms,
                hashfull: i.hashfull,
                pv: pv_notation(&pos, &i.pv),
                lines: i.lines.iter().map(|l| line_out::<R>(&pos, &all, l)).collect(),
            }, i.hist_dep)
        };
        let db = crate::egdb::shared::<R>();
        let (r, eval_id) = with_eval::<R, _>(spec, SearchRun { pos: &pos, hist: &hist, limits, stop, cb: &mut cb, tt, db: db.as_deref(), seeds })?;
        Ok(SearchResultOut {
            eval_id,
            best_move: r.best.map(|m| move_notation::<R>(&pos, &m)),
            score: r.score,
            pv: pv_notation(&pos, &r.pv),
            depth: r.depth,
            nodes: r.nodes,
            time_ms: r.time_ms,
            lines: r.lines.iter().map(|l| line_out::<R>(&pos, &all, l)).collect(),
            early: r.early.map(String::from),
            hist_dep: r.hist_dep,
        })
    }
}

pub const RECALL_PLIES: u32 = 2;
pub const RECALL_MAX_POSITIONS: usize = 200;
pub const RECALL_MIRROR: bool = true;
pub const RECALL_DRAW_BAND: i32 = 10;
pub const RECALL_DB_MARGIN: u32 = 12;

pub fn recall_draw_sensitive(pieces: u32, db_max: u32, score: i32) -> bool {
    db_max > 0 && pieces <= db_max + RECALL_DB_MARGIN && score.abs() <= RECALL_DRAW_BAND
}

#[derive(Clone, Debug, PartialEq)]
pub struct RecallSeed {
    pub dfen: String,
    pub eval_id: u32,
    pub depth: u32,
    pub score: i32,
    pub best: Option<String>,
    pub mirror: bool,
}

thread_local! {
    static RECALL_LAST: std::cell::Cell<Option<crate::recall::RecallSnapshot>> = const { std::cell::Cell::new(None) };
}

pub fn recall_last_stats() -> Option<crate::recall::RecallSnapshot> {
    RECALL_LAST.with(|c| c.take())
}

struct SearchRun<'a, R: Rules> {
    pos: &'a Position<R>,
    hist: &'a [Position<R>],
    limits: &'a SearchLimits,
    stop: &'a AtomicBool,
    cb: &'a mut dyn FnMut(&SearchInfo),
    tt: &'a mut Tt,
    db: Option<&'a crate::egdb::Egdb<R>>,
    seeds: &'a [RecallSeed],
}

impl<'a, R: Rules> EvalRun<R> for SearchRun<'a, R> {
    type Out = (crate::search::SearchResult, u32);
    fn run<E: Evaluator<R>>(self, eval: &E, eval_id: u32) -> Self::Out {
        let mem = crate::recall::Recall::new(self.seeds.len() + 16);
        for s in self.seeds.iter().filter(|s| s.eval_id == eval_id && s.depth > 0) {
            let Ok(p) = Position::<R>::from_dfen(&s.dfen) else { continue };
            let mv = s.best.as_deref().and_then(|n| {
                let src = if s.mirror { crate::recall::color_mirror(&p)? } else { p };
                let all = imp::all_paths(&src);
                let m = all.iter().find(|pm| imp::notation::<R>(pm, &all) == n).map(|pm| (pm.mv.from, pm.mv.to))?;
                if s.mirror { crate::recall::mirror_move(crate::recall::color_tables::<R>()?, m) } else { Some(m) }
            });
            mem.put(&p, crate::recall::RecallEntry { score: s.score, depth: s.depth.min(255) as u8, bound: crate::tt::BOUND_EXACT, mv, nodes: 0, eval_id });
        }
        let rc = crate::recall::RecallCtx { mem: &mem, eval_id, plies: RECALL_PLIES, max_positions: RECALL_MAX_POSITIONS, record: false, mirror: false };
        let rc = (!mem.is_empty()).then_some(&rc);
        let r = search_tt_db_recall(self.pos, self.hist, eval, self.limits, self.stop, self.cb, self.tt, self.db, rc);
        if let Some(rc) = rc {
            RECALL_LAST.with(|c| c.set(Some(rc.mem.snapshot())));
        }
        (r, eval_id)
    }
}

macro_rules! dispatch {
    ($cfg:expr, $f:ident ( $($a:expr),* )) => {
        match ($cfg.variant, $cfg.forced_capture) {
            (VariantId::Russian, true) => imp::$f::<Russian<true>>($($a),*),
            (VariantId::Russian, false) => imp::$f::<Russian<false>>($($a),*),
            (VariantId::Brazilian, true) => imp::$f::<Brazilian<true>>($($a),*),
            (VariantId::Brazilian, false) => imp::$f::<Brazilian<false>>($($a),*),
            (VariantId::International, true) => imp::$f::<International<true>>($($a),*),
            (VariantId::International, false) => imp::$f::<International<false>>($($a),*),
            (VariantId::American, true) => imp::$f::<American<true>>($($a),*),
            (VariantId::American, false) => imp::$f::<American<false>>($($a),*),
            (VariantId::Italian, true) => imp::$f::<Italian<true>>($($a),*),
            (VariantId::Italian, false) => imp::$f::<Italian<false>>($($a),*),
            (VariantId::Spanish, true) => imp::$f::<Spanish<true>>($($a),*),
            (VariantId::Spanish, false) => imp::$f::<Spanish<false>>($($a),*),
            (VariantId::Czech, true) => imp::$f::<Czech<true>>($($a),*),
            (VariantId::Czech, false) => imp::$f::<Czech<false>>($($a),*),
            (VariantId::Thai, true) => imp::$f::<Thai<true>>($($a),*),
            (VariantId::Thai, false) => imp::$f::<Thai<false>>($($a),*),
            (VariantId::Turkish, true) => imp::$f::<Turkish<true>>($($a),*),
            (VariantId::Turkish, false) => imp::$f::<Turkish<false>>($($a),*),
            (VariantId::TurkishQc, true) => imp::$f::<TurkishQc<true>>($($a),*),
            (VariantId::TurkishQc, false) => imp::$f::<TurkishQc<false>>($($a),*),
            (VariantId::Giveaway, _) => imp::$f::<Giveaway<true>>($($a),*),
            (VariantId::Frisian, true) => imp::$f::<$crate::rules::Frisian<true>>($($a),*),
            (VariantId::Frisian, false) => imp::$f::<$crate::rules::Frisian<false>>($($a),*),
            (VariantId::Diagonal, true) => imp::$f::<Diagonal<true>>($($a),*),
            (VariantId::Diagonal, false) => imp::$f::<Diagonal<false>>($($a),*),
        }
    };
}

pub fn color_mirror_dfen(cfg: &GameConfig, dfen: &str) -> Result<Option<String>, String> {
    cfg.check()?;
    dispatch!(cfg, color_mirror_dfen(dfen))
}

pub fn egdb_max_pieces(cfg: &GameConfig) -> u32 {
    dispatch!(cfg, egdb_max_pieces())
}

pub fn start_position(cfg: &GameConfig) -> Result<String, String> {
    cfg.check()?;
    dispatch!(cfg, start_position())
}

pub fn legal_moves(cfg: &GameConfig, dfen: &str) -> Result<Vec<MoveInfo>, String> {
    cfg.check()?;
    dispatch!(cfg, legal_moves(dfen))
}

pub fn apply_move(cfg: &GameConfig, dfen: &str, notation: &str) -> Result<String, String> {
    cfg.check()?;
    dispatch!(cfg, apply_move(dfen, notation))
}

pub fn search(
    cfg: &GameConfig,
    dfen: &str,
    history: &[String],
    limits: &SearchLimits,
    stop: &AtomicBool,
    on_info: &mut dyn FnMut(&SearchInfoOut),
) -> Result<SearchResultOut, String> {
    search_shared(cfg, dfen, history, limits, stop, on_info, &mut TtHandle::new())
}

pub fn search_shared(
    cfg: &GameConfig,
    dfen: &str,
    history: &[String],
    limits: &SearchLimits,
    stop: &AtomicBool,
    on_info: &mut dyn FnMut(&SearchInfoOut),
    handle: &mut TtHandle,
) -> Result<SearchResultOut, String> {
    search_shared_dep(cfg, dfen, history, limits, stop, &mut |i, _| on_info(i), handle)
}

pub fn search_shared_dep(
    cfg: &GameConfig,
    dfen: &str,
    history: &[String],
    limits: &SearchLimits,
    stop: &AtomicBool,
    on_info: &mut dyn FnMut(&SearchInfoOut, bool),
    handle: &mut TtHandle,
) -> Result<SearchResultOut, String> {
    search_shared_dep_recall(cfg, dfen, history, limits, stop, on_info, handle, &[])
}

#[allow(clippy::too_many_arguments)]
pub fn search_shared_dep_recall(
    cfg: &GameConfig,
    dfen: &str,
    history: &[String],
    limits: &SearchLimits,
    stop: &AtomicBool,
    on_info: &mut dyn FnMut(&SearchInfoOut, bool),
    handle: &mut TtHandle,
    seeds: &[RecallSeed],
) -> Result<SearchResultOut, String> {
    cfg.check()?;
    let (spec, rest) = crate::learn::registry::resolve_search(cfg, &limits.opts)?;
    let prm = crate::search::Params::try_parse(&rest).map_err(|e| format!("opts: {e}"))?;
    let lim = SearchLimits { opts: rest, ..limits.clone() };
    let ev_key = eval_tt_key(&spec);
    let had = handle.0.is_some();
    if !handle.same_game(dfen, history, prm.histdep != 0) && had {
        handle.0 = None;
    }
    let mut tt = handle.take(cfg, limits.hash_mb, &ev_key);
    let r = dispatch!(cfg, search(dfen, history, &lim, &spec, stop, on_info, &mut tt, seeds));
    handle.put(cfg, limits.hash_mb, ev_key, tt);
    r
}

pub fn position_facts(cfg: &GameConfig, dfen: &str) -> Result<PosFacts, String> {
    cfg.check()?;
    dispatch!(cfg, facts(dfen))
}

pub fn children(cfg: &GameConfig, dfen: &str) -> Result<Vec<(String, String)>, String> {
    cfg.check()?;
    dispatch!(cfg, children(dfen))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistoryRisk {
    pub child_repeats: bool,
    pub cur_repeated: bool,
    pub plies_after: u32,
    pub draw_plies: u32,
    pub kings: bool,
    pub tail: bool,
}

impl HistoryRisk {
    pub fn draw_near(&self) -> bool {
        self.draw_plies > 0 && self.kings && self.plies_after * 2 >= self.draw_plies
    }
}

pub fn history_risk(cfg: &GameConfig, dfen: &str, history: &[String], notation: Option<&str>) -> Result<HistoryRisk, String> {
    cfg.check()?;
    dispatch!(cfg, history_risk(dfen, history, notation))
}

pub fn draw_rules_of(cfg: &GameConfig, opts: &str) -> DrawRules {
    let on = crate::learn::registry::resolve_search(cfg, opts).ok().and_then(|(_, rest)| crate::search::Params::try_parse(&rest).ok()).is_some_and(|p| p.minsport != 0);
    if on && cfg.variant == VariantId::Russian {
        DrawRules::Minsport
    } else {
        DrawRules::Legacy
    }
}

pub fn history_risk_with(cfg: &GameConfig, dfen: &str, history: &[String], notation: Option<&str>, rules: DrawRules) -> Result<HistoryRisk, String> {
    cfg.check()?;
    let minsport = rules == DrawRules::Minsport && cfg.variant == VariantId::Russian;
    dispatch!(cfg, history_risk_rules(dfen, history, notation, minsport))
}

pub fn pass_turn(cfg: &GameConfig, dfen: &str) -> Result<Option<String>, String> {
    cfg.check()?;
    dispatch!(cfg, pass_turn(dfen))
}

pub fn perft(cfg: &GameConfig, dfen: &str, depth: u32, dedup: bool) -> Result<u64, String> {
    cfg.check()?;
    dispatch!(cfg, perft(dfen, depth, dedup))
}

pub fn perft_divide(cfg: &GameConfig, dfen: &str, depth: u32, dedup: bool) -> Result<Vec<(String, u64)>, String> {
    cfg.check()?;
    dispatch!(cfg, perft_divide(dfen, depth, dedup))
}

pub fn board_info(cfg: &GameConfig) -> Result<BoardInfo, String> {
    cfg.check()?;
    dispatch!(cfg, board_info())
}

pub fn validate_position(cfg: &GameConfig, dfen: &str) -> Result<PositionCheck, String> {
    cfg.check()?;
    dispatch!(cfg, validate_position(dfen))
}

pub fn dfen_to_fen(cfg: &GameConfig, dfen: &str) -> Result<String, String> {
    cfg.check()?;
    dispatch!(cfg, dfen_to_fen(dfen))
}

pub fn fen_to_dfen(cfg: &GameConfig, fen: &str) -> Result<String, String> {
    cfg.check()?;
    dispatch!(cfg, fen_to_dfen(fen))
}

pub fn game_status(cfg: &GameConfig, dfen: &str, history: &[String]) -> Result<GameStatus, String> {
    cfg.check()?;
    dispatch!(cfg, game_status(dfen, history))
}

pub fn game_status_with(cfg: &GameConfig, dfen: &str, history: &[String], rules: DrawRules) -> Result<GameStatus, String> {
    cfg.check()?;
    let minsport = rules == DrawRules::Minsport && cfg.variant == VariantId::Russian;
    dispatch!(cfg, game_status_rules(dfen, history, minsport))
}

pub fn draw_clock(cfg: &GameConfig, dfen: &str, history: &[String]) -> Result<DrawClock, String> {
    cfg.check()?;
    dispatch!(cfg, draw_clock(dfen, history))
}

#[cfg(test)]
mod validate_tests {
    use super::*;

    fn russian() -> GameConfig {
        GameConfig { variant: VariantId::Russian, forced_capture: true }
    }

    #[test]
    fn validate_start_has_no_warnings() {
        let cfg = russian();
        let st = start_position(&cfg).unwrap();
        assert!(validate_position(&cfg, &st).unwrap().warnings.is_empty());
    }

    #[test]
    fn validate_warns_kings_against_untouched_camp() {
        let cfg = russian();
        let d = "w .b.b.b.b/b.b.b.b./.b.b.b.b/......../.W....../......../......../W.......";
        let r = validate_position(&cfg, d).unwrap();
        assert_eq!(r.warnings.len(), 1, "{:?}", r.warnings);
        assert!(r.warnings[0].contains("сильная фигура") && r.warnings[0].contains("начальной расстановке"), "{:?}", r.warnings);
    }

    #[test]
    fn validate_warns_when_side_to_move_has_no_moves() {
        let cfg = russian();
        let d = "w ......../......../......../......../......../..b...../.b....../w.......";
        let r = validate_position(&cfg, d).unwrap();
        assert!(r.warnings.iter().any(|w| w.contains("нет ходов")), "{:?}", r.warnings);
    }
}
