
use super::format::{EndReason, Game};
use crate::egdb::Egdb;
use crate::geometry::Geometry;
use crate::movegen::{generate, ListSink, Move, MoveList};
use crate::position::{FrisianEnd, Position, Side};
use crate::rules::Rules;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    pub result_stm: i8,
    pub score: i16,
    pub depth: u8,
    pub ply: u16,
    pub egdb: Option<i8>,
    pub pieces: u8,
}

pub const MATE_SKIP: i32 = 29000;

pub fn start_position<R: Rules>(g: &Game) -> Result<Position<R>, String> {
    let Some(s) = g.start else { return Ok(Position::<R>::start()) };
    let valid = <R::Geo as Geometry>::VALID;
    let occ = s.white | s.black;
    if s.side > 1 || s.white & s.black != 0 || s.kings & !occ != 0 || occ & !valid != 0 {
        return Err("недопустимая стартовая позиция".into());
    }
    Ok(Position::<R>::new(s.white, s.black, s.kings, if s.side == 0 { Side::White } else { Side::Black }))
}

pub fn legal<R: Rules>(pos: &Position<R>) -> MoveList {
    let mut l = MoveList::new();
    generate(pos, &mut ListSink::<true>(&mut l));
    l
}

pub(crate) fn frisian_rule_end<R: Rules>(pos: &Position<R>) -> Option<FrisianEnd> {
    if !R::FRISIAN {
        return None;
    }
    pos.frisian_end(true, crate::search::side_has_capture(pos))
}

pub fn move_index(list: &[Move], mv: &Move) -> Option<u8> {
    let mut idx = 0u32;
    for m in list {
        if m == mv {
            return u8::try_from(idx).ok();
        }
        if m.from == mv.from && m.to == mv.to {
            idx += 1;
        }
    }
    None
}

pub fn replay<R: Rules>(g: &Game, mut f: impl FnMut(usize, &Position<R>, &Move, &super::format::PlyRec)) -> Result<Position<R>, String> {
    let mut pos = start_position::<R>(g)?;
    for (i, p) in g.plies.iter().enumerate() {
        let list = legal::<R>(&pos);
        let mut k = p.idx as u32;
        let mut found = None;
        for m in list.iter() {
            if m.from == p.from && m.to == p.to {
                if k == 0 {
                    found = Some(*m);
                    break;
                }
                k -= 1;
            }
        }
        let mv = found.ok_or_else(|| format!("полуход {i}: нелегальный ход {}-{}#{}", p.from, p.to, p.idx))?;
        f(i, &pos, &mv, p);
        pos = pos.make(&mv);
    }
    if g.reason == EndReason::NoMoves {
        let stm_white = if pos.side == Side::White { 1 } else { -1 };
        let want = if R::MISERE { stm_white } else { -stm_white };
        let ended = legal::<R>(&pos).len == 0 || (R::FRISIAN && frisian_rule_end(&pos) == Some(FrisianEnd::Loss));
        if !ended || g.result != want {
            return Err("причина «нет ходов» не соответствует конечной позиции".into());
        }
    }
    Ok(pos)
}

pub fn for_each_sample<R: Rules>(
    g: &Game,
    egdb: Option<&Egdb<R>>,
    f: impl FnMut(&Position<R>, &Sample),
) -> Result<(), String> {
    for_each_sample_with::<R>(g, egdb, SampleFilter::default(), f)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleFilter {
    pub opp_threat: bool,
}

pub fn opp_threat<R: Rules>(pos: &Position<R>) -> bool {
    let other = if pos.side == Side::White { Side::Black } else { Side::White };
    let flipped = Position::<R>::new(pos.white, pos.black, pos.kings, other);
    legal::<R>(&flipped).iter().any(|m| m.is_capture())
}

pub fn for_each_sample_with<R: Rules>(
    g: &Game,
    egdb: Option<&Egdb<R>>,
    filter: SampleFilter,
    mut f: impl FnMut(&Position<R>, &Sample),
) -> Result<(), String> {
    replay::<R>(g, |i, pos, _mv, p| {
        if p.random || (p.score as i32).abs() > MATE_SKIP {
            return;
        }
        if R::FORCED && legal::<R>(pos).iter().any(|m| m.is_capture()) {
            return;
        }
        if filter.opp_threat && opp_threat(pos) {
            return;
        }
        let pieces = pos.occ().count_ones();
        let exact = egdb.and_then(|db| if pieces <= db.max_pieces() { db.probe(pos) } else { None });
        let white_pov = g.result;
        let s = Sample {
            result_stm: if pos.side == Side::White { white_pov } else { -white_pov },
            score: p.score,
            depth: p.depth,
            ply: i.min(u16::MAX as usize) as u16,
            egdb: exact,
            pieces: pieces as u8,
        };
        f(pos, &s);
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::selfplay::format::StartPos;
    use crate::rules::{Frisian, International};

    fn at<R: Rules>(fen: &str) -> Position<R> {
        Position::<R>::from_dfen(&crate::facade::imp::fen_to_dfen::<R>(fen).unwrap()).unwrap()
    }

    fn ended_at<R: Rules>(p: &Position<R>, result: i8) -> Game {
        let start = StartPos { white: p.white, black: p.black, kings: p.kings, side: (p.side == Side::Black) as u8 };
        Game { start: Some(start), random_plies: 0, plies: Vec::new(), result, reason: EndReason::NoMoves, egdb: None }
    }

    #[test]
    fn frisian_rule_loss_is_no_moves() {
        type F = Frisian<true>;
        for (fen, lose) in [("W:WK46:BK5", -1i8), ("B:WK46:BK5", 1)] {
            let p = at::<F>(fen);
            assert!(legal::<F>(&p).len > 0, "{fen}: ходы есть");
            assert_eq!(frisian_rule_end(&p), Some(FrisianEnd::Loss), "{fen}");
            assert!(replay::<F>(&ended_at(&p, lose), |_, _, _, _| {}).is_ok(), "{fen}");
            assert!(for_each_sample::<F>(&ended_at(&p, lose), None, |_, _| {}).is_ok(), "{fen}");
            for wrong in [-lose, 0] {
                assert!(replay::<F>(&ended_at(&p, wrong), |_, _, _, _| {}).is_err(), "{fen}: исход {wrong}");
            }
        }
        let draw = at::<F>("W:WK47:BK5");
        assert_eq!(frisian_rule_end(&draw), Some(FrisianEnd::OneKingEach));
        assert!(replay::<F>(&ended_at(&draw, -1), |_, _, _, _| {}).is_err());
        let start = Position::<F>::start();
        assert_eq!(frisian_rule_end(&start), None);
        assert!(replay::<F>(&ended_at(&start, -1), |_, _, _, _| {}).is_err());
        let intl = at::<International<true>>("W:WK46:BK5");
        assert_eq!(frisian_rule_end(&intl), None);
        assert!(replay::<International<true>>(&ended_at(&intl, -1), |_, _, _, _| {}).is_err());
    }
}
