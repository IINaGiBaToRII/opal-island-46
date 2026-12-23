
use super::gen::{generate_all_ctl, layer_plan, next_slice, GenCtl, GenOpts, GenReport, LayerPlan, SlicePlan};
use super::probe::Egdb;
use super::verify::{verify, verify_with, VerifyOpts, VerifyReport};
use super::EgdbInfo;
use crate::datadir::{self, Kind};
use crate::facade::{GameConfig, VariantId};
use crate::position::Position;
use crate::rules::*;
use std::path::{Path, PathBuf};

macro_rules! dispatch_r {
    ($cfg:expr, $f:ident ( $($a:expr),* )) => {
        match ($cfg.variant, $cfg.forced_capture) {
            (VariantId::Russian, true) => $f::<Russian<true>>($($a),*),
            (VariantId::Russian, false) => $f::<Russian<false>>($($a),*),
            (VariantId::Brazilian, true) => $f::<Brazilian<true>>($($a),*),
            (VariantId::Brazilian, false) => $f::<Brazilian<false>>($($a),*),
            (VariantId::International, true) => $f::<International<true>>($($a),*),
            (VariantId::International, false) => $f::<International<false>>($($a),*),
            (VariantId::American, true) => $f::<American<true>>($($a),*),
            (VariantId::American, false) => $f::<American<false>>($($a),*),
            (VariantId::Italian, true) => $f::<Italian<true>>($($a),*),
            (VariantId::Italian, false) => $f::<Italian<false>>($($a),*),
            (VariantId::Spanish, true) => $f::<Spanish<true>>($($a),*),
            (VariantId::Spanish, false) => $f::<Spanish<false>>($($a),*),
            (VariantId::Czech, true) => $f::<Czech<true>>($($a),*),
            (VariantId::Czech, false) => $f::<Czech<false>>($($a),*),
            (VariantId::Thai, true) => $f::<Thai<true>>($($a),*),
            (VariantId::Thai, false) => $f::<Thai<false>>($($a),*),
            (VariantId::Turkish, true) => $f::<Turkish<true>>($($a),*),
            (VariantId::Turkish, false) => $f::<Turkish<false>>($($a),*),
            (VariantId::TurkishQc, true) => $f::<TurkishQc<true>>($($a),*),
            (VariantId::TurkishQc, false) => $f::<TurkishQc<false>>($($a),*),
            (VariantId::Frisian, _) => $f::<$crate::rules::Frisian<true>>($($a),*),
            (VariantId::Giveaway, _) => $f::<crate::rules::Giveaway<true>>($($a),*),
            (VariantId::Diagonal, true) => $f::<crate::rules::Diagonal<true>>($($a),*),
            (VariantId::Diagonal, false) => $f::<crate::rules::Diagonal<false>>($($a),*),
        }
    };
}

pub fn egdb_dir(cfg: &GameConfig) -> PathBuf {
    datadir::knowledge_dir(cfg.variant.name(), cfg.forced_capture, Kind::Egdb)
}

fn info_r<R: Rules>(dir: &Path) -> EgdbInfo {
    Egdb::<R>::open_at(dir).map(|d| d.info()).unwrap_or_default()
}

pub fn egdb_info(cfg: &GameConfig) -> EgdbInfo {
    egdb_info_at(cfg, &egdb_dir(cfg))
}

pub fn egdb_info_at(cfg: &GameConfig, dir: &Path) -> EgdbInfo {
    if !dir.exists() {
        return EgdbInfo::default();
    }
    dispatch_r!(cfg, info_r(dir))
}

pub fn egdb_generate(cfg: &GameConfig, o: &GenOpts, log: &mut dyn FnMut(&str)) -> Result<GenReport, String> {
    cfg.check()?;
    egdb_generate_ctl(cfg, o, &GenCtl::default(), log)
}

fn verify_r<R: Rules>(dir: &Path, sample: usize, seed: u64, indep: usize, log: &mut dyn FnMut(&str)) -> Result<VerifyReport, String> {
    verify::<R>(dir, sample, seed, indep, log)
}

pub fn egdb_verify(cfg: &GameConfig, dir: &Path, sample: usize, seed: u64, indep: usize, log: &mut dyn FnMut(&str)) -> Result<VerifyReport, String> {
    cfg.check()?;
    dispatch_r!(cfg, verify_r(dir, sample, seed, indep, log))
}

fn verify_with_r<R: Rules>(dir: &Path, sample: usize, seed: u64, indep: usize, o: &VerifyOpts, log: &mut dyn FnMut(&str)) -> Result<VerifyReport, String> {
    verify_with::<R>(dir, sample, seed, indep, o, log)
}

pub fn egdb_verify_with(cfg: &GameConfig, dir: &Path, sample: usize, seed: u64, indep: usize, o: &VerifyOpts, log: &mut dyn FnMut(&str)) -> Result<VerifyReport, String> {
    cfg.check()?;
    dispatch_r!(cfg, verify_with_r(dir, sample, seed, indep, o, log))
}

#[derive(Clone, Debug, PartialEq)]
pub struct SliceSpec {
    pub name: String,
    pub sig: super::index::Sig,
    pub pieces: u32,
    pub n: u64,
    pub nsq: usize,
}

fn slices_r<R: Rules>(pieces: u32, group: Option<(u32, u32)>) -> Result<Vec<SliceSpec>, String> {
    use super::index::{sides_of, sig_name, sigs_of_total, Indexer};
    let mut v = Vec::new();
    for t in 2..=pieces {
        for sig in sigs_of_total(t) {
            if super::fixed_sig::<R>(sig) || (t == pieces && group.is_some_and(|g| g != sides_of(sig))) {
                continue;
            }
            let ix = Indexer::for_rules::<R>(sig)?;
            v.push(SliceSpec { name: sig_name(sig), sig, pieces: t, n: ix.n, nsq: ix.nsq });
        }
    }
    Ok(v)
}

pub fn egdb_slices(cfg: &GameConfig, pieces: u32, group: Option<(u32, u32)>) -> Result<Vec<SliceSpec>, String> {
    cfg.check()?;
    dispatch_r!(cfg, slices_r(pieces, group))
}

pub fn heaviest_slice(v: &[SliceSpec]) -> Option<(&SliceSpec, u64)> {
    let n: std::collections::HashMap<super::index::Sig, u64> = v.iter().map(|s| (s.sig, s.n)).collect();
    let ram = |s: &SliceSpec| 6 * s.n + super::index::dep_sigs(s.sig).iter().filter_map(|d| n.get(d)).map(|x| 2 * x).sum::<u64>();
    v.iter().map(|s| (s, ram(s))).max_by_key(|x| x.1)
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SliceSum {
    pub name: String,
    pub bytes: u64,
    pub n: u64,
    pub wins: u64,
    pub losses: u64,
    pub draws: u64,
    pub max_dist: u32,
    pub vals: u64,
}

impl SliceSum {
    pub fn line(&self) -> String {
        format!("{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:016x}", self.name, self.bytes, self.n, self.wins, self.losses, self.draws, self.max_dist, self.vals)
    }
    pub fn parse(l: &str) -> Option<SliceSum> {
        let p: Vec<&str> = l.split('\t').collect();
        if p.len() != 8 || super::index::parse_sig_name(p[0]).is_none() {
            return None;
        }
        let u = |i: usize| p[i].parse::<u64>().ok();
        Some(SliceSum { name: p[0].into(), bytes: u(1)?, n: u(2)?, wins: u(3)?, losses: u(4)?, draws: u(5)?, max_dist: p[6].parse().ok()?, vals: u64::from_str_radix(p[7], 16).ok()? })
    }
}

fn vals_hash(v: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ v.len() as u64;
    for c in v.chunks(8) {
        let mut w = [0u8; 8];
        w[..c.len()].copy_from_slice(c);
        h = (h ^ u64::from_le_bytes(w)).wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 29;
    }
    h
}

pub fn egdb_sums(cfg: &GameConfig, dir: &Path) -> Result<Vec<SliceSum>, String> {
    let rules = datadir::rules_version(cfg.variant.name());
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
        let p = e.path();
        if p.extension().is_none_or(|x| x != "egdb") {
            continue;
        }
        let name = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let sig = super::index::parse_sig_name(&name).ok_or_else(|| format!("{}: имя файла — не срез", p.display()))?;
        let (h, vals) = super::file::read_all(&p, cfg.forced_capture, sig)?;
        if h.rules != rules {
            return Err(format!("{name}: версия правил {}, нужна {rules}", h.rules));
        }
        let mut s = SliceSum { bytes: e.metadata().map(|m| m.len()).unwrap_or(0), n: h.n, vals: vals_hash(&vals), name, ..Default::default() };
        for v in &vals {
            match *v as i8 {
                0 => s.draws += 1,
                x if x > 0 => s.wins += 1,
                _ => s.losses += 1,
            }
            s.max_dist = s.max_dist.max((*v as i8).unsigned_abs() as u32);
        }
        out.push(s);
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

#[derive(Debug)]
pub struct ProbeOut {
    pub value: Option<i8>,
    pub text: String,
    pub moves: Vec<(String, Option<i8>)>,
}

pub fn describe(v: Option<i8>) -> String {
    match v {
        None => "нет в базе".into(),
        Some(0) => "ничья".into(),
        Some(m) if m > 0 => format!("выигрыш за {m} полуходов"),
        Some(m) => format!("проигрыш за {} полуходов", -(m as i32) - 1),
    }
}

fn probe_r<R: Rules>(dir: &Path, cfg: &GameConfig, dfen: &str) -> Result<ProbeOut, String> {
    let db = Egdb::<R>::open_at(dir)?;
    let pos = Position::<R>::from_dfen(dfen)?;
    let value = db.probe(&pos);
    let mut moves = vec![];
    for mi in crate::facade::legal_moves(cfg, dfen)? {
        let nf = crate::facade::apply_move(cfg, dfen, &mi.notation)?;
        let child = Position::<R>::from_dfen(&nf)?;
        moves.push((mi.notation, db.probe(&child)));
    }
    Ok(ProbeOut { value, text: describe(value), moves })
}

pub fn egdb_probe(cfg: &GameConfig, dir: &Path, dfen: &str) -> Result<ProbeOut, String> {
    cfg.check()?;
    dispatch_r!(cfg, probe_r(dir, cfg, dfen))
}

fn gen_ctl_r<R: Rules>(o: &GenOpts, ctl: &GenCtl, log: &mut dyn FnMut(&str)) -> Result<GenReport, String> {
    generate_all_ctl::<R>(o, ctl, log)
}

pub fn egdb_generate_ctl(cfg: &GameConfig, o: &GenOpts, ctl: &GenCtl, log: &mut dyn FnMut(&str)) -> Result<GenReport, String> {
    cfg.check()?;
    dispatch_r!(cfg, gen_ctl_r(o, ctl, log))
}

fn next_r<R: Rules>(dir: &Path, pieces: u32, ram: u64) -> (Option<SlicePlan>, Option<SlicePlan>) {
    next_slice::<R>(dir, pieces, ram)
}

fn layer_r<R: Rules>(dir: &Path, pieces: u32) -> Result<LayerPlan, String> {
    layer_plan::<R>(dir, pieces)
}

fn layer_positions_r<R: Rules>(pieces: u32) -> Option<u64> {
    use super::index::{sigs_of_total, Indexer};
    sigs_of_total(pieces).into_iter().filter(|s| !super::fixed_sig::<R>(*s)).map(|s| Indexer::for_rules::<R>(s).ok().map(|ix| 2 * ix.n)).sum()
}

pub fn egdb_layer_positions(cfg: &GameConfig, pieces: u32) -> Option<u64> {
    if cfg.check().is_err() {
        return None;
    }
    dispatch_r!(cfg, layer_positions_r(pieces))
}

pub fn egdb_layer_plan(cfg: &GameConfig, dir: &Path, pieces: u32) -> Result<LayerPlan, String> {
    cfg.check()?;
    dispatch_r!(cfg, layer_r(dir, pieces))
}

pub fn egdb_manifest_rates(dir: &Path, threads_guess: f64) -> (Option<f64>, Option<f64>) {
    let Some(v) = std::fs::read_to_string(dir.join("manifest.json")).ok().and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok()) else { return (None, None) };
    let (mut bytes, mut secs, mut pos) = (0.0, 0.0, 0.0);
    for s in v.get("slices").and_then(|x| x.as_array()).into_iter().flatten() {
        let p = s.get("positions").and_then(|x| x.as_f64()).unwrap_or(0.0);
        if p <= 0.0 {
            continue;
        }
        pos += p;
        bytes += s.get("bytes").and_then(|x| x.as_f64()).unwrap_or(0.0);
        secs += s.get("secs").and_then(|x| x.as_f64()).unwrap_or(0.0);
    }
    if pos <= 0.0 {
        return (None, None);
    }
    (Some(bytes / pos).filter(|x| *x > 0.0), Some(secs * threads_guess / pos).filter(|x| *x > 0.0))
}

pub fn egdb_next_slice(cfg: &GameConfig, dir: &Path, pieces: u32, max_ram_bytes: u64) -> (Option<SlicePlan>, Option<SlicePlan>) {
    dispatch_r!(cfg, next_r(dir, pieces, max_ram_bytes))
}
