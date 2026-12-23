
use engine_core::{
    game_status_with, legal_moves, search_shared, start_position, DrawRules, GameConfig, SearchLimits, SearchResultOut, TtHandle,
    VariantId,
};
use serde_json::{json, Value};
use std::io::BufRead;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};

enum Ev {
    Line(Option<String>),
    Done(Result<SearchResultOut, String>, TtHandle, Value),
}

fn out(v: Value) {
    println!("{v}");
}

const PROTO: u32 = 2;

fn from_moves(cfg: &GameConfig, v: &Value) -> Result<(String, Vec<String>), String> {
    let moves: Vec<String> = v
        .get("moves")
        .and_then(|x| x.as_array())
        .ok_or("moves: нужен список")?
        .iter()
        .map(|s| s.as_str().map(|s| s.to_string()).ok_or_else(|| "moves: нужны строки".to_string()))
        .collect::<Result<_, _>>()?;
    let mut all = crate::positions_from_moves(cfg, &start_position(cfg)?, &moves.join(" "))?;
    if all.len() != moves.len() + 1 {
        return Err(format!("moves: разобрано {} полуходов из {} (нужна строка на полуход, без номеров и итога)", all.len() - 1, moves.len()));
    }
    let cur = all.pop().ok_or("пустая партия")?;
    Ok((cur, all))
}

fn facts(cfg: &GameConfig, fen: &str, hist: &[String]) -> Result<Value, String> {
    let rules = DrawRules::parse("legacy").ok_or("draw rules")?;
    let st = game_status_with(cfg, fen, hist, rules)?;
    let legal: Vec<String> = legal_moves(cfg, fen)?.into_iter().map(|m| m.notation).collect();
    Ok(json!({"ok":true,"fen":fen,"status":format!("{:?}", st.outcome),"legal":legal,"plies":hist.len()}))
}

fn err(msg: &str, id: &Value) {
    let mut o = json!({"type":"error","msg":msg});
    if !id.is_null() {
        o["id"] = id.clone();
    }
    out(o);
}

fn reply(kind: &str, id: &Value, r: Result<Value, String>) {
    let mut o = match r {
        Ok(v) => v,
        Err(e) => json!({"ok":false,"msg":e}),
    };
    o["type"] = json!(kind);
    if !id.is_null() {
        o["id"] = id.clone();
    }
    out(o);
}

pub fn run() -> Result<(), String> {
    let (tx, rx) = mpsc::channel::<Ev>();
    let txr = tx.clone();
    std::thread::spawn(move || {
        for l in std::io::stdin().lock().lines() {
            match l {
                Ok(l) => {
                    if txr.send(Ev::Line(Some(l))).is_err() {
                        return;
                    }
                }
                Err(_) => break,
            }
        }
        let _ = txr.send(Ev::Line(None));
    });
    let mut cfg = GameConfig { variant: VariantId::Russian, forced_capture: true };
    let mut limits_base = SearchLimits::default();
    let mut dfen: Option<String> = None;
    let mut hist: Vec<String> = vec![];
    let mut handle = Some(TtHandle::new());
    let stop = Arc::new(AtomicBool::new(false));
    let mut searching = false;
    let mut cur_id = Value::Null;
    let mut quit_after = false;
    loop {
        let ev = match rx.recv() {
            Ok(e) => e,
            Err(_) => break,
        };
        match ev {
            Ev::Line(None) => {
                stop.store(true, Ordering::Relaxed);
                quit_after = true;
                if !searching {
                    break;
                }
            }
            Ev::Done(r, h, id) => {
                handle = Some(h);
                searching = false;
                cur_id = Value::Null;
                let stopped = stop.load(Ordering::Relaxed);
                match r {
                    Ok(r) => {
                        let mut o = json!({"type":"bestmove","move":r.best_move,"score":r.score,"depth":r.depth,"nodes":r.nodes,"time_ms":r.time_ms,"pv":r.pv,"eval_id":r.eval_id,"early":r.early,"stopped":stopped});
                        if !id.is_null() {
                            o["id"] = id;
                        }
                        out(o)
                    }
                    Err(e) => {
                        let mut o = json!({"type":"error","msg":e,"search":true});
                        if !id.is_null() {
                            o["id"] = id;
                        }
                        out(o)
                    }
                }
                if quit_after {
                    break;
                }
            }
            Ev::Line(Some(l)) => {
                let l = l.trim();
                if l.is_empty() {
                    continue;
                }
                let v: Value = match serde_json::from_str(l) {
                    Ok(v) => v,
                    Err(e) => {
                        out(json!({"type":"error","msg":format!("bad json: {e}")}));
                        continue;
                    }
                };
                let cmd = v.get("cmd").and_then(|c| c.as_str()).unwrap_or("");
                let id = v.get("id").cloned().unwrap_or(Value::Null);
                if searching && cmd != "stop" && cmd != "quit" && cmd != "isready" && cmd != "probe" {
                    err("search in progress", &id);
                    continue;
                }
                match cmd {
                    "setoption" => {
                        let was = cfg;
                        if let Some(n) = v.get("variant").and_then(|x| x.as_str()) {
                            match VariantId::parse(n) {
                                Some(vid) => cfg.variant = vid,
                                None => err(&format!("unknown variant {n}"), &id),
                            }
                        }
                        if let Some(f) = v.get("forced").and_then(|x| x.as_bool()) {
                            cfg.forced_capture = f;
                        }
                        if cfg != was {
                            dfen = None;
                            hist.clear();
                            handle = Some(TtHandle::new());
                        }
                        if let Some(h) = v.get("hash_mb").and_then(|x| x.as_u64()) {
                            limits_base.hash_mb = (h as usize).max(1);
                        }
                        if let Some(t) = v.get("threads").and_then(|x| x.as_u64()) {
                            limits_base.threads = t as usize;
                        }
                        if let Some(o) = v.get("opts").and_then(|x| x.as_str()) {
                            limits_base.opts = o.to_string();
                        }
                        if let Some(d) = v.get("duty").and_then(|x| x.as_u64()) {
                            limits_base.duty = d.clamp(1, 100) as u32;
                        }
                        if let Some(q) = v.get("qos").and_then(|x| x.as_u64()) {
                            limits_base.qos = q.min(4) as u8;
                        }
                    }
                    "newgame" => handle = Some(TtHandle::new()),
                    "isready" => out(json!({"type":"readyok","proto":PROTO})),
                    "probe" => {
                        let mut c = cfg;
                        let r = match v.get("variant").and_then(|x| x.as_str()) {
                            Some(n) => VariantId::parse(n).map(|vid| c.variant = vid).ok_or(format!("unknown variant {n}")),
                            None => Ok(()),
                        };
                        if let Some(f) = v.get("forced").and_then(|x| x.as_bool()) {
                            c.forced_capture = f;
                        }
                        reply("probe", &id, r.and_then(|_| from_moves(&c, &v)).and_then(|(f, h)| facts(&c, &f, &h)));
                    }
                    "position" if v.get("moves").is_some() => {
                        match from_moves(&cfg, &v) {
                            Ok((f, h)) => {
                                reply("position", &id, facts(&cfg, &f, &h));
                                dfen = Some(f);
                                hist = h;
                            }
                            Err(e) => {
                                dfen = None;
                                hist.clear();
                                reply("position", &id, Err(e));
                            }
                        }
                    }
                    "position" => {
                        dfen = v.get("dfen").and_then(|x| x.as_str()).map(|s| s.to_string());
                        hist = v
                            .get("history")
                            .and_then(|x| x.as_array())
                            .map(|a| a.iter().filter_map(|s| s.as_str().map(|s| s.to_string())).collect())
                            .unwrap_or_default();
                    }
                    "go" => {
                        let Some(fen) = dfen.clone() else {
                            err("no position", &id);
                            continue;
                        };
                        let mut lim = limits_base.clone();
                        let infinite = v.get("infinite").and_then(|x| x.as_bool()).unwrap_or(false);
                        if !infinite {
                            lim.depth = v.get("depth").and_then(|x| x.as_u64()).map(|x| x as u32);
                            lim.time_ms = v.get("time_ms").and_then(|x| x.as_u64());
                            lim.nodes = v.get("nodes").and_then(|x| x.as_u64());
                            if lim.depth.is_none() && lim.time_ms.is_none() && lim.nodes.is_none() {
                                lim.time_ms = Some(1000);
                            }
                        }
                        if let Some(t) = v.get("threads").and_then(|x| x.as_u64()) {
                            lim.threads = t as usize;
                        }
                        if let Some(q) = v.get("qos").and_then(|x| x.as_u64()) {
                            lim.qos = q.min(4) as u8;
                        }
                        if let Some(d) = v.get("duty").and_then(|x| x.as_u64()) {
                            lim.duty = d.clamp(1, 100) as u32;
                        }
                        stop.store(false, Ordering::Relaxed);
                        searching = true;
                        cur_id = id.clone();
                        let mut h = handle.take().unwrap_or_default();
                        let (stp, txd, hs, idt) = (stop.clone(), tx.clone(), hist.clone(), id.clone());
                        let spawned = std::thread::Builder::new().stack_size(256 << 20).spawn(move || {
                            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                let r = search_shared(&cfg, &fen, &hs, &lim, &stp, &mut |i| {
                                    let mut o = json!({"type":"info","depth":i.depth,"score":i.score,"nodes":i.nodes,"nps":i.nps,"time_ms":i.time_ms,"pv":i.pv});
                                    if !idt.is_null() {
                                        o["id"] = idt.clone();
                                    }
                                    out(o)
                                }, &mut h);
                                (r, h)
                            }));
                            let (r, h) = r.unwrap_or_else(|_| (Err("search panicked".to_string()), TtHandle::new()));
                            let _ = txd.send(Ev::Done(r, h, idt));
                        });
                        if let Err(e) = spawned {
                            searching = false;
                            cur_id = Value::Null;
                            handle = Some(TtHandle::new());
                            err(&e.to_string(), &id);
                        }
                    }
                    "stop" => {
                        if id.is_null() || id == cur_id {
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                    "quit" => {
                        stop.store(true, Ordering::Relaxed);
                        quit_after = true;
                        if !searching {
                            break;
                        }
                    }
                    _ => err(&format!("unknown cmd '{cmd}'"), &id),
                }
            }
        }
    }
    Ok(())
}
