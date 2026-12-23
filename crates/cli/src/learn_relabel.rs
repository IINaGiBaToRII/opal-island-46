
use crate::cliargs::{num, Flag, Get};
use engine_core::GameConfig;
use std::path::PathBuf;

pub fn run(sub: &str, get: Get, flag: Flag) -> Result<(), String> {
    let cfg = crate::cliargs::cfg(get, flag)?;
    let threads: usize = num(get, "threads")?.unwrap_or(0);
    match sub {
        "relabel" => relabel(&cfg, threads, get, flag),
        _ => Err("usage: runner learn relabel --variant V [--free] --from DIR --out DIR --eval <веса|simple> --nodes N ...".into()),
    }
}

pub fn relabel(cfg: &GameConfig, threads: usize, get: Get, flag: Flag) -> Result<(), String> {
    use engine_core::learn::relabel::{self, RelabelParams};
    let p = RelabelParams {
        from: PathBuf::from(get("from").ok_or("нужен --from <каталог кусков>")?),
        out: PathBuf::from(get("out").ok_or("нужен --out <каталог>")?),
        chunks: get("chunks").map(|s| relabel::parse_range(&s)).transpose()?,
        eval: engine_core::EvalSpec::parse(&get("eval").ok_or("нужен --eval <веса|simple>")?)?,
        nodes: num(get, "nodes")?.ok_or("нужен --nodes N")?,
        threads,
        egdb: get("egdb").map(PathBuf::from),
        no_egdb: flag("no-egdb"),
        any_eval: flag("any-eval"),
        samples_only: flag("samples-only"),
        verbose: true,
    };
    let r = relabel::relabel(cfg, &p)?;
    print!("{}", r.summary());
    println!("RELABEL_JSON {}", serde_json::to_string(&r).map_err(|e| e.to_string())?);
    Ok(())
}
