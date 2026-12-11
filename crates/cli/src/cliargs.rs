
use engine_core::{GameConfig, VariantId};

pub type Get<'a> = &'a dyn Fn(&str) -> Option<String>;
pub type Flag<'a> = &'a dyn Fn(&str) -> bool;

pub fn num<T: std::str::FromStr>(get: Get, k: &str) -> Result<Option<T>, String> {
    get(k).map(|v| v.parse().map_err(|_| format!("bad value for --{k}: {v}"))).transpose()
}

pub fn cfg(get: Get, flag: Flag) -> Result<GameConfig, String> {
    let name = get("variant").unwrap_or_else(|| "russian".into());
    let cfg = GameConfig { variant: VariantId::parse(&name).ok_or(format!("unknown variant '{name}'"))?, forced_capture: !flag("free") };
    cfg.check()?;
    Ok(cfg)
}
