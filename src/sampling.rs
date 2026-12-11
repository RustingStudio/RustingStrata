//! Sampling defaults stored in a GGUF's metadata (`general.sampling.*`, llama.cpp's convention).
//!
//! Precedence, highest first: a request field (`serve`), the command-line flag, the GGUF's value, the built-in
//! default. [`Sampling::resolve`] is that merge; the flag side only holds the values that were given, so an
//! explicit `--temp 0` still means greedy over a GGUF's `general.sampling.temp`.

use std::collections::BTreeMap;

use crate::gguf::Value;

/// The sampling values as they may come from a flag or a GGUF: `None` is "not given".
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sampling {
    pub temp: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repeat: Option<f32>,
    pub last_n: Option<i32>,
}

/// The effective values after the merge, with the built-in defaults (`Sampler::greedy`'s).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Defaults {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat: f32,
    pub last_n: i32,
}

impl Default for Defaults {
    fn default() -> Self {
        Defaults { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat: 1.0, last_n: 64 }
    }
}

/// What [`Sampling::resolve`] decided: the effective values, and the warning when neither the GGUF nor a flag
/// chose a temperature (the built-in greedy default is then in effect).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resolved {
    pub defaults: Defaults,
    /// The one-line warning for a run that stays greedy only because nothing set a temperature.
    pub warning: Option<&'static str>,
}

/// The warning for a GGUF with no `general.sampling.temp` (or other sampling keys) and no `--temp` flag: the
/// engine stays greedy, which a user who expected the model's own settings should hear once.
pub const NO_DEFAULTS: &str = "warning: the GGUF has no general.sampling.* defaults; decoding is greedy (temp 0). \
Pass --temp, --top-k and --top-p for sampling.";

/// The numeric GGUF value as an `f32`, also when it was stored as an integer; `None` for any other type.
fn number(v: &Value) -> Option<f64> {
    match *v {
        Value::U8(v) => Some(v as f64), Value::I8(v) => Some(v as f64),
        Value::U16(v) => Some(v as f64), Value::I16(v) => Some(v as f64),
        Value::U32(v) => Some(v as f64), Value::I32(v) => Some(v as f64),
        Value::U64(v) => Some(v as f64), Value::I64(v) => Some(v as f64),
        Value::F32(v) => Some(v as f64), Value::F64(v) => Some(v),
        _ => None,
    }
}

/// The numeric GGUF value as an `i64`; a float counts when it is whole; `None` for any other type.
fn integer(v: &Value) -> Option<i64> {
    match *v {
        Value::U8(v) => Some(v as i64), Value::I8(v) => Some(v as i64),
        Value::U16(v) => Some(v as i64), Value::I16(v) => Some(v as i64),
        Value::U32(v) => Some(v as i64), Value::I32(v) => Some(v as i64),
        Value::U64(v) => i64::try_from(v).ok(),
        Value::I64(v) => Some(v),
        Value::F32(v) => integer_float(v as f64),
        Value::F64(v) => integer_float(v),
        _ => None,
    }
}

/// A float that is whole and inside `i64`'s range, as an `i64`.
fn integer_float(v: f64) -> Option<i64> {
    (v.is_finite() && v.fract() == 0.0 && v.abs() < 9.2e18).then_some(v as i64)
}

impl Sampling {
    /// The values under `general.sampling.*` in a GGUF's metadata. A key that is missing, of a non-numeric type
    /// or outside its flag's range is ignored, as if it were absent.
    pub fn from_meta(meta: &BTreeMap<String, Value>) -> Sampling {
        let get = |key: &str| meta.get(key);
        // The ranges are the flags' parsers (`range` in main.rs): outside them every reply could end in NaN logits.
        let float = |key: &str, lo: f32, hi: f32, open: bool| -> Option<f32> {
            let f = get(key).and_then(number)? as f32;
            let ok = f.is_finite() && (if open { f > lo } else { f >= lo }) && f <= hi;
            ok.then_some(f)
        };
        let int = |key: &str| -> Option<usize> { usize::try_from(integer(get(key)?)?).ok() };
        Sampling {
            temp: float("general.sampling.temp", 0.0, f32::MAX, false),
            top_k: int("general.sampling.top_k"),
            top_p: float("general.sampling.top_p", 0.0, 1.0, true),
            min_p: float("general.sampling.min_p", 0.0, 1.0, false),
            repeat: float("general.sampling.penalty_repeat", 0.0, 5.0, true),
            last_n: get("general.sampling.penalty_last_n").and_then(integer).and_then(|n| i32::try_from(n).ok()),
        }
    }

    /// The effective values: a flag given wins over the GGUF, else the built-in default. `self` holds the flags.
    /// The warning is set when neither side chose a temperature (see [`NO_DEFAULTS`]).
    pub fn resolve(&self, gguf: &Sampling) -> Resolved {
        let d = Defaults::default();
        let temp = self.temp.or(gguf.temp);
        Resolved {
            defaults: Defaults {
                temp: temp.unwrap_or(d.temp),
                top_k: self.top_k.or(gguf.top_k).unwrap_or(d.top_k),
                top_p: self.top_p.or(gguf.top_p).unwrap_or(d.top_p),
                min_p: self.min_p.or(gguf.min_p).unwrap_or(d.min_p),
                repeat: self.repeat.or(gguf.repeat).unwrap_or(d.repeat),
                last_n: self.last_n.or(gguf.last_n).unwrap_or(d.last_n),
            },
            warning: temp.is_none().then_some(NO_DEFAULTS),
        }
    }

    /// One line for the run's startup, naming the values this GGUF supplied; `None` when it supplied none.
    pub fn describe(&self) -> Option<String> {
        if self == &Sampling::default() { return None; }
        let mut parts = Vec::new();
        if let Some(v) = self.temp { parts.push(format!("temp={v}")); }
        if let Some(v) = self.top_k { parts.push(format!("top_k={v}")); }
        if let Some(v) = self.top_p { parts.push(format!("top_p={v}")); }
        if let Some(v) = self.min_p { parts.push(format!("min_p={v}")); }
        if let Some(v) = self.repeat { parts.push(format!("repeat={v}")); }
        if let Some(v) = self.last_n { parts.push(format!("last_n={v}")); }
        Some(format!("sampling defaults from the GGUF: {}", parts.join(" ")))
    }
}

#[cfg(test)]
mod tests {
    use super::{Defaults, Sampling};
    use crate::gguf::Value;
    use std::collections::BTreeMap;

    fn meta(pairs: &[(&str, Value)]) -> BTreeMap<String, Value> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
    }

    fn qwen4() -> BTreeMap<String, Value> {
        meta(&[
            ("general.sampling.top_k", Value::U32(20)),
            ("general.sampling.top_p", Value::F32(0.95)),
            ("general.sampling.temp", Value::F32(1.0)),
        ])
    }

    #[test]
    fn gguf_values_are_the_defaults_when_no_flag_is_given() {
        let r = Sampling::default().resolve(&Sampling::from_meta(&qwen4()));
        assert!((r.defaults.temp - 1.0).abs() < 1e-6, "{r:?}");
        assert_eq!(r.defaults.top_k, 20);
        assert!((r.defaults.top_p - 0.95).abs() < 1e-6, "{r:?}");
        assert_eq!((r.defaults.min_p, r.defaults.repeat, r.defaults.last_n), (0.0, 1.0, 64));
        assert_eq!(r.warning, None);
    }

    #[test]
    fn a_given_flag_wins_over_the_gguf() {
        let flags = Sampling { temp: Some(0.0), ..Sampling::default() };
        let r = flags.resolve(&Sampling::from_meta(&qwen4()));
        assert_eq!(r.defaults.temp, 0.0);
        assert_eq!(r.defaults.top_k, 20);
        assert!((r.defaults.top_p - 0.95).abs() < 1e-6);
        assert_eq!(r.warning, None);
    }

    #[test]
    fn no_keys_keeps_the_built_in_defaults_and_warns() {
        let r = Sampling::default().resolve(&Sampling::from_meta(&BTreeMap::new()));
        assert_eq!(r.defaults, Defaults::default());
        assert_eq!(r.warning, Some(super::NO_DEFAULTS));
        assert_eq!(Sampling::from_meta(&BTreeMap::new()).describe(), None);
    }

    #[test]
    fn a_given_temp_silences_the_warning_with_no_gguf_keys() {
        let r = Sampling { temp: Some(0.7), ..Sampling::default() }.resolve(&Sampling::from_meta(&BTreeMap::new()));
        assert_eq!(r.defaults.temp, 0.7);
        assert_eq!(r.warning, None);
    }

    #[test]
    fn other_gguf_keys_still_warn_when_the_temperature_is_missing() {
        let m = meta(&[("general.sampling.min_p", Value::F32(0.05))]);
        let r = Sampling::default().resolve(&Sampling::from_meta(&m));
        assert_eq!(r.defaults.min_p, 0.05);
        assert_eq!(r.defaults.temp, 0.0);
        assert_eq!(r.warning, Some(super::NO_DEFAULTS));
    }

    #[test]
    fn the_other_keys_are_read_and_reported() {
        let m = meta(&[
            ("general.sampling.min_p", Value::F32(0.05)),
            ("general.sampling.penalty_repeat", Value::F64(1.1)),
            ("general.sampling.penalty_last_n", Value::I32(-1)),
        ]);
        let s = Sampling::from_meta(&m);
        assert_eq!(s.resolve(&Sampling::default()).defaults, Defaults { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.05, repeat: 1.1, last_n: -1 });
        assert_eq!(s.describe().as_deref(), Some("sampling defaults from the GGUF: min_p=0.05 repeat=1.1 last_n=-1"));
    }

    #[test]
    fn wrong_types_and_out_of_range_values_are_ignored() {
        let m = meta(&[
            ("general.sampling.temp", Value::Str("hot".into())),
            ("general.sampling.top_k", Value::F32(20.5)),
            ("general.sampling.top_p", Value::F32(0.0)),
            ("general.sampling.min_p", Value::F32(5.0)),
            ("general.sampling.penalty_repeat", Value::F32(0.0)),
            ("general.sampling.penalty_last_n", Value::Str("last".into())),
        ]);
        assert_eq!(Sampling::from_meta(&m), Sampling::default());
        // An ignored temp is as good as none: the run stays greedy and says so.
        assert_eq!(Sampling::default().resolve(&Sampling::from_meta(&m)).warning, Some(super::NO_DEFAULTS));
    }

    #[test]
    fn integer_kinds_are_tolerated() {
        let m = meta(&[
            ("general.sampling.temp", Value::U32(1)),
            ("general.sampling.top_k", Value::I32(20)),
            ("general.sampling.top_p", Value::F64(0.95)),
        ]);
        let d = Sampling::from_meta(&m).resolve(&Sampling::default()).defaults;
        assert_eq!((d.temp, d.top_k), (1.0, 20));
        assert!((d.top_p - 0.95).abs() < 1e-6);
    }
}
