//! LoRA adapters for NemoChonk (`--lora`): y = W x + m B (A x) at every product with a dense matrix, the weights as they are
//! (`deepseek::mat::lora`). Several on one matrix become one of their summed rank, and what cannot be
//! applied is an error, never left out.
use crate::backend::Factors;
use crate::deepseek::mat::{Mat, lora::Attached};
use crate::gguf::Gguf;
use crate::model::{Lora, LoraEntry, load_lora};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

static FILES: Mutex<Vec<(String, f32)>> = Mutex::new(vec![]);
/// The adapters of the models loaded from now on: files in GGUF (docs/LORA.md) and their strengths.
pub fn set_loras(files: Vec<(String, f32)>) { *FILES.lock().unwrap_or_else(|e| e.into_inner()) = files; }

fn some(names: &[&str]) -> String {
    let more = names.len().saturating_sub(4);
    names[..names.len() - more].join(", ") + &if more > 0 { format!(" and {more} more") } else { String::new() }
}

/// The files of `set_loras`, read before the model's weights.
pub(super) struct Loras(Vec<(String, Lora)>);

impl Loras {
    pub(super) fn read() -> Result<Loras> {
        let files = FILES.lock().unwrap_or_else(|e| e.into_inner()).clone();
        files.into_iter().map(|(path, strength)| {
            let l = load_lora(&path, strength).with_context(|| format!("lora: {path}"))?;
            ensure!(!l.entries.is_empty(), "lora: {path} holds no NAME.lora_a and NAME.lora_b");
            if let Some(n) = Gguf::open(std::path::Path::new(&path))?.tensors.keys().find(|n| !n.ends_with(".lora_a") && !n.ends_with(".lora_b")) {
                bail!("lora: {path} changes the model by more than A and B: {n}");
            }
            Ok((path, l))
        }).collect::<Result<_>>().map(Loras)
    }

    /// About the VRAM the factors take.
    pub(super) fn bytes(&self) -> usize { self.0.iter().flat_map(|l| l.1.entries.values()).map(|e| Factors::bytes(e.rank, e.out_dim, e.in_dim)).sum() }

    /// Put them on `mats`, all the dense matrices of the model by name. An adapter of strength 0 is checked and left off.
    pub(super) fn attach(&self, mats: &[(String, Mat)]) -> Result<Option<Attached>> {
        if self.0.is_empty() { return Ok(None); }
        let known: HashMap<&str, &Mat> = mats.iter().map(|(n, m)| (n.as_str(), m)).collect();
        let mut want: BTreeMap<&str, Vec<(&LoraEntry, f32)>> = BTreeMap::new();
        for (_, l) in &self.0 {
            for (name, e) in &l.entries { want.entry(name).or_default().push((e, if l.alpha > 0.0 { l.scale * l.alpha / e.rank as f32 } else { l.scale })); }
        }
        let experts: Vec<_> = want.keys().copied().filter(|n| n.contains("_exps")).collect();
        if !experts.is_empty() { bail!("lora: NemoChonk takes no adapter on the routed experts: {}", some(&experts)); }
        let unknown: Vec<_> = want.keys().copied().filter(|n| !known.contains_key(n)).collect();
        if !unknown.is_empty() { bail!("lora: the model multiplies with no matrix named {}", some(&unknown)); }
        // Matrices of one layer often share A (a projection trained as one and cut up): one copy, multiplied once a group.
        let (mut list, mut layers): (Vec<(Mat, Arc<Factors>)>, Vec<(&str, Vec<Arc<Factors>>)>) = (vec![], vec![]);
        for (name, parts) in &want {
            let m = known[name];
            for (e, _) in parts {
                ensure!((e.out_dim, e.in_dim, e.n_expert) == (m.rows, m.cols, 1), "lora: {name} is {} x {}, the adapter's {} x {}", m.rows, m.cols, e.out_dim, e.in_dim);
            }
            let on: Vec<_> = parts.iter().copied().filter(|p| p.1 != 0.0).collect();
            if on.is_empty() { continue; }
            let of = name.split('.').nth(1).unwrap_or("");
            if layers.last().is_none_or(|l| l.0 != of) { layers.push((of, vec![])); }
            let near = &mut layers.last_mut().unwrap().1;
            let on: Vec<_> = on.iter().map(|(e, m)| (e.rank, &e.a[0][..], &e.b[0][..], *m)).collect();
            let f = Arc::new(Factors::join(m.rows, &on, near).with_context(|| format!("lora: {name}"))?);
            near.push(f.clone());
            list.push((*m, f));
        }
        if list.is_empty() { return Ok(None); }
        let (on, bytes) = Attached::new(&list, &Factors::meet(layers.iter().map(|l| l.1.iter().map(|f| &**f).collect()))).context("lora")?;
        crate::say!("lora: {} matrices take their deltas at run time, {} MB of VRAM", list.len(), bytes >> 20);
        Ok(Some(on))
    }
}
