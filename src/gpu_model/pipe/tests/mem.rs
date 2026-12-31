//! `Mem`: a backend with real memory whose kernels mix the bits of everything they read into what they write, so a step
//! that reads another slot's state, a stale row or a missing hand-over gives other logits. And a small model for it.
//! Included by the tests of the library (`pipe::tests`) and of the server (`pipe_tests`): `super::lib` is this crate.

use super::lib::backend::{Backend, Buf, GpuTensor};
use super::lib::gpu_model::GpuModel;
use super::lib::model::Model;
use super::lib::ops::argmax;
use super::lib::quant::GgmlType;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

/// As in `gpu_model`.
const QSA_D: usize = 128;
const QSA_H: usize = 4;
const QSA_POOL: usize = 4;
const QSA_RING: usize = 32 * QSA_D;

pub const VOCAB: usize = 32;
pub const LAYERS: usize = 8;

/// 8 layers of qwen4exp: recurrent and attention mixers in turn, hyper-connections, PLE on the first two, QSA, and a
/// MoE of 8 small experts with a shared one. `q8`: Q8_0 experts, else F32. Not `moe`: a dense FFN. Seeded weights.
fn write_model(path: &std::path::Path, q8: bool, moe: bool) {
    let (embed, hc, rank, ff, nh, nkv, hd) = (64usize, 4usize, 64usize, 64usize, 16usize, 2usize, 64usize);
    let (inner, dk, nk, nv, conv) = (128usize, 64usize, 2usize, 2usize, 4usize);
    let (d, channels, ne) = (hc * embed, inner + 2 * nk * dk, 8usize);
    fn s(b: &mut Vec<u8>, v: &str) { b.extend((v.len() as u64).to_le_bytes()); b.extend(v.as_bytes()); }
    let (mut hdr, mut body, mut nt, mut seed) = (Vec::new(), Vec::<u8>::new(), 0u64, 42u32);
    let mut t = |name: String, dims: &[usize], scale: f32, bias: f32, q8: bool| {
        while body.len() % 32 != 0 { body.push(0); }
        s(&mut hdr, &name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend((d as u64).to_le_bytes()); }
        hdr.extend((if q8 { 8u32 } else { 0 }).to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        let v: Vec<f32> = (0..dims.iter().product::<usize>()).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            bias + scale * ((seed >> 8) as f32 / 8388608.0 - 1.0)
        }).collect();
        if q8 {
            for b in v.chunks(32) {
                let m = b.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0;
                body.extend(half::f16::from_f32(m).to_le_bytes());
                body.extend(b.iter().map(|x| (x / m).round() as i8 as u8));
            }
        } else { for x in v { body.extend(x.to_le_bytes()); } }
        nt += 1;
    };
    t("token_embd.weight".into(), &[embed, VOCAB], 0.25, 0.0, false);
    t("per_layer_token_embd.weight".into(), &[embed / 2, 16], 0.2, 0.0, false);
    t("output.weight".into(), &[embed, VOCAB], 0.2, 0.0, false);
    let read = |t: &mut dyn FnMut(String, &[usize], f32, f32, bool), p: String, inject: bool| {
        t(format!("{p}norm.weight"), &[d], 0.05, 1.0, false);
        t(format!("{p}down.weight"), &[d, rank], 0.08, 0.0, false);
        t(format!("{p}up.weight"), &[rank, d], 0.08, 0.0, false);
        if inject { t(format!("{p}inject.weight"), &[d, hc], 0.08, 0.0, false); }
    };
    read(&mut t, "output_hc_".into(), false);
    for il in 0..LAYERS {
        let b = |n: &str| format!("blk.{il}.{n}");
        read(&mut t, b("hc_attn_"), true);
        read(&mut t, b("hc_ffn_"), true);
        if il < 2 {
            t(b("ple_key.weight"), &[embed, d], 0.1, 0.0, false);
            t(b("ple_value.weight"), &[embed, embed], 0.1, 0.0, false);
            for n in ["ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"] { t(b(n), &[d], 0.05, 1.0, false); }
            t(b("ple_conv1d.weight"), &[4, d], 0.1, 0.0, false);
        }
        if il % 2 == 0 {
            t(b("attn_qkv.weight"), &[embed, channels], 0.1, 0.0, false);
            t(b("attn_gate.weight"), &[embed, inner], 0.1, 0.0, false);
            t(b("ssm_alpha.weight"), &[embed, nv], 0.1, 0.0, false);
            t(b("ssm_beta.weight"), &[embed, nv], 0.1, 0.0, false);
            t(b("ssm_conv1d.weight"), &[conv, channels], 0.15, 0.0, false);
            t(b("ssm_dt.bias"), &[nv], 0.1, 0.0, false);
            t(b("ssm_a"), &[nv], 0.1, -0.5, false);
            t(b("ssm_norm.weight"), &[inner / nv], 0.05, 1.0, false);
            t(b("ssm_out.weight"), &[inner, embed], 0.1, 0.0, false);
        } else {
            t(b("attn_q.weight"), &[embed, 2 * nh * hd], 0.1, 0.0, false);
            t(b("attn_k.weight"), &[embed, nkv * hd], 0.1, 0.0, false);
            t(b("attn_v.weight"), &[embed, nkv * hd], 0.1, 0.0, false);
            t(b("attn_q_norm.weight"), &[hd], 0.05, 1.0, false);
            t(b("attn_k_norm.weight"), &[hd], 0.05, 1.0, false);
            t(b("attn_output.weight"), &[nh * hd, embed], 0.1, 0.0, false);
            t(b("indexer.k_proj.weight"), &[embed, QSA_D], 0.1, 0.0, false);
            t(b("indexer.q_proj.weight"), &[embed, QSA_H * QSA_D], 0.1, 0.0, false);
            t(b("indexer.k_norm.weight"), &[QSA_D], 0.05, 1.0, false);
            t(b("indexer.q_norm.weight"), &[QSA_D], 0.05, 1.0, false);
        }
        if !moe {
            for (n, d) in [("ffn_gate.weight", [embed, ff]), ("ffn_up.weight", [embed, ff]), ("ffn_down.weight", [ff, embed])] { t(b(n), &d, 0.1, 0.0, false); }
            continue;
        }
        t(b("ffn_gate_inp.weight"), &[embed, ne], 0.2, 0.0, false);
        t(b("ffn_gate_exps.weight"), &[embed, ff, ne], 0.1, 0.0, q8);
        t(b("ffn_up_exps.weight"), &[embed, ff, ne], 0.1, 0.0, q8);
        t(b("ffn_down_exps.weight"), &[ff, embed, ne], 0.1, 0.0, q8);
        t(b("ffn_gate_shexp.weight"), &[embed, ff], 0.1, 0.0, false);
        t(b("ffn_up_shexp.weight"), &[embed, ff], 0.1, 0.0, false);
        t(b("ffn_down_shexp.weight"), &[ff, embed], 0.1, 0.0, false);
        t(b("ffn_gate_inp_shexp.weight"), &[embed, 1], 0.1, 0.0, false);
    }
    let (mut kv, mut nkvs) = (Vec::new(), 1u64);
    s(&mut kv, "general.architecture");
    kv.extend(8u32.to_le_bytes());
    s(&mut kv, "qwen4exp");
    for (k, v) in [("block_count", LAYERS), ("context_length", 4096), ("embedding_length", embed), ("feed_forward_length", ff), ("expert_feed_forward_length", ff),
                   ("expert_shared_feed_forward_length", ff), ("expert_count", ne), ("expert_used_count", 2), ("attention.head_count", nh),
                   ("attention.head_count_kv", nkv), ("attention.key_length", hd), ("rope.dimension_count", hd), ("full_attention_interval", 2),
                   ("ssm.conv_kernel", conv), ("ssm.state_size", dk), ("ssm.group_count", nk), ("ssm.time_step_rank", nv), ("ssm.inner_size", inner),
                   ("hyper_connection.count", hc), ("hyper_connection.low_rank", rank), ("embedding_length_per_layer_input", embed / 2),
                   ("ple.heads_per_ngram", 1), ("ple.ngram_size", 3), ("ple.conv_kernel", 4), ("ple.eos_token_id", 0),
                   ("attention.indexer.head_count", QSA_H), ("attention.indexer.key_length", QSA_D), ("attention.indexer.top_k", 2048)] {
        if !moe && k.contains("expert") { continue; }
        s(&mut kv, &format!("qwen4exp.{k}"));
        kv.extend(4u32.to_le_bytes());
        kv.extend((v as u32).to_le_bytes());
        nkvs += 1;
    }
    for (k, v) in [("rope.freq_base", 10000f32), ("attention.layer_norm_rms_epsilon", 1e-6)] {
        s(&mut kv, &format!("qwen4exp.{k}"));
        kv.extend(6u32.to_le_bytes());
        kv.extend(v.to_le_bytes());
        nkvs += 1;
    }
    for (k, v) in [("ple.layer_multipliers", [1u32, 3, 5].as_slice()), ("ple.head_offsets", &[0, 8]), ("ple.head_vocab_sizes", &[8, 8])] {
        s(&mut kv, &format!("qwen4exp.{k}"));
        kv.extend(9u32.to_le_bytes());
        kv.extend(4u32.to_le_bytes());
        kv.extend((v.len() as u64).to_le_bytes());
        for x in v { kv.extend(x.to_le_bytes()); }
        nkvs += 1;
    }
    let mut f = Vec::new();
    f.extend(b"GGUF");
    f.extend(3u32.to_le_bytes());
    f.extend(nt.to_le_bytes());
    f.extend(nkvs.to_le_bytes());
    f.extend(kv);
    f.extend(hdr);
    while f.len() % 32 != 0 { f.push(0); }
    f.extend(body);
    std::fs::write(path, f).unwrap();
}

pub struct ModelFile(pub std::path::PathBuf);
impl Drop for ModelFile { fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); } }

pub fn model_file(q8: bool, moe: bool) -> ModelFile {
    // The routing profile a cache saves is found by the model's shape: not in the user's cache folder, and none from an
    // earlier run.
    static CACHE: std::sync::Once = std::sync::Once::new();
    CACHE.call_once(|| {
        let d = std::env::temp_dir().join(format!("strata_pipe_cache_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        // SAFETY: before this test binary's first model of this kind; the other readers of the variable accept any folder.
        unsafe { std::env::set_var("XDG_CACHE_HOME", d) }
    });
    static N: AtomicUsize = AtomicUsize::new(0);
    let p = std::env::temp_dir().join(format!("strata_pipe_{}_{}.gguf", std::process::id(), N.fetch_add(1, SeqCst)));
    write_model(&p, q8, moe);
    ModelFile(p)
}

/// What the tests do to one `Mem` card, and see of it.
#[derive(Default)]
pub struct Ctl {
    /// Fail (or panic) right after the `n`th next call of a kernel, its writes done.
    pub fault: Mutex<Option<(&'static str, usize, bool)>>,
    pub fail_sync_freed: AtomicBool,
    /// Sleep this long in every routing, so that forwards on several cards overlap.
    pub slow_us: AtomicU64,
    /// Cards inside a routing now and the most at once, shared by the cards of a split.
    pub at_once: Arc<(AtomicUsize, AtomicUsize)>,
    /// Reads, writes, waits and allocations so far, and the forwards of several rows at once (`step_rows`).
    pub ops: AtomicUsize,
    pub wide: AtomicUsize,
    /// Let the kernels of prompt chunks run: they do nothing but count. Off, reaching one is a failed test.
    pub chunks: AtomicBool,
    /// 1: the fault waits, once it is reached (then 2), until this is 3.
    pub hold: AtomicUsize,
}

const BASE: u64 = 0x10000;
pub struct Mem { id: u8, next: AtomicU64, mem: Mutex<Vec<u8>>, ctl: Arc<Ctl>, mailbox: Mutex<Vec<(u64, usize, usize)>> }

impl Mem {
    pub fn new(id: u8, ctl: Arc<Ctl>) -> Mem { Mem { id, next: AtomicU64::new(BASE), mem: Mutex::new(vec![]), ctl, mailbox: Mutex::new(vec![]) } }
    fn op(&self) { self.ctl.ops.fetch_add(1, SeqCst); }
    fn chunk(&self) -> R { assert!(self.ctl.chunks.load(SeqCst), "a kernel of a prompt chunk"); self.op(); Ok(()) }
    /// The host words of the CPU worker's mailbox at device address `a`.
    fn words(&self, a: u64) -> *mut u32 {
        let m = self.mailbox.lock().unwrap();
        let &(at, _, p) = m.iter().find(|&&(at, len, _)| (at..at + len as u64).contains(&a)).expect("a mailbox address");
        (p + (a - at) as usize) as *mut u32
    }
    fn rd(&self, a: u64, n: usize) -> Vec<u8> { self.op(); let a = (a - BASE) as usize; self.mem.lock().unwrap()[a..a + n].to_vec() }
    fn wr(&self, a: u64, v: &[u8]) { self.op(); let a = (a - BASE) as usize; self.mem.lock().unwrap()[a..a + v.len()].copy_from_slice(v); }
    fn fl(&self, a: u64, n: usize) -> Vec<f32> { self.rd(a, 4 * n).chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() }
    fn wf(&self, a: u64, v: &[f32]) { self.wr(a, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>()); }
    fn pos(&self, step: u64) -> usize { i32::from_le_bytes(self.rd(step, 4).try_into().unwrap()) as usize }
    /// `n` floats made of the bits of every input.
    fn mix(&self, tag: u64, ins: &[(u64, usize)], n: usize) -> Vec<f32> {
        let mut h = tag.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for &(a, len) in ins.iter().filter(|x| x.0 != 0) {
            for w in self.rd(a, len).chunks(8) {
                let mut b = [0u8; 8];
                b[..w.len()].copy_from_slice(w);
                h = (h ^ u64::from_le_bytes(b)).wrapping_mul(0x1000_0000_01B3).rotate_left(23);
            }
        }
        (0..n as u64).map(|i| {
            let mut z = h.wrapping_add((i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z >> 40) as f32) / 16_777_216.0 - 0.5
        }).collect()
    }
    fn to(&self, tag: u64, ins: &[(u64, usize)], out: u64, n: usize) { let v = self.mix(tag, ins, n); self.wf(out, &v); }
    fn w(t: &GpuTensor) -> (u64, usize) { (t.ptr, 64.min(4 * t.cols)) }
    fn did(&self, op: &'static str) -> anyhow::Result<()> {
        let mut f = self.ctl.fault.lock().unwrap();
        if let Some((o, n, panics)) = f.as_mut() && *o == op {
            if *n > 0 { *n -= 1; return Ok(()); }
            let p = *panics;
            *f = None;
            drop(f);
            if self.ctl.hold.compare_exchange(1, 2, SeqCst, SeqCst).is_ok() { while self.ctl.hold.load(SeqCst) != 3 { std::thread::yield_now(); } }
            if p { panic!("injected panic after {op}"); }
            anyhow::bail!("injected failure after {op}");
        }
        Ok(())
    }
}

type R = anyhow::Result<()>;
#[allow(clippy::too_many_arguments)]
impl Backend for Mem {
    fn name(&self) -> &'static str { "cuda" }
    fn device(&self) -> String { format!("mem {}", self.id) }
    fn card_id(&self) -> Option<[u8; 16]> { Some([self.id; 16]) }
    fn moe_mailbox_optional(&self) -> bool { true }
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
        self.op();
        self.did("alloc")?;
        let len = bytes.max(1);
        let a = self.next.fetch_add((len as u64).next_multiple_of(256), SeqCst);
        let end = (a - BASE) as usize + len;
        let mut m = self.mem.lock().unwrap();
        if m.len() < end { m.resize(end.next_multiple_of(1 << 20), 0); }
        Ok(Buf::new(a, len, ()))
    }
    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> R { anyhow::ensure!(off + src.len() <= dst.len()); self.wr(dst.addr() + off as u64, src); self.did("htod") }
    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> R { anyhow::ensure!(off + dst.len() <= src.len()); dst.copy_from_slice(&self.rd(src.addr() + off as u64, dst.len())); self.did("dtoh") }
    fn dtod(&self, s: &Buf, so: usize, d: &Buf, o: usize, n: usize) -> R { let v = self.rd(s.addr() + so as u64, n); self.wr(d.addr() + o as u64, &v); Ok(()) }
    fn memset(&self, d: &Buf) -> R { self.wr(d.addr(), &vec![0; d.len()]); Ok(()) }
    fn mem_info(&self) -> anyhow::Result<(usize, usize)> { self.op(); Ok((4 << 30, 8 << 30)) }
    fn sync(&self) -> R { self.op(); self.did("sync") }
    fn sync_freed(&self) -> R { self.op(); anyhow::ensure!(!self.ctl.fail_sync_freed.load(SeqCst), "injected: the card does not finish"); Ok(()) }
    fn graph(&self, _key: u64, f: &mut dyn FnMut() -> R) -> R { f() }
    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        let mut v = vec![0u32; words.max(1)].into_boxed_slice();
        let p = v.as_mut_ptr();
        let at = self.next.fetch_add((4 * words.max(1) as u64).next_multiple_of(256), SeqCst);
        self.mailbox.lock().unwrap().push((at, 4 * words.max(1), p as usize));
        Ok((Buf::new(at, 4 * words.max(1), v), p))
    }
    fn kv_words(&self, n: usize, _hd: usize) -> usize { n }
    fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> R { self.to(1, &[Self::w(w), (x, 4 * w.cols)], y, w.rows); self.did("gemv") }
    fn gemvn(&self, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize) -> R { if nt > 1 { self.ctl.wide.fetch_add(1, SeqCst); } for t in 0..nt { self.gemv(w, x + 4 * (t * xs) as u64, y + 4 * (t * ys) as u64)?; } Ok(()) }
    fn gemvq(&self, w: &GpuTensor, x: u64, xs: usize, _xq: u64, y: u64, ys: usize, nt: usize) -> R { self.gemvn(w, x, xs, y, ys, nt) }
    fn moe_gemv(&self, _ty: GgmlType, r: usize, c: usize, w: u64, s: usize, ids: u64, k: usize, x: u64, xs: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, _xq: u64) -> R {
        for j in 0..k {
            let id = self.pos(ids + 4 * j as u64);
            // Out of VRAM: a card leaves the rows as they were, and nothing uses them. Here `swiglu` mixes all rows, so zeros.
            if id as i32 == -1 {
                self.wf(y + 4 * (j * r) as u64, &vec![0.0; r]);
                if let Some((_, dy)) = pair { self.wf((y + 4 * (j * r) as u64).wrapping_add_signed(dy), &vec![0.0; r]); }
                continue;
            }
            let (wj, xj, yj) = (w + (id * s) as u64, x + 4 * (j / xg * xs) as u64, y + 4 * (j * r) as u64);
            self.to(2, &[(wj, 64), (xj, 4 * c)], yj, r);
            if let Some((dw, dy)) = pair { self.to(2, &[(wj.wrapping_add_signed(dw), 64), (xj, 4 * c)], yj.wrapping_add_signed(dy), r); }
        }
        Ok(())
    }
    fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> R { Ok(()) }
    fn rms_norm(&self, x: u64, xs: usize, w: u64, out: u64, os: usize, n: usize, rows: usize, _eps: f32) -> R {
        for r in 0..rows { self.to(3, &[(w, 4 * n), (x + 4 * (r * xs) as u64, 4 * n)], out + 4 * (r * os) as u64, n); }
        Ok(())
    }
    fn rms_norm_q(&self, x: u64, xs: usize, w: u64, out: u64, os: usize, n: usize, rows: usize, eps: f32, _xq: u64, res: u64) -> R {
        if res != 0 { self.add(x, res, rows * n)?; }
        self.rms_norm(x, xs, w, out, os, n, rows, eps)
    }
    fn hc_silu(&self, x: u64, _sc: f32, n: usize) -> R { self.to(4, &[(x, 4 * n)], x, n); Ok(()) }
    fn hc_mix(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, _nt: usize) -> R { self.to(5, &[(xn, 4 * n * hc), (g, 4 * n * hc)], out, n); Ok(()) }
    fn hc_write(&self, r: u64, out: u64, inj: u64, n: usize, hc: usize, _nt: usize, clear: bool) -> R {
        let (mut v, o, j) = (self.fl(r, n * hc), self.fl(out, n), self.fl(inj, hc));
        for (i, x) in v.iter_mut().enumerate() { *x = *x * 0.5 + o[i % n] * (1.0 + j[i / n]); }
        self.wf(r, &v);
        if clear { self.wf(out, &vec![0.0; n]); }
        self.did("hc_write")
    }
    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> R {
        for r in 0..rows { let a = argmax(&self.fl(x + 4 * (r * n) as u64, n)) as i32; self.wr(out + 4 * r as u64, &a.to_le_bytes()); }
        self.did("argmax")
    }
    fn l2_norm(&self, x: u64, n: usize, _p: usize, _s: usize, _r: usize, _eps: f32) -> R { self.to(6, &[(x, 4 * n)], x, n); Ok(()) }
    fn rope_pairs(&self, x: u64, s: usize, heads: usize, _per: usize, nr: usize, step: u64, _base: f32, _lo: usize, _hi: usize) -> R {
        for h in 0..heads { let a = x + 4 * (h * s) as u64; self.to(7, &[(a, 4 * nr), (step, 4)], a, nr); }
        Ok(())
    }
    fn rms_norm_rope_kv(&self, x: u64, xs: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, nr: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> R {
        self.rms_norm_rope(x, xs, w, out, n, rows, eps, per, nr, step, base)?;
        self.kv_store(out, v, kc, vc, rows * n, 1, step, n)
    }
    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, _t: usize, step: u64, _hd: usize) -> R {
        let at = (2 * n * self.pos(step)) as u64;
        for (from, to) in [(k, kc), (v, vc)] { let b: Vec<u8> = self.fl(from, n).iter().flat_map(|x| half::f16::from_f32(*x).to_le_bytes()).collect(); self.wr(to + at, &b); }
        self.did("kv_store")
    }
    fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, _part: u64, step: u64, nh: usize, nkv: usize, hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> R {
        let rows = 2 * nkv * hd * (self.pos(step) + 1);
        self.to(8, &[(q, 4 * nh * hd), (qg, 4 * nh * hd), (kc, rows), (vc, rows)], out, nh * hd);
        self.did("attn")
    }
    fn attn_decode_q(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, sc: f32, gq: i32, nt: usize, _xq: u64, sel: u64, _sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        self.attn_decode_gq(q, kc, vc, qg, out, part, step, nh, nkv, hd, sc, gq, nt, sink, win)?;
        self.to(9, &[(out, 4 * nh * hd), (sel, 16)], out, nh * hd);
        Ok(0)
    }
    fn qsa_pool(&self, ik: u64, ring: u64, pool: u64, w: u64, step: u64, _t: usize, _nr: usize, _base: f32, _eps: f32, _off: usize) -> R {
        let p = self.pos(step);
        self.to(10, &[(ik, 4 * QSA_D), (w, 64), (step, 4)], ring + 4 * (p % (QSA_RING / QSA_D) * QSA_D) as u64, QSA_D);
        let ins: Vec<_> = (p / QSA_POOL * QSA_POOL..=p).map(|q| (ring + 4 * (q % (QSA_RING / QSA_D) * QSA_D) as u64, 4 * QSA_D)).collect();
        self.to(11, &ins, pool + 4 * (p / QSA_POOL * QSA_D) as u64, QSA_D);
        Ok(())
    }
    fn qsa_select(&self, q: u64, pool: u64, _score: u64, sel: u64, _mask: u64, step: u64, _r0: usize, _rows: usize, _nbs: usize, _top: usize, _sst: usize, _mw: usize, _win: usize, _par: bool) -> R {
        let p = self.pos(step);
        self.to(12, &[(q, 4 * QSA_H * QSA_D), (pool, 4 * QSA_D * (p / QSA_POOL + 1))], sel, 4);
        Ok(())
    }
    fn add(&self, x: u64, y: u64, n: usize) -> R { let v: Vec<f32> = self.fl(x, n).iter().zip(self.fl(y, n)).map(|(a, b)| a + b).collect(); self.wf(x, &v); Ok(()) }
    fn swiglu(&self, g: u64, u: u64, n: usize) -> R { self.to(13, &[(g, 4 * n), (u, 4 * n)], g, n); Ok(()) }
    fn conv_silu(&self, qkv: u64, st: u64, w: u64, y: u64, ch: usize, kw: usize, _nn: usize, _eps: f32) -> R {
        self.to(14, &[(qkv, 4 * ch), (st, 4 * (kw - 1) * ch), (w, 64)], y, ch);
        self.to(15, &[(qkv, 4 * ch), (st, 4 * (kw - 1) * ch)], st, (kw - 1) * ch);
        self.did("conv")
    }
    fn deltanet(&self, y: u64, s: u64, b: u64, g: u64, _dt: u64, _a: u64, o: u64, _nk: usize, nv: usize, _il: bool, dk: usize, dv: usize, _sc: f32, _t: usize, ych: usize, _snap: u64, _ns: usize) -> R {
        let n = nv * dv * dk;
        self.to(16, &[(y, 4 * ych), (s, 4 * n), (b, 4 * nv), (g, 4 * nv)], o, nv * dv);
        self.to(17, &[(y, 4 * ych), (s, 4 * n)], s, n);
        self.did("deltanet")
    }
    fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, h: usize, _eps: f32) -> R { self.to(18, &[(o, 4 * n * h), (w, 64), (z, 4 * n * h)], o, n * h); Ok(()) }
    fn norm_gate_sig(&self, o: u64, w: u64, z: u64, n: usize, h: usize, eps: f32, _xq: u64) -> anyhow::Result<u64> { self.norm_gate(o, w, z, n, h, eps)?; Ok(0) }
    fn ple_gate(&self, k: u64, q: u64, v: u64, out: u64, n: usize, hc: usize, _nt: usize) -> R { self.to(19, &[(k, 4 * n * hc), (q, 4 * n * hc), (v, 4 * n)], out, n * hc); Ok(()) }
    fn ple_conv(&self, r: u64, g: u64, norm: u64, _kw: u64, ring: u64, step: u64, d: usize, _nt: usize) -> R {
        let row = self.fl(norm, d);
        self.wf(ring + 4 * (self.pos(step) % 16 * d) as u64, &row);
        // The rows of this sequence only: older ones stay in the ring, as on a card.
        let p = self.pos(step);
        let mut ins = vec![(g, 4 * d)];
        ins.extend([9, 6, 3, 0].into_iter().filter_map(|b| p.checked_sub(b)).map(|q| (ring + 4 * (q % 16 * d) as u64, 4 * d)));
        let v = self.mix(20, &ins, d);
        let v: Vec<f32> = self.fl(r, d).iter().zip(v).map(|(a, b)| a + b).collect();
        self.wf(r, &v);
        self.did("ple")
    }
    fn moe_route(&self, p: u64, n: usize, k: usize, _es: f32, tbl: u64, ids: u64, wts: u64, sl: u64, wh: u64, h: u64, mb: u64, nh: usize, ho: usize, step: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hm: i32) -> R {
        let (now, most) = &*self.ctl.at_once;
        most.fetch_max(now.fetch_add(1, SeqCst) + 1, SeqCst);
        let us = self.ctl.slow_us.load(SeqCst);
        if us > 0 { std::thread::sleep(std::time::Duration::from_micros(us)); }
        let l = self.fl(p, n);
        let mut o: Vec<usize> = (0..n).collect();
        o.sort_by(|&a, &b| l[b].total_cmp(&l[a]).then(a.cmp(&b)));
        for (j, &e) in o[..k].iter().enumerate() {
            let at = 4 * j as u64;
            self.wr(ids + at, &(e as i32).to_le_bytes());
            self.wr(sl + at, &self.rd(tbl + 4 * e as u64, 4));
            self.wf(wts + at, &[l[e]]);
            let s = self.pos(tbl + 4 * e as u64) as i32;
            self.wf(wh + at, &[if s >= 0 { l[e] } else { 0.0 }]);
            // An expert out of VRAM: the CPU worker computes it (`moe_route` in kernels.cu).
            if mb != 0 { let m = self.words(mb); unsafe { m.add(32 + j).write_volatile(e as u32); m.add(32 + k + j).write_volatile(l[e].to_bits()); m.add(32 + 2 * k + j).write_volatile(s as u32); } }
        }
        if mb != 0 {
            let (m, seq) = (self.words(mb), self.pos(step + 4) as u32);
            let missed = (0..k).any(|j| self.pos(sl + 4 * j as u64) as i32 == -1);
            unsafe {
                m.add(1).write_volatile(1);
                if missed { for (i, v) in self.fl(h, nh).into_iter().enumerate() { m.add(ho + i).write_volatile(v.to_bits()); } }
                std::sync::atomic::fence(SeqCst);
                m.add(if missed { 0 } else { 2 }).write_volatile(seq);
            }
        }
        now.fetch_sub(1, SeqCst);
        self.did("route")
    }
    /// Adds to `x`, as the kernel does: what an interrupted forward left there would go into the next one.
    fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, _sg: u64, mb: u64, yo: usize, step: u64, sl: u64, n: usize, _t: usize) -> R {
        let (mut v, y, w) = (self.fl(x, n), self.fl(ye, n * k), self.fl(w, k));
        for j in (0..k).filter(|&j| w[j] != 0.0) { for i in 0..n { v[i] += w[j] * y[j * n + i]; } }
        if mb != 0 && (0..k).any(|j| self.pos(sl + 4 * j as u64) as i32 == -1) {
            let (m, seq, t0) = (self.words(mb), self.pos(step + 4) as u32, std::time::Instant::now());
            while unsafe { m.add(16).read_volatile() } != seq { assert!(t0.elapsed().as_secs() < 20, "the CPU worker does not answer"); std::thread::yield_now(); }
            std::sync::atomic::fence(SeqCst);
            for (i, v) in v.iter_mut().enumerate() { *v += f32::from_bits(unsafe { m.add(yo + i).read_volatile() }); }
        }
        if sh != 0 { for (a, b) in v.iter_mut().zip(self.fl(sh, n)) { *a += b; } }
        self.wf(x, &v);
        self.did("combine")
    }
    // Not on the path of one token (`Ctl::chunks`).
    fn gemm(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: u64, _: usize, _: i32) -> R { self.chunk() }
    fn gemm_dense(&self, _: &GpuTensor, _: usize, _: u64, _: usize, _: u64, _: usize, _: i32) -> R { self.chunk() }
    fn dequant(&self, _: &GpuTensor, _: usize, _: u64) -> R { self.chunk() }
    fn ssm_gates(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) -> R { self.chunk() }
    fn conv_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: u64, _: usize) -> R { self.chunk() }
    fn dflash2_conv(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: usize) -> R { self.chunk() }
    fn attn_prefill_m(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32, _: u64, _: usize, _: u64, _: usize) -> R { self.chunk() }
    fn moe_combine_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> R { self.chunk() }
    fn router_topk(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: usize, _: bool) -> R { self.chunk() }
    fn hadamard(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize) -> R { self.chunk() }
}

/// The model over `cards` `Mem` cards with `ns` slots, and the cards' controls.
pub fn load<'a>(m: &'a Model<'a>, cards: usize, ns: usize, ctx: usize) -> (GpuModel<'a>, Vec<Arc<Ctl>>) {
    let at_once = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
    let ctl: Vec<_> = (0..cards).map(|_| Arc::new(Ctl { at_once: at_once.clone(), ..Default::default() })).collect();
    let gpus = ctl.iter().enumerate().map(|(i, c)| Box::new(Mem::new(i as u8, c.clone())) as Box<dyn Backend>).collect();
    let mut gm = GpuModel::load_split(m, gpus, ctx, 16, 0, 0, ns).unwrap();
    gm.short = usize::MAX;
    (gm, ctl)
}

/// The logits after a prompt. On `Mem` token by token: it has the kernels of one token only.
pub fn feed(gm: &mut GpuModel, ids: &[u32]) -> Vec<f32> {
    if gm.short != usize::MAX { return gm.prefill(ids).unwrap(); }
    ids.iter().fold(vec![], |_, &t| gm.step(t).unwrap())
}

pub fn prompt(slot: usize, n: usize) -> Vec<u32> { (0..n).map(|i| ((i * 7 + 3 * slot + 1 + i / 5) % VOCAB) as u32).collect() }
/// The token fed at reply step `i`, whatever the model says (teacher forcing).
pub fn forced(slot: usize, i: usize) -> u32 { ((i * 11 + 5 * slot + 2) % VOCAB) as u32 }
pub fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() }
