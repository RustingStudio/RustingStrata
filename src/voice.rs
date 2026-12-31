//! MiniCPM-o voice sessions. Language decoding and waveform output run on
//! separate threads so the model can listen while its reply is being spoken.
use super::{Engine, Runner, TextModel, Tokenizer};
use anyhow::{Context, Result, bail, ensure};
use rusting_strata::{
    ops,
    speech::{Decoder, TextRow},
    vision,
};
use std::{
    ffi::{CString, c_char, c_void},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    time::Instant,
};

#[derive(clap::Args, Debug)]
pub(super) struct Options {
    #[arg(long)]
    model: PathBuf,
    /// Absolute path to a trusted native RustingStrata Token2Wav library.
    #[arg(long)]
    voice_lib: PathBuf,
    /// Speech decoder and Token2Wav backend. GPU selection also accelerates duplex audio input.
    #[arg(long, default_value = "cpu",value_parser=["cpu","cuda","vulkan"])]
    voice_device: String,
    /// Read this text aloud.
    #[arg(long, required_unless_present = "duplex", conflicts_with = "duplex")]
    text: Option<String>,
    /// Stream 16 kHz mono PCM16 from stdin, writing 24 kHz mono PCM16 to stdout.
    #[arg(long)]
    duplex: bool,
    /// Destination WAV for --text. Without this option stdout is raw PCM16.
    #[arg(long, conflicts_with = "duplex")]
    output: Option<PathBuf>,
}

type Open = unsafe extern "C" fn(*const c_char, *const c_char) -> *mut c_void;
type Close = unsafe extern "C" fn(*mut c_void);
type Push = unsafe extern "C" fn(*mut c_void, *const i32, i32, i32, i32, *mut f32, i32) -> i32;

struct Wave {
    session: *mut c_void,
    close: Close,
    push: Push,
    _lib: libloading::Library,
}
impl Wave {
    fn new(path: &Path, dir: &Path, device: &str) -> Result<Self> {
        ensure!(path.is_absolute(), "--voice-lib must be an absolute path");
        let dir = dir.join("token2wav-gguf");
        for file in [
            "encoder",
            "flow_matching",
            "flow_extra",
            "causal_hift",
            "prompt_cache",
        ] {
            ensure!(
                dir.join(format!("{file}.gguf")).is_file(),
                "missing token2wav-gguf/{file}.gguf"
            );
        }
        let root = CString::new(dir.to_str().context("non-UTF8 model directory")?)?;
        let device = CString::new(device)?;
        // SAFETY: the operator explicitly supplies the trusted native plugin.
        // Its versioned ABI is in tools/minicpm-voice/voice.cpp. The library
        // outlives the pointers and session, which stay on this worker.
        unsafe {
            let lib = libloading::Library::new(path)?;
            let open = *lib.get::<Open>(b"rs_voice_open_v1")?;
            let close = *lib.get::<Close>(b"rs_voice_close_v1")?;
            let push = *lib.get::<Push>(b"rs_voice_push_v1")?;
            let session = open(root.as_ptr(), device.as_ptr());
            ensure!(!session.is_null(), "could not initialize Token2Wav");
            Ok(Self {
                session,
                close,
                push,
                _lib: lib,
            })
        }
    }
    fn pcm(&mut self, codes: &[i32], first: bool, last: bool) -> Result<Vec<u8>> {
        let mut out = vec![0f32; 96000];
        // SAFETY: both slices are valid for their reported lengths and are
        // borrowed only for this call. The native side checks the capacity.
        let n = unsafe {
            (self.push)(
                self.session,
                codes.as_ptr(),
                codes.len().try_into()?,
                first.into(),
                last.into(),
                out.as_mut_ptr(),
                out.len() as i32,
            )
        };
        ensure!(n >= 0 && n as usize <= out.len(), "Token2Wav failed");
        out.truncate(n as usize);
        ensure!(out.iter().all(|v| v.is_finite()), "non-finite waveform");
        Ok(out
            .into_iter()
            .flat_map(|x| ((x * 32768.).round() as i16).to_le_bytes())
            .collect())
    }
}
impl Drop for Wave {
    fn drop(&mut self) {
        // SAFETY: sole owner of a successfully opened session.
        unsafe { (self.close)(self.session) }
    }
}

fn wav(data: &[u8], rate: u32) -> Vec<u8> {
    let len = data.len() as u32;
    let mut w = b"RIFF".to_vec();
    w.extend((36 + len).to_le_bytes());
    w.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    w.extend(rate.to_le_bytes());
    w.extend((2 * rate).to_le_bytes());
    w.extend(b"\x02\0\x10\0data");
    w.extend(len.to_le_bytes());
    w.extend(data);
    w
}
struct Job {
    epoch: u64,
    rows: Vec<TextRow>,
}
fn worker(
    opts: &Options,
    dir: &Path,
    rx: mpsc::Receiver<Job>,
    epoch: &AtomicU64,
    ready: mpsc::Sender<()>,
) -> Result<()> {
    let mut decoder = Decoder::open(dir)?;
    if opts.voice_device != "cpu" {
        decoder.use_gpu(&opts.voice_device)?;
    }
    let mut wave = Wave::new(&opts.voice_lib, dir, &opts.voice_device)?;
    ready.send(())?;
    for job in rx {
        let cancelled = || epoch.load(Ordering::Acquire) != job.epoch;
        if cancelled() {
            continue;
        }
        let mut first = true;
        let mut data = vec![];
        let mut samples = 0;
        let start = Instant::now();
        decoder.speak(
            &job.rows,
            |codes, last| {
                if cancelled() {
                    return Ok(false);
                }
                let pcm = wave.pcm(codes, first, last)?;
                first = false;
                if cancelled() {
                    return Ok(false);
                }
                if samples == 0 && !pcm.is_empty() {
                    eprintln!("voice: first PCM in {:.3} s", start.elapsed().as_secs_f64());
                }
                samples += pcm.len() / 2;
                if opts.output.is_some() {
                    data.extend(pcm);
                } else {
                    let mut out = std::io::stdout().lock();
                    out.write_all(&pcm)?;
                    out.flush()?;
                }
                Ok(true)
            },
            cancelled,
        )?;
        if !cancelled() {
            ensure!(samples > 0, "empty speech");
            if let Some(path) = &opts.output {
                std::fs::write(path, wav(&data, 24000))?;
            }
            eprintln!(
                "voice: {:.3} s audio in {:.3} s",
                samples as f64 / 24000.,
                start.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

struct Session<'a, 'b> {
    runner: &'a mut Runner<'b>,
    tok: &'a Tokenizer,
    norm: Vec<f32>,
    eps: f32,
    ctx: usize,
    tx: mpsc::SyncSender<Job>,
    epoch: Arc<AtomicU64>,
}
impl Session<'_, '_> {
    fn token(&self, s: &str) -> Result<u32> {
        self.tok
            .token_id(s)
            .with_context(|| format!("missing MiniCPM-o marker {s}"))
    }
    fn row(&mut self, token: u32) -> Result<(Vec<f32>, TextRow)> {
        let (logits, x) = match self.runner {
            Runner::Cpu(m, st) => m.step_h(st, token),
            Runner::Gpu(g) => (g.step(token)?, g.hidden()?),
            _ => bail!("voice requires a local MiniCPM-o model"),
        };
        ensure!(x.len() == self.norm.len(), "wrong language hidden size");
        let mut hidden = vec![0.; x.len()];
        ops::rms_norm(&x, &self.norm, self.eps, &mut hidden);
        Ok((logits, TextRow { token, hidden }))
    }
    fn enqueue(&self, rows: Vec<TextRow>) -> Result<()> {
        if !rows.is_empty() {
            self.tx
                .send(Job {
                    rows,
                    epoch: self.epoch.load(Ordering::Acquire),
                })
                .map_err(|_| anyhow::anyhow!("voice worker stopped"))?;
        }
        Ok(())
    }
    fn read_text(&mut self, text: &str) -> Result<()> {
        let prefix = self.tok.encode("<|im_start|>user\nRead the following text aloud.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>")?;
        let ids = self.tok.encode(text)?;
        ensure!(
            !ids.is_empty() && ids.len() <= 512 && ids.len() + prefix.len() <= self.ctx,
            "text needs 1 to 512 tokens and must fit --ctx"
        );
        ensure!(
            !ids.iter().any(|id| self.tok.is_special(*id)),
            "unexpected control token in speech text"
        );
        self.runner.prefill(&prefix)?;
        let rows = ids
            .into_iter()
            .map(|id| self.row(id).map(|(_, r)| r))
            .collect::<Result<Vec<_>>>()?;
        self.enqueue(rows)
    }
    fn unit(&mut self, rows: &[Vec<f32>], pending: &mut Vec<TextRow>) -> Result<bool> {
        let id = |s: &str| self.token(s);
        let (listen, speak, turn, tts_end, chunk, tts_chunk, pad) = (
            id("<|listen|>")?,
            id("<|speak|>")?,
            id("<|turn_eos|>")?,
            id("<|tts_eos|>")?,
            id("<|chunk_eos|>")?,
            id("<|chunk_tts_eos|>")?,
            id("<unk>")?,
        );
        // Earlier mixed quantizations have <unit> but no slot delimiters.
        let slots = self.tok.token_id("<user_audio_slot>").is_some();
        let mut logits = self.runner.step(self.token("<unit>")?)?;
        if slots {
            self.runner.step(self.token("<user_audio_slot>")?)?;
        }
        for row in rows {
            logits = match self.runner {
                Runner::Cpu(m, st) => m.step_embed(st, row.clone(), st.rope_pos, pad),
                Runner::Gpu(g) => g.step_audio(row, pad)?,
                _ => bail!("duplex needs a local model"),
            };
        }
        if slots {
            self.runner.step(self.token("</user_audio_slot>")?)?;
            logits = self.runner.step(self.token("<ai_spoken_slot>")?)?;
        }
        let talking = logits[speak as usize] > logits[listen as usize];
        let mut stop = listen;
        let mut done = false;
        let mut sentence_end = false;
        if talking {
            let mut l = self.runner.step(speak)?;
            stop = chunk;
            let mut text = vec![];
            for _ in 0..10 {
                l[listen as usize] = f32::NEG_INFINITY;
                l[speak as usize] = f32::NEG_INFINITY;
                let id = ops::argmax(&l) as u32;
                if id == chunk || id == tts_chunk {
                    stop = id;
                    break;
                }
                if id == turn || id == tts_end || self.tok.eos_ids().contains(&id) {
                    self.runner.step(id)?;
                    done = true;
                    break;
                }
                let (next, row) = self.row(id)?;
                l = next;
                if !self.tok.is_special(id) {
                    text.push(id);
                    pending.push(row);
                }
            }
            let spoken = self.tok.decode(&text)?;
            sentence_end = ends_sentence(&spoken);
            eprintln!("speak: {spoken}");
        } else {
            done = true;
            eprintln!("listen");
        }
        self.runner.step(stop)?;
        if slots {
            self.runner.step(self.token("</ai_spoken_slot>")?)?;
        }
        self.runner.step(self.token("</unit>")?)?;
        // Render a complete sentence while listening for the next unit.
        // Waiting for a separate turn marker can add a second of silence.
        if done || sentence_end || pending.len() >= 24 {
            self.enqueue(std::mem::take(pending))?;
        }
        Ok(talking && !done)
    }

    fn duplex(&mut self, dir: &Path, voice_device: &str) -> Result<()> {
        use std::io::IsTerminal;
        ensure!(
            !std::io::stdout().is_terminal(),
            "pipe duplex PCM stdout to an audio player or file"
        );
        let path = vision::audio::sibling(&dir.join("model.gguf"))?;
        let device = if voice_device != "cpu" {
            Some(rusting_strata::backend::open(Some(voice_device), 0)?)
        } else {
            None
        };
        let audio = vision::audio::Encoder::open(&path, device)?;
        let prefix = self.tok.encode("<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.<|im_end|>\n")?;
        ensure!(self.ctx > prefix.len() + 40, "raise --ctx for duplex");
        self.runner.prefill(&prefix)?;
        let mut input = std::io::stdin().lock();
        let mut buf = [0u8; 32000];
        let mut pending = Vec::new();
        let mut talking = false;
        let mut quiet = true;
        while read_unit(&mut input, &mut buf)? {
            let start = Instant::now();
            let pos = match self.runner {
                Runner::Cpu(_, s) => s.pos,
                Runner::Gpu(g) => g.pos,
                _ => unreachable!(),
            };
            if pos + 40 > self.ctx {
                self.enqueue(std::mem::take(&mut pending))?;
                self.runner.reset()?;
                self.runner.prefill(&prefix)?;
                eprintln!("voice: context restarted");
            }
            // Cancel unplayed speech on a fresh onset, including while the
            // waveform worker is rendering the preceding turn.
            let active = voiced(&buf);
            if active && quiet {
                self.epoch.fetch_add(1, Ordering::AcqRel);
                if talking {
                    pending.clear();
                }
            }
            quiet = !active;
            let rows = audio.encode(&wav(&buf, 16000))?;
            talking = self.unit(&rows, &mut pending)?;
            eprintln!("voice: input unit {:.3} s", start.elapsed().as_secs_f64());
        }
        self.enqueue(pending)
    }
}
fn ends_sentence(text: &str) -> bool {
    text.trim_end()
        .ends_with(['.', '?', '!', '。', '？', '！', '…'])
}
fn voiced(data: &[u8]) -> bool {
    data.chunks_exact(2)
        .filter(|s| i16::from_le_bytes([s[0], s[1]]).unsigned_abs() > 800)
        .take(160)
        .count()
        == 160
}
fn read_unit(r: &mut impl Read, buf: &mut [u8]) -> Result<bool> {
    let mut n = 0;
    while n < buf.len() {
        let k = r.read(&mut buf[n..])?;
        if k == 0 {
            break;
        }
        n += k;
    }
    ensure!(n % 2 == 0, "partial PCM16 sample");
    buf[n..].fill(0);
    Ok(n > 0)
}

pub(super) fn run(opts: Options, mut engine: Engine) -> Result<()> {
    use std::io::IsTerminal;
    ensure!(
        opts.output.is_some() || !std::io::stdout().is_terminal(),
        "pipe voice PCM stdout to a player or use --output"
    );
    ensure!(
        engine.rpc.is_empty() && engine.device.len() == 1,
        "voice needs one local device"
    );
    let dir = opts.model.parent().context("missing model directory")?;
    let g = engine.open_model(&opts.model)?;
    let tok = Tokenizer::from_gguf(&g)?;
    ensure!(tok.is_minicpm_o55(), "voice requires MiniCPM-o 5.5");
    let margin = if engine.margin_given() {
        super::vram_margins(&engine.vram_margin, &engine.device)?[0]
    } else {
        0
    };
    if opts.voice_device != "cpu" {
        ensure!(engine.device == [0], "GPU voice uses device 0");
        if engine.gpu {
            let reserve = if opts.duplex { 4096 } else { 2816 };
            engine.vram_margin = vec![
                margin
                    .checked_add(reserve)
                    .context("invalid VRAM margin")?
                    .to_string(),
            ];
        }
    }
    if opts.duplex && engine.gpu {
        // The language runner already reserved room for the audio backend.
        vision::use_gpu(engine.backend.clone(), engine.device[0], margin << 20);
    }
    let TextModel::Standard(m) = engine.load_text_model(&g, None)? else {
        bail!("missing MiniCPM-o language model")
    };
    ensure!(m.cfg.n_embd == 2048, "invalid MiniCPM-o embedding size");
    let norm = m.w.get("output_norm.weight")?.to_f32();
    let mut runner = engine.runner(&m, &opts.model)?;
    // Expert placement has left room for speech. Only the user's margin
    // must stay free once the speech models occupy that space.
    if opts.voice_device != "cpu"
        && let Runner::Gpu(g) = &runner
    {
        g.gpu.set_vram_margin(margin << 20);
    }
    let (tx, rx) = mpsc::sync_channel(4);
    let (ready, initialized) = mpsc::channel();
    let epoch = Arc::new(AtomicU64::new(0));
    std::thread::scope(|scope| -> Result<()> {
        let output = scope.spawn(|| worker(&opts, dir, rx, &epoch, ready));
        let result = if initialized.recv().is_ok() {
            let mut s = Session {
                runner: &mut runner,
                tok: &tok,
                norm,
                eps: m.cfg.eps,
                ctx: engine.ctx,
                tx,
                epoch: epoch.clone(),
            };
            if let Some(text) = &opts.text {
                s.read_text(text)
            } else {
                s.duplex(dir, &opts.voice_device)
            }
        } else {
            drop(tx);
            output
                .join()
                .map_err(|_| anyhow::anyhow!("voice worker panicked"))?
                .context("voice initialization failed")?;
            bail!("voice worker stopped during initialization")
        };
        output
            .join()
            .map_err(|_| anyhow::anyhow!("voice worker panicked"))??;
        result
    })?;
    runner.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn duplex_flushes_sentences() {
        assert!(ends_sentence(" is Paris. "));
        assert!(ends_sentence("你好！"));
        assert!(!ends_sentence("The capital of France"));
        assert!(!ends_sentence(""));
    }

    #[test]
    fn duplex_frames_pad_and_validate() {
        let mut buf = [9; 32000];
        assert!(read_unit(&mut &[1u8, 2][..], &mut buf).unwrap());
        assert_eq!(&buf[..4], &[1, 2, 0, 0]);
        assert_eq!(vision::audio::tokens(&wav(&buf, 16000)).unwrap(), 10);
        assert!(!voiced(&buf));
        assert!(voiced(&[42; 32000]));
        assert!(!read_unit(&mut &[][..], &mut buf).unwrap());
        assert!(read_unit(&mut &[1][..], &mut buf).is_err());
    }
}
