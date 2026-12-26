mod common;
use rusting_strata::{gguf::Gguf, ops::argmax, spark::Spark, tokenizer::Tokenizer};

#[test]
#[ignore = "set STRATA_SPARK11_DIR to the four Spark V1.1 Chat GGUFs and use a CUDA device"]
fn dialog27_cuda_matches_cpu() -> anyhow::Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("STRATA_SPARK11_DIR")?);
    let _guard = common::gpu_lock();
    for fmt in ["F32", "F8", "Q6_K", "Q4_K"] {
        let g = Gguf::open(&dir.join(format!("SparkV1.1-50M-chat-{fmt}.gguf")))?;
        let tok = Tokenizer::from_gguf(&g)?;
        let mut cpu = Spark::new(&g, 2048)?;
        let mut gpu = Spark::new_cuda(&g, 2048, 0)?;
        let prompt = tok.encode_special("<|user|>Tell me something cool<|assistant|>", true)?;
        assert_eq!(prompt, [16375, 51, 515, 573, 1243, 2932, 16376]);
        assert!(tok.eos_ids().contains(&16378));
        let check = |a: &[f32], b: &[f32]| {
            assert_eq!(a.len(), 16384);
            assert_eq!(b.len(), a.len());
            assert_eq!(argmax(a), argmax(b), "{fmt}");
            let max = a
                .iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max);
            assert!(max < 0.002, "{fmt} max logit error {max}");
        };
        let mut a = cpu.prefill(&prompt)?;
        let mut b = gpu.prefill(&prompt)?;
        for _ in 0..12 {
            check(&a, &b);
            let id = argmax(&a) as u32;
            a = cpu.prefill(&[id])?;
            b = gpu.prefill(&[id])?;
        }
        // Exercise the tiled projections, resets, chunk boundary, read-only
        // repeat states and decode on both sides of the sliding window.
        let n = if fmt == "F32" { 1023 } else { 41 };
        let ids: Vec<_> = (0..n).map(|i| (i * 397 + 211) % 16375).collect();
        cpu.reset();
        assert_eq!(gpu.reuse_prefix(&ids), 0);
        let mut processed = 0;
        check(
            &cpu.prefill(&ids)?,
            &gpu.prefill_with(&ids, |n| processed += n)?,
        );
        assert_eq!(processed, n as usize);
        assert!(gpu.prefill(&[16384]).is_err());
        for id in [42, 16376, 10000] {
            check(&cpu.prefill(&[id])?, &gpu.prefill(&[id])?);
        }
    }
    Ok(())
}

#[test]
#[ignore = "set STRATA_SPARK11_DIR to the Spark V1.1 Chat GGUFs"]
fn dialog27_think_flag() -> anyhow::Result<()> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let model = std::path::PathBuf::from(std::env::var("STRATA_SPARK11_DIR")?)
        .join("SparkV1.1-50M-chat-F32.gguf");
    let question = "What is 2 + 2?";
    let worked = "<think>2 + 2 = 4.</think>\n4";
    for (flags, answer) in [
        (&[][..], worked),
        (&["--think"][..], worked),
        (&["--think", "false"][..], "4"),
    ] {
        let mut child = Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
            .arg("chat")
            .arg("--model")
            .arg(&model)
            .args(["--temp", "0", "-n", "24"])
            .args(flags)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        writeln!(child.stdin.take().unwrap(), "{question}")?;
        let out = child.wait_with_output()?;
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            String::from_utf8(out.stdout)?.contains(&format!("> {answer}\n")),
            "{flags:?}"
        );
    }
    for (flags, prompt) in [
        (&[][..], question),
        (
            &["--think"][..],
            "<|user|>/think What is 2 + 2?<|assistant|>",
        ),
    ] {
        let out = Command::new(env!("CARGO_BIN_EXE_rustingstrata"))
            .arg("generate")
            .arg("--model")
            .arg(&model)
            .args(flags)
            .args(["--temp", "0", "-n", "24", "--prompt", prompt])
            .output()?;
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8(out.stdout)?.trim(), worked);
    }
    Ok(())
}
