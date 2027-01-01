//! The card's copies of a model file's weights, which are found by their host address, against the next file mapped at that address.
//! Its own test binary: it opens the process-wide GPU path on one backend after the other.
mod common;
use rusting_strata::{deepseek::mat::{self, Mat}, gguf::Gguf};

const ROWS: usize = 64;
const COLS: usize = 256;
const DENSE: &str = "output.weight";
const EXPERTS: &str = "blk.0.ffn_up_exps.weight";

/// A file with a dense matrix and two experts, all of whose weights are `w`.
fn write(path: &std::path::Path, w: f32) {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend(2u64.to_le_bytes());
    b.extend(0u64.to_le_bytes());
    for (name, dims, at) in [(DENSE, &[COLS, ROWS][..], 0), (EXPERTS, &[COLS, ROWS, 2], 4 * ROWS * COLS)] {
        b.extend((name.len() as u64).to_le_bytes());
        b.extend(name.as_bytes());
        b.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { b.extend((d as u64).to_le_bytes()); }
        b.extend(0u32.to_le_bytes());
        b.extend((at as u64).to_le_bytes());
    }
    b.resize(b.len().next_multiple_of(32), 0);
    for _ in 0..3 * ROWS * COLS { b.extend(w.to_le_bytes()); }
    std::fs::write(path, b).unwrap();
}

/// The weight the card computes with for the file's dense matrix and for its second expert.
fn run(g: &Gguf) -> [f32; 2] {
    [Mat::load(g, DENSE).unwrap(), Mat::load(g, EXPERTS).unwrap().expert(1, 2)].map(|m| {
        assert!(!m.host_only(), "the weights are not on the card");
        let mut y = vec![0.0; ROWS];
        m.matvec(&[1.0; COLS], &mut y);
        assert!(y.iter().all(|v| *v == y[0]), "{y:?}");
        y[0] / COLS as f32
    })
}

#[test]
fn a_file_mapped_where_a_closed_one_was_has_its_own_weights() {
    let lock = common::gpu_lock();
    let dir = std::env::temp_dir().join(format!("strata_weight_cache_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let paths = [1.0, 2.0].map(|w| { let p = dir.join(format!("{w}.gguf")); write(&p, w); p });
    let names: Vec<_> = common::backends().into_iter().map(|b| b.0).collect();
    for name in names {
        let _on = common::EnvVar::set(&lock, "STRATA_DS_GPU", "1");
        let _bk = common::EnvVar::set(&lock, "STRATA_DS_BACKEND", name);
        mat::dev_free();
        // Opened before the files are: the driver maps memory of its own.
        assert_eq!(mat::dev_info().expect("the GPU path").0, name);
        let at = |g: &Gguf| g.bytes(&g.tensors[DENSE]).as_ptr() as usize;
        let first = Gguf::open(&paths[0]).unwrap();
        let was = at(&first);
        assert_eq!(run(&first), [1.0; 2], "{name}: the first file");
        drop(first);
        // Maps of it that land elsewhere stay until one lies where the first file was: at another address the test shows nothing.
        let mut elsewhere = vec![];
        let second = loop {
            let g = Gguf::open(&paths[1]).unwrap();
            if at(&g) == was { break g; }
            elsewhere.push(g);
            assert!(elsewhere.len() < 32, "{name}: no map of the second file at the address of the first");
        };
        assert_eq!(run(&second), [2.0; 2], "{name}: the second file");
        eprintln!("{name}: its own weights at the address of the first file, after {} maps elsewhere", elsewhere.len());
    }
    mat::dev_free();
    let _ = std::fs::remove_dir_all(&dir);
}
