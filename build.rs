// The registry copy keeps SPIR-V words grouped by operand position and byte
// plane so Cargo's gzip can compress them. Source builds use the original files.
use std::{env, fs, path::PathBuf};

const GROUPS: usize = 10;

fn pack(src: &[u8]) -> Vec<u8> {
    let mut groups: [Vec<u8>; GROUPS] = std::array::from_fn(|_| Vec::new());
    let mut rest = &src[20..]; // SPIR-V header is five words
    while !rest.is_empty() {
        let words = u16::from_le_bytes([rest[2], rest[3]]) as usize;
        assert!(words > 0);
        let (instruction, tail) = rest.split_at(words * 4);
        for (i, word) in instruction.chunks_exact(4).enumerate() {
            groups[i.min(GROUPS - 1)].extend_from_slice(word);
        }
        rest = tail;
    }
    let mut out = src[..20].to_vec();
    for g in &groups {
        out.extend_from_slice(&(g.len() as u32).to_le_bytes());
    }
    for g in groups {
        for lane in 0..4 {
            out.extend(g.iter().skip(lane).step_by(4).copied());
        }
    }
    out
}

fn unpack(src: &[u8]) -> Vec<u8> {
    let mut out = src[..20].to_vec();
    let mut data = &src[20 + GROUPS * 4..];
    let groups: [&[u8]; GROUPS] = std::array::from_fn(|i| {
        let start = 20 + i * 4;
        let size = u32::from_le_bytes(src[start..start + 4].try_into().unwrap()) as usize;
        let (plane, rest) = data.split_at(size);
        data = rest;
        plane
    });
    assert!(data.is_empty());
    let mut pos = [0; GROUPS];

    while pos[0] < groups[0].len() / 4 {
        let mut i = 0;
        let mut left = 1u16;
        loop {
            let g = groups[i];
            for lane in 0..4 {
                out.push(g[lane * (g.len() / 4) + pos[i]]);
            }
            pos[i] += 1;
            if i == 0 {
                left = u16::from_le_bytes(out[out.len() - 2..].try_into().unwrap());
                assert!(left > 0);
            }
            left -= 1;
            if left == 0 {
                break;
            }
            i = (i + 1).min(GROUPS - 1);
        }
    }
    for (n, g) in pos.into_iter().zip(groups) {
        assert_eq!(4 * n, g.len());
    }
    out
}

fn main() {
    let raw = PathBuf::from("src/vulkan/spv");
    let packed = PathBuf::from("src/vulkan/packed");
    // Run explicitly in the isolated release directory, never in a Cargo build.
    if env::args().nth(1).as_deref() == Some("--pack") {
        fs::create_dir(&packed).unwrap();
        for entry in fs::read_dir(raw).unwrap() {
            let file = entry.unwrap();
            let bytes = fs::read(file.path()).unwrap();
            let encoded = pack(&bytes);
            assert!(
                unpack(&encoded) == bytes,
                "SPIR-V mismatch in {:?}",
                file.path()
            );
            fs::write(packed.join(file.file_name()), encoded).unwrap();
        }
        return;
    }
    let dir = if raw.is_dir() {
        PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join(raw)
    } else {
        let dir = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("spv");
        fs::create_dir_all(&dir).unwrap();
        println!("cargo:rerun-if-changed={}", packed.display());
        for entry in fs::read_dir(&packed).unwrap() {
            let file = entry.unwrap();
            fs::write(
                dir.join(file.file_name()),
                unpack(&fs::read(file.path()).unwrap()),
            )
            .unwrap();
        }
        dir
    };
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-env=STRATA_SPV_DIR={}", dir.display());
}
