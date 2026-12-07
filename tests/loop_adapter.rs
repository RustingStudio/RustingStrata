use rusting_strata::loop_adapter::Adapter;
use std::{fs, path::PathBuf};

#[test]
fn rejects_missing_and_unrecognized_bundles() {
    let dir = std::env::temp_dir().join(format!("strata-loop-invalid-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("loop_adapter_mlx.json");
    fs::write(&path, "{}").unwrap();
    assert!(
        Adapter::load(&dir, Some(2))
            .err()
            .unwrap()
            .to_string()
            .contains("unknown loop adapter")
    );
    fs::remove_file(path).unwrap();
    assert!(
        Adapter::load(&dir, None)
            .err()
            .unwrap()
            .to_string()
            .contains("loop_adapter_mlx.json")
    );
    fs::remove_dir(dir).unwrap();
}

#[test]
#[ignore = "requires all four pinned sidecars in STRATA_LOOP_BUNDLES"]
fn loads_all_pinned_bundles_and_checks_depth() {
    let root = PathBuf::from(std::env::var_os("STRATA_LOOP_BUNDLES").unwrap());
    for layout in ["sushi", "mlx"] {
        for depth in [2, 3] {
            let dir = root.join(layout).join(format!("default_t{depth}"));
            Adapter::load(&dir, Some(depth)).unwrap();
            assert!(Adapter::load(&dir, Some(5 - depth)).is_err());
            assert!(Adapter::load(&dir, Some(1)).is_err());
        }
    }
}
