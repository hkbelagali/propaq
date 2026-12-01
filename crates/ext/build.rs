use std::env;
use std::fs;
use std::io;
use std::path::Path;

fn copy(source: &Path, dest: &Path) -> io::Result<()> {
    if source.is_dir() {
        fs::create_dir_all(dest)?;
        for entry in fs::read_dir(source)? {
            let entry = entry?;
            copy(&entry.path(), &dest.join(entry.file_name()))?;
        }
    } else {
        fs::create_dir_all(dest.parent().unwrap())?;
        fs::copy(source, dest)?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let manifest_dir = env::var_os("CARGO_MANIFEST_DIR").unwrap();
    let workspace = Path::new(&manifest_dir).join("../..");
    let out_dir = env::var_os("OUT_DIR").unwrap();
    let bundle = Path::new(&out_dir).join("rust_sources");
    if bundle.exists() {
        fs::remove_dir_all(&bundle)?;
    }
    let mut paths = vec!["Cargo.lock".to_string()];
    for name in ["core", "surrogate", "python", "hybrid", "bases"] {
        paths.push(format!("crates/{name}/Cargo.toml"));
        paths.push(format!("crates/{name}/src"));
    }
    paths.push("crates/python/benches".into());
    for path in paths {
        let source = workspace.join(&path);
        println!("cargo:rerun-if-changed={}", source.display());
        copy(&source, &bundle.join(&path))?;
    }
    Ok(())
}
