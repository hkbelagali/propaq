//! Generate and normalize the Python native-extension type stub.

use pyo3_stub_gen::Result;
use std::fs;

fn main() -> Result<()> {
    let stub = _rust_core::stub_info()?;
    stub.generate()?;
    // The dependency emits indented blank lines in generated docstrings.
    let path = stub
        .python_root
        .join(stub.default_module_name.replace('.', "/"))
        .join("__init__.pyi");
    let source = fs::read_to_string(&path)?;
    let normalized = source
        .lines()
        .map(str::trim_end)
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(path, format!("{}\n", normalized.trim_end()))?;
    Ok(())
}
