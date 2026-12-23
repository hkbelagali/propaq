//! Time and memory of a kicked Ising circuit on a square lattice.
//!
//! Usage. `scaling <rows> <columns> <steps> <coefficient limit> <weight limit>
//! <threads> <binary or general>`. A weight limit of 0 means no limit. The last
//! argument selects binary rotations or the general gate action. The variable
//! `MEASURE_LOAD` adds the load of each thread to the output.

#[path = "../tests/common/mod.rs"]
mod common;

use std::time::Instant;

use common::{gate, Pauli};
use propaq_core::algebra::basis::BasisKind;
use propaq_core::policy::truncation::ResolvedConfig;
use propaq_propagation::{run, Inputs, NoHook, Options};

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [rows, columns, steps, limit, weight, threads, mode] = &arguments[..] else {
        panic!("expected seven arguments");
    };
    let (rows, columns): (usize, usize) = (rows.parse().unwrap(), columns.parse().unwrap());
    let units = rows * columns;
    let words = (2 * units).div_ceil(64).next_power_of_two();
    let on = |targets: &[usize], label: u64| {
        let mut key = vec![0u64; words];
        for unit in targets {
            key[unit / 32] |= label << (2 * (unit % 32));
        }
        key
    };
    let site = |row: usize, column: usize| row * columns + column;
    let mut layer: Vec<_> = (0..units).map(|q| gate(on(&[q], 1), 0.6)).collect();
    for row in 0..rows {
        for column in 0..columns {
            if column + 1 < columns {
                let pair = [site(row, column), site(row, column + 1)];
                layer.push(gate(on(&pair, 2), 0.5));
            }
            if row + 1 < rows {
                let pair = [site(row, column), site(row + 1, column)];
                layer.push(gate(on(&pair, 2), 0.5));
            }
        }
    }
    let layers = vec![layer; steps.parse().unwrap()];
    let truncation = ResolvedConfig {
        coefficient: Some(limit.parse().unwrap()),
        weight: weight.parse().ok().filter(|&limit| limit > 0),
        ..ResolvedConfig::default()
    };
    let mut algebra = Pauli::new(words);
    algebra.binary = mode == "binary";
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.parse().unwrap());
    let start = Instant::now();
    let output = pool.build().unwrap().install(|| {
        run::<f64, _>(
            Inputs {
                algebra: &algebra,
                kind: BasisKind::Pauli,
                n_units: units,
                keys: &on(&[site(rows / 2, columns / 2)], 2),
                coeffs: vec![1.0],
                layers: &layers,
                noise: None,
                truncation: &truncation,
                options: Options {
                    state: Some(&[0, 0]),
                    measure_load: std::env::var_os("MEASURE_LOAD").is_some(),
                    ..Options::default()
                },
            },
            &mut NoHook,
        )
        .unwrap()
    });
    println!(
        "words {words} threads {threads} terms {} value {:.15} seconds {:.3} key bytes per term {:.1}",
        output.terms,
        output.expectation_value.unwrap(),
        start.elapsed().as_secs_f64(),
        output.key_bytes as f64 / output.terms as f64
    );
    println!("{:?}", output.times);
    if let Some(load) = &output.load {
        for (name, phase) in [("scatter", &load.scatter), ("gather", &load.gather)] {
            println!(
                "{name} busy {:.3?} largest {:.3} mean {:.3}",
                phase.busy, phase.largest, phase.mean
            );
        }
        println!("{:?} {:?} taken {}", load.last, load.peak, load.taken);
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    if let Some(line) = status.lines().find(|line| line.starts_with("VmHWM")) {
        println!("{line}");
    }
}
