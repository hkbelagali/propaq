//! Benchmarks of the bit vector and the term file.

use std::hint::black_box;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use propaq_core::algebra::bitset::Bitset;
use propaq_core::algebra::kind::BasisKind;
use propaq_core::io::terms::{BasisId, FileCoeff, TermFileHeader, TermFileReader, TermFileWriter};

const TERMS: usize = 65536;

/// Returns reproducible random words (SplitMix64).
fn random_words(n: usize) -> Vec<u64> {
    let mut state = 5u64;
    (0..n)
        .map(|_| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        })
        .collect()
}

fn bitset(c: &mut Criterion) {
    for words in [1, 4, 16] {
        let data = random_words(2 * words);
        let left = Bitset::from_slice(&data[..words]);
        let right = Bitset::from_slice(&data[words..]);
        c.benchmark_group("bitset/xor")
            .bench_function(BenchmarkId::from_parameter(words), |bench| {
                bench.iter(|| black_box(&left) ^ black_box(&right))
            });
        c.benchmark_group("bitset/and_count")
            .bench_function(BenchmarkId::from_parameter(words), |bench| {
                bench.iter(|| (black_box(&left) & black_box(&right)).count_ones())
            });
    }
}

fn write(path: &str, header: &TermFileHeader, words: &[u64]) {
    let mut writer = TermFileWriter::create(path, header).unwrap();
    for (index, key) in words.as_chunks::<2>().0.iter().enumerate() {
        writer
            .write_term(key, FileCoeff::Real(1.0 / (index + 1) as f64))
            .unwrap();
    }
    writer.finish().unwrap();
}

fn term_file(c: &mut Criterion) {
    let words = random_words(2 * TERMS);
    let id = BasisId::new(BasisKind::Pauli, 2);
    let header = TermFileHeader {
        id,
        n_units: 64,
        words_per_key: 2,
        complex: false,
        n_terms: TERMS as u64,
        legacy: false,
    };
    let path = std::env::temp_dir().join(format!("propaq-bench-{}.terms", std::process::id()));
    let name = path.to_str().unwrap();
    let mut group = c.benchmark_group("term_file");
    group.throughput(Throughput::Elements(TERMS as u64));
    group.bench_function("write", |bench| bench.iter(|| write(name, &header, &words)));
    write(name, &header, &words);
    group.bench_function("read", |bench| {
        bench.iter(|| {
            let mut reader = TermFileReader::open(name, &id).unwrap();
            let mut n = 0;
            while reader.next_term().unwrap().is_some() {
                n += 1;
            }
            assert_eq!(n, TERMS);
        })
    });
    group.finish();
    std::fs::remove_file(path).unwrap();
}

criterion_group! {
    name = storage;
    config = Criterion::default()
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(3))
        .sample_size(10)
        .without_plots();
    targets = bitset, term_file
}
criterion_main!(storage);
