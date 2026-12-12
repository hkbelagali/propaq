use super::*;

fn rows_of(stride: usize, terms: &[[&[u64]; 2]]) -> SparseRows {
    let mut rows = SparseRows::new(stride).unwrap();
    for t in terms {
        rows.push_planes(*t);
    }
    rows
}

fn decoded(rows: &SparseRows, i: usize) -> (Vec<u64>, Vec<u64>) {
    let mut a = vec![0u64; rows.stride()];
    let mut b = vec![0u64; rows.stride()];
    rows.decode_into(i, [&mut a, &mut b]);
    (a, b)
}

#[test]
fn empty_store_has_one_offset_and_no_positions() {
    let rows = SparseRows::new(2).unwrap();
    assert_eq!(rows.len(), 0);
    assert!(rows.is_empty());
}

#[test]
fn an_oversized_stride_is_a_value_error_not_a_panic() {
    use crate::error::Error;
    let largest = (MAX_SPAN / 128).max(1);
    assert!(SparseRows::new(largest).is_ok());
    for stride in [largest + 1, usize::MAX / 64 + 1, usize::MAX] {
        match SparseRows::new(stride) {
            Err(Error::Value(message)) => assert!(message.contains("exceeds")),
            Err(_) => panic!("wrong error kind for stride {stride}"),
            Ok(_) => panic!("stride {stride} must be rejected"),
        }
    }
}

#[test]
fn an_all_zero_row_is_stored_as_an_empty_position_list() {
    let rows = rows_of(2, &[[&[0, 0], &[0, 0]]]);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows.row(0), &[] as &[Position]);
    assert_eq!(decoded(&rows, 0), (vec![0, 0], vec![0, 0]));
}

#[test]
fn multiword_both_plane_rows_round_trip_bit_for_bit() {
    let stride = 3;
    let a: [u64; 3] = [0b1011, 0, 1 << 63];
    let b: [u64; 3] = [1 << 5, u64::MAX, 0];
    let rows = rows_of(stride, &[[&a, &b]]);
    let (x, z) = decoded(&rows, 0);
    assert_eq!(x, a.to_vec());
    assert_eq!(z, b.to_vec());
    let positions = rows.row(0);
    assert!(
        positions.windows(2).all(|w| w[0] < w[1]),
        "positions must be strictly ascending"
    );
    assert_eq!(
        positions.len() as u32,
        a.iter().chain(&b).map(|w| w.count_ones()).sum::<u32>()
    );
}

#[test]
fn positions_encode_plane_word_and_bit() {
    let rows = rows_of(2, &[[&[0, 1 << 3], &[1 << 2, 0]]]);

    assert_eq!(rows.row(0), &[67, 130]);
}

#[test]
fn shifted_union_count_matches_naive_reference() {
    let a: Vec<Position> = vec![1, 4, 7, 9];
    let b: Vec<Position> = vec![2, 4, 9, 11];
    let shifted: Vec<Position> = b.iter().map(|p| p + 100).collect();
    assert_eq!(shifted_union_count(&a, &shifted, 100), 6);
}
