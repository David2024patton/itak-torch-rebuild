//! The sampler core shared by every sampling path in the engine:
//! the pieces whose semantics must agree bit for bit wherever
//! they run (the speculative loop's distribution construction
//! and correction walk in `itak-spec`, and the engine's request
//! sampler in `itak-engine`).
//!
//! - [`argmax_f32`] / [`argmax_f64`]: the largest entry, lowest
//!   token id on ties. A NaN never wins a `>` comparison, so no
//!   scan can return a NaN entry unless every entry is NaN (then
//!   index 0, the first entry, stands).
//! - [`nucleus_order`]: the nucleus (top-p) ordering of a
//!   probability row: token ids sorted by probability descending,
//!   ties broken by the lower token id. Callers walk the order
//!   accumulating mass until their own nucleus rule stops; the
//!   ordering itself is the shared semantics.

/// The greedy choice over an f32 row: the largest value, lowest
/// token id on ties.
pub fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best = i;
        }
    }
    best as u32
}

/// The greedy choice over an f64 row: the largest value, lowest
/// token id on ties (llama.cpp's greedy tie behavior, and what
/// the reference harness's top-1 records show).
pub fn argmax_f64(logits: &[f64]) -> u32 {
    let mut best = 0u32;
    let mut best_val = f64::NEG_INFINITY;
    for (i, &z) in logits.iter().enumerate() {
        if z > best_val {
            best_val = z;
            best = i as u32;
        }
    }
    best
}

/// The nucleus ordering of a probability row: token ids sorted
/// by probability descending, ties broken by the lower token id.
pub fn nucleus_order(probs: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| {
        probs[b]
            .partial_cmp(&probs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_breaks_ties_by_lowest_id() {
        assert_eq!(argmax_f32(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax_f32(&[-5.0, -1.0]), 1);
        assert_eq!(argmax_f64(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax_f64(&[-5.0, -1.0]), 1);
    }

    #[test]
    fn argmax_never_picks_a_nan_over_a_number() {
        assert_eq!(argmax_f32(&[f32::NAN, 1.0, f32::NAN]), 1);
        assert_eq!(argmax_f64(&[f64::NAN, 1.0, f64::NAN]), 1);
        // An all-NaN row has no winner; the first index stands,
        // exactly what the scalar scan reports.
        assert_eq!(argmax_f32(&[f32::NAN, f32::NAN]), 0);
        assert_eq!(argmax_f64(&[f64::NAN, f64::NAN]), 0);
    }

    #[test]
    fn nucleus_order_is_probability_descending_then_lowest_id() {
        // Equal masses keep id order; the walk over this order is
        // what makes two implementations truncate identically.
        assert_eq!(nucleus_order(&[0.2, 0.5, 0.5, 0.1]), vec![1, 2, 0, 3]);
        assert_eq!(nucleus_order(&[]), Vec::<usize>::new());
        assert_eq!(nucleus_order(&[1.0]), vec![0]);
    }
}
