//! Distribution construction and the correction walk (SPEC-itak-spec
//! Section 4): pure functions, no model, no cache, so the math is testable
//! in isolation (TODO T-3.7).
//!
//! Indexing contract, settled against the E3 real-file run
//! (`bench/dflash-e3-2026-10-30.md`): the target's block forward returns one
//! finished distribution per input position; row `p[i]` is the distribution
//! the target assigns to the token AFTER position `i`, so `p[i]` judges
//! draft token `t[i + 1]`. The draft's noise block obeys the same shape:
//! draft row `k` (0-based) is the draft distribution for draft token
//! `t[k + 1]` (1-based). The walk below takes proposal tokens `t[0..n]`
//! (0-based slice of the 1-based `t[1..=n]`), proposal distributions
//! `q[0..n]` aligned with them, and target rows `p[0..=n]`.
//!
//! The walk, exactly as the spec states it:
//!
//! - Greedy (temperature 0): accept `t[k]` iff it equals the target's
//!   argmax at `p[k]`. At the first mismatch, emit the target's argmax
//!   at that row as the replacement. On full acceptance, emit the target's
//!   argmax at `p[n]` as the bonus. The emitted stream is then
//!   token-identical to non-speculative greedy generation.
//! - Sampled: draw `r` uniform in `[0, 1)`; accept `t[k]` iff
//!   `r < min(1, p(t[k]) / q(t[k]))`. At the first rejection `j`, emit a
//!   replacement drawn from `norm(max(0, p[j] - q[j]))`. On full
//!   acceptance, emit a bonus drawn from `p[n]`. This is the standard
//!   speculative-sampling correction: the emitted distribution equals the
//!   target's, token for token in distribution.
//!
//! Distribution construction shares its core with the engine
//! sampler through `itak_types::sampler`, so both paths mean the
//! same thing by a temperature: a numerically stable softmax over
//! `(z - max) / T` in f64, nucleus truncation over the shared
//! nucleus ordering (probability descending, ties by the lower
//! token id), and argmax ties broken by the lowest id (the shared
//! scalar rule the laned [`argmax`] below merges to).
//!
//! Contract: every public entry point states the shape it needs (a
//! non-empty logit row; a walk whose target rows cover the proposal
//! plus the bonus row; proposal tokens inside the rows they index)
//! and refuses a violating input by name with
//! [`SpecError::SamplerContract`] instead of panicking on the
//! indexing. Behavior on contract-respecting inputs is unchanged.

use crate::error::{Result, SpecError};

/// The greedy choice over a finished logit row: the largest logit, lowest
/// token id on ties (the engine sampler's tie rule).
///
/// The scan runs eight interleaved accumulators so the comparison
/// chain is not one long dependency, then merges them with the
/// exact scalar rule. The merge is what keeps the result
/// bit-identical to the naive scan: an accumulator only ever holds
/// a value some element actually had (a NaN never wins a `>`
/// comparison, so no accumulator can hold one), a later accumulator
/// displaces an earlier one only on a strictly greater value or an
/// equal value at a lower index, and -0.0 and 0.0 compare equal, so
/// the first of them wins, as in the scalar scan. Rows under the
/// lane count take the scalar scan itself. The equivalence is
/// pinned by `argmax_matches_the_scalar_reference` in the tests,
/// over adversarial rows (ties across lanes, NaNs, infinities,
/// signed zeros, denormals).
pub fn argmax(logits: &[f32]) -> u32 {
    /// Interleaved scan lanes: lane `j` visits indices
    /// `j, j + LANES, j + 2 * LANES, ...` in increasing order.
    const LANES: usize = 8;
    if logits.len() < LANES {
        // The shared scalar scan (itak_types::sampler): the same
        // rule the laned path below merges to, defined once.
        return itak_types::sampler::argmax_f32(logits);
    }
    // Each lane's sentinel index is its own first index, so a lane
    // whose elements never beat the sentinel (all NaN or all
    // negative infinity) reports its first index, exactly what the
    // scalar scan reports for that lane's elements in isolation.
    let mut lanes: [(f32, usize); LANES] = std::array::from_fn(|j| (f32::NEG_INFINITY, j));
    let mut i = 0usize;
    while i + LANES <= logits.len() {
        for (j, lane) in lanes.iter_mut().enumerate() {
            let v = logits[i + j];
            if v > lane.0 {
                *lane = (v, i + j);
            }
        }
        i += LANES;
    }
    // The tail folds into lane 0 in index order; lane 0's set is
    // then its strided indices followed by the tail indices, all
    // in increasing order, so its scalar-rule best is unaffected.
    while i < logits.len() {
        let v = logits[i];
        if v > lanes[0].0 {
            lanes[0] = (v, i);
        }
        i += 1;
    }
    let mut best = lanes[0];
    for lane in &lanes[1..] {
        if lane.0 > best.0 || (lane.0 == best.0 && lane.1 < best.1) {
            best = *lane;
        }
    }
    best.1 as u32
}

/// Build a probability distribution from finished logits at a temperature.
///
/// Temperature at or below zero returns the one-hot distribution at the
/// argmax, which is the honest greedy distribution. Positive temperatures
/// apply the stable softmax; `top_p` in `(0, 1)` then nucleus-truncates
/// and renormalizes; any other `top_p` disables truncation.
///
/// An empty logit row refuses by name: there is no distribution over
/// zero tokens, and the greedy path used to panic indexing it.
pub fn distribution(logits: &[f32], temperature: f32, top_p: f32) -> Result<Vec<f32>> {
    if logits.is_empty() {
        return Err(SpecError::SamplerContract {
            entry: "distribution",
            detail: "logit row is empty; a distribution needs at least one token".to_string(),
        });
    }
    if !temperature.is_finite() {
        return Err(SpecError::SamplerContract {
            entry: "distribution",
            detail: format!("temperature {temperature} is not finite"),
        });
    }
    if temperature <= 0.0 {
        let mut out = vec![0.0f32; logits.len()];
        out[argmax(logits) as usize] = 1.0;
        return Ok(out);
    }
    let t = f64::from(temperature);
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<f64> = logits
        .iter()
        .map(|&z| ((f64::from(z) - f64::from(max)) / t).exp())
        .collect();
    let sum: f64 = probs.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(SpecError::SamplerContract {
            entry: "distribution",
            detail: format!(
                "softmax mass is {sum}; the logit row is degenerate (it carries no finite positive mass to normalize)"
            ),
        });
    }
    for p in &mut probs {
        *p /= sum;
    }
    if top_p > 0.0 && top_p < 1.0 {
        nucleus_truncate(&mut probs, f64::from(top_p));
    }
    Ok(probs.iter().map(|&p| p as f32).collect())
}

/// Nucleus truncation in place: keep the smallest set of highest-probability
/// tokens whose cumulative mass reaches `top_p`, zero the rest, renormalize.
fn nucleus_truncate(probs: &mut [f64], top_p: f64) {
    // The shared nucleus ordering (itak_types::sampler):
    // probability descending, ties by lower token id. Only the
    // nucleus prefix of that ordering is ever walked here, so
    // the order is produced by partial selection
    // (nucleus_threshold_order), not a full-vocabulary sort.
    let order = nucleus_threshold_order(probs, top_p);
    let mut cumulative = 0.0f64;
    let mut keep = vec![false; probs.len()];
    for &idx in &order {
        keep[idx] = true;
        cumulative += probs[idx];
        if cumulative >= top_p {
            break;
        }
    }
    let mut kept_sum = 0.0f64;
    for (i, p) in probs.iter_mut().enumerate() {
        if keep[i] {
            kept_sum += *p;
        } else {
            *p = 0.0;
        }
    }
    if kept_sum > 0.0 {
        for p in probs.iter_mut() {
            *p /= kept_sum;
        }
    }
}

/// The nucleus prefix of the shared nucleus ordering, produced
/// without sorting the whole row: repeated median selection
/// (`select_nth_unstable` around the chunk median) partitions
/// off the highest-ranked chunk of the remaining row, only that
/// chunk is sorted, and the walk stops as soon as the kept
/// chunks' cumulative mass reaches `top_p`. The result is
/// exactly the prefix of `itak_types::sampler::nucleus_order`
/// the truncation walk consumes: the same tokens in the same
/// order, so the kept set and the renormalized probabilities
/// are bit-identical to the full-sort walk (pinned by
/// `nucleus_partial_selection_matches_the_full_sort`).
fn nucleus_threshold_order(probs: &[f64], top_p: f64) -> Vec<usize> {
    let by_rank = |a: &usize, b: &usize| {
        probs[*b]
            .partial_cmp(&probs[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    };
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    let mut kept: Vec<usize> = Vec::new();
    let mut cumulative = 0.0f64;
    let mut start = 0usize;
    while start < idx.len() {
        let rest_len = idx.len() - start;
        if rest_len == 1 {
            kept.push(idx[start]);
            break;
        }
        // Partition the rest around its median rank: the left
        // half plus the pivot are the highest-ranked chunk.
        let nth = rest_len / 2;
        let (left, pivot, _) = idx[start..].select_nth_unstable_by(nth, by_rank);
        let mut chunk: Vec<usize> = left.to_vec();
        chunk.push(*pivot);
        chunk.sort_by(by_rank);
        let chunk_len = chunk.len();
        let mut reached = false;
        for &i in &chunk {
            kept.push(i);
            cumulative += probs[i];
            if cumulative >= top_p {
                reached = true;
                break;
            }
        }
        if reached {
            break;
        }
        start += chunk_len;
    }
    kept
}

/// Draw one token from a probability row using a uniform draw in `[0, 1)`.
/// The row need not be perfectly normalized; the draw is scaled by the
/// row's actual mass.
///
/// Both inputs are validated and refused by name: the draw must be
/// finite and inside `[0, 1)` (a draw at or past 1.0 has no position
/// in the row's cumulative mass, and a NaN draw would walk off the
/// end of the row), and the row must be a probability row per
/// [`validate_prob_row`] (a zero-mass row used to fall back to
/// argmax, inventing token 0 out of an empty distribution).
pub fn sample_from(probs: &[f32], r: f64) -> Result<u32> {
    if !r.is_finite() || !(0.0..1.0).contains(&r) {
        return Err(SpecError::SamplerContract {
            entry: "sample_from",
            detail: format!(
                "draw {r} is not a finite value in [0, 1); it has no position in the row's cumulative mass"
            ),
        });
    }
    validate_prob_row("sample_from", probs, None)?;
    let total: f64 = probs.iter().map(|&p| f64::from(p)).sum();
    let target = r * total;
    let mut cumulative = 0.0f64;
    for (i, &p) in probs.iter().enumerate() {
        cumulative += f64::from(p);
        if target < cumulative {
            return Ok(i as u32);
        }
    }
    // Float edge: the draw landed past the accumulated mass. Fall back to
    // the last token carrying any mass.
    for (i, &p) in probs.iter().enumerate().rev() {
        if p > 0.0 {
            return Ok(i as u32);
        }
    }
    // Unreachable: validate_prob_row proved the row carries mass,
    // so some entry is positive. Refuse by name anyway rather
    // than inventing a token.
    Err(SpecError::SamplerContract {
        entry: "sample_from",
        detail: "probability row carried mass but no positive entry".to_string(),
    })
}

/// Draw from the normalized residual `norm(max(0, p - q))`, the correction
/// distribution at a rejection. If the residual has no mass (reachable
/// only through float rounding on a genuine rejection, where
/// `p(t) < q(t)` already guarantees mass somewhere else in exact math),
/// the draw falls back to `p` itself; that guard is numerical, not a
/// change to the correction rule.
///
/// The draw and both rows are validated exactly as in
/// [`sample_from`] and refused by name on violation.
pub fn sample_residual(p: &[f32], q: &[f32], r: f64) -> Result<u32> {
    if !r.is_finite() || !(0.0..1.0).contains(&r) {
        return Err(SpecError::SamplerContract {
            entry: "sample_residual",
            detail: format!(
                "draw {r} is not a finite value in [0, 1); it has no position in the residual's cumulative mass"
            ),
        });
    }
    validate_prob_row("sample_residual", p, None)?;
    validate_prob_row("sample_residual", q, None)?;
    let residual: Vec<f64> = p
        .iter()
        .zip(q.iter())
        .map(|(&pi, &qi)| (f64::from(pi) - f64::from(qi)).max(0.0))
        .collect();
    let total: f64 = residual.iter().sum();
    if total <= 0.0 {
        return sample_from(p, r);
    }
    let target = r * total;
    let mut cumulative = 0.0f64;
    for (i, &m) in residual.iter().enumerate() {
        cumulative += m;
        if target < cumulative {
            return Ok(i as u32);
        }
    }
    sample_from(p, r)
}

/// The outcome of one correction walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkOutcome {
    /// How many leading draft tokens were accepted.
    pub accepted: usize,
    /// The token the walk emits after the accepted prefix: the replacement
    /// at the first rejection, or the bonus on full acceptance.
    pub token: u32,
    /// The 1-based index of the first rejected draft token (`j` in the
    /// spec's walk), or `None` on full acceptance.
    pub first_rejection: Option<usize>,
}

/// The greedy walk. `p_argmax` holds the target's argmax at rows
/// `p[0..=n]` (one more row than the proposal: the last row supplies the
/// bonus). `proposal` holds the draft tokens `t[1..=n]`.
///
/// Pure prefix matching against the target's own greedy choices, which is
/// what makes the temperature-0 identity hold by construction.
///
/// Fewer than `proposal.len() + 1` target rows refuses by name: prefix
/// matching reads one row per proposal token, and full acceptance reads
/// the bonus row after them.
pub fn correct_greedy(p_argmax: &[u32], proposal: &[u32]) -> Result<WalkOutcome> {
    let n = proposal.len();
    if p_argmax.len() < n + 1 {
        return Err(SpecError::SamplerContract {
            entry: "correct_greedy",
            detail: format!(
                "walk over {} proposal tokens needs {} target rows (one per token plus the bonus row), got {}",
                n,
                n + 1,
                p_argmax.len()
            ),
        });
    }
    let mut accepted = 0;
    while accepted < n && proposal[accepted] == p_argmax[accepted] {
        accepted += 1;
    }
    if accepted == n {
        Ok(WalkOutcome {
            accepted,
            token: p_argmax[n],
            first_rejection: None,
        })
    } else {
        Ok(WalkOutcome {
            accepted,
            token: p_argmax[accepted],
            first_rejection: Some(accepted + 1),
        })
    }
}

/// Validate one probability row a walk is about to judge or draw
/// from: every entry must be finite and non-negative, and the row
/// must carry positive mass. Anything else corrupts the walk
/// silently if it flows through: a NaN entry makes the acceptance
/// ratio NaN (and `r < NaN` is always false, so the token is
/// rejected for a reason that is not in the math), a negative or
/// infinite entry poisons the cumulative walk in `sample_from`,
/// and a zero-mass row has no distribution to draw from at all.
/// Refused by name at the entry point that was handed the row.
fn validate_prob_row(entry: &'static str, row: &[f32], position: Option<usize>) -> Result<()> {
    let whereabouts = match position {
        Some(pos) => format!(" at position {pos}"),
        None => String::new(),
    };
    let mut mass = 0.0f64;
    for (i, &p) in row.iter().enumerate() {
        if !p.is_finite() || p < 0.0 {
            return Err(SpecError::SamplerContract {
                entry,
                detail: format!(
                    "probability row{whereabouts} entry {i} is {p}; entries must be finite and non-negative"
                ),
            });
        }
        mass += f64::from(p);
    }
    if mass <= 0.0 {
        return Err(SpecError::SamplerContract {
            entry,
            detail: format!(
                "probability row{whereabouts} carries no mass; there is no distribution to judge or draw from"
            ),
        });
    }
    Ok(())
}

/// The sampled walk (rejection sampling, SPEC-itak-spec Sections 4 and
/// T-3.2). `p_rows` holds the target distributions at rows `p[0..=n]`,
/// `q_rows` the draft distributions aligned with `proposal`. `rng` yields
/// uniform draws in `[0, 1)`; a full-acceptance walk consumes `n + 1`
/// draws (one per proposal token plus the bonus), a walk rejected at `j`
/// consumes `j + 1` (the rejections draws plus the residual draw).
///
/// Missing rows refuse by name: `p_rows` must cover the proposal plus
/// the bonus row and `q_rows` the proposal, and every proposal token
/// must index inside the rows it is judged against. The acceptance
/// draw is validated exactly as in [`sample_from`] and refused by
/// name outside `[0, 1)`: an unvalidated draw of 1.0, a negative, or
/// NaN would silently skew or invert the acceptance test.
pub fn correct_sampled(
    p_rows: &[&[f32]],
    q_rows: &[&[f32]],
    proposal: &[u32],
    rng: &mut dyn FnMut() -> f64,
) -> Result<WalkOutcome> {
    let n = proposal.len();
    if p_rows.len() < n + 1 {
        return Err(SpecError::SamplerContract {
            entry: "correct_sampled",
            detail: format!(
                "walk over {n} proposal tokens needs {} target rows (one per token plus the bonus row), got {}",
                n + 1,
                p_rows.len()
            ),
        });
    }
    if q_rows.len() < n {
        return Err(SpecError::SamplerContract {
            entry: "correct_sampled",
            detail: format!(
                "walk over {n} proposal tokens needs {n} draft rows, got {}",
                q_rows.len()
            ),
        });
    }
    for k in 0..n {
        validate_prob_row("correct_sampled", p_rows[k], Some(k))?;
        validate_prob_row("correct_sampled", q_rows[k], Some(k))?;
        if p_rows[k].len() != q_rows[k].len() {
            return Err(SpecError::SamplerContract {
                entry: "correct_sampled",
                detail: format!(
                    "target row at position {k} has {} entries but its draft row has {}; the correction walk judges aligned rows",
                    p_rows[k].len(),
                    q_rows[k].len()
                ),
            });
        }
        let token = proposal[k] as usize;
        if token >= p_rows[k].len() || token >= q_rows[k].len() {
            return Err(SpecError::SamplerContract {
                entry: "correct_sampled",
                detail: format!(
                    "proposal token {} at position {k} is outside its target row of {} entries or its draft row of {} entries",
                    proposal[k],
                    p_rows[k].len(),
                    q_rows[k].len()
                ),
            });
        }
    }
    validate_prob_row("correct_sampled", p_rows[n], Some(n))?;
    for k in 0..n {
        let token = proposal[k] as usize;
        let p_t = f64::from(p_rows[k][token]);
        let q_t = f64::from(q_rows[k][token]);
        let ratio = if q_t > 0.0 {
            p_t / q_t
        } else if p_t > 0.0 {
            f64::INFINITY
        } else {
            0.0
        };
        let r = rng();
        if !r.is_finite() || !(0.0..1.0).contains(&r) {
            return Err(SpecError::SamplerContract {
                entry: "correct_sampled",
                detail: format!(
                    "acceptance draw {r} is not a finite value in [0, 1); it cannot be judged against the acceptance ratio"
                ),
            });
        }
        if r < ratio.min(1.0) {
            continue;
        }
        let replacement = sample_residual(p_rows[k], q_rows[k], rng())?;
        return Ok(WalkOutcome {
            accepted: k,
            token: replacement,
            first_rejection: Some(k + 1),
        });
    }
    let bonus = sample_from(p_rows[n], rng())?;
    Ok(WalkOutcome {
        accepted: n,
        token: bonus,
        first_rejection: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scripted draw source: the walk must consume draws in order.
    fn scripted(draws: &[f64]) -> (Vec<f64>, usize) {
        (draws.to_vec(), 0)
    }

    #[test]
    fn argmax_breaks_ties_by_lowest_id() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[-5.0, -1.0]), 1);
    }

    /// The pre-optimization scan, verbatim: the reference the
    /// laned implementation must match bit for bit (the returned
    /// index, on every input, not just well-behaved ones).
    fn argmax_scalar_reference(logits: &[f32]) -> u32 {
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

    /// A deterministic xorshift64* source for the equivalence
    /// sweep (no external crates, same sequence every run).
    struct SweepRng(u64);

    impl SweepRng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        /// Draw from a pool chosen to stress the tie and
        /// special-value rules: small integers (frequent exact
        /// ties), signed zeros, infinities, NaN, denormals, and
        /// wide-magnitude values.
        fn next_logit(&mut self) -> f32 {
            const POOL: &[f32] = &[
                0.0,
                -0.0,
                1.0,
                -1.0,
                2.0,
                3.0,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
                f32::MIN_POSITIVE,
                -f32::MIN_POSITIVE,
                1e30,
                -1e30,
            ];
            let r = self.next_u64();
            if r % 3 == 0 {
                POOL[((r >> 8) as usize) % POOL.len()]
            } else {
                ((r >> 16) % 2001) as f32 * 0.01 - 10.0
            }
        }
    }

    #[test]
    fn argmax_matches_the_scalar_reference() {
        // Hand-built adversarial rows: maxima duplicated across
        // lane boundaries, all-special rows, signed-zero pairs.
        let fixed: Vec<Vec<f32>> = vec![
            vec![f32::NAN; 64],
            vec![f32::NEG_INFINITY; 65],
            vec![0.0, -0.0],
            vec![-0.0, 0.0],
            {
                let mut v = vec![1.0; 64];
                v[63] = 2.0;
                v
            },
            {
                let mut v = vec![1.0; 64];
                v[0] = 2.0;
                v[56] = 2.0;
                v
            },
            {
                let mut v = vec![f32::NAN; 100];
                v[99] = -1.0;
                v
            },
        ];
        for row in &fixed {
            assert_eq!(
                argmax(row),
                argmax_scalar_reference(row),
                "fixed row {row:?}"
            );
        }
        // Randomized sweep across sizes that cross the lane and
        // tail boundaries, at the real vocabulary width included.
        let mut rng = SweepRng(0x9E37_79B9_7F4A_7C15);
        for &len in &[
            1usize, 7, 8, 9, 15, 16, 17, 63, 64, 65, 100, 999, 4096, 202_048,
        ] {
            for _ in 0..24 {
                let row: Vec<f32> = (0..len).map(|_| rng.next_logit()).collect();
                assert_eq!(
                    argmax(&row),
                    argmax_scalar_reference(&row),
                    "argmax diverged from the scalar reference at len {len}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "argmax_f32: empty logits row")]
    fn argmax_refuses_an_empty_row_by_name() {
        // Reconciliation with G145: an empty row is a caller bug
        // and refuses by name through the shared scalar scan this
        // crate's argmax delegates small rows to, so the empty row
        // no longer takes part in the equivalence sweep above.
        let _ = argmax(&[]);
    }

    #[test]
    fn distribution_at_zero_temperature_is_one_hot() {
        let d = distribution(&[0.0, 2.0, 1.0], 0.0, 1.0).expect("distribution");
        assert_eq!(d, vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn distribution_softmax_matches_hand_math() {
        // logits [0, ln 2] at T=1: exp gives [1, 2], normalized [1/3, 2/3].
        let d = distribution(&[0.0, std::f32::consts::LN_2], 1.0, 1.0).expect("distribution");
        assert!((d[0] - 1.0 / 3.0).abs() < 1e-6, "got {d:?}");
        assert!((d[1] - 2.0 / 3.0).abs() < 1e-6, "got {d:?}");
        // Temperature 2 flattens: exp([0, ln2 / 2]) = [1, sqrt(2)].
        let d2 = distribution(&[0.0, std::f32::consts::LN_2], 2.0, 1.0).expect("distribution");
        let sqrt2 = std::f64::consts::SQRT_2;
        let expect0 = (1.0 / (1.0 + sqrt2)) as f32;
        assert!((d2[0] - expect0).abs() < 1e-6, "got {d2:?}");
    }

    #[test]
    fn distribution_nucleus_truncates_and_renormalizes() {
        // Probs before truncation: [0.5, 0.3, 0.2] via logits ln of those.
        let logits = [0.5f32.ln(), 0.3f32.ln(), 0.2f32.ln()];
        let d = distribution(&logits, 1.0, 0.6).expect("distribution");
        // Top token alone is 0.5 < 0.6, so the nucleus is {0, 1} with mass
        // 0.8, renormalized to [0.625, 0.375, 0].
        assert!((d[0] - 0.625).abs() < 1e-5, "got {d:?}");
        assert!((d[1] - 0.375).abs() < 1e-5, "got {d:?}");
        assert_eq!(d[2], 0.0);
    }

    /// The pre-G476 truncation, verbatim in behavior: full sort
    /// of the whole row, walk to the mass threshold, zero and
    /// renormalize. The reference the partial-selection walk
    /// must match exactly.
    fn nucleus_truncate_full_sort_reference(probs: &mut [f64], top_p: f64) {
        let order = itak_types::sampler::nucleus_order(probs);
        let mut cumulative = 0.0f64;
        let mut keep = vec![false; probs.len()];
        for &idx in &order {
            keep[idx] = true;
            cumulative += probs[idx];
            if cumulative >= top_p {
                break;
            }
        }
        let mut kept_sum = 0.0f64;
        for (i, p) in probs.iter_mut().enumerate() {
            if keep[i] {
                kept_sum += *p;
            } else {
                *p = 0.0;
            }
        }
        if kept_sum > 0.0 {
            for p in probs.iter_mut() {
                *p /= kept_sum;
            }
        }
    }

    #[test]
    fn nucleus_partial_selection_matches_the_full_sort() {
        // Randomized equivalence: probability rows from a
        // deterministic source, with quantized values so exact
        // ties are frequent (the tie rule is where a partial
        // selection would drift), at widths from tiny to past
        // the real vocabulary's chunk boundaries, and nucleus
        // thresholds from a single-token nucleus to nearly the
        // whole row. Kept set and renormalized probabilities
        // must be exactly equal, element for element.
        let mut rng = SweepRng(0x2545_F491_4F6C_DD1D);
        for &len in &[1usize, 2, 3, 7, 8, 9, 31, 100, 999, 4096] {
            for _ in 0..16 {
                let mut raw: Vec<f64> = (0..len)
                    .map(|_| ((rng.next_u64() >> 16) % 17) as f64 + 0.001)
                    .collect();
                let sum: f64 = raw.iter().sum();
                for p in &mut raw {
                    *p /= sum;
                }
                for &top_p in &[0.05f64, 0.3, 0.6, 0.9, 0.999] {
                    let mut partial = raw.clone();
                    let mut reference = raw.clone();
                    nucleus_truncate(&mut partial, top_p);
                    nucleus_truncate_full_sort_reference(&mut reference, top_p);
                    assert_eq!(
                        partial, reference,
                        "partial selection diverged from the full sort at len {len}, top_p {top_p}"
                    );
                }
            }
        }
    }

    #[test]
    fn greedy_walk_accepts_the_matching_prefix() {
        // Target argmaxes per row p[0..=3]; proposal matches twice, then
        // diverges: replacement is the target argmax at the mismatch row.
        let p_argmax = [10, 20, 30, 40];
        let out = correct_greedy(&p_argmax, &[10, 20, 99]).expect("walk");
        assert_eq!(out.accepted, 2);
        assert_eq!(out.token, 30);
        assert_eq!(out.first_rejection, Some(3));
    }

    #[test]
    fn greedy_walk_full_acceptance_takes_the_bonus() {
        let p_argmax = [10, 20, 30, 40];
        let out = correct_greedy(&p_argmax, &[10, 20, 30]).expect("walk");
        assert_eq!(out.accepted, 3);
        assert_eq!(out.token, 40);
        assert_eq!(out.first_rejection, None);
    }

    #[test]
    fn greedy_walk_first_token_mismatch() {
        let p_argmax = [10, 20];
        let out = correct_greedy(&p_argmax, &[77]).expect("walk");
        assert_eq!(out.accepted, 0);
        assert_eq!(out.token, 10);
        assert_eq!(out.first_rejection, Some(1));
    }

    #[test]
    fn greedy_walk_empty_proposal_is_all_bonus() {
        let out = correct_greedy(&[55], &[]).expect("walk");
        assert_eq!(out.accepted, 0);
        assert_eq!(out.token, 55);
        assert_eq!(out.first_rejection, None);
    }

    #[test]
    fn sampled_walk_accepts_when_the_draw_beats_the_ratio() {
        // p = [0.5, 0.5], q = [0.25, 0.75]; proposal token 1 has
        // p/q = 2/3. Draw 0.5 accepts; the bonus then comes from p[1].
        let p0: &[f32] = &[0.5, 0.5];
        let p1: &[f32] = &[0.1, 0.9];
        let q0: &[f32] = &[0.25, 0.75];
        let (draws, mut used) = scripted(&[0.5, 0.5]);
        let mut rng = || {
            let d = draws[used];
            used += 1;
            d
        };
        let out = correct_sampled(&[p0, p1], &[q0], &[1], &mut rng).expect("walk");
        assert_eq!(out.accepted, 1);
        assert_eq!(out.first_rejection, None);
        // Bonus draw 0.5 against p1 = [0.1, 0.9] lands on token 1.
        assert_eq!(out.token, 1);
        assert_eq!(used, 2);
    }

    #[test]
    fn sampled_walk_rejection_draws_from_the_residual() {
        // Same setup; draw 0.7 > 2/3 rejects. Residual max(0, p - q) =
        // [0.25, 0], normalized [1, 0]: the replacement is token 0 for
        // any residual draw.
        let p0: &[f32] = &[0.5, 0.5];
        let p1: &[f32] = &[0.1, 0.9];
        let q0: &[f32] = &[0.25, 0.75];
        let (draws, mut used) = scripted(&[0.7, 0.99]);
        let mut rng = || {
            let d = draws[used];
            used += 1;
            d
        };
        let out = correct_sampled(&[p0, p1], &[q0], &[1], &mut rng).expect("walk");
        assert_eq!(out.accepted, 0);
        assert_eq!(out.token, 0);
        assert_eq!(out.first_rejection, Some(1));
        assert_eq!(used, 2);
    }

    #[test]
    fn sampled_walk_certain_token_always_accepts() {
        // q puts all mass on the proposed token and p agrees: ratio is 1,
        // and even a draw of 0.999 accepts (r < min(1, ratio) = 1).
        let p0: &[f32] = &[0.0, 1.0];
        let p1: &[f32] = &[1.0, 0.0];
        let q0: &[f32] = &[0.0, 1.0];
        let (draws, mut used) = scripted(&[0.999, 0.0]);
        let mut rng = || {
            let d = draws[used];
            used += 1;
            d
        };
        let out = correct_sampled(&[p0, p1], &[q0], &[1], &mut rng).expect("walk");
        assert_eq!(out.accepted, 1);
        assert_eq!(out.token, 0);
    }

    #[test]
    fn sampled_walk_refuses_acceptance_draws_outside_the_unit_interval() {
        // G050: the acceptance draw is validated like sample_from's.
        // 1.0, a negative, NaN, and infinity each refuse by name
        // instead of silently skewing the acceptance test.
        let p0: &[f32] = &[0.5, 0.5];
        let p1: &[f32] = &[0.1, 0.9];
        let q0: &[f32] = &[0.25, 0.75];
        for bad in [1.0, -0.1, f64::NAN, f64::INFINITY] {
            let (draws, mut used) = scripted(&[bad]);
            let mut rng = || {
                let d = draws[used];
                used += 1;
                d
            };
            let err = correct_sampled(&[p0, p1], &[q0], &[1], &mut rng)
                .expect_err("an out-of-interval acceptance draw must refuse");
            assert!(
                matches!(
                    err,
                    SpecError::SamplerContract {
                        entry: "correct_sampled",
                        ..
                    }
                ),
                "draw {bad}: got {err}"
            );
        }
    }

    #[test]
    fn sampled_walk_emission_frequencies_match_the_target() {
        // G128: the module header's central claim (the emitted
        // distribution equals the target's) measured over a
        // deterministic draw grid: proposal tokens drawn from q
        // over the 0.00..0.99 grid, the acceptance draw on the
        // same grid, and the second draw (residual or bonus)
        // decorrelated as (37 * accept + 11 * proposal) mod 100.
        // Every emitted token counts: the accepted proposals plus
        // the walk's final token.
        let p0: &[f32] = &[0.2, 0.3, 0.5];
        let p1: &[f32] = &[0.2, 0.3, 0.5];
        let q0: &[f32] = &[0.5, 0.25, 0.25];
        let mut emitted = [0usize; 3];
        for proposal_draw in 0..100usize {
            let token = sample_from(q0, proposal_draw as f64 / 100.0).expect("proposal draw");
            for accept in 0..100usize {
                let second = (37 * accept + 11 * proposal_draw) % 100;
                let (draws, mut used) = scripted(&[accept as f64 / 100.0, second as f64 / 100.0]);
                let mut rng = || {
                    let d = draws[used];
                    used += 1;
                    d
                };
                let out = correct_sampled(&[p0, p1], &[q0], &[token], &mut rng).expect("walk");
                emitted[out.token as usize] += 1;
                if out.accepted == 1 {
                    emitted[token as usize] += 1;
                }
            }
        }
        let total: usize = emitted.iter().sum();
        // Sanity bound only: 10,000 walks emit between one and
        // two tokens each.
        assert!(
            (10_000..=20_000).contains(&total),
            "emitted {total} tokens over the grid"
        );
        for (i, &count) in emitted.iter().enumerate() {
            let freq = count as f64 / total as f64;
            assert!(
                (freq - f64::from(p0[i])).abs() < 0.02,
                "token {i}: emitted frequency {freq:.3} vs target {:.3}",
                p0[i]
            );
        }
    }

    // The four contract violations the panel's probes panicked on,
    // one per probe site: each now refuses by name instead.

    #[test]
    fn distribution_refuses_non_finite_temperature_by_name() {
        // G262: an infinite or NaN temperature must refuse, not
        // silently yield a near-uniform distribution.
        for temperature in [f32::INFINITY, f32::NAN] {
            let err = distribution(&[1.0, 2.0], temperature, 1.0)
                .expect_err("non-finite temperature must refuse");
            assert!(
                matches!(
                    err,
                    SpecError::SamplerContract {
                        entry: "distribution",
                        ..
                    }
                ),
                "got {err:?}"
            );
        }
    }

    #[test]
    fn distribution_refuses_empty_logits_by_name() {
        // Probe site: the one-hot write over an empty row (greedy path).
        let err = distribution(&[], 0.0, 1.0).expect_err("empty logits must refuse");
        assert!(
            matches!(
                err,
                SpecError::SamplerContract {
                    entry: "distribution",
                    ..
                }
            ),
            "got {err:?}"
        );
        // The sampled path refuses the same input the same way.
        let err = distribution(&[], 1.0, 1.0).expect_err("empty logits must refuse");
        assert!(
            matches!(
                err,
                SpecError::SamplerContract {
                    entry: "distribution",
                    ..
                }
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn greedy_walk_refuses_rows_shorter_than_the_proposal_by_name() {
        // Probe site: prefix matching reads one target row past the
        // end when the rows run out mid-proposal.
        let err = correct_greedy(&[10], &[10, 20]).expect_err("short rows must refuse");
        assert!(
            matches!(
                err,
                SpecError::SamplerContract {
                    entry: "correct_greedy",
                    ..
                }
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn greedy_walk_refuses_a_missing_bonus_row_by_name() {
        // Probe site: full acceptance reads the bonus row at index n.
        let err = correct_greedy(&[10, 20], &[10, 20]).expect_err("missing bonus row must refuse");
        assert!(
            matches!(
                err,
                SpecError::SamplerContract {
                    entry: "correct_greedy",
                    ..
                }
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn sampled_walk_refuses_a_missing_bonus_row_by_name() {
        // Probe site: the full-acceptance bonus draw reads p_rows[n].
        let p0: &[f32] = &[0.5, 0.5];
        let q0: &[f32] = &[0.25, 0.75];
        let mut rng = || 0.0f64;
        let err = correct_sampled(&[p0], &[q0], &[1], &mut rng)
            .expect_err("missing bonus row must refuse");
        assert!(
            matches!(
                err,
                SpecError::SamplerContract {
                    entry: "correct_sampled",
                    ..
                }
            ),
            "got {err:?}"
        );
    }

    #[test]
    fn sampled_walk_refuses_an_out_of_range_proposal_token_by_name() {
        // Same entry point, the other indexing the walk performs: a
        // proposal token outside the rows it is judged against.
        let p0: &[f32] = &[0.5, 0.5];
        let p1: &[f32] = &[0.5, 0.5];
        let q0: &[f32] = &[0.25, 0.75];
        let mut rng = || 0.0f64;
        let err = correct_sampled(&[p0, p1], &[q0], &[7], &mut rng)
            .expect_err("out-of-range token must refuse");
        assert!(
            matches!(
                err,
                SpecError::SamplerContract {
                    entry: "correct_sampled",
                    ..
                }
            ),
            "got {err:?}"
        );
    }

    /// One bad-row probe against the sampled walk: the walk over
    /// proposal [0] with the given target and draft rows at
    /// position 0 (and a clean bonus row) must refuse by name.
    fn sampled_walk_bad_row(p0: &[f32], q0: &[f32]) -> SpecError {
        let p1: &[f32] = &[0.5, 0.5];
        let mut rng = || 0.0f64;
        correct_sampled(&[p0, p1], &[q0], &[0], &mut rng)
            .expect_err("a corrupt probability row must refuse the walk")
    }

    #[test]
    fn sampled_walk_refuses_a_nan_target_entry_by_name() {
        let err = sampled_walk_bad_row(&[0.5, f32::NAN], &[0.25, 0.75]);
        assert!(
            matches!(err, SpecError::SamplerContract { entry: "correct_sampled", .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn sampled_walk_refuses_a_negative_target_entry_by_name() {
        let err = sampled_walk_bad_row(&[-0.1, 1.1], &[0.25, 0.75]);
        assert!(
            matches!(err, SpecError::SamplerContract { entry: "correct_sampled", .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn sampled_walk_refuses_an_infinite_target_entry_by_name() {
        let err = sampled_walk_bad_row(&[0.5, f32::INFINITY], &[0.25, 0.75]);
        assert!(
            matches!(err, SpecError::SamplerContract { entry: "correct_sampled", .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn sampled_walk_refuses_a_nan_draft_entry_by_name() {
        let err = sampled_walk_bad_row(&[0.5, 0.5], &[0.25, f32::NAN]);
        assert!(
            matches!(err, SpecError::SamplerContract { entry: "correct_sampled", .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn sampled_walk_refuses_a_negative_draft_entry_by_name() {
        let err = sampled_walk_bad_row(&[0.5, 0.5], &[-0.1, 1.1]);
        assert!(
            matches!(err, SpecError::SamplerContract { entry: "correct_sampled", .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn sampled_walk_refuses_an_all_zero_target_row_by_name() {
        let err = sampled_walk_bad_row(&[0.0, 0.0], &[0.25, 0.75]);
        assert!(
            matches!(err, SpecError::SamplerContract { entry: "correct_sampled", .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn residual_distribution_is_the_normalized_positive_part() {
        // p = [0.2, 0.3, 0.5], q = [0.5, 0.25, 0.25]: residual is
        // [0, 0.05, 0.25], normalized [0, 1/6, 5/6].
        let p: &[f32] = &[0.2, 0.3, 0.5];
        let q: &[f32] = &[0.5, 0.25, 0.25];
        assert_eq!(sample_residual(p, q, 0.1).expect("residual draw"), 1);
        assert_eq!(sample_residual(p, q, 0.5).expect("residual draw"), 2);
        assert_eq!(sample_residual(p, q, 0.0).expect("residual draw"), 1);
    }

    #[test]
    fn sample_from_refuses_draws_outside_the_unit_interval() {
        let probs: &[f32] = &[0.5, 0.5];
        for r in [1.0, -0.1, f64::NAN, f64::INFINITY] {
            let err = sample_from(probs, r).expect_err("an out-of-interval draw must refuse");
            assert!(
                matches!(err, SpecError::SamplerContract { entry: "sample_from", .. }),
                "draw {r}: got {err:?}"
            );
        }
    }

    #[test]
    fn sample_from_refuses_a_zero_mass_row_instead_of_inventing_token_zero() {
        // The old fallback returned argmax of an all-zero row,
        // which is token 0: a token invented out of no mass.
        let err = sample_from(&[0.0, 0.0], 0.5).expect_err("a zero-mass row must refuse");
        assert!(
            matches!(err, SpecError::SamplerContract { entry: "sample_from", .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn sample_residual_refuses_a_bad_draw_by_name() {
        let p: &[f32] = &[0.2, 0.3, 0.5];
        let q: &[f32] = &[0.5, 0.25, 0.25];
        let err = sample_residual(p, q, f64::NAN).expect_err("a NaN draw must refuse");
        assert!(
            matches!(err, SpecError::SamplerContract { entry: "sample_residual", .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn sample_from_uses_cumulative_mass_in_id_order() {
        let probs: &[f32] = &[0.25, 0.25, 0.5];
        assert_eq!(sample_from(probs, 0.0).expect("draw"), 0);
        assert_eq!(sample_from(probs, 0.3).expect("draw"), 1);
        assert_eq!(sample_from(probs, 0.9).expect("draw"), 2);
    }
}
