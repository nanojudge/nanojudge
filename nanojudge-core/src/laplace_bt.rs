/// Laplace-approximation Bradley-Terry estimator with per-judge positional bias.
///
/// It fits the posterior defined by:
///
/// ```text
/// LL = Σ_c [ p_c·log σ(d_c) + (1−p_c)·log σ(−d_c) ],   d_c = θ_i − θ_j + β_k
/// ```
///
/// with a Gaussian prior on the item log-strengths `θ` (precision
/// `1/prior_tau2 + regularization_strength`) and a Gaussian prior on the
/// per-judge biases `β` (mean `bias_prior_mu`, precision `1/bias_prior_tau2`).
///
/// Instead of sampling, it finds the posterior mode (MAP) by Newton's method and
/// reads the curvature there: the negative Hessian `A = −H` is the observed
/// information, and `A⁻¹` is the Laplace covariance. A small, fixed set of
/// deterministic matrix-free probes estimates the marginal variances without
/// forming `A` or `A⁻¹`. So one fit yields both the means (the mode) and the
/// standard deviations used by uncertainty-aware pairing.
///
/// The log-posterior is concave (logistic log-likelihood + Gaussian priors), so
/// the mode is unique and Newton converges quickly. The prior makes `A`
/// positive-definite even for items with no edges, so the matrix-free
/// linear solves never face a singular system.
///
/// Internal module — operates on pre-mapped `usize` indices, not caller IDs.
use crate::types::IndexedEdge;

/// Result of a Laplace fit. Vectors are indexed the same as the inputs:
/// `means[i]`/`stds[i]` for item `i`, `bias_means[k]`/`bias_stds[k]` for judge `k`.
pub struct LaplaceFit {
    /// MAP log-strengths, mean-centered for identifiability.
    pub means: Vec<f64>,
    /// Posterior standard deviation per item, `√diag(A⁻¹)`.
    pub stds: Vec<f64>,
    /// MAP per-judge positional bias (logit space, positive = favors item1). This
    /// is the slot-0 (first-position) advantage — the pairwise β, and the summary
    /// for multi-slot runs.
    pub bias_means: Vec<f64>,
    /// Posterior standard deviation per judge bias (slot-0).
    pub bias_stds: Vec<f64>,
    /// Full MAP free per-slot advantages per judge (length `num_slots[k] − 1`
    /// for judge `k`; each judge's highest seen slot is pinned to 0 as its
    /// reference slot and omitted). Slot 0 equals `bias_means`.
    pub bias_free: Vec<Vec<f64>>,
}

/// Numerically stable sigmoid σ(x) = 1/(1+e^−x).
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Numerically stable log σ(x).
fn log_sigmoid(x: f64) -> f64 {
    if x > 0.0 {
        -((-x).exp().ln_1p())
    } else {
        x - x.exp().ln_1p()
    }
}

// Thirty-two deterministic probes plus short Jacobi-preconditioned CG solves
// capture the correlation correction and keep finite-probe undershoots rare
// without making Laplace disproportionately expensive. Any entry that still
// severely undershoots its Cauchy-Schwarz lower bound gets a targeted CG solve
// (see `estimate_transformed_inverse_diagonal`).
const VARIANCE_PROBES: usize = 32;
const VARIANCE_CG_MAX_ITERATIONS: usize = 24;
const VARIANCE_CG_TOL: f64 = 1e-6;
const VARIANCE_REFINE_CG_MAX_ITERATIONS: usize = 100;
// Refine only severe undershoots (< 25% of the Cauchy-Schwarz lower bound):
// normal probe noise leaves many entries between 0.25× and 1× the bound, where
// clamping up to the bound adds no solver cost while refining every one would
// be expensive (though the bound itself can be loose on clustered graphs).
const VARIANCE_REFINE_LOWER_BOUND_FACTOR: f64 = 0.25;
// Hard cap on targeted CG refinements per fit so worst-case covariance work
// stays strictly linear in O(#edges) even on pathological clustered graphs.
const VARIANCE_MAX_REFINES: usize = 64;

/// Laplace fit of the model using matrix-free Newton-CG.
///
/// Finds the posterior mode (MAP) by **Newton-CG** — conjugate gradient using
/// Hessian-vector products, so the dense Hessian is never formed — and reads a
/// correlation-aware marginal std from deterministic inverse-Hessian probes at
/// the mode. The item covariance is transformed through the same mean-centering
/// applied to the reported scores.
///
/// Cost is O(#edges) per inner CG step with linear memory. The covariance pass
/// uses a fixed number of probes plus at most `VARIANCE_MAX_REFINES` targeted
/// CG solves for entries that severely undershoot their variance lower bound,
/// keeping worst-case covariance work strictly linear in problem size. The
/// covariance diagonal is approximate, but unlike diagonal Fisher it includes
/// between-parameter correlations; the std only feeds CIs, selection weighting,
/// and early stopping, not the ranking order.
#[allow(clippy::too_many_arguments)]
#[allow(clippy::needless_range_loop)]
pub(crate) fn fit_linear(
    num_items: usize,
    num_judges: usize,
    edges: &[IndexedEdge],
    prior_tau2: f64,
    regularization_strength: f64,
    bias_prior_mu: f64,
    bias_prior_tau2: f64,
    max_iterations: usize,
    tol: f64,
) -> LaplaceFit {
    // Number of presentation slots per judge: one past the highest slot index
    // seen by that judge, at least 2. Each judge gets `num_slots[k] − 1` free
    // advantage params, with that judge's highest slot pinned to 0 as its own
    // reference so mixing pairwise and lineup judges never alters another
    // judge's bias parameterization or prior.
    let mut num_slots_per_judge = vec![2usize; num_judges];
    for &(_, _, _, k, s1, s2, _) in edges {
        num_slots_per_judge[k] = num_slots_per_judge[k]
            .max(s1 as usize + 1)
            .max(s2 as usize + 1);
    }
    let mut bias_offsets = Vec::with_capacity(num_judges);
    let mut dim = num_items;
    for &ns in &num_slots_per_judge {
        bias_offsets.push(dim);
        dim += ns - 1;
    }
    let theta_precision = 1.0 / prior_tau2 + regularization_strength;
    let bias_precision = 1.0 / bias_prior_tau2;

    // Parameter index of judge `k`'s slot `s` advantage, or None if `s` is
    // judge `k`'s reference slot (contributes 0, no parameter).
    let bias_idx = |k: usize, s: usize| -> Option<usize> {
        if s + 1 >= num_slots_per_judge[k] {
            None
        } else {
            Some(bias_offsets[k] + s)
        }
    };

    let mut phi = vec![0.0; dim];
    for idx in num_items..dim {
        phi[idx] = bias_prior_mu;
    }

    let log_posterior = |phi: &[f64]| -> f64 {
        let mut lp = 0.0;
        for &(i, j, p, k, s1, s2, wt) in edges {
            let g1 = bias_idx(k, s1 as usize).map(|b| phi[b]).unwrap_or(0.0);
            let g2 = bias_idx(k, s2 as usize).map(|b| phi[b]).unwrap_or(0.0);
            let d = phi[i] - phi[j] + g1 - g2;
            lp += wt * (p * log_sigmoid(d) + (1.0 - p) * log_sigmoid(-d));
        }
        for &t in phi.iter().take(num_items) {
            lp -= 0.5 * theta_precision * t * t;
        }
        for idx in num_items..dim {
            let diff = phi[idx] - bias_prior_mu;
            lp -= 0.5 * bias_precision * diff * diff;
        }
        lp
    };

    // Per-pairwise Newton weight w_c = wt·σ(1−σ), refreshed each Newton step.
    let mut w = vec![0.0; edges.len()];
    let mut g = vec![0.0; dim];
    let mut diag = vec![0.0; dim];
    let mut candidate = vec![0.0; dim];

    let apply_hessian = |w: &[f64], v: &[f64], out: &mut [f64]| {
        for i in 0..num_items {
            out[i] = theta_precision * v[i];
        }
        for idx in num_items..dim {
            out[idx] = bias_precision * v[idx];
        }
        for (c, &(i, j, _p, k, s1, s2, _wt)) in edges.iter().enumerate() {
            let b1 = bias_idx(k, s1 as usize);
            let b2 = bias_idx(k, s2 as usize);
            let mut uv = v[i] - v[j];
            if let Some(b) = b1 { uv += v[b]; }
            if let Some(b) = b2 { uv -= v[b]; }
            let s = w[c] * uv;
            out[i] += s;
            out[j] -= s;
            if let Some(b) = b1 { out[b] += s; }
            if let Some(b) = b2 { out[b] -= s; }
        }
    };

    for _ in 0..max_iterations {
        // Gradient g, per-edge Newton weights w_c, and Hessian diagonal diag
        // at the current point.
        g.fill(0.0);
        for d in diag.iter_mut().take(num_items) {
            *d = theta_precision;
        }
        for d in diag.iter_mut().skip(num_items) {
            *d = bias_precision;
        }
        for (c, &(i, j, p, k, s1, s2, wt)) in edges.iter().enumerate() {
            let b1 = bias_idx(k, s1 as usize);
            let b2 = bias_idx(k, s2 as usize);
            let g1 = b1.map(|b| phi[b]).unwrap_or(0.0);
            let g2 = b2.map(|b| phi[b]).unwrap_or(0.0);
            let d = phi[i] - phi[j] + g1 - g2;
            let s = sigmoid(d);
            let resid = wt * (p - s);
            let wc = wt * s * (1.0 - s);
            g[i] += resid;
            g[j] -= resid;
            diag[i] += wc;
            diag[j] += wc;
            if let Some(b) = b1 {
                g[b] += resid;
                diag[b] += wc;
            }
            if let Some(b) = b2 {
                g[b] -= resid;
                diag[b] += wc;
            }
            w[c] = wc;
        }
        for i in 0..num_items {
            g[i] -= theta_precision * phi[i];
        }
        for idx in num_items..dim {
            g[idx] -= bias_precision * (phi[idx] - bias_prior_mu);
        }

        let grad_inf = g.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
        if grad_inf < tol {
            break;
        }

        let hessvec = |v: &[f64], out: &mut [f64]| apply_hessian(&w, v, out);
        let delta = preconditioned_conjugate_gradient(&hessvec, &g, &diag, dim, 1e-10);

        // Damped step: full Newton unless it lowers the log-posterior.
        let lp_current = log_posterior(&phi);
        let mut step = 1.0;
        let mut accepted = false;
        for _ in 0..30 {
            for m in 0..dim {
                candidate[m] = phi[m] + step * delta[m];
            }
            if log_posterior(&candidate) >= lp_current {
                std::mem::swap(&mut phi, &mut candidate);
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    // Refresh the curvature at the final mode. Its diagonal is both the Jacobi
    // preconditioner for the covariance solves and a control variate for the
    // inverse-diagonal estimator.
    for d in diag.iter_mut().take(num_items) {
        *d = theta_precision;
    }
    for d in diag.iter_mut().skip(num_items) {
        *d = bias_precision;
    }
    for (c, &(i, j, _p, k, s1, s2, wt)) in edges.iter().enumerate() {
        let b1 = bias_idx(k, s1 as usize);
        let b2 = bias_idx(k, s2 as usize);
        let g1 = b1.map(|b| phi[b]).unwrap_or(0.0);
        let g2 = b2.map(|b| phi[b]).unwrap_or(0.0);
        let d = phi[i] - phi[j] + g1 - g2;
        let s = sigmoid(d);
        let wc = wt * s * (1.0 - s);
        w[c] = wc;
        diag[i] += wc;
        diag[j] += wc;
        if let Some(b) = b1 { diag[b] += wc; }
        if let Some(b) = b2 { diag[b] += wc; }
    }
    let final_hessvec = |v: &[f64], out: &mut [f64]| apply_hessian(&w, v, out);

    let variances = estimate_transformed_inverse_diagonal(
        &final_hessvec,
        &diag,
        num_items,
        VARIANCE_PROBES,
        VARIANCE_CG_MAX_ITERATIONS,
        VARIANCE_CG_TOL,
    );

    let theta_mean: f64 = (0..num_items).map(|i| phi[i]).sum::<f64>() / num_items.max(1) as f64;
    let means: Vec<f64> = (0..num_items).map(|i| phi[i] - theta_mean).collect();
    let stds: Vec<f64> = variances[..num_items].iter().map(|&variance| variance.sqrt()).collect();
    // Report slot 0 (first-position advantage) as the judge bias summary.
    let bias_means: Vec<f64> = (0..num_judges)
        .map(|k| phi[bias_idx(k, 0).expect("slot 0 is always free")])
        .collect();
    let bias_stds: Vec<f64> = (0..num_judges)
        .map(|k| variances[bias_idx(k, 0).expect("slot 0 is always free")].sqrt())
        .collect();
    // Full free advantage vector per judge.
    let bias_free: Vec<Vec<f64>> = (0..num_judges)
        .map(|k| {
            let start = bias_offsets[k];
            let free = num_slots_per_judge[k] - 1;
            phi[start..start + free].to_vec()
        })
        .collect();

    LaplaceFit { means, stds, bias_means, bias_stds, bias_free }
}

/// Estimate `diag(T A⁻¹ Tᵀ)`, where `T` mean-centers the item parameters and
/// leaves bias parameters unchanged.
///
/// Hutchinson probes make each diagonal estimate `z ⊙ (T A⁻¹ Tᵀ z)`. Using
/// `T diag(A)⁻¹ Tᵀ` as an exactly-known control variate substantially reduces
/// probe noise. Probe signs are deterministic, preserving the deterministic
/// contract of Laplace inference.
fn estimate_transformed_inverse_diagonal(
    hessvec: &impl Fn(&[f64], &mut [f64]),
    diagonal: &[f64],
    num_items: usize,
    probes: usize,
    max_cg_iterations: usize,
    cg_tol: f64,
) -> Vec<f64> {
    let dim = diagonal.len();
    let mut baseline_diagonal: Vec<f64> = diagonal.iter().map(|&value| 1.0 / value).collect();

    if num_items > 0 {
        let n = num_items as f64;
        let inverse_sum: f64 = baseline_diagonal[..num_items].iter().sum();
        for value in &mut baseline_diagonal[..num_items] {
            *value = *value * (1.0 - 2.0 / n) + inverse_sum / (n * n);
        }
    }

    if probes == 0 || dim == 0 {
        return baseline_diagonal;
    }

    let mut correction = vec![0.0; dim];
    for probe in 0..probes {
        let z: Vec<f64> = (0..dim).map(|index| deterministic_probe_sign(probe, index)).collect();
        let mut rhs = z.clone();
        mean_center_prefix(&mut rhs, num_items);

        let solution = preconditioned_conjugate_gradient(
            hessvec,
            &rhs,
            diagonal,
            max_cg_iterations,
            cg_tol,
        );
        let mut transformed_solution = solution;
        mean_center_prefix(&mut transformed_solution, num_items);

        let mut baseline_solution: Vec<f64> =
            rhs.iter().zip(diagonal).map(|(&value, &scale)| value / scale).collect();
        mean_center_prefix(&mut baseline_solution, num_items);

        for index in 0..dim {
            correction[index] += z[index] * (transformed_solution[index] - baseline_solution[index]);
        }
    }

    let n = num_items as f64;
    let item_factor = if num_items > 1 {
        let f = 1.0 - 1.0 / n;
        f * f
    } else {
        0.0
    };
    let mut undershoots: Vec<(f64, usize, f64)> = Vec::new();
    for index in 0..dim {
        let estimate = baseline_diagonal[index] + correction[index] / probes as f64;
        // By Cauchy-Schwarz, (T A⁻¹ Tᵀ)_ii >= ||T e_i||⁴ / (e_iᵀ Tᵀ A T e_i).
        // For BT Hessians (where edge rows sum to 0 over items), that denominator
        // is <= diagonal[i], so `lower_bound` is a lower bound on the true
        // variance. Milder sub-bound estimates are clamped up to the mathematical
        // boundary; severely undershot entries are queued for targeted CG solves.
        let lower_bound = if index < num_items {
            item_factor / diagonal[index]
        } else {
            1.0 / diagonal[index]
        };
        baseline_diagonal[index] = estimate.max(lower_bound);
        if lower_bound > 0.0 && estimate < VARIANCE_REFINE_LOWER_BOUND_FACTOR * lower_bound {
            undershoots.push((estimate / lower_bound, index, lower_bound));
        }
    }

    if !undershoots.is_empty() {
        // Refine the most severely undershot entries first, capped at
        // `VARIANCE_MAX_REFINES` so worst-case work stays bounded; any entries
        // beyond the cap remain clamped at their positive `lower_bound`.
        if undershoots.len() > VARIANCE_MAX_REFINES {
            undershoots.select_nth_unstable_by(VARIANCE_MAX_REFINES, |a, b| {
                a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
            });
            undershoots.truncate(VARIANCE_MAX_REFINES);
        }
        let mut rhs = vec![0.0; dim];
        let refine_cg_iters = max_cg_iterations.max(VARIANCE_REFINE_CG_MAX_ITERATIONS);
        for &(_, index, lower_bound) in &undershoots {
            rhs.fill(0.0);
            rhs[index] = 1.0;
            mean_center_prefix(&mut rhs, num_items);
            let solution = preconditioned_conjugate_gradient(
                hessvec,
                &rhs,
                diagonal,
                refine_cg_iters,
                cg_tol,
            );
            let refined: f64 = rhs.iter().zip(&solution).map(|(&a, &b)| a * b).sum();
            baseline_diagonal[index] = refined.max(lower_bound);
        }
    }
    baseline_diagonal
}

fn mean_center_prefix(values: &mut [f64], prefix_len: usize) {
    if prefix_len == 0 {
        return;
    }
    let mean = values[..prefix_len].iter().sum::<f64>() / prefix_len as f64;
    for value in &mut values[..prefix_len] {
        *value -= mean;
    }
}

/// Reproducible Rademacher sign for an inverse-Hessian probe.
fn deterministic_probe_sign(probe: usize, index: usize) -> f64 {
    let mut value = (probe as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((index as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(0x94D0_49BB_1331_11EB);
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^= value >> 31;
    if value & 1 == 0 { -1.0 } else { 1.0 }
}

/// Jacobi-preconditioned CG for `A x = b` with a relative residual tolerance
/// and an iteration cap. Reuses one scratch buffer `ap` across iterations to
/// avoid per-iteration allocations on large problems.
fn preconditioned_conjugate_gradient(
    hessvec: &impl Fn(&[f64], &mut [f64]),
    b: &[f64],
    diagonal: &[f64],
    max_iter: usize,
    relative_tol: f64,
) -> Vec<f64> {
    let dim = b.len();
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };

    let mut x = vec![0.0; dim];
    let mut r = b.to_vec();
    let mut z: Vec<f64> = r.iter().zip(diagonal).map(|(&value, &scale)| value / scale).collect();
    let mut p = z.clone();
    let mut ap = vec![0.0; dim];
    let mut rz_old = dot(&r, &z);
    let target = relative_tol * dot(b, b).sqrt();
    if dot(&r, &r).sqrt() <= target || rz_old <= 0.0 {
        return x;
    }

    for _ in 0..max_iter {
        hessvec(&p, &mut ap);
        let denom = dot(&p, &ap);
        if denom <= 0.0 {
            break;
        }
        let alpha = rz_old / denom;
        for index in 0..dim {
            x[index] += alpha * p[index];
            r[index] -= alpha * ap[index];
        }
        if dot(&r, &r).sqrt() <= target {
            break;
        }
        for index in 0..dim {
            z[index] = r[index] / diagonal[index];
        }
        let rz_new = dot(&r, &z);
        if rz_new <= 0.0 {
            break;
        }
        let beta = rz_new / rz_old;
        for index in 0..dim {
            p[index] = z[index] + beta * p[index];
        }
        rz_old = rz_new;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    // Defaults mirroring the CLI.
    const PRIOR_TAU2: f64 = 10.0;
    const REG: f64 = 0.01;
    const BIAS_PRIOR_MU: f64 = 0.0;
    const BIAS_PRIOR_TAU2: f64 = 2.0;

    fn fit_default(num_items: usize, num_judges: usize, edges: &[IndexedEdge]) -> LaplaceFit {
        fit_linear(num_items, num_judges, edges, PRIOR_TAU2, REG, BIAS_PRIOR_MU, BIAS_PRIOR_TAU2, 100, 1e-10)
    }

    #[test]
    fn test_orders_clear_winner() {
        // Item 0 beats item 1 every time → θ_0 > θ_1, both stds positive.
        let edges: Vec<IndexedEdge> =
            (0..20).map(|_| (0usize, 1usize, 1.0, 0usize, 0, 1, 1.0)).collect();
        let f = fit_default(2, 1, &edges);
        assert!(f.means[0] > f.means[1], "winner should rank higher: {:?}", f.means);
        assert!(f.stds[0] > 0.0 && f.stds[1] > 0.0);
        // Mean-centered → means sum to ~0.
        assert!((f.means[0] + f.means[1]).abs() < 1e-9);
    }

    #[test]
    fn test_more_data_shrinks_std() {
        let few: Vec<IndexedEdge> = (0..4).map(|n| (0usize, 1usize, (n % 2) as f64, 0usize, 0, 1, 1.0)).collect();
        let many: Vec<IndexedEdge> = (0..200).map(|n| (0usize, 1usize, (n % 2) as f64, 0usize, 0, 1, 1.0)).collect();
        let f_few = fit_default(2, 1, &few);
        let f_many = fit_default(2, 1, &many);
        assert!(f_many.stds[0] < f_few.stds[0], "more data should tighten std: {} vs {}", f_many.stds[0], f_few.stds[0]);
    }

    #[test]
    fn test_unplayed_item_gets_mean_centered_prior_std() {
        // Item 2 plays nothing. The raw parameter has the prior variance, but
        // reported item scores subtract their shared mean. For three items this
        // leaves (1 - 1/3) of the independent prior variance (std ~2.46 vs ~3.02
        // uncentered). Finite Hutchinson probes pick up small mean-centering
        // cross-term noise against the played items, so allow ~2% tolerance.
        let edges: Vec<IndexedEdge> = (0..10).map(|_| (0usize, 1usize, 1.0, 0usize, 0, 1, 1.0)).collect();
        let f = fit_default(3, 1, &edges);
        let prior_std = ((2.0 / 3.0) / (1.0 / PRIOR_TAU2 + REG)).sqrt();
        assert!((f.stds[2] - prior_std).abs() < 0.05, "unplayed centered std {} vs expected {}", f.stds[2], prior_std);
    }

    #[test]
    fn test_variance_probes_match_exact_centered_covariance() {
        // A small SPD precision matrix with three item parameters and one bias.
        // The off-diagonals make the diagonal-Fisher control variate inexact.
        let matrix = [
            [4.0, -0.8, 0.2, 0.5],
            [-0.8, 3.0, -0.4, -0.3],
            [0.2, -0.4, 2.5, 0.6],
            [0.5, -0.3, 0.6, 2.0],
        ];
        let diagonal = [4.0, 3.0, 2.5, 2.0];
        let hessvec = |v: &[f64], out: &mut [f64]| {
            for (dst, row) in out.iter_mut().zip(matrix.iter()) {
                *dst = row.iter().zip(v).map(|(a, b)| a * b).sum();
            }
        };

        let estimated = estimate_transformed_inverse_diagonal(&hessvec, &diagonal, 3, 4096, 4, 1e-12);

        // Apply Tᵀ to each coordinate basis vector, solve exactly (CG terminates
        // within dim iterations), then apply T to obtain the reference diagonal.
        let mut exact = Vec::new();
        for coordinate in 0..4 {
            let mut rhs = vec![0.0; 4];
            rhs[coordinate] = 1.0;
            mean_center_prefix(&mut rhs, 3);
            let mut solution = preconditioned_conjugate_gradient(&hessvec, &rhs, &diagonal, 4, 1e-14);
            mean_center_prefix(&mut solution, 3);
            exact.push(solution[coordinate]);
        }

        for coordinate in 0..4 {
            assert!(
                (estimated[coordinate] - exact[coordinate]).abs() < 0.01,
                "coordinate {coordinate}: estimated {}, exact {}",
                estimated[coordinate],
                exact[coordinate]
            );
        }
    }

    #[test]
    fn test_laplace_variances_are_deterministic() {
        let edges: Vec<IndexedEdge> =
            (0..30).map(|n| (n % 3, (n + 1) % 3, (n % 2) as f64, 0usize, 0, 1, 1.0)).collect();
        let first = fit_default(3, 1, &edges);
        let second = fit_default(3, 1, &edges);
        assert_eq!(first.stds, second.stds);
        assert_eq!(first.bias_stds, second.bias_stds);
    }

    #[test]
    fn test_recovers_positional_bias() {
        // Symmetric strengths (θ_0 = θ_1) but item1 wins 90% — the asymmetry must
        // be absorbed by a positive bias, not by strength differences. We feed
        // both orderings equally so strengths stay tied and β carries the signal.
        let mut edges: Vec<IndexedEdge> = Vec::new();
        for _ in 0..100 {
            edges.push((0, 1, 0.9, 0, 0, 1, 1.0)); // item1=0 wins 90%
            edges.push((1, 0, 0.9, 0, 0, 1, 1.0)); // item1=1 wins 90% (same first-position edge)
        }
        let f = fit_default(2, 1, &edges);
        assert!(f.bias_means[0] > 0.5, "first-position edge → positive logit bias (> 0.5), got {}", f.bias_means[0]);
        // With the position edge explained by bias, strengths stay ~equal.
        assert!((f.means[0] - f.means[1]).abs() < 0.2, "strengths should stay close: {:?}", f.means);
    }

    #[test]
    fn test_recovers_three_slot_bias() {
        // Three slots (A=0, B=1, C=2 reference). Symmetric strengths, but whoever
        // sits in slot A beats whoever sits in slot C 90% of the time — the edge
        // must be absorbed by slot A's advantage, not by strengths. Feed both
        // items through slot A equally so strengths stay tied.
        let mut edges: Vec<IndexedEdge> = Vec::new();
        for _ in 0..100 {
            edges.push((0, 1, 0.9, 0, 0, 2, 1.0)); // item0 in slot A beats item1 in slot C
            edges.push((1, 0, 0.9, 0, 0, 2, 1.0)); // item1 in slot A beats item0 in slot C
        }
        let f = fit_default(2, 1, &edges);
        // num_slots = 3 → two free advantages per judge [γ_A, γ_B]; slot C is the
        // reference. γ_A (bias_means / bias_free[_][0]) is the recovered slot-A edge.
        assert_eq!(f.bias_free[0].len(), 2, "two free slot advantages expected");
        assert!(f.bias_means[0] > 0.5, "slot-A advantage should be positive, got {}", f.bias_means[0]);
        assert!((f.means[0] - f.means[1]).abs() < 0.2, "strengths should stay close: {:?}", f.means);
    }

    #[test]
    fn test_barbell_graph_refines_undershot_probe_variances() {
        // Two 10-item cliques (0..10 and 10..20) joined by a single bridge (0, 10),
        // every pair compared in both orders with 50/50 ties (182 edges).
        // Strong intra-clique covariance causes 32 Hutchinson probes to undershoot
        // zero on items 7 and 18; targeted CG solves recover their true std, while
        // milder sub-bound estimates (such as items 3 and 16) clamp to the bound.
        let mut edges: Vec<IndexedEdge> = Vec::new();
        for i in 0..20usize {
            for j in 0..20usize {
                if i == j {
                    continue;
                }
                if i / 10 == j / 10 || (i == 0 && j == 10) || (i == 10 && j == 0) {
                    edges.push((i, j, 0.5, 0, 0, 1, 1.0));
                }
            }
        }
        assert_eq!(edges.len(), 182);

        let f = fit_default(20, 1, &edges);
        // From direct inversion of H = 0.11 I + 0.5 L followed by mean-centering:
        // sqrt((H⁻¹)_ii - 1 / (20 * 0.11)) = 0.664035 for each non-bridge item.
        let expected_non_bridge_std = 0.664035;
        for &idx in &[7usize, 18usize] {
            assert!(
                (f.stds[idx] - expected_non_bridge_std).abs() < 1e-3,
                "item {idx} std {} should match {expected_non_bridge_std}",
                f.stds[idx],
            );
        }
        for (idx, &s) in f.stds.iter().enumerate() {
            assert!(s > 0.3, "item {idx} std unexpectedly tiny: {s}");
        }
    }

    #[test]
    fn test_mixed_lineup_sizes_preserve_per_judge_bias_model() {
        // Judge 0 evaluates pairs on items {0, 1} with strong first-position
        // bias. Judge 1 evaluates 3-way lineups (slots 0, 1, 2) on disjoint
        // items {2, 3, 4}. Adding Judge 1 must not change Judge 0's free-slot
        // count, prior, fitted bias, or item strength gap.
        let mut pair_edges: Vec<IndexedEdge> = Vec::new();
        for _ in 0..10 {
            pair_edges.push((0, 1, 0.85, 0, 0, 1, 1.0));
            pair_edges.push((1, 0, 0.80, 0, 0, 1, 1.0));
        }

        let f_alone = fit_linear(
            5, 1, &pair_edges, PRIOR_TAU2, REG, 0.5, BIAS_PRIOR_TAU2, 100, 1e-10,
        );

        let mut mixed_edges = pair_edges.clone();
        for _ in 0..10 {
            mixed_edges.push((2, 3, 0.7, 1, 0, 1, 2.0 / 3.0));
            mixed_edges.push((2, 4, 0.9, 1, 0, 2, 2.0 / 3.0));
            mixed_edges.push((3, 4, 0.75, 1, 1, 2, 2.0 / 3.0));
        }
        let f_mixed = fit_linear(
            5, 2, &mixed_edges, PRIOR_TAU2, REG, 0.5, BIAS_PRIOR_TAU2, 100, 1e-10,
        );

        assert_eq!(f_mixed.bias_free[0].len(), 1, "pairwise judge must keep 1 free bias param");
        assert_eq!(f_mixed.bias_free[1].len(), 2, "3-way judge must get 2 free bias params");
        assert!(
            (f_mixed.bias_means[0] - f_alone.bias_means[0]).abs() < 1e-9,
            "Judge 0 bias changed from {} to {} when Judge 1 added 3-way data",
            f_alone.bias_means[0],
            f_mixed.bias_means[0],
        );
        let gap_alone = f_alone.means[0] - f_alone.means[1];
        let gap_mixed = f_mixed.means[0] - f_mixed.means[1];
        assert!(
            (gap_mixed - gap_alone).abs() < 1e-9,
            "Items 0-1 gap changed from {gap_alone} to {gap_mixed}",
        );
    }
}
