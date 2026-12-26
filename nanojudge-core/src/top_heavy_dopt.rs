//! Deterministic two-tier Weighted D-optimal pair and lineup selection for
//! top-heavy mode.
//!
//! Replaces randomized top-heavy pair and lineup sampling with a deterministic
//! greedy experimental design:
//! - Every item gets an importance weight combining boundary uncertainty around
//!   the top-k cutoff and adjacent rank-flip probability inside the top k.
//! - **Core tier (up to `MAX_CORE_SIZE = 240` hottest contenders by
//!   `importance * std²`):** builds the Schur-complement Laplace Hessian
//!   (coupling item strengths with the `lineup_size - 1` free positional bias
//!   logits and folding external edges via the Schur complement), inverts it
//!   via Cholesky, and greedily selects pairs or `K`-item lineups maximizing
//!   `(h_i + h_j) * p*(1-p) * Var(theta_i - theta_j)` summed across the
//!   lineup's pairs, with exact rank-1 Sherman-Morrison covariance updates
//!   after every pick (one update per pair in the lineup, weighted by `2/K`).
//! - **Overflow tier (remaining live contenders beyond Core):** receives a
//!   proportional share of the batch (capped at 70%) via a deterministic
//!   max-heap over `importance * eff_var`, grouped with close-rating opponents
//!   with scalar precision damping. Overflow picks are folded into Core's
//!   Schur complement before Core picks its share.
//! - **Exact per-`(judge, criterion)` ordered-rematch avoidance:** each batch
//!   slot carries the exact `JudgementSlot { judge_id, criterion_id }` that
//!   will evaluate it (`slots[t]`). For slot `t`, the selector picks an
//!   ordered pair or `K`-item lineup that `slots[t]` has not yet evaluated or
//!   failed (in prior refits or earlier in this batch) while any unseen
//!   ordering exists for that `(judge, criterion)` pair. Because judge and
//!   criterion assignment happen up front, uneven judge weights (e.g. 90/10 or
//!   98/2), weight-0 prior-only judges, and multi-criterion panels never cause
//!   prompt repeats. When scheduling a chosen item set, an unused presentation
//!   order is chosen first (balancing per-slot exposure across slots `0..K`,
//!   cycling through all `K!` orderings before repeating).

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};

use crate::constants::{MAX_LINEUP_SIZE, MIN_LINEUP_SIZE};
use crate::scoring::normal_cdf;
use crate::types::{IndexedLineup, IndexedPair, JudgementSlot};

/// Maximum number of hot contenders in the exact Hessian Core tier.
/// Keeps Cholesky inversion and Sherman-Morrison updates in ~30–70 ms and
/// ~500 KB RAM regardless of total item count N.
const MAX_CORE_SIZE: usize = 240;

/// Maximum percentage of a batch allocated to the Overflow tier when many
/// contenders are simultaneously live.
const MAX_OVERFLOW_PERCENT: usize = 70;

/// Relative weight for resolving adjacent ordering inside the top k alongside
/// boundary membership around rank k.
const IN_TOPK_ORDER_SCALE: f64 = 0.7;

/// Minimum adjacent rank-flip probability inside the top k to contribute
/// ordering weight.
const MIN_ORDER_FLIP_PROB: f64 = 0.01;

/// Half-width of the rating-sorted opponent window scanned per Overflow pick.
const OVERFLOW_WINDOW_HALF: usize = 24;

/// Maximum extra rating-sorted anchor items added to Core when `live.len()`
/// is small so hot contenders always have unplayed anchor opponents once
/// direct rematches across all presentation orders are exhausted.
const MAX_ANCHOR_PADDING: usize = 64;

/// Rating gap above which Core's sorted inner loop stops scanning once a
/// positive-scoring candidate has been found (`p*(1-p) < 0.0067` at gap 5.0).
const CORE_GAP_PRUNE: f64 = 5.0;

/// Compact indexed edge summary needed by the Core Hessian.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WeightedEdge {
    pub u: usize,
    pub v: usize,
    pub weight: f64,
    pub slot1: u8,
    pub slot2: u8,
    pub slot: JudgementSlot,
}

/// Posterior and top-k parameters captured from `run_scoring()` for top-heavy
/// pair and lineup generation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TopHeavyContext {
    pub top_k: usize,
    pub selection_sharpness: f64,
    pub selection_cutoff: f64,
    pub regularization_strength: f64,
    pub prior_tau2: f64,
    pub bias_prior_tau2: f64,
    pub bias_logit: f64,
    /// Present when `ScoringResult::judge_analytics` has exactly one judge,
    /// allowing single-judge convenience calls (`generate_pairs`/`generate_lineups`).
    /// `None` for multi-judge panels, which must pass per-slot judge IDs.
    pub single_judge_id: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct TotalF64(f64);

impl Eq for TotalF64 {}

impl Ord for TotalF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl PartialOrd for TotalF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn presented_pair_order(e: WeightedEdge) -> (usize, usize) {
    if e.slot1 == 1 && e.slot2 == 0 {
        (e.v, e.u)
    } else {
        (e.u, e.v)
    }
}

fn slot_bias_diff(slot1: u8, slot2: u8, bias_logit: f64) -> f64 {
    let b1 = if slot1 == 0 { bias_logit } else { 0.0 };
    let b2 = if slot2 == 0 { bias_logit } else { 0.0 };
    b1 - b2
}

/// Map each distinct `(judge_id, criterion_id)` slot present in `slots` to a
/// compact local index `0..num_batch_slots`, returning
/// `(slot_to_local, slot_local_indices)`.
fn index_slots(slots: &[JudgementSlot]) -> (HashMap<JudgementSlot, usize>, Vec<usize>) {
    let mut slot_to_local: HashMap<JudgementSlot, usize> = HashMap::new();
    let mut slot_local = Vec::with_capacity(slots.len());
    for &slot in slots {
        let next = slot_to_local.len();
        let ls = *slot_to_local.entry(slot).or_insert(next);
        slot_local.push(ls);
    }
    (slot_to_local, slot_local)
}

/// Choose the orientation `(a, b)` for unordered pair `{u, v}` for a given judge:
/// - Prefer whichever orientation that judge has used fewer times so far (so
///   an unseen reverse order is always chosen before repeating).
/// - On equal counts, pick deterministically by lower smoothed first-position
///   ratio (breaking exact ties by item index).
fn choose_orientation(
    u: usize,
    v: usize,
    uv_count: usize,
    vu_count: usize,
    first_counts: &mut [usize],
    edge_counts: &mut [usize],
) -> IndexedPair {
    let (a, b) = if uv_count < vu_count {
        (u, v)
    } else if vu_count < uv_count {
        (v, u)
    } else {
        let ru = (first_counts[u] as f64 + 0.5) / (edge_counts[u] as f64 + 1.0);
        let rv = (first_counts[v] as f64 + 0.5) / (edge_counts[v] as f64 + 1.0);
        if ru < rv - 1e-12 || ((ru - rv).abs() <= 1e-12 && u < v) {
            (u, v)
        } else {
            (v, u)
        }
    };
    first_counts[a] += 1;
    edge_counts[a] += 1;
    edge_counts[b] += 1;
    (a, b)
}

fn cholesky_lower(a: &[f64], dim: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        let ri = i * dim;
        for j in 0..=i {
            let rj = j * dim;
            let mut sum = a[ri + j];
            for k in 0..j {
                sum -= l[ri + k] * l[rj + k];
            }
            if i == j {
                if sum <= 1e-14 {
                    return None;
                }
                l[ri + j] = sum.sqrt();
            } else {
                l[ri + j] = sum / l[rj + j];
            }
        }
    }
    Some(l)
}

fn invert_spd(a: &[f64], dim: usize) -> Vec<f64> {
    let l = cholesky_lower(a, dim).expect("Core Hessian must be symmetric positive definite");

    let mut linv = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        let diag = l[i * dim + i];
        linv[i * dim + i] = 1.0 / diag;
        for j in 0..i {
            let mut sum = 0.0;
            for k in j..i {
                sum += l[i * dim + k] * linv[k * dim + j];
            }
            linv[i * dim + j] = -sum / diag;
        }
    }

    let mut inv = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in i..dim {
            let mut sum = 0.0;
            for k in j..dim {
                sum += linv[k * dim + i] * linv[k * dim + j];
            }
            inv[i * dim + j] = sum;
            inv[j * dim + i] = sum;
        }
    }
    inv
}

/// Add one edge's Fisher information `w * x x^T` to the Core Hessian `a_mat`
/// (with `dim = m + num_bias`), integrating out any external item via its
/// Schur complement.
#[allow(clippy::too_many_arguments)]
fn add_edge_to_hessian(
    a_mat: &mut [f64],
    dim: usize,
    m: usize,
    num_bias: usize,
    global_to_local: &[usize],
    means: &[f64],
    stds: &[f64],
    bias_logit: f64,
    e: WeightedEdge,
) {
    if e.weight <= 0.0 {
        return;
    }
    let lu = global_to_local[e.u];
    let lv = global_to_local[e.v];
    let p = sigmoid(means[e.u] - means[e.v] + slot_bias_diff(e.slot1, e.slot2, bias_logit));
    let w = e.weight * p * (1.0 - p);

    let b1 = ((e.slot1 as usize) < num_bias).then_some(m + e.slot1 as usize);
    let b2 = ((e.slot2 as usize) < num_bias).then_some(m + e.slot2 as usize);

    let mut entries = [(0usize, 0.0_f64); 4];
    let mut len = 0usize;
    let w_eff = match (lu != usize::MAX, lv != usize::MAX) {
        (true, true) => {
            entries[len] = (lu, 1.0);
            len += 1;
            entries[len] = (lv, -1.0);
            len += 1;
            w
        }
        (true, false) => {
            entries[len] = (lu, 1.0);
            len += 1;
            w / (1.0 + w * stds[e.v] * stds[e.v])
        }
        (false, true) => {
            entries[len] = (lv, -1.0);
            len += 1;
            w / (1.0 + w * stds[e.u] * stds[e.u])
        }
        (false, false) => w / (1.0 + w * (stds[e.u] * stds[e.u] + stds[e.v] * stds[e.v])),
    };

    if b1 != b2 {
        if let Some(i1) = b1 {
            entries[len] = (i1, 1.0);
            len += 1;
        }
        if let Some(i2) = b2 {
            entries[len] = (i2, -1.0);
            len += 1;
        }
    }

    for &(r, cr) in &entries[..len] {
        let wcr = w_eff * cr;
        let row = r * dim;
        for &(c, cc) in &entries[..len] {
            a_mat[row + c] += wcr * cc;
        }
    }
}

/// Apply one exact rank-1 Sherman-Morrison covariance update for a single
/// scheduled comparison `(la, lb)` in slots `(slot1, slot2)` with Fisher
/// weight `w_ab`. Either endpoint may be `usize::MAX` (external to Core), in
/// which case its marginal variance (`ext_var_a` / `ext_var_b`) is folded via
/// the exact Schur complement.
#[allow(clippy::too_many_arguments)]
fn sherman_morrison_edge(
    sigma: &mut [f64],
    dim: usize,
    m: usize,
    num_bias: usize,
    la: usize,
    lb: usize,
    ext_var_a: f64,
    ext_var_b: f64,
    slot1: usize,
    slot2: usize,
    w_ab: f64,
    v_full: &mut [f64],
) {
    if w_ab <= 0.0 {
        return;
    }
    let b1 = (slot1 < num_bias).then_some(m + slot1);
    let b2 = (slot2 < num_bias).then_some(m + slot2);

    let mut entries = [(0usize, 0.0_f64); 4];
    let mut len = 0usize;
    let w_eff = match (la != usize::MAX, lb != usize::MAX) {
        (true, true) => {
            entries[len] = (la, 1.0);
            len += 1;
            entries[len] = (lb, -1.0);
            len += 1;
            w_ab
        }
        (true, false) => {
            entries[len] = (la, 1.0);
            len += 1;
            w_ab / (1.0 + w_ab * ext_var_b)
        }
        (false, true) => {
            entries[len] = (lb, -1.0);
            len += 1;
            w_ab / (1.0 + w_ab * ext_var_a)
        }
        (false, false) => w_ab / (1.0 + w_ab * (ext_var_a + ext_var_b)),
    };
    if b1 != b2 {
        if let Some(i1) = b1 {
            entries[len] = (i1, 1.0);
            len += 1;
        }
        if let Some(i2) = b2 {
            entries[len] = (i2, -1.0);
            len += 1;
        }
    }
    if len == 0 {
        return;
    }

    for (r, vf) in v_full.iter_mut().enumerate().take(dim) {
        let row = r * dim;
        let mut val = 0.0_f64;
        for &(idx, coeff) in &entries[..len] {
            val += coeff * sigma[row + idx];
        }
        *vf = val;
    }

    let mut quad = 0.0_f64;
    for &(idx, coeff) in &entries[..len] {
        quad += coeff * v_full[idx];
    }
    let quad = quad.max(0.0);
    let alpha = w_eff / (1.0 + w_eff * quad);

    for r in 0..dim {
        let av = alpha * v_full[r];
        let row = r * dim;
        for c in r..dim {
            let updated = sigma[row + c] - av * v_full[c];
            sigma[row + c] = updated;
            sigma[c * dim + r] = updated;
        }
    }
}

/// Zero-allocation iterator visiting elements of a descending-mean-sorted
/// slice `arr` in ascending order of `|means[g] - target|`.
struct OutwardIter<'a> {
    arr: &'a [usize],
    means: &'a [f64],
    target: f64,
    left: usize,
    right: usize,
}

impl<'a> OutwardIter<'a> {
    fn new(arr: &'a [usize], means: &'a [f64], target: f64) -> Self {
        let pos = arr.partition_point(|&g| means[g] > target);
        Self {
            arr,
            means,
            target,
            left: pos,
            right: pos,
        }
    }
}

impl Iterator for OutwardIter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        match (self.left > 0, self.right < self.arr.len()) {
            (true, true) => {
                let gl = self.arr[self.left - 1];
                let gr = self.arr[self.right];
                if (self.means[gl] - self.target).abs() <= (self.means[gr] - self.target).abs() {
                    self.left -= 1;
                    Some(gl)
                } else {
                    self.right += 1;
                    Some(gr)
                }
            }
            (true, false) => {
                self.left -= 1;
                Some(self.arr[self.left])
            }
            (false, true) => {
                let gr = self.arr[self.right];
                self.right += 1;
                Some(gr)
            }
            (false, false) => None,
        }
    }
}

/// O(pool.len()) exponential envelope upper bound on
/// `max_v (glob_h[u] + glob_h[v]) * p(gap)*(1-p(gap)) * (eff_var[u] + eff_var[v])`
/// for `pool` sorted by posterior mean descending.
///
/// Since `p(g)*(1-p(g)) = e^{-g} / (1 + e^{-g})^2 <= min(0.25, e^{-g})`,
/// expanding `(h_u + h_v) * (v_u + v_v) * p*(1-p)` gives:
///   `0.25 * h_u * v_u + h_u * E_v[pu] + v_u * E_h[pu] + E_hv[pu]`
/// where `E_f[pu] = max_q (f[pool[q]] * exp(-|means[pool[pu]] - means[pool[q]]|))`
/// is computed in one forward and one backward pass. Because `eff_var` only
/// shrinks during a batch, this upper bound stays valid throughout the batch.
struct OverflowUpperBound {
    e_h: Vec<f64>,
    e_v: Vec<f64>,
    e_hv: Vec<f64>,
}

impl OverflowUpperBound {
    fn new(pool: &[usize], means: &[f64], glob_h: &[f64], eff_var: &[f64]) -> Self {
        let len = pool.len();
        let mut e_h = vec![0.0_f64; len];
        let mut e_v = vec![0.0_f64; len];
        let mut e_hv = vec![0.0_f64; len];
        if len == 0 {
            return Self { e_h, e_v, e_hv };
        }

        // Forward pass (stronger -> weaker).
        let mut fh = 0.0_f64;
        let mut fv = 0.0_f64;
        let mut fhv = 0.0_f64;
        let mut prev_m = means[pool[0]];
        for (i, &id) in pool.iter().enumerate() {
            let m = means[id];
            let decay = (-(prev_m - m).max(0.0)).exp();
            let h = glob_h[id];
            let v = eff_var[id];
            fh = h.max(fh * decay);
            fv = v.max(fv * decay);
            fhv = (h * v).max(fhv * decay);
            e_h[i] = fh;
            e_v[i] = fv;
            e_hv[i] = fhv;
            prev_m = m;
        }

        // Backward pass (weaker -> stronger).
        let mut bh = 0.0_f64;
        let mut bv = 0.0_f64;
        let mut bhv = 0.0_f64;
        prev_m = means[pool[len - 1]];
        for (i, &id) in pool.iter().enumerate().rev() {
            let m = means[id];
            let decay = (-(m - prev_m).max(0.0)).exp();
            let h = glob_h[id];
            let v = eff_var[id];
            bh = h.max(bh * decay);
            bv = v.max(bv * decay);
            bhv = (h * v).max(bhv * decay);
            e_h[i] = e_h[i].max(bh);
            e_v[i] = e_v[i].max(bv);
            e_hv[i] = e_hv[i].max(bhv);
            prev_m = m;
        }

        Self { e_h, e_v, e_hv }
    }

    #[inline]
    fn pair_ub(&self, pu: usize, hu: f64, vu: f64) -> f64 {
        0.25 * hu * vu + hu * self.e_v[pu] + vu * self.e_h[pu] + self.e_hv[pu]
    }
}

/// Lazily built exact branch-and-bound index for scanning external opponents
/// around each hot Core item when all hot pairs inside Core are exhausted
/// (e.g., under `cutoff > 0`).
struct ExternalHotPairIndex {
    pref_max_h: Vec<f64>,
    suff_max_h: Vec<f64>,
    pref_max_var: Vec<f64>,
    suff_max_var: Vec<f64>,
    left_cur: Vec<Vec<usize>>,
    right_cur: Vec<Vec<usize>>,
}

impl ExternalHotPairIndex {
    fn new(
        hot_core: &[usize],
        loc_means: &[f64],
        external_by_mean: &[usize],
        means: &[f64],
        glob_h: &[f64],
        ext_var: &[f64],
        num_batch_slots: usize,
    ) -> Self {
        let ext_len = external_by_mean.len();
        let mut pref_max_h = vec![0.0_f64; ext_len];
        let mut pref_max_var = vec![0.0_f64; ext_len];
        let mut mh = 0.0_f64;
        let mut mv = 0.0_f64;
        for (i, &g) in external_by_mean.iter().enumerate() {
            mh = mh.max(glob_h[g]);
            mv = mv.max(ext_var[g]);
            pref_max_h[i] = mh;
            pref_max_var[i] = mv;
        }
        let mut suff_max_h = vec![0.0_f64; ext_len];
        let mut suff_max_var = vec![0.0_f64; ext_len];
        mh = 0.0;
        mv = 0.0;
        for (i, &g) in external_by_mean.iter().enumerate().rev() {
            mh = mh.max(glob_h[g]);
            mv = mv.max(ext_var[g]);
            suff_max_h[i] = mh;
            suff_max_var[i] = mv;
        }

        let anchors: Vec<usize> = hot_core
            .iter()
            .map(|&li| external_by_mean.partition_point(|&g| means[g] > loc_means[li]))
            .collect();
        let left_cur = vec![anchors.clone(); num_batch_slots];
        let right_cur = vec![anchors; num_batch_slots];

        Self {
            pref_max_h,
            suff_max_h,
            pref_max_var,
            suff_max_var,
            left_cur,
            right_cur,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn pick_best(
        &mut self,
        ls: usize,
        hot_core: &[usize],
        core: &[usize],
        loc_means: &[f64],
        h: &[f64],
        sigma: &[f64],
        dim: usize,
        external_by_mean: &[usize],
        means: &[f64],
        glob_h: &[f64],
        ext_var: &[f64],
        seen: &HashMap<(usize, usize), usize>,
    ) -> Option<(usize, usize)> {
        let ext_len = external_by_mean.len();
        let mut hot_order: Vec<usize> = (0..hot_core.len()).collect();
        hot_order.sort_by(|&a, &b| {
            let la = hot_core[a];
            let lb = hot_core[b];
            let wa = h[la] * sigma[la * dim + la];
            let wb = h[lb] * sigma[lb * dim + lb];
            wb.total_cmp(&wa).then_with(|| core[la].cmp(&core[lb]))
        });

        let mut best_sc = -1.0_f64;
        let mut best_gap = f64::INFINITY;
        let mut best_pick: Option<(usize, usize)> = None;

        for hot_idx in hot_order {
            let li = hot_core[hot_idx];
            let g_hot = core[li];
            let sii = sigma[li * dim + li];
            let mi = loc_means[li];
            let hi = h[li];

            let lc = &mut self.left_cur[ls][hot_idx];
            while *lc > 0 {
                let g_ext = external_by_mean[*lc - 1];
                if seen.get(&(g_hot, g_ext)).copied().unwrap_or(0) > 0
                    && seen.get(&(g_ext, g_hot)).copied().unwrap_or(0) > 0
                {
                    *lc -= 1;
                } else {
                    break;
                }
            }
            let left_end = *lc;

            let rc = &mut self.right_cur[ls][hot_idx];
            while *rc < ext_len {
                let g_ext = external_by_mean[*rc];
                if seen.get(&(g_hot, g_ext)).copied().unwrap_or(0) > 0
                    && seen.get(&(g_ext, g_hot)).copied().unwrap_or(0) > 0
                {
                    *rc += 1;
                } else {
                    break;
                }
            }
            let right_start = *rc;

            // Walk left from anchor (gaps are monotonically non-decreasing).
            for idx in (0..left_end).rev() {
                let g_ext = external_by_mean[idx];
                let gap = (mi - means[g_ext]).abs();
                let p = sigmoid(gap);
                let pw = if gap == 0.0 { 0.25 } else { p * (1.0 - p) };
                let ub = (hi + self.pref_max_h[idx]) * pw * (sii + self.pref_max_var[idx]);
                if best_sc >= 0.0 && (ub < best_sc || (ub == best_sc && gap >= best_gap)) {
                    break;
                }
                if seen.get(&(g_hot, g_ext)).copied().unwrap_or(0) > 0
                    && seen.get(&(g_ext, g_hot)).copied().unwrap_or(0) > 0
                {
                    continue;
                }
                let sc = (hi + glob_h[g_ext]) * p * (1.0 - p) * (sii + ext_var[g_ext]);
                if sc > best_sc || (sc == best_sc && gap < best_gap) {
                    best_sc = sc;
                    best_gap = gap;
                    best_pick = Some((g_hot, g_ext));
                }
            }

            // Walk right from anchor (gaps are monotonically non-decreasing).
            for (idx, &g_ext) in external_by_mean.iter().enumerate().skip(right_start) {
                let gap = (mi - means[g_ext]).abs();
                let p = sigmoid(gap);
                let pw = if gap == 0.0 { 0.25 } else { p * (1.0 - p) };
                let ub = (hi + self.suff_max_h[idx]) * pw * (sii + self.suff_max_var[idx]);
                if best_sc >= 0.0 && (ub < best_sc || (ub == best_sc && gap >= best_gap)) {
                    break;
                }
                if seen.get(&(g_hot, g_ext)).copied().unwrap_or(0) > 0
                    && seen.get(&(g_ext, g_hot)).copied().unwrap_or(0) > 0
                {
                    continue;
                }
                let sc = (hi + glob_h[g_ext]) * p * (1.0 - p) * (sii + ext_var[g_ext]);
                if sc > best_sc || (sc == best_sc && gap < best_gap) {
                    best_sc = sc;
                    best_gap = gap;
                    best_pick = Some((g_hot, g_ext));
                }
            }
        }

        best_pick
    }
}

/// Progressive gap-ordered cursor over `by_mean` returning the next unseen
/// pair that includes at least one item outside Core (O(1) amortized per pick).
fn next_unseen_external_pair(
    by_mean: &[usize],
    global_to_local: &[usize],
    seen: &HashMap<(usize, usize), usize>,
    cursor: &mut (usize, usize),
) -> Option<(usize, usize)> {
    let n = by_mean.len();
    while cursor.0 < n {
        let d = cursor.0;
        let r = cursor.1;
        if r + d >= n {
            cursor.0 += 1;
            cursor.1 = 0;
            continue;
        }
        let ga = by_mean[r];
        let gb = by_mean[r + d];
        if global_to_local[ga] != usize::MAX && global_to_local[gb] != usize::MAX {
            cursor.1 += 1;
            continue;
        }
        let ab_seen = seen.get(&(ga, gb)).copied().unwrap_or(0) > 0;
        let ba_seen = seen.get(&(gb, ga)).copied().unwrap_or(0) > 0;
        if !ab_seen || !ba_seen {
            if ab_seen || ba_seen {
                cursor.1 += 1;
            }
            return Some((ga, gb));
        }
        cursor.1 += 1;
    }
    None
}

/// Shared tier partitioning (importance weights, rating-sorted order, Core and
/// Overflow item lists, and batch quotas).
struct TierSplit {
    by_mean: Vec<usize>,
    glob_h: Vec<f64>,
    core: Vec<usize>,
    overflow: Vec<usize>,
    overflow_quota: usize,
    core_quota: usize,
}

fn partition_tiers(
    num_items: usize,
    batch_count: usize,
    lineup_size: usize,
    means: &[f64],
    stds: &[f64],
    ctx: TopHeavyContext,
) -> TierSplit {
    // Sort items by posterior mean descending (deterministic tie-break by index).
    let mut by_mean: Vec<usize> = (0..num_items).collect();
    by_mean.sort_by(|&a, &b| means[b].total_cmp(&means[a]).then_with(|| a.cmp(&b)));

    let top_k = ctx.top_k.min(num_items);

    // Per-item importance: boundary uncertainty around rank k combined with
    // adjacent rank-flip uncertainty inside the top k.
    let mut glob_h = vec![0.0_f64; num_items];
    if top_k < num_items {
        let global_thresh = 0.5 * (means[by_mean[top_k - 1]] + means[by_mean[top_k]]);
        for i in 0..num_items {
            let s = stds[i].max(1e-12);
            let a = normal_cdf((means[i] - global_thresh) / s);
            let ratio = a.min(1.0 - a) / a.max(1.0 - a).max(1e-12);
            if ratio >= ctx.selection_cutoff {
                glob_h[i] = ratio.powf(ctx.selection_sharpness);
            }
        }
    }

    for r in 0..top_k.saturating_sub(1) {
        let u = by_mean[r];
        let v = by_mean[r + 1];
        let var_approx = (stds[u] * stds[u] + stds[v] * stds[v]).max(1e-12);
        let p_flip = normal_cdf(-(means[u] - means[v]).abs() / var_approx.sqrt());
        if p_flip > MIN_ORDER_FLIP_PROB {
            let rank_w = IN_TOPK_ORDER_SCALE * p_flip;
            glob_h[u] = glob_h[u].max(rank_w);
            glob_h[v] = glob_h[v].max(rank_w);
        }
    }

    // Collect all live contenders; if everything is already settled beyond
    // cutoff, keep the top (top_k + 10) items (at least lineup_size) so a
    // valid batch is always formed. When at least 1 contender is live, keep
    // exact glob_h and rely on anchor padding to supply extra lineup slots
    // without diluting focus on the few hot contenders.
    let mut live: Vec<usize> = (0..num_items).filter(|&i| glob_h[i] > 0.0).collect();
    if live.is_empty() {
        let fallback_len = (top_k + 10).max(lineup_size).min(num_items);
        live = by_mean.iter().take(fallback_len).copied().collect();
        for &i in &live {
            glob_h[i] = 1.0;
        }
    }

    live.sort_by(|&a, &b| {
        let wa = glob_h[a] * stds[a] * stds[a];
        let wb = glob_h[b] * stds[b] * stds[b];
        wb.total_cmp(&wa).then_with(|| a.cmp(&b))
    });

    let max_m = num_items.min(MAX_CORE_SIZE);
    let core_len = live.len().min(max_m);
    let core: Vec<usize> = live[..core_len].to_vec();
    let overflow: Vec<usize> = live[core_len..].to_vec();

    let core_mass: f64 = core.iter().map(|&i| glob_h[i] * stds[i] * stds[i]).sum();
    let overflow_mass: f64 = overflow.iter().map(|&i| glob_h[i] * stds[i] * stds[i]).sum();
    let overflow_quota = if !overflow.is_empty() && (core_mass + overflow_mass) > 0.0 {
        let frac = overflow_mass / (core_mass + overflow_mass);
        let max_over = (batch_count * MAX_OVERFLOW_PERCENT) / 100;
        ((batch_count as f64 * frac).round() as usize).min(max_over)
    } else {
        0
    };
    let core_quota = batch_count - overflow_quota;

    TierSplit {
        by_mean,
        glob_h,
        core,
        overflow,
        overflow_quota,
        core_quota,
    }
}

/// Pad small Cores with nearby top-rated anchor items (`glob_h = 0`) so hot
/// contenders always have at least `lineup_size` Core members and unplayed
/// anchor opponents once direct rematches across presentation orders are
/// exhausted.
fn pad_core_with_anchors(
    core: &mut Vec<usize>,
    by_mean: &[usize],
    num_items: usize,
    core_quota: usize,
    lineup_size: usize,
) {
    let max_m = num_items.min(MAX_CORE_SIZE);
    let anchor_target = (core.len() + core_quota.min(MAX_ANCHOR_PADDING))
        .max(lineup_size)
        .min(max_m);
    if core.len() < anchor_target {
        let mut in_core = vec![false; num_items];
        for &id in core.iter() {
            in_core[id] = true;
        }
        for &id in by_mean {
            if core.len() >= anchor_target {
                break;
            }
            if !in_core[id] {
                in_core[id] = true;
                core.push(id);
            }
        }
    }
}

/// Generate `slots.len()` deterministic top-heavy pairs, choosing pair `t`
/// specifically to be unseen by `slots[t]` (its `(judge_id, criterion_id)` pair)
/// while any unseen ordered pair exists for that slot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_top_heavy_dopt_pairs(
    num_items: usize,
    slots: &[JudgementSlot],
    edges: &[WeightedEdge],
    failed_pairs: &[(usize, usize, JudgementSlot)],
    means: &[f64],
    stds: &[f64],
    ctx: TopHeavyContext,
    item1_edge_counts: &[usize],
    edge_counts: &[usize],
) -> Vec<IndexedPair> {
    let pairs_count = slots.len();
    if num_items < 2 || pairs_count == 0 {
        return Vec::new();
    }

    let (slot_to_local, slot_local_indices) = index_slots(slots);
    let num_batch_slots = slot_to_local.len();

    // Per-(judge, criterion) count of prior completed + failed ordered pairs
    // (only for slots that actually appear in this batch; weight-0 / retired
    // judges and other criteria still feed the Hessian below without occupying
    // repeat slots).
    let mut seen_counts_by_slot: Vec<HashMap<(usize, usize), usize>> =
        (0..num_batch_slots).map(|_| HashMap::new()).collect();
    for &e in edges {
        if let Some(&ls) = slot_to_local.get(&e.slot) {
            let (a, b) = presented_pair_order(e);
            *seen_counts_by_slot[ls].entry((a, b)).or_insert(0) += 1;
        }
    }
    for &(a, b, slot) in failed_pairs {
        if let Some(&ls) = slot_to_local.get(&slot) {
            *seen_counts_by_slot[ls].entry((a, b)).or_insert(0) += 1;
        }
    }

    let mut local_first = item1_edge_counts.to_vec();
    let mut local_edges = edge_counts.to_vec();

    let TierSplit {
        by_mean,
        glob_h,
        mut core,
        overflow,
        overflow_quota,
        core_quota,
    } = partition_tiers(num_items, pairs_count, 2, means, stds, ctx);

    let mut pairs = Vec::with_capacity(pairs_count);

    // -----------------------------------------------------------------------
    // Tier 2 (Overflow): O(B log N) lazy-evaluated (CELF) max-heap pairing for
    // contenders beyond Core M. Priorities track each overflow item's actual
    // best available unseen pair score `(h_u + h_v) * p*(1-p) * (v_u + v_v)`
    // so an item whose close opponents are exhausted yields to other overflow
    // items with even matchups instead of burning picks on distant mismatches.
    // -----------------------------------------------------------------------
    if overflow_quota > 0 {
        let mut pool: Vec<usize> = Vec::with_capacity(overflow.len() + core.len());
        pool.extend_from_slice(&overflow);
        pool.extend_from_slice(&core);
        pool.sort_by(|&a, &b| means[b].total_cmp(&means[a]).then_with(|| a.cmp(&b)));

        let mut pos_in_pool = vec![usize::MAX; num_items];
        for (p, &id) in pool.iter().enumerate() {
            pos_in_pool[id] = p;
        }
        let mut eff_var: Vec<f64> = stds.iter().map(|&s| s * s).collect();
        let ub_env = OverflowUpperBound::new(&pool, means, &glob_h, &eff_var);

        let mut heap: BinaryHeap<(TotalF64, Reverse<usize>)> =
            BinaryHeap::with_capacity(overflow.len());
        for &u in &overflow {
            let ub = ub_env.pair_ub(pos_in_pool[u], glob_h[u], eff_var[u]);
            heap.push((TotalF64(ub), Reverse(u)));
        }

        // Per-slot tight score cap (populated lazily when an item's best
        // remaining unseen matchup drops below its prior heap upper bound).
        let mut slot_cap: Vec<HashMap<usize, f64>> =
            (0..num_batch_slots).map(|_| HashMap::new()).collect();
        let mut deferred: Vec<(TotalF64, Reverse<usize>)> = Vec::new();

        for &ls in &slot_local_indices[..overflow_quota] {
            let s_seen = &seen_counts_by_slot[ls];
            let mut best_deferred: Option<(f64, usize, usize)> = None;

            let (best_u, best_v, chosen_sc) = loop {
                if let Some((df_sc, df_u, df_v)) = best_deferred {
                    let top_sc = heap.peek().map_or(-1.0, |&(TotalF64(s), _)| s);
                    if df_sc >= top_sc {
                        // Remove `df_u` from `deferred` so it is re-pushed once
                        // with its post-update bound rather than duplicated.
                        if let Some(pos) = deferred.iter().position(|&(_, Reverse(x))| x == df_u) {
                            deferred.swap_remove(pos);
                        }
                        break (df_u, df_v, df_sc);
                    }
                }

                let (TotalF64(heap_sc), Reverse(u)) =
                    heap.pop().expect("overflow heap must be non-empty");
                let next_sc = heap.peek().map_or(-1.0, |&(TotalF64(s), _)| s);
                let target_sc = best_deferred.map_or(next_sc, |(s, _, _)| next_sc.max(s));

                if num_batch_slots > 1
                    && let Some(&cap) = slot_cap[ls].get(&u)
                    && best_deferred.is_some_and(|(df_sc, _, _)| cap <= df_sc)
                {
                    deferred.push((TotalF64(heap_sc), Reverse(u)));
                    continue;
                }

                let pu = pos_in_pool[u];
                let lo = pu.saturating_sub(OVERFLOW_WINDOW_HALF);
                let hi = (pu + OVERFLOW_WINDOW_HALF + 1).min(pool.len());
                let vu = eff_var[u];
                let hu = glob_h[u];

                let mut best_unseen = None;
                let mut best_unseen_sc = -1.0_f64;
                let mut best_any = pool[if pu > 0 { pu - 1 } else { 1 }];
                let mut best_any_sc = -1.0_f64;

                for &v in &pool[lo..hi] {
                    if v == u {
                        continue;
                    }
                    let p = sigmoid(means[u] - means[v]);
                    let sc = (hu + glob_h[v]) * p * (1.0 - p) * (vu + eff_var[v]);
                    if sc > best_any_sc {
                        best_any_sc = sc;
                        best_any = v;
                    }
                    let uv_cnt = s_seen.get(&(u, v)).copied().unwrap_or(0);
                    let vu_cnt = s_seen.get(&(v, u)).copied().unwrap_or(0);
                    if (uv_cnt == 0 || vu_cnt == 0) && sc > best_unseen_sc {
                        best_unseen_sc = sc;
                        best_unseen = Some(v);
                    }
                }

                // If every neighbor in the initial ±OVERFLOW_WINDOW_HALF window
                // has already been judged in both orders by this slot, widen
                // outward in doubling shells across `pool` (and then across
                // `by_mean`) before ever repeating an ordered pair.
                if best_unseen.is_none() {
                    let mut cur_lo = lo;
                    let mut cur_hi = hi;
                    let mut half = OVERFLOW_WINDOW_HALF;
                    while best_unseen.is_none() && (cur_lo > 0 || cur_hi < pool.len()) {
                        half = half.saturating_mul(2);
                        let new_lo = pu.saturating_sub(half);
                        let new_hi = (pu + half + 1).min(pool.len());
                        for &v in pool[new_lo..cur_lo].iter().chain(&pool[cur_hi..new_hi]) {
                            let uv_cnt = s_seen.get(&(u, v)).copied().unwrap_or(0);
                            let vu_cnt = s_seen.get(&(v, u)).copied().unwrap_or(0);
                            if uv_cnt == 0 || vu_cnt == 0 {
                                let p = sigmoid(means[u] - means[v]);
                                let sc = (hu + glob_h[v]) * p * (1.0 - p) * (vu + eff_var[v]);
                                if sc > best_unseen_sc {
                                    best_unseen_sc = sc;
                                    best_unseen = Some(v);
                                }
                            }
                        }
                        cur_lo = new_lo;
                        cur_hi = new_hi;
                    }

                    if best_unseen.is_none() && pool.len() < num_items {
                        for v in OutwardIter::new(&by_mean, means, means[u]) {
                            if v == u {
                                continue;
                            }
                            let uv_cnt = s_seen.get(&(u, v)).copied().unwrap_or(0);
                            let vu_cnt = s_seen.get(&(v, u)).copied().unwrap_or(0);
                            if uv_cnt == 0 || vu_cnt == 0 {
                                let p = sigmoid(means[u] - means[v]);
                                best_unseen_sc =
                                    (hu + glob_h[v]) * p * (1.0 - p) * (vu + eff_var[v]);
                                best_unseen = Some(v);
                                break;
                            }
                        }
                    }
                }

                let (cand_v, actual_sc) = match best_unseen {
                    Some(v) => (v, best_unseen_sc),
                    None => (best_any, best_any_sc),
                };

                if actual_sc >= target_sc || actual_sc >= heap_sc - 1e-15 * heap_sc.abs().max(1.0) {
                    break (u, cand_v, actual_sc);
                }

                // `u`'s best remaining matchup is strictly weaker than another
                // waiting overflow item: record its tighter cap and yield.
                slot_cap[ls].insert(u, actual_sc);
                let new_ub = if num_batch_slots == 1 {
                    actual_sc
                } else {
                    let cur_ub = ub_env.pair_ub(pu, hu, vu);
                    (0..num_batch_slots)
                        .map(|s| slot_cap[s].get(&u).copied().unwrap_or(cur_ub))
                        .fold(0.0_f64, f64::max)
                };
                if new_ub < heap_sc - 1e-15 * heap_sc.abs().max(1.0) {
                    heap.push((TotalF64(new_ub), Reverse(u)));
                } else {
                    if best_deferred.is_none_or(|(s, _, _)| actual_sc > s) {
                        best_deferred = Some((actual_sc, u, cand_v));
                    }
                    deferred.push((TotalF64(heap_sc), Reverse(u)));
                }
            };

            let uv_cnt = seen_counts_by_slot[ls]
                .get(&(best_u, best_v))
                .copied()
                .unwrap_or(0);
            let vu_cnt = seen_counts_by_slot[ls]
                .get(&(best_v, best_u))
                .copied()
                .unwrap_or(0);
            let (a, b) = choose_orientation(
                best_u,
                best_v,
                uv_cnt,
                vu_cnt,
                &mut local_first,
                &mut local_edges,
            );
            *seen_counts_by_slot[ls].entry((a, b)).or_insert(0) += 1;
            pairs.push((a, b));

            let p_ab = sigmoid(means[a] - means[b] + ctx.bias_logit);
            let w_ab = p_ab * (1.0 - p_ab);
            eff_var[best_u] /= 1.0 + w_ab * eff_var[best_u];
            eff_var[best_v] /= 1.0 + w_ab * eff_var[best_v];

            let post_ub = ub_env.pair_ub(pos_in_pool[best_u], glob_h[best_u], eff_var[best_u]);
            let post_cap = chosen_sc.min(post_ub);
            slot_cap[ls].insert(best_u, post_cap);
            let push_sc = if num_batch_slots == 1 {
                post_cap
            } else {
                (0..num_batch_slots)
                    .map(|s| slot_cap[s].get(&best_u).copied().unwrap_or(post_ub))
                    .fold(0.0_f64, f64::max)
            };
            heap.push((TotalF64(push_sc), Reverse(best_u)));
            for entry in deferred.drain(..) {
                heap.push(entry);
            }
        }
    }

    // -----------------------------------------------------------------------
    // Tier 1 (Core): Schur-complement (M+1)x(M+1) Hessian + Weighted D-Opt
    // + rank-1 Sherman-Morrison intra-batch updates, tracking per-judge seen
    // orientations in a compact flat bitset so slot `t`'s judge never repeats
    // an ordered pair while any unseen ordered pair exists for that judge.
    // -----------------------------------------------------------------------
    if core_quota == 0 {
        return pairs;
    }

    pad_core_with_anchors(&mut core, &by_mean, num_items, core_quota, 2);
    core.sort_by(|&a, &b| means[b].total_cmp(&means[a]).then_with(|| a.cmp(&b)));
    let m = core.len();
    let num_bias = 1usize;
    let dim = m + num_bias;

    let mut global_to_local = vec![usize::MAX; num_items];
    for (loc, &glob) in core.iter().enumerate() {
        global_to_local[glob] = loc;
    }

    let mut a_mat = vec![0.0_f64; dim * dim];
    let theta_prec = 1.0 / ctx.prior_tau2 + ctx.regularization_strength;
    for loc in 0..m {
        a_mat[loc * dim + loc] = theta_prec;
    }
    a_mat[m * dim + m] = 1.0 / ctx.bias_prior_tau2;

    for &e in edges {
        add_edge_to_hessian(
            &mut a_mat,
            dim,
            m,
            num_bias,
            &global_to_local,
            means,
            stds,
            ctx.bias_logit,
            e,
        );
    }
    // Fold in-flight Overflow pairs into Core's Hessian so Core accounts for
    // evidence already scheduled for shared items this round.
    for &(u, v) in &pairs {
        add_edge_to_hessian(
            &mut a_mat,
            dim,
            m,
            num_bias,
            &global_to_local,
            means,
            stds,
            ctx.bias_logit,
            WeightedEdge {
                u,
                v,
                weight: 1.0,
                slot1: 0,
                slot2: 1,
                slot: JudgementSlot { judge_id: 0, criterion_id: 0 },
            },
        );
    }

    // Compact bitset indexed by `(la * m + lb) * words + (ls >> 6)`: bit `ls & 63`
    // is set iff batch slot `ls` has already evaluated, failed, or been scheduled
    // for `(core[la], core[lb])`.
    let words = num_batch_slots.div_ceil(64);
    let mut core_seen_bits = vec![0u64; m * m * words];
    for (ls, s_seen) in seen_counts_by_slot.iter().enumerate() {
        let w_off = ls >> 6;
        let bit = 1u64 << (ls & 63);
        for (&(ga, gb), &cnt) in s_seen {
            if cnt == 0 {
                continue;
            }
            let la = global_to_local[ga];
            let lb = global_to_local[gb];
            if la != usize::MAX && lb != usize::MAX {
                core_seen_bits[(la * m + lb) * words + w_off] |= bit;
            }
        }
    }

    let mut sigma = invert_spd(&a_mat, dim);
    let loc_means: Vec<f64> = core.iter().map(|&g| means[g]).collect();
    let h: Vec<f64> = core.iter().map(|&g| glob_h[g]).collect();
    let mut v_full = vec![0.0_f64; dim];

    // Precomputed external-opponent structures (only consulted when all
    // unseen hot pairs inside Core are exhausted, e.g. with cutoff > 0).
    let hot_core: Vec<usize> = (0..m).filter(|&li| h[li] > 0.0).collect();
    let external_by_mean: Vec<usize> = if m < num_items {
        by_mean
            .iter()
            .copied()
            .filter(|&g| global_to_local[g] == usize::MAX)
            .collect()
    } else {
        Vec::new()
    };
    let mut ext_var: Vec<f64> = if external_by_mean.is_empty() {
        Vec::new()
    } else {
        stds.iter().map(|&s| s * s).collect()
    };
    let mut ext_hot_exhausted = vec![false; num_batch_slots];
    let mut ext_hot_index: Option<ExternalHotPairIndex> = None;
    let mut ext_any_cursor = vec![(1usize, 0usize); num_batch_slots];

    for &ls in &slot_local_indices[overflow_quota..] {
        let w_off = ls >> 6;
        let bit = 1u64 << (ls & 63);

        let mut best_unseen_hot: Option<(usize, usize)> = None;
        let mut best_unseen_hot_sc = -1.0_f64;
        let mut best_unseen_any: Option<(usize, usize)> = None;
        let mut best_unseen_any_sc = -1.0_f64;
        let mut best_repeat = (0usize, 1usize);
        let mut best_repeat_sc = -1.0_f64;

        for i in 0..m {
            let sii = sigma[i * dim + i];
            let mi = loc_means[i];
            let hi = h[i];
            let row = i * dim;
            for j in (i + 1)..m {
                let gap = mi - loc_means[j];
                if gap > CORE_GAP_PRUNE && best_unseen_hot.is_some() {
                    break;
                }
                let ab_seen = (core_seen_bits[(i * m + j) * words + w_off] & bit) != 0;
                let ba_seen = (core_seen_bits[(j * m + i) * words + w_off] & bit) != 0;
                let has_slot = !ab_seen || !ba_seen;
                let w_h = hi + h[j];
                let var = (sii + sigma[j * dim + j] - 2.0 * sigma[row + j]).max(0.0);
                let p = sigmoid(gap);
                let info = p * (1.0 - p) * var;

                if has_slot {
                    if w_h > 0.0 {
                        let sc = w_h * info;
                        if sc > best_unseen_hot_sc {
                            best_unseen_hot_sc = sc;
                            best_unseen_hot = Some((i, j));
                        }
                    } else if best_unseen_hot.is_none() && info > best_unseen_any_sc {
                        best_unseen_any_sc = info;
                        best_unseen_any = Some((i, j));
                    }
                } else if best_unseen_hot.is_none() && best_unseen_any.is_none() && w_h > 0.0 {
                    let sc = w_h * info;
                    if sc > best_repeat_sc {
                        best_repeat_sc = sc;
                        best_repeat = (i, j);
                    }
                }
            }
        }

        // Priority:
        // 1. Unseen hot pair inside Core.
        // 2. Unseen hot Core item vs external opponent outside Core (prevents
        //    cutoff > 0 from pairing settled anchors or repeating while
        //    contested items still have unplayed opponents in the full list).
        // 3. Unseen settled-vs-settled pair inside Core.
        // 4. Unseen pair outside Core (guarantees 0% repeats while any unseen
        //    ordered pair exists anywhere in 0..num_items).
        // 5. Repeat best hot pair inside Core (only when every ordered pair in
        //    0..num_items is already seen by this (judge, criterion)).
        let (gi, gj) = if let Some((li, lj)) = best_unseen_hot {
            (core[li], core[lj])
        } else {
            let mut ext_hot_pick: Option<(usize, usize)> = None;
            if !external_by_mean.is_empty() && !hot_core.is_empty() && !ext_hot_exhausted[ls] {
                let index = ext_hot_index.get_or_insert_with(|| {
                    ExternalHotPairIndex::new(
                        &hot_core,
                        &loc_means,
                        &external_by_mean,
                        means,
                        &glob_h,
                        &ext_var,
                        num_batch_slots,
                    )
                });
                ext_hot_pick = index.pick_best(
                    ls,
                    &hot_core,
                    &core,
                    &loc_means,
                    &h,
                    &sigma,
                    dim,
                    &external_by_mean,
                    means,
                    &glob_h,
                    &ext_var,
                    &seen_counts_by_slot[ls],
                );
                if ext_hot_pick.is_none() {
                    ext_hot_exhausted[ls] = true;
                }
            }

            if let Some(pair) = ext_hot_pick {
                pair
            } else if let Some((li, lj)) = best_unseen_any {
                (core[li], core[lj])
            } else if let Some(pair) = next_unseen_external_pair(
                &by_mean,
                &global_to_local,
                &seen_counts_by_slot[ls],
                &mut ext_any_cursor[ls],
            ) {
                pair
            } else {
                (core[best_repeat.0], core[best_repeat.1])
            }
        };

        let ab_cnt = seen_counts_by_slot[ls].get(&(gi, gj)).copied().unwrap_or(0);
        let ba_cnt = seen_counts_by_slot[ls].get(&(gj, gi)).copied().unwrap_or(0);
        let (a, b) = choose_orientation(
            gi,
            gj,
            ab_cnt,
            ba_cnt,
            &mut local_first,
            &mut local_edges,
        );
        pairs.push((a, b));

        *seen_counts_by_slot[ls].entry((a, b)).or_insert(0) += 1;
        let la = global_to_local[a];
        let lb = global_to_local[b];
        if la != usize::MAX && lb != usize::MAX {
            core_seen_bits[(la * m + lb) * words + w_off] |= bit;
        }

        let p_ab = sigmoid(means[a] - means[b] + ctx.bias_logit);
        let w_ab = p_ab * (1.0 - p_ab);
        let eva = if la == usize::MAX { ext_var[a] } else { 0.0 };
        let evb = if lb == usize::MAX { ext_var[b] } else { 0.0 };
        sherman_morrison_edge(
            &mut sigma,
            dim,
            m,
            num_bias,
            la,
            lb,
            eva,
            evb,
            0,
            1,
            w_ab,
            &mut v_full,
        );
        if la == usize::MAX {
            ext_var[a] /= 1.0 + w_ab * ext_var[a];
        }
        if lb == usize::MAX {
            ext_var[b] /= 1.0 + w_ab * ext_var[b];
        }
    }

    pairs
}

// ---------------------------------------------------------------------------
// 3..=9-item Top-Heavy D-Opt Lineups
// ---------------------------------------------------------------------------

type LineupKey = [usize; MAX_LINEUP_SIZE];

fn make_ordered_key(items: &[usize]) -> LineupKey {
    let mut key = [usize::MAX; MAX_LINEUP_SIZE];
    key[..items.len()].copy_from_slice(items);
    key
}

fn make_sorted_key(items: &[usize]) -> LineupKey {
    let mut key = make_ordered_key(items);
    key[..items.len()].sort_unstable();
    key
}

fn factorial(k: usize) -> usize {
    (1..=k).product()
}

fn next_permutation(a: &mut [usize]) -> bool {
    if a.len() < 2 {
        return false;
    }
    let mut i = a.len() - 1;
    while i > 0 && a[i - 1] >= a[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = a.len() - 1;
    while a[j] <= a[i - 1] {
        j -= 1;
    }
    a.swap(i - 1, j);
    a[i..].reverse();
    true
}

/// Tracks one judge's seen ordered lineups and per-subset saturation in O(1)
/// without ever materializing all `K!` permutations.
struct SeenLineupTracker {
    lineup_size: usize,
    perms_per_subset: usize,
    ordered_counts: HashMap<LineupKey, usize>,
    subset_saturated: HashMap<LineupKey, usize>,
    subset_total: HashMap<LineupKey, usize>,
}

impl SeenLineupTracker {
    fn new(lineup_size: usize) -> Self {
        Self {
            lineup_size,
            perms_per_subset: factorial(lineup_size),
            ordered_counts: HashMap::new(),
            subset_saturated: HashMap::new(),
            subset_total: HashMap::new(),
        }
    }

    fn record_lineup(&mut self, ordered: &[usize]) {
        let ordered_key = make_ordered_key(ordered);
        let sorted_key = make_sorted_key(ordered);
        let count = self.ordered_counts.entry(ordered_key).or_insert(0);
        *count += 1;
        *self.subset_total.entry(sorted_key).or_insert(0) += 1;
        if *count == 1 {
            *self.subset_saturated.entry(sorted_key).or_insert(0) += 1;
        }
    }

    fn subset_has_slot(&self, subset: &[usize]) -> bool {
        let sorted_key = make_sorted_key(subset);
        self.subset_saturated.get(&sorted_key).copied().unwrap_or(0) < self.perms_per_subset
    }

    fn ordered_count(&self, ordered: &[usize]) -> usize {
        self.ordered_counts
            .get(&make_ordered_key(ordered))
            .copied()
            .unwrap_or(0)
    }

    /// Choose a deterministic, slot-balanced presentation ordering of `subset`
    /// with usage count `<= target` for this judge (`target == 0` whenever any
    /// permutation of `subset` is still unseen by this judge, or the pigeonhole
    /// floor once all `K!` permutations have been seen). Updates `slot_counts`
    /// and `appearances` for the chosen ordering.
    fn choose_ordering(
        &self,
        subset: &[usize],
        slot_counts: &mut [[usize; MAX_LINEUP_SIZE]],
        appearances: &mut [usize],
    ) -> IndexedLineup {
        let k = self.lineup_size;
        debug_assert_eq!(subset.len(), k);

        // Build the slot-balanced preferred ordering: for each slot 0..k, pick
        // the remaining item with lowest smoothed exposure in that slot,
        // breaking ties by higher average past slot (so items placed late
        // earlier move up) and then by lower item index.
        let mut remaining = [0usize; MAX_LINEUP_SIZE];
        remaining[..k].copy_from_slice(subset);
        remaining[..k].sort_unstable();
        let mut rem_len = k;

        let mut base = [0usize; MAX_LINEUP_SIZE];
        let inv_k = 1.0 / k as f64;
        let prior_avg_slot = 0.5 * (k - 1) as f64;

        for (slot, dst) in base.iter_mut().enumerate().take(k) {
            let mut best_pos = 0usize;
            let mut best_rate = f64::INFINITY;
            let mut best_avg_slot = f64::NEG_INFINITY;
            let mut best_id = usize::MAX;

            for (pos, &u) in remaining[..rem_len].iter().enumerate() {
                let app = appearances[u] as f64;
                let rate = (slot_counts[u][slot] as f64 + inv_k) / (app + 1.0);
                let slot_sum: usize = (0..k).map(|s| s * slot_counts[u][s]).sum();
                let avg_slot = (slot_sum as f64 + prior_avg_slot) / (app + 1.0);

                let better = rate < best_rate - 1e-12
                    || ((rate - best_rate).abs() <= 1e-12
                        && (avg_slot > best_avg_slot + 1e-12
                            || ((avg_slot - best_avg_slot).abs() <= 1e-12 && u < best_id)));
                if better {
                    best_pos = pos;
                    best_rate = rate;
                    best_avg_slot = avg_slot;
                    best_id = u;
                }
            }
            *dst = remaining[best_pos];
            // Keep remaining sorted so deterministic tie-breaking never drifts.
            remaining.copy_within((best_pos + 1)..rem_len, best_pos);
            rem_len -= 1;
        }

        let sorted_key = make_sorted_key(subset);
        let sat = self.subset_saturated.get(&sorted_key).copied().unwrap_or(0);
        let target = if sat < self.perms_per_subset {
            0
        } else {
            self.subset_total.get(&sorted_key).copied().unwrap_or(0) / self.perms_per_subset
        };

        // Fast path: check `base` and its `k - 1` cyclic rotations first.
        // Cyclic rotations preserve balanced spread across all slots and hit
        // count <= target in O(k) for the vast majority of picks.
        let mut chosen = [0usize; MAX_LINEUP_SIZE];
        let mut rot_buf = [0usize; MAX_LINEUP_SIZE];
        let mut best_rot_cnt = usize::MAX;
        for shift in 0..k {
            for s in 0..k {
                rot_buf[s] = base[(s + shift) % k];
            }
            let cnt = self.ordered_count(&rot_buf[..k]);
            if cnt < best_rot_cnt {
                best_rot_cnt = cnt;
                chosen[..k].copy_from_slice(&rot_buf[..k]);
                if cnt == 0 {
                    break;
                }
            }
        }

        // General path: if every cyclic rotation exceeds the pigeonhole floor
        // `target`, step through lexicographic permutations of `base` until
        // finding one with `count <= target`. Guaranteed to succeed by the
        // pigeonhole principle without materializing all `k!` permutations.
        if best_rot_cnt > target {
            let mut perm = [0usize; MAX_LINEUP_SIZE];
            for (i, p) in perm.iter_mut().enumerate().take(k) {
                *p = i;
            }
            let mut found = false;
            while next_permutation(&mut perm[..k]) {
                for s in 0..k {
                    rot_buf[s] = base[perm[s]];
                }
                let cnt = self.ordered_count(&rot_buf[..k]);
                if cnt <= target {
                    chosen[..k].copy_from_slice(&rot_buf[..k]);
                    found = true;
                    break;
                }
            }
            assert!(
                found,
                "pigeonhole guarantee violated: no permutation had count <= {target}"
            );
        }

        for (slot, &u) in chosen[..k].iter().enumerate() {
            slot_counts[u][slot] += 1;
            appearances[u] += 1;
        }
        chosen[..k].to_vec()
    }
}

/// Greedily extend a seed pair `(s0, s1)` in Core to a `lineup_size`-item
/// subset maximizing cumulative marginal pairwise weighted D-opt information
/// gain. Returns `None` if `require_unseen` is true and every completion of
/// the greedy prefix produces a subset saturated for this judge.
#[allow(clippy::too_many_arguments)]
fn extend_core_seed(
    s0: usize,
    s1: usize,
    lineup_size: usize,
    m: usize,
    dim: usize,
    sigma: &[f64],
    loc_means: &[f64],
    h: &[f64],
    core: &[usize],
    tracker: &SeenLineupTracker,
    require_unseen: bool,
) -> Option<[usize; MAX_LINEUP_SIZE]> {
    let mut chosen = [0usize; MAX_LINEUP_SIZE];
    chosen[0] = s0;
    chosen[1] = s1;
    let mut in_set = [false; MAX_CORE_SIZE];
    in_set[s0] = true;
    in_set[s1] = true;

    let mut global_buf = [0usize; MAX_LINEUP_SIZE];
    global_buf[0] = core[s0];
    global_buf[1] = core[s1];

    for step in 2..lineup_size {
        let is_last = step + 1 == lineup_size;
        let mut best_hot: Option<usize> = None;
        let mut best_hot_sc = -1.0_f64;
        let mut best_any: Option<usize> = None;
        let mut best_any_info = -1.0_f64;

        for c in 0..m {
            if in_set[c] {
                continue;
            }
            if is_last && require_unseen {
                global_buf[step] = core[c];
                if !tracker.subset_has_slot(&global_buf[..lineup_size]) {
                    continue;
                }
            }
            let scc = sigma[c * dim + c];
            let mc = loc_means[c];
            let hc = h[c];
            let row_c = c * dim;
            let mut sc = 0.0_f64;
            let mut info_sum = 0.0_f64;
            for &u in &chosen[..step] {
                let var = (scc + sigma[u * dim + u] - 2.0 * sigma[row_c + u]).max(0.0);
                let p = sigmoid(mc - loc_means[u]);
                let info = p * (1.0 - p) * var;
                info_sum += info;
                sc += (hc + h[u]) * info;
            }
            if sc > 0.0 {
                if sc > best_hot_sc {
                    best_hot_sc = sc;
                    best_hot = Some(c);
                }
            } else if best_hot.is_none() && info_sum > best_any_info {
                best_any_info = info_sum;
                best_any = Some(c);
            }
        }

        let picked = best_hot.or(best_any)?;
        chosen[step] = picked;
        global_buf[step] = core[picked];
        in_set[picked] = true;
    }

    Some(chosen)
}

/// Find an unseen `lineup_size`-item subset combining a hot Core item with at
/// least one item outside Core (used when all hot lineups inside Core are
/// exhausted for this slot, e.g. under `cutoff > 0`).
#[allow(clippy::too_many_arguments)]
fn find_external_hot_lineup(
    hot_core: &[usize],
    core: &[usize],
    external_by_mean: &[usize],
    by_mean: &[usize],
    global_to_local: &[usize],
    sigma: &[f64],
    dim: usize,
    means: &[f64],
    ext_var: &[f64],
    glob_h: &[f64],
    h: &[f64],
    lineup_size: usize,
    tracker: &SeenLineupTracker,
) -> Option<[usize; MAX_LINEUP_SIZE]> {
    if hot_core.is_empty() || external_by_mean.is_empty() {
        return None;
    }

    // Order hot items by current importance * variance descending.
    let mut hot_order: Vec<usize> = hot_core.to_vec();
    hot_order.sort_by(|&a, &b| {
        let wa = h[a] * sigma[a * dim + a];
        let wb = h[b] * sigma[b * dim + b];
        wb.total_cmp(&wa).then_with(|| core[a].cmp(&core[b]))
    });

    let item_var = |g: usize| -> f64 {
        let loc = global_to_local[g];
        if loc != usize::MAX {
            sigma[loc * dim + loc]
        } else {
            ext_var[g]
        }
    };

    let mut subset = [0usize; MAX_LINEUP_SIZE];
    for &li in &hot_order {
        let gi = core[li];
        subset[0] = gi;
        // Try external opponents in ascending rating-gap order around `gi`.
        for g_ext in OutwardIter::new(external_by_mean, means, means[gi]) {
            subset[1] = g_ext;
            // Pick the `lineup_size - 3` closest companion items from `by_mean`.
            let mut filled = 2usize;
            for cand in OutwardIter::new(by_mean, means, means[gi]) {
                if filled == lineup_size - 1 {
                    break;
                }
                if subset[..filled].contains(&cand) {
                    continue;
                }
                subset[filled] = cand;
                filled += 1;
            }
            if filled < lineup_size - 1 {
                continue;
            }

            // Pick the highest-information unseen final member from `by_mean`,
            // scanning up to 64 closest unseen candidates (or further if all
            // closer candidates are already saturated).
            let mut best_last: Option<usize> = None;
            let mut best_sc = -1.0_f64;
            let mut best_gap = f64::INFINITY;
            let mut unseen_checked = 0usize;
            for cand in OutwardIter::new(by_mean, means, means[gi]) {
                if subset[..lineup_size - 1].contains(&cand) {
                    continue;
                }
                subset[lineup_size - 1] = cand;
                if !tracker.subset_has_slot(&subset[..lineup_size]) {
                    continue;
                }
                let vc = item_var(cand);
                let hc = glob_h[cand];
                let mut sc = 0.0_f64;
                for &u in &subset[..lineup_size - 1] {
                    let p = sigmoid(means[cand] - means[u]);
                    sc += (hc + glob_h[u]) * p * (1.0 - p) * (vc + item_var(u));
                }
                let gap = (means[cand] - means[gi]).abs();
                if sc > best_sc || (sc == best_sc && gap < best_gap) {
                    best_sc = sc;
                    best_gap = gap;
                    best_last = Some(cand);
                }
                unseen_checked += 1;
                if unseen_checked >= 64 {
                    break;
                }
            }
            if let Some(last) = best_last {
                subset[lineup_size - 1] = last;
                return Some(subset);
            }
        }
    }
    None
}

/// Progressive cursor over `by_mean` returning the next unseen `lineup_size`
/// subset that includes at least one item outside Core.
fn next_unseen_external_lineup(
    by_mean: &[usize],
    global_to_local: &[usize],
    lineup_size: usize,
    tracker: &SeenLineupTracker,
    cursor: &mut (usize, usize),
) -> Option<[usize; MAX_LINEUP_SIZE]> {
    let n = by_mean.len();
    let prefix_len = lineup_size - 1;
    let mut subset = [0usize; MAX_LINEUP_SIZE];
    while cursor.0 + lineup_size <= n {
        let r = cursor.0;
        let u = cursor.1.max(r + prefix_len);
        if u >= n {
            cursor.0 += 1;
            cursor.1 = cursor.0 + prefix_len;
            continue;
        }
        let mut has_ext = false;
        for s in 0..prefix_len {
            let g = by_mean[r + s];
            subset[s] = g;
            if global_to_local[g] == usize::MAX {
                has_ext = true;
            }
        }
        let gu = by_mean[u];
        subset[prefix_len] = gu;
        if global_to_local[gu] == usize::MAX {
            has_ext = true;
        }
        if !has_ext {
            cursor.1 = u + 1;
            continue;
        }
        if tracker.subset_has_slot(&subset[..lineup_size]) {
            return Some(subset);
        }
        cursor.1 = u + 1;
    }
    None
}

/// Generate `slots.len()` deterministic top-heavy lineups of `lineup_size`
/// (`3..=9`) items each, choosing lineup `t` specifically to be unseen by
/// `slots[t]` (its `(judge_id, criterion_id)` pair) while any unseen ordered
/// lineup exists for that slot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_top_heavy_dopt_lineups(
    num_items: usize,
    slots: &[JudgementSlot],
    lineup_size: usize,
    edges: &[WeightedEdge],
    completed_lineups: &[(Vec<usize>, JudgementSlot)],
    failed_lineups: &[(Vec<usize>, JudgementSlot)],
    means: &[f64],
    stds: &[f64],
    ctx: TopHeavyContext,
    slot_counts_init: &[[usize; MAX_LINEUP_SIZE]],
) -> Vec<IndexedLineup> {
    assert!(
        (MIN_LINEUP_SIZE..=MAX_LINEUP_SIZE).contains(&lineup_size),
        "lineup_size must be between {MIN_LINEUP_SIZE} and {MAX_LINEUP_SIZE}, got {lineup_size}"
    );
    let lineups_count = slots.len();
    if num_items < lineup_size || lineups_count == 0 {
        return Vec::new();
    }

    let (slot_to_local, slot_local_indices) = index_slots(slots);
    let num_batch_slots = slot_to_local.len();

    let mut trackers: Vec<SeenLineupTracker> = (0..num_batch_slots)
        .map(|_| SeenLineupTracker::new(lineup_size))
        .collect();
    for (lineup, slot) in completed_lineups.iter().chain(failed_lineups.iter()) {
        if lineup.len() != lineup_size {
            continue;
        }
        if let Some(&ls) = slot_to_local.get(slot) {
            trackers[ls].record_lineup(lineup);
        }
    }

    let mut local_slot_counts = if slot_counts_init.len() == num_items {
        slot_counts_init.to_vec()
    } else {
        vec![[0usize; MAX_LINEUP_SIZE]; num_items]
    };
    let mut local_appearances: Vec<usize> = local_slot_counts
        .iter()
        .map(|counts| counts[..lineup_size].iter().sum())
        .collect();

    let TierSplit {
        by_mean,
        glob_h,
        mut core,
        overflow,
        overflow_quota,
        core_quota,
    } = partition_tiers(num_items, lineups_count, lineup_size, means, stds, ctx);

    let pair_weight = 2.0 / lineup_size as f64;
    let mut lineups = Vec::with_capacity(lineups_count);

    // -----------------------------------------------------------------------
    // Tier 2 (Overflow): O(B * K * W + B log N) lazy-evaluated (CELF) max-heap
    // deterministic lineup construction for contenders beyond Core M.
    // -----------------------------------------------------------------------
    if overflow_quota > 0 {
        let mut pool: Vec<usize> = Vec::with_capacity(overflow.len() + core.len());
        pool.extend_from_slice(&overflow);
        pool.extend_from_slice(&core);
        pool.sort_by(|&a, &b| means[b].total_cmp(&means[a]).then_with(|| a.cmp(&b)));

        let mut pos_in_pool = vec![usize::MAX; num_items];
        for (p, &id) in pool.iter().enumerate() {
            pos_in_pool[id] = p;
        }
        let mut eff_var: Vec<f64> = stds.iter().map(|&s| s * s).collect();
        let ub_env = OverflowUpperBound::new(&pool, means, &glob_h, &eff_var);

        let mut heap: BinaryHeap<(TotalF64, Reverse<usize>)> =
            BinaryHeap::with_capacity(overflow.len());
        for &u in &overflow {
            let ub = ub_env.pair_ub(pos_in_pool[u], glob_h[u], eff_var[u]);
            heap.push((TotalF64(ub), Reverse(u)));
        }

        let mut slot_cap: Vec<HashMap<usize, f64>> =
            (0..num_batch_slots).map(|_| HashMap::new()).collect();
        let mut deferred: Vec<(TotalF64, Reverse<usize>)> = Vec::new();
        let mut delta_prec = [0.0_f64; MAX_LINEUP_SIZE];

        for &ls in &slot_local_indices[..overflow_quota] {
            let tracker = &mut trackers[ls];
            let mut best_deferred: Option<(f64, usize, [usize; MAX_LINEUP_SIZE])> = None;

            let (best_u, subset, chosen_sc) = loop {
                if let Some((df_sc, df_u, df_subset)) = best_deferred {
                    let top_sc = heap.peek().map_or(-1.0, |&(TotalF64(s), _)| s);
                    if df_sc >= top_sc {
                        if let Some(pos) = deferred.iter().position(|&(_, Reverse(x))| x == df_u) {
                            deferred.swap_remove(pos);
                        }
                        break (df_u, df_subset, df_sc);
                    }
                }

                let (TotalF64(heap_sc), Reverse(u)) =
                    heap.pop().expect("overflow heap must be non-empty");
                let next_sc = heap.peek().map_or(-1.0, |&(TotalF64(s), _)| s);
                let target_sc = best_deferred.map_or(next_sc, |(s, _, _)| next_sc.max(s));

                if num_batch_slots > 1
                    && let Some(&cap) = slot_cap[ls].get(&u)
                    && best_deferred.is_some_and(|(df_sc, _, _)| cap <= df_sc)
                {
                    deferred.push((TotalF64(heap_sc), Reverse(u)));
                    continue;
                }

                let pu = pos_in_pool[u];
                let lo = pu.saturating_sub(OVERFLOW_WINDOW_HALF);
                let hi = (pu + OVERFLOW_WINDOW_HALF + 1).min(pool.len());

                let mut cand_subset = [0usize; MAX_LINEUP_SIZE];
                cand_subset[0] = u;
                for step in 1..lineup_size {
                    let is_last = step + 1 == lineup_size;
                    let mut best_unseen = None;
                    let mut best_unseen_sc = -1.0_f64;
                    let mut best_any = None;
                    let mut best_any_sc = -1.0_f64;

                    for &v in &pool[lo..hi] {
                        if cand_subset[..step].contains(&v) {
                            continue;
                        }
                        let vv = eff_var[v];
                        let hv = glob_h[v];
                        let mut sc = 0.0_f64;
                        for &prev in &cand_subset[..step] {
                            let p = sigmoid(means[v] - means[prev]);
                            sc += (hv + glob_h[prev]) * p * (1.0 - p) * (vv + eff_var[prev]);
                        }
                        if sc > best_any_sc {
                            best_any_sc = sc;
                            best_any = Some(v);
                        }
                        if is_last {
                            cand_subset[step] = v;
                            if tracker.subset_has_slot(&cand_subset[..lineup_size])
                                && sc > best_unseen_sc
                            {
                                best_unseen_sc = sc;
                                best_unseen = Some(v);
                            }
                        }
                    }
                    if is_last && best_unseen.is_none() {
                        let mut cur_lo = lo;
                        let mut cur_hi = hi;
                        let mut half = OVERFLOW_WINDOW_HALF;
                        while best_unseen.is_none() && (cur_lo > 0 || cur_hi < pool.len()) {
                            half = half.saturating_mul(2);
                            let new_lo = pu.saturating_sub(half);
                            let new_hi = (pu + half + 1).min(pool.len());
                            for &v in pool[new_lo..cur_lo].iter().chain(&pool[cur_hi..new_hi]) {
                                if cand_subset[..step].contains(&v) {
                                    continue;
                                }
                                cand_subset[step] = v;
                                if tracker.subset_has_slot(&cand_subset[..lineup_size]) {
                                    let vv = eff_var[v];
                                    let hv = glob_h[v];
                                    let mut sc = 0.0_f64;
                                    for &prev in &cand_subset[..step] {
                                        let p = sigmoid(means[v] - means[prev]);
                                        sc += (hv + glob_h[prev])
                                            * p
                                            * (1.0 - p)
                                            * (vv + eff_var[prev]);
                                    }
                                    if sc > best_unseen_sc {
                                        best_unseen_sc = sc;
                                        best_unseen = Some(v);
                                    }
                                }
                            }
                            cur_lo = new_lo;
                            cur_hi = new_hi;
                        }

                        if best_unseen.is_none() && pool.len() < num_items {
                            for v in OutwardIter::new(&by_mean, means, means[u]) {
                                if cand_subset[..step].contains(&v) {
                                    continue;
                                }
                                cand_subset[step] = v;
                                if tracker.subset_has_slot(&cand_subset[..lineup_size]) {
                                    best_unseen = Some(v);
                                    break;
                                }
                            }
                        }
                    }

                    cand_subset[step] = if is_last {
                        best_unseen
                            .or(best_any)
                            .expect("overflow window must contain at least lineup_size items")
                    } else {
                        best_any.expect("overflow window must contain at least lineup_size items")
                    };
                }

                // Mean incident pair score for `u` across this lineup (always
                // bounded above by `ub_env.pair_ub(pu, hu, vu)`).
                let hu = glob_h[u];
                let vu = eff_var[u];
                let mut inc_sum = 0.0_f64;
                for &v in &cand_subset[1..lineup_size] {
                    let p = sigmoid(means[u] - means[v]);
                    inc_sum += (hu + glob_h[v]) * p * (1.0 - p) * (vu + eff_var[v]);
                }
                let actual_sc = inc_sum / (lineup_size - 1) as f64;

                if actual_sc >= target_sc || actual_sc >= heap_sc - 1e-15 * heap_sc.abs().max(1.0) {
                    break (u, cand_subset, actual_sc);
                }

                slot_cap[ls].insert(u, actual_sc);
                let new_ub = if num_batch_slots == 1 {
                    actual_sc
                } else {
                    let cur_ub = ub_env.pair_ub(pu, hu, vu);
                    (0..num_batch_slots)
                        .map(|s| slot_cap[s].get(&u).copied().unwrap_or(cur_ub))
                        .fold(0.0_f64, f64::max)
                };
                if new_ub < heap_sc - 1e-15 * heap_sc.abs().max(1.0) {
                    heap.push((TotalF64(new_ub), Reverse(u)));
                } else {
                    if best_deferred.is_none_or(|(s, _, _)| actual_sc > s) {
                        best_deferred = Some((actual_sc, u, cand_subset));
                    }
                    deferred.push((TotalF64(heap_sc), Reverse(u)));
                }
            };

            let ordered = tracker.choose_ordering(
                &subset[..lineup_size],
                &mut local_slot_counts,
                &mut local_appearances,
            );
            tracker.record_lineup(&ordered);

            delta_prec[..lineup_size].fill(0.0);
            for a in 0..lineup_size {
                for b in (a + 1)..lineup_size {
                    let ga = ordered[a];
                    let gb = ordered[b];
                    let p_ab = sigmoid(
                        means[ga] - means[gb] + slot_bias_diff(a as u8, b as u8, ctx.bias_logit),
                    );
                    let w_ab = pair_weight * p_ab * (1.0 - p_ab);
                    delta_prec[a] += w_ab;
                    delta_prec[b] += w_ab;
                }
            }
            for (idx, &g) in ordered.iter().enumerate() {
                eff_var[g] /= 1.0 + delta_prec[idx] * eff_var[g];
            }

            let post_ub = ub_env.pair_ub(pos_in_pool[best_u], glob_h[best_u], eff_var[best_u]);
            let post_cap = chosen_sc.min(post_ub);
            slot_cap[ls].insert(best_u, post_cap);
            let push_sc = if num_batch_slots == 1 {
                post_cap
            } else {
                (0..num_batch_slots)
                    .map(|s| slot_cap[s].get(&best_u).copied().unwrap_or(post_ub))
                    .fold(0.0_f64, f64::max)
            };
            heap.push((TotalF64(push_sc), Reverse(best_u)));
            for entry in deferred.drain(..) {
                heap.push(entry);
            }
            lineups.push(ordered);
        }
    }

    // -----------------------------------------------------------------------
    // Tier 1 (Core): Schur-complement (M + K - 1) x (M + K - 1) Hessian +
    // greedy K-item Weighted D-Opt + exact K*(K-1)/2 rank-1 Sherman-Morrison
    // intra-batch updates, tracking per-judge seen ordered lineups so slot
    // `t`'s judge never repeats an ordered lineup while an unseen one exists.
    // -----------------------------------------------------------------------
    if core_quota == 0 {
        return lineups;
    }

    pad_core_with_anchors(&mut core, &by_mean, num_items, core_quota, lineup_size);
    core.sort_by(|&a, &b| means[b].total_cmp(&means[a]).then_with(|| a.cmp(&b)));
    let m = core.len();
    let num_bias = lineup_size - 1;
    let dim = m + num_bias;

    let mut global_to_local = vec![usize::MAX; num_items];
    for (loc, &glob) in core.iter().enumerate() {
        global_to_local[glob] = loc;
    }

    let mut a_mat = vec![0.0_f64; dim * dim];
    let theta_prec = 1.0 / ctx.prior_tau2 + ctx.regularization_strength;
    for loc in 0..m {
        a_mat[loc * dim + loc] = theta_prec;
    }
    let bias_prec = 1.0 / ctx.bias_prior_tau2;
    for b in 0..num_bias {
        a_mat[(m + b) * dim + (m + b)] = bias_prec;
    }

    for &e in edges {
        add_edge_to_hessian(
            &mut a_mat,
            dim,
            m,
            num_bias,
            &global_to_local,
            means,
            stds,
            ctx.bias_logit,
            e,
        );
    }
    // Fold in-flight Overflow lineups into Core's Hessian as their decomposed
    // `2/K`-weighted pairwise edges so Core accounts for evidence already
    // scheduled for shared items this round.
    for lineup in &lineups {
        for a in 0..lineup_size {
            for b in (a + 1)..lineup_size {
                add_edge_to_hessian(
                    &mut a_mat,
                    dim,
                    m,
                    num_bias,
                    &global_to_local,
                    means,
                    stds,
                    ctx.bias_logit,
                    WeightedEdge {
                        u: lineup[a],
                        v: lineup[b],
                        weight: pair_weight,
                        slot1: a as u8,
                        slot2: b as u8,
                        slot: JudgementSlot { judge_id: 0, criterion_id: 0 },
                    },
                );
            }
        }
    }

    let mut sigma = invert_spd(&a_mat, dim);
    let loc_means: Vec<f64> = core.iter().map(|&g| means[g]).collect();
    let h: Vec<f64> = core.iter().map(|&g| glob_h[g]).collect();
    let mut v_full = vec![0.0_f64; dim];

    // Per-slot seed exhaustion flags, lazily allocated only if a chosen seed
    // pair has all K-subset extensions saturated for that (judge, criterion).
    let mut exhausted_seeds: Vec<Vec<bool>> = (0..num_batch_slots).map(|_| Vec::new()).collect();
    let mut all_seeds_exhausted: Vec<bool> = vec![false; num_batch_slots];

    let hot_core: Vec<usize> = (0..m).filter(|&li| h[li] > 0.0).collect();
    let external_by_mean: Vec<usize> = if m < num_items {
        by_mean
            .iter()
            .copied()
            .filter(|&g| global_to_local[g] == usize::MAX)
            .collect()
    } else {
        Vec::new()
    };
    let mut ext_var: Vec<f64> = if external_by_mean.is_empty() {
        Vec::new()
    } else {
        stds.iter().map(|&s| s * s).collect()
    };
    let mut ext_hot_exhausted = vec![false; num_batch_slots];
    let mut ext_any_cursor = vec![(0usize, lineup_size - 1); num_batch_slots];

    for &ls in &slot_local_indices[overflow_quota..] {
        let tracker = &mut trackers[ls];
        let j_exhausted = &mut exhausted_seeds[ls];
        let j_all_exhausted = &mut all_seeds_exhausted[ls];

        // Scan Core for the best non-exhausted seed (`hot_only = true` restricts
        // to seeds touching at least one hot item; `require_unseen = false`
        // allows balanced repeats once everything is exhausted).
        let mut pick_core = |hot_only: bool, require_unseen: bool| -> Option<[usize; MAX_LINEUP_SIZE]> {
            loop {
                let mut best: Option<(usize, usize)> = None;
                let mut best_sc = -1.0_f64;
                for i in 0..m {
                    let sii = sigma[i * dim + i];
                    let mi = loc_means[i];
                    let hi = h[i];
                    let row = i * dim;
                    for j in (i + 1)..m {
                        let gap = mi - loc_means[j];
                        if hot_only && gap > CORE_GAP_PRUNE && best.is_some() {
                            break;
                        }
                        if require_unseen && !j_exhausted.is_empty() && j_exhausted[i * m + j] {
                            continue;
                        }
                        let w_h = hi + h[j];
                        if hot_only && w_h <= 0.0 {
                            continue;
                        }
                        let var = (sii + sigma[j * dim + j] - 2.0 * sigma[row + j]).max(0.0);
                        let p = sigmoid(gap);
                        let info = p * (1.0 - p) * var;
                        let sc = if hot_only { w_h * info } else { info };
                        if sc > best_sc {
                            best_sc = sc;
                            best = Some((i, j));
                        }
                    }
                }
                let (s0, s1) = best?;
                if let Some(loc_set) = extend_core_seed(
                    s0,
                    s1,
                    lineup_size,
                    m,
                    dim,
                    &sigma,
                    &loc_means,
                    &h,
                    &core,
                    tracker,
                    require_unseen,
                ) {
                    let mut gset = [0usize; MAX_LINEUP_SIZE];
                    for s in 0..lineup_size {
                        gset[s] = core[loc_set[s]];
                    }
                    return Some(gset);
                }
                if j_exhausted.is_empty() {
                    *j_exhausted = vec![false; m * m];
                }
                j_exhausted[s0 * m + s1] = true;
            }
        };

        // Priority:
        // 1. Unseen hot lineup inside Core.
        // 2. Unseen hot Core item + external opponents outside Core.
        // 3. Unseen settled-vs-settled lineup inside Core.
        // 4. Unseen external lineup across the full list.
        // 5. Balanced repeat on best hot Core lineup (only once exhausted).
        let mut chosen_subset: Option<[usize; MAX_LINEUP_SIZE]> = None;
        if !*j_all_exhausted {
            chosen_subset = pick_core(true, true);
            if chosen_subset.is_none() && !external_by_mean.is_empty() && !ext_hot_exhausted[ls] {
                chosen_subset = find_external_hot_lineup(
                    &hot_core,
                    &core,
                    &external_by_mean,
                    &by_mean,
                    &global_to_local,
                    &sigma,
                    dim,
                    means,
                    &ext_var,
                    &glob_h,
                    &h,
                    lineup_size,
                    tracker,
                );
                if chosen_subset.is_none() {
                    ext_hot_exhausted[ls] = true;
                }
            }
            if chosen_subset.is_none() {
                chosen_subset = pick_core(false, true);
            }
            if chosen_subset.is_none() && !external_by_mean.is_empty() {
                chosen_subset = next_unseen_external_lineup(
                    &by_mean,
                    &global_to_local,
                    lineup_size,
                    tracker,
                    &mut ext_any_cursor[ls],
                );
            }
            if chosen_subset.is_none() {
                *j_all_exhausted = true;
            }
        }
        let global_subset = chosen_subset.unwrap_or_else(|| {
            pick_core(true, false).expect("Core must have at least one hot seed")
        });

        let ordered = tracker.choose_ordering(
            &global_subset[..lineup_size],
            &mut local_slot_counts,
            &mut local_appearances,
        );
        tracker.record_lineup(&ordered);

        // Apply exact rank-1 Sherman-Morrison covariance updates for every
        // pair (slot a, slot b) in the scheduled lineup with weight 2/K
        // (folding external items via Schur complement).
        for a in 0..lineup_size {
            for b in (a + 1)..lineup_size {
                let ga = ordered[a];
                let gb = ordered[b];
                let la = global_to_local[ga];
                let lb = global_to_local[gb];
                let p_ab = sigmoid(
                    means[ga] - means[gb] + slot_bias_diff(a as u8, b as u8, ctx.bias_logit),
                );
                let w_ab = pair_weight * p_ab * (1.0 - p_ab);
                let eva = if la == usize::MAX { ext_var[ga] } else { 0.0 };
                let evb = if lb == usize::MAX { ext_var[gb] } else { 0.0 };
                sherman_morrison_edge(
                    &mut sigma,
                    dim,
                    m,
                    num_bias,
                    la,
                    lb,
                    eva,
                    evb,
                    a,
                    b,
                    w_ab,
                    &mut v_full,
                );
                if la == usize::MAX {
                    ext_var[ga] /= 1.0 + w_ab * ext_var[ga];
                }
                if lb == usize::MAX {
                    ext_var[gb] /= 1.0 + w_ab * ext_var[gb];
                }
            }
        }

        lineups.push(ordered);
    }

    lineups
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn default_ctx(top_k: usize) -> TopHeavyContext {
        TopHeavyContext {
            top_k,
            selection_sharpness: 0.7,
            selection_cutoff: 0.0005,
            regularization_strength: 0.01,
            prior_tau2: 10.0,
            bias_prior_tau2: 2.0,
            bias_logit: 0.0,
            single_judge_id: Some(0),
        }
    }

    fn slot(judge_id: u64, criterion_id: u64) -> JudgementSlot {
        JudgementSlot { judge_id, criterion_id }
    }

    fn j0(n: usize) -> Vec<JudgementSlot> {
        vec![slot(0, 0); n]
    }

    #[test]
    fn test_dopt_is_deterministic_and_avoids_self_pairs() {
        let n = 40;
        let means: Vec<f64> = (0..n).map(|i| (n - i) as f64 * 0.25).collect();
        let stds = vec![0.6; n];
        let edges: Vec<WeightedEdge> = (0..n)
            .map(|i| WeightedEdge {
                u: i,
                v: (i + 1) % n,
                weight: 1.0,
                slot1: 0,
                slot2: 1,
                slot: slot(0, 0),
            })
            .collect();
        let first = vec![1usize; n];
        let ec = vec![2usize; n];
        let ctx = default_ctx(5);
        let slots = j0(30);

        let p1 = generate_top_heavy_dopt_pairs(n, &slots, &edges, &[], &means, &stds, ctx, &first, &ec);
        let p2 = generate_top_heavy_dopt_pairs(n, &slots, &edges, &[], &means, &stds, ctx, &first, &ec);
        assert_eq!(p1.len(), 30);
        assert_eq!(p1, p2, "top-heavy D-opt pairing must be deterministic");
        assert!(p1.iter().all(|&(a, b)| a != b && a < n && b < n));
    }

    #[test]
    fn test_dopt_concentrates_on_contenders_and_ignores_clear_losers() {
        // Items 0..10 sit near the top-5 boundary; items 10..60 sit far below.
        let n = 60;
        let mut means = vec![-12.0; n];
        for (i, mean) in means.iter_mut().enumerate().take(10) {
            *mean = 4.0 - i as f64 * 0.15;
        }
        let stds = vec![0.5; n];
        let first = vec![1usize; n];
        let ec = vec![2usize; n];

        let pairs = generate_top_heavy_dopt_pairs(n, &j0(40), &[], &[], &means, &stds, default_ctx(5), &first, &ec);
        assert_eq!(pairs.len(), 40);
        assert!(
            pairs.iter().all(|&(a, b)| a < 10 && b < 10),
            "clear losers far below the top-5 boundary should not be scheduled"
        );
    }

    #[test]
    fn test_dopt_overflow_tier_includes_contenders_beyond_core_cap() {
        // 500 near-tied items all contesting top-100: Core holds 240, Overflow
        // must receive a positive share and schedule items outside Core too.
        let n = 500;
        let means: Vec<f64> = (0..n).map(|i| (n - i) as f64 * 0.002).collect();
        let stds = vec![0.8; n];
        let first = vec![1usize; n];
        let ec = vec![2usize; n];

        let pairs = generate_top_heavy_dopt_pairs(n, &j0(200), &[], &[], &means, &stds, default_ctx(100), &first, &ec);
        assert_eq!(pairs.len(), 200);
        let distinct_items: HashSet<usize> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
        assert!(
            distinct_items.len() > 100,
            "two-tier pairing should spread across many live contenders, got {}",
            distinct_items.len()
        );
    }

    #[test]
    fn test_dopt_handles_top_k_equal_to_n_and_settled_fields() {
        let n = 12;
        let means: Vec<f64> = (0..n).map(|i| i as f64 * 50.0).collect();
        let stds = vec![0.01; n];
        let first = vec![1usize; n];
        let ec = vec![2usize; n];

        let p_all = generate_top_heavy_dopt_pairs(n, &j0(15), &[], &[], &means, &stds, default_ctx(n), &first, &ec);
        assert_eq!(p_all.len(), 15);
        assert!(p_all.iter().all(|&(a, b)| a != b));

        let p_one = generate_top_heavy_dopt_pairs(n, &j0(15), &[], &[], &means, &stds, default_ctx(1), &first, &ec);
        assert_eq!(p_one.len(), 15);
        assert!(p_one.iter().all(|&(a, b)| a != b));
    }

    #[test]
    fn test_dopt_balances_first_position_and_uses_reverse_order_before_repeating() {
        let means = vec![1.0, 1.0];
        let stds = vec![0.5, 0.5];
        let first = vec![5, 0];
        let ec = vec![5, 5];

        let pairs = generate_top_heavy_dopt_pairs(2, &j0(4), &[], &[], &means, &stds, default_ctx(1), &first, &ec);
        assert_eq!(pairs, vec![(1, 0), (0, 1), (1, 0), (0, 1)]);
    }

    #[test]
    fn test_dopt_bans_ordered_rematches_while_allowing_reverse_order() {
        let n = 30;
        let mut means = vec![-3.0; n];
        means[0] = 4.0;
        means[1] = 3.9;
        for (i, mean) in means.iter_mut().enumerate().skip(2) {
            *mean = 2.5 - (i as f64) * 0.15;
        }
        let stds = vec![0.4; n];
        let existing = vec![WeightedEdge {
            u: 0,
            v: 1,
            weight: 1.0,
            slot1: 0,
            slot2: 1,
            slot: slot(1, 0),
        }];
        let slots = vec![slot(1, 0); 40];
        let first = vec![1usize; n];
        let ec = vec![2usize; n];

        let pairs = generate_top_heavy_dopt_pairs(n, &slots, &existing, &[], &means, &stds, default_ctx(1), &first, &ec);
        assert_eq!(pairs.len(), 40);

        assert!(!pairs.contains(&(0, 1)), "already-judged ordered pair (0, 1) must be skipped");
        assert!(pairs.contains(&(1, 0)), "unplayed reverse order (1, 0) should be scheduled");

        let unique: HashSet<(usize, usize)> = pairs.iter().copied().collect();
        assert_eq!(unique.len(), pairs.len(), "batch must contain no duplicate ordered pairs");
    }

    #[test]
    fn test_dopt_uneven_judge_weights_produce_zero_per_judge_repeats() {
        // 90/10 judge split (18 slots for judge 11, 2 slots for judge 22):
        // Judge 11 already saw (0, 1) and failed on (1, 0), so judge 11 must
        // get neither (0, 1) nor (1, 0) and zero repeats across its 18 slots.
        // Judge 22 has seen neither, so judge 22 gets (0, 1) and (1, 0) on its
        // 2 slots with zero repeats.
        let n = 20;
        let mut means = vec![-4.0; n];
        means[0] = 4.0;
        means[1] = 3.95;
        let stds = vec![0.5; n];
        let existing = vec![
            WeightedEdge { u: 0, v: 1, weight: 1.0, slot1: 0, slot2: 1, slot: slot(11, 0) },
            // Weight-0 retired judge 99 also saw (0, 1) — must not block judge 22.
            WeightedEdge { u: 0, v: 1, weight: 1.0, slot1: 0, slot2: 1, slot: slot(99, 0) },
        ];
        let failed = vec![(1, 0, slot(11, 0))];
        let mut slots = vec![slot(11, 0); 20];
        slots[3] = slot(22, 0);
        slots[14] = slot(22, 0);
        let first = vec![1usize; n];
        let ec = vec![2usize; n];

        let pairs = generate_top_heavy_dopt_pairs(n, &slots, &existing, &failed, &means, &stds, default_ctx(1), &first, &ec);
        assert_eq!(pairs.len(), 20);

        let mut j11_seen: HashSet<(usize, usize)> = [(0, 1), (1, 0)].into_iter().collect();
        let mut j22_seen: HashSet<(usize, usize)> = HashSet::new();
        for (&s, &pair) in slots.iter().zip(&pairs) {
            if s.judge_id == 11 {
                assert!(j11_seen.insert(pair), "heavy judge 11 repeated ordered pair {pair:?}");
            } else {
                assert!(j22_seen.insert(pair), "light judge 22 repeated ordered pair {pair:?}");
            }
        }
        assert!(j22_seen.contains(&(0, 1)) || j22_seen.contains(&(1, 0)));
    }

    #[test]
    fn test_dopt_allows_same_judge_once_per_criterion_phrasing() {
        // Same judge (1) with 2 criteria phrasings (100 and 200): judge 1
        // already evaluated (0, 1) under criterion 100, so criterion 100 skips
        // (0, 1) while criterion 200 is still allowed to evaluate (0, 1) once.
        let n = 20;
        let mut means = vec![-4.0; n];
        means[0] = 4.0;
        means[1] = 3.95;
        let stds = vec![0.5; n];
        let existing = vec![WeightedEdge {
            u: 0,
            v: 1,
            weight: 1.0,
            slot1: 0,
            slot2: 1,
            slot: slot(1, 100),
        }];
        let slots = vec![
            slot(1, 100),
            slot(1, 200),
            slot(1, 100),
            slot(1, 200),
            slot(1, 100),
            slot(1, 200),
        ];
        let first = vec![1usize; n];
        let ec = vec![2usize; n];

        let pairs = generate_top_heavy_dopt_pairs(n, &slots, &existing, &[], &means, &stds, default_ctx(1), &first, &ec);
        let mut c100_seen: HashSet<(usize, usize)> = [(0, 1)].into_iter().collect();
        let mut c200_seen: HashSet<(usize, usize)> = HashSet::new();
        for (&s, &pair) in slots.iter().zip(&pairs) {
            if s.criterion_id == 100 {
                assert!(c100_seen.insert(pair), "criterion 100 repeated {pair:?}");
            } else {
                assert!(c200_seen.insert(pair), "criterion 200 repeated {pair:?}");
            }
        }
        assert!(c200_seen.contains(&(0, 1)), "criterion 200 should be allowed to evaluate (0, 1)");
    }

    #[test]
    fn test_dopt_lineups_all_sizes_deterministic_distinct_and_empty_below_size() {
        for k in 3..=MAX_LINEUP_SIZE {
            let empty = generate_top_heavy_dopt_lineups(
                k - 1,
                &j0(5),
                k,
                &[],
                &[],
                &[],
                &vec![0.0; k - 1],
                &vec![0.5; k - 1],
                default_ctx(1),
                &[],
            );
            assert!(empty.is_empty(), "k={k}: expected empty when num_items < k");

            for &n in &[k, k + 2, 40] {
                let means: Vec<f64> = (0..n).map(|i| (n - i) as f64 * 0.2).collect();
                let stds = vec![0.6; n];
                let ctx = default_ctx(3.min(n));
                let slots = j0(15);
                let a = generate_top_heavy_dopt_lineups(n, &slots, k, &[], &[], &[], &means, &stds, ctx, &[]);
                let b = generate_top_heavy_dopt_lineups(n, &slots, k, &[], &[], &[], &means, &stds, ctx, &[]);
                assert_eq!(a.len(), 15, "k={k}, n={n}: wrong lineup count");
                assert_eq!(a, b, "k={k}, n={n}: lineup generation must be deterministic");
                for lineup in &a {
                    assert_eq!(lineup.len(), k);
                    let uniq: HashSet<usize> = lineup.iter().copied().collect();
                    assert_eq!(uniq.len(), k, "k={k}, n={n}: duplicate item inside lineup {lineup:?}");
                    assert!(lineup.iter().all(|&x| x < n));
                }
            }
        }
    }

    #[test]
    fn test_dopt_lineups_cycle_all_six_orderings_and_balance_slots() {
        let means = vec![1.0, 1.0, 1.0];
        let stds = vec![0.5, 0.5, 0.5];
        let lineups = generate_top_heavy_dopt_lineups(3, &j0(6), 3, &[], &[], &[], &means, &stds, default_ctx(1), &[]);
        assert_eq!(lineups.len(), 6);

        let unique: HashSet<Vec<usize>> = lineups.iter().cloned().collect();
        assert_eq!(unique.len(), 6, "first 6 picks of 3 items must cover all 6 permutations: {lineups:?}");

        let mut first3_slots = [[0usize; 3]; 3];
        for l in &lineups[..3] {
            for (slot, &item) in l.iter().enumerate() {
                first3_slots[item][slot] += 1;
            }
        }
        assert_eq!(first3_slots, [[1, 1, 1], [1, 1, 1], [1, 1, 1]], "first 3 picks must balance slots evenly");
    }

    #[test]
    fn test_dopt_lineups_exhaust_all_ordered_subsets_before_repeating() {
        let means = vec![2.0, 1.9, 1.8, 1.7];
        let stds = vec![0.5; 4];
        let ctx = default_ctx(1);
        let lineups24 = generate_top_heavy_dopt_lineups(4, &j0(24), 3, &[], &[], &[], &means, &stds, ctx, &[]);
        assert_eq!(lineups24.len(), 24);
        let uniq: HashSet<Vec<usize>> = lineups24.iter().cloned().collect();
        assert_eq!(uniq.len(), 24, "must exhaust all 24 ordered 3-item lineups before repeating");

        let lineups30 = generate_top_heavy_dopt_lineups(4, &j0(30), 3, &[], &[], &[], &means, &stds, ctx, &[]);
        assert_eq!(lineups30.len(), 30);
    }

    #[test]
    fn test_dopt_lineups_uneven_judge_weights_and_failures_have_zero_per_judge_repeats() {
        // 90/10 split across 20 3-way lineups (18 for judge 10, 2 for judge 20).
        // Judge 10 already evaluated [0, 1, 2] and failed [2, 1, 0]; retired
        // judge 99 evaluated [1, 2, 0]. Neither active judge may repeat any
        // ordered lineup it already completed or failed.
        let means = vec![4.0, 3.95, 3.9, 2.0, -4.0];
        let stds = vec![0.5; 5];
        let completed = vec![(vec![0, 1, 2], slot(10, 0)), (vec![1, 2, 0], slot(99, 0))];
        let failed = vec![(vec![2, 1, 0], slot(10, 0))];
        let mut slots = vec![slot(10, 0); 20];
        slots[5] = slot(20, 0);
        slots[15] = slot(20, 0);

        let lineups = generate_top_heavy_dopt_lineups(5, &slots, 3, &[], &completed, &failed, &means, &stds, default_ctx(1), &[]);
        assert_eq!(lineups.len(), 20);

        let mut j10_seen: HashSet<Vec<usize>> = [vec![0, 1, 2], vec![2, 1, 0]].into_iter().collect();
        let mut j20_seen: HashSet<Vec<usize>> = HashSet::new();
        for (&s, lineup) in slots.iter().zip(lineups) {
            if s.judge_id == 10 {
                assert!(j10_seen.insert(lineup.clone()), "heavy judge 10 repeated lineup {lineup:?}");
            } else {
                assert!(j20_seen.insert(lineup.clone()), "light judge 20 repeated lineup {lineup:?}");
            }
        }
    }

    #[test]
    fn test_dopt_lineups_overflow_tier_includes_contenders_beyond_core_cap() {
        let n = 500;
        let means: Vec<f64> = (0..n).map(|i| (n - i) as f64 * 0.002).collect();
        let stds = vec![0.8; n];
        let lineups = generate_top_heavy_dopt_lineups(n, &j0(100), 5, &[], &[], &[], &means, &stds, default_ctx(100), &[]);
        assert_eq!(lineups.len(), 100);
        let distinct_items: HashSet<usize> = lineups.iter().flatten().copied().collect();
        assert!(
            distinct_items.len() > 150,
            "two-tier 5-way lineups should cover many contenders, got {}",
            distinct_items.len()
        );
    }

    #[test]
    fn test_dopt_cutoff_uses_external_opponents_before_settled_pairs_or_repeats() {
        // 150 items with cutoff = 0.05 and top_k = 1: only items 0 and 1 are
        // contested (ratio ~1.0); items 2..150 are settled below cutoff.
        // Core only pads up to 64 anchors (66 items total, 258 ordered pairs
        // involving items 0 or 1 inside Core). Across all 150 items there are
        // 2 * 149 * 2 - 2 = 594 ordered pairs involving item 0 or 1.
        // All 594 must be used before any settled-vs-settled pair is picked,
        // and even after 5,000 picks (exceeding Core's 66*65 = 4,290 ordered
        // pairs) there must be 0 repeated prompts.
        let n = 150;
        let mut means = vec![0.0_f64; n];
        means[0] = 5.0;
        means[1] = 4.98;
        for (i, m) in means.iter_mut().enumerate().skip(2) {
            *m = 2.0 - (i as f64) * 0.03;
        }
        let stds = vec![0.35; n];
        let mut ctx = default_ctx(1);
        ctx.selection_cutoff = 0.05;

        let pairs594 = generate_top_heavy_dopt_pairs(
            n,
            &j0(594),
            &[],
            &[],
            &means,
            &stds,
            ctx,
            &vec![1; n],
            &vec![2; n],
        );
        assert_eq!(pairs594.len(), 594);
        let uniq594: HashSet<IndexedPair> = pairs594.iter().copied().collect();
        assert_eq!(uniq594.len(), 594, "expected 0 repeats across all 594 contested pairs");
        let contested_count = pairs594
            .iter()
            .filter(|&&(a, b)| a <= 1 || b <= 1)
            .count();
        assert_eq!(
            contested_count, 594,
            "all 594 pairs must involve a contested item before pairing settled items"
        );

        // Exceed Core's full ordered-pair capacity (66 * 65 = 4,290) and verify
        // external fallback still yields 0 repeats.
        let pairs5000 = generate_top_heavy_dopt_pairs(
            n,
            &j0(5000),
            &[],
            &[],
            &means,
            &stds,
            ctx,
            &vec![1; n],
            &vec![2; n],
        );
        assert_eq!(pairs5000.len(), 5000);
        let uniq5000: HashSet<IndexedPair> = pairs5000.iter().copied().collect();
        assert_eq!(
            uniq5000.len(),
            5000,
            "expected 0 repeats even beyond Core's 66*65=4290 pair capacity"
        );
    }

    #[test]
    fn test_dopt_lineups_cutoff_uses_external_opponents_before_settled_or_repeats() {
        // 30 items, top_k = 1, cutoff = 0.05, K = 3, with small refit batches
        // of 4 lineups so Core is padded to only 2 + 4 = 6 items (120 ordered
        // 3-item lineups total inside Core). Run 35 batches (140 lineups) and
        // confirm every lineup touches a contested item (0 or 1) using external
        // opponents with 0 repeated lineups.
        let n = 30;
        let mut means = vec![0.0_f64; n];
        means[0] = 5.0;
        means[1] = 4.98;
        for (i, m) in means.iter_mut().enumerate().skip(2) {
            *m = 2.0 - (i as f64) * 0.1;
        }
        let stds = vec![0.35; n];
        let mut ctx = default_ctx(1);
        ctx.selection_cutoff = 0.05;

        let mut completed: Vec<(Vec<usize>, JudgementSlot)> = Vec::new();
        let mut seen: HashSet<Vec<usize>> = HashSet::new();
        for _ in 0..35 {
            let batch = generate_top_heavy_dopt_lineups(
                n,
                &j0(4),
                3,
                &[],
                &completed,
                &[],
                &means,
                &stds,
                ctx,
                &[],
            );
            assert_eq!(batch.len(), 4);
            for l in batch {
                assert!(
                    l.iter().any(|&x| x <= 1),
                    "expected contested item in lineup {l:?} before settled-only lineups"
                );
                assert!(seen.insert(l.clone()), "repeated lineup {l:?}");
                completed.push((l, slot(0, 0)));
            }
        }
        assert_eq!(seen.len(), 140);
    }

    #[test]
    fn test_overflow_pairs_widen_window_zero_repeats_at_10k() {
        // 10,000 items with default settings (cutoff = 0): verify overflow +
        // Core produce 0 repeated ordered pairs across a large batch.
        let n = 10_000;
        let means: Vec<f64> = (0..n).map(|i| -(i as f64) * 0.0002).collect();
        let stds = vec![0.8; n];
        let ctx = default_ctx(1);

        let batch = 2_000;
        let pairs = generate_top_heavy_dopt_pairs(
            n,
            &j0(batch),
            &[],
            &[],
            &means,
            &stds,
            ctx,
            &vec![1; n],
            &vec![2; n],
        );
        assert_eq!(pairs.len(), batch);
        let uniq: HashSet<IndexedPair> = pairs.iter().copied().collect();
        assert_eq!(
            uniq.len(),
            batch,
            "expected 0 repeated ordered pairs at N={n} across {batch} picks"
        );
    }

    #[test]
    fn test_overflow_pairs_widen_beyond_saturated_window() {
        // 300 items (60 in overflow), pre-saturate both orientations between
        // every overflow item and its ±24 neighbors in pool, then generate a
        // batch and verify 0 repeats.
        let n = 300;
        let means: Vec<f64> = (0..n).map(|i| -(i as f64) * 0.001).collect();
        let stds = vec![1.0; n];
        let ctx = default_ctx(1);

        let mut prior_edges = Vec::new();
        let mut prior_set: HashSet<IndexedPair> = HashSet::new();
        for u in 240..n {
            let lo = u.saturating_sub(OVERFLOW_WINDOW_HALF);
            let hi = (u + OVERFLOW_WINDOW_HALF + 1).min(n);
            for v in lo..hi {
                if u == v {
                    continue;
                }
                for (a, b) in [(u, v), (v, u)] {
                    if prior_set.insert((a, b)) {
                        prior_edges.push(WeightedEdge {
                            u: a,
                            v: b,
                            weight: 1.0,
                            slot1: 0,
                            slot2: 1,
                            slot: slot(0, 0),
                        });
                    }
                }
            }
        }

        let pairs = generate_top_heavy_dopt_pairs(
            n,
            &j0(200),
            &prior_edges,
            &[],
            &means,
            &stds,
            ctx,
            &vec![1; n],
            &vec![2; n],
        );
        assert_eq!(pairs.len(), 200);
        let mut seen = prior_set;
        for p in pairs {
            assert!(
                seen.insert(p),
                "overflow pair {p:?} repeated an already-seen ordered pair"
            );
        }
    }

    #[test]
    fn test_cutoff_external_pair_index_matches_bruteforce_and_scales_to_10k() {
        // 1. Exactness check against brute-force scan on varied means, h, and ext_var.
        let n = 500;
        let means: Vec<f64> = (0..n).map(|i| 4.0 - (i as f64) * 0.015).collect();
        let mut stds = vec![0.4; n];
        for (i, s) in stds.iter_mut().enumerate() {
            // Non-uniform variances to exercise prefix/suffix max bounds.
            *s = 0.25 + ((i * 37) % 100) as f64 * 0.015;
        }
        let core: Vec<usize> = vec![0, 1, 2, 10, 50];
        let loc_means: Vec<f64> = core.iter().map(|&g| means[g]).collect();
        let h = vec![1.0, 0.7, 0.2, 0.0, 0.0];
        let hot_core = vec![0usize, 1, 2];
        let dim = core.len() + 1;
        let mut sigma = vec![0.0_f64; dim * dim];
        for i in 0..dim {
            sigma[i * dim + i] = 0.2 + 0.1 * i as f64;
        }
        let external_by_mean: Vec<usize> = (0..n).filter(|g| !core.contains(g)).collect();
        let mut glob_h = vec![0.0_f64; n];
        for (idx, &g) in core.iter().enumerate() {
            glob_h[g] = h[idx];
        }
        let mut ext_var: Vec<f64> = stds.iter().map(|&s| s * s).collect();

        let mut index = ExternalHotPairIndex::new(
            &hot_core,
            &loc_means,
            &external_by_mean,
            &means,
            &glob_h,
            &ext_var,
            1,
        );
        let mut seen: HashMap<(usize, usize), usize> = HashMap::new();

        for step in 0..80 {
            let indexed = index.pick_best(
                0,
                &hot_core,
                &core,
                &loc_means,
                &h,
                &sigma,
                dim,
                &external_by_mean,
                &means,
                &glob_h,
                &ext_var,
                &seen,
            );

            // Brute-force reference.
            let mut brute_sc = -1.0_f64;
            let mut brute_gap = f64::INFINITY;
            let mut brute_pick: Option<(usize, usize)> = None;
            for &li in &hot_core {
                let g_hot = core[li];
                let sii = sigma[li * dim + li];
                let mi = loc_means[li];
                let hi = h[li];
                for &g_ext in &external_by_mean {
                    if seen.get(&(g_hot, g_ext)).copied().unwrap_or(0) > 0
                        && seen.get(&(g_ext, g_hot)).copied().unwrap_or(0) > 0
                    {
                        continue;
                    }
                    let gap = (mi - means[g_ext]).abs();
                    let p = sigmoid(gap);
                    let sc = (hi + glob_h[g_ext]) * p * (1.0 - p) * (sii + ext_var[g_ext]);
                    if sc > brute_sc || (sc == brute_sc && gap < brute_gap) {
                        brute_sc = sc;
                        brute_gap = gap;
                        brute_pick = Some((g_hot, g_ext));
                    }
                }
            }

            let (ig, je) = indexed.expect("expected unseen external pick");
            let (bg, be) = brute_pick.expect("expected brute-force pick");
            let isc = {
                let li = core.iter().position(|&x| x == ig).unwrap();
                let gap = (loc_means[li] - means[je]).abs();
                let p = sigmoid(gap);
                (h[li] + glob_h[je]) * p * (1.0 - p) * (sigma[li * dim + li] + ext_var[je])
            };
            assert!(
                (isc - brute_sc).abs() <= 1e-12,
                "step {step}: indexed ({ig},{je}) sc={isc} != brute ({bg},{be}) sc={brute_sc}"
            );

            // Mark one orientation seen and shrink ext_var like the real loop.
            let ab = seen.get(&(ig, je)).copied().unwrap_or(0);
            if ab == 0 {
                *seen.entry((ig, je)).or_insert(0) += 1;
            } else {
                *seen.entry((je, ig)).or_insert(0) += 1;
            }
            ext_var[je] *= 0.7;
        }

        // 2. Scale test: 10,000 items with cutoff > 0, exhausting Core's hot
        // pairs and spilling heavily into external opponents.
        let n10k = 10_000;
        let mut means10k = vec![0.0_f64; n10k];
        means10k[0] = 5.0;
        means10k[1] = 4.98;
        means10k[2] = 4.96;
        for (i, m) in means10k.iter_mut().enumerate().skip(3) {
            *m = 2.0 - (i as f64) * 0.0005;
        }
        let stds10k = vec![0.35; n10k];
        let mut ctx = default_ctx(1);
        ctx.selection_cutoff = 0.05;

        let pairs = generate_top_heavy_dopt_pairs(
            n10k,
            &j0(2000),
            &[],
            &[],
            &means10k,
            &stds10k,
            ctx,
            &vec![1; n10k],
            &vec![2; n10k],
        );
        assert_eq!(pairs.len(), 2000);
        let uniq: HashSet<IndexedPair> = pairs.iter().copied().collect();
        assert_eq!(uniq.len(), 2000, "expected 0 repeats in 10k cutoff>0 batch");
        for &(a, b) in &pairs {
            assert!(
                a <= 2 || b <= 2,
                "expected every cutoff>0 pick to involve a contested item, got ({a}, {b})"
            );
        }
    }

    #[test]
    fn test_overflow_celf_avoids_mismatched_runaway_and_supports_multi_slot() {
        // Mid-run 10,000-item scenario where Core has tight stds (0.3) and
        // overflow items still have wide stds (1.5). Without opponent-quality
        // priority (CELF), a single overflow item would hog 200+ mismatched
        // picks; with CELF it yields once close opponents are spent.
        let n = 10_000;
        let mut rng = 0x1234_5678_9abc_def0_u64;
        let mut next_u01 = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 11) as f64 + 0.5) / ((1u64 << 53) as f64)
        };
        let mut means = Vec::with_capacity(n);
        for _ in 0..n {
            let u1 = next_u01();
            let u2 = next_u01();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            means.push(z * 1.5);
        }
        means.sort_by(|a, b| b.total_cmp(a));
        let mut stds = vec![1.5_f64; n];
        for s in stds.iter_mut().take(240) {
            *s = 0.3;
        }
        let ctx = default_ctx(1);

        let batch = 5_000;
        let pairs = generate_top_heavy_dopt_pairs(
            n,
            &j0(batch),
            &[],
            &[],
            &means,
            &stds,
            ctx,
            &vec![1; n],
            &vec![2; n],
        );
        assert_eq!(pairs.len(), batch);
        let uniq: HashSet<IndexedPair> = pairs.iter().copied().collect();
        assert_eq!(uniq.len(), batch, "expected 0 repeated ordered pairs");

        let split = partition_tiers(n, batch, 2, &means, &stds, ctx);
        let oq = split.overflow_quota;
        assert!(oq > 0);
        let mut counts = vec![0usize; n];
        let mut pw_sum = 0.0_f64;
        for &(a, b) in &pairs[..oq] {
            counts[a] += 1;
            counts[b] += 1;
            let p = sigmoid(means[a] - means[b]);
            pw_sum += p * (1.0 - p);
        }
        let max_over_item = split.overflow.iter().map(|&u| counts[u]).max().unwrap_or(0);
        let mean_pw_pct = (pw_sum / oq as f64) / 0.25;
        assert!(
            max_over_item <= 80,
            "expected CELF overflow to cap single-item runaway, got max_over_item={max_over_item}"
        );
        assert!(
            mean_pw_pct >= 0.95,
            "expected high overflow matchup quality, got {:.1}%",
            mean_pw_pct * 100.0
        );

        // Multi-slot (2 judges) overflow test: verify 0 per-judge repeats and
        // clean deferred-queue handling across interleaved slots.
        let n_ms = 600;
        let means_ms: Vec<f64> = (0..n_ms).map(|i| -(i as f64) * 0.005).collect();
        let stds_ms = vec![1.0_f64; n_ms];
        let slots_ms: Vec<JudgementSlot> = (0..400).map(|i| slot((i % 2) as u64, 0)).collect();
        let pairs_ms = generate_top_heavy_dopt_pairs(
            n_ms,
            &slots_ms,
            &[],
            &[],
            &means_ms,
            &stds_ms,
            ctx,
            &vec![1; n_ms],
            &vec![2; n_ms],
        );
        assert_eq!(pairs_ms.len(), slots_ms.len());
        let mut seen_by_slot = [HashSet::new(), HashSet::new()];
        for (p, s) in pairs_ms.iter().zip(&slots_ms) {
            assert!(
                seen_by_slot[s.judge_id as usize].insert(*p),
                "multi-slot overflow repeated {p:?} for judge {}",
                s.judge_id
            );
        }
    }
}
