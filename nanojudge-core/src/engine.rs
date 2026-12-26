/// Ranking engine orchestrator.
///
/// Adapted for a pure computation crate — no async, no HTTP, no IO.
/// The caller obtains judgements externally, then feeds their edges back.
///
/// Items are identified by caller-provided `i64` IDs.
use crate::bradley_terry::BradleyTerry;
use crate::constants::{INITIAL_BRADLEY_TERRY_RATING, MAX_LINEUP_SIZE};
use crate::pairing::{
    assert_lineup_size, generate_uniform_lineups_indexed, generate_uniform_pairings_indexed,
    get_effective_judgement_distribution, JudgementDistribution,
};
use crate::seed::make_rng;
use crate::top_heavy_dopt::{
    generate_top_heavy_dopt_lineups, generate_top_heavy_dopt_pairs, TopHeavyContext, WeightedEdge,
};
use crate::types::{Edge, IdMap, JudgementSlot, Lineup, Pair, ScoringOptions, ScoringResult};
use rand::rngs::StdRng;

/// P(item1 wins) from a verdict distribution, for the Bradley-Terry
/// matchmaking fit.
fn matchmaking_win_prob(probs: &[f64; 2]) -> f64 {
    probs[0]
}

/// Configuration for the ranking engine.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EngineConfig {
    pub judgement_distribution: JudgementDistribution,
    /// Info-gain exponent for opponent window sampling in uniform mode
    /// (unused by top-heavy selection, which uses exact logistic Fisher
    /// information `p*(1-p)`).
    pub matchmaking_sharpness: f64,
    pub min_uniform_edges: usize,
    /// Ghost-player regularization for the interim BT MLE refits that drive
    /// uniform-mode matchmaking. Set it to the same value passed to
    /// `run_scoring` so pairing and scoring regularize alike.
    pub regularization_strength: f64,
    pub seed: Option<u64>,
}

pub struct RankingEngine {
    /// Maps between caller i64 IDs and internal 0..N indices.
    id_map: IdMap,

    /// All successful edges (stored with caller IDs).
    pub completed_edges: Vec<Edge>,
    /// Incident edge count per item (indexed internally 0..num_items).
    pub edge_counts: Vec<usize>,
    /// Number of edges on which each item was `item1` (indexed internally
    /// 0..num_items). Used by the pairing layer to balance position assignments
    /// across refits.
    pub item1_edge_counts: Vec<usize>,

    /// Completed ordered lineups recorded via [`Self::record_lineup`]
    /// (internal item indices in presentation order, paired with their
    /// `(judge_id, criterion_id)` slot). Used by top-heavy lineup selection to
    /// avoid repeating ordered lineups for the same `(judge_id, criterion_id)`
    /// while unplayed orderings remain.
    completed_lineups: Vec<(Vec<usize>, JudgementSlot)>,

    /// Per-item presentation slot counts across completed lineups (lazily
    /// allocated on first [`Self::record_lineup`]). Used to balance slot
    /// exposure across slots `0..lineup_size` in top-heavy lineup selection.
    lineup_slot_counts: Vec<[usize; MAX_LINEUP_SIZE]>,

    /// Ordered pairs that were attempted by a `(judge_id, criterion_id)` slot
    /// and failed (request error or unparseable/low-coverage reply). Counted
    /// against that slot's ordered-rematch cap without adding any evidence to
    /// `completed_edges` or the Hessian.
    failed_pairs: Vec<(usize, usize, JudgementSlot)>,

    /// Ordered lineups (size 3..=9) that were attempted by a
    /// `(judge_id, criterion_id)` slot and failed. Counted against that slot's
    /// ordered lineup cap without adding any evidence to `completed_edges`, the
    /// Hessian, or presentation slot counts.
    failed_lineups: Vec<(Vec<usize>, JudgementSlot)>,

    /// Current BT ratings (indexed internally 0..num_items).
    current_ratings: Vec<f64>,

    /// Posterior stds of `current_ratings`, present only when the ratings came
    /// from an interim posterior fit via `set_current_posterior()` or
    /// `update_from_scoring()`. When set, uniform opponent matchmaking
    /// integrates the win probability over this uncertainty
    /// (`calculate_integrated_info_gain`); when `None` (MLE ratings) the
    /// plug-in info gain is used.
    current_stds: Option<Vec<f64>>,

    /// Top-heavy selection context (top-k, sharpness, cutoff, prior variances,
    /// panel positional bias, active judge IDs) installed by
    /// `update_from_scoring()`. Required by `generate_pairs()` and
    /// `generate_lineups()` once in the TopHeavy stage.
    top_heavy_context: Option<TopHeavyContext>,

    config: EngineConfig,
    rng: StdRng,
}

impl RankingEngine {
    /// Create an engine for ranking the given items.
    ///
    /// # Panics
    ///
    /// - if `item_ids` contains a duplicate ID
    /// - if there are fewer than two items
    /// - if `config.regularization_strength` is not finite and `> 0.0`
    pub fn new(item_ids: &[i64], config: EngineConfig) -> Self {
        let id_map = IdMap::from_ids(item_ids);
        let num_items = id_map.len();
        assert!(num_items >= 2, "RankingEngine requires at least two items to compare.");
        assert!(
            config.regularization_strength.is_finite() && config.regularization_strength > 0.0,
            "regularization_strength must be finite and > 0.0, got {}",
            config.regularization_strength,
        );

        let rng = make_rng(config.seed, crate::seed::SUBSYSTEM_PAIRING);

        RankingEngine {
            id_map,
            completed_edges: Vec::new(),
            edge_counts: vec![0; num_items],
            item1_edge_counts: vec![0; num_items],
            completed_lineups: Vec::new(),
            lineup_slot_counts: Vec::new(),
            failed_pairs: Vec::new(),
            failed_lineups: Vec::new(),
            current_ratings: vec![INITIAL_BRADLEY_TERRY_RATING; num_items],
            current_stds: None,
            top_heavy_context: None,
            config,
            rng,
        }
    }

    /// Number of items being ranked.
    pub fn num_items(&self) -> usize {
        self.id_map.len()
    }

    /// The judgement distribution the next generated set will use, given the
    /// edge counts so far. Top-heavy only once every item has reached at least
    /// `min_uniform_edges.max(1)` edges (otherwise uniform pairing).
    pub fn effective_distribution(&self) -> JudgementDistribution {
        get_effective_judgement_distribution(
            self.config.judgement_distribution,
            self.id_map.len(),
            &self.edge_counts,
            self.config.min_uniform_edges,
        )
    }

    /// A fresh seed for the next scoring call's top-k draws
    /// (`ScoringOptions::selection_seed`), taken from the engine's random
    /// generator: different at every refit, reproducible under
    /// `EngineConfig::seed`.
    pub fn next_selection_seed(&mut self) -> u64 {
        use rand::Rng;
        self.rng.random()
    }

    fn weighted_edges(&self) -> Vec<WeightedEdge> {
        self.completed_edges
            .iter()
            .map(|e| WeightedEdge {
                u: self.id_map.to_idx(e.item1),
                v: self.id_map.to_idx(e.item2),
                weight: e.weight,
                slot1: e.slot1,
                slot2: e.slot2,
                slot: JudgementSlot {
                    judge_id: e.judge_id,
                    criterion_id: e.criterion_id,
                },
            })
            .collect()
    }

    /// Resolve the unique `criterion_id` for single-judge/single-criterion
    /// convenience calls (`generate_pairs` / `generate_lineups`), panicking if
    /// multiple criteria have been recorded (requiring `*_for_slots`).
    fn single_criterion_id(&self) -> u64 {
        let mut seen: Option<u64> = None;
        for cid in self
            .completed_edges
            .iter()
            .map(|e| e.criterion_id)
            .chain(self.completed_lineups.iter().map(|(_, s)| s.criterion_id))
            .chain(self.failed_pairs.iter().map(|(_, _, s)| s.criterion_id))
            .chain(self.failed_lineups.iter().map(|(_, s)| s.criterion_id))
        {
            match seen {
                None => seen = Some(cid),
                Some(prev) => assert_eq!(
                    prev, cid,
                    "TopHeavy selection with multiple criteria requires generate_pairs_for_slots / generate_lineups_for_slots"
                ),
            }
        }
        seen.unwrap_or(0)
    }

    /// Generate `pairs_count` pairs for a single-judge, single-criterion run
    /// using the current effective distribution.
    ///
    /// For multi-judge or multi-criterion runs (including runs with a weight-0
    /// prior-only judge), assign `(judge_id, criterion_id)` slots first and
    /// call [`Self::generate_pairs_for_slots`] so top-heavy selection tracks
    /// seen ordered pairs per `(judge_id, criterion_id)`.
    ///
    /// # Panics
    ///
    /// Panics in top-heavy mode if [`Self::update_from_scoring`] was not called
    /// with `ScoringOptions::selection_sharpness` set, or if more than one
    /// judge or criterion is present in the run (requiring
    /// `generate_pairs_for_slots`).
    pub fn generate_pairs(&mut self, pairs_count: usize) -> Vec<Pair> {
        let effective_judgement_distribution = self.effective_distribution();
        match effective_judgement_distribution {
            JudgementDistribution::Uniform => {
                let slots = vec![JudgementSlot { judge_id: 0, criterion_id: 0 }; pairs_count];
                self.generate_pairs_for_slots(&slots)
            }
            JudgementDistribution::TopHeavy => {
                let ctx = self.top_heavy_context.expect(
                    "TopHeavy pair generation requires update_from_scoring() with selection_sharpness set before generating pairs",
                );
                let judge_id = ctx.single_judge_id.expect(
                    "TopHeavy pair generation with multiple judges requires generate_pairs_for_slots(&slots)",
                );
                let criterion_id = self.single_criterion_id();
                let slots = vec![JudgementSlot { judge_id, criterion_id }; pairs_count];
                self.generate_pairs_for_slots(&slots)
            }
        }
    }

    /// Generate `slots.len()` pairs using the current effective distribution,
    /// where `slots[t]` is the `(judge_id, criterion_id)` assigned to evaluate
    /// pair `t`.
    ///
    /// In `TopHeavy` mode, each pair `t` is chosen specifically to be unseen
    /// (neither completed nor failed) by `slots[t]` while any unseen ordered
    /// pair exists for that `(judge_id, criterion_id)` — guaranteeing zero
    /// prompt repeats even under skewed judge weights, weight-0 prior-only
    /// judges, or multiple criterion phrasings.
    ///
    /// # Panics
    ///
    /// Panics in top-heavy mode if [`Self::update_from_scoring`] was not called
    /// with `ScoringOptions::selection_sharpness` set.
    pub fn generate_pairs_for_slots(&mut self, slots: &[JudgementSlot]) -> Vec<Pair> {
        let num_items = self.id_map.len();
        let pairs_count = slots.len();

        let effective_judgement_distribution = self.effective_distribution();

        let index_pairs = match effective_judgement_distribution {
            JudgementDistribution::Uniform => {
                let min_edge_count = self.edge_counts.iter().copied().min().unwrap_or(0);
                let existing_edges: Vec<(usize, usize)> = if min_edge_count < 2 {
                    self.completed_edges
                        .iter()
                        .map(|e| (self.id_map.to_idx(e.item1), self.id_map.to_idx(e.item2)))
                        .collect()
                } else {
                    Vec::new()
                };
                generate_uniform_pairings_indexed(
                    num_items,
                    pairs_count,
                    &existing_edges,
                    &self.current_ratings,
                    self.current_stds.as_deref(),
                    self.config.matchmaking_sharpness,
                    &self.item1_edge_counts,
                    &self.edge_counts,
                    &mut self.rng,
                )
            }
            JudgementDistribution::TopHeavy => {
                let ctx = self.top_heavy_context.expect(
                    "TopHeavy pair generation requires update_from_scoring() with selection_sharpness set before generating pairs",
                );
                let stds = self.current_stds.as_deref().expect(
                    "TopHeavy pair generation requires posterior stds from update_from_scoring()",
                );
                let weighted_edges = self.weighted_edges();
                generate_top_heavy_dopt_pairs(
                    num_items,
                    slots,
                    &weighted_edges,
                    &self.failed_pairs,
                    &self.current_ratings,
                    stds,
                    ctx,
                    &self.item1_edge_counts,
                    &self.edge_counts,
                )
            }
        };

        // Convert index pairs to ID pairs
        index_pairs.into_iter().map(|(a, b)| {
            (self.id_map.to_id(a), self.id_map.to_id(b))
        }).collect()
    }

    /// Generate `lineups_count` lineups of `lineup_size` items each for a
    /// single-judge, single-criterion run using the current effective
    /// distribution.
    ///
    /// For multi-judge or multi-criterion runs (including runs with a weight-0
    /// prior-only judge), assign `(judge_id, criterion_id)` slots first and
    /// call [`Self::generate_lineups_for_slots`].
    ///
    /// # Panics
    ///
    /// Panics if `lineup_size` is outside `2..=9`, or in top-heavy mode if
    /// [`Self::update_from_scoring`] was not called with
    /// `ScoringOptions::selection_sharpness` set or if more than one judge or
    /// criterion is present in the run.
    pub fn generate_lineups(&mut self, lineups_count: usize, lineup_size: usize) -> Vec<Lineup> {
        assert_lineup_size(lineup_size);
        let effective_judgement_distribution = self.effective_distribution();
        match effective_judgement_distribution {
            JudgementDistribution::Uniform => {
                let slots = vec![JudgementSlot { judge_id: 0, criterion_id: 0 }; lineups_count];
                self.generate_lineups_for_slots(&slots, lineup_size)
            }
            JudgementDistribution::TopHeavy => {
                let ctx = self.top_heavy_context.expect(
                    "TopHeavy lineup generation requires update_from_scoring() with selection_sharpness set before generating lineups",
                );
                let judge_id = ctx.single_judge_id.expect(
                    "TopHeavy lineup generation with multiple judges requires generate_lineups_for_slots(&slots, lineup_size)",
                );
                let criterion_id = self.single_criterion_id();
                let slots = vec![JudgementSlot { judge_id, criterion_id }; lineups_count];
                self.generate_lineups_for_slots(&slots, lineup_size)
            }
        }
    }

    /// Generate `slots.len()` lineups of `lineup_size` items each, where
    /// `slots[t]` is the `(judge_id, criterion_id)` assigned to evaluate lineup
    /// `t`.
    ///
    /// Each lineup receives one judgement, then is folded into edges by the
    /// caller via `lineup::lineup_verdict_to_edges` before being fed back
    /// through `record_edges` (and [`Self::record_lineup`] so top-heavy lineup
    /// selection tracks per-slot ordered lineups and presentation slots).
    ///
    /// In `TopHeavy` mode, returned lineups are already ordered in
    /// slot-balanced presentation order (`A, B, C, ...`) chosen specifically to
    /// be unseen by `slots[t]` while an unseen ordering exists.
    ///
    /// # Panics
    ///
    /// Panics if `lineup_size` is outside `2..=9`, or in top-heavy mode if
    /// [`Self::update_from_scoring`] was not called with
    /// `ScoringOptions::selection_sharpness` set.
    pub fn generate_lineups_for_slots(
        &mut self,
        slots: &[JudgementSlot],
        lineup_size: usize,
    ) -> Vec<Lineup> {
        assert_lineup_size(lineup_size);
        let num_items = self.id_map.len();
        let lineups_count = slots.len();

        let effective_judgement_distribution = self.effective_distribution();

        let index_lineups = match effective_judgement_distribution {
            JudgementDistribution::Uniform => generate_uniform_lineups_indexed(
                num_items,
                lineups_count,
                lineup_size,
                &self.current_ratings,
                self.current_stds.as_deref(),
                self.config.matchmaking_sharpness,
                &self.edge_counts,
                &mut self.rng,
            ),
            JudgementDistribution::TopHeavy => {
                let ctx = self.top_heavy_context.expect(
                    "TopHeavy lineup generation requires update_from_scoring() with selection_sharpness set before generating lineups",
                );
                let stds = self.current_stds.as_deref().expect(
                    "TopHeavy lineup generation requires posterior stds from update_from_scoring()",
                );
                let weighted_edges = self.weighted_edges();
                if lineup_size == 2 {
                    generate_top_heavy_dopt_pairs(
                        num_items,
                        slots,
                        &weighted_edges,
                        &self.failed_pairs,
                        &self.current_ratings,
                        stds,
                        ctx,
                        &self.item1_edge_counts,
                        &self.edge_counts,
                    )
                    .into_iter()
                    .map(|(a, b)| vec![a, b])
                    .collect()
                } else {
                    generate_top_heavy_dopt_lineups(
                        num_items,
                        slots,
                        lineup_size,
                        &weighted_edges,
                        &self.completed_lineups,
                        &self.failed_lineups,
                        &self.current_ratings,
                        stds,
                        ctx,
                        &self.lineup_slot_counts,
                    )
                }
            }
        };

        // Convert index lineups to ID lineups.
        index_lineups
            .into_iter()
            .map(|lineup| lineup.into_iter().map(|idx| self.id_map.to_id(idx)).collect())
            .collect()
    }

    /// Record a completed ordered lineup presentation (caller IDs in slot order
    /// `0..lineup.len()` alongside the `(judge_id, criterion_id)` slot that
    /// evaluated it).
    ///
    /// Call alongside [`Self::record_edges`] in 3+ way runs so top-heavy lineup
    /// selection balances per-slot exposure and avoids repeating an exact
    /// ordered lineup for the same `(judge_id, criterion_id)` while unplayed
    /// orderings remain.
    ///
    /// # Panics
    ///
    /// Panics if `lineup.len()` is outside `2..=9`, if any item ID was not in
    /// the `item_ids` the engine was created with, or if `lineup` contains
    /// duplicate item IDs.
    pub fn record_lineup(&mut self, lineup: &[i64], slot: JudgementSlot) {
        assert_lineup_size(lineup.len());
        let indices: Vec<usize> = lineup.iter().map(|&id| self.id_map.to_idx(id)).collect();
        for a in 0..indices.len() {
            for b in (a + 1)..indices.len() {
                assert_ne!(
                    indices[a], indices[b],
                    "record_lineup requires distinct item IDs, got {lineup:?}"
                );
            }
        }
        if self.lineup_slot_counts.is_empty() {
            self.lineup_slot_counts = vec![[0usize; MAX_LINEUP_SIZE]; self.id_map.len()];
        }
        for (slot_pos, &idx) in indices.iter().enumerate() {
            self.lineup_slot_counts[idx][slot_pos] += 1;
        }
        self.completed_lineups.push((indices, slot));
    }

    /// Completed ordered lineups recorded via [`Self::record_lineup`], mapped
    /// back to caller item IDs in presentation order with their
    /// `(judge_id, criterion_id)` slot.
    pub fn completed_lineups(&self) -> Vec<(Lineup, JudgementSlot)> {
        self.completed_lineups
            .iter()
            .map(|(indices, slot)| {
                (
                    indices.iter().map(|&idx| self.id_map.to_id(idx)).collect(),
                    *slot,
                )
            })
            .collect()
    }

    /// Record a failed judgement attempt (request failure or unparseable reply)
    /// for an ordered pair (`items.len() == 2`) or lineup (`items.len() in 3..=9`)
    /// by `slot` (`(judge_id, criterion_id)`).
    ///
    /// Marks `(items, slot)` as already tried for top-heavy repeat avoidance so
    /// deterministic selection moves on instead of retrying a persistently
    /// failing prompt, without adding any edge to `completed_edges`,
    /// `edge_counts`, or the posterior fit.
    ///
    /// # Panics
    ///
    /// Panics if `items.len()` is outside `2..=9`, if any item ID was not in
    /// the `item_ids` the engine was created with, or if `items` contains
    /// duplicate item IDs.
    pub fn record_failed_judgement(&mut self, items: &[i64], slot: JudgementSlot) {
        assert_lineup_size(items.len());
        let indices: Vec<usize> = items.iter().map(|&id| self.id_map.to_idx(id)).collect();
        for a in 0..indices.len() {
            for b in (a + 1)..indices.len() {
                assert_ne!(
                    indices[a], indices[b],
                    "record_failed_judgement requires distinct item IDs, got {items:?}"
                );
            }
        }
        if indices.len() == 2 {
            self.failed_pairs.push((indices[0], indices[1], slot));
        } else {
            self.failed_lineups.push((indices, slot));
        }
    }

    /// Record edges collected before a refit.
    ///
    /// # Panics
    ///
    /// Panics if a result references an item ID that was not in the
    /// `item_ids` the engine was created with.
    pub fn record_edges(&mut self, results: &[Edge]) {
        for result in results {
            self.completed_edges.push(*result);
            let idx1 = self.id_map.to_idx(result.item1);
            let idx2 = self.id_map.to_idx(result.item2);
            self.edge_counts[idx1] += 1;
            self.edge_counts[idx2] += 1;
            self.item1_edge_counts[idx1] += 1;
        }
    }

    /// Update current rating estimates using Bradley-Terry MLE.
    /// BT MLE is judge-agnostic — it consumes edges as
    /// `(item1, item2, probability, weight)` tuples.
    pub fn update_current_ratings(&mut self) {
        if self.completed_edges.is_empty() {
            return;
        }

        let num_items = self.id_map.len();
        let indexed: Vec<(usize, usize, f64, f64)> = self.completed_edges.iter().map(|c| {
            (
                self.id_map.to_idx(c.item1),
                self.id_map.to_idx(c.item2),
                matchmaking_win_prob(&c.category_probs),
                c.weight,
            )
        }).collect();
        let mut bt = BradleyTerry::new_weighted(num_items, &indexed, self.config.regularization_strength);
        bt.calculate_scores(30);

        for i in 0..num_items {
            self.current_ratings[i] = bt.get_score(i).ln();
        }
        // MLE point estimates carry no posterior uncertainty; any stds or
        // top-heavy context from an earlier posterior fit would be stale.
        self.current_stds = None;
        self.top_heavy_context = None;
    }

    /// Replace the rating state with an interim posterior summary: per-item
    /// posterior mean log-strengths and stds, both indexed like the `item_ids`
    /// the engine was built with (`ScoringResult::item_means` /
    /// `ScoringResult::item_stds` are already in that order). While set, the
    /// stds make opponent matchmaking integrate win probabilities over the
    /// rating uncertainty instead of using point estimates.
    ///
    /// Clears any previously installed top-heavy context so stale bias/prior
    /// parameters cannot linger with fresh ratings. For top-heavy pair
    /// generation, call [`Self::update_from_scoring`] instead.
    ///
    /// # Panics
    ///
    /// Panics if `means` or `stds` length does not equal the item count.
    pub fn set_current_posterior(&mut self, means: &[f64], stds: &[f64]) {
        let num_items = self.id_map.len();
        assert_eq!(means.len(), num_items, "means length mismatch");
        assert_eq!(stds.len(), num_items, "stds length mismatch");
        self.current_ratings.copy_from_slice(means);
        self.current_stds = Some(stds.to_vec());
        self.top_heavy_context = None;
    }

    /// Install the posterior summary and pairing parameters from an interim
    /// [`crate::run_scoring`] call. Updates ratings, posterior stds, and the
    /// top-heavy pair/lineup selection context (top-k, sharpness, cutoff, prior
    /// variances, and panel positional bias).
    ///
    /// # Panics
    ///
    /// - if `result.item_means` or `result.item_stds` length mismatches the
    ///   item count or contains non-finite values (or negative stds)
    /// - if `result.panel_positional_bias` is not finite and in `(0.0, 1.0)`
    /// - if `options.prior_tau2` or `options.bias_prior_tau2` is not finite
    ///   and `> 0.0`
    /// - if `options.selection_sharpness` is `Some(s)` and `s` is not finite
    ///   and `> 0.0`, `options.selection_top_k` is outside `1..=num_items`, or
    ///   `options.selection_cutoff` is not finite or outside `[0.0, 1.0)`
    pub fn update_from_scoring(&mut self, result: &ScoringResult, options: &ScoringOptions) {
        let num_items = self.id_map.len();
        assert_eq!(result.item_means.len(), num_items, "item_means length mismatch");
        assert_eq!(result.item_stds.len(), num_items, "item_stds length mismatch");
        assert!(
            result.item_means.iter().all(|m| m.is_finite()),
            "item_means must be finite"
        );
        assert!(
            result.item_stds.iter().all(|s| s.is_finite() && *s >= 0.0),
            "item_stds must be finite and >= 0.0"
        );
        assert!(
            result.panel_positional_bias.is_finite()
                && result.panel_positional_bias > 0.0
                && result.panel_positional_bias < 1.0,
            "panel_positional_bias must be finite and in (0.0, 1.0), got {}",
            result.panel_positional_bias
        );
        assert!(
            options.regularization_strength.is_finite() && options.regularization_strength >= 0.0,
            "regularization_strength must be finite and >= 0.0, got {}",
            options.regularization_strength
        );
        assert!(
            options.prior_tau2.is_finite() && options.prior_tau2 > 0.0,
            "prior_tau2 must be finite and > 0.0, got {}",
            options.prior_tau2
        );
        assert!(
            options.bias_prior_tau2.is_finite() && options.bias_prior_tau2 > 0.0,
            "bias_prior_tau2 must be finite and > 0.0, got {}",
            options.bias_prior_tau2
        );

        let single_judge_id = if result.judge_analytics.len() == 1 {
            Some(result.judge_analytics[0].judge_id)
        } else {
            None
        };

        let top_heavy_context = options.selection_sharpness.map(|sharpness| {
            assert!(
                sharpness.is_finite() && sharpness > 0.0,
                "selection_sharpness must be finite and > 0.0, got {sharpness}"
            );
            assert!(
                options.selection_top_k >= 1 && options.selection_top_k <= num_items,
                "selection_top_k={} must be in [1, num_items={num_items}]",
                options.selection_top_k
            );
            assert!(
                options.selection_cutoff.is_finite()
                    && options.selection_cutoff >= 0.0
                    && options.selection_cutoff < 1.0,
                "selection_cutoff must be finite and in [0.0, 1.0), got {}",
                options.selection_cutoff
            );
            let pb = result.panel_positional_bias.clamp(1e-6, 1.0 - 1e-6);
            TopHeavyContext {
                top_k: options.selection_top_k,
                selection_sharpness: sharpness,
                selection_cutoff: options.selection_cutoff,
                regularization_strength: options.regularization_strength,
                prior_tau2: options.prior_tau2,
                bias_prior_tau2: options.bias_prior_tau2,
                bias_logit: (pb / (1.0 - pb)).ln(),
                single_judge_id,
            }
        });

        self.current_ratings.copy_from_slice(&result.item_means);
        self.current_stds = Some(result.item_stds.clone());
        self.top_heavy_context = top_heavy_context;
    }

    pub fn current_ratings(&self) -> &[f64] {
        &self.current_ratings
    }

    pub fn current_stds(&self) -> Option<&[f64]> {
        self.current_stds.as_deref()
    }

    pub fn completed_edge_count(&self) -> usize {
        self.completed_edges.len()
    }
}

/// Maximum judgement-attempt budget for a run:
/// `ceil(judgements_per_item * num_items / lineup_size)`.
/// Rounding up ensures the budget contains at least the requested number of
/// item appearances. Each attempt judges one lineup of `lineup_size` items.
///
/// # Panics
///
/// Panics if `lineup_size` is outside the supported range of 2 to 9, if
/// `num_items < lineup_size`, or if `judgements_per_item * num_items`
/// overflows `usize`.
pub fn calculate_budget(num_items: usize, judgements_per_item: usize, lineup_size: usize) -> usize {
    assert_lineup_size(lineup_size);
    assert!(
        num_items >= lineup_size,
        "need at least {lineup_size} items to fill a lineup of that size, got {num_items}"
    );
    judgements_per_item
        .checked_mul(num_items)
        .expect("judgement budget calculation overflow")
        .div_ceil(lineup_size)
}

/// The number of judgements needed for every item to appear at least once.
/// When the item count is not divisible by `lineup_size`, the final judgement
/// contains some items that already appeared. Returns zero when there are too
/// few items to form even one lineup.
///
/// # Panics
///
/// Panics if `lineup_size` is outside the supported range of 2 to 9.
pub fn judgements_needed_for_every_item_to_appear_once(
    num_items: usize,
    lineup_size: usize,
) -> usize {
    assert_lineup_size(lineup_size);
    if num_items < lineup_size {
        0
    } else {
        num_items.div_ceil(lineup_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_calculate_budget() {
        // 10 items, 4 judgements per item, pairwise → 4*10/2 = 20
        assert_eq!(calculate_budget(10, 4, 2), 20);
        // 9 items, 6 judgements per item, lineup of 3 → 6*9/3 = 18
        assert_eq!(calculate_budget(9, 6, 3), 18);
        // Exact division: 11 items, 2 jpi, pairwise → 2*11/2 = 11
        assert_eq!(calculate_budget(11, 2, 2), 11);
        // Non-divisible item appearances round up so no requested slot is lost.
        assert_eq!(calculate_budget(10, 1, 3), 4);
        assert_eq!(calculate_budget(11, 1, 2), 6);
    }

    #[test]
    fn test_judgements_needed_for_every_item_to_appear_once() {
        assert_eq!(judgements_needed_for_every_item_to_appear_once(10, 2), 5);
        assert_eq!(judgements_needed_for_every_item_to_appear_once(9, 3), 3);
        assert_eq!(judgements_needed_for_every_item_to_appear_once(11, 2), 6);
        assert_eq!(judgements_needed_for_every_item_to_appear_once(100, 9), 12);
        assert_eq!(judgements_needed_for_every_item_to_appear_once(2, 3), 0);
    }

    #[test]
    #[should_panic(expected = "lineup_size must be between 2 and 9, got 0")]
    fn test_calculate_budget_rejects_zero_lineup_size() {
        let _ = calculate_budget(10, 4, 0);
    }

    #[test]
    #[should_panic(expected = "need at least 9 items to fill a lineup of that size, got 5")]
    fn test_calculate_budget_rejects_too_few_items() {
        let _ = calculate_budget(5, 10, 9);
    }

    #[test]
    #[should_panic(expected = "judgement budget calculation overflow")]
    fn test_calculate_budget_reports_overflow() {
        let _ = calculate_budget(usize::MAX, 2, 2);
    }

    #[test]
    #[should_panic(expected = "lineup_size must be between 2 and 9, got 10")]
    fn test_judgements_needed_for_every_item_to_appear_once_rejects_unsupported_size() {
        let _ = judgements_needed_for_every_item_to_appear_once(10, 10);
    }

    fn make_input(id1: i64, id2: i64, prob: f64) -> Edge {
        let category_probs = if prob > 0.5 { [1.0, 0.0] } else { [0.0, 1.0] };
        Edge { slot1: 0, slot2: 1, item1: id1, item2: id2, category_probs, judge_id: 0, criterion_id: 0, weight: 1.0 }
    }

    #[test]
    fn test_engine_basic_workflow() {
        let item_ids = vec![10, 20, 30, 40];
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 3,
            regularization_strength: 0.01,
            seed: None,
        };

        let mut engine = RankingEngine::new(&item_ids, config);

        let pairs = engine.generate_pairs(judgements_needed_for_every_item_to_appear_once(
            item_ids.len(),
            2,
        ));
        assert!(!pairs.is_empty());

        // Pairs should contain our IDs, not indices
        for (a, b) in &pairs {
            assert!(item_ids.contains(a), "ID {} not in item_ids", a);
            assert!(item_ids.contains(b), "ID {} not in item_ids", b);
        }

        let results: Vec<Edge> = pairs.iter()
            .map(|(a, b)| make_input(*a, *b, 0.7))
            .collect();

        engine.record_edges(&results);
        engine.update_current_ratings();

        assert_eq!(engine.completed_edge_count(), pairs.len());
    }

    #[test]
    fn test_uniform_pairs_honor_arbitrary_requested_count() {
        let item_ids: Vec<i64> = (0..6).collect();
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 2,
            regularization_strength: 0.01,
            seed: Some(7),
        };
        let mut engine = RankingEngine::new(&item_ids, config);

        let pairs = engine.generate_pairs(11);

        assert_eq!(pairs.len(), 11);
        assert!(pairs.iter().all(|(a, b)| a != b));
    }

    #[test]
    fn test_subdivided_uniform_pairs_reach_edge_threshold_before_advancing() {
        let item_ids: Vec<i64> = (0..5).collect();
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::TopHeavy,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 1,
            regularization_strength: 0.01,
            seed: Some(11),
        };
        let mut engine = RankingEngine::new(&item_ids, config);

        for _ in 0..judgements_needed_for_every_item_to_appear_once(item_ids.len(), 2) {
            let pairs = engine.generate_pairs(1);
            assert_eq!(pairs.len(), 1);
            engine.record_edges(&[make_input(pairs[0].0, pairs[0].1, 0.5)]);
        }

        assert!(engine.edge_counts.iter().all(|&count| count >= 1));
        assert_eq!(engine.effective_distribution(), JudgementDistribution::TopHeavy);
    }

    #[test]
    fn test_uniform_lineups_honor_arbitrary_size_and_cover_remainder() {
        let item_ids: Vec<i64> = (0..10).collect();
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 2,
            regularization_strength: 0.01,
            seed: Some(13),
        };
        let mut engine = RankingEngine::new(&item_ids, config);

        let lineups = engine.generate_lineups(9, 3);

        assert_eq!(lineups.len(), 9);
        assert!(lineups.iter().all(|lineup| {
            lineup.len() == 3
                && lineup[0] != lineup[1]
                && lineup[0] != lineup[2]
                && lineup[1] != lineup[2]
        }));
        let initially_scheduled_items: std::collections::HashSet<i64> = lineups
            [..judgements_needed_for_every_item_to_appear_once(item_ids.len(), 3)]
            .iter()
            .flatten()
            .copied()
            .collect();
        assert_eq!(initially_scheduled_items.len(), item_ids.len());
    }

    #[test]
    fn test_set_current_posterior_and_mle_refit_clears_stds() {
        let item_ids: Vec<i64> = vec![10, 20, 30];
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 3,
            regularization_strength: 0.01,
            seed: None,
        };
        let mut engine = RankingEngine::new(&item_ids, config);

        let means = vec![0.4, -0.1, 0.9];
        let stds = vec![0.5, 1.2, 0.3];
        engine.set_current_posterior(&means, &stds);
        assert_eq!(engine.current_ratings(), means.as_slice());
        assert_eq!(engine.current_stds(), Some(stds.as_slice()));

        // An MLE refit replaces the ratings, so the posterior stds must not
        // survive it — stale stds against fresh point estimates would be wrong.
        engine.record_edges(&[make_input(10, 20, 0.7)]);
        engine.update_current_ratings();
        assert!(engine.current_stds().is_none());
    }

    #[test]
    #[should_panic(expected = "stds length mismatch")]
    fn test_set_current_posterior_length_mismatch_panics() {
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 3,
            regularization_strength: 0.01,
            seed: None,
        };
        let mut engine = RankingEngine::new(&[1, 2, 3], config);
        engine.set_current_posterior(&[0.0, 0.0, 0.0], &[1.0, 1.0]);
    }

    #[test]
    #[should_panic(expected = "at least two items")]
    fn test_engine_requires_two_items() {
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 3,
            regularization_strength: 0.01,
            seed: None,
        };
        let _ = RankingEngine::new(&[1], config);
    }

    #[test]
    #[should_panic(expected = "lineup_size must be between 2 and 9, got 10")]
    fn test_generate_lineups_rejects_oversized_lineup() {
        // The size is rejected here, before any judge is called, rather than
        // later when the returned lineup fails to fold into edges.
        let item_ids: Vec<i64> = (1..=20).collect();
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 3,
            regularization_strength: 0.01,
            seed: None,
        };
        let mut engine = RankingEngine::new(&item_ids, config);
        let _ = engine.generate_lineups(2, 10);
    }

    #[test]
    #[should_panic(expected = "lineup_size must be between 2 and 9, got 1")]
    fn test_generate_lineups_rejects_undersized_lineup() {
        let item_ids: Vec<i64> = (1..=20).collect();
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 3,
            regularization_strength: 0.01,
            seed: None,
        };
        let mut engine = RankingEngine::new(&item_ids, config);
        let _ = engine.generate_lineups(2, 1);
    }

    #[test]
    fn test_first_position_balancing_converges() {
        // Drive the engine through many refits and verify each item's
        // first-position ratio stays close to 0.5. A pure coin flip would also
        // pass with these sample sizes; this test guards against regressions
        // that would degrade balancing (e.g. accidentally stop tracking).
        let item_ids: Vec<i64> = (1..=20).collect();
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 3,
            regularization_strength: 0.01,
            seed: None,
        };

        let mut engine = RankingEngine::new(&item_ids, config);

        let judgements_to_include_every_item_once =
            judgements_needed_for_every_item_to_appear_once(item_ids.len(), 2);
        for _ in 0..342 {
            let pairs = engine.generate_pairs(judgements_to_include_every_item_once);
            let results: Vec<Edge> = pairs.iter()
                .map(|(a, b)| make_input(*a, *b, 0.5))
                .collect();
            engine.record_edges(&results);
        }

        let total_edges: usize = engine.edge_counts.iter().sum::<usize>() / 2;
        assert_eq!(total_edges, 3420);

        for i in 0..engine.num_items() {
            let edges = engine.edge_counts[i];
            assert!(edges > 0, "item {} accumulated zero edges", i);
            let ratio = engine.item1_edge_counts[i] as f64 / edges as f64;
            assert!((ratio - 0.5).abs() < 0.10,
                "item {} drifted: first {} / {} = {:.3}",
                i, engine.item1_edge_counts[i], edges, ratio);
        }
    }

    #[test]
    #[should_panic(expected = "Duplicate item ID")]
    fn test_engine_rejects_duplicate_ids() {
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 3,
            regularization_strength: 0.01,
            seed: None,
        };
        let _ = RankingEngine::new(&[1, 2, 1], config);
    }

    #[test]
    #[should_panic(expected = "regularization_strength")]
    fn test_engine_rejects_zero_regularization_strength() {
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 3,
            regularization_strength: 0.0,
            seed: None,
        };
        let _ = RankingEngine::new(&[1, 2], config);
    }

    #[test]
    fn test_update_current_ratings_honors_edge_weight() {
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::Uniform,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 3,
            regularization_strength: 0.01,
            seed: None,
        };
        let mut engine = RankingEngine::new(&[10, 20], config);
        engine.record_edges(&[
            Edge { slot1: 0, slot2: 1, item1: 10, item2: 20, category_probs: [0.9, 0.1], judge_id: 0, criterion_id: 0, weight: 3.0 },
            Edge { slot1: 0, slot2: 1, item1: 10, item2: 20, category_probs: [0.1, 0.9], judge_id: 0, criterion_id: 0, weight: 0.5 },
        ]);
        engine.update_current_ratings();
        let ratings = engine.current_ratings();
        assert!(
            ratings[0] > ratings[1],
            "heavier win (w=3.0) should outweigh lighter loss (w=0.5), got {:?}",
            ratings,
        );
    }

    #[test]
    fn test_engine_cold_start_connects_graph_across_refits_without_duplicates() {
        // End-to-end check through RankingEngine: after 1 edge/item and a BT
        // refit (producing antisymmetric ratings), the second cold-start round
        // must connect all items into 1 component with no duplicate pairs, and
        // be reproducible under a fixed seed.
        let run = |batch_size: usize| -> (usize, usize, Vec<(i64, i64)>) {
            let n = 60usize;
            let item_ids: Vec<i64> = (1000..1000 + n as i64).collect();
            let config = EngineConfig {
                judgement_distribution: JudgementDistribution::TopHeavy,
                matchmaking_sharpness: 2.0,
                min_uniform_edges: 2,
                regularization_strength: 0.01,
                seed: Some(12345),
            };
            let mut engine = RankingEngine::new(&item_ids, config);
            let mut all_pairs = Vec::new();

            while all_pairs.len() < n {
                let take = (n - all_pairs.len()).min(batch_size);
                let pairs = engine.generate_pairs(take);
                let edges: Vec<Edge> = pairs
                    .iter()
                    .map(|&(a, b)| {
                        let p = 1.0 / (1.0 + ((b - a) as f64 * 0.08).exp());
                        make_input(a, b, p)
                    })
                    .collect();
                engine.record_edges(&edges);
                engine.update_current_ratings();
                all_pairs.extend(pairs);
            }

            // Count connected components over all_pairs.
            let mut parent: Vec<usize> = (0..n).collect();
            let find = |p: &mut [usize], mut x: usize| {
                while p[x] != x {
                    p[x] = p[p[x]];
                    x = p[x];
                }
                x
            };
            let mut unique = std::collections::HashSet::new();
            for &(a, b) in &all_pairs {
                let ia = (a - 1000) as usize;
                let ib = (b - 1000) as usize;
                let ra = find(&mut parent, ia);
                let rb = find(&mut parent, ib);
                parent[ra] = rb;
                unique.insert((ia.min(ib), ia.max(ib)));
            }
            let roots: std::collections::HashSet<usize> =
                (0..n).map(|i| find(&mut parent, i)).collect();
            (roots.len(), unique.len(), all_pairs)
        };

        // Full half-round (refit right at 1 edge/item) and partial batches.
        for &batch_size in &[30usize, 15usize, 60usize] {
            let (comps, unique, pairs_a) = run(batch_size);
            let (_, _, pairs_b) = run(batch_size);
            assert_eq!(comps, 1, "batch_size={batch_size} left {comps} components");
            assert_eq!(unique, 60, "batch_size={batch_size} produced duplicate cold-start pairs");
            assert_eq!(pairs_a, pairs_b, "batch_size={batch_size} was not reproducible");
        }
    }

    #[test]
    fn test_engine_top_heavy_dopt_pairs_after_update_from_scoring() {
        use crate::scoring::run_scoring;
        use crate::types::JudgeInfo;

        let item_ids: Vec<i64> = (100..130).collect();
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::TopHeavy,
            matchmaking_sharpness: 2.0,
            min_uniform_edges: 2,
            regularization_strength: 0.01,
            seed: Some(77),
        };
        let mut engine = RankingEngine::new(&item_ids, config);

        // Cold-start stage (2 edges/item = 30 pairs).
        let cold_pairs = engine.generate_pairs(item_ids.len());
        let cold_edges: Vec<Edge> = cold_pairs
            .iter()
            .map(|&(a, b)| {
                let p = 1.0 / (1.0 + ((b - a) as f64 * 0.2).exp());
                Edge::new(a, b, [p, 1.0 - p], 0)
            })
            .collect();
        engine.record_edges(&cold_edges);
        assert_eq!(engine.effective_distribution(), JudgementDistribution::TopHeavy);

        let opts = ScoringOptions {
            confidence_level: 0.95,
            selection_sharpness: Some(0.7),
            selection_top_k: 5,
            selection_cutoff: 0.0005,
            selection_draws: 500,
            selection_seed: 1,
            regularization_strength: 0.01,
            prior_tau2: 10.0,
            bias_prior_tau2: 2.0,
            bias_prior_logit: 0.0,
        };
        let judge_info = JudgeInfo { judge_ids: vec![0], logprobs_mode: true };
        let scored = run_scoring(&item_ids, &engine.completed_edges, &opts, &judge_info);
        engine.update_from_scoring(&scored, &opts);

        // Top-heavy pair generation is deterministic and returns caller IDs.
        let batch_a = engine.generate_pairs(25);
        let batch_b = engine.generate_pairs(25);
        assert_eq!(batch_a.len(), 25);
        assert_eq!(batch_a, batch_b);
        for &(a, b) in &batch_a {
            assert_ne!(a, b);
            assert!(item_ids.contains(&a) && item_ids.contains(&b));
        }
    }

    #[test]
    #[should_panic(expected = "update_from_scoring")]
    fn test_engine_top_heavy_pairs_panics_without_update_from_scoring() {
        let item_ids: Vec<i64> = vec![1, 2, 3, 4];
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::TopHeavy,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 1,
            regularization_strength: 0.01,
            seed: Some(1),
        };
        let mut engine = RankingEngine::new(&item_ids, config);
        engine.record_edges(&[
            make_input(1, 2, 0.7),
            make_input(3, 4, 0.7),
        ]);
        assert_eq!(engine.effective_distribution(), JudgementDistribution::TopHeavy);
        let _ = engine.generate_pairs(2);
    }

    #[test]
    fn test_engine_top_heavy_dopt_lineups_after_update_from_scoring() {
        use crate::lineup::{lineup_verdict_to_edges, LineupVerdict};
        use crate::scoring::run_scoring;
        use crate::types::JudgeInfo;

        let item_ids: Vec<i64> = (100..130).collect();
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::TopHeavy,
            matchmaking_sharpness: 2.0,
            min_uniform_edges: 2,
            regularization_strength: 0.01,
            seed: Some(77),
        };
        let mut engine = RankingEngine::new(&item_ids, config);

        // Cold-start stage (10 three-way lineups = 2 edges/item).
        let cold_lineups = engine.generate_lineups(10, 3);
        for lineup in &cold_lineups {
            let mut order: Vec<usize> = (0..3).collect();
            order.sort_by_key(|&i| lineup[i]);
            let verdict = LineupVerdict { ranking: order, place_probs: vec![0.75, 0.75] };
            let edges = lineup_verdict_to_edges(lineup, &verdict, 0);
            engine.record_edges(&edges);
            engine.record_lineup(lineup, JudgementSlot { judge_id: 0, criterion_id: 0 });
        }
        assert_eq!(engine.effective_distribution(), JudgementDistribution::TopHeavy);
        assert_eq!(engine.completed_lineups().len(), 10);

        let opts = ScoringOptions {
            confidence_level: 0.95,
            selection_sharpness: Some(0.7),
            selection_top_k: 5,
            selection_cutoff: 0.0005,
            selection_draws: 500,
            selection_seed: 1,
            regularization_strength: 0.01,
            prior_tau2: 10.0,
            bias_prior_tau2: 2.0,
            bias_prior_logit: 0.0,
        };
        let judge_info = JudgeInfo { judge_ids: vec![0], logprobs_mode: true };
        let scored = run_scoring(&item_ids, &engine.completed_edges, &opts, &judge_info);
        engine.update_from_scoring(&scored, &opts);

        let batch_a = engine.generate_lineups(15, 3);
        let batch_b = engine.generate_lineups(15, 3);
        assert_eq!(batch_a.len(), 15);
        assert_eq!(batch_a, batch_b);
        for l in &batch_a {
            assert_eq!(l.len(), 3);
            assert!(l[0] != l[1] && l[0] != l[2] && l[1] != l[2]);
            assert!(l.iter().all(|id| item_ids.contains(id)));
            assert!(
                !cold_lineups.contains(l),
                "already-judged ordered lineup {l:?} must not repeat while fresh lineups exist"
            );
        }
    }

    #[test]
    #[should_panic(expected = "update_from_scoring")]
    fn test_engine_top_heavy_lineups_panics_without_update_from_scoring() {
        let item_ids: Vec<i64> = vec![1, 2, 3, 4];
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::TopHeavy,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 1,
            regularization_strength: 0.01,
            seed: Some(1),
        };
        let mut engine = RankingEngine::new(&item_ids, config);
        engine.record_edges(&[
            make_input(1, 2, 0.7),
            make_input(3, 4, 0.7),
        ]);
        assert_eq!(engine.effective_distribution(), JudgementDistribution::TopHeavy);
        let _ = engine.generate_lineups(2, 3);
    }

    #[test]
    fn test_engine_failed_judgements_are_skipped_without_adding_edges() {
        use crate::scoring::run_scoring;
        use crate::types::JudgeInfo;

        let item_ids: Vec<i64> = (100..120).collect();
        let config = EngineConfig {
            judgement_distribution: JudgementDistribution::TopHeavy,
            matchmaking_sharpness: 1.0,
            min_uniform_edges: 2,
            regularization_strength: 0.01,
            seed: Some(5),
        };
        let mut engine = RankingEngine::new(&item_ids, config);

        let cold_pairs = engine.generate_pairs(item_ids.len());
        let cold_edges: Vec<Edge> = cold_pairs
            .iter()
            .map(|&(a, b)| Edge::new(a, b, [0.6, 0.4], 10))
            .collect();
        engine.record_edges(&cold_edges);

        let opts = ScoringOptions {
            confidence_level: 0.95,
            selection_sharpness: Some(0.7),
            selection_top_k: 3,
            selection_cutoff: 0.0,
            selection_draws: 500,
            selection_seed: 1,
            regularization_strength: 0.01,
            prior_tau2: 10.0,
            bias_prior_tau2: 2.0,
            bias_prior_logit: 0.0,
        };
        // Judge 99 is a retired weight-0 judge; only judge 10 receives slots.
        let judge_info = JudgeInfo { judge_ids: vec![10, 99], logprobs_mode: true };
        let scored = run_scoring(&item_ids, &engine.completed_edges, &opts, &judge_info);
        engine.update_from_scoring(&scored, &opts);

        let slot10 = JudgementSlot { judge_id: 10, criterion_id: 0 };
        let first_pick = engine.generate_pairs_for_slots(&[slot10])[0];
        let edges_before = engine.completed_edge_count();
        engine.record_failed_judgement(&[first_pick.0, first_pick.1], slot10);
        assert_eq!(engine.completed_edge_count(), edges_before, "failed judgement must not add an edge");

        let next_batch = engine.generate_pairs_for_slots(&[slot10; 10]);
        assert!(
            !next_batch.contains(&first_pick),
            "failed ordered pair {first_pick:?} must not be retried by the same active judge"
        );

        // Same check for 3-way lineups.
        let first_lineup = engine.generate_lineups_for_slots(&[slot10], 3).pop().unwrap();
        engine.record_failed_judgement(&first_lineup, slot10);
        assert_eq!(engine.completed_edge_count(), edges_before);
        let next_lineups = engine.generate_lineups_for_slots(&[slot10; 10], 3);
        assert!(
            !next_lineups.contains(&first_lineup),
            "failed ordered lineup {first_lineup:?} must not be retried by the same active judge"
        );
    }
}
