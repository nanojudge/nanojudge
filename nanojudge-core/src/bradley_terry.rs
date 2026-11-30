/// Iterative Maximum Likelihood Estimation for Bradley-Terry model.
///
/// Uses ghost player regularization and fractional wins from logprob-derived probabilities.
/// Internal module — operates on pre-mapped `usize` indices, not caller IDs.
const CONVERGENCE_THRESHOLD: f64 = 1e-6;

pub struct BradleyTerry {
    /// Number of real items (excluding ghost).
    num_items: usize,
    /// Total number of items including ghost player.
    total: usize,
    /// Symmetric per-item opponent list of `(opponent_idx, total_outcomes)` for
    /// real-item matchups (`i != j`), sorted and coalesced by `opponent_idx`.
    /// Precomputing `total_outcomes` avoids repeated map lookups during
    /// iteration and avoids materializing a `num_items`-entry ghost row.
    opponents: Vec<Vec<(usize, f64)>>,
    /// Ghost-player regularization strength (each real item shares
    /// `2 * ghost_strength` total outcomes with the ghost player).
    ghost_strength: f64,
    /// Total wins per item (precomputed for efficiency).
    total_wins: Vec<f64>,
    /// Current scores (indices 0..num_items are real items, last is ghost).
    pub scores: Vec<f64>,
}

impl BradleyTerry {
    /// Build the wins table from `(item1_idx, item2_idx, item1_win_probability)` tuples
    /// with unit weight (`1.0`) per result.
    ///
    /// # Panics
    ///
    /// Panics if any result's item index is `>= num_items`.
    pub fn new(
        num_items: usize,
        results: &[(usize, usize, f64)],
        regularization_strength: f64,
    ) -> Self {
        let weighted: Vec<(usize, usize, f64, f64)> = results
            .iter()
            .map(|&(i1, i2, prob)| (i1, i2, prob, 1.0))
            .collect();
        Self::new_weighted(num_items, &weighted, regularization_strength)
    }

    /// Build the wins table from `(item1_idx, item2_idx, item1_win_probability, weight)` tuples.
    ///
    /// # Panics
    ///
    /// Panics if any result's item index is `>= num_items`, or if any weight is
    /// negative or non-finite.
    pub fn new_weighted(
        num_items: usize,
        results: &[(usize, usize, f64, f64)],
        regularization_strength: f64,
    ) -> Self {
        let ghost_idx = num_items;
        let total = num_items + 1; // real items + ghost
        let ghost_strength = regularization_strength.max(0.0);

        let mut opponents: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_items];
        let mut total_wins = vec![0.0; total];

        for &(i1, i2, prob, weight) in results {
            assert!(i1 < num_items, "item1 index {} out of range (num_items = {})", i1, num_items);
            assert!(i2 < num_items, "item2 index {} out of range (num_items = {})", i2, num_items);
            assert!(weight.is_finite() && weight >= 0.0, "edge weight must be finite and >= 0, got {}", weight);

            if i1 == i2 || weight == 0.0 {
                continue;
            }
            total_wins[i1] += prob * weight;
            total_wins[i2] += (1.0 - prob) * weight;
            opponents[i1].push((i2, weight));
            opponents[i2].push((i1, weight));
        }

        // Coalesce repeated matchups per item so repeated edges cost one
        // division per iteration instead of one per raw edge.
        for adj in &mut opponents {
            if adj.len() > 1 {
                adj.sort_unstable_by_key(|&(j, _)| j);
                let mut write = 0;
                for read in 1..adj.len() {
                    if adj[read].0 == adj[write].0 {
                        adj[write].1 += adj[read].1;
                    } else {
                        write += 1;
                        adj[write] = adj[read];
                    }
                }
                adj.truncate(write + 1);
            }
        }

        // Ghost player regularization (O(n) without storing a ghost adjacency row).
        if ghost_strength > 0.0 {
            for w in total_wins.iter_mut().take(num_items) {
                *w += ghost_strength;
            }
            total_wins[ghost_idx] = num_items as f64 * ghost_strength;
        }

        BradleyTerry {
            num_items,
            total,
            opponents,
            ghost_strength,
            total_wins,
            scores: vec![1.0; total],
        }
    }

    fn run_iteration(&self, new_scores: &mut [f64]) {
        let ghost_idx = self.num_items;
        let ghost_score = self.scores[ghost_idx];
        let ghost_outcomes = 2.0 * self.ghost_strength;

        for (i, new_score) in new_scores.iter_mut().enumerate().take(self.num_items) {
            let total_wins_i = self.total_wins[i];
            if total_wins_i == 0.0 {
                *new_score = 0.0;
                continue;
            }

            let score_i = self.scores[i];
            let mut denominator = 0.0;

            for &(j, total_outcomes) in &self.opponents[i] {
                let sum = score_i + self.scores[j];
                if sum > 0.0 {
                    denominator += total_outcomes / sum;
                }
            }
            if ghost_outcomes > 0.0 {
                let sum = score_i + ghost_score;
                if sum > 0.0 {
                    denominator += ghost_outcomes / sum;
                }
            }

            *new_score = if denominator > 0.0 {
                total_wins_i / denominator
            } else {
                score_i
            };
        }

        // Ghost player update: shares `2 * ghost_strength` outcomes with every real item.
        let ghost_wins = self.total_wins[ghost_idx];
        if ghost_wins == 0.0 {
            new_scores[ghost_idx] = 0.0;
        } else {
            let mut denominator = 0.0;
            for &score_j in &self.scores[..self.num_items] {
                let sum = ghost_score + score_j;
                if sum > 0.0 {
                    denominator += ghost_outcomes / sum;
                }
            }
            new_scores[ghost_idx] = if denominator > 0.0 {
                ghost_wins / denominator
            } else {
                ghost_score
            };
        }
    }

    /// Normalize scores by dividing by the geometric mean.
    /// Items with 0 wins stay at 0 (standard BT behavior).
    fn normalize_scores(scores: &mut [f64]) {
        let mut log_sum = 0.0;
        let mut non_zero_count = 0usize;

        for &score in scores.iter() {
            if score > 0.0 {
                log_sum += score.ln();
                non_zero_count += 1;
            }
        }

        if non_zero_count == 0 {
            return;
        }

        let log_geo_mean = log_sum / non_zero_count as f64;
        let geo_mean = log_geo_mean.exp();

        if geo_mean > 0.0 {
            for score in scores.iter_mut() {
                *score /= geo_mean;
            }
        }
    }

    /// Run iterative BT score calculation with early convergence stopping.
    pub fn calculate_scores(&mut self, iterations: usize) {
        let mut next_scores = vec![0.0; self.total];
        for _ in 0..iterations {
            self.run_iteration(&mut next_scores);
            Self::normalize_scores(&mut next_scores);

            let max_change = next_scores
                .iter()
                .zip(self.scores.iter())
                .map(|(new, old)| (new - old).abs())
                .fold(0.0_f64, f64::max);

            std::mem::swap(&mut self.scores, &mut next_scores);

            if max_change < CONVERGENCE_THRESHOLD {
                break;
            }
        }
    }

    /// Get score for a specific item by index.
    pub fn get_score(&self, item: usize) -> f64 {
        self.scores[item]
    }

    /// Get scores for all real items (excluding ghost), as a slice.
    pub fn real_scores(&self) -> &[f64] {
        &self.scores[..self.num_items]
    }

    /// Number of real items (excluding ghost).
    pub fn num_items(&self) -> usize {
        self.num_items
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_edge(i1: usize, i2: usize, prob: f64) -> (usize, usize, f64) {
        (i1, i2, prob)
    }

    #[test]
    fn test_basic_ranking() {
        // 3 items: 0=A, 1=B, 2=C
        let results = vec![
            make_edge(0, 1, 0.9), // A strongly beats B
            make_edge(0, 2, 0.8), // A beats C
            make_edge(1, 2, 0.7), // B beats C
        ];

        let mut bt = BradleyTerry::new(3, &results, 0.01);
        bt.calculate_scores(30);

        let scores = bt.real_scores();
        // A > B > C
        assert!(scores[0] > scores[1]);
        assert!(scores[1] > scores[2]);
    }

    #[test]
    fn test_no_edges_equal_scores() {
        let results: Vec<(usize, usize, f64)> = vec![];

        let mut bt = BradleyTerry::new(2, &results, 0.01);
        bt.calculate_scores(30);

        let scores = bt.real_scores();
        let diff = (scores[0] - scores[1]).abs();
        assert!(diff < 0.01, "Scores should be nearly equal with no edges");
    }

    #[test]
    fn test_geometric_mean_normalization() {
        let results = vec![make_edge(0, 1, 0.7)];

        let mut bt = BradleyTerry::new(2, &results, 0.01);
        bt.calculate_scores(30);

        let scores = bt.real_scores();
        let product: f64 = scores.iter().product();
        let geo_mean = product.powf(1.0 / scores.len() as f64);
        assert!(
            (geo_mean - 1.0).abs() < 0.1,
            "Geometric mean should be close to 1.0, got {}",
            geo_mean
        );
    }

    #[test]
    fn test_weighted_edges_match_repeated_unweighted_edges() {
        let repeated = vec![
            (0, 1, 0.8),
            (0, 1, 0.8),
            (1, 2, 0.7),
        ];
        let weighted = vec![
            (0, 1, 0.8, 2.0),
            (1, 2, 0.7, 1.0),
            (0, 2, 0.1, 0.0), // zero weight should have no effect
        ];

        let mut bt_rep = BradleyTerry::new(3, &repeated, 0.01);
        bt_rep.calculate_scores(30);
        let mut bt_wt = BradleyTerry::new_weighted(3, &weighted, 0.01);
        bt_wt.calculate_scores(30);

        for i in 0..3 {
            assert!(
                (bt_rep.get_score(i) - bt_wt.get_score(i)).abs() < 1e-12,
                "item {i}: {} vs {}",
                bt_rep.get_score(i),
                bt_wt.get_score(i),
            );
        }
    }
}
