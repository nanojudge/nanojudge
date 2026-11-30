pub mod args;
pub mod benchmark;
pub mod config;
mod error;
mod items;
mod jsonl;
mod llm;
pub mod output;
mod parse;
pub mod probe;
mod prompt;
pub mod rank;
mod report;
mod resolve;
pub mod score;

pub use args::OutputFormat;
pub use benchmark::{BenchmarkReport, BenchmarkRequest, LatencyStats};
pub use config::{JudgeConfig, NanojudgeConfig};
pub use error::{Error, Result};
pub use items::Item;
pub use output::RankingOutput;
pub use probe::{JudgeProbeResult, ProbeRequest};
pub use rank::{PreparedRun, RankRequest};
pub use report::{Reporter, SilentReporter, StderrReporter};
pub use score::ScoreOptions;

pub(crate) const DEFAULT_BENCHMARK_PAIRS: usize = 100;

pub(crate) const DEFAULT_CONFIDENCE_LEVEL: f64 = 0.95;
pub(crate) const DEFAULT_REGULARIZATION_STRENGTH: f64 = 0.01;
pub(crate) const DEFAULT_PRIOR_TAU2: f64 = 10.0;
pub(crate) const DEFAULT_BIAS_PRIOR_TAU2: f64 = 2.0;
pub(crate) const DEFAULT_BIAS_PRIOR: f64 = 0.5;
