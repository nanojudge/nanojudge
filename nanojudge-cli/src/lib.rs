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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    fn assert_send_future<F: std::future::Future + Send>(_: F) {}

    /// Compile-time check that every public async entrypoint returns a `Send`
    /// future (so library callers can `tokio::spawn` them).
    #[test]
    fn test_public_async_entrypoints_are_send() {
        fn check_rank(
            args: args::RankArgs,
            args2: args::RankArgs,
            req: RankRequest,
            prepared: PreparedRun,
            cancelled: Arc<AtomicBool>,
            reporter: Arc<dyn Reporter>,
        ) {
            assert_send_future(rank::prepare(args, reporter.clone()));
            assert_send_future(rank::prepare_request(req, reporter.clone()));
            assert_send_future(prepared.run(cancelled.clone()));
            assert_send_future(rank::run(args2, cancelled.clone(), reporter.clone()));
            assert_send_future(rank::run_request(RankRequest::default(), cancelled, reporter));
        }

        fn check_benchmark(
            args: args::BenchmarkArgs,
            args2: args::BenchmarkArgs,
            req: BenchmarkRequest,
            reporter: Arc<dyn Reporter>,
        ) {
            assert_send_future(benchmark::run(args, reporter.clone()));
            assert_send_future(benchmark::run_with(args2, reporter.clone(), |_| {}));
            assert_send_future(benchmark::run_request(req, reporter.clone()));
            assert_send_future(benchmark::run_request_with(BenchmarkRequest::default(), reporter, |_| {}));
        }

        fn check_probe(
            args: args::ProbeArgs,
            req: ProbeRequest,
            reporter: &dyn Reporter,
        ) {
            assert_send_future(probe::run(args, reporter));
            assert_send_future(probe::run_request(req, reporter));
        }

        let _ = (check_rank, check_benchmark, check_probe);
    }
}
