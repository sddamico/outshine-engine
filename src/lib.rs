//! Fast local inference for Muse Glimmer 1.5. The program is `cli`; only it and the
//! fuzz targets use this library.

mod bench;
mod cache;
mod checkpoint;
mod cli;
mod copy;
mod draft;
mod engine;
mod gemini;
mod gpu;
mod lowbit;
mod media;
mod messages;
mod model;
mod prompt;
#[cfg(any(test, fuzzing))]
#[expect(
    clippy::expect_used,
    clippy::missing_panics_doc,
    clippy::panic,
    reason = "a check that fails panics"
)]
pub mod properties;
mod reasoning;
mod responses;
mod sampling;
mod server;
mod slot;
mod speculative;
#[cfg(test)]
mod tests;
mod video;
mod vision;

pub use cli::run;
