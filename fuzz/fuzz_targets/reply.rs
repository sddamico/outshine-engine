//! The first three bytes pick the API, what the client sees of the reasoning and the stop
//! sequences. The rest is what the model samples, as `properties::sampled` reads it.
#![no_main]
use libfuzzer_sys::fuzz_target;
use outshine_engine::properties::{self, Api};

const STOPS: [&[&str]; 4] = [&[], &["word"], &["🦀", "</atem"], &["a <", "<|"]];

fuzz_target!(|input: &[u8]| {
    if let Some((&[api, reasoning, stops], text)) = input.split_first_chunk() {
        properties::reply(
            Api::ALL[usize::from(api) % Api::ALL.len()],
            ["updates", "summarized"][usize::from(reasoning) % 2],
            STOPS[usize::from(stops) % STOPS.len()],
            text,
        );
    }
});
