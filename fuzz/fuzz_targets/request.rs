//! The first byte picks the API, and the rest is the body of a request.
#![no_main]
use libfuzzer_sys::fuzz_target;
use outshine_engine::properties::{self, Api};

fuzz_target!(|input: &[u8]| {
    if let Some((&api, body)) = input.split_first() {
        properties::request(Api::ALL[usize::from(api) % Api::ALL.len()], body);
    }
});
