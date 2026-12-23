//! The first eight bytes are the size of the data, and the rest is the header.
#![no_main]
use libfuzzer_sys::fuzz_target;
use outshine_engine::properties;

fuzz_target!(|input: &[u8]| {
    if let Some((&size, header)) = input.split_first_chunk() {
        properties::safetensors(header, u64::from_le_bytes(size));
    }
});
