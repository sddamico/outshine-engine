//! The bytes of an image file.
#![no_main]
use libfuzzer_sys::fuzz_target;
use outshine_engine::properties;

fuzz_target!(|image: &[u8]| properties::image(image));
