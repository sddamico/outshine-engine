use super::*;
use crate::prompt::Prompt;

fn head_logits(model: &Model) -> Result<Vec<u8>> {
    model.project_logits()?;
    model.a.logits.read(model.config.vocab_size * 2)
}

#[test]
#[ignore = "requires the 30B checkpoint and exclusive GPU access"]
fn compressed_head_scales_reproduce_raw_logits() -> Result<()> {
    let root = Path::new("../Muse-Glimmer-1.5-30B-NVFP4");
    let mut model = Model::load(root, 256, 1)?;
    model.cache_head_scales()?;
    let mut compressed = model.compressed_head.take();
    let lanes = compressed
        .as_ref()
        .context("compressed head scales did not fit")?
        .exception_lanes;
    assert!(
        lanes > 0,
        "the checkpoint head should exercise exception lanes"
    );
    let tokens = Prompt::load(root)?
        .encode("The quick brown fox jumps over the lazy dog. 1234567890 ü 🌍")?;
    let mut last = Vec::new();
    for &token in &tokens {
        model.step(token, None, false)?;
        let raw = head_logits(&model)?;
        std::mem::swap(&mut model.compressed_head, &mut compressed);
        let fast = head_logits(&model)?;
        std::mem::swap(&mut model.compressed_head, &mut compressed);
        assert!(raw == fast, "compressed head differs at token {token}");
        last = fast;
    }
    model.compressed_head = compressed;
    model.release_decode_caches();
    assert!(model.compressed_head.is_none());
    assert!(
        head_logits(&model)? == last,
        "raw fallback differs after release"
    );
    Ok(())
}

#[test]
#[ignore = "requires the 30B checkpoint and exclusive GPU access"]
fn decode_caches_preserve_hidden_states_and_logits() -> Result<()> {
    let root = Path::new("../Muse-Glimmer-1.5-30B-NVFP4");
    let mut model = Model::load(root, 256, 1)?;
    let tokens =
        Prompt::load(root)?.encode("fn main() { println!(\"two plus two = {}\", 2 + 2); }")?;
    let replay = |model: &mut Model| -> Result<Vec<Vec<u8>>> {
        model.position = 0;
        let mut states = Vec::new();
        for &token in &tokens {
            model.step(token, None, false)?;
            states.push(model.a.x.read(model.config.hidden_size * 2)?);
        }
        states.push(head_logits(model)?);
        Ok(states)
    };
    let reference = replay(&mut model)?;
    model.cache_decode_weights()?;
    assert!(
        model
            .layers
            .iter()
            .all(|l| matches!(l.tiled_down, Some(TiledDown::Radix15(_)))
                && l.gate_up_nibble.is_some()
                && l.gate_up_radix.is_some())
    );
    assert!(model.compressed_head.is_some());
    assert!(
        replay(&mut model)? == reference,
        "decode cache changed output bits"
    );
    model.release_decode_caches();
    assert!(model.layers.iter().all(|l| l.tiled_down.is_none()
        && l.gate_up_nibble.is_none()
        && l.gate_up_radix.is_none()));
    assert!(
        replay(&mut model)? == reference,
        "media fallback changed output bits"
    );
    Ok(())
}
