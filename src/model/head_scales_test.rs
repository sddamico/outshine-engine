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
