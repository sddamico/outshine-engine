use super::*;

#[test]
#[ignore = "requires the 30B checkpoint and exclusive GPU access"]
fn partial_rejection_restores_evicted_keys_and_values() -> Result<()> {
    let root = Path::new("../Muse-Glimmer-1.5-30B-NVFP4");
    let mut model = Model::load(root, 4096, 1024)?;
    model.enable_dflash()?;
    let window = model.config.sliding_window;
    let start = window + 3;
    let prompt: Vec<_> = (0..start).map(|i| (i % 101 + 10) as u32).collect();
    model.prefill(&prompt, &vec![None; start], || false)?;
    let width = model.config.num_key_value_heads * model.config.head_dim * 2;
    let snapshot = |model: &Model| -> Result<Vec<_>> {
        model
            .layers
            .iter()
            .filter(|l| l.capacity == window)
            .flat_map(|l| [&l.kc, &l.vc])
            .map(|b| b.read(window * width))
            .collect()
    };
    let before = snapshot(&model)?;
    assert!(!before.is_empty());
    let block = [305u32; 16];
    let predictions = model.verify(&block)?;
    let written = snapshot(&model)?;
    model.rollback(3)?;
    assert_eq!(model.position, start + 3);
    for ((old, new), actual) in before.iter().zip(&written).zip(snapshot(&model)?) {
        let mut expected = old.clone();
        let kept = 3 * width..6 * width;
        expected[kept.clone()].copy_from_slice(&new[kept]);
        assert!(expected == actual, "cache differs after partial rejection");
    }
    let repeated = model.verify(&block[3..])?;
    model.rollback(0)?;
    assert_eq!(model.verify(&block[3..])?, repeated);
    assert_eq!(predictions.len(), block.len());
    Ok(())
}
