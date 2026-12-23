use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

#[derive(Clone, Deserialize, Debug)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}
struct Shard {
    file: File,
    base: u64,
    size: u64,
    tensors: BTreeMap<String, TensorInfo>,
}
pub struct Checkpoint {
    shards: BTreeMap<String, Shard>,
    index: BTreeMap<String, String>,
}
/// The tensors that the header of a shard lists, all within the `size` bytes that follow it.
pub fn tensors(header: &[u8], size: u64) -> Result<BTreeMap<String, TensorInfo>> {
    let mut header: serde_json::Value = serde_json::from_slice(header)?;
    header
        .as_object_mut()
        .context("invalid header")?
        .remove("__metadata__");
    let tensors: BTreeMap<String, TensorInfo> = serde_json::from_value(header)?;
    for (key, t) in &tensors {
        let width = match t.dtype.as_str() {
            "F32" => 4u64,
            "BF16" | "F16" => 2,
            "U8" | "F8_E4M3" | "F8_E8M0" => 1,
            x => bail!("unsupported dtype {x} in {key}"),
        };
        let bytes = t
            .shape
            .iter()
            .try_fold(width, |n, &d| n.checked_mul(d as u64))
            .context("tensor size overflow")?;
        let [start, end] = t.data_offsets;
        ensure!(
            end >= start && end <= size && end - start == bytes,
            "invalid tensor bounds {key}"
        );
    }
    Ok(tensors)
}
impl Checkpoint {
    pub fn open(root: &Path) -> Result<Self> {
        let index: serde_json::Value =
            serde_json::from_reader(File::open(root.join("model.safetensors.index.json"))?)?;
        let index: BTreeMap<String, String> = serde_json::from_value(index["weight_map"].clone())?;
        let mut shards = BTreeMap::new();
        for name in index.values() {
            ensure!(
                Path::new(name).components().count() == 1,
                "invalid shard path"
            );
            if shards.contains_key(name) {
                continue;
            }
            let mut file =
                File::open(root.join(name)).with_context(|| format!("opening shard {name}"))?;
            let size = file.metadata()?.len();
            let mut prefix = [0; 8];
            file.read_exact(&mut prefix)?;
            let len = u64::from_le_bytes(prefix);
            ensure!(
                len <= 100_000_000 && len + 8 <= size,
                "invalid safetensors header length"
            );
            let mut data = vec![0; usize::try_from(len)?];
            file.read_exact(&mut data)?;
            let tensors = tensors(&data, size - len - 8)?;
            shards.insert(
                name.clone(),
                Shard {
                    file,
                    base: 8 + len,
                    size,
                    tensors,
                },
            );
        }
        Ok(Self { shards, index })
    }
    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }
    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        let shard = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        self.shards[shard]
            .tensors
            .get(name)
            .context("missing tensor in shard")
    }
    pub fn read(&mut self, name: &str) -> Result<Vec<u8>> {
        let shard = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let shard = self.shards.get_mut(shard).context("missing shard")?;
        let t = shard.tensors.get(name).context("missing tensor in shard")?;
        let [start, end] = t.data_offsets;
        ensure!(shard.base + end <= shard.size, "truncated tensor");
        let mut data = vec![0; usize::try_from(end - start)?];
        shard.file.seek(SeekFrom::Start(shard.base + start))?;
        shard.file.read_exact(&mut data)?;
        Ok(data)
    }
    pub fn scalar(&mut self, name: &str) -> Result<f32> {
        ensure!(self.info(name)?.dtype == "F32", "expected float scalar");
        let data = self.read(name)?;
        let data = data.as_slice().try_into();
        let x = f32::from_le_bytes(data.with_context(|| format!("expected scalar {name}"))?);
        ensure!(x.is_finite() && x > 0., "invalid quantization scale {name}");
        Ok(x)
    }
    pub fn tensor_count(&self) -> usize {
        self.index.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::{collection::vec, prelude::*, sample::select};
    use serde_json::json;

    proptest! {
        #[test]
        fn a_tensor_has_as_many_bytes_as_its_shape_says(
            dtype in select(&[("F32", 4), ("BF16", 2), ("U8", 1)][..]),
            shape in vec(prop_oneof![0..5u64, Just(1 << 62)], 0..3),
            start in 0..10u64,
            length in 0..200u64,
            size in 0..200u64,
        ) {
            let (dtype, width) = dtype;
            let end = start + length;
            let header = json!({"w":{"dtype":dtype,"shape":shape,"data_offsets":[start,end]}});
            let bytes: u128 = shape.iter().map(|&d| u128::from(d)).product::<u128>() * width;
            let fits = end <= size && bytes == length.into();
            let read = tensors(header.to_string().as_bytes(), size);
            // Some products overflow before a zero.
            prop_assert!(read.is_err() || fits, "{header} in {size} bytes");
            prop_assert!(read.is_ok() || !fits || shape.contains(&(1 << 62)), "{header}");
        }
    }
}
