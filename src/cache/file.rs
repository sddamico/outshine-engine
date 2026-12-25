//! The host cache in a file, from one run of the server to the next.
//!
//! The pages come first, as they are in memory, then an index in JSON, and last
//! the length and the checksum of the index. A file that was cut short or that
//! something else wrote has no valid end.

use super::{Conversation, PAGE};
use crate::messages::GeneratedCalls;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    os::unix::fs::{FileExt, OpenOptionsExt},
    path::{Path, PathBuf},
    sync::Mutex,
    thread,
    time::UNIX_EPOCH,
};

/// Raise it when keys and values of the same layout get another meaning.
const FORMAT: u32 = 3;
/// Length and checksum of the index.
const END: usize = 12;

pub struct CacheFile {
    path: PathBuf,
    /// All that the keys and values depend on besides the tokens.
    key: String,
    /// The clock of the host cache whose conversations it holds, if any.
    pub(super) clock: Option<u64>,
}

#[derive(Serialize, Deserialize)]
struct Index {
    key: String,
    checksums: Vec<u32>,
    conversations: Vec<Conversation<usize>>,
    calls: GeneratedCalls,
}

/// The index of a file, whose pages are still to be read.
pub(super) struct Stored {
    file: File,
    pub checksums: Vec<u32>,
    pub conversations: Vec<Conversation<usize>>,
    pub calls: GeneratedCalls,
}

impl CacheFile {
    /// `checkpoints` are the directories that the model and its drafter come from,
    /// and `layout` the slots and widths of the rings.
    pub(super) fn new(
        path: &Path,
        checkpoints: &[&Path],
        layout: &[(usize, usize)],
    ) -> Result<Self> {
        let mut files = Vec::new();
        for entry in checkpoints.iter().map(fs::read_dir) {
            for entry in entry? {
                let entry = entry?;
                let data = fs::metadata(entry.path())?;
                if data.is_file() {
                    let changed = data.modified()?.duration_since(UNIX_EPOCH)?.as_nanos();
                    let name = entry.file_name().to_string_lossy().into_owned();
                    files.push((name, data.len(), changed.to_string()));
                }
            }
        }
        files.sort();
        Ok(Self {
            path: path.to_owned(),
            key: json!([FORMAT, PAGE, layout, files]).to_string(),
            clock: None,
        })
    }
    pub(super) fn write<'a>(
        &self,
        pages: impl Iterator<Item = &'a [u8]>,
        conversations: Vec<Conversation<usize>>,
        calls: GeneratedCalls,
    ) -> Result<()> {
        let mut partial = self.path.clone().into_os_string();
        partial.push(".partial");
        let partial = PathBuf::from(partial);
        // Left by a run that was killed. Its mode would stay.
        let _ = fs::remove_file(&partial);
        let mut options = OpenOptions::new();
        let mut file = options
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&partial)?;
        let written = (|| -> Result<()> {
            let mut checksums = Vec::new();
            for page in pages {
                file.write_all(page)?;
                checksums.push(crc32fast::hash(page));
            }
            let index = serde_json::to_vec(&Index {
                key: self.key.clone(),
                checksums,
                conversations,
                calls,
            })?;
            file.write_all(&index)?;
            file.write_all(&(index.len() as u64).to_le_bytes())?;
            file.write_all(&crc32fast::hash(&index).to_le_bytes())?;
            file.sync_all()?;
            Ok(fs::rename(&partial, &self.path)?)
        })();
        if written.is_err() {
            let _ = fs::remove_file(&partial);
        }
        written
    }
    pub(super) fn open(&self) -> Result<Stored> {
        let file = File::open(&self.path)?;
        let size = file.metadata()?.len();
        let end = size
            .checked_sub(END as u64)
            .context("the file is cut short")?;
        let mut bytes = [0; END];
        file.read_exact_at(&mut bytes, end)?;
        let (length, checksum) = bytes.split_at(8);
        let length = u64::from_le_bytes(length.try_into()?);
        let start = end
            .checked_sub(length)
            .filter(|start| start.is_multiple_of(PAGE as u64))
            .context("the file has no index")?;
        let mut index = vec![0; usize::try_from(length)?];
        file.read_exact_at(&mut index, start)?;
        ensure!(
            crc32fast::hash(&index).to_le_bytes() == checksum,
            "the index is damaged"
        );
        let index: Index = serde_json::from_slice(&index)?;
        ensure!(
            index.key == self.key,
            "the file belongs to another model or setup"
        );
        ensure!(
            start == (index.checksums.len() * PAGE) as u64,
            "pages are missing"
        );
        Ok(Stored {
            file,
            checksums: index.checksums,
            conversations: index.conversations,
            calls: index.calls,
        })
    }
}
impl Stored {
    /// Fills `pages` on several threads, as one takes 6.5 s for 8 GiB and four 2.4.
    pub fn read<'a>(&self, pages: impl Iterator<Item = &'a mut [u8]>) -> Result<()> {
        #[expect(
            clippy::needless_collect,
            reason = "threads share the list, and `pages` can't be sent to them"
        )]
        let pages: Vec<_> = pages.zip(&self.checksums).enumerate().collect();
        let pages = Mutex::new(pages.into_iter());
        let next = || pages.lock().ok()?.next();
        let read = || -> Result<()> {
            while let Some((page, (bytes, checksum))) = next() {
                self.file.read_exact_at(bytes, (page * PAGE) as u64)?;
                ensure!(
                    crc32fast::hash(bytes) == *checksum,
                    "page {page} is damaged"
                );
            }
            Ok(())
        };
        thread::scope(|scope| {
            let readers = [(); 4].map(|()| scope.spawn(read));
            readers.into_iter().try_for_each(|reader| {
                let read = reader.join();
                read.unwrap_or_else(|_| bail!("a reader panicked"))
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn only_an_intact_file_of_the_same_setup_opens() -> Result<()> {
        let root = std::env::temp_dir().join(format!("glimmer-cache-file-{}", std::process::id()));
        let checkpoint = root.join("checkpoint");
        fs::create_dir_all(&checkpoint)?;
        fs::write(checkpoint.join("model.safetensors"), "weights")?;
        let path = root.join("cache");
        let setup = |slots| CacheFile::new(&path, &[&checkpoint], &[(slots, 2)]);

        let pages = [vec![1; PAGE], vec![2; PAGE]];
        let conversation: Conversation<usize> = serde_json::from_value(json!({
            "transcript":{"text":"abc","ids":[7, 8, 9],"cuts":[{"byte":3,"token":3}],"media":[[1, u64::MAX]]},
            "global":[1],"coded":3,"rings":[0],"first":1,"draft_first":2,"shared":true,"used":5
        }))?;
        let expected = serde_json::to_value(&conversation)?;
        let mut calls = GeneratedCalls::default();
        calls.remember(&[json!({"type":"tool_use","id":"a","input":{"z":1.0,"b":2}})]);
        let file = setup(16)?;
        let slices = pages.iter().map(Vec::as_slice);
        file.write(slices, vec![conversation], calls.clone())?;
        assert_eq!(fs::metadata(&path)?.permissions().mode() & 0o777, 0o600);

        let mut read = vec![vec![0; PAGE]; 2];
        let stored = setup(16)?.open()?;
        assert_eq!(
            serde_json::to_value(&stored.conversations)?,
            json!([expected])
        );
        assert_eq!(
            serde_json::to_string(&stored.calls)?,
            serde_json::to_string(&calls)?
        );
        stored.read(read.iter_mut().map(Vec::as_mut_slice))?;
        assert_eq!(read, pages);

        assert!(setup(32)?.open().is_err(), "another layout");
        fs::write(checkpoint.join("model.safetensors"), "others!")?;
        assert!(setup(16)?.open().is_err(), "another checkpoint");

        let intact = fs::read(&path)?;
        for length in [
            0,
            END - 1,
            PAGE,
            2 * PAGE,
            intact.len() - END,
            intact.len() - 1,
        ] {
            fs::write(&path, &intact[..length])?;
            assert!(file.open().is_err(), "cut to {length} bytes");
        }
        fs::write(&path, &intact[PAGE..])?;
        assert!(file.open().is_err(), "a page is missing");
        for at in [
            2 * PAGE,
            intact.len() - END - 1,
            intact.len() - END,
            intact.len() - 1,
        ] {
            let mut damaged = intact.clone();
            damaged[at] ^= 1;
            fs::write(&path, &damaged)?;
            assert!(file.open().is_err(), "byte {at} differs");
        }
        let mut damaged = intact;
        damaged[2 * PAGE - 1] ^= 1;
        fs::write(&path, &damaged)?;
        let damaged = file.open()?.read(read.iter_mut().map(Vec::as_mut_slice));
        assert!(damaged.is_err(), "a damaged page");
        Ok(fs::remove_dir_all(root)?)
    }
}
