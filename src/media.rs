//! Images and videos on their way from a request to the embeddings in its prompt.
//!
//! Decoding takes no GPU and happens before a request reaches the engine. The engine
//! encodes one pair of frames at a time, layer by layer, so that replies go on in between.

use crate::{
    gpu::Gpu,
    messages::Source,
    video,
    vision::{self, Media, Pass, Patches, Vision},
};
use anyhow::{Context, Result};
use base64::Engine as _;
use std::{
    collections::HashMap,
    hash::{DefaultHasher, Hash, Hasher},
    iter,
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
};

pub struct MediaFeatures {
    pub media: Media,
    /// What stands for it in the prompt, with a placeholder for each embedding.
    pub replacement: String,
    pub embeddings: Vec<Vec<f32>>,
}

/// An image or a video that the encoder has yet to see, or not to its end.
pub struct Decoded {
    features: MediaFeatures,
    pairs: Box<dyn Iterator<Item = Result<Patches>> + Send>,
}
impl Decoded {
    /// Fails if it needs more than `max_tokens` embeddings.
    pub fn open(media: Media, bytes: &[u8], max_tokens: usize) -> Result<Self> {
        match media {
            Media::Image => Self::image(bytes),
            Media::Video => video::open(bytes, max_tokens),
        }
    }
    fn image(bytes: &[u8]) -> Result<Self> {
        let media = Media::Image;
        let image = vision::fit(&vision::decode(bytes)?, media)?;
        let tokens = media.tokens(image.height(), image.width());
        let replacement = format!(
            "<|image_start|>{}<|image_end|>",
            media.token().repeat(tokens)
        );
        // Patches take eight times the memory of the image, so they are made when needed.
        let pair = iter::once_with(move || Ok(Patches::of([&image; 2])));
        Ok(Self::new(media, replacement, pair))
    }
    pub fn new(
        media: Media,
        replacement: String,
        pairs: impl Iterator<Item = Result<Patches>> + Send + 'static,
    ) -> Self {
        let features = MediaFeatures {
            media,
            replacement,
            embeddings: Vec::new(),
        };
        Self {
            features,
            pairs: Box::new(pairs),
        }
    }
    /// Starts, continues or finishes the pass of a pair of frames. False if none is left.
    pub fn encode(
        &mut self,
        pass: &mut Option<Pass>,
        vision: &mut Vision,
        gpu: &Gpu,
    ) -> Result<bool> {
        if let Some(running) = pass {
            if !vision.run_layer(gpu, running)? {
                let embeddings = vision.finish(gpu, running)?;
                self.features.embeddings.extend(embeddings);
                *pass = None;
            }
        } else if let Some(patches) = self.pairs.next() {
            *pass = Some(vision.start(gpu, &patches?, self.features.media)?);
        } else {
            return Ok(false);
        }
        Ok(true)
    }
    /// What the pairs encoded so far gave.
    pub fn take_features(&mut self) -> MediaFeatures {
        MediaFeatures {
            media: self.features.media,
            replacement: std::mem::take(&mut self.features.replacement),
            embeddings: std::mem::take(&mut self.features.embeddings),
        }
    }
}

/// Encoded images and videos, each with the hash of its file.
pub type Features = Vec<(u64, Arc<MediaFeatures>)>;

enum Attachment {
    Encoded(Arc<MediaFeatures>),
    Decoded(Decoded),
}
/// The images and videos of a request, each with the hash of its file.
#[derive(Default)]
pub struct Attachments(Vec<(u64, Attachment)>);
impl Attachments {
    /// None while the encoder has not seen all of them.
    pub fn features(&self) -> Option<Features> {
        let features = self.0.iter().map(|(hash, attachment)| match attachment {
            Attachment::Encoded(features) => Some((*hash, Arc::clone(features))),
            Attachment::Decoded(_) => None,
        });
        features.collect()
    }
    /// Encodes the next piece of what `library` does not have by now. `pass` belongs to this
    /// request. False if nothing is left.
    pub fn encode(
        &mut self,
        pass: &mut Option<Pass>,
        library: &Library,
        vision: &mut Vision,
        gpu: &Gpu,
    ) -> Result<bool> {
        for (hash, attachment) in &mut self.0 {
            let Attachment::Decoded(decoded) = attachment else {
                continue;
            };
            let known = library.find(*hash).filter(|_| pass.is_none());
            let features = if let Some(features) = known {
                features
            } else if decoded.encode(pass, vision, gpu)? {
                return Ok(true);
            } else {
                let features = Arc::new(decoded.take_features());
                library.add(*hash, &features);
                features
            };
            *attachment = Attachment::Encoded(features);
        }
        Ok(false)
    }
}

/// Finds the features that a conversation still holds, as clients send every image again
/// with each turn.
#[derive(Clone, Default)]
pub struct Library(Arc<Mutex<HashMap<u64, Weak<MediaFeatures>>>>);
impl Library {
    fn shelves(&self) -> MutexGuard<'_, HashMap<u64, Weak<MediaFeatures>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
    fn find(&self, hash: u64) -> Option<Arc<MediaFeatures>> {
        self.shelves().get(&hash).and_then(Weak::upgrade)
    }
    fn add(&self, hash: u64, features: &Arc<MediaFeatures>) {
        let mut shelves = self.shelves();
        shelves.retain(|_, features| features.strong_count() > 0);
        shelves.insert(hash, Arc::downgrade(features));
    }
    /// Decodes what is not known yet. This can take a minute for a video.
    pub fn open(&self, media: &[(Media, Source)], max_tokens: usize) -> Result<Attachments> {
        let open = |(media, source): &(Media, Source)| {
            let mut hasher = DefaultHasher::new();
            (media, &source.data).hash(&mut hasher);
            let hash = hasher.finish();
            if let Some(features) = self.find(hash) {
                return Ok((hash, Attachment::Encoded(features)));
            }
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(&source.data)
                .context("invalid media base64")?;
            let decoded = Decoded::open(*media, &bytes, max_tokens)?;
            Ok((hash, Attachment::Decoded(decoded)))
        };
        media
            .iter()
            .map(open)
            .collect::<Result<_>>()
            .map(Attachments)
    }
}
