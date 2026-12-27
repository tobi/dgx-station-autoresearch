//! Exact, position-sensitive identity for image placeholders. Image tensors stay out of
//! model token IDs, the block table and the asynchronous snapshot queue.

use std::collections::VecDeque;

use ds_frontend::PreparedImage;

/// A new ID is minted only after an exact comparison misses. It names the whole
/// ordered image history through this start, not just the most recent picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    start: usize,
    id: u64,
}

/// Keep at most 64 prepared inputs (~660 MiB at maximum grid size). Slots are
/// independent of snapshot/block lifetime: eviction can only turn hits into misses
/// because serials are never recycled. Zero denotes an empty image history.
const MAX_IDENTITIES: usize = 64;

#[derive(Default)]
pub(crate) struct ImageInterner {
    serial: u64,
    entries: VecDeque<(u64, PreparedImage, ImageSpan)>,
}

impl ImageInterner {
    pub(crate) fn identify(&mut self, images: &[PreparedImage]) -> anyhow::Result<Vec<ImageSpan>> {
        let mut parent = 0;
        let mut spans = Vec::with_capacity(images.len());
        let mut end = 0;
        for image in images {
            anyhow::ensure!(image.start >= end, "unordered or overlapping image spans");
            end = image.start.saturating_add(image.num_tokens());
            let hit = self
                .entries
                .iter()
                .position(|(prev, saved, _)| *prev == parent && saved == image);
            let entry = if let Some(entry) = hit.and_then(|idx| self.entries.remove(idx)) {
                entry
            } else {
                self.serial = self
                    .serial
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("image identity space exhausted"))?;
                let span = ImageSpan {
                    start: image.start,
                    id: self.serial,
                };
                // Do not let an oversized replay evict its own leading identities.
                // Later spans still get fresh IDs and run through normal prefill.
                if spans.len() >= MAX_IDENTITIES {
                    parent = span.id;
                    spans.push(span);
                    continue;
                }
                if self.entries.len() == MAX_IDENTITIES {
                    self.entries.pop_front();
                }
                (parent, image.clone(), span)
            };
            parent = entry.2.id;
            spans.push(entry.2);
            self.entries.push_back(entry);
        }
        Ok(spans)
    }
}

/// Include a picture even when the snapshot ends partway through its span: a
/// single vision embedding can depend on every patch. Exclude future appends.
pub(crate) fn covered(images: &[ImageSpan], end: usize) -> &[ImageSpan] {
    &images[..images.partition_point(|span| span.start < end)]
}

pub(crate) fn history(images: &[ImageSpan], end: usize) -> u64 {
    covered(images, end).last().map_or(0, |span| span.id)
}

/// First position where two image histories disagree, or `usize::MAX` for a tie.
pub(crate) fn divergence(a: &[ImageSpan], b: &[ImageSpan]) -> usize {
    for (x, y) in a.iter().zip(b) {
        if x != y {
            return x.start.min(y.start);
        }
    }
    a.get(b.len())
        .or_else(|| b.get(a.len()))
        .map_or(usize::MAX, |s| s.start)
}

#[cfg(test)]
pub(crate) fn sample(start: usize, pixel: u16) -> PreparedImage {
    PreparedImage {
        start,
        patches_bf16: vec![pixel].into(),
        n_vit_h: 1,
        n_vit_w: 1,
        n_llm_h: 1,
        n_llm_w: 1,
        types: vec![0, 1, 2, 3],
        img_idxs: vec![-1, 0, -1, -1],
    }
}

#[cfg(test)]
mod tests {
    use super::{ImageInterner, MAX_IDENTITIES, covered, divergence, history, sample};

    #[test]
    fn partial_image_snapshot_uses_whole_input_but_not_future_images() {
        let mut ids = ImageInterner::default();
        let a = ids
            .identify(&[sample(128, 1), sample(201, 2)])
            .expect("valid spans");
        let b = ids
            .identify(&[sample(128, 1), sample(201, 3)])
            .expect("valid spans");
        let c = ids
            .identify(&[sample(128, 4), sample(201, 2)])
            .expect("valid spans");
        assert_eq!(divergence(&a, &b), 201, "second image changed");
        assert_eq!(divergence(&a, &c), 128, "first image changed");
        assert_eq!(history(&a, 201), history(&b, 201), "append boundary");
        assert_ne!(history(&a, 202), history(&b, 202), "partial image");
        assert_ne!(history(&a, 205), history(&c, 205), "history cannot rejoin");
        assert_eq!(
            covered(&a, 129),
            ids.identify(&[sample(128, 1)]).expect("valid spans"),
            "repeat"
        );
        assert_eq!(divergence(&a, covered(&a, 129)), 201, "append");
        assert_eq!(divergence(&a, &[]), 128, "text-only peer");
    }

    #[test]
    fn oversized_replay_preserves_leading_images() {
        let mut ids = ImageInterner::default();
        let images: Vec<_> = (0..=MAX_IDENTITIES).map(|i| sample(i * 4, 1)).collect();
        let a = ids.identify(&images).expect("valid spans");
        let b = ids.identify(&images).expect("valid spans");
        assert_eq!(divergence(&a, &b), MAX_IDENTITIES * 4, "bounded prefix");
    }

    #[test]
    fn evicted_serial_cannot_alias_live_snapshot() {
        let mut ids = ImageInterner::default();
        let old = ids.identify(&[sample(0, 0)]).expect("valid spans");
        for i in 1..=MAX_IDENTITIES {
            ids.identify(&[sample(i, 0)]).expect("valid spans");
        }
        assert_eq!(ids.entries.len(), MAX_IDENTITIES, "bounded retention");
        assert_ne!(
            ids.identify(&[sample(0, 0)]).expect("valid spans"),
            old,
            "no serial reuse"
        );
    }
}
