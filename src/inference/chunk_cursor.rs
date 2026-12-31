//! Formally specified chunk cursor (`PV-WAPR-003`).
//!
//! Mirrors the invariants proved in `AprenderLeanCore.Speech.ChunkCursor`:
//! 1. `chunk_never_exceeds_encoder_limit`: `span.end - span.start <= max_chunk_frames`
//! 2. `cursor_strictly_advances`: every returned chunk strictly increases `cursor`
//! 3. `cursor_never_overshoots`: `span.end <= total_frames` and `cursor <= total_frames`

/// A single bounded frame span emitted by [`ChunkCursor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkSpan {
    /// Inclusive start frame index (`< end`).
    pub start: usize,
    /// Exclusive end frame index (`<= total_frames`).
    pub end: usize,
    /// `true` when this chunk reaches the end of the input (`end == total_frames`).
    pub is_final: bool,
}

impl ChunkSpan {
    /// Number of frames covered by this span.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.end - self.start
    }

    /// Always `false` for spans emitted by [`ChunkCursor`].
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.start == self.end
    }
}

/// Monotonic, bounded sliding-window frame cursor over an audio stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkCursor {
    total_frames: usize,
    cursor: usize,
    max_chunk_frames: usize,
    overlap_frames: usize,
}

impl ChunkCursor {
    /// Construct a new cursor, failing closed on invalid chunk/overlap geometry.
    ///
    /// # Errors
    /// Returns an error if `max_chunk_frames == 0` or `overlap_frames >= max_chunk_frames`
    /// (which would yield a zero stride and violate strict progress).
    pub const fn new(
        total_frames: usize,
        max_chunk_frames: usize,
        overlap_frames: usize,
    ) -> Result<Self, &'static str> {
        if max_chunk_frames == 0 {
            return Err("max_chunk_frames must be >= 1");
        }
        if overlap_frames >= max_chunk_frames {
            return Err("overlap_frames must be strictly less than max_chunk_frames");
        }
        Ok(Self {
            total_frames,
            cursor: 0,
            max_chunk_frames,
            overlap_frames,
        })
    }

    /// Step stride (`max_chunk_frames - overlap_frames >= 1`).
    #[must_use]
    pub const fn stride(&self) -> usize {
        self.max_chunk_frames - self.overlap_frames
    }

    /// Current frame cursor (`<= total_frames`).
    #[must_use]
    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    /// Total number of frames in the underlying stream.
    #[must_use]
    pub const fn total_frames(&self) -> usize {
        self.total_frames
    }

    /// Remaining unconsumed frames (`total_frames - cursor`).
    #[must_use]
    pub const fn remaining_frames(&self) -> usize {
        self.total_frames - self.cursor
    }

    /// `true` once the cursor has reached `total_frames`.
    #[must_use]
    pub const fn is_done(&self) -> bool {
        self.cursor >= self.total_frames
    }

    /// Emit the next bounded [`ChunkSpan`] and strictly advance the cursor.
    pub fn next_chunk(&mut self) -> Option<ChunkSpan> {
        if self.cursor >= self.total_frames {
            return None;
        }
        let start = self.cursor;
        let end = start
            .saturating_add(self.max_chunk_frames)
            .min(self.total_frames);
        let is_final = end == self.total_frames;
        self.cursor = if is_final {
            self.total_frames
        } else {
            start.saturating_add(self.stride()).min(self.total_frames)
        };
        Some(ChunkSpan {
            start,
            end,
            is_final,
        })
    }
}

impl Iterator for ChunkCursor {
    type Item = ChunkSpan;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_chunk()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_zero_chunk_or_non_positive_stride() {
        assert!(ChunkCursor::new(100, 0, 0).is_err());
        assert!(ChunkCursor::new(100, 8, 8).is_err());
        assert!(ChunkCursor::new(100, 8, 12).is_err());
    }

    #[test]
    fn empty_stream_emits_no_chunks() {
        let mut cursor = ChunkCursor::new(0, 16, 4).expect("valid config");
        assert!(cursor.is_done());
        assert_eq!(cursor.remaining_frames(), 0);
        assert_eq!(cursor.next_chunk(), None);
    }

    #[test]
    fn exhaustive_invariants_match_pv_wapr_003() {
        for total in 0..=48 {
            for max_chunk in 1..=12 {
                for overlap in 0..max_chunk {
                    let mut c = ChunkCursor::new(total, max_chunk, overlap).expect("valid");
                    let mut prev_cursor = c.cursor();
                    let mut seen_final = false;
                    while let Some(span) = c.next_chunk() {
                        assert!(!span.is_empty());
                        // Invariant 1: chunk_never_exceeds_encoder_limit
                        assert!(span.len() <= max_chunk);
                        // Invariant 2: cursor_strictly_advances
                        assert!(c.cursor() > prev_cursor);
                        // Invariant 3: cursor_never_overshoots
                        assert!(span.end <= total);
                        assert!(c.cursor() <= total);
                        assert!(!seen_final, "no chunks may follow is_final");
                        seen_final = span.is_final;
                        prev_cursor = c.cursor();
                    }
                    assert!(c.is_done());
                    assert_eq!(c.cursor(), total);
                    assert_eq!(seen_final, total > 0);
                }
            }
        }
    }
}
