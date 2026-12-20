//! Inputs that all workers share, and the record of the code that they reached.
//!
//! The target counts its own basic blocks and comparisons in a map in guest memory. See
//! `tools/bloghv_coverage.h`. A worker compares that map with everything seen before after
//! each run, and keeps the input if it reached something new. No step takes a lock.

use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use super::fuzzer::SavedBytes;

/// Inputs that the workers remember. A run beyond that still counts as new coverage.
pub const MAX_CORPUS: usize = 1024;
/// Counters of basic blocks, then one byte per comparison, then a page of [`Comparisons`].
pub const COVERAGE_MAP_SIZE: usize = 2 * HALF + PAGE;
/// Both sides of the latest comparisons that failed. Unused slots hold zeros.
pub type Comparisons = [[u64; 2]; PAGE / 16];
/// Page of the map that holds them.
pub const COMPARISONS_PAGE: usize = 2 * HALF / PAGE;
const HALF: usize = 64 * 1024;
const PAGE: usize = 4096;
pub const COVERAGE_MAP_PAGES: usize = COVERAGE_MAP_SIZE / PAGE;

/// Inputs for further mutation. Entries only ever get added.
pub struct Corpus {
    claimed: AtomicUsize,
    entries: [SavedBytes; MAX_CORPUS],
}

impl Corpus {
    /// Add an input, unless it is empty or no room is left.
    pub fn add(&self, input: &[u8]) -> bool {
        // The check keeps the counter from running away once the corpus is full.
        if input.is_empty() || self.claimed.load(Ordering::Relaxed) >= MAX_CORPUS {
            return false;
        }
        let index = self.claimed.fetch_add(1, Ordering::Relaxed);
        let Some(entry) = self.entries.get(index) else {
            return false;
        };
        entry.store(input);
        true
    }

    pub fn len(&self) -> usize {
        self.claimed.load(Ordering::Relaxed).min(MAX_CORPUS)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return entry `index`, unless another core still writes it.
    pub fn get(&self, index: usize) -> Option<&SavedBytes> {
        self.entries.get(index).filter(|entry| !entry.is_empty())
    }
}

/// Class of a hit count, as one bit. A loop that runs once more often is no news, but one
/// that runs twice as often is.
fn count_class(count: u8) -> u8 {
    match count {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 4,
        4..=7 => 8,
        8..=15 => 16,
        16..=31 => 32,
        32..=127 => 64,
        128.. => 128,
    }
}

/// What the workers share. Zeroed memory is a valid, empty value, so it never has to pass
/// through a stack.
pub struct Feedback {
    pub corpus: Corpus,
    /// Blocks: the classes of hit counts seen so far. Comparisons: the most bits on which
    /// both sides agreed so far, plus one.
    seen: [AtomicU8; 2 * HALF],
    covered: AtomicUsize,
}

impl Feedback {
    /// Merge page `index` of a run's coverage map. Returns whether it holds anything new.
    pub fn merge(&self, index: usize, page: &[u8; PAGE]) -> bool {
        let start = index * PAGE;
        let Some(seen) = self.seen.get(start..start + PAGE) else {
            return false;
        };
        let mut new = false;
        for (word, seen) in page.chunks_exact(8).zip(seen.chunks_exact(8)) {
            if word == [0; 8] {
                continue;
            }
            for (&byte, seen) in word.iter().zip(seen).filter(|(byte, _)| **byte != 0) {
                // Most runs bring nothing new, so look before the costly atomic update.
                let known = seen.load(Ordering::Relaxed);
                let known = if start < HALF {
                    let class = count_class(byte);
                    if known & class != 0 {
                        continue;
                    }
                    let known = seen.fetch_or(class, Ordering::Relaxed);
                    if known & class != 0 {
                        continue; // another core was faster
                    }
                    known
                } else {
                    if known >= byte || seen.fetch_max(byte, Ordering::Relaxed) >= byte {
                        continue;
                    }
                    known
                };
                new = true;
                if known == 0 {
                    self.covered.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        new
    }

    /// Number of distinct blocks and comparisons reached.
    pub fn covered(&self) -> usize {
        self.covered.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::{boxed::Box, format};

    use super::*;

    fn feedback() -> Box<Feedback> {
        // SAFETY: every field is an atomic integer, so zeroed memory is valid.
        unsafe { Box::<Feedback>::new_zeroed().assume_init() }
    }

    #[test]
    fn corpus_keeps_inputs_until_it_is_full() {
        let all = feedback();
        let corpus = &all.corpus;
        assert!(corpus.is_empty() && corpus.get(0).is_none());
        assert!(!corpus.add(b""));
        assert!(corpus.add(b"one") && corpus.add(b"two"));
        assert_eq!(format!("{}", corpus.get(1).unwrap()), "(3 bytes): 74776f");
        assert!((2..MAX_CORPUS).all(|_| corpus.add(b"x")));
        assert!(!corpus.add(b"late"));
        assert_eq!(corpus.len(), MAX_CORPUS);
    }

    #[test]
    fn only_new_coverage_counts() {
        let all = feedback();
        let mut page = [0; PAGE];
        assert!(!all.merge(0, &page));
        page[9] = 1;
        assert!(all.merge(0, &page));
        assert!(!all.merge(0, &page));
        assert!(all.merge(1, &page), "the same place in another page is different code");
        // A loop that runs more often.
        page[9] = 5;
        assert!(all.merge(0, &page));
        page[9] = 7;
        assert!(!all.merge(0, &page));
        assert_eq!(all.covered(), 2);
        assert!(!all.merge(COVERAGE_MAP_PAGES, &page), "behind the end of the map");
    }

    #[test]
    fn closer_comparisons_count_as_new() {
        let all = feedback();
        let compares = COMPARISONS_PAGE - 1;
        let mut page = [0; PAGE];
        for (agreeing_bits, new) in [(12, true), (9, false), (12, false), (13, true), (33, true)] {
            page[PAGE - 1] = agreeing_bits;
            assert_eq!(all.merge(compares, &page), new, "{agreeing_bits}");
        }
        assert_eq!(all.covered(), 1);
    }
}
