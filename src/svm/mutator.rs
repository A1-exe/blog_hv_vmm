//! Input mutation.

use super::{
    corpus::{Comparisons, Corpus},
    fuzzer::MAX_MUTATION_LEN,
};

/// Fast, deterministic `no_std` 64-bit PRNG (xorshift64*).
#[derive(Debug, Clone, Copy)]
pub struct XorShift64Star {
    state: u64,
}

impl XorShift64Star {
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_usize(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }
}

/// Interesting boundary byte values used during mutation.
const INTERESTING_U8: [u8; 9] = [0x00, 0x01, 0x7F, 0x80, 0xFF, b'A', b'B', b'/', b'%'];
/// Interesting 16-bit boundary values.
const INTERESTING_U16: [u16; 6] = [0x0000, 0x0001, 0x00FF, 0x7FFF, 0x8000, 0xFFFF];
/// Interesting 32-bit boundary values.
const INTERESTING_U32: [u32; 6] = [
    0x0000_0000,
    0x0000_0001,
    0x7FFF_FFFF,
    0x8000_0000,
    0xFFFF_FFFF,
    0x4141_4141,
];

/// Changes inputs of the shared corpus at random places.
pub struct FuzzMutator {
    rng: XorShift64Star,
    max_len: usize,
    /// Next corpus entry to run as it is, and the distance to the one after that. The
    /// workers divide the user's inputs among themselves this way.
    next_seed: usize,
    seed_step: usize,
    pub current: [u8; MAX_MUTATION_LEN],
    pub current_len: usize,
    /// Whether `current` is an entry of the corpus without any change.
    pub unchanged: bool,
    /// What the target compared in its run with `current`, if it tells.
    pub comparisons: Option<Comparisons>,
}

impl FuzzMutator {
    /// `next_seed` and `seed_step` pick the corpus entries to run unchanged first.
    pub const fn new(rng_seed: u64, max_len: usize, next_seed: usize, seed_step: usize) -> Self {
        Self {
            rng: XorShift64Star::new(rng_seed),
            max_len: if max_len < MAX_MUTATION_LEN { max_len } else { MAX_MUTATION_LEN },
            next_seed,
            seed_step,
            current: [0; MAX_MUTATION_LEN],
            current_len: 0,
            unchanged: false,
            comparisons: None,
        }
    }

    /// Divide the seeds among `workers` workers, of which this is number `worker`.
    pub fn share_seeds(&mut self, worker: usize, workers: usize) {
        (self.next_seed, self.seed_step) = (worker, workers);
    }

    /// Longest input that the snapshot takes.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Make the next input from the corpus, in `current`. `seeds` entries of the corpus
    /// come from the user. `tokens` are byte strings that the format uses.
    pub fn mutate_next(&mut self, corpus: &Corpus, seeds: usize, tokens: &[&[u8]]) -> &[u8] {
        if self.max_len == 0 {
            self.current_len = 0;
            return &[];
        }
        if self.next_seed < seeds {
            let seed = self.next_seed;
            self.next_seed += self.seed_step.max(1);
            if self.load(corpus, seed) {
                self.unchanged = true;
                return &self.current[..self.current_len];
            }
        }
        self.unchanged = false;
        if self.rng.next_u64() & 3 == 0 && self.satisfy_comparison() {
            return &self.current[..self.current_len];
        }
        let entry = self.pick(corpus);
        if !self.load(corpus, entry) {
            self.current_len = 1 + self.rng.next_usize(self.max_len);
            self.fill(0, self.current_len);
        }
        for _ in 0..1 + self.rng.next_usize(4) {
            self.mutate_once(corpus, tokens);
        }
        &self.current[..self.current_len]
    }

    /// Choose an entry. Half of the time it is a recent one, which reached the newest code.
    fn pick(&mut self, corpus: &Corpus) -> usize {
        const RECENT: usize = 8;
        let len = corpus.len();
        if len > RECENT && self.rng.next_u64() & 1 == 0 {
            len - 1 - self.rng.next_usize(RECENT)
        } else {
            self.rng.next_usize(len)
        }
    }

    /// Change the last input so that one of the target's comparisons would succeed: look for
    /// one side of it in the input, and put the other side there. This passes most checks of
    /// magic values, lengths, and types at once. Returns `false` if the input holds neither.
    fn satisfy_comparison(&mut self) -> bool {
        let Some(comparisons) = &self.comparisons else {
            return false;
        };
        let start = self.rng.next_usize(comparisons.len());
        let (before, after) = comparisons.split_at(start);
        let Some(&[a, b]) = after.iter().chain(before).find(|[a, b]| a != b) else {
            return false;
        };
        let width = match a | b {
            0..=0xFF => 1,
            0x100..=0xFFFF => 2,
            0x1_0000..=0xFFFF_FFFF => 4,
            _ => 8,
        };
        let choice = self.rng.next_u64();
        let (from, to) = if choice & 1 == 0 { (a, b) } else { (b, a) };
        // A check for "less than" or "more than" needs a neighbour of the other side.
        let to = match choice >> 1 & 7 {
            0 => to.wrapping_add(1),
            1 => to.wrapping_sub(1),
            _ => to,
        };
        let (from, to) = match choice >> 4 & 3 {
            0 => (from << (64 - 8 * width), to << (64 - 8 * width)),
            _ => (from.swap_bytes(), to.swap_bytes()),
        };
        // Both now start with the byte that comes first in the input.
        let (from, to) = (from.to_be_bytes(), to.to_be_bytes());
        let input = &mut self.current[..self.current_len];
        if input.len() < width {
            return false;
        }
        let places = input.len() - width + 1;
        let start = self.rng.next_usize(places);
        let found = (start..places).chain(0..start).find(|&at| input[at..at + width] == from[..width]);
        if let Some(at) = found {
            input[at..at + width].copy_from_slice(&to[..width]);
        }
        found.is_some()
    }

    fn load(&mut self, corpus: &Corpus, entry: usize) -> bool {
        let Some(saved) = corpus.get(entry) else {
            return false;
        };
        self.current_len = saved.copy_to(&mut self.current[..self.max_len]);
        true
    }

    fn fill(&mut self, from: usize, to: usize) {
        for b in &mut self.current[from..to] {
            *b = self.rng.next_u64() as u8;
        }
    }

    /// Choose a length for a block: short ones often, and at most `limit`.
    fn block_len(&mut self, limit: usize) -> usize {
        let bound = if self.rng.next_u64() & 3 == 0 { limit } else { limit.min(16) };
        1 + self.rng.next_usize(bound)
    }

    /// Open a gap of `count` bytes at `at`. Bytes behind the longest length fall off.
    fn open_gap(&mut self, at: usize, count: usize) {
        let new_len = (self.current_len + count).min(self.max_len);
        if at + count < new_len {
            self.current.copy_within(at..new_len - count, at + count);
        }
        self.current_len = new_len;
    }

    fn mutate_once(&mut self, corpus: &Corpus, tokens: &[&[u8]]) {
        let len = self.current_len;
        let pos = self.rng.next_usize(len);
        // Small changes get the larger share, because they keep the rest of the input valid.
        match self.rng.next_usize(if tokens.is_empty() { 12 } else { 15 }) {
            // Single-bit flip
            0..=2 => self.current[pos] ^= 1 << self.rng.next_usize(8),
            // Random byte
            3 => self.current[pos] = self.rng.next_u64() as u8,
            // Small step up or down
            4 => {
                let delta = 1 + self.rng.next_usize(16) as u8;
                let delta = if self.rng.next_u64() & 1 == 0 { delta } else { delta.wrapping_neg() };
                self.current[pos] = self.current[pos].wrapping_add(delta);
            }
            // Boundary values
            5 => self.current[pos] = INTERESTING_U8[self.rng.next_usize(INTERESTING_U8.len())],
            6 if len >= 2 => {
                let value = INTERESTING_U16[self.rng.next_usize(INTERESTING_U16.len())];
                let pos = self.rng.next_usize(len - 1);
                self.current[pos..pos + 2].copy_from_slice(&value.to_le_bytes());
            }
            7 if len >= 4 => {
                let value = INTERESTING_U32[self.rng.next_usize(INTERESTING_U32.len())];
                let pos = self.rng.next_usize(len - 3);
                self.current[pos..pos + 4].copy_from_slice(&value.to_le_bytes());
            }
            // Remove a block
            8 if len >= 2 => {
                let count = self.block_len(len - pos).min(len - 1);
                self.current.copy_within(pos + count..len, pos);
                self.current_len = len - count;
            }
            // Repeat a block
            9 if len < self.max_len => {
                let count = self.block_len(len - pos).min(self.max_len - len);
                self.open_gap(pos, count);
                self.current.copy_within(pos + count..pos + 2 * count, pos);
            }
            // Continue with the rest of another input
            10 if corpus.len() > 1 => {
                let other = self.pick(corpus);
                if let Some(saved) = corpus.get(other) {
                    self.current_len =
                        (pos + saved.copy_range_to(pos, &mut self.current[pos..self.max_len])).max(1);
                }
            }
            // Put a word of the format over the input, or between its bytes
            12.. => {
                let token = tokens[self.rng.next_usize(tokens.len())];
                // A token may also extend the input.
                let at = self.rng.next_usize((len + 1).min(self.max_len));
                let count = token.len().min(self.max_len - at);
                if self.rng.next_u64() & 1 == 0 {
                    self.open_gap(at, count);
                }
                self.current[at..at + count].copy_from_slice(&token[..count]);
                self.current_len = self.current_len.max(at + count);
            }
            // Any other length, with random bytes at the end
            _ => {
                let new_len = 1 + self.rng.next_usize(self.max_len);
                if new_len > len {
                    self.fill(len, new_len);
                }
                self.current_len = new_len;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use std::{boxed::Box, vec::Vec};

    use super::*;

    fn corpus(inputs: &[&[u8]]) -> Box<Corpus> {
        // SAFETY: every field is an atomic integer, so zeroed memory is valid.
        let corpus = unsafe { Box::<Corpus>::new_zeroed().assume_init() };
        assert!(inputs.iter().all(|input| corpus.add(input)));
        corpus
    }

    #[test]
    fn workers_first_run_every_seed_unchanged() {
        let corpus = corpus(&[b"a", b"bb", b"ccc", b"dddd", b"eeeee"]);
        let mut seen = Vec::new();
        for worker in 0..2 {
            let mut mutator = FuzzMutator::new(7, 4, worker, 2);
            for _ in 0..3 - worker {
                seen.push(mutator.mutate_next(&corpus, 5, &[]).to_vec());
            }
        }
        seen.sort();
        assert_eq!(seen, [&b"a"[..], b"bb", b"ccc", b"dddd", b"eeee"], "the limit is 4 bytes");
    }

    #[test]
    fn inputs_differ_and_keep_to_the_limit() {
        let tokens: [&[u8]; 2] = [b"TOKEN", b"a token that is longer than any input"];
        for (inputs, max_len) in [(&[][..], 1), (&[][..], 24), (&[&b"seed-input"[..], b"x"][..], 24)] {
            let corpus = corpus(inputs);
            let mut mutator = FuzzMutator::new(42, max_len, 0, 1);
            let (mut differ, mut with_token) = (false, false);
            let mut last = Vec::new();
            for _ in 0..50_000 {
                let input = mutator.mutate_next(&corpus, inputs.len(), &tokens);
                assert!((1..=max_len).contains(&input.len()));
                differ |= input != last;
                with_token |= input.windows(5).any(|w| w == b"TOKEN");
                last = input.to_vec();
            }
            assert!(differ);
            assert_eq!(with_token, max_len > 5);
        }
    }

    #[test]
    fn comparisons_lead_to_magic_values() {
        let mut mutator = FuzzMutator::new(3, 8, 0, 1);
        let mut comparisons = [[0; 2]; 256];
        // The target read "cdef" at offset 2 and wanted "MAGI", in either byte order.
        comparisons[77] = [u32::from_le_bytes(*b"MAGI").into(), u32::from_le_bytes(*b"cdef").into()];
        comparisons[99] = [u32::from_be_bytes(*b"MAGI").into(), u32::from_be_bytes(*b"cdef").into()];
        mutator.comparisons = Some(comparisons);
        let mut found = 0;
        for _ in 0..1000 {
            mutator.current[..8].copy_from_slice(b"abcdefgh");
            mutator.current_len = 8;
            if mutator.satisfy_comparison() {
                found += u32::from(&mutator.current[..8] == b"abMAGIgh");
                assert_eq!((&mutator.current[..2], &mutator.current[6..8]), (&b"ab"[..], &b"gh"[..]));
            }
        }
        assert!(found > 200, "only {found}");
        mutator.current_len = 3;
        assert!((0..100).all(|_| !mutator.satisfy_comparison()), "the input is too short");
        mutator.comparisons = Some([[0; 2]; 256]);
        assert!(!mutator.satisfy_comparison());
    }

    #[test]
    fn a_snapshot_without_input_gets_none() {
        let mut mutator = FuzzMutator::new(1, 0, 0, 1);
        assert!(mutator.mutate_next(&corpus(&[b"x"]), 1, &[]).is_empty());
    }

    #[test]
    fn gaps_keep_the_bytes_around_them() {
        let mut mutator = FuzzMutator::new(1, 8, 0, 1);
        mutator.current[..6].copy_from_slice(b"abcdef");
        mutator.current_len = 6;
        mutator.open_gap(2, 4);
        assert_eq!((mutator.current_len, &mutator.current[6..8]), (8, &b"cd"[..]));
        mutator.open_gap(7, 100);
        assert_eq!(mutator.current_len, 8);
    }
}
