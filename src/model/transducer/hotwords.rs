//! Prefix-trie hotword shallow fusion and exact-phrase pronunciation replacement
//! for Parakeet-TDT (`WAPR-TDT-001`, `#213`).

use std::collections::HashMap;

use crate::format::parakeet_safetensors::ParakeetVocab;

/// Conservative default logit boost for matched multi-token hotword continuations.
pub const DEFAULT_TDT_HOTWORD_BIAS: f32 = 2.0;

#[derive(Debug, Default, Clone)]
struct TrieNode {
    children: HashMap<u32, usize>,
}

/// Prefix-trie shallow-fusion booster for Parakeet-TDT token logits.
///
/// Boosts continuation tokens along active multi-token term prefixes at `1.0 * bias`
/// and conservative initial tokens (length >= 3 chars) at `0.5 * bias`, while leaving
/// blank tokens untouched and avoiding false-positive forcing on spoken look-alikes.
#[derive(Debug, Clone)]
pub struct TdtHotwordBooster {
    nodes: Vec<TrieNode>,
    root_boost_ids: Vec<u32>,
    bias: f32,
    blank_id: u32,
}

impl TdtHotwordBooster {
    fn insert_term(
        nodes: &mut Vec<TrieNode>,
        root_boost_ids: &mut Vec<u32>,
        vocab: &ParakeetVocab,
        ids: &[u32],
        blank_id: u32,
    ) {
        let Some(&first) = ids.first() else {
            return;
        };
        let long_enough = vocab
            .token(first)
            .is_some_and(|p| p.trim_start_matches('\u{2581}').len() >= 3);
        if first != blank_id && long_enough && !root_boost_ids.contains(&first) {
            root_boost_ids.push(first);
        }
        let mut cur = 0_usize;
        for &id in ids {
            if id == blank_id {
                break;
            }
            let next = if let Some(&child) = nodes[cur].children.get(&id) {
                child
            } else {
                let idx = nodes.len();
                nodes.push(TrieNode::default());
                nodes[cur].children.insert(id, idx);
                idx
            };
            cur = next;
        }
    }

    /// Build a prefix-trie booster from `terms` encoded against `vocab`.
    #[must_use]
    pub fn from_terms(vocab: &ParakeetVocab, terms: &[String], bias: f32, blank_id: u32) -> Self {
        let clamped = if bias.is_finite() {
            bias.clamp(0.0, 5.0)
        } else {
            0.0
        };
        let piece_map = build_piece_lookup(vocab);
        let mut nodes = vec![TrieNode::default()];
        let mut root_boost_ids = Vec::new();

        let (written_terms, _) = parse_hotword_entries(terms);
        for trimmed in &written_terms {
            let ids = encode_term_greedy(trimmed, &piece_map);
            Self::insert_term(&mut nodes, &mut root_boost_ids, vocab, &ids, blank_id);
        }
        Self {
            nodes,
            root_boost_ids,
            bias: clamped,
            blank_id,
        }
    }

    /// Returns `true` if no terms were successfully indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes[0].children.is_empty()
    }

    fn walk_suffix(&self, suffix: &[u32]) -> Option<usize> {
        let mut cur = 0_usize;
        for &id in suffix {
            cur = *self.nodes[cur].children.get(&id)?;
        }
        Some(cur)
    }

    /// Apply bounded prefix-trie logit bias in place (never modifying `blank_id`).
    pub fn apply_bias(&self, logits: &mut [f32], emitted_ids: &[u32]) {
        if self.bias <= 0.0 || self.is_empty() {
            return;
        }
        let root_delta = self.bias * 0.5;
        for &id in &self.root_boost_ids {
            if id != self.blank_id {
                if let Some(slot) = logits.get_mut(id as usize) {
                    *slot += root_delta;
                }
            }
        }
        let max_depth = emitted_ids.len().min(8);
        for suffix_len in 1..=max_depth {
            let suffix = &emitted_ids[emitted_ids.len() - suffix_len..];
            let Some(node_idx) = self.walk_suffix(suffix) else {
                continue;
            };
            for &next_id in self.nodes[node_idx].children.keys() {
                if next_id != self.blank_id {
                    if let Some(slot) = logits.get_mut(next_id as usize) {
                        *slot += self.bias;
                    }
                }
            }
        }
    }
}

fn build_piece_lookup(vocab: &ParakeetVocab) -> HashMap<&str, u32> {
    let mut map = HashMap::with_capacity(vocab.len());
    for (idx, piece) in vocab.as_slice().iter().enumerate() {
        if let Ok(id) = u32::try_from(idx) {
            map.insert(piece.as_str(), id);
        }
    }
    map
}

/// Greedy longest-piece SentencePiece encoder for a single term.
fn encode_term_greedy(term: &str, pieces: &HashMap<&str, u32>) -> Vec<u32> {
    let mut ids = Vec::new();
    for word in term.split_whitespace() {
        let prefixed = format!("\u{2581}{word}");
        let mut rest = prefixed.as_str();
        while !rest.is_empty() {
            let mut matched = None;
            for (byte_end, _) in rest
                .char_indices()
                .skip(1)
                .chain(std::iter::once((rest.len(), '\0')))
            {
                let candidate = &rest[..byte_end];
                if let Some(&id) = pieces.get(candidate) {
                    matched = Some((byte_end, id));
                }
            }
            if let Some((end, id)) = matched {
                ids.push(id);
                rest = &rest[end..];
            } else {
                // Skip one UTF-8 character if no piece matched.
                let step = rest.chars().next().map_or(rest.len(), char::len_utf8);
                rest = &rest[step..];
            }
        }
    }
    ids
}

/// Split raw hotword entries into written terms (for prefix-trie shallow fusion)
/// and `(written, spoken)` pairs for exact-phrase pronunciation replacement.
///
/// Entries of the form `term = pronunciation` or `term = "pronunciation"` yield
/// `term` in the hotword list and `(term, pronunciation)` in the replacement list.
/// Plain entries without `=` yield only the trimmed term.
#[must_use]
pub fn parse_hotword_entries(entries: &[String]) -> (Vec<String>, Vec<(String, String)>) {
    let mut terms = Vec::new();
    let mut replacements = Vec::new();
    for raw in entries {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some((lhs, rhs)) = trimmed.split_once('=') {
            let written = lhs.trim();
            let raw_spoken = rhs.trim();
            let spoken = raw_spoken
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or(raw_spoken)
                .trim();
            if !written.is_empty() {
                terms.push(written.to_string());
                if !spoken.is_empty() {
                    replacements.push((written.to_string(), spoken.to_string()));
                }
            }
        } else {
            terms.push(trimmed.to_string());
        }
    }
    (terms, replacements)
}

/// Replace explicit `term = pronunciation` spoken phrases on case-insensitive ASCII
/// word boundaries (e.g. `"run r m dash r now"` -> `"run rm -r now"`).
#[must_use]
pub fn apply_pronunciation_replacements(text: &str, pairs: &[(String, String)]) -> String {
    let mut out = text.to_string();
    for (written, spoken) in pairs {
        let needle = spoken.trim().to_ascii_lowercase();
        if needle.is_empty() || written.trim().is_empty() {
            continue;
        }
        let mut next = String::with_capacity(out.len());
        let lower = out.to_ascii_lowercase();
        let mut pos = 0_usize;
        while let Some(rel) = lower[pos..].find(&needle) {
            let abs = pos + rel;
            let end = abs + needle.len();
            let left_ok = out[..abs]
                .chars()
                .next_back()
                .map_or(true, |c| !c.is_alphanumeric());
            let right_ok = out[end..]
                .chars()
                .next()
                .map_or(true, |c| !c.is_alphanumeric());
            if left_ok && right_ok {
                next.push_str(&out[pos..abs]);
                next.push_str(written.trim());
                pos = end;
            } else {
                let step = out[abs..].chars().next().map_or(0, char::len_utf8);
                let advance_to = abs + step;
                next.push_str(&out[pos..advance_to]);
                pos = advance_to;
            }
        }
        next.push_str(&out[pos..]);
        out = next;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vocab() -> ParakeetVocab {
        ParakeetVocab::from_pieces(vec![
            "<unk>".into(),
            "\u{2581}Code".into(),
            "Whis".into(),
            "perer".into(),
            "\u{2581}code".into(),
            "\u{2581}whisper".into(),
            "\u{2581}tru".into(),
            "eno".into(),
            "<blank>".into(),
        ])
        .expect("vocab")
    }

    #[test]
    fn prefix_trie_boosts_continuations_and_leaves_blank_untouched() {
        let vocab = test_vocab();
        let booster = TdtHotwordBooster::from_terms(&vocab, &["trueno".into()], 2.0, 8);
        assert!(!booster.is_empty());

        let mut logits = vec![0.0_f32; 9];
        // After emitting `▁tru` (id 6), `eno` (id 7) receives full +2.0 boost; blank (8) stays 0.
        booster.apply_bias(&mut logits, &[6]);
        assert!((logits[7] - 2.0).abs() < 1e-6);
        assert!((logits[8] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn lookalike_code_whisper_is_not_forced_into_codewhisperer() {
        let vocab = test_vocab();
        let booster = TdtHotwordBooster::from_terms(&vocab, &["CodeWhisperer".into()], 2.0, 8);
        // Strong acoustic evidence for `▁whisper` (id 5, logit 6.0) vs `Whis` (id 2, logit 1.0)
        // after `▁code` (id 4, NOT `▁Code` id 1).
        let mut logits = vec![0.0_f32; 9];
        logits[5] = 6.0;
        logits[2] = 1.0;
        booster.apply_bias(&mut logits, &[4]);
        let best = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .expect("argmax");
        assert_eq!(best, 5, "look-alike 'code whisper' must stay 'whisper'");
    }

    #[test]
    fn exact_phrase_pronunciation_replacement_respects_word_boundaries() {
        let pairs = vec![("rm -r".to_string(), "r m dash r".to_string())];
        assert_eq!(
            apply_pronunciation_replacements("Run R M dash R carefully.", &pairs),
            "Run rm -r carefully."
        );
        // Must not corrupt words that merely contain the substring.
        assert_eq!(
            apply_pronunciation_replacements("farm dash runner", &pairs),
            "farm dash runner"
        );
    }

    #[test]
    fn pronunciation_replacement_handles_multibyte_utf8_without_panic() {
        let pairs = vec![("E".to_string(), "é".to_string())];
        assert_eq!(apply_pronunciation_replacements("café", &pairs), "café");
        assert_eq!(apply_pronunciation_replacements("éx", &pairs), "éx");
        assert_eq!(apply_pronunciation_replacements("é", &pairs), "E");
        assert_eq!(
            apply_pronunciation_replacements("un é bien", &pairs),
            "un E bien"
        );
        assert_eq!(
            apply_pronunciation_replacements("naïve café éclair", &pairs),
            "naïve café éclair"
        );

        let multi = vec![
            ("Uber".to_string(), "über".to_string()),
            ("Cafe".to_string(), "café".to_string()),
        ];
        assert_eq!(
            apply_pronunciation_replacements("übermensch und über im café!", &multi),
            "übermensch und Uber im Cafe!"
        );
    }

    #[test]
    fn parse_hotword_entries_splits_written_and_spoken_pronunciations() {
        let entries = vec![
            "  ".to_string(),
            "trueno".to_string(),
            "aprender = ah pren der".to_string(),
            "rm -r = \"r m dash r\"".to_string(),
            " = orphan".to_string(),
            "solo = ".to_string(),
        ];
        let (terms, pairs) = parse_hotword_entries(&entries);
        assert_eq!(terms, vec!["trueno", "aprender", "rm -r", "solo"]);
        assert_eq!(
            pairs,
            vec![
                ("aprender".to_string(), "ah pren der".to_string()),
                ("rm -r".to_string(), "r m dash r".to_string()),
            ]
        );

        // Passing raw "term = pronunciation" into TdtHotwordBooster::from_terms only indexes the written term.
        let vocab = test_vocab();
        let booster =
            TdtHotwordBooster::from_terms(&vocab, &["trueno = true eh no".into()], 2.0, 8);
        let mut logits = vec![0.0_f32; 9];
        booster.apply_bias(&mut logits, &[6]);
        assert!((logits[7] - 2.0).abs() < 1e-6);
        assert!((logits[8] - 0.0).abs() < 1e-6);
    }
}
