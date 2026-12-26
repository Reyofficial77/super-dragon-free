/// Vocabulary scheme for the tokenizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vocab {
    /// Byte-level: every UTF-8 byte maps to one token id (0-255).
    Byte,
}

/// A sequence of token ids produced by [`Tokenizer::encode`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenStream {
    tokens: Vec<u32>,
}

impl TokenStream {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn ids(&self) -> &[u32] {
        &self.tokens
    }

    pub fn from_ids(ids: Vec<u32>) -> Self {
        Self { tokens: ids }
    }
}

/// Byte-level tokenizer. Canonical pair is `encode`/`decode`;
/// `tokenize` is an alias kept for the Task 1 test interface.
#[derive(Debug, Clone, Copy)]
pub struct Tokenizer {
    vocab: Vocab,
}

impl Tokenizer {
    pub fn new(vocab: Vocab) -> Self {
        Self { vocab }
    }

    pub fn encode(&self, text: &str) -> TokenStream {
        let tokens = match self.vocab {
            Vocab::Byte => text.bytes().map(u32::from).collect(),
        };
        TokenStream { tokens }
    }

    /// Alias of [`Tokenizer::encode`].
    pub fn tokenize(&self, text: &str) -> TokenStream {
        self.encode(text)
    }

    /// Byte-level decode; ids above 255 are not byte ids and render as
    /// U+FFFD instead of aliasing onto a low byte.
    pub fn decode(&self, tokens: &TokenStream) -> String {
        let mut out = String::new();
        let mut buf: Vec<u8> = Vec::new();
        for &id in tokens.ids() {
            match u8::try_from(id) {
                Ok(b) => buf.push(b),
                Err(_) => {
                    out.push_str(&String::from_utf8_lossy(&buf));
                    buf.clear();
                    out.push(char::REPLACEMENT_CHARACTER);
                }
            }
        }
        out.push_str(&String::from_utf8_lossy(&buf));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_out_of_range_id_does_not_alias_byte() {
        let tokenizer = Tokenizer::new(Vocab::Byte);
        // 0x141 = 321, low byte would alias to 'A' if cast unchecked.
        let tokens = TokenStream { tokens: vec![b'A' as u32, 0x141, b'B' as u32] };
        assert_eq!(tokenizer.decode(&tokens), "A\u{FFFD}B");
    }
}
