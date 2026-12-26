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

    pub fn decode(&self, tokens: &TokenStream) -> String {
        let bytes: Vec<u8> = tokens.tokens.iter().map(|&id| id as u8).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
