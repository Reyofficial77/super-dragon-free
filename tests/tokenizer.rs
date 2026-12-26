use super_dragon_free::tokenizer::{Tokenizer, Vocab};

#[test]
fn test_basic_tokenize_decode() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let tokens = tokenizer.tokenize("hello world");
    let text = tokenizer.decode(&tokens);
    assert_eq!(text, "hello world");
}

#[test]
fn test_encode_decode_canonical_pair() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let tokens = tokenizer.encode("hello world");
    assert_eq!(tokenizer.decode(&tokens), "hello world");
    assert_eq!(tokens.len(), 11); // byte-level: one token per byte
}

#[test]
fn test_round_trip_unicode() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let text = "héllo 世界 🐉";
    let tokens = tokenizer.encode(text);
    assert_eq!(tokenizer.decode(&tokens), text);
}

#[test]
fn test_empty_input() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let tokens = tokenizer.encode("");
    assert!(tokens.is_empty());
    assert_eq!(tokenizer.decode(&tokens), "");
}

#[test]
fn test_ids_accessor() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let tokens = tokenizer.encode("AB");
    assert_eq!(tokens.ids(), &[b'A' as u32, b'B' as u32]);
}
