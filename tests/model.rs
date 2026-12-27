use super_dragon_free::model::{KVCache, Model, DEFAULT_DIM, DEFAULT_HEADS, DEFAULT_LAYERS, MAX_CHUNK};
use super_dragon_free::tokenizer::{Tokenizer, Vocab};

#[test]
fn test_param_count_matches_model() {
    assert_eq!(Model::param_count_for(4, 32, 4), Model::new(4, 32, 4).param_count());
}

#[test]
fn test_default_config_within_target_range() {
    // Default dimensions must land between 500 juta and 1 triliun parameters.
    let n = Model::param_count_for(DEFAULT_LAYERS, DEFAULT_DIM, DEFAULT_HEADS);
    assert!(n >= 500_000_000, "default model too small: {n}");
    assert!(n < 1_000_000_000_000, "default model too large: {n}");
}

#[test]
fn test_forward_long_input_chunked() {
    // Input longer than MAX_CHUNK exercises the chunked prefill path.
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(4, 32, 4);
    let text = "a".repeat(MAX_CHUNK + 137);
    let input = tokenizer.encode(&text);
    let logits = model.forward(&input);
    assert_eq!(logits.len(), input.len());
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn test_model_forward() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(4, 32, 4);
    let input = tokenizer.encode("test");
    let output = model.forward(&input);
    assert_eq!(output.len(), 4);
}

#[test]
fn test_forward_length_matches_input_and_finite() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(4, 32, 4);
    for text in ["a", "hello world", "héllo 世界 🐉"] {
        let input = tokenizer.encode(text);
        let logits = model.forward(&input);
        assert_eq!(logits.len(), input.len());
        assert!(logits.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn test_forward_empty_input() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(4, 32, 4);
    let input = tokenizer.encode("");
    assert!(model.forward(&input).is_empty());
}

#[test]
fn test_forward_is_deterministic() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(4, 32, 4);
    let input = tokenizer.encode("abc");
    assert_eq!(model.forward(&input), model.forward(&input));
}

#[test]
fn test_kv_cache_appends_within_capacity() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(4, 32, 4);
    let mut cache = KVCache::new(model.n_layers(), 32);
    let logits = model.forward_with_cache(&tokenizer.encode("abcd"), &mut cache);
    assert_eq!(logits.len(), 4);
    assert_eq!(cache.len(), 4);
    assert_eq!(cache.capacity(), 32);

    model.forward_with_cache(&tokenizer.encode("efgh"), &mut cache);
    assert_eq!(cache.len(), 8);
    assert!(cache.len() <= cache.capacity());
}

#[test]
fn test_kv_cache_bounded_by_capacity() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(2, 16, 4);
    let mut cache = KVCache::new(model.n_layers(), 4);
    let logits = model.forward_with_cache(&tokenizer.encode("abcdefgh"), &mut cache);
    assert_eq!(logits.len(), 8);
    assert!(logits.iter().all(|v| v.is_finite()));
    assert_eq!(cache.len(), 4);
    assert_eq!(cache.len(), cache.capacity());
}

#[test]
fn test_kv_cache_reset() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(1, 8, 4);
    let mut cache = KVCache::new(model.n_layers(), 32);
    model.forward_with_cache(&tokenizer.encode("abcd"), &mut cache);
    assert_eq!(cache.len(), 4);
    cache.reset();
    assert_eq!(cache.len(), 0);
    // Reusable after reset.
    let logits = model.forward_with_cache(&tokenizer.encode("ab"), &mut cache);
    assert_eq!(logits.len(), 2);
    assert_eq!(cache.len(), 2);
}

#[test]
fn test_sliding_window_cached_matches_full() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(1, 8, 4);
    let text = "a".repeat(300);
    let tokens = tokenizer.encode(&text);
    let full = model.forward(&tokens);
    let mut cache = KVCache::new(model.n_layers(), 512);
    let mut chunked = Vec::new();
    for part in [&text[..130], &text[130..]] {
        chunked.extend(model.forward_with_cache(&tokenizer.encode(part), &mut cache));
    }
    assert_eq!(full.len(), chunked.len());
    for (a, b) in full.iter().zip(&chunked) {
        assert!((a - b).abs() < 1e-3, "full={a} cached={b}");
    }
}

#[test]
fn test_cached_forward_matches_full_across_calls_with_eviction() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(2, 16, 4);
    // 250 varied tokens in three chunks, cache capacity 150: the third call
    // runs after eviction (abs_start > 0), but the 128-token window fits.
    let text: String = (0..250).map(|i| (b'a' + (i % 26) as u8) as char).collect();
    let full = model.forward(&tokenizer.encode(&text));
    let mut cache = KVCache::new(model.n_layers(), 150);
    let mut chunked = model.forward_with_cache(&tokenizer.encode(&text[..100]), &mut cache);
    chunked.extend(model.forward_with_cache(&tokenizer.encode(&text[100..200]), &mut cache));
    chunked.extend(model.forward_with_cache(&tokenizer.encode(&text[200..]), &mut cache));
    assert_eq!(cache.len(), 150); // eviction occurred before the third call
    assert_eq!(full.len(), chunked.len());
    for (a, b) in full.iter().zip(&chunked) {
        assert!((a - b).abs() < 1e-2, "full={a} cached={b}");
    }
}

#[test]
fn test_cached_forward_matches_full_forward() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(2, 16, 4);
    let full = model.forward(&tokenizer.encode("hello world"));
    let mut cache = KVCache::new(model.n_layers(), 64);
    let mut chunked = model.forward_with_cache(&tokenizer.encode("hello"), &mut cache);
    chunked.extend(model.forward_with_cache(&tokenizer.encode(" world"), &mut cache));
    assert_eq!(full.len(), chunked.len());
    for (a, b) in full.iter().zip(&chunked) {
        assert!((a - b).abs() < 1e-2, "full={a} cached={b}");
    }
}
