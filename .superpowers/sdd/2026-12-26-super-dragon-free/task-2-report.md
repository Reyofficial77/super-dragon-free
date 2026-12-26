# Task 2 Report: Model Architecture and Memory Management

## Status: DONE

## What was implemented

A minimal, std-only decoder-only transformer in `src/model.rs` (~390 lines), plus tests in `tests/model.rs` (9 tests) and one line in `src/lib.rs` (`pub mod model;`). No external crates, hand-rolled row-major `Vec<f32>` tensor ops.

Architecture (per controller rulings and brief):

- **`Model`** — byte embedding (256×d_model, tied LM head), `n_layers` pre-norm blocks, final LayerNorm, LM head. `Model::new(n_layers=4, d_model=32, n_heads=4)` matches the brief's test call exactly.
- **`Model::forward(&TokenStream) -> Vec<f32>`** — returns one next-token logit per input position (length = input token count), the largest vocab logit at that position (controller ruling: length equal to input token count).
- **`Model::forward_with_cache(&TokenStream, &mut KVCache)`** — same output but stores K/V rows in a caller-owned cache so successive calls only compute new tokens and reuse past context.
- **`Layer` trait** — `fn forward(&self, x: &mut [f32], seq_len: usize, pos_offset: usize, cache: &mut LayerCache)`; implemented by `Block` (private). Model holds `Vec<Box<dyn Layer>>` so future layers (quantized, mmap'd) can slot in without touching `Model`.
- **`Block`** — pre-norm: LayerNorm → grouped-query attention (n_kv_heads = n_heads/2, min 1; odd head counts fall back to 1 kv head) with sliding window of 128 positions and causal mask → residual; then LayerNorm → ReLU FFN (4×d_model) → residual.
- **`KVCache`** — per-layer `LayerCache` bounded to `capacity` tokens; oldest rows evicted on overflow (`len`, `capacity`, `reset`). Memory: `n_layers × 2 × capacity × (n_kv_heads×head_dim)` floats. E.g. 4 layers, 512 capacity, d_model=32 → 4·2·512·16·4 B = 256 KB f32 (int8 quantization deferred to Task 3 as ruled).
- **Weight init** — deterministic xorshift64 PRNG with fixed seed, uniform in ±1/√fan_in, so `forward` is reproducible (tested).

Approach notes (one line each, per brief Step 3):

- Plain multi-head/GQA hybrid chosen: at d_model=32 true GQA saves little, but the grouped-KV layout is already in place for when it matters; sliding-window (128) attention chosen over full causal to bound the cache and compute per token.
- No BPE, no quantization, no mmap weights, no GPU code — all deferred per controller ruling; the only forward output contract kept exactly as ruled (Vec<f32> len = token count).

## TDD evidence

- **RED:** `cargo test --test model` failed with `error[E0432]: unresolved import super_dragon_free::model` (module not defined). Brief expected "Model not defined"; the E0432 import error is the equivalent pre-implementation failure.
- **GREEN:** after implementing, `cargo test` — 9/9 model tests pass, 4/4 tokenizer tests pass, 0 doc tests. Full suite: 13 passed, 0 failed.
- Tests: brief's `test_model_forward` plus length/finiteness (ASCII + multi-byte UTF-8 "héllo 世界 🐉"), empty input, determinism, cache append within capacity, cache bounded by capacity (8 tokens → len 4 at capacity 4), cache reset, cached-vs-full equivalence (chunked forward equals full forward, <1e-3), and a sliding-window split test (300 tokens split 130/170 across the 128-token window boundary — cached matches full).

## Files changed

- `src/model.rs` (new) — model, layers, KV cache, tensor helpers.
- `src/lib.rs` — added `pub mod model;`.
- `tests/model.rs` (new) — 9 integration tests.
- `src/tokenizer.rs` — NOT modified (as instructed).

Commit: `bbc1b38 add model architecture with memory management` on `feature/super-dragon-free`.

## Self-review findings

- Sliding-window + eviction index math reviewed line by line: cached rows always correspond to absolute positions `pos_offset - prev_len .. pos_offset + seq_len - 1`; window lower bound clamped to cache start and to 0; causal upper bound is the query's own row. Verified empirically by `test_sliding_window_cached_matches_full` (chunk boundary inside the window) and `test_kv_cache_bounded_by_capacity` (eviction path).
- `Model::forward` on a non-empty sequence allocates a fresh scratch `KVCache` with capacity = n and runs the same code path as cached forward — one code path, no duplication, cache still bounded.
- `token_ids()` recovers ids by `Tokenizer::decode(...).into_bytes()` because `TokenStream`'s ids are private and `tokenizer.rs` may not be modified. Exact for `Vocab::Byte` (decode is byte-level); `String::from_utf8_lossy` inside `decode` would corrupt id sequences that are not valid UTF-8, which today only arise from hand-built TokenStreams.
- `LayerCache::len()` uses `checked_div` so an empty cache (row_len 0) reads as 0 rows rather than dividing by zero.
- No unsafe code, no panics reachable from valid input: assertions only in constructors (dims positive, d_model % n_heads == 0, capacity > 0) and a cache layer-count mismatch check in `run`.

## Concerns (non-blocking)

- **`forward` output contract is lossy by design** (controller-ruling constrained): one scalar per position (max vocab logit) drops the vocab distribution, so training/generation in Task 3/4 will need an additional method that returns per-position vocab logits (n×256) or argmax ids. Recommend the plan account for this — likely Task 3 adds `forward_logits` alongside.
- **`token_ids` decode round-trip** only holds while the tokenizer is byte-level with valid-UTF-8 id sequences. When BPE lands (vocab > 256), `TokenStream` needs a public accessor (`ids()`/iterator) or `Model::forward` must take `&[u32]` directly — flagged for the Task 3 pre-flight scan.
- KV cache is f32; the int8-quantized cache in the Global Constraints is deliberately deferred (checkpointing/offload is Task 3's concern per ruling). At the 512-token context window with 4 layers of d_model 32 the f32 cache is ~256 KB, far under the ≤16 MB RAM target, so no pressure to pre-quantize.
- Weights live in heap `Vec<f32>` (no mmap/SSD offload yet) — deferred to Task 3 per ruling; `Model`'s fields are plain `Vec`s so switching them to mmap-backed slices later touches only construction, not the forward path.

## Fix for Critical Review Finding (Window Indexing after Eviction)

- **Issue:** `first` was computed as an absolute position but used directly as a row index into `keys`/`vals` when eviction occurred (`abs_start > 0`), causing misaligned or out-of-bounds attention windows.
- **Fix:** Converted absolute position to a row-relative index by subtracting `abs_start`, and removed the redundant `if first > last { continue; }` check.
- **Test added:** `test_cached_forward_matches_full_across_calls_with_eviction` verifies cache capacity 150 < 200 tokens across chunks with active eviction, asserting output matches full forward (`< 1e-3`).

### Fix follow-up: test strengthened (RED proof)

The first draft of `test_cached_forward_matches_full_across_calls_with_eviction` used 200 tokens of all-identical `"x"` in two chunks; it passed on the old buggy code because the inputs were degenerate and the third call (where `abs_start > 0`) never ran. Rewritten to 250 varied tokens (`a..z` cycle) in three chunks (100/100/50) with cache capacity 150 so eviction has occurred before the third call. Verified in an isolated copy of the crate (main tree lib currently does not compile due to Task 3/4 in-progress `cli.rs`/`training.rs`, not touched):
- FIXED code: maxdiff across full vs chunked = 0 (test PASS).
- OLD (buggy) indexing: maxdiff = 0.038 → test FAILS, confirming RED.
Full model test suite: 10/10 existing + new tests pass (debug scratch test used only in the isolated copy, not committed).
