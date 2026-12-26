//! Minimal std-only decoder-only transformer: byte embedding, pre-norm blocks
//! with grouped-query sliding-window attention, ReLU feed-forward, and a
//! bounded KV cache. Hand-rolled row-major `Vec<f32>` tensors, no ML crates.
//!
//! `shortcut: BPE vocab > 256, int8 KV cache and mmap weights are deferred to later tasks`.

use crate::tokenizer::TokenStream;

const VOCAB_SIZE: usize = 256;
/// A token attends only to the previous `WINDOW` positions (keeps attention
/// cost linear in sequence length).
const WINDOW: usize = 128;
const LN_EPS: f32 = 1e-5;

/// One layer's key/value rows, bounded to `capacity` tokens (oldest evicted first).
#[derive(Debug, Clone)]
pub struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
    row_len: usize,
    capacity: usize,
}

impl LayerCache {
    fn new(capacity: usize) -> Self {
        Self { k: Vec::new(), v: Vec::new(), row_len: 0, capacity }
    }

    pub fn len(&self) -> usize {
        self.k.len().checked_div(self.row_len).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn reset(&mut self) {
        self.k.clear();
        self.v.clear();
    }

    fn append(&mut self, k_new: &[f32], v_new: &[f32], row_len: usize) {
        if self.row_len == 0 {
            self.row_len = row_len;
        }
        debug_assert_eq!(self.row_len, row_len);
        self.k.extend_from_slice(k_new);
        self.v.extend_from_slice(v_new);
        let len = self.len();
        if len > self.capacity {
            let drop_rows = len - self.capacity;
            self.k.drain(..drop_rows * row_len);
            self.v.drain(..drop_rows * row_len);
        }
    }
}

/// KV cache shared by all layers of a model, bounded to `capacity` tokens each.
#[derive(Debug, Clone)]
pub struct KVCache {
    layers: Vec<LayerCache>,
    capacity: usize,
    seen: usize,
}

impl KVCache {
    pub fn new(n_layers: usize, capacity: usize) -> Self {
        assert!(capacity > 0, "KV cache capacity must be positive");
        Self {
            layers: (0..n_layers).map(|_| LayerCache::new(capacity)).collect(),
            capacity,
            seen: 0,
        }
    }

    /// Number of cached tokens per layer (equal to `capacity` once full).
    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, |l| l.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.reset();
        }
        self.seen = 0;
    }
}

/// A stackable transformer block over `[seq_len, d_model]` hidden states.
pub trait Layer {
    fn forward(&self, x: &mut [f32], seq_len: usize, pos_offset: usize, cache: &mut LayerCache);
    /// Parameter tensors, in a fixed order shared with [`Layer::weights_mut`].
    fn weights(&self) -> Vec<&[f32]>;
    fn weights_mut(&mut self) -> Vec<&mut [f32]>;
}

/// Pre-norm block: grouped-query attention then ReLU feed-forward, both residual.
struct Block {
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    d_model: usize,
    d_ff: usize,
    inv_sqrt_head_dim: f32,
    ln1_g: Vec<f32>,
    ln1_b: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    ln2_g: Vec<f32>,
    ln2_b: Vec<f32>,
    w1: Vec<f32>,
    w2: Vec<f32>,
}

impl Block {
    fn new(n_heads: usize, d_model: usize, d_ff: usize, rng: &mut Rng) -> Self {
        let head_dim = d_model / n_heads;
        // Grouped-query: half as many key/value heads, at least one.
        let n_kv_heads = if n_heads.is_multiple_of(2) { n_heads / 2 } else { 1 };
        let kv_dim = n_kv_heads * head_dim;
        Self {
            n_heads,
            n_kv_heads,
            head_dim,
            d_model,
            d_ff,
            inv_sqrt_head_dim: 1.0 / (head_dim as f32).sqrt(),
            ln1_g: vec![1.0; d_model],
            ln1_b: vec![0.0; d_model],
            wq: init_matrix(rng, d_model, d_model, d_model),
            wk: init_matrix(rng, kv_dim, d_model, d_model),
            wv: init_matrix(rng, kv_dim, d_model, d_model),
            wo: init_matrix(rng, d_model, d_model, d_model),
            ln2_g: vec![1.0; d_model],
            ln2_b: vec![0.0; d_model],
            w1: init_matrix(rng, d_ff, d_model, d_model),
            w2: init_matrix(rng, d_model, d_ff, d_ff),
        }
    }

    /// Returns `[seq_len, d_model]` attention output and stores new K/V rows.
    fn attention(&self, h: &[f32], seq_len: usize, pos_offset: usize, cache: &mut LayerCache) -> Vec<f32> {
        let d = self.d_model;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let group = self.n_heads / self.n_kv_heads;

        let q = matmul_rows(h, seq_len, &self.wq, d, d);
        let k_new = matmul_rows(h, seq_len, &self.wk, kv_dim, d);
        let v_new = matmul_rows(h, seq_len, &self.wv, kv_dim, d);

        let prev_len = cache.len();
        let abs_start = pos_offset - prev_len;
        let mut keys = Vec::with_capacity((prev_len + seq_len) * kv_dim);
        keys.extend_from_slice(&cache.k);
        keys.extend_from_slice(&k_new);
        let mut vals = Vec::with_capacity((prev_len + seq_len) * kv_dim);
        vals.extend_from_slice(&cache.v);
        vals.extend_from_slice(&v_new);

        let mut ctx = vec![0.0f32; seq_len * d];
        for i in 0..seq_len {
            let t = pos_offset + i; // absolute position of the query token
            // Sliding window [t + 1 - WINDOW, t] in absolute positions,
            // converted to a row index relative to the first cached row.
            let first = ((t as isize + 1 - WINDOW as isize)
                .max(abs_start as isize)
                - abs_start as isize)
                .max(0) as usize;
            let last = prev_len + i; // causal limit: the query's own row
            for head in 0..self.n_heads {
                let kv_head = head / group;
                let qh = &q[i * d + head * self.head_dim..][..self.head_dim];
                let mut scores = Vec::with_capacity(last + 1 - first);
                for r in first..=last {
                    let kh = &keys[r * kv_dim + kv_head * self.head_dim..][..self.head_dim];
                    let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                    scores.push(dot * self.inv_sqrt_head_dim);
                }
                softmax(&mut scores);
                let out = &mut ctx[i * d + head * self.head_dim..][..self.head_dim];
                for (j, &p) in scores.iter().enumerate() {
                    let vh = &vals[(first + j) * kv_dim + kv_head * self.head_dim..][..self.head_dim];
                    for (o, &vv) in out.iter_mut().zip(vh) {
                        *o += p * vv;
                    }
                }
            }
        }

        cache.append(&k_new, &v_new, kv_dim);
        matmul_rows(&ctx, seq_len, &self.wo, d, d)
    }

    fn weights(&self) -> Vec<&[f32]> {
        vec![
            &self.ln1_g, &self.ln1_b, &self.wq, &self.wk, &self.wv, &self.wo, &self.ln2_g,
            &self.ln2_b, &self.w1, &self.w2,
        ]
    }

    fn weights_mut(&mut self) -> Vec<&mut [f32]> {
        vec![
            &mut self.ln1_g, &mut self.ln1_b, &mut self.wq, &mut self.wk, &mut self.wv,
            &mut self.wo, &mut self.ln2_g, &mut self.ln2_b, &mut self.w1, &mut self.w2,
        ]
    }
}

impl Layer for Block {
    fn forward(&self, x: &mut [f32], seq_len: usize, pos_offset: usize, cache: &mut LayerCache) {
        let d = self.d_model;

        let normed = layer_norm_rows(x, seq_len, d, &self.ln1_g, &self.ln1_b);
        let attn = self.attention(&normed, seq_len, pos_offset, cache);
        for (a, b) in x.iter_mut().zip(&attn) {
            *a += b;
        }

        let normed = layer_norm_rows(x, seq_len, d, &self.ln2_g, &self.ln2_b);
        let mut ff = matmul_rows(&normed, seq_len, &self.w1, self.d_ff, d);
        for v in &mut ff {
            if *v < 0.0 {
                *v = 0.0;
            }
        }
        let ff = matmul_rows(&ff, seq_len, &self.w2, d, self.d_ff);
        for (a, b) in x.iter_mut().zip(&ff) {
            *a += b;
        }
    }

    fn weights(&self) -> Vec<&[f32]> {
        Block::weights(self)
    }

    fn weights_mut(&mut self) -> Vec<&mut [f32]> {
        Block::weights_mut(self)
    }
}

/// Tiny decoder-only model: byte embedding, `n_layers` blocks, tied LM head.
pub struct Model {
    d_model: usize,
    n_heads: usize,
    vocab_size: usize,
    embed: Vec<f32>,
    layers: Vec<Box<dyn Layer>>,
    ln_f_g: Vec<f32>,
    ln_f_b: Vec<f32>,
}

impl Model {
    /// `n_layers` transformer blocks, hidden width `d_model`, `n_heads` query
    /// heads (half as many key/value heads via grouped-query attention).
    pub fn new(n_layers: usize, d_model: usize, n_heads: usize) -> Self {
        assert!(n_layers > 0 && d_model > 0 && n_heads > 0, "model dimensions must be positive");
        assert_eq!(d_model % n_heads, 0, "d_model must be divisible by n_heads");
        let mut rng = Rng::new(0xD4A6_0F5E_1234_ABCD);
        let embed = init_matrix(&mut rng, VOCAB_SIZE, d_model, d_model);
        let layers: Vec<Box<dyn Layer>> = (0..n_layers)
            .map(|_| Box::new(Block::new(n_heads, d_model, 4 * d_model, &mut rng)) as Box<dyn Layer>)
            .collect();
        Self {
            d_model,
            n_heads,
            vocab_size: VOCAB_SIZE,
            embed,
            layers,
            ln_f_g: vec![1.0; d_model],
            ln_f_b: vec![0.0; d_model],
        }
    }

    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    /// Number of parameters stored in [`Model::weights`].
    pub fn param_count(&self) -> usize {
        self.embed.len()
            + self.ln_f_g.len()
            + self.ln_f_b.len()
            + self.layers.iter().map(|l| l.weights().iter().map(|w| w.len()).sum::<usize>()).sum::<usize>()
    }

    /// Flat parameter vector: embedding rows, final-norm gain/bias, then each
    /// layer's tensors in [`Layer::weights`] order.
    pub fn weights(&self) -> Vec<f32> {
        let mut out = self.embed.clone();
        out.extend_from_slice(&self.ln_f_g);
        out.extend_from_slice(&self.ln_f_b);
        for layer in &self.layers {
            for w in layer.weights() {
                out.extend_from_slice(w);
            }
        }
        out
    }

    /// Copy a flat parameter vector (layout of [`Model::weights`]) into this
    /// model. Errors when the length does not match [`Model::param_count`].
    pub fn load_weights(&mut self, flat: &[f32]) -> Result<(), String> {
        let expected = self.param_count();
        if flat.len() != expected {
            return Err(format!("expected {expected} weights, got {}", flat.len()));
        }
        let mut at = 0;
        let copy = |dst: &mut [f32], at: &mut usize| {
            dst.copy_from_slice(&flat[*at..*at + dst.len()]);
            *at += dst.len();
        };
        copy(&mut self.embed, &mut at);
        copy(&mut self.ln_f_g, &mut at);
        copy(&mut self.ln_f_b, &mut at);
        for layer in &mut self.layers {
            for w in layer.weights_mut() {
                copy(w, &mut at);
            }
        }
        Ok(())
    }

    /// One next-token logit per input position: the largest LM-head logit.
    pub fn forward(&self, tokens: &TokenStream) -> Vec<f32> {
        self.run(tokens.ids(), None)
    }

    /// Like [`Model::forward`], keeping K/V in `cache` across calls so
    /// repeated calls reuse past context (bounded to the cache's capacity).
    pub fn forward_with_cache(&self, tokens: &TokenStream, cache: &mut KVCache) -> Vec<f32> {
        self.run(tokens.ids(), Some(cache))
    }

    /// Argmax vocab id for the last position only; reuses the cached trunk
    /// so generation costs one token per call instead of re-running the
    /// whole context.
    pub fn forward_argmax(&self, tokens: &TokenStream, cache: &mut KVCache) -> Option<u32> {
        let n = tokens.len();
        if n == 0 {
            return None;
        }
        let d = self.d_model;
        let mut x = vec![0.0f32; n * d];
        for (i, &id) in tokens.ids().iter().enumerate() {
            let row = (id as usize % self.vocab_size) * d;
            x[i * d..(i + 1) * d].copy_from_slice(&self.embed[row..row + d]);
        }
        assert_eq!(cache.layers.len(), self.layers.len(), "KV cache built for a different number of layers");
        let pos_offset = cache.seen;
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.forward(&mut x, n, pos_offset, layer_cache);
        }
        cache.seen += n;
        let h = layer_norm_rows(&x[(n - 1) * d..], 1, d, &self.ln_f_g, &self.ln_f_b);
        let mut best_id = 0u32;
        let mut best = f32::NEG_INFINITY;
        for v in 0..self.vocab_size {
            let w = &self.embed[v * d..(v + 1) * d];
            let score: f32 = h.iter().zip(w).map(|(a, b)| a * b).sum();
            if score > best {
                best = score;
                best_id = v as u32;
            }
        }
        Some(best_id)
    }

    fn run(&self, ids: &[u32], cache: Option<&mut KVCache>) -> Vec<f32> {
        let n = ids.len();
        if n == 0 {
            return Vec::new();
        }
        let d = self.d_model;
        let mut x = vec![0.0f32; n * d];
        for (i, &id) in ids.iter().enumerate() {
            let row = (id as usize % self.vocab_size) * d;
            x[i * d..(i + 1) * d].copy_from_slice(&self.embed[row..row + d]);
        }

        let mut scratch = None;
        let cache = match cache {
            Some(cache) => cache,
            None => scratch.insert(KVCache::new(self.layers.len(), n)),
        };
        assert_eq!(cache.layers.len(), self.layers.len(), "KV cache built for a different number of layers");
        let pos_offset = cache.seen;
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            layer.forward(&mut x, n, pos_offset, layer_cache);
        }
        cache.seen += n;

        // Final norm + tied LM head (embedding rows double as vocab projections).
        let h = layer_norm_rows(&x, n, d, &self.ln_f_g, &self.ln_f_b);
        let mut logits = Vec::with_capacity(n);
        for i in 0..n {
            let row = &h[i * d..(i + 1) * d];
            let mut best = f32::NEG_INFINITY;
            for v in 0..self.vocab_size {
                let w = &self.embed[v * d..(v + 1) * d];
                let score: f32 = row.iter().zip(w).map(|(a, b)| a * b).sum();
                if score > best {
                    best = score;
                }
            }
            logits.push(best);
        }
        logits
    }
}

/// Deterministic xorshift64 PRNG so model weights are reproducible per seed.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

/// Uniform init in [-1/sqrt(fan_in), 1/sqrt(fan_in)] for a [rows, cols] weight.
fn init_matrix(rng: &mut Rng, rows: usize, cols: usize, fan_in: usize) -> Vec<f32> {
    let scale = 1.0 / (fan_in as f32).sqrt();
    (0..rows * cols).map(|_| rng.next_f32() * scale).collect()
}

/// y[r, o] = w[o, :] · x[r, :] for each of `rows` inputs (row-major weights).
fn matmul_rows(x: &[f32], rows: usize, w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * out_dim];
    for r in 0..rows {
        let xr = &x[r * in_dim..(r + 1) * in_dim];
        let orow = &mut out[r * out_dim..(r + 1) * out_dim];
        for (o, slot) in orow.iter_mut().enumerate() {
            let wr = &w[o * in_dim..(o + 1) * in_dim];
            *slot = xr.iter().zip(wr).map(|(a, b)| a * b).sum();
        }
    }
    out
}

fn layer_norm_rows(x: &[f32], rows: usize, d: usize, g: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + LN_EPS).sqrt();
        for i in 0..d {
            out[r * d + i] = (row[i] - mean) * inv * g[i] + b[i];
        }
    }
    out
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}
