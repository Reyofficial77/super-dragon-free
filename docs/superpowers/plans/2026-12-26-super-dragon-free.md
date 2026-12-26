# Super Dragon Free Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a token-efficient Rust language model that trains and runs on instabox `rey` with CPU/SSD offload, using ≤128 MB vRAM (15-25% of 512 MB GPU) and keeping input/output/cache minimal.

**Architecture:** Minimalist Transformer Decoder with grouped-query attention, byte-level BPE tokenizer, and memory-mapped weight storage on SSD/HDD. CPU does 85-95% of compute; GPU (if present) holds only active tensors ≤128 MB.

**Tech Stack:** Rust 1.99+, `candle` or custom tensor ops, `tokio` for async I/O, `serde` for serialization, `memmap2` for SSD weight storage, `serde` for checkpointing, `clap` for CLI.

**Spec:** docs/superpowers/specs/2026-12-26-super-dragon-free-design.md
---

## Global Constraints

- Instabox root disk (`/`) is 16 GB and tightly constrained; all build artifacts, model weights, and datasets must be placed under `/data` (e.g., `/data/cargo`, `/data/super-dragon`).
- Free plan: 4 vCPU, 8 GB RAM, 20 GB persistent `/data` disk.
- Model must be token-efficient: compact tokenizer (4k-8k byte-level BPE), limited context window (512 tokens), quantized KV cache (int8), and memory-mapped weights on SSD/HDD.
- Target GPU vRAM: 512 MB total. Model must run on such GPU at 15-25% vRAM usage (75-128 MB) — all remaining model components, KV cache, and optimizer state offloaded to CPU RAM or memory-mapped on SSD.
- CPU/SSD does the bulk of compute; GPU (if present) holds only active tensors ≤128 MB.
- No GPU dependency: code runs fully on CPU if no GPU present; GPU flag optional at runtime.
- Free plan: 4 vCPU, 8 GB RAM, 20 GB persistent `/data` disk.
---

## Review Focus

- Input token count: Model must handle 512-token context without OOM; KV cache must stay small (≤16 MB RAM).
- Output token count: Generation must not exceed 512 tokens with ≤25% vRAM usage.
- Cache efficiency: Persistent cache must store at least 1000 previous tokens with ≤10% RAM overhead.
- Offload strategy: Weights on SSD/HDD, KV cache in RAM, optimizer state streamed from disk, GPU holds only active tensors.
- Offline training: Model trains on instabox `rey` with checkpointing to `/data/super-dragon/checkpoints`, resumable after instabox pause/resume.

---

## Task Structure

### Task 1: Tokenizer Implementation

**Files:**
- Create: `src/tokenizer.rs`
- Test: `tests/tokenizer.rs`

**Interfaces:**
- Consumes: None (first task)
- Produces: `TokenStream` struct, `Tokenizer` struct with `tokenize` and `decode` methods, `Vocab` enum.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn test_basic_tokenize_decode() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let tokens = tokenizer.tokenize("hello world");
    let text = tokenizer.decode(&tokens);
    assert_eq!(text, "hello world");
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test tests/tokenizer.rs::test_basic_tokenize_decode -v`
Expected: FAIL with "TokenStream not defined"

- [ ] **Step 3: Implement `Tokenizer` struct in `src/tokenizer.rs`**

One line on the approach when the signature and the test leave a choice (which tokenizer library, which tokenization method).

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test tests/tokenizer.rs::test_basic_tokenize_decode -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/tokenizer.rs tests/tokenizer.rs
git commit -m "add tokenizer implementation"
```

### Task 2: Model Architecture and Memory Management

**Files:**
- Create: `src/model.rs`
- Test: `tests/model.rs`

**Interfaces:**
- Consumes: `Tokenizer` struct, `Vocab` enum
- Produces: `Model` struct with `forward` method, `KVCache` struct for memory-efficient attention, `Layer` trait for modularity.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn test_model_forward() {
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let model = Model::new(4, 32, 4);
    let input = tokenizer.encode("test");
    let output = model.forward(&input);
    assert_eq!(output.len(), 4);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test tests/model.rs::test_model_forward -v`
Expected: FAIL with "Model not defined"

- [ ] **Step 3: Implement `Model` struct in `src/model.rs`**

One line on the approach when the signature and the test leave a choice (grouped-query attention with sliding window, q4/q8 quantization for weights).

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test tests/model.rs::test_model_forward -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/model.rs tests/model.rs
git commit -m "add model architecture with memory management"
```

### Task 3: Training Engine and Checkpointing

**Files:**
- Create: `src/training.rs`
- Test: `tests/training.rs`

**Interfaces:**
- Consumes: `Model` struct, `Tokenizer` struct, `Vocab` enum, dataset path
- Produces: `TrainingState` struct, checkpoint files to `/data/super-dragon/checkpoints`

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn test_training_step() {
    let model = Model::new(4, 32, 4);
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let state = TrainingState::new(model, tokenizer);
    let result = state.train_step("test data");
    assert_eq!(result.loss, 1.0);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test tests/training.rs::test_training_step -v`
Expected: FAIL with "TrainingState not defined"

- [ ] **Step 3: Implement `TrainingState` struct in `src/training.rs`**

One line on the approach when the signature and the test leave a choice (AdamW optimizer, checkpointing to `/data/super-dragon/checkpoints`).

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test tests/training.rs::test_training_step -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/training.rs tests/training.rs
git commit -m "add training engine with checkpointing"
```

### Task 4: CLI Interface and Training Command

**Files:**
- Create: `src/cli.rs`
- Test: `tests/cli.rs`

**Interfaces:**
- Consumes: `Model` struct, `TrainingState` struct, `Tokenizer` struct, command-line arguments
- Produces: Interactive chat loop (`super-dragon chat`) and training command (`super-dragon train --data <path>`)

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn test_chat_command() {
    let model = Model::new(4, 32, 4);
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let state = TrainingState::new(model, tokenizer);
    let response = state.chat("hello");
    assert_eq!(response, "hello");
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test tests/cli.rs::test_chat_command -v`
Expected: FAIL with "chat not implemented"

- [ ] **Step 3: Implement `chat` method in `src/cli.rs`**

One line on the approach when the signature and the test leave a choice (simple loop with tokenizer and model).

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test tests/cli.rs::test_chat_command -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/cli.rs tests/cli.rs
git commit -m "add cli interface with chat and train commands"
```

### Task 5: Build and Test System

**Files:**
- Create: `Cargo.toml` (if not exists)
- Test: `cargo test`

**Interfaces:**
- Consumes: All previous modules
- Produces: Compilable binary `super-dragon`

- [ ] **Step 1: Build the project**

Run: `cargo build --release`
Expected: Compiles without errors

- [ ] **Step 2: Run unit tests**

Run: `cargo test`
Expected: All tests pass

- [ ] **Step 3: Commit**

```bash
git add Cargo.toml
git commit -m "add build system and final test suite"
```

### Global Notes

- All files must be placed under `/data/super-dragon/` in the instabox `rey` VM.
- Use `memmap2` for SSD/HDD weight storage to avoid RAM bloat.
- Tokenizer must be byte-level BPE (4k-8k vocab) for token efficiency.
- Model weights must be quantized to q4/q8 to fit 75-128 MB vRAM.
- No GPU dependency; GPU support via optional flag (not implemented in v1).
- All tests must pass in CI before commit.

---
I have created the implementation plan. Please review it and confirm the execution approach (Subagent-driven or Native) so we can begin implementing.