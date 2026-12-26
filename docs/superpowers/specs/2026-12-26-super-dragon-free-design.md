# Design Document: Super Dragon Free (Rust AI Model & CLI on Instabox)

## 1. Intent and Why
Mas Rey wants to build and train an independent AI model named **super-dragon-free** entirely from scratch in Rust, hosted and trained on his instabox cloud VM (`rey`), with capabilities in research, coding, terminal assistance, and general conversation. Approach A (Minimal model + terminal CLI) is selected to fit the free instabox plan constraints (4 vCPU, 8 GB RAM, 20 GB persistent `/data` disk).

## 2. Goals, Non-Goals, and Anti-Goals
- **Goals:**
  - Build a lightweight transformer model or custom autoregressive language model in Rust from scratch (using crates like `candle` or pure tensor operations, or a clean modular architecture).
  - Provide a training pipeline that runs on instabox `rey` (storing weights and corpus under `/data` to keep `/` free).
  - Provide a clean terminal CLI (`super-dragon`) that allows Mas Rey to interact with the trained model over `instabox ssh`.
  - Keep code minimal, correct, and robust following Ponytail principles (no over-engineering).
- **Non-Goals:**
  - Web UI / browser frontend (reserved for future phases).
  - Heavy GPU-scale LLM training (since instabox `rey` is a free 4 vCPU / 8 GB CPU box without GPU).
- **Anti-Goals:**
  - Bloated dependencies or complex frameworks that exceed memory limits.

## 3. Constraints
- Instabox root disk (`/`) is 16 GB and tightly constrained; all cargo build caches, target directories, model weights, and datasets must be symlinked or placed under `/data` (e.g., `/data/cargo`, `/data/super-dragon`).
- Free plan: 4 vCPU, 8 GB RAM, 20 GB persistent `/data` disk.
- Model must be token-efficient: compact tokenizer (e.g. byte-level BPE, 4k-8k vocab), limited context window (512 tokens), and quantized KV cache. Must avoid GPU-heavy attention; prefer sliding-window or lightweight attention. Weights + optimizer cached on SSD/HDD, memory-mapped for training, with only essential tensors kept in RAM (<100 MB total).
- Target GPU vRAM: 512 MB total. Model must run on such GPU at 15-25% vRAM usage (i.e., 75-128 MB vRAM) — all remaining model components, KV cache, and optimizer state offloaded to CPU RAM or memory-mapped on SSD. CPU/SSD does the bulk of compute.
- No GPU dependency: code runs fully on CPU if no GPU present; GPU flag optional at runtime.
- Free plan: 4 vCPU, 8 GB RAM, 20 GB persistent `/data` disk.

## 4. Approaches & Rationale
- **Approach A (Selected):** Pure Rust custom Transformer / lightweight language model implementation using efficient tensor libraries or custom scalar/vector math, trained on text corpora, packaged as a CLI tool.
- **Why:** Full control, educational depth, zero external heavy ML black boxes, perfect for CPU training on instabox.

## 5. Architecture & Components
1. **Tokenizer:** Byte-level BPE (compact, 4k-8k vocab) implemented in Rust — token-efficient for both input and output, keeps KV cache small.
2. **Model Architecture:** Minimalist Transformer Decoder (Embedding, Grouped-Query Attention with sliding window, FeedForward, LayerNorm) — tiny parameter count (5-15M params) so quantized weights (q4/q8) fit well under 128 MB.
3. **Memory/Offload Strategy:** Weights memory-mapped from SSD/HDD; KV cache kept in CPU RAM (optionally int8-quantized); training/optimizer state streamed from disk. GPU (when present) holds only a small slice of active tensors, capped ≤128 MB.
4. **Training Engine:** Dataset loader, batcher, cross-entropy loss, AdamW optimizer loop, checkpointing to `/data/super-dragon/checkpoints` (resumable across instabox run-window pauses).
5. **CLI Interface:** Interactive chat loop (`super-dragon chat`) and training command (`super-dragon train --data <path>`).

## 6. What's Left to the Builder
- Implementing the model layers and training loop.
- Writing unit tests for tensor operations and transformer blocks.
- Setting up Cargo workspace configuration with target dir mapped to `/data`.
