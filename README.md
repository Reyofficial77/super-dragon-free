# super-dragon-free

Minimal AI language model built from scratch in **Rust**, running on instabox `rey` (4 vCPU / 8 GB RAM / 20 GB `/data` disk, free plan). No GPU dependency — CPU does the bulk of compute; weights and checkpoints live on disk under `/data`.

## What it is

A tiny decoder-only transformer (4 layers, d_model 32, 4 heads) with:

- **Byte-level tokenizer** — `encode`/`decode`, 256 vocab, round-trip safe
- **Grouped-query sliding-window attention** — bounded KV cache, linear cost in sequence length
- **Training engine** — `train_step`, `TrainResult`, JSON checkpoints with weights under `/data/super-dragon/checkpoints`
- **CLI** — `super-dragon chat --input <teks>` or interactive `super-dragon chat` (Ollama-style REPL), `super-dragon train --data <file>`

## Build & run

```bash
cargo build --release          # release binary at target/release/super-dragon
cargo test --offline           # 26/26 pass

# One-shot chat
./target/release/super-dragon chat --input "halo mas rey"

# Interactive REPL (type /bye to exit)
./target/release/super-dragon chat

# Train one step on a text file
./target/release/super-dragon train --data /data/corpus.txt
```

## Constraints honored

- Rust only, std + serde/serde_json/clap — no ML crates, no GPU
- Model ≤128 MB vRAM target (15–25% of 512 MB GPU); runs fully on CPU
- All artifacts under `/data`, never fill the 16 GB root disk
- Responds in Indonesian, addresses user as Mas Rey

## Branch flow

- `dev` — development branch (this one). All work lands here first.
- `master` — stable. PR `dev → master` only after `cargo test` is green.

See `LAPORAN.md` for the per-task execution report.
