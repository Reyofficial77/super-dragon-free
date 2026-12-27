//! CLI interface: chat helper, train wrapper, and clap command definitions.
//!
//! Commands:
//! - `super-dragon chat --input <text>` — generate a chat response.
//! - `super-dragon train --data <path>` — train on data from file.

use clap::{Parser, Subcommand};

use crate::model;
use crate::model::Model;
use crate::tokenizer::Tokenizer;
use crate::training::{TrainResult, TrainingState};

/// Default maximum generation token budget.
const GENERATE_TOKEN_BUDGET: usize = 16;

/// Model dimensions, configurable via CLI flags or `SD_LAYERS`/`SD_DIM`/
/// `SD_HEADS` environment variables so the load is not tied to any single
/// component (CPU-first; defaults target ~548 Juta parameters).
#[derive(clap::Args, Debug, Clone)]
pub struct ModelArgs {
    #[arg(long, help = "Number of transformer layers (env: SD_LAYERS)")]
    pub layers: Option<usize>,
    #[arg(long, help = "Model hidden dimension (env: SD_DIM)")]
    pub dim: Option<usize>,
    #[arg(long, help = "Number of attention heads (env: SD_HEADS)")]
    pub heads: Option<usize>,
}

/// Resolve model dimensions from CLI flags, then env vars
/// (`SD_LAYERS`/`SD_DIM`/`SD_HEADS`), then compiled-in defaults.
fn env_or_default(name: &str, def: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(def)
}

/// Resolve model dimensions from CLI flags, falling back to env vars and
/// then compiled-in defaults. Reports parameter count up front.
pub fn model_config(cli: &Cli) -> (usize, usize, usize) {
    let layers = cli.model_args.layers.unwrap_or_else(|| env_or_default("SD_LAYERS", model::DEFAULT_LAYERS));
    let dim = cli.model_args.dim.unwrap_or_else(|| env_or_default("SD_DIM", model::DEFAULT_DIM));
    let heads = cli.model_args.heads.unwrap_or_else(|| env_or_default("SD_HEADS", model::DEFAULT_HEADS));
    assert!(dim % heads == 0, "d_model must be divisible by n_heads");
    (layers, dim, heads)
}

/// Generate a response for `input` via `TrainingState::generate` (small default
/// budget) and never return an empty string.
pub fn chat(state: &mut TrainingState, input: &str) -> String {
    let prompt = if input.is_empty() { " " } else { input };
    let reply = state.generate(prompt, GENERATE_TOKEN_BUDGET);
    if reply.is_empty() {
        String::from(" ")
    } else {
        reply
    }
}

/// Train `model` on `data` for one step and return the resulting loss.
pub fn train_command(model: Model, tokenizer: Tokenizer, data: &str) -> TrainResult {
    let mut state = TrainingState::new(model, tokenizer);
    state.train_step(data)
}

/// Top-level CLI: `super-dragon <chat|train> ...`.
#[derive(Parser)]
#[command(name = "super-dragon", version, about = "Minimal AI model CLI")]
pub struct Cli {
    #[command(flatten)]
    pub model_args: ModelArgs,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Chat with the model. With `--input` it answers once; without it, it
    /// drops into an interactive REPL (like `ollama run`).
    Chat {
        /// Input text to generate a response for.
        #[arg(long)]
        input: Option<String>,
    },
    /// Train the model on a data file.
    Train {
        /// Path to the training data file.
        #[arg(long)]
        data: String,
    },
}
pub fn chat_repl(state: &mut TrainingState) -> ! {
    use std::io::{BufRead, Write};
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    loop {
        print!(">>> ");
        stdout.flush().ok();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break, // EOF (Ctrl-D)
            Ok(_) => {}
            Err(_) => break,
        }
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        match input {
            "/bye" | "bye" | "quit" | "exit" => break,
            _ => println!("{}", chat(state, input)),
        }
    }
    std::process::exit(0);
}