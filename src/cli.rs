//! CLI interface: chat helper, train wrapper, and clap command definitions.
//!
//! Commands:
//! - `super-dragon chat --input <text>` — generate a chat response.
//! - `super-dragon train --data <path>` — train on data from file.

use clap::{Parser, Subcommand};

use crate::model::Model;
use crate::tokenizer::Tokenizer;
use crate::training::{TrainResult, TrainingState};

/// Default maximum generation token budget.
const GENERATE_TOKEN_BUDGET: usize = 16;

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
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Subcommand)]
pub enum Command {
    /// Chat with the model.
    Chat {
        /// Input text to generate a response for.
        #[arg(long)]
        input: String,
    },
    /// Train the model on a data file.
    Train {
        /// Path to the training data file.
        #[arg(long)]
        data: String,
    },
}

// Task 3 owns `TrainingState::generate` per the LAPORAN contract but has not
// landed it yet; this inherent stub keeps Task 4 compiling. Remove it as soon
// as Task 3 adds the real greedy-decoding `generate` (two inherent methods
// with the same name will not compile).
// shortcut: echo stub, remove when Task 3 supplies TrainingState::generate.
impl TrainingState {
    pub fn generate(&self, prompt: &str, _max_tokens: usize) -> String {
        prompt.to_string()
    }
}