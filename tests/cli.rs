use super_dragon_free::cli::{chat, train_command, Cli, Command};
use super_dragon_free::model::Model;
use super_dragon_free::tokenizer::{Tokenizer, Vocab};
use super_dragon_free::training::TrainingState;

use clap::Parser;

fn state() -> TrainingState {
    TrainingState::new(Model::new(4, 32, 4), Tokenizer::new(Vocab::Byte))
}

#[test]
fn test_chat_returns_non_empty_string() {
    let mut s = state();
    assert!(!chat(&mut s, "hello").is_empty());
}

#[test]
fn test_chat_empty_input_non_empty() {
    let mut s = state();
    assert!(!chat(&mut s, "").is_empty());
}

#[test]
fn test_chat_unicode_prompt() {
    let mut s = state();
    assert!(!chat(&mut s, "héllo 世界 🐉").is_empty());
}

#[test]
fn test_train_command_loss_finite_positive() {
    let result = train_command(
        Model::new(4, 32, 4),
        Tokenizer::new(Vocab::Byte),
        "the dragon flies over the mountains and the sun sets",
    );
    assert!(result.loss.is_finite() && result.loss > 0.0, "loss={}", result.loss);
}

#[test]
fn test_cli_parses_chat_and_train() {
    let chat = Cli::parse_from(["super-dragon", "chat", "--input", "hi"]);
    assert!(matches!(chat.command, Command::Chat { input } if input == "hi"));
    let train = Cli::parse_from(["super-dragon", "train", "--data", "/data/corpus.txt"]);
    assert!(matches!(train.command, Command::Train { data } if data == "/data/corpus.txt"));
}