use clap::Parser;
use super_dragon_free::cli::{self, Cli, Command};
use super_dragon_free::model::Model;
use super_dragon_free::tokenizer::{Tokenizer, Vocab};
use super_dragon_free::training::TrainingState;

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Command::Chat { input } => {
            let model = Model::new(4, 32, 4);
            let tokenizer = Tokenizer::new(Vocab::Byte);
            let mut state = TrainingState::new(model, tokenizer);
            match input {
                Some(input) => println!("{}", cli::chat(&mut state, &input)),
                None => cli::chat_repl(&mut state),
            }
        }
        Command::Train { data } => {
            let text = std::fs::read_to_string(&data).unwrap_or_else(|e| {
                eprintln!("failed to read training data {data}: {e}");
                std::process::exit(1);
            });
            let model = Model::new(4, 32, 4);
            let tokenizer = Tokenizer::new(Vocab::Byte);
            let result = cli::train_command(model, tokenizer, &text);
            println!("loss: {}", result.loss);
        }
    }
}
