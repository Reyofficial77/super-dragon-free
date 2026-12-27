use clap::Parser;
use super_dragon_free::cli::{self, Cli, Command};
use super_dragon_free::model::Model;
use super_dragon_free::tokenizer::{Tokenizer, Vocab};
use super_dragon_free::training::TrainingState;

fn main() {
    let cli = Cli::parse();
    let (layers, dim, heads) = cli::model_config(&cli);
    let model = Model::new(layers, dim, heads);
    eprintln!(
        "super-dragon: {} parameters ({}/{}/{} layers/dim/heads), CPU-first",
        model.param_count(),
        layers,
        dim,
        heads
    );
    match cli.command {
        Command::Chat { input } => {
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
            let tokenizer = Tokenizer::new(Vocab::Byte);
            let mut state = TrainingState::new(model, tokenizer);
            let result = state.train_step(&text);
            println!("loss: {}", result.loss);
        }
    }
}
