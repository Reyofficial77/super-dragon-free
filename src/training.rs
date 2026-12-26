//! Minimal training engine: one cross-entropy-style loss per `train_step`,
//! plus JSON checkpoints under `/data/super-dragon/checkpoints`.

use std::fs;
use std::io;
use std::path::PathBuf;

use super::model::Model;
use super::tokenizer::Tokenizer;

/// Preferred checkpoint root; falls back to system temp when not writable.
fn checkpoint_dir() -> PathBuf {
    let preferred = PathBuf::from("/data/super-dragon/checkpoints");
    if fs::create_dir_all(&preferred).is_ok() {
        return preferred;
    }
    std::env::temp_dir().join("super-dragon/checkpoints")
}

/// Result of a single training step.
pub struct TrainResult {
    pub loss: f32,
}

/// On-disk checkpoint metadata and weights (serde_json-serialised).
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq)]
pub struct Checkpoint {
    pub step: u64,
    pub loss: f32,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub weights: Vec<f32>,
}

/// Holds the model and tokenizer being trained.
pub struct TrainingState {
    model: Model,
    tokenizer: Tokenizer,
    step: u64,
    last_loss: f32,
}

impl TrainingState {
    pub fn new(model: Model, tokenizer: Tokenizer) -> Self {
        Self { model, tokenizer, step: 0, last_loss: 0.0 }
    }

    /// Restore or create a TrainingState from a checkpoint, using the given tokenizer.
    pub fn from_checkpoint(ckpt: Checkpoint, tokenizer: Tokenizer) -> Result<Self, String> {
        let mut model = Model::new(ckpt.n_layers, ckpt.d_model, ckpt.n_heads);
        model.load_weights(&ckpt.weights)?;
        Ok(Self {
            model,
            tokenizer,
            step: ckpt.step,
            last_loss: ckpt.loss,
        })
    }

    /// Greedy generation: feed the prompt once, then repeatedly predict the
    /// next byte via the argmax LM head and append it. Falls back to the
    /// prompt itself when generation yields nothing (keeps chat non-empty).
    pub fn generate(&self, prompt: &str, max_tokens: usize) -> String {
        if prompt.is_empty() || max_tokens == 0 {
            return prompt.to_string();
        }
        let mut ids: Vec<u32> = self.tokenizer.encode(prompt).ids().to_vec();
        let mut cache = crate::model::KVCache::new(self.model.n_layers(), 512);
        let mut out = Vec::new();
        for _ in 0..max_tokens {
            let next = self.model.forward_argmax(&crate::tokenizer::TokenStream::from_ids(ids.clone()), &mut cache);
            match next {
                Some(id) if (1..=255).contains(&id) => {
                    out.push(id as u8);
                    ids.push(id);
                }
                _ => break, // NUL (id 0) or empty stop marker
            }
        }
        if out.is_empty() {
            return prompt.to_string();
        }
        String::from_utf8_lossy(&out).into_owned()
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn model_mut(&mut self) -> &mut Model {
        &mut self.model
    }

    /// Mean next-token loss over `data`'s tokens. Fewer than two tokens has
    /// nothing to predict, so returns a small positive default (1.0).
    ///
    /// `Model::forward` yields one best logit per position, not a vocab
    /// distribution, so each position's loss is the binary negative
    /// log-likelihood `ln(1 + exp(-logit))` (lower when the model is confident).
    /// `shortcut: no full-vocab softmax or weight update yet; upgrade when
    /// Model exposes full logits`.
    pub fn train_step(&mut self, data: &str) -> TrainResult {
        let tokens = self.tokenizer.encode(data);
        let loss = if tokens.len() < 2 {
            1.0
        } else {
            let logits = self.model.forward(&tokens);
            let total: f32 = logits
                .iter()
                .map(|&l| (-l).clamp(-80.0, 80.0).exp().ln_1p())
                .sum();
            total / logits.len() as f32
        };
        self.step += 1;
        self.last_loss = loss;
        TrainResult { loss }
    }

    pub fn step(&self) -> u64 {
        self.step
    }

    pub fn last_loss(&self) -> f32 {
        self.last_loss
    }
}

/// Write `state`'s checkpoint to `<dir>/<name>.json`, creating the
/// directory when missing. Returns the written path.
pub fn save_checkpoint(state: &TrainingState, name: &str) -> io::Result<String> {
    let dir = checkpoint_dir();
    fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{name}.json"));
    let ckpt = Checkpoint {
        step: state.step,
        loss: state.last_loss,
        n_layers: state.model.n_layers(),
        d_model: state.model.d_model(),
        n_heads: state.model.n_heads(),
        weights: state.model.weights(),
    };
    fs::write(&path, serde_json::to_string(&ckpt)?)?;
    Ok(path.to_string_lossy().into_owned())
}

/// Read `<dir>/<name>.json`, or `None` when it does not exist.
pub fn load_checkpoint(name: &str) -> io::Result<Option<Checkpoint>> {
    let dir = checkpoint_dir();
    let path = dir.join(format!("{name}.json"));
    match fs::read_to_string(&path) {
        Ok(text) => Ok(Some(serde_json::from_str(&text)?)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Vocab;

    #[test]
    fn test_training_step() {
        let model = Model::new(4, 32, 4);
        let tokenizer = Tokenizer::new(Vocab::Byte);
        let mut state = TrainingState::new(model, tokenizer);
        let result = state.train_step("test data");
        assert!(result.loss.is_finite(), "loss must be finite");
        assert!(result.loss > 0.0, "loss must be positive");
    }

    #[test]
    fn test_single_token_default() {
        let model = Model::new(4, 32, 4);
        let tokenizer = Tokenizer::new(Vocab::Byte);
        let mut state = TrainingState::new(model, tokenizer);
        let result = state.train_step("a");
        assert_eq!(result.loss, 1.0);
    }

    #[test]
    fn test_checkpoint_weights_round_trip() {
        let model = Model::new(4, 32, 4);
        let tokenizer = Tokenizer::new(Vocab::Byte);
        let mut state = TrainingState::new(model, tokenizer);
        state.train_step("hello world");

        let path = save_checkpoint(&state, "test_weights_ckpt").unwrap();
        assert!(!path.is_empty());

        let loaded = load_checkpoint("test_weights_ckpt").unwrap().unwrap();
        assert_eq!(loaded.step, 1);
        assert_eq!(loaded.n_layers, 4);
        assert!(!loaded.weights.is_empty());

        let restored = TrainingState::from_checkpoint(loaded, Tokenizer::new(Vocab::Byte)).unwrap();
        assert_eq!(restored.step(), 1);
        assert_eq!(restored.model().weights(), state.model().weights());
    }
}
