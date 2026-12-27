use super_dragon_free::model::Model;
use super_dragon_free::tokenizer::{Tokenizer, Vocab};
use super_dragon_free::training::{
    BinaryMeta, TrainingState, load_binary_weights, load_checkpoint, save_binary, save_checkpoint,
};

#[test]
fn test_binary_checkpoint_round_trip() {
    let model = Model::new(4, 32, 4);
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let mut state = TrainingState::new(model, tokenizer);
    state.train_step("hello world");

    let path = save_binary(&state, "test_bin_ckpt").unwrap();
    assert!(path.ends_with(".sdf"));

    let weights = load_binary_weights("test_bin_ckpt").unwrap().unwrap();
    assert_eq!(weights.len(), state.model().param_count());
    assert_eq!(weights, state.model().weights());

    let meta = BinaryMeta {
        step: state.step(),
        loss: state.last_loss(),
        n_layers: state.model().n_layers(),
        d_model: state.model().d_model(),
        n_heads: state.model().n_heads(),
    };
    let restored = TrainingState::from_binary(meta, weights, Tokenizer::new(Vocab::Byte)).unwrap();
    assert_eq!(restored.model().weights(), state.model().weights());
}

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
fn test_checkpoint_save_load() {
    let model = Model::new(4, 32, 4);
    let tokenizer = Tokenizer::new(Vocab::Byte);
    let mut state = TrainingState::new(model, tokenizer);
    state.train_step("hello world");
    
    let path = save_checkpoint(&state, "test_ckpt").unwrap();
    assert!(!path.is_empty());
    
    let loaded = load_checkpoint("test_ckpt").unwrap().unwrap();
    assert_eq!(loaded.step, 1);
    assert_eq!(loaded.n_layers, 4);
}
