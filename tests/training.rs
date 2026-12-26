use super_dragon_free::model::Model;
use super_dragon_free::tokenizer::{Tokenizer, Vocab};
use super_dragon_free::training::{TrainingState, save_checkpoint, load_checkpoint};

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
