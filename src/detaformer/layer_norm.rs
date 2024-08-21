use tch::{nn, nn::Module};

use super::commons::generate_init;

fn create_config() -> nn::LayerNormConfig {
    nn::LayerNormConfig {
        eps: 1e-5,
        elementwise_affine: true,
        ws_init: generate_init(),
        bs_init: generate_init(),
        cudnn_enabled: false,
    }
}

pub fn create_layer_norm(vs_path: &nn::Path, embedding_dimension: i64) -> impl Module {
    nn::layer_norm(vs_path, vec![embedding_dimension], create_config())
}
