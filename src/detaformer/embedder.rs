use tch::nn::{self, Module};

use super::commons::generate_init;

fn create_config() -> nn::EmbeddingConfig {
    nn::EmbeddingConfig {
        sparse: false,
        scale_grad_by_freq: false,
        padding_idx: 0,
        ws_init: generate_init(),
    }
}

pub fn create_embedder_module(
    vs: &nn::Path,
    embedding_dimension: i64,
    size_of_vocabulary: i64,
    size_of_context_window: i64,
    training_device: tch::Device,
) -> impl nn::Module {
    let config = create_config();
    let d = embedding_dimension;
    let v = size_of_vocabulary;
    let c = size_of_context_window;

    let vocabulary_vd = nn::embedding(vs, v, d, config);
    let position_encoding_cs = nn::embedding(vs, c, d, config);

    nn::func(move |x_bc: &tch::Tensor| {
        let indexes = tch::Tensor::arange(x_bc.size()[1], (tch::Kind::Int, training_device));
        vocabulary_vd.forward(&x_bc) + position_encoding_cs.forward(&indexes)
    })
}

#[cfg(test)]
mod test {
    use tch::{
        nn::{self, Module},
        Device, Kind, Tensor,
    };

    use super::*;

    #[test]
    pub fn test_layer() {
        let vs = nn::VarStore::new(Device::Cpu);
        let vs_path = &vs.root();

        let b = 10;
        let c = 5;
        let d = 4;

        let input_bc = Tensor::randint(50, &[b, c], (Kind::Int, Device::Cpu));
        let layer = create_embedder_module(vs_path, d, 50, c, Device::Cpu);
        let output_bcd = layer.forward(&input_bc);

        debug_assert!(output_bcd.size() == vec![b, c, d]);
    }
}
