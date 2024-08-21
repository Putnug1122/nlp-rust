use tch::nn;

use super::commons::generate_init;

pub fn create_mlp(vs: &nn::Path, embedding_dimension: i64) -> impl nn::Module {
    let d = embedding_dimension;
    let q = embedding_dimension * 2;

    let projection_1dq = vs.var("projection_1dq", &[1, d, q], generate_init());
    let expansion_1qd = vs.var("expansion_1qd", &[1, q, d], generate_init());

    nn::func(move |input_bcd: &tch::Tensor| {
        let x_bcq = &input_bcd.matmul(&projection_1dq);
        let activation_bcq = x_bcq.gelu("none");
        activation_bcq.matmul(&expansion_1qd)
    })
}
