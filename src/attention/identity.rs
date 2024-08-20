use tch::nn;

#[derive(Debug)]
pub struct Identity {}

impl Identity {
    pub fn new() -> Self {
        Identity {}
    }
}

impl nn::Module for Identity {
    fn forward(&self, xs: &tch::Tensor) -> tch::Tensor {
        xs.g_mul_scalar(1)
    }
}
