use tch::nn::Module;

const DEFAULT_CEIL_MODE: bool = false;

const DEFAULT_COUNT_INCLUDE_PAD: bool = false;

const DEFAULT_DIVISOR_OVERRIDE: core::option::Option<i64> = None;

#[derive(Debug)]
pub struct AvgPooling {
    kernel_size: i64,
}

impl AvgPooling {
    pub fn new(kernel_size: i64) -> Self {
        AvgPooling { kernel_size }
    }
}

impl Module for AvgPooling {
    fn forward(&self, xs: &tch::Tensor) -> tch::Tensor {
        xs.avg_pool2d(
            self.kernel_size,
            1,
            self.kernel_size / 2,
            DEFAULT_CEIL_MODE,
            DEFAULT_COUNT_INCLUDE_PAD,
            DEFAULT_DIVISOR_OVERRIDE,
        ) - xs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::{Device, Kind, Tensor};

    #[test]
    fn test_avg_pooling_forward() {
        let kernel_size = 5;
        let pooling = AvgPooling::new(kernel_size);

        let b = 32;
        let c = 300;
        let d = 64;

        let x_bcd = Tensor::ones(&[b, c, d], (Kind::Float, Device::Cpu));
        let res = pooling.forward(&x_bcd);

        assert_eq!(res.size()[0], x_bcd.size()[0]);
        assert_eq!(res.size()[1], x_bcd.size()[1]);
        assert_eq!(res.size()[2], x_bcd.size()[2]);
    }
}
