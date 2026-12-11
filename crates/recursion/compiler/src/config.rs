use slop_bls12_381::Bls12381Fr;

use crate::{circuit::AsmConfig, prelude::Config};

pub type InnerConfig = AsmConfig;

#[derive(Clone, Default, Debug)]
pub struct OuterConfig;

impl Config for OuterConfig {
    type N = Bls12381Fr;
}
