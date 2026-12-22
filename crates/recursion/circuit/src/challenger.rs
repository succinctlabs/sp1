use std::marker::PhantomData;

use slop_algebra::AbstractField;
use slop_bls12_381::{Bls12381Fr, OUTER_CHALLENGER_RATE, OUTER_DIGEST_SIZE};
use slop_challenger::DuplexChallenger;
use slop_multilinear::Point;
use slop_symmetric::CryptographicPermutation;
use sp1_primitives::{SP1ExtensionField, SP1Field};
use sp1_recursion_compiler::{
    circuit::CircuitV2Builder,
    ir::{DslIr, Var},
    prelude::{Builder, Ext, Felt},
};
use sp1_recursion_executor::{HASH_RATE, NUM_BITS, PERMUTATION_WIDTH};

use crate::CircuitConfig;

// Constants for the Multifield challenger.
pub const POSEIDON_2_BB_RATE: usize = 16;
pub trait CanCopyChallenger<C: CircuitConfig> {
    fn copy(&self, builder: &mut Builder<C>) -> Self;
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpongeChallengerShape {
    pub input_buffer_len: usize,
    pub output_buffer_len: usize,
}

/// Reference: [p3_challenger::CanObserve].
pub trait CanObserveVariable<C: CircuitConfig, V> {
    fn observe(&mut self, builder: &mut Builder<C>, value: V);

    fn observe_slice(&mut self, builder: &mut Builder<C>, values: impl IntoIterator<Item = V>) {
        for value in values {
            self.observe(builder, value);
        }
    }
}

pub trait CanSampleVariable<C: CircuitConfig, V> {
    fn sample(&mut self, builder: &mut Builder<C>) -> V;
}

/// Reference: [p3_challenger::FieldChallenger].
pub trait FieldChallengerVariable<C: CircuitConfig, Bit>:
    CanObserveVariable<C, Felt<SP1Field>>
    + CanSampleVariable<C, Felt<SP1Field>>
    + CanSampleBitsVariable<C, Bit>
{
    fn sample_ext(&mut self, builder: &mut Builder<C>) -> Ext<SP1Field, SP1ExtensionField>;

    fn check_witness(&mut self, builder: &mut Builder<C>, nb_bits: usize, witness: Felt<SP1Field>);

    fn duplexing(&mut self, builder: &mut Builder<C>);

    fn sample_point(
        &mut self,
        builder: &mut Builder<C>,
        dimension: u32,
    ) -> Point<Ext<SP1Field, SP1ExtensionField>> {
        (0..dimension).map(|_| self.sample_ext(builder)).collect()
    }

    fn observe_variable_length_slice(
        &mut self,
        builder: &mut Builder<C>,
        values: &[Felt<SP1Field>],
    ) {
        let len = values.len();
        let len_felt = builder.constant(SP1Field::from_canonical_usize(len));
        self.observe(builder, len_felt);
        self.observe_slice(builder, values.iter().cloned());
    }

    fn observe_ext_element(
        &mut self,
        builder: &mut Builder<C>,
        element: Ext<SP1Field, SP1ExtensionField>,
    ) where
        C: CircuitConfig,
    {
        let felts = C::ext2felt(builder, element);
        self.observe_slice(builder, felts);
    }

    fn observe_ext_element_slice(
        &mut self,
        builder: &mut Builder<C>,
        elements: &[Ext<SP1Field, SP1ExtensionField>],
    ) where
        C: CircuitConfig,
    {
        for &element in elements {
            self.observe_ext_element(builder, element);
        }
    }

    fn observe_variable_length_extension_slice(
        &mut self,
        builder: &mut Builder<C>,
        elements: &[Ext<SP1Field, SP1ExtensionField>],
    ) where
        C: CircuitConfig,
    {
        let len = elements.len();
        let len_felt = builder.constant(SP1Field::from_canonical_usize(len));
        self.observe(builder, len_felt);
        self.observe_ext_element_slice(builder, elements);
    }
}

pub trait CanSampleBitsVariable<C: CircuitConfig, V> {
    fn sample_bits(&mut self, builder: &mut Builder<C>, nb_bits: usize) -> Vec<V>;
}

/// Reference: [p3_challenger::DuplexChallenger]
#[derive(Clone, Debug)]
pub struct DuplexChallengerVariable<C: CircuitConfig> {
    pub sponge_state: [Felt<SP1Field>; PERMUTATION_WIDTH],
    pub input_buffer: Vec<Felt<SP1Field>>,
    pub output_buffer: Vec<Felt<SP1Field>>,
    pub marker: PhantomData<C>,
}

impl<C: CircuitConfig> DuplexChallengerVariable<C> {
    /// Creates a new duplex challenger with the default state.
    pub fn new(builder: &mut Builder<C>) -> Self {
        DuplexChallengerVariable::<C> {
            sponge_state: core::array::from_fn(|_| builder.eval(SP1Field::zero())),
            input_buffer: vec![],
            output_buffer: vec![],
            marker: PhantomData,
        }
    }

    /// Creates a new challenger variable with the same state as an existing challenger.
    pub fn from_challenger<P: CryptographicPermutation<[SP1Field; PERMUTATION_WIDTH]>>(
        builder: &mut Builder<C>,
        challenger: &DuplexChallenger<SP1Field, P, PERMUTATION_WIDTH, HASH_RATE>,
    ) -> Self {
        let sponge_state = challenger.sponge_state.map(|x| builder.eval(x));
        let input_buffer = challenger.input_buffer.iter().map(|x| builder.eval(*x)).collect();
        let output_buffer = challenger.output_buffer.iter().map(|x| builder.eval(*x)).collect();
        DuplexChallengerVariable::<C> {
            sponge_state,
            input_buffer,
            output_buffer,
            marker: PhantomData,
        }
    }

    /// Creates a new challenger with the same state as an existing challenger.
    pub fn copy(&self, builder: &mut Builder<C>) -> Self {
        let DuplexChallengerVariable { sponge_state, input_buffer, output_buffer, marker: _ } =
            self;
        let sponge_state = sponge_state.map(|x| builder.eval(x));
        let mut copy_vec = |v: &Vec<Felt<SP1Field>>| v.iter().map(|x| builder.eval(*x)).collect();
        DuplexChallengerVariable::<C> {
            sponge_state,
            input_buffer: copy_vec(input_buffer),
            output_buffer: copy_vec(output_buffer),
            marker: PhantomData,
        }
    }

    fn observe(&mut self, builder: &mut Builder<C>, value: Felt<SP1Field>) {
        self.output_buffer.clear();

        self.input_buffer.push(value);

        if self.input_buffer.len() == HASH_RATE {
            self.duplexing(builder);
        }
    }

    fn sample(&mut self, builder: &mut Builder<C>) -> Felt<SP1Field> {
        if !self.input_buffer.is_empty() || self.output_buffer.is_empty() {
            self.duplexing(builder);
        }

        self.output_buffer.pop().expect("output buffer should be non-empty")
    }

    fn sample_bits(&mut self, builder: &mut Builder<C>, nb_bits: usize) -> Vec<Felt<SP1Field>> {
        assert!(nb_bits <= NUM_BITS);
        let rand_f = self.sample(builder);
        let mut rand_f_bits = builder.num2bits_v2_f(rand_f, NUM_BITS);
        rand_f_bits.truncate(nb_bits);
        rand_f_bits
    }
}

impl<C: CircuitConfig> CanCopyChallenger<C> for DuplexChallengerVariable<C> {
    fn copy(&self, builder: &mut Builder<C>) -> Self {
        DuplexChallengerVariable::copy(self, builder)
    }
}

impl<C: CircuitConfig> CanObserveVariable<C, Felt<SP1Field>> for DuplexChallengerVariable<C> {
    fn observe(&mut self, builder: &mut Builder<C>, value: Felt<SP1Field>) {
        DuplexChallengerVariable::observe(self, builder, value);
    }
}

impl<C: CircuitConfig, const N: usize> CanObserveVariable<C, [Felt<SP1Field>; N]>
    for DuplexChallengerVariable<C>
{
    fn observe(&mut self, builder: &mut Builder<C>, values: [Felt<SP1Field>; N]) {
        for value in values {
            self.observe(builder, value);
        }
    }
}

impl<C: CircuitConfig> CanSampleVariable<C, Felt<SP1Field>> for DuplexChallengerVariable<C> {
    fn sample(&mut self, builder: &mut Builder<C>) -> Felt<SP1Field> {
        DuplexChallengerVariable::sample(self, builder)
    }
}

impl<C: CircuitConfig> CanSampleBitsVariable<C, Felt<SP1Field>> for DuplexChallengerVariable<C> {
    fn sample_bits(&mut self, builder: &mut Builder<C>, nb_bits: usize) -> Vec<Felt<SP1Field>> {
        DuplexChallengerVariable::sample_bits(self, builder, nb_bits)
    }
}

impl<C: CircuitConfig> FieldChallengerVariable<C, Felt<SP1Field>> for DuplexChallengerVariable<C> {
    fn sample_ext(&mut self, builder: &mut Builder<C>) -> Ext<SP1Field, SP1ExtensionField> {
        let a = self.sample(builder);
        let b = self.sample(builder);
        let c = self.sample(builder);
        let d = self.sample(builder);
        builder.ext_from_base_slice(&[a, b, c, d])
    }

    fn check_witness(&mut self, builder: &mut Builder<C>, nb_bits: usize, witness: Felt<SP1Field>) {
        self.observe(builder, witness);
        let element_bits = self.sample_bits(builder, nb_bits);
        for bit in element_bits {
            builder.assert_felt_eq(bit, SP1Field::zero());
        }
    }

    fn duplexing(&mut self, builder: &mut Builder<C>) {
        assert!(self.input_buffer.len() <= HASH_RATE);

        self.sponge_state[0..self.input_buffer.len()].copy_from_slice(self.input_buffer.as_slice());
        self.input_buffer.clear();

        self.sponge_state = C::poseidon2_permute_v2(builder, self.sponge_state);

        self.output_buffer.clear();
        self.output_buffer.extend_from_slice(&self.sponge_state[0..HASH_RATE]);
    }
}

#[derive(Clone)]
pub struct MultiField32ChallengerVariable<C: CircuitConfig> {
    sponge_state: [Var<C::N>; 3],
    input_buffer: Vec<Felt<SP1Field>>,
    output_buffer: Vec<Felt<SP1Field>>,
    /// Number of rate words left to split, starting from the end of the rate.
    remaining_words: usize,
}

impl<C: CircuitConfig> MultiField32ChallengerVariable<C> {
    // Eight 31-bit KoalaBear elements fit in one BLS12-381 scalar.
    const ABSORB_LIMBS: usize = 8;

    pub fn new(builder: &mut Builder<C>) -> Self
    where
        C: CircuitConfig<N = Bls12381Fr>,
    {
        Self {
            sponge_state: core::array::from_fn(|_| builder.eval(C::N::zero())),
            input_buffer: vec![],
            output_buffer: vec![],
            remaining_words: 0,
        }
    }

    pub fn duplexing(&mut self, builder: &mut Builder<C>) {
        // The program's observe calls fix this count at circuit construction.
        // The buffer contains wire handles, so even a zero witness counts.
        let count = self.input_buffer.len();
        assert!(count <= Self::ABSORB_LIMBS * OUTER_CHALLENGER_RATE);
        for (i, chunk) in self.input_buffer.chunks(Self::ABSORB_LIMBS).enumerate() {
            self.sponge_state[i] = reduce_31(builder, chunk);
        }
        self.input_buffer.clear();
        self.permute(builder, count.div_ceil(Self::ABSORB_LIMBS), count);
    }

    fn permute(&mut self, builder: &mut Builder<C>, words: usize, count: usize) {
        // Empty squeezes retain the entire rate. Absorbs zero the unused
        // rate and tag the capacity with the number of logical inputs.
        if count != 0 {
            for slot in &mut self.sponge_state[words..OUTER_CHALLENGER_RATE] {
                *slot = builder.eval(C::N::zero());
            }
            let capacity = &mut self.sponge_state[OUTER_CHALLENGER_RATE];
            builder.assign(*capacity, *capacity + C::N::from_canonical_usize(count));
        }
        builder.push_op(DslIr::CircuitPoseidon2Permute(self.sponge_state));
        self.output_buffer.clear();
        self.remaining_words = OUTER_CHALLENGER_RATE;
    }

    pub fn observe(&mut self, builder: &mut Builder<C>, value: Felt<SP1Field>) {
        self.output_buffer.clear();
        self.remaining_words = 0;
        self.input_buffer.push(value);
        if self.input_buffer.len() == Self::ABSORB_LIMBS * OUTER_CHALLENGER_RATE {
            self.duplexing(builder);
        }
    }

    pub fn observe_commitment(
        &mut self,
        builder: &mut Builder<C>,
        value: [Var<C::N>; OUTER_DIGEST_SIZE],
    ) {
        if !self.input_buffer.is_empty() {
            self.duplexing(builder);
        }
        // SP1 commitments always occupy one rate word. Only the word is a
        // circuit variable. The length tag is fixed by the digest type.
        let [word] = value;
        // The permutation writes in place. Keep the original digest intact.
        self.sponge_state[0] = builder.eval(word);
        self.permute(builder, OUTER_DIGEST_SIZE, OUTER_DIGEST_SIZE);
    }

    pub fn sample(&mut self, builder: &mut Builder<C>) -> Felt<SP1Field> {
        if self.output_buffer.is_empty() {
            if self.remaining_words == 0 {
                self.duplexing(builder);
            }
            // Split only words that are sampled. Observing new input discards
            // the rest without paying any decomposition constraints.
            self.remaining_words -= 1;
            let word = self.sponge_state[self.remaining_words];
            let limbs = core::array::from_fn(|_| builder.uninit());
            builder.push_op(DslIr::CircuitSqueezeKoalaBear(word, limbs));
            self.output_buffer.extend(limbs);
        }
        self.output_buffer.pop().expect("output buffer should be non-empty")
    }

    pub fn sample_ext(&mut self, builder: &mut Builder<C>) -> Ext<SP1Field, SP1ExtensionField> {
        let a = self.sample(builder);
        let b = self.sample(builder);
        let c = self.sample(builder);
        let d = self.sample(builder);
        builder.felts2ext(&[a, b, c, d])
    }

    pub fn sample_bits(&mut self, builder: &mut Builder<C>, bits: usize) -> Vec<Var<C::N>> {
        assert!(bits < NUM_BITS);
        let rand_f = self.sample(builder);
        builder.num2bits_f_circuit(rand_f)[0..bits].to_vec()
    }

    pub fn check_witness(
        &mut self,
        builder: &mut Builder<C>,
        bits: usize,
        witness: Felt<SP1Field>,
    ) {
        if bits == 0 {
            return;
        }
        self.observe(builder, witness);
        let element = self.sample_bits(builder, bits);
        for bit in element {
            builder.assert_var_eq(bit, C::N::from_canonical_usize(0));
        }
    }
}

impl<C: CircuitConfig> CanCopyChallenger<C> for MultiField32ChallengerVariable<C> {
    /// Creates a new challenger with the same state as an existing challenger.
    fn copy(&self, builder: &mut Builder<C>) -> Self {
        Self {
            sponge_state: self.sponge_state.map(|x| builder.eval(x)),
            input_buffer: self.input_buffer.iter().map(|x| builder.eval(*x)).collect(),
            output_buffer: self.output_buffer.iter().map(|x| builder.eval(*x)).collect(),
            remaining_words: self.remaining_words,
        }
    }
}

impl<C: CircuitConfig> CanObserveVariable<C, Felt<SP1Field>> for MultiField32ChallengerVariable<C> {
    fn observe(&mut self, builder: &mut Builder<C>, value: Felt<SP1Field>) {
        MultiField32ChallengerVariable::observe(self, builder, value);
    }
}

impl<C: CircuitConfig> CanObserveVariable<C, [Var<C::N>; OUTER_DIGEST_SIZE]>
    for MultiField32ChallengerVariable<C>
{
    fn observe(&mut self, builder: &mut Builder<C>, value: [Var<C::N>; OUTER_DIGEST_SIZE]) {
        self.observe_commitment(builder, value)
    }
}

impl<C: CircuitConfig> CanObserveVariable<C, Var<C::N>> for MultiField32ChallengerVariable<C> {
    fn observe(&mut self, builder: &mut Builder<C>, value: Var<C::N>) {
        self.observe_commitment(builder, [value])
    }
}

impl<C: CircuitConfig> CanSampleVariable<C, Felt<SP1Field>> for MultiField32ChallengerVariable<C> {
    fn sample(&mut self, builder: &mut Builder<C>) -> Felt<SP1Field> {
        MultiField32ChallengerVariable::sample(self, builder)
    }
}

impl<C: CircuitConfig> CanSampleBitsVariable<C, Var<C::N>> for MultiField32ChallengerVariable<C> {
    fn sample_bits(&mut self, builder: &mut Builder<C>, bits: usize) -> Vec<Var<C::N>> {
        MultiField32ChallengerVariable::sample_bits(self, builder, bits)
    }
}

impl<C: CircuitConfig> FieldChallengerVariable<C, Var<C::N>> for MultiField32ChallengerVariable<C> {
    fn sample_ext(&mut self, builder: &mut Builder<C>) -> Ext<SP1Field, SP1ExtensionField> {
        MultiField32ChallengerVariable::sample_ext(self, builder)
    }

    fn check_witness(&mut self, builder: &mut Builder<C>, bits: usize, witness: Felt<SP1Field>) {
        MultiField32ChallengerVariable::check_witness(self, builder, bits, witness);
    }

    fn duplexing(&mut self, builder: &mut Builder<C>) {
        MultiField32ChallengerVariable::duplexing(self, builder);
    }
}

pub fn reduce_31<C: CircuitConfig>(builder: &mut Builder<C>, vals: &[Felt<SP1Field>]) -> Var<C::N> {
    let mut power = C::N::one();
    let result: Var<C::N> = builder.eval(C::N::zero());
    for val in vals.iter() {
        let val = builder.felt2var_circuit(*val);
        builder.assign(result, result + val * power);
        power *= C::N::from_canonical_u64(1u64 << 31);
    }
    result
}

#[cfg(test)]
pub(crate) mod tests {
    #![allow(clippy::print_stdout)]

    use std::marker::PhantomData;

    use crate::{
        challenger::{CanCopyChallenger, MultiField32ChallengerVariable},
        hash::{FieldHasherVariable, BLS12_381_DIGEST_SIZE},
        witness::OuterWitness,
    };
    use slop_algebra::AbstractField;

    use slop_bls12_381::Bls12381Fr;
    use slop_challenger::{
        CanObserve, CanSample, CanSampleBits, DuplexChallenger, FieldChallenger,
        GrindingChallenger, IopCtx,
    };

    use slop_symmetric::{CryptographicHasher, Hash, PseudoCompressionFunction};
    use sp1_hypercube::inner_perm;
    use sp1_primitives::{SP1Field, SP1GlobalContext, SP1OuterGlobalContext, SP1Perm};
    use sp1_recursion_compiler::{
        circuit::{AsmBuilder, AsmCompiler, AsmConfig},
        config::OuterConfig,
        constraints::ConstraintCompiler,
        ir::{Builder, Config, DslIr, Ext, ExtConst, Felt, Var},
    };
    use sp1_recursion_gnark_ffi::PlonkBls12381Prover;
    use sp1_recursion_machine::test::run_recursion_test_machines;

    use crate::challenger::{DuplexChallengerVariable, FieldChallengerVariable};

    type GC = SP1GlobalContext;
    type C = OuterConfig;
    type F = <GC as IopCtx>::F;
    type EF = <GC as IopCtx>::EF;

    #[tokio::test]
    #[allow(clippy::uninlined_format_args)]
    async fn test_compiler_challenger() {
        let default_perm = inner_perm();
        let mut challenger =
            DuplexChallenger::<SP1Field, SP1Perm, 16, 8>::new(default_perm.clone());
        challenger.observe(F::one());
        challenger.observe(F::two());
        challenger.observe(F::two());
        challenger.observe(F::two());
        let result: F = challenger.sample();
        println!("expected result: {result}");
        let result_ef: EF = challenger.sample_ext_element();
        println!("expected result_ef: {result_ef}");

        let mut builder = AsmBuilder::default();

        let mut challenger = DuplexChallengerVariable::<AsmConfig> {
            sponge_state: core::array::from_fn(|_| builder.eval(SP1Field::zero())),
            input_buffer: vec![],
            output_buffer: vec![],
            marker: PhantomData,
        };
        let one: Felt<_> = builder.eval(F::one());
        let two: Felt<_> = builder.eval(F::two());

        challenger.observe(&mut builder, one);
        challenger.observe(&mut builder, two);
        challenger.observe(&mut builder, two);
        challenger.observe(&mut builder, two);
        let element = challenger.sample(&mut builder);
        let element_ef = challenger.sample_ext(&mut builder);

        let expected_result: Felt<_> = builder.eval(result);
        let expected_result_ef: Ext<_, _> = builder.eval(result_ef.cons());
        builder.print_f(element);
        builder.assert_felt_eq(expected_result, element);
        builder.print_e(element_ef);
        builder.assert_ext_eq(expected_result_ef, element_ef);

        let block = builder.into_root_block();
        let mut compiler = AsmCompiler::default();
        let program = compiler.compile_inner(block).validate().unwrap();

        let witness_stream = Vec::new();
        run_recursion_test_machines(program.clone(), witness_stream).await;
    }

    #[test]
    fn outer_absorb_tags_are_immediate_constants() {
        let mut builder = Builder::<C>::default();
        let mut challenger = MultiField32ChallengerVariable::new(&mut builder);
        let capacity = challenger.sponge_state[slop_bls12_381::OUTER_CHALLENGER_RATE];

        // Build the entire schedule before supplying any witness values.
        for _ in 0..19 {
            let scalar = builder.witness_felt();
            challenger.observe(&mut builder, scalar);
        }
        let digest = builder.witness_var();
        challenger.observe_commitment(&mut builder, [digest]);
        for _ in 0..15 {
            challenger.sample(&mut builder);
        }

        // Full batch, partial batch, native digest, then an untagged squeeze.
        let mut tags = Vec::new();
        let mut tag = None;
        for op in builder.into_operations() {
            match op {
                DslIr::AddVI(_, src, value) if src == capacity => tag = Some(value),
                DslIr::CircuitPoseidon2Permute(_) => tags.push(tag.take()),
                _ => {}
            }
        }
        assert_eq!(
            tags,
            [Some(16), Some(3), Some(1), None].map(|n| n.map(Bls12381Fr::from_canonical_u32))
        );
    }

    #[test]
    fn test_challenger_outer() {
        let mut native = SP1OuterGlobalContext::default_challenger();
        let mut builder = Builder::<C>::default();
        let mut circuit = MultiField32ChallengerVariable::new(&mut builder);
        let mut witness = OuterWitness::<C>::default();

        // One full absorb followed by a partial batch with a trailing zero.
        for x in (0..16).map(F::from_canonical_u32).chain([F::neg_one(), F::one(), F::zero()]) {
            native.observe(x);
            witness.felts.push(x);
            let value = builder.witness_felt();
            circuit.observe(&mut builder, value);
        }
        let digest = Bls12381Fr::neg_one();
        native.observe(Hash::from([digest]));
        witness.vars.push(digest);
        let word = builder.witness_var();
        circuit.observe_commitment(&mut builder, [word]);
        builder.assert_var_eq(word, digest);

        // Independently computed from the width-3 Poseidon2 constants and
        // integer base-p division. Cross both rate words and an empty squeeze.
        let expected = [
            700784764, 995759064, 1049934216, 28190119, 1444548513, 964245046, 1608165131,
            662116330, 1695018683, 492394523, 1316756962, 857007156, 257050080, 346675802,
            773857882,
        ];
        for (i, expected) in expected.into_iter().enumerate() {
            if i == 3 {
                circuit = circuit.copy(&mut builder);
            }
            let value: F = native.sample();
            assert_eq!(value, F::from_canonical_u32(expected));
            let sampled = circuit.sample(&mut builder);
            builder.assert_felt_eq(sampled, value);
        }

        // Discard unused digits, then check the extension and bit samplers.
        assert!(native.check_witness(0, F::zero()));
        let zero = builder.eval(F::zero());
        circuit.check_witness(&mut builder, 0, zero);
        let pow = native.grind(4);
        let pow_var = builder.eval(pow);
        circuit.check_witness(&mut builder, 4, pow_var);
        let expected: EF = native.sample_ext_element();
        let ext = circuit.sample_ext(&mut builder);
        builder.assert_ext_eq(ext, expected.cons());
        let bits = native.sample_bits(30);
        for (i, bit) in circuit.sample_bits(&mut builder, 30).into_iter().enumerate() {
            builder.assert_var_eq(bit, Bls12381Fr::from_canonical_usize((bits >> i) & 1));
        }

        let constraints = ConstraintCompiler::<C>::default().emit(builder.into_operations());
        PlonkBls12381Prover::test::<C>(constraints, witness);
    }

    #[test]
    fn test_select_chain_digest() {
        type N = <C as Config>::N;

        let mut builder = Builder::<C>::default();

        let one: Var<_> = builder.eval(N::one());
        let two: Var<_> = builder.eval(N::two());

        let to_swap = [[one], [two]];
        let result = SP1OuterGlobalContext::select_chain_digest(&mut builder, one, to_swap);

        builder.assert_var_eq(result[0][0], two);
        builder.assert_var_eq(result[1][0], one);

        let mut backend = ConstraintCompiler::<C>::default();
        let constraints = backend.emit(builder.into_operations());
        let witness = OuterWitness::default();
        PlonkBls12381Prover::test::<C>(constraints, witness);
    }

    #[test]
    fn test_p2_hash() {
        let (hasher, _) = SP1OuterGlobalContext::default_hasher_and_compressor();

        let input: [SP1Field; 7] = [
            SP1Field::from_canonical_u32(0),
            SP1Field::from_canonical_u32(1),
            SP1Field::from_canonical_u32(2),
            SP1Field::from_canonical_u32(2),
            SP1Field::from_canonical_u32(2),
            SP1Field::from_canonical_u32(2),
            SP1Field::from_canonical_u32(2),
        ];
        let output: [Bls12381Fr; 1] = hasher.hash_iter(input);

        let mut builder = Builder::<C>::default();
        let a: Felt<_> = builder.eval(input[0]);
        let b: Felt<_> = builder.eval(input[1]);
        let c: Felt<_> = builder.eval(input[2]);
        let d: Felt<_> = builder.eval(input[3]);
        let e: Felt<_> = builder.eval(input[4]);
        let f: Felt<_> = builder.eval(input[5]);
        let g: Felt<_> = builder.eval(input[6]);
        let result = SP1OuterGlobalContext::hash(&mut builder, &[a, b, c, d, e, f, g]);

        builder.assert_var_eq(result[0], output[0]);

        let mut backend = ConstraintCompiler::<C>::default();
        let constraints = backend.emit(builder.into_operations());
        PlonkBls12381Prover::test::<C>(constraints.clone(), OuterWitness::default());
    }

    #[test]
    fn test_p2_compress() {
        type OuterDigestVariable = [Var<<C as Config>::N>; BLS12_381_DIGEST_SIZE];
        let (_, compressor) = SP1OuterGlobalContext::default_hasher_and_compressor();

        let a: [Bls12381Fr; 1] = [Bls12381Fr::two()];
        let b: [Bls12381Fr; 1] = [Bls12381Fr::two()];
        let gt = compressor.compress([a, b]);

        let mut builder = Builder::<C>::default();
        let a: OuterDigestVariable = [builder.eval(a[0])];
        let b: OuterDigestVariable = [builder.eval(b[0])];
        let result = SP1OuterGlobalContext::compress(&mut builder, [a, b]);
        builder.assert_var_eq(result[0], gt[0]);

        let mut backend = ConstraintCompiler::<C>::default();
        let constraints = backend.emit(builder.into_operations());
        PlonkBls12381Prover::test::<C>(constraints.clone(), OuterWitness::default());
    }
}
