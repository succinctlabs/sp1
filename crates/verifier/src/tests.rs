use crate::{error::Error, Groth16Error, PlonkError};
use bls12_381::G2Affine;
use rstest::rstest;
use serial_test::serial;
use slop_algebra::PrimeField;
use sp1_hypercube::{koalabears_to_bls12_381, MachineVerifyingKey, SP1PcsProofOuter, ShardProof};
use sp1_primitives::SP1OuterGlobalContext;
use sp1_sdk::{
    install::{try_build_groth16_artifacts_dir, try_build_plonk_artifacts_dir},
    CpuProver, Elf, HashableKey, ProveRequest, Prover, ProvingKey, SP1Stdin,
};
use test_artifacts::{
    FIBONACCI_BLAKE3_ELF, FIBONACCI_ELF, GROTH16_BLAKE3_ELF, GROTH16_ELF, PLONK_BLAKE3_ELF,
    PLONK_ELF,
};

#[test]
fn test_vk_root_bytes() {
    let root = koalabears_to_bls12_381(&crate::VerifierRecursionVks::default().root());
    let root_bytes = root.as_canonical_biguint().to_bytes_be();
    let mut expected = [0u8; 32];
    expected[32 - root_bytes.len()..].copy_from_slice(&root_bytes);

    assert_eq!(*crate::VK_ROOT_BYTES, expected);
}

const GROTH16_FIXTURE_PROOF: &[u8; 384] = include_bytes!("../tests/fixtures/groth16_proof.bin");
const GROTH16_FIXTURE_VK: &[u8] = include_bytes!("../tests/fixtures/groth16_vk.bin");
const PLONK_FIXTURE_PROOF: &[u8] = include_bytes!("../tests/fixtures/plonk_proof.bin");
const PLONK_FIXTURE_VK: &[u8] = include_bytes!("../tests/fixtures/plonk_vk.bin");

fn fixture_public_inputs() -> [[u8; 32]; 5] {
    let bytes32 = |s: &str| <[u8; 32]>::try_from(hex::decode(s).unwrap()).unwrap();
    let program_vkey_hash =
        bytes32("007060dbfebf63b4021307cec5fc2935d3c6c93d4c3328b7ee9b2cd2562b68eb");
    let committed_values_digest = crate::hash_public_inputs(&[55, 0, 0, 0, 89, 0, 0, 0]);
    let exit_code = [0; 32];
    let vk_root = bytes32("002f850ee998974d6cc00e50cd0814b098c05bfade466d28573240d057f25352");
    let proof_nonce = [0; 32];
    [program_vkey_hash, committed_values_digest, exit_code, vk_root, proof_nonce]
}

#[test]
fn test_groth16_verifies_gnark_fixture() {
    let mut public_inputs = fixture_public_inputs();
    crate::Groth16Verifier::verify_gnark_proof(
        GROTH16_FIXTURE_PROOF,
        &public_inputs,
        GROTH16_FIXTURE_VK,
    )
    .unwrap();

    public_inputs[1][31] ^= 1;
    let result = crate::Groth16Verifier::verify_gnark_proof(
        GROTH16_FIXTURE_PROOF,
        &public_inputs,
        GROTH16_FIXTURE_VK,
    );
    assert!(matches!(result, Err(Groth16Error::ProofVerificationFailed)));
}

#[test]
fn test_plonk_verifies_gnark_fixture() {
    let mut public_inputs = fixture_public_inputs();
    crate::PlonkVerifier::verify_gnark_proof(PLONK_FIXTURE_PROOF, &public_inputs, PLONK_FIXTURE_VK)
        .unwrap();

    public_inputs[1][31] ^= 1;
    let result = crate::PlonkVerifier::verify_gnark_proof(
        PLONK_FIXTURE_PROOF,
        &public_inputs,
        PLONK_FIXTURE_VK,
    );
    assert!(matches!(result, Err(PlonkError::PairingCheckFailed)));
}

#[test]
fn test_groth16_rejects_g1_point_outside_subgroup() {
    let mut order_three_point = [0u8; 96];
    order_three_point[95] = 2;
    let mut proof = *GROTH16_FIXTURE_PROOF;
    proof[..96].copy_from_slice(&order_three_point);

    #[cfg(feature = "ark")]
    assert!(crate::load_ark_proof_from_bytes(&proof).is_err());
    let result = crate::Groth16Verifier::verify_gnark_proof(
        &proof,
        &fixture_public_inputs(),
        GROTH16_FIXTURE_VK,
    );
    assert!(matches!(result, Err(Groth16Error::GeneralError(Error::InvalidPoint))));
}

#[test]
fn test_groth16_rejects_g2_point_outside_subgroup() {
    let point_on_twist = (0..=u8::MAX)
        .find_map(|x| {
            let mut compressed = [0u8; 96];
            compressed[0] = 0x80;
            compressed[95] = x;
            Option::<G2Affine>::from(G2Affine::from_compressed_unchecked(&compressed))
        })
        .unwrap();
    assert!(!bool::from(point_on_twist.is_torsion_free()));
    let mut proof = *GROTH16_FIXTURE_PROOF;
    proof[96..288].copy_from_slice(&point_on_twist.to_uncompressed());

    let result = crate::Groth16Verifier::verify_gnark_proof(
        &proof,
        &fixture_public_inputs(),
        GROTH16_FIXTURE_VK,
    );
    assert!(matches!(result, Err(Groth16Error::GeneralError(Error::InvalidPoint))));
}

#[test]
fn test_groth16_rejects_public_input_outside_field() {
    let mut public_inputs = fixture_public_inputs();
    public_inputs[4] = [0xff; 32];

    let result = crate::Groth16Verifier::verify_gnark_proof(
        GROTH16_FIXTURE_PROOF,
        &public_inputs,
        GROTH16_FIXTURE_VK,
    );
    assert!(matches!(result, Err(Groth16Error::GeneralError(Error::InvalidData))));
}

#[cfg(feature = "ark")]
#[test]
fn test_ark_groth16_verifies_gnark_fixture() {
    use crate::{
        load_ark_groth16_verifying_key_from_bytes, load_ark_proof_from_bytes,
        load_ark_public_inputs_from_bytes,
    };
    use ark_bls12_381::Bls12_381;
    use ark_groth16::{r1cs_to_qap::LibsnarkReduction, Groth16};

    let proof = load_ark_proof_from_bytes(GROTH16_FIXTURE_PROOF).unwrap();
    let vkey = load_ark_groth16_verifying_key_from_bytes(GROTH16_FIXTURE_VK).unwrap().into();
    let verify = |[vkey_hash, digest, exit_code, vk_root, nonce]: [[u8; 32]; 5]| {
        let public_inputs =
            load_ark_public_inputs_from_bytes(&vkey_hash, &digest, &exit_code, &vk_root, &nonce);
        Groth16::<Bls12_381, LibsnarkReduction>::verify_proof(&vkey, &proof, &public_inputs)
            .unwrap()
    };

    let mut public_inputs = fixture_public_inputs();
    assert!(verify(public_inputs));

    public_inputs[1][31] ^= 1;
    assert!(!verify(public_inputs));
}

#[cfg(feature = "ark")]
#[test]
fn test_groth16_rejects_off_curve_g1_point_that_passes_subgroup_check() {
    use ark_bls12_381::{Fq, G1Affine};
    use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};

    let a = G1Affine::deserialize_uncompressed(&GROTH16_FIXTURE_PROOF[..96]).unwrap();
    let on_isomorphic_curve = G1Affine::new_unchecked(a.x * Fq::from(4), a.y * Fq::from(8));
    assert!(!on_isomorphic_curve.is_on_curve());
    assert!(on_isomorphic_curve.is_in_correct_subgroup_assuming_on_curve());
    let mut proof = *GROTH16_FIXTURE_PROOF;
    on_isomorphic_curve.serialize_uncompressed(&mut proof[..96]).unwrap();

    assert!(crate::load_ark_proof_from_bytes(&proof).is_err());
    let result = crate::Groth16Verifier::verify_gnark_proof(
        &proof,
        &fixture_public_inputs(),
        GROTH16_FIXTURE_VK,
    );
    assert!(matches!(result, Err(Groth16Error::GeneralError(Error::InvalidPoint))));
}

// TODO: for these tests to work, the `prove_plonk` and `prove_groth16` functions in the SDK
// has to use the proving/verifying keys based on the Aztec SRS by patching the SDK.
// The verification functions in the SDK also has to use the keys based on the Aztec SRS.
#[rstest]
#[case(FIBONACCI_ELF)]
#[case(FIBONACCI_BLAKE3_ELF)]
#[tokio::test]
#[serial]
async fn test_verify_core(#[case] elf: Elf) {
    // Set up the pk and vk.
    let client = CpuProver::new().await;
    let pk = client.setup(elf).await.unwrap();

    // Generate the proof.
    let sp1_proof_with_public_values = client.prove(&pk, SP1Stdin::new()).core().await.unwrap();

    // Verify.
    client
        .verify(&sp1_proof_with_public_values, pk.verifying_key(), None)
        .expect("Proof is invalid");
}

#[rstest]
#[case(FIBONACCI_ELF)]
#[case(FIBONACCI_BLAKE3_ELF)]
#[tokio::test]
#[serial]
async fn test_verify_compressed(#[case] elf: Elf) {
    // Set up the pk and vk.
    let client = CpuProver::new().await;
    let pk = client.setup(elf).await.unwrap();

    // Generate the proof.
    let sp1_proof_with_public_values =
        client.prove(&pk, SP1Stdin::new()).compressed().await.unwrap();

    // Verify.
    client
        .verify(&sp1_proof_with_public_values, pk.verifying_key(), None)
        .expect("Proof is invalid");
}

#[rstest]
#[case(FIBONACCI_ELF)]
#[case(FIBONACCI_BLAKE3_ELF)]
#[tokio::test]
#[serial]
async fn test_verify_groth16(#[case] elf: Elf) {
    // Set up the pk and vk.
    let client = CpuProver::new().await;
    let pk = client.setup(elf).await.unwrap();

    // Generate the proof.
    let sp1_proof_with_public_values = client.prove(&pk, SP1Stdin::new()).groth16().await.unwrap();

    // Verify.
    client
        .verify(&sp1_proof_with_public_values, pk.verifying_key(), None)
        .expect("Proof is invalid");
}

#[rstest]
#[case(FIBONACCI_ELF)]
#[case(FIBONACCI_BLAKE3_ELF)]
#[tokio::test]
#[serial]
async fn test_verify_plonk(#[case] elf: Elf) {
    // Set up the pk and vk.
    let client = CpuProver::new().await;
    let pk = client.setup(elf).await.unwrap();

    // Generate the proof.
    let sp1_proof_with_public_values = client.prove(&pk, SP1Stdin::new()).plonk().await.unwrap();

    // Verify.
    client
        .verify(&sp1_proof_with_public_values, pk.verifying_key(), None)
        .expect("Proof is invalid");
}

#[rstest]
#[case(FIBONACCI_ELF, GROTH16_ELF)]
#[case(FIBONACCI_BLAKE3_ELF, GROTH16_BLAKE3_ELF)]
#[tokio::test]
#[serial]
async fn test_groth16_verifier(#[case] elf: Elf, #[case] groth16_elf: Elf) {
    // Set up the pk and vk.
    let client = CpuProver::new().await;
    let pk = client.setup(elf).await.unwrap();

    // Generate the Groth16 proof.
    let sp1_proof_with_public_values = client.prove(&pk, SP1Stdin::new()).groth16().await.unwrap();

    // Extract the proof and public inputs.
    let proof = sp1_proof_with_public_values.bytes();
    let public_inputs = sp1_proof_with_public_values.public_values.to_vec();

    let vk = pk.verifying_key();

    // Get the vkey hash.
    let vkey_hash = vk.bytes32();
    cfg_if::cfg_if! {
        if #[cfg(feature = "ark")] {
            use ark_bls12_381::Bls12_381;
            use ark_groth16::{r1cs_to_qap::LibsnarkReduction, Groth16};
            use crate::{
                blake3_hash, decode_sp1_vkey_hash, hash_public_inputs, hash_public_inputs_with_fn,
                load_ark_groth16_verifying_key_from_bytes, load_ark_proof_from_bytes,
                load_ark_public_inputs_from_bytes,
            };
            let ark_proof = load_ark_proof_from_bytes(&proof[4 + 32 + 32 + 32..]).unwrap();
            let ark_vkey = load_ark_groth16_verifying_key_from_bytes(&crate::GROTH16_VK_BYTES).unwrap().into();

            let digests = [
                hash_public_inputs(&public_inputs),
                hash_public_inputs_with_fn(&public_inputs, blake3_hash),
            ];
            assert!(digests.iter().any(|digest| {
                let ark_public_inputs = load_ark_public_inputs_from_bytes(
                    &decode_sp1_vkey_hash(&vkey_hash).unwrap(),
                    digest,
                    &proof[4..4 + 32].try_into().unwrap(),
                    &proof[4 + 32..4 + 32 + 32].try_into().unwrap(),
                    &proof[4 + 32 + 32..4 + 32 + 32 + 32].try_into().unwrap(),
                );
                Groth16::<Bls12_381, LibsnarkReduction>::verify_proof(&ark_vkey, &ark_proof, &ark_public_inputs)
                    .unwrap()
            }));
        }
    }

    crate::Groth16Verifier::verify(&proof, &public_inputs, &vkey_hash, &crate::GROTH16_VK_BYTES)
        .expect("Groth16 proof is invalid");

    // Now we should do the verifaction in the VM.
    let mut stdin = SP1Stdin::new();
    stdin.write_slice(&proof);
    stdin.write_slice(&public_inputs);
    stdin.write(&vkey_hash);

    let (_, report) = client.execute(groth16_elf, stdin).await.unwrap();
    assert_eq!(report.exit_code, 0);
}

#[rstest]
#[case(FIBONACCI_ELF)]
#[case(FIBONACCI_BLAKE3_ELF)]
#[tokio::test]
#[serial]
async fn test_verify_invalid_groth16(#[case] elf: Elf) {
    // Set up the pk and vk.
    let client = CpuProver::new().await;
    let pk = client.setup(elf).await.unwrap();

    // Generate the Groth16 proof.
    let sp1_proof_with_public_values = client.prove(&pk, SP1Stdin::new()).groth16().await.unwrap();

    // Extract the proof and public inputs.
    let proof = sp1_proof_with_public_values.bytes();
    let public_inputs = sp1_proof_with_public_values.public_values.to_vec();

    let vk = pk.verifying_key();

    // Get the vkey hash.
    let vkey_hash = vk.bytes32();
    cfg_if::cfg_if! {
        if #[cfg(feature = "ark")] {
            use ark_bls12_381::Bls12_381;
            use ark_groth16::{r1cs_to_qap::LibsnarkReduction, Groth16};
            use crate::{
                blake3_hash, decode_sp1_vkey_hash, hash_public_inputs, hash_public_inputs_with_fn,
                load_ark_groth16_verifying_key_from_bytes, load_ark_proof_from_bytes,
                load_ark_public_inputs_from_bytes,
            };
            let ark_proof = load_ark_proof_from_bytes(&proof[4 + 32 + 32 + 32..]).unwrap();
            let ark_vkey = load_ark_groth16_verifying_key_from_bytes(&crate::GROTH16_VK_BYTES).unwrap().into();

            let digests = [
                hash_public_inputs(&public_inputs),
                hash_public_inputs_with_fn(&public_inputs, blake3_hash),
            ];
            assert!(digests.iter().any(|digest| {
                let ark_public_inputs = load_ark_public_inputs_from_bytes(
                    &decode_sp1_vkey_hash(&vkey_hash).unwrap(),
                    digest,
                    &proof[4..4 + 32].try_into().unwrap(),
                    &proof[4 + 32..4 + 32 + 32].try_into().unwrap(),
                    &proof[4 + 32 + 32..4 + 32 + 32 + 32].try_into().unwrap(),
                );
                Groth16::<Bls12_381, LibsnarkReduction>::verify_proof(&ark_vkey, &ark_proof, &ark_public_inputs)
                    .unwrap()
            }));
        }
    }

    let result = crate::Groth16Verifier::verify(
        &proof[..1], // Invalid proof (missing the last byte)
        &public_inputs,
        &vkey_hash,
        &crate::GROTH16_VK_BYTES,
    );

    assert!(matches!(result, Err(Groth16Error::GeneralError(Error::InvalidData))));
}

#[rstest]
#[case(FIBONACCI_ELF, PLONK_ELF)]
#[case(FIBONACCI_BLAKE3_ELF, PLONK_BLAKE3_ELF)]
#[tokio::test]
#[serial]
async fn test_plonk_verifier(#[case] elf: Elf, #[case] plonk_elf: Elf) {
    // Set up the pk and vk.
    let client = CpuProver::new().await;
    let pk = client.setup(elf).await.unwrap();

    // Generate the Plonk proof.
    let sp1_proof_with_public_values = client.prove(&pk, SP1Stdin::new()).plonk().await.unwrap();

    // Extract the proof and public inputs.
    let proof = sp1_proof_with_public_values.bytes();
    let public_inputs = sp1_proof_with_public_values.public_values.to_vec();

    let vk = pk.verifying_key();

    // Get the vkey hash.
    let vkey_hash = vk.bytes32();

    crate::PlonkVerifier::verify(&proof, &public_inputs, &vkey_hash, &crate::PLONK_VK_BYTES)
        .expect("Plonk proof is invalid");

    // Now we should do the verifaction in the VM.
    let mut stdin = SP1Stdin::new();
    stdin.write_slice(&proof);
    stdin.write_slice(&public_inputs);
    stdin.write(&vkey_hash);

    let (_, report) = client.execute(plonk_elf, stdin).await.unwrap();
    assert_eq!(report.exit_code, 0);
}

#[rstest]
#[case(FIBONACCI_ELF)]
#[case(FIBONACCI_BLAKE3_ELF)]
#[tokio::test]
#[serial]
async fn test_verify_invalid_plonk(#[case] elf: Elf) {
    // Set up the pk and vk.
    let client = CpuProver::new().await;
    let pk = client.setup(elf).await.unwrap();

    // Generate the Plonk proof.
    let sp1_proof_with_public_values = client.prove(&pk, SP1Stdin::new()).plonk().await.unwrap();

    // Extract the proof and public inputs.
    let proof = sp1_proof_with_public_values.bytes();
    let public_inputs = sp1_proof_with_public_values.public_values.to_vec();

    let vk = pk.verifying_key();
    // Get the vkey hash.
    let vkey_hash = vk.bytes32();

    let result = crate::PlonkVerifier::verify(
        &proof[..1], // Invalid proof (missing the last byte)
        &public_inputs,
        &vkey_hash,
        &crate::PLONK_VK_BYTES,
    );

    assert!(matches!(result, Err(PlonkError::GeneralError(Error::InvalidData))));
}

#[serial]
#[tokio::test]
async fn test_vkeys() {
    let vk_bytes = include_bytes!("../../prover/wrap_vk.bin");
    let proof_bytes = include_bytes!("../../prover/wrapped_proof.bin");
    let template_vk: MachineVerifyingKey<SP1OuterGlobalContext> =
        bincode::deserialize(vk_bytes).expect("failed to deserialize vk");
    let template_proof: ShardProof<SP1OuterGlobalContext, SP1PcsProofOuter> =
        bincode::deserialize(proof_bytes).expect("failed to deserialize proof");
    let groth16_path = try_build_groth16_artifacts_dir(&template_vk, &template_proof)
        .await
        .expect("failed to install groth16 artifacts");
    let s3_vkey_path = groth16_path.join("groth16_vk.bin");
    let s3_vkey_bytes = std::fs::read(s3_vkey_path).expect("failed to read groth16_vk.bin");
    assert_eq!(s3_vkey_bytes, *crate::GROTH16_VK_BYTES);

    let plonk_path = try_build_plonk_artifacts_dir(&template_vk, &template_proof)
        .await
        .expect("failed to install plonk artifacts");
    let s3_vkey_path = plonk_path.join("plonk_vk.bin");
    let s3_vkey_bytes = std::fs::read(s3_vkey_path).expect("failed to read plonk_vk.bin");
    assert_eq!(s3_vkey_bytes, *crate::PLONK_VK_BYTES);
}
