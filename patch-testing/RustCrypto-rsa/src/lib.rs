#[cfg(test)]
use rsa::{
    pkcs1v15::{Signature, VerifyingKey},
    sha2::Sha256,
    signature::{SignatureEncoding, Verifier},
    RsaPublicKey,
};

#[sp1_test::sp1_test("rsa_test_verify_pkcs", syscalls = [UINT256_ADD_CARRY, UINT256_MUL_CARRY], gpu, prove)]
pub fn test_pkcs_verify_100(
    stdin: &mut sp1_sdk::SP1Stdin,
) -> impl FnOnce(sp1_sdk::SP1PublicValues) {
    let mut rng = sp1_test::test_rng();
    let times: u8 = 100;

    stdin.write(&times);

    for _ in 0..times {
        let (signature, verifying_key, data) = sign_inner(&mut rng);

        // Check that the original crate also validates this signature.
        assert!(verifying_key.verify(&data, &signature).is_ok());

        stdin.write(&signature.to_bytes());
        stdin.write(&RsaPublicKey::from(verifying_key));
        stdin.write(&data);
    }

    |_| {}
}

#[cfg(test)]
fn sign_inner(rng: &mut rand::rngs::StdRng) -> (Signature, VerifyingKey<Sha256>, Vec<u8>) {
    use rand::Rng;
    use rsa::pkcs1v15::SigningKey;
    use rsa::sha2::Sha256;
    use rsa::signature::{Keypair, RandomizedSigner};
    use rsa::RsaPrivateKey;

    let bits = 2048;
    let private_key = RsaPrivateKey::new(rng, bits).expect("failed to generate a key");
    let signing_key = SigningKey::<Sha256>::new(private_key);
    let verifying_key = signing_key.verifying_key();

    let data_len = rng.gen::<usize>() % 1024;
    let data: Vec<u8> = (0..data_len).map(|_| rng.gen::<u8>()).collect();

    let signature = signing_key.sign_with_rng(rng, &data);

    (signature, verifying_key, data)
}
