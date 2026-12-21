use bls12_381_patched as bls12_381;

#[sp1_test::sp1_test("bls12_381_field_checks", gpu, prove)]
pub fn test_field_checks(_: &mut sp1_sdk::SP1Stdin) -> impl FnOnce(sp1_sdk::SP1PublicValues) {
    |mut public| assert!(public.read::<bool>())
}

#[sp1_test::sp1_test("bls12_381_point_checks", gpu, prove)]
pub fn test_point_checks(_: &mut sp1_sdk::SP1Stdin) -> impl FnOnce(sp1_sdk::SP1PublicValues) {
    |mut public| assert!(public.read::<bool>())
}

#[sp1_test::sp1_test("bls12_381_v2_field_checks", gpu, prove)]
pub fn test_v2_field_checks(_: &mut sp1_sdk::SP1Stdin) -> impl FnOnce(sp1_sdk::SP1PublicValues) {
    |mut public| assert!(public.read::<bool>())
}

#[sp1_test::sp1_test("bls12_381_v2_point_checks", gpu, prove)]
pub fn test_v2_point_checks(_: &mut sp1_sdk::SP1Stdin) -> impl FnOnce(sp1_sdk::SP1PublicValues) {
    |mut public| assert!(public.read::<bool>())
}

#[sp1_test::sp1_test("bls12_381_fp_test_sqrt", syscalls = [BLS12381_FP_MUL], gpu, prove)]
pub fn test_sqrt_fp_100(stdin: &mut sp1_sdk::SP1Stdin) -> impl FnOnce(sp1_sdk::SP1PublicValues) {
    use bls12_381::fp::Fp;

    let mut rng = sp1_test::test_rng();
    let times: u8 = 100;
    stdin.write(&times);

    let mut unpatched_results: Vec<(Option<Vec<u8>>, Option<Vec<u8>>)> = Vec::new();

    while unpatched_results.len() < times as usize {
        let rand = Fp::random(&mut rng);

        stdin.write(&rand.to_bytes().to_vec());

        let sqrt = rand.sqrt().into_option();
        let sqrt_bytes = sqrt.map(|v| v.to_bytes().to_vec());
        let neg_sqrt_bytes = sqrt.map(|v| (-v).to_bytes().to_vec());

        unpatched_results.push((sqrt_bytes, neg_sqrt_bytes));
    }

    |mut public| {
        for (res, neg_res) in unpatched_results {
            let zk_res = public.read::<Option<Vec<u8>>>();

            assert!(zk_res == res || zk_res == neg_res);
        }
    }
}

#[sp1_test::sp1_test("bls12_381_fp_test_inverse", syscalls = [BLS12381_FP_MUL], gpu, prove)]
pub fn test_inverse_fp_100(stdin: &mut sp1_sdk::SP1Stdin) -> impl FnOnce(sp1_sdk::SP1PublicValues) {
    use bls12_381::fp::Fp;

    let mut rng = sp1_test::test_rng();
    let times: u8 = 100;
    stdin.write(&times);

    let mut unpatched_results: Vec<Option<Vec<u8>>> = Vec::new();

    while unpatched_results.len() < times as usize {
        let rand = Fp::random(&mut rng);

        stdin.write(&rand.to_bytes().to_vec());

        let sqrt_bytes = rand.invert().into_option().map(|v| v.to_bytes().to_vec());

        unpatched_results.push(sqrt_bytes);
    }

    |mut public| {
        for res in unpatched_results {
            let zk_res = public.read::<Option<Vec<u8>>>();

            assert_eq!(res, zk_res);
        }
    }
}

#[sp1_test::sp1_test("bls12_381_fp2_test_sqrt", syscalls = [BLS12381_FP_MUL, BLS12381_FP2_MUL], gpu, prove)]
pub fn test_sqrt_fp2_100(stdin: &mut sp1_sdk::SP1Stdin) -> impl FnOnce(sp1_sdk::SP1PublicValues) {
    use bls12_381::fp2::Fp2;

    let mut rng = sp1_test::test_rng();
    let times: u8 = 100;
    stdin.write(&times);

    let mut unpatched_results: Vec<(Option<Vec<u8>>, Option<Vec<u8>>)> = Vec::new();

    while unpatched_results.len() < times as usize {
        let rand = Fp2::random(&mut rng);

        stdin.write(&rand.to_bytes().to_vec());

        let sqrt = rand.sqrt().into_option();
        let sqrt_bytes = sqrt.map(|v| v.to_bytes().to_vec());
        let neg_sqrt_bytes = sqrt.map(|v| (-v).to_bytes().to_vec());

        unpatched_results.push((sqrt_bytes, neg_sqrt_bytes));
    }

    |mut public| {
        for (res, neg_res) in unpatched_results {
            let zk_res = public.read::<Option<Vec<u8>>>();

            assert!(zk_res == res || zk_res == neg_res);
        }
    }
}

#[sp1_test::sp1_test("bls12_381_fp2_test_inverse", syscalls = [BLS12381_FP_MUL, BLS12381_FP2_MUL], gpu, prove)]
pub fn test_inverse_fp2_100(
    stdin: &mut sp1_sdk::SP1Stdin,
) -> impl FnOnce(sp1_sdk::SP1PublicValues) {
    use bls12_381::fp2::Fp2;

    let mut rng = sp1_test::test_rng();
    let times: u8 = 100;
    stdin.write(&times);

    let mut unpatched_results: Vec<Option<Vec<u8>>> = Vec::new();

    while unpatched_results.len() < times as usize {
        let rand = Fp2::random(&mut rng);

        stdin.write(&rand.to_bytes().to_vec());

        let sqrt_bytes = rand.invert().into_option().map(|v| v.to_bytes().to_vec());

        unpatched_results.push(sqrt_bytes);
    }

    |mut public| {
        for res in unpatched_results {
            let zk_res = public.read::<Option<Vec<u8>>>();

            assert_eq!(res, zk_res);
        }
    }
}

#[sp1_test::sp1_test("bls12_381_ec_add_test", syscalls = [BLS12381_DOUBLE, BLS12381_ADD, BLS12381_FP_MUL, BLS12381_FP_SUB], gpu, prove)]
pub fn test_bls_add_100(stdin: &mut sp1_sdk::SP1Stdin) -> impl FnOnce(sp1_sdk::SP1PublicValues) {
    use bls12_381::g1::G1Affine;
    use bls12_381::g1::G1Projective;
    use group::Group;

    let mut rng = sp1_test::test_rng();
    let times: u8 = 100;
    stdin.write(&times);

    let mut unpatched_results: Vec<Vec<u8>> = Vec::new();

    while unpatched_results.len() < times as usize {
        let rand = G1Projective::random(&mut rng);
        let rand2 = G1Projective::random(&mut rng);

        let rand_compressed = G1Affine::from(rand).to_uncompressed().to_vec();
        let rand2_compressed = G1Affine::from(rand2).to_uncompressed().to_vec();

        stdin.write(&rand_compressed);
        stdin.write(&rand2_compressed);

        let sum = rand + rand2;
        let sum: G1Affine = sum.into();

        unpatched_results.push(sum.to_uncompressed().to_vec());
    }

    |mut public| {
        for res in unpatched_results {
            let zk_res = public.read::<Vec<u8>>();

            assert_eq!(res, zk_res);
        }
    }
}

#[sp1_test::sp1_test("bls12_381_ec_double_test", syscalls = [BLS12381_DOUBLE, BLS12381_ADD, BLS12381_FP_ADD, BLS12381_FP_MUL, BLS12381_FP_SUB], gpu, prove)]
pub fn test_bls_double_100(stdin: &mut sp1_sdk::SP1Stdin) -> impl FnOnce(sp1_sdk::SP1PublicValues) {
    use bls12_381::g1::G1Affine;
    use bls12_381::g1::G1Projective;
    use group::Group;

    let mut rng = sp1_test::test_rng();
    let times: u8 = 100;
    stdin.write(&times);

    let mut unpatched_results: Vec<Vec<u8>> = Vec::new();

    while unpatched_results.len() < times as usize {
        let rand = G1Projective::random(&mut rng);

        let rand_compressed = G1Affine::from(rand).to_uncompressed().to_vec();

        stdin.write(&rand_compressed);

        let sum = rand.double();
        let sum: G1Affine = sum.into();

        unpatched_results.push(sum.to_uncompressed().to_vec());
    }

    |mut public| {
        for res in unpatched_results {
            let zk_res = public.read::<Vec<u8>>();

            assert_eq!(res, zk_res);
        }
    }
}
