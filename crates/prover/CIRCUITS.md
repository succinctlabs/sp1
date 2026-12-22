# BLS12-381 Wrapping Circuits

## Generating circuits

From this crate, run 

```bash
make build-circuits PLONK_SRS=<path to srs.bin>
```

`PLONK_SRS` is the KZG SRS that `semaphore-gnark-11 srs <phase1> 33554435 srs.bin` extracts from a phase 1 file. The build checks its SHA-256 against `plonkSrsSha256` in `crates/recursion/gnark-ffi/go/sp1/build.go`. That value is for the Filecoin phase 1 ceremony as `semaphore-gnark-11 p1i <challenge_19> 25 <phase1>` imports it. When the phase 1 gets more contributions, set `plonkSrsSha256` to the SHA-256 of the SRS from the last contribution. The groth16 keys that this command generates come from a local setup and are not safe to publish.

## Trusted setup

The BLS12-381 circuits have no trusted setup yet. The BN254 groth16 pk and vk up to v6 were generated with a trusted setup ceremony. To learn more about how the ceremony was organized and how to verify contributions, refer to the the following resources.

- The [github repo](https://github.com/succinctlabs/semaphore-gnark-11/commit/6d6ebc3608e609ec879e9ba99abee6b6b97d937d) for coordinating setup. Also includes verification instructions. This exact commit was used to generate v6.0.0 circuits.

- [SP1 docs](https://docs.succinct.xyz/docs/sp1/security/security-model#trusted-setup) to see the exact contributors. 

After a ceremony, copy its `pk` and `vk` to `build/groth16/groth16_pk.bin` and `build/groth16/groth16_vk.bin`. Then run

```bash
cargo run -p sp1-prover --release --bin post_trusted_setup -- --build-dir ./build/groth16
```

This writes `Groth16Verifier.sol` and `SP1VerifierGroth16.sol` for the new verifying key. Do not deploy the `Groth16Verifier.sol` that the ceremony tool writes. It lacks SP1's check of the pairing precompile output.

## Publishing (for SP1 maintainers)

Run

```bash
make release-circuits
```

If you're publishing with trusted setup, make sure that the contents of the `build` directory are up to date with the correct contracts, pks, and vks. Upload the trusted setup artifacts separately. 

Also note that the published version will reference the repo `SP1_CIRCUIT_VERSION` file. 
