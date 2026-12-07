package sp1

import (
	"bytes"
	"encoding/hex"
	"os"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/plonk"
	"github.com/consensys/gnark/frontend"
	"github.com/succinctlabs/sp1-recursion-gnark/sp1/koalabear"
)

func VerifyPlonk(verifyCmdDataDir string, verifyCmdProof string, verifyCmdVkeyHash string, verifyCmdCommittedValuesDigest string, verifyCmdExitCode string, verifyCmdVkRoot string, verifyCmdProofNonce string) error {
	// Sanity check the required arguments have been provided.
	if verifyCmdDataDir == "" {
		panic("--data is required")
	}

	// Decode the proof.
	proofDecodedBytes, err := hex.DecodeString(verifyCmdProof)
	if err != nil {
		panic(err)
	}
	proof := plonk.NewProof(ecc.BLS12_381)
	if _, err := proof.ReadFrom(bytes.NewReader(proofDecodedBytes)); err != nil {
		panic(err)
	}

	// Read the verifier key.
	vkFile, err := os.Open(verifyCmdDataDir + "/" + plonkVkPath)
	if err != nil {
		panic(err)
	}
	vk := plonk.NewVerifyingKey(ecc.BLS12_381)
	vk.ReadFrom(vkFile)

	if len(verifyCmdVkeyHash) > 100 {
		panic("vkey hash string is too long")
	}

	if len(verifyCmdCommittedValuesDigest) > 100 {
		panic("committed values digest string is too long")
	}

	if len(verifyCmdExitCode) > 100 {
		panic("exit code string is too long")
	}

	if len(verifyCmdVkRoot) > 100 {
		panic("vkey root string is too long")
	}

	if len(verifyCmdProofNonce) > 100 {
		panic("proof nonce string is too long")
	}

	// Compute the public witness.
	circuit := Circuit{
		Vars:                  []frontend.Variable{},
		Felts:                 []koalabear.Variable{},
		Exts:                  []koalabear.ExtensionVariable{},
		VkeyHash:              verifyCmdVkeyHash,
		CommittedValuesDigest: verifyCmdCommittedValuesDigest,
		ExitCode:              verifyCmdExitCode,
		VkRoot:                verifyCmdVkRoot,
		ProofNonce:            verifyCmdProofNonce,
	}
	witness, err := frontend.NewWitness(&circuit, ecc.BLS12_381.ScalarField())
	if err != nil {
		panic(err)
	}
	publicWitness, err := witness.Public()
	if err != nil {
		panic(err)
	}

	// Verify proof.
	err = plonk.Verify(proof, vk, publicWitness)
	return err
}

func VerifyGroth16(verifyCmdDataDir string, verifyCmdProof string, verifyCmdVkeyHash string, verifyCmdCommittedValuesDigest string, verifyCmdExitCode string, verifyCmdVkRoot string, verifyCmdProofNonce string) error {
	// Sanity check the required arguments have been provided.
	if verifyCmdDataDir == "" {
		panic("--data is required")
	}

	// Decode the proof.
	proofDecodedBytes, err := hex.DecodeString(verifyCmdProof)
	if err != nil {
		panic(err)
	}
	proof := groth16.NewProof(ecc.BLS12_381)
	if _, err := proof.ReadFrom(bytes.NewReader(proofDecodedBytes)); err != nil {
		panic(err)
	}

	// Read the verifier key.
	vkFile, err := os.Open(verifyCmdDataDir + "/" + groth16VkPath)
	if err != nil {
		panic(err)
	}
	vk := groth16.NewVerifyingKey(ecc.BLS12_381)
	vk.ReadFrom(vkFile)

	if len(verifyCmdVkeyHash) > 100 {
		panic("vkey hash string is too long")
	}

	if len(verifyCmdCommittedValuesDigest) > 100 {
		panic("committed values digest string is too long")
	}

	if len(verifyCmdExitCode) > 100 {
		panic("exit code string is too long")
	}

	if len(verifyCmdVkRoot) > 100 {
		panic("vkey root string is too long")
	}

	if len(verifyCmdProofNonce) > 100 {
		panic("proof nonce string is too long")
	}

	// Compute the public witness.
	circuit := Circuit{
		Vars:                  []frontend.Variable{},
		Felts:                 []koalabear.Variable{},
		Exts:                  []koalabear.ExtensionVariable{},
		VkeyHash:              verifyCmdVkeyHash,
		CommittedValuesDigest: verifyCmdCommittedValuesDigest,
		ExitCode:              verifyCmdExitCode,
		VkRoot:                verifyCmdVkRoot,
		ProofNonce:            verifyCmdProofNonce,
	}
	witness, err := frontend.NewWitness(&circuit, ecc.BLS12_381.ScalarField())
	if err != nil {
		panic(err)
	}
	publicWitness, err := witness.Public()
	if err != nil {
		panic(err)
	}

	// Verify proof.
	err = groth16.Verify(proof, vk, publicWitness)
	return err
}
