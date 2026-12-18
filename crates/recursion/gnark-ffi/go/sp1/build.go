package sp1

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"os"
	"regexp"
	"strings"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/kzg"
	groth16 "github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/plonk"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/frontend/cs/scs"
	"github.com/consensys/gnark/test/unsafekzg"
	"github.com/succinctlabs/sp1-recursion-gnark/sp1/trusted_setup"
)

// The SHA-256 of the first 2^25 + 3 G1 powers of the Filecoin phase 1 ceremony, as semaphore-gnark-11's srs command writes them.
const plonkSrsSha256 = "cbf0fdeabf59e04a388a7af6a327ea6800c22a678e28663bb334c347866b493b"

// Modify the PlonkVerifier so that it works with the SP1Verifier.
func modifyPlonkVerifier(file *os.File) {
	// Read the entire file
	content, err := os.ReadFile(file.Name())
	if err != nil {
		panic(err)
	}

	// Replace the pragma version
	modifiedContent := strings.Replace(
		string(content),
		"pragma solidity ^0.8.0;",
		"pragma solidity ^0.8.24;",
		1,
	)
	modifiedContent = checkPairingOutput(modifiedContent)

	// Write the modified content back to the file
	err = os.WriteFile(file.Name(), []byte(modifiedContent), 0644)
	if err != nil {
		panic(err)
	}
}

// Modify the Groth16Verifier so that it works with the SP1Verifier.
func modifyGroth16Verifier(file *os.File) {
	// Read the entire file
	content, err := os.ReadFile(file.Name())
	if err != nil {
		panic(err)
	}

	// Perform all replacements
	modifiedContent := string(content)
	modifiedContent = strings.Replace(modifiedContent, "pragma solidity ^0.8.0;", "pragma solidity ^0.8.20;", 1)
	modifiedContent = strings.Replace(modifiedContent, "contract Verifier {", "contract Groth16Verifier {", 1)
	modifiedContent = strings.Replace(modifiedContent, "function verifyProof(", "function Verify(", 1)
	modifiedContent = checkPairingOutput(modifiedContent)

	// Write the modified content back to the file
	err = os.WriteFile(file.Name(), []byte(modifiedContent), 0644)
	if err != nil {
		panic(err)
	}
}

var pairingCall = regexp.MustCompile(`(?m)^(\s*)(\w+) := staticcall\(gas\(\), (PRECOMPILE_)?BLS12_PAIR, .*\)$`)

// checkPairingOutput makes gnark's verifier reject a pairing call that returns no output.
func checkPairingOutput(verifier string) string {
	calls := len(pairingCall.FindAllString(verifier, -1))
	if calls == 0 || calls != strings.Count(verifier, "BLS12_PAIR,") {
		panic("gnark's verifier does not call the pairing precompile in the expected form")
	}
	// Without EIP-2537 the call succeeds with no output, and the verifier would read its own input as the result.
	return pairingCall.ReplaceAllString(verifier, "$0\n$1$2 := and($2, eq(returndatasize(), 0x20))")
}

func BuildPlonk(dataDir string) {
	// Set the environment variable for the constraints file.
	//
	// TODO: There might be some non-determinism if a single process is running this command
	// multiple times.
	os.Setenv("CONSTRAINTS_JSON", dataDir+"/"+constraintsJsonFile)

	// Read the file.
	witnessInputPath := dataDir + "/" + plonkWitnessPath
	data, err := os.ReadFile(witnessInputPath)
	if err != nil {
		panic(err)
	}

	// Deserialize the JSON data into a slice of Instruction structs
	var witnessInput WitnessInput
	err = json.Unmarshal(data, &witnessInput)
	if err != nil {
		panic(err)
	}

	// Initialize the circuit.
	circuit := NewCircuit(witnessInput)

	// Compile the circuit.
	scs, err := frontend.Compile(ecc.BLS12_381.ScalarField(), scs.NewBuilder, &circuit)
	if err != nil {
		panic(err)
	}

	var srs kzg.SRS = kzg.NewSRS(ecc.BLS12_381)
	var srsLagrange kzg.SRS
	srsFileName := dataDir + "/" + srsFile
	srsLagrangeFileName := dataDir + "/" + srsLagrangeFile

	srsLagrangeFile, err := os.Create(srsLagrangeFileName)
	if err != nil {
		log.Fatal("error creating srs file: ", err)
		panic(err)
	}
	defer srsLagrangeFile.Close()

	if !strings.HasSuffix(dataDir, "dev") {
		// The SRS is too large to fetch here, so it must be supplied.
		srsFile, err := os.Open(srsFileName)
		if err != nil {
			panic(fmt.Errorf("a BLS12-381 KZG SRS is required at %s: %w", srsFileName, err))
		}
		defer srsFile.Close()

		digest := sha256.New()
		if _, err := io.Copy(digest, srsFile); err != nil {
			panic(err)
		}
		if hex.EncodeToString(digest.Sum(nil)) != plonkSrsSha256 {
			panic(fmt.Errorf("%s is not the SRS of the Filecoin phase 1 ceremony", srsFileName))
		}
		if _, err := srsFile.Seek(0, io.SeekStart); err != nil {
			panic(err)
		}

		_, err = srs.ReadFrom(srsFile)
		if err != nil {
			panic(err)
		}

		srsLagrange = trusted_setup.ToLagrange(scs, srs)
		_, err = srsLagrange.WriteTo(srsLagrangeFile)
		if err != nil {
			panic(err)
		}
	} else {
		srs, srsLagrange, err = unsafekzg.NewSRS(scs)
		if err != nil {
			panic(err)
		}

		srsFile, err := os.Create(srsFileName)
		if err != nil {
			panic(err)
		}
		defer srsFile.Close()

		_, err = srs.WriteTo(srsFile)
		if err != nil {
			panic(err)
		}

		_, err = srsLagrange.WriteTo(srsLagrangeFile)
		if err != nil {
			panic(err)
		}
	}

	// Generate the proving and verifying key.
	pk, vk, err := plonk.Setup(scs, srs, srsLagrange)
	if err != nil {
		panic(err)
	}

	// Generate proof.
	assignment := NewCircuit(witnessInput)
	witness, err := frontend.NewWitness(&assignment, ecc.BLS12_381.ScalarField())
	if err != nil {
		panic(err)
	}
	proof, err := plonk.Prove(scs, pk, witness)
	if err != nil {
		panic(err)
	}

	// Verify proof.
	publicWitness, err := witness.Public()
	if err != nil {
		panic(err)
	}
	err = plonk.Verify(proof, vk, publicWitness)
	if err != nil {
		panic(err)
	}

	// Create the build directory.
	os.MkdirAll(dataDir, 0755)

	// Write the solidity verifier.
	solidityVerifierFile, err := os.Create(dataDir + "/" + plonkVerifierContractPath)
	if err != nil {
		panic(err)
	}
	vk.ExportSolidity(solidityVerifierFile)

	// Modify the solidity verifier.
	modifyPlonkVerifier(solidityVerifierFile)
	defer solidityVerifierFile.Close()

	// Write the R1CS.
	scsFile, err := os.Create(dataDir + "/" + plonkCircuitPath)
	if err != nil {
		panic(err)
	}
	defer scsFile.Close()
	_, err = scs.WriteTo(scsFile)
	if err != nil {
		panic(err)
	}

	// Write the verifier key.
	vkFile, err := os.Create(dataDir + "/" + plonkVkPath)
	if err != nil {
		panic(err)
	}
	defer vkFile.Close()
	_, err = vk.WriteTo(vkFile)
	if err != nil {
		panic(err)
	}

	// Write the proving key.
	pkFile, err := os.Create(dataDir + "/" + plonkPkPath)
	if err != nil {
		panic(err)
	}
	defer pkFile.Close()
	_, err = pk.WriteTo(pkFile)
	if err != nil {
		panic(err)
	}
}

func BuildGroth16(dataDir string) {
	// Set the environment variable for the constraints file.
	//
	// TODO: There might be some non-determinism if a single process is running this command
	// multiple times.
	os.Setenv("CONSTRAINTS_JSON", dataDir+"/"+constraintsJsonFile)
	os.Setenv("GROTH16", "1")

	// Read the file.
	witnessInputPath := dataDir + "/" + groth16WitnessPath
	data, err := os.ReadFile(witnessInputPath)
	if err != nil {
		panic(err)
	}

	// Deserialize the JSON data into a slice of Instruction structs
	var witnessInput WitnessInput
	err = json.Unmarshal(data, &witnessInput)
	if err != nil {
		panic(err)
	}

	// Initialize the circuit.
	circuit := NewCircuit(witnessInput)

	// Compile the circuit.
	r1cs, err := frontend.Compile(ecc.BLS12_381.ScalarField(), r1cs.NewBuilder, &circuit)
	if err != nil {
		panic(err)
	}

	// Generate the proving and verifying key.
	pk, vk, err := groth16.Setup(r1cs)
	if err != nil {
		panic(err)
	}

	// Generate proof.
	assignment := NewCircuit(witnessInput)
	witness, err := frontend.NewWitness(&assignment, ecc.BLS12_381.ScalarField())
	if err != nil {
		panic(err)
	}
	proof, err := groth16.Prove(r1cs, pk, witness)
	if err != nil {
		panic(err)
	}

	// Verify proof.
	publicWitness, err := witness.Public()
	if err != nil {
		panic(err)
	}
	err = groth16.Verify(proof, vk, publicWitness)
	if err != nil {
		panic(err)
	}

	// Create the build directory.
	os.MkdirAll(dataDir, 0755)

	// Write the R1CS.
	r1csFile, err := os.Create(dataDir + "/" + groth16CircuitPath)
	if err != nil {
		panic(err)
	}
	defer r1csFile.Close()
	_, err = r1cs.WriteTo(r1csFile)
	if err != nil {
		panic(err)
	}

	// Write the verifier key.
	vkFile, err := os.Create(dataDir + "/" + groth16VkPath)
	if err != nil {
		panic(err)
	}
	defer vkFile.Close()
	_, err = vk.WriteTo(vkFile)
	if err != nil {
		panic(err)
	}

	// Write the proving key.
	pkFile, err := os.Create(dataDir + "/" + groth16PkPath)
	if err != nil {
		panic(err)
	}
	defer pkFile.Close()
	err = pk.WriteDump(pkFile)
	if err != nil {
		panic(err)
	}
}

// ExportGroth16Verifier writes the Solidity verifier of the verifying key in dataDir.
func ExportGroth16Verifier(dataDir string) {
	vkFile, err := os.Open(dataDir + "/" + groth16VkPath)
	if err != nil {
		panic(err)
	}
	defer vkFile.Close()
	vk := groth16.NewVerifyingKey(ecc.BLS12_381)
	if _, err := vk.ReadFrom(vkFile); err != nil {
		panic(err)
	}

	solidityVerifierFile, err := os.Create(dataDir + "/" + groth16VerifierContractPath)
	if err != nil {
		panic(err)
	}
	defer solidityVerifierFile.Close()
	if err := vk.ExportSolidity(solidityVerifierFile); err != nil {
		panic(err)
	}
	modifyGroth16Verifier(solidityVerifierFile)
}
