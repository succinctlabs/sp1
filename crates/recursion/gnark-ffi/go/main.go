package main

/*
#include "./koalabear.h"
#include <stdlib.h>

typedef struct {
	char *PublicInputs[5];
	char *EncodedProof;
	char *RawProof;
} C_PlonkBls12381Proof;

typedef struct {
	char *PublicInputs[5];
	char *EncodedProof;
	char *RawProof;
} C_Groth16Bls12381Proof;
*/
import "C"
import (
	"encoding/json"
	"fmt"
	"os"
	"sync"
	"unsafe"

	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/plonk"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"github.com/consensys/gnark/frontend/cs/scs"
	"github.com/consensys/gnark/test/unsafekzg"
	"github.com/succinctlabs/sp1-recursion-gnark/sp1"
	"github.com/succinctlabs/sp1-recursion-gnark/sp1/koalabear"
	"github.com/succinctlabs/sp1-recursion-gnark/sp1/poseidon2"
)

func main() {}

//export ProvePlonkBls12381
func ProvePlonkBls12381(dataDir *C.char, witnessPath *C.char) *C.C_PlonkBls12381Proof {
	dataDirString := C.GoString(dataDir)
	witnessPathString := C.GoString(witnessPath)

	sp1PlonkBls12381Proof := sp1.ProvePlonk(dataDirString, witnessPathString)

	ms := C.malloc(C.sizeof_C_PlonkBls12381Proof)
	if ms == nil {
		return nil
	}

	structPtr := (*C.C_PlonkBls12381Proof)(ms)
	structPtr.PublicInputs[0] = C.CString(sp1PlonkBls12381Proof.PublicInputs[0])
	structPtr.PublicInputs[1] = C.CString(sp1PlonkBls12381Proof.PublicInputs[1])
	structPtr.PublicInputs[2] = C.CString(sp1PlonkBls12381Proof.PublicInputs[2])
	structPtr.PublicInputs[3] = C.CString(sp1PlonkBls12381Proof.PublicInputs[3])
	structPtr.PublicInputs[4] = C.CString(sp1PlonkBls12381Proof.PublicInputs[4])
	structPtr.EncodedProof = C.CString(sp1PlonkBls12381Proof.EncodedProof)
	structPtr.RawProof = C.CString(sp1PlonkBls12381Proof.RawProof)
	return structPtr
}

//export FreePlonkBls12381Proof
func FreePlonkBls12381Proof(proof *C.C_PlonkBls12381Proof) {
	C.free(unsafe.Pointer(proof.EncodedProof))
	C.free(unsafe.Pointer(proof.RawProof))
	C.free(unsafe.Pointer(proof.PublicInputs[0]))
	C.free(unsafe.Pointer(proof.PublicInputs[1]))
	C.free(unsafe.Pointer(proof.PublicInputs[2]))
	C.free(unsafe.Pointer(proof.PublicInputs[3]))
	C.free(unsafe.Pointer(proof.PublicInputs[4]))
	C.free(unsafe.Pointer(proof))
}

//export BuildPlonkBls12381
func BuildPlonkBls12381(dataDir *C.char) {
	// Sanity check the required arguments have been provided.
	dataDirString := C.GoString(dataDir)

	sp1.BuildPlonk(dataDirString)
}

//export VerifyPlonkBls12381
func VerifyPlonkBls12381(dataDir *C.char, proof *C.char, vkeyHash *C.char, committedValuesDigest *C.char, exitCode *C.char, vkRoot *C.char, proofNonce *C.char) *C.char {
	dataDirString := C.GoString(dataDir)
	proofString := C.GoString(proof)
	vkeyHashString := C.GoString(vkeyHash)
	committedValuesDigestString := C.GoString(committedValuesDigest)
	exitCodeString := C.GoString(exitCode)
	vkRootString := C.GoString(vkRoot)
	proofNonceString := C.GoString(proofNonce)
	err := sp1.VerifyPlonk(dataDirString, proofString, vkeyHashString, committedValuesDigestString, exitCodeString, vkRootString, proofNonceString)
	if err != nil {
		return C.CString(err.Error())
	}
	return nil
}

var testMutex = &sync.Mutex{}

//export TestPlonkBls12381
func TestPlonkBls12381(witnessPath *C.char, constraintsJson *C.char) *C.char {
	// Because of the global env variables used here, we need to lock this function
	testMutex.Lock()
	witnessPathString := C.GoString(witnessPath)
	constraintsJsonString := C.GoString(constraintsJson)
	os.Setenv("WITNESS_JSON", witnessPathString)
	os.Setenv("CONSTRAINTS_JSON", constraintsJsonString)
	err := TestMain()
	testMutex.Unlock()
	if err != nil {
		return C.CString(err.Error())
	}
	return nil
}

//export ProveGroth16Bls12381
func ProveGroth16Bls12381(dataDir *C.char, witnessPath *C.char) *C.C_Groth16Bls12381Proof {
	dataDirString := C.GoString(dataDir)
	witnessPathString := C.GoString(witnessPath)

	sp1Groth16Bls12381Proof := sp1.ProveGroth16(dataDirString, witnessPathString)

	ms := C.malloc(C.sizeof_C_Groth16Bls12381Proof)
	if ms == nil {
		return nil
	}

	structPtr := (*C.C_Groth16Bls12381Proof)(ms)
	structPtr.PublicInputs[0] = C.CString(sp1Groth16Bls12381Proof.PublicInputs[0])
	structPtr.PublicInputs[1] = C.CString(sp1Groth16Bls12381Proof.PublicInputs[1])
	structPtr.PublicInputs[2] = C.CString(sp1Groth16Bls12381Proof.PublicInputs[2])
	structPtr.PublicInputs[3] = C.CString(sp1Groth16Bls12381Proof.PublicInputs[3])
	structPtr.PublicInputs[4] = C.CString(sp1Groth16Bls12381Proof.PublicInputs[4])
	structPtr.EncodedProof = C.CString(sp1Groth16Bls12381Proof.EncodedProof)
	structPtr.RawProof = C.CString(sp1Groth16Bls12381Proof.RawProof)
	return structPtr
}

//export FreeGroth16Bls12381Proof
func FreeGroth16Bls12381Proof(proof *C.C_Groth16Bls12381Proof) {
	C.free(unsafe.Pointer(proof.EncodedProof))
	C.free(unsafe.Pointer(proof.RawProof))
	C.free(unsafe.Pointer(proof.PublicInputs[0]))
	C.free(unsafe.Pointer(proof.PublicInputs[1]))
	C.free(unsafe.Pointer(proof.PublicInputs[2]))
	C.free(unsafe.Pointer(proof.PublicInputs[3]))
	C.free(unsafe.Pointer(proof.PublicInputs[4]))
	C.free(unsafe.Pointer(proof))
}

//export BuildGroth16Bls12381
func BuildGroth16Bls12381(dataDir *C.char) {
	// Sanity check the required arguments have been provided.
	dataDirString := C.GoString(dataDir)

	sp1.BuildGroth16(dataDirString)
}

//export ExportGroth16Bls12381Verifier
func ExportGroth16Bls12381Verifier(dataDir *C.char) {
	sp1.ExportGroth16Verifier(C.GoString(dataDir))
}

//export VerifyGroth16Bls12381
func VerifyGroth16Bls12381(dataDir *C.char, proof *C.char, vkeyHash *C.char, committedValuesDigest *C.char, exitCode *C.char, vkRoot *C.char, proofNonce *C.char) *C.char {
	dataDirString := C.GoString(dataDir)
	proofString := C.GoString(proof)
	vkeyHashString := C.GoString(vkeyHash)
	committedValuesDigestString := C.GoString(committedValuesDigest)
	exitCodeString := C.GoString(exitCode)
	vkRootString := C.GoString(vkRoot)
	proofNonceString := C.GoString(proofNonce)
	err := sp1.VerifyGroth16(dataDirString, proofString, vkeyHashString, committedValuesDigestString, exitCodeString, vkRootString, proofNonceString)
	if err != nil {
		return C.CString(err.Error())
	}
	return nil
}

//export TestGroth16Bls12381
func TestGroth16Bls12381(witnessJson *C.char, constraintsJson *C.char) *C.char {
	// Because of the global env variables used here, we need to lock this function
	testMutex.Lock()
	witnessPathString := C.GoString(witnessJson)
	constraintsJsonString := C.GoString(constraintsJson)
	os.Setenv("WITNESS_JSON", witnessPathString)
	os.Setenv("CONSTRAINTS_JSON", constraintsJsonString)
	os.Setenv("GROTH16", "1")
	err := TestMain()
	testMutex.Unlock()
	if err != nil {
		return C.CString(err.Error())
	}
	return nil
}

func TestMain() error {
	// Get the file name from an environment variable.
	fileName := os.Getenv("WITNESS_JSON")
	if fileName == "" {
		fileName = "plonk_witness.json"
	}

	// Read the file.
	data, err := os.ReadFile(fileName)
	if err != nil {
		return err
	}

	// Deserialize the JSON data into a slice of Instruction structs
	var inputs sp1.WitnessInput
	err = json.Unmarshal(data, &inputs)
	if err != nil {
		return err
	}

	// Compile the circuit.
	circuit := sp1.NewCircuit(inputs)
	scs, err := frontend.Compile(ecc.BLS12_381.ScalarField(), scs.NewBuilder, &circuit)
	if err != nil {
		return err
	}
	fmt.Println("[sp1] gnark verifier constraints:", scs.GetNbConstraints())

	// Run the dummy setup.
	srs, srsLagrange, err := unsafekzg.NewSRS(scs)
	if err != nil {
		return err
	}
	var pk plonk.ProvingKey
	pk, _, err = plonk.Setup(scs, srs, srsLagrange)
	if err != nil {
		return err
	}

	// Generate witness.
	assignment := sp1.NewCircuit(inputs)
	witness, err := frontend.NewWitness(&assignment, ecc.BLS12_381.ScalarField())
	if err != nil {
		return err
	}

	// Generate the proof.
	_, err = plonk.Prove(scs, pk, witness)
	if err != nil {
		return err
	}

	return nil
}

//export TestPoseidonKoalaBear2
func TestPoseidonKoalaBear2() *C.char {
	input := [poseidon2.KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
		koalabear.NewFConst("0"),
	}

	expectedOutput := [poseidon2.KOALABEAR_WIDTH]koalabear.Variable{
		koalabear.NewFConst("145589356"),
		koalabear.NewFConst("1876041682"),
		koalabear.NewFConst("1734203622"),
		koalabear.NewFConst("499355069"),
		koalabear.NewFConst("673349476"),
		koalabear.NewFConst("595701365"),
		koalabear.NewFConst("270340205"),
		koalabear.NewFConst("131707822"),
		koalabear.NewFConst("1236787881"),
		koalabear.NewFConst("1085405948"),
		koalabear.NewFConst("2065733208"),
		koalabear.NewFConst("1999012278"),
		koalabear.NewFConst("2062318124"),
		koalabear.NewFConst("1616707536"),
		koalabear.NewFConst("324813015"),
		koalabear.NewFConst("749520722"),
	}

	circuit := sp1.TestPoseidon2KoalaBearCircuit{Input: input, ExpectedOutput: expectedOutput}
	assignment := sp1.TestPoseidon2KoalaBearCircuit{Input: input, ExpectedOutput: expectedOutput}

	r1cs, err := frontend.Compile(ecc.BLS12_381.ScalarField(), r1cs.NewBuilder, &circuit)
	if err != nil {
		return C.CString(err.Error())
	}

	var pk groth16.ProvingKey
	pk, err = groth16.DummySetup(r1cs)
	if err != nil {
		return C.CString(err.Error())
	}

	// Generate witness.
	witness, err := frontend.NewWitness(&assignment, ecc.BLS12_381.ScalarField())
	if err != nil {
		return C.CString(err.Error())
	}

	// Generate the proof.
	_, err = groth16.Prove(r1cs, pk, witness)
	if err != nil {
		return C.CString(err.Error())
	}

	return nil
}

//export FreeString
func FreeString(s *C.char) {
	C.free(unsafe.Pointer(s))
}
