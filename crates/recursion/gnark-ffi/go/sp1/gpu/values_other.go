//go:build cuda && !linux

package gpu

import "github.com/consensys/gnark-crypto/ecc/bls12-381/fr"

func mapBytes(n int) ([]byte, error) { return make([]byte, n), nil }

func mapElements(n int) ([]fr.Element, []byte, error) { return make([]fr.Element, n), nil, nil }

func unmapElements([]byte) {}
