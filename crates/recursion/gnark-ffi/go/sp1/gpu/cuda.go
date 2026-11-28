//go:build cuda

package gpu

// #cgo CFLAGS: -I${SRCDIR}/../../../cuda
// #cgo LDFLAGS: -lsp1gpu -lcudart -lstdc++
// #include "api.h"
import "C"

import (
	"errors"
	"fmt"
	"io"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	curve "github.com/consensys/gnark-crypto/ecc/bn254"
	"github.com/consensys/gnark-crypto/ecc/bn254/fp"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
)

// dvec is a device buffer of n elements.
type dvec struct {
	p unsafe.Pointer
	n int
}

// at returns the sub-buffer starting at element i, for elements of the given size.
func (d dvec) at(i, size int) dvec {
	return dvec{unsafe.Add(d.p, i*size), d.n - i}
}

func (d dvec) fr(i int) dvec { return d.at(i, fr.Bytes) }

func check(code C.int, op string) {
	if code != 0 {
		panic(fmt.Sprintf("gpu: %s failed with CUDA error %d", op, int(code)))
	}
}

func cfr(x *fr.Element) *C.sp1_fr { return (*C.sp1_fr)(unsafe.Pointer(x)) }

func cbool(b bool) C.int {
	if b {
		return 1
	}
	return 0
}

// live tracks device allocations, so that a failed proof does not leak them.
var live = struct {
	sync.Mutex
	m map[unsafe.Pointer]struct{}
}{m: map[unsafe.Pointer]struct{}{}}

func allocBytes(size, n int) dvec {
	var p unsafe.Pointer
	check(C.sp1_malloc(&p, C.uint64_t(size), nil), fmt.Sprintf("malloc of %d bytes", size))
	live.Lock()
	live.m[p] = struct{}{}
	live.Unlock()
	return dvec{p, n}
}

// qapRows evaluates the constraints on the device from the solved wires and the constraints' terms.
func qapRows(v [3]dvec, values, coeffs, terms, starts dvec, s *levelSolver, n int) {
	check(C.sp1_qap_rows(v[0].p, v[1].p, v[2].p, values.p, coeffs.p, (*C.uint8_t)(terms.p),
		(*C.uint32_t)(starts.p), C.uint32_t(s.termWidth), C.uint32_t(s.cBits),
		C.uint32_t(len(s.termStart)-1), C.uint32_t(n)), "qap_rows")
}

// selectKept returns the count elements of the n in src whose flag in drop is unset, in order. It uses
// up drop.
func selectKept(src, drop dvec, n, count int) dvec {
	dst := alloc(count)
	var kept C.uint64_t
	check(C.sp1_fr_select(dst.p, src.p, (*C.uint8_t)(drop.p), C.uint64_t(n), &kept, nil), "select")
	if int(kept) != count {
		panic(fmt.Sprintf("gpu: kept %d scalars, expected %d", int(kept), count))
	}
	return dst
}

func freeMemory() uint64 {
	var size C.uint64_t
	check(C.sp1_free_memory(&size), "mem_get_info")
	return uint64(size)
}

func alloc(n int) dvec { return allocBytes(n*fr.Bytes, n) }

func (d dvec) free() {
	live.Lock()
	delete(live.m, d.p)
	live.Unlock()
	check(C.sp1_free(d.p, nil), "free")
}

// freeAll frees every live device allocation.
func freeAll() {
	live.Lock()
	defer live.Unlock()
	for p := range live.m {
		C.sp1_free(p, nil)
		delete(live.m, p)
	}
	C.sp1_sync(nil)
}

func upload[T any](v []T) dvec {
	d := allocBytes(len(v)*int(unsafe.Sizeof(v[0])), len(v))
	h2d(d, unsafe.Pointer(&v[0]), len(v)*int(unsafe.Sizeof(v[0])))
	return d
}

// The provers share a few pinned slots, each with a reader and a stream. A reader copies a chunk
// of the key file into its slot and waits for its stream to copy the slot to the device: the device
// takes pinned memory several times faster than one core reads the file.
var keyStaging struct {
	sync.Mutex
	slots   [6][]byte
	streams [6]unsafe.Pointer
	pages   runtime.Pinner
}

const keySlotSize = 8 << 20

// uploadKeyPoints uploads either an in-memory table or a range in the native dump.
func uploadKeyPoints[T any](points []T, r *io.SectionReader, n int) dvec {
	if r == nil {
		return upload(points[:n])
	}
	var point T
	size := n * int(unsafe.Sizeof(point))
	if int64(size) > r.Size() {
		panic("gpu: short Groth16 point table")
	}
	d := allocBytes(size, n)
	keyStaging.Lock()
	defer keyStaging.Unlock()
	var next atomic.Int64
	var failed atomic.Value
	var wg sync.WaitGroup
	for i := range keyStaging.slots {
		if keyStaging.slots[i] == nil {
			slot := make([]byte, keySlotSize)
			pin(slot)
			keyStaging.pages.Pin(&slot[0])
			keyStaging.slots[i], keyStaging.streams[i] = slot, newStream()
		}
		wg.Add(1)
		go func(slot []byte, stream unsafe.Pointer) {
			defer wg.Done()
			defer func() {
				if r := recover(); r != nil {
					failed.CompareAndSwap(nil, fmt.Sprint(r))
				}
			}()
			for failed.Load() == nil {
				off := int(next.Add(keySlotSize)) - keySlotSize
				if off >= size {
					return
				}
				chunk := slot[:min(len(slot), size-off)]
				if _, err := r.ReadAt(chunk, int64(off)); err != nil {
					panic(err)
				}
				h2dAsync(dvec{p: unsafe.Add(d.p, off)}, unsafe.Pointer(&chunk[0]), len(chunk), stream)
				syncStream(stream)
			}
		}(keyStaging.slots[i], keyStaging.streams[i])
	}
	wg.Wait()
	if err := failed.Load(); err != nil {
		panic(err)
	}
	return d
}

func h2dElements(dst dvec, src []fr.Element) {
	h2d(dst, unsafe.Pointer(&src[0]), len(src)*fr.Bytes)
}

func h2d(dst dvec, src unsafe.Pointer, size int) {
	check(C.sp1_memcpy_h2d(dst.p, src, C.uint64_t(size), nil), "memcpy_h2d")
}

func h2dAsync(dst dvec, src unsafe.Pointer, size int, stream unsafe.Pointer) {
	check(C.sp1_memcpy_h2d(dst.p, src, C.uint64_t(size), stream), "memcpy_h2d")
}

func d2h(dst unsafe.Pointer, src dvec, size int) {
	check(C.sp1_memcpy_d2h(dst, src.p, C.uint64_t(size), nil), "memcpy_d2h")
}

func d2hAsync(dst unsafe.Pointer, src dvec, size int, stream unsafe.Pointer) {
	check(C.sp1_memcpy_d2h(dst, src.p, C.uint64_t(size), stream), "memcpy_d2h")
}

func memset0(d dvec, size int) {
	check(C.sp1_memset(d.p, C.uint64_t(size), nil), "memset")
}

func deviceSync() { check(C.sp1_sync(nil), "sync") }

func syncStream(s unsafe.Pointer) { check(C.sp1_sync(s), "sync") }

func newStream() unsafe.Pointer {
	var s unsafe.Pointer
	check(C.sp1_stream_create(&s), "stream_create")
	return s
}

func newEvent() unsafe.Pointer {
	var e unsafe.Pointer
	check(C.sp1_event_create(&e), "event_create")
	return e
}

// after makes work subsequently queued on stream wait for the work queued so far on from.
func after(stream, from, event unsafe.Pointer) {
	check(C.sp1_event_record(event, from), "event_record")
	check(C.sp1_stream_wait(stream, event), "stream_wait")
}

// pin page-locks host memory so that it can be copied asynchronously and at full bandwidth.
func pin[T any](v []T) {
	check(C.sp1_host_register(unsafe.Pointer(&v[0]), C.uint64_t(len(v)*int(unsafe.Sizeof(v[0])))), "host_register")
}

// TrimPool releases the memory cached by the device's default pool, which the SP1 GPU prover
// allocates from, so that the provers here can use it.
func TrimPool() { C.sp1_trim_pool() }

func bitrev(v dvec, logN int) { check(C.sp1_bitrev(v.p, C.uint32_t(logN), nil), "bitrev") }

func ntt(v dvec, logN int, tab dvec, scale *fr.Element) {
	var s *C.sp1_fr
	if scale != nil {
		s = cfr(scale)
	}
	check(C.sp1_ntt(v.p, C.uint32_t(logN), tab.p, s, nil), "ntt")
}

// nttSrc is where nttDIF reads its input from; nil reads the vector itself.
type nttSrc = C.sp1_ntt_src

func srcGather(values, idx dvec) *nttSrc {
	return &nttSrc{kind: C.SP1_SRC_GATHER, a: values.p, b: idx.p}
}

func srcExpand(table, idx dvec) *nttSrc {
	return &nttSrc{kind: C.SP1_SRC_EXPAND, a: table.p, b: idx.p}
}

func srcSigma(sigma, tabW dvec, u, u2 fr.Element) *nttSrc {
	return &nttSrc{kind: C.SP1_SRC_SIGMA, a: tabW.p, b: sigma.p, u: *cfr(&u), u2: *cfr(&u2)}
}

// nttDIF transforms natural-order input into bit-reversed output.
func nttDIF(v dvec, logN int, tab dvec, scale *fr.Element, src *nttSrc) {
	var s *C.sp1_fr
	if scale != nil {
		s = cfr(scale)
	}
	check(C.sp1_ntt_dif(v.p, C.uint32_t(logN), tab.p, s, src, nil), "ntt_dif")
}

// nttDIT transforms bit-reversed input, taken from src when it is set and from v otherwise, into
// natural-order output in v, evaluating on a coset when coset is set.
func nttDIT(v, src dvec, logN int, tab, coset dvec) {
	check(C.sp1_ntt_dit(v.p, src.p, C.uint32_t(logN), tab.p, coset.p, nil), "ntt_dit")
}

func scalePow(dst, src dvec, n int, tab dvec) {
	check(C.sp1_fr_scale_pow(dst.p, src.p, C.uint64_t(n), tab.p, nil), "scale_pow")
}

func vmul(out, a, b dvec, n int) { check(C.sp1_fr_mul(out.p, a.p, b.p, C.uint64_t(n), nil), "mul") }

func vfma(acc, a, b dvec, n int) { check(C.sp1_fr_fma(acc.p, a.p, b.p, C.uint64_t(n), nil), "fma") }

func vfma3(acc, a, b, c dvec, n int) {
	check(C.sp1_fr_fma3(acc.p, a.p, b.p, c.p, C.uint64_t(n), nil), "fma3")
}

func vadd(acc, a dvec, n int) { check(C.sp1_fr_add(acc.p, a.p, C.uint64_t(n), nil), "add") }

func vsub(acc, a dvec, n int) { check(C.sp1_fr_sub(acc.p, a.p, C.uint64_t(n), nil), "sub") }

func axpySource(acc dvec, src *nttSrc, coeff fr.Element, n int) {
	check(C.sp1_axpy_source(acc.p, src, cfr(&coeff), C.uint64_t(n), nil), "axpy source")
}

func axpy(acc, x dvec, s fr.Element, n int) {
	check(C.sp1_fr_axpy(acc.p, x.p, cfr(&s), C.uint64_t(n), nil), "axpy")
}

func vscale(x dvec, s fr.Element, n int) {
	check(C.sp1_fr_scale(x.p, cfr(&s), C.uint64_t(n), nil), "scale")
}

func blindCoset(v dvec, n int, tabW dvec, c fr.Element, b []fr.Element) {
	check(C.sp1_fr_blind_coset(v.p, C.uint64_t(n), tabW.p, cfr(&c), cfr(&b[0]), C.int(len(b)), nil), "blind_coset")
}

func permID(acc, v dvec, n int, tabW dvec, kbc, gamma fr.Element, init bool) {
	check(C.sp1_fr_perm_id(acc.p, v.p, C.uint64_t(n), tabW.p, cfr(&kbc), cfr(&gamma), cbool(init), nil), "perm_id")
}

func permS(acc, v, s dvec, n int, beta, gamma fr.Element, init bool) {
	check(C.sp1_fr_perm_s(acc.p, v.p, s.p, C.uint64_t(n), cfr(&beta), cfr(&gamma), cbool(init), nil), "perm_s")
}

func zCombine(acc, pID, pS, z dvec, n int, tabW dvec, c, alpha, alpha2L1 fr.Element, init bool) {
	check(C.sp1_fr_z_combine(acc.p, pID.p, pS.p, z.p, C.uint64_t(n), tabW.p, cfr(&c), cfr(&alpha), cfr(&alpha2L1),
		cbool(init), nil), "z_combine")
}

func hAccum(h, g dvec, n int, cInv dvec, w [4]fr.Element, init bool) {
	check(C.sp1_fr_h_accum(h.p, g.p, C.uint64_t(n), cInv.p, cfr(&w[0]), cbool(init), nil), "h_accum")
}

func ratio(z, values, wires, sigma dvec, n int, tabW dvec, beta, gamma, u, u2 fr.Element) {
	check(C.sp1_fr_ratio(z.p, values.p, (*C.uint32_t)(wires.p), (*C.uint32_t)(sigma.p), C.uint64_t(n), tabW.p,
		cfr(&beta), cfr(&gamma), cfr(&u), cfr(&u2), nil), "ratio")
}

func scanMul(z dvec, n int) { check(C.sp1_fr_scan_mul(z.p, C.uint64_t(n), nil), "scan_mul") }

func lagrangeOpenings(d *device, qcp dvec, n int, u, u2, zeta, scale fr.Element) (out [6]fr.Element) {
	check(C.sp1_plonk_lagrange_openings(cfr(&out[0]), d.values.p, (*C.uint32_t)(d.wires.p),
		(*C.uint32_t)(d.sigma.p), qcp.p, C.uint64_t(n), d.tabW.p, cfr(&u), cfr(&u2), cfr(&zeta), cfr(&scale), nil),
		"Lagrange openings")
	return
}

func evalPartials(p dvec, n int, z fr.Element, chunk int) []fr.Element {
	out := make([]fr.Element, (n+chunk-1)/chunk)
	check(C.sp1_fr_eval_partials(cfr(&out[0]), p.p, C.uint64_t(n), cfr(&z), C.uint64_t(chunk), nil), "eval_partials")
	return out
}

func divXMinusA(out, f dvec, n int, a fr.Element, carries []fr.Element, chunk int) {
	check(C.sp1_fr_div_xma(out.p, f.p, C.uint64_t(n), cfr(&a), cfr(&carries[0]), C.uint64_t(chunk), nil), "div_xma")
}

func scatter(dst, pos dvec, vals []fr.Element) {
	check(C.sp1_fr_scatter(dst.p, (*C.uint32_t)(pos.p), cfr(&vals[0]), C.uint64_t(len(vals)), nil), "scatter")
}

func expand(dst, idx dvec, table []fr.Element, n int) {
	check(C.sp1_fr_expand(dst.p, (*C.uint16_t)(idx.p), cfr(&table[0]), C.uint32_t(len(table)), C.uint64_t(n), nil),
		"expand")
}

// The MSM kernels return one point per window in extended Jacobian coordinates.
type xyzz struct{ X, Y, ZZ, ZZZ fp.Element }
type xyzzG2 struct{ X, Y, ZZ, ZZZ curve.E2 }

// msmWindow returns the width of the windows of an MSM of n points. Every window adds each point to a
// bucket, so fewer, wider windows are faster until their 2^(c-1) buckets hold only a few points each.
// The wider windows take two gigabytes of workspace, which a device that is short of memory lacks.
func msmWindow(n int) int {
	if n >= 1<<25 && freeMemory() >= 3<<30 {
		return 20
	}
	return 16
}

// msm returns sum_i scalars[i] * points[i] for n device-resident scalars and points.
func msm(scalars, points dvec, n int) curve.G1Affine {
	var windows [32]xyzz
	var nw C.uint32_t
	c := msmWindow(n)
	check(C.sp1_msm_g1(unsafe.Pointer(&windows[0]), &nw, scalars.p, points.p, C.uint64_t(n), C.uint32_t(c), nil), "msm")
	var acc curve.G1Jac
	for i := int(nw) - 1; i >= 0; i-- {
		for k := 0; k < c; k++ {
			acc.DoubleAssign()
		}
		if w := windows[i]; !w.ZZ.IsZero() {
			var zzInv, zzzInv fp.Element
			zzInv.Inverse(&w.ZZ)
			zzzInv.Inverse(&w.ZZZ)
			var a curve.G1Affine
			a.X.Mul(&w.X, &zzInv)
			a.Y.Mul(&w.Y, &zzzInv)
			acc.AddMixed(&a)
		}
	}
	var r curve.G1Affine
	r.FromJacobian(&acc)
	return r
}

func msmG2(scalars, points dvec, n int) curve.G2Affine {
	var windows [32]xyzzG2
	var nw C.uint32_t
	c := msmWindow(n)
	check(C.sp1_msm_g2(unsafe.Pointer(&windows[0]), &nw, scalars.p, points.p, C.uint64_t(n), C.uint32_t(c), nil), "msm_g2")
	var acc curve.G2Jac
	for i := int(nw) - 1; i >= 0; i-- {
		for k := 0; k < c; k++ {
			acc.DoubleAssign()
		}
		if w := windows[i]; !w.ZZ.IsZero() {
			var zzInv, zzzInv curve.E2
			zzInv.Inverse(&w.ZZ)
			zzzInv.Inverse(&w.ZZZ)
			var a curve.G2Affine
			a.X.Mul(&w.X, &zzInv)
			a.Y.Mul(&w.Y, &zzzInv)
			acc.AddMixed(&a)
		}
	}
	var r curve.G2Affine
	r.FromJacobian(&acc)
	return r
}

// msmHost is msm for host-resident points and scalars, which are uploaded for the call.
func msmHost(points []curve.G1Affine, scalars []fr.Element) curve.G1Affine {
	if len(scalars) == 0 {
		return curve.G1Affine{}
	}
	dp, ds := upload(points[:len(scalars)]), upload(scalars)
	defer dp.free()
	defer ds.free()
	return msm(ds, dp, len(scalars))
}

// decompressG1 decodes points from gnark's compressed encoding on the GPU.
func decompressG1(dst []curve.G1Affine, src []byte) error {
	in, out := upload(src), allocBytes(len(dst)*curve.SizeOfG1AffineUncompressed, len(dst))
	defer in.free()
	defer out.free()
	if err := decompressG1Device(out, in, len(dst), nil); err != nil {
		return err
	}
	d2h(unsafe.Pointer(&dst[0]), out, len(dst)*curve.SizeOfG1AffineUncompressed)
	return nil
}

// decompressG1Device decodes n compressed points on the device, once the stream gets to it.
func decompressG1Device(dst, src dvec, n int, stream unsafe.Pointer) error {
	var bad C.int
	check(C.sp1_g1_decompress(dst.p, src.p, C.uint64_t(n), &bad, stream), "g1_decompress")
	if bad != 0 {
		return errors.New("gpu: invalid compressed G1 point")
	}
	return nil
}
