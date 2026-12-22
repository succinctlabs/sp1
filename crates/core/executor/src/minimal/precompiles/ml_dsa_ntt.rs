use crate::events::{ml_dsa_forward, ML_DSA_Q as Q, ML_DSA_ZETAS};
use sp1_jit::{Interrupt, SyscallContext};

fn inverse(poly: &mut [u32; 256]) {
    let mut k = 256;
    for stage in 0..8 {
        let len = 1 << stage;
        for block in poly.chunks_exact_mut(2 * len) {
            k -= 1;
            let z = u64::from(Q - ML_DSA_ZETAS[k]);
            let (left, right) = block.split_at_mut(len);
            for (x, y) in left.iter_mut().zip(right) {
                let diff = *x + Q - *y;
                *x = (*x + *y) % Q;
                *y = (u64::from(diff) * z % u64::from(Q)) as u32;
            }
        }
    }
    for x in poly {
        *x = (u64::from(*x) * 8_347_681 % u64::from(Q)) as u32;
    }
}

pub(crate) fn ml_dsa_ntt(
    ctx: &mut impl SyscallContext,
    ptr: u64,
    direction: u64,
) -> Result<Option<u64>, Interrupt> {
    assert!(ptr.is_multiple_of(8) && direction <= 1);
    ctx.read_write_slice_check(ptr, 128)?;
    let mut poly = [0; 256];
    for (pair, &word) in poly.as_chunks_mut::<2>().0.iter_mut().zip(ctx.mr_slice_unsafe(ptr, 128)) {
        pair[0] = word as u32;
        pair[1] = (word >> 32) as u32;
    }
    assert!(poly.iter().all(|&x| x < Q));
    if direction == 1 {
        inverse(&mut poly);
    } else {
        ml_dsa_forward(&mut poly, |_, _, _, _| {});
    }
    let words: [u64; 128] =
        std::array::from_fn(|i| u64::from(poly[2 * i]) | (u64::from(poly[2 * i + 1]) << 32));
    ctx.mw_slice_without_prot(ptr, &words);
    Ok(None)
}

pub(crate) fn ml_dsa_mac(
    ctx: &mut impl SyscallContext,
    ptr: u64,
    arg: u64,
) -> Result<Option<u64>, Interrupt> {
    assert!(ptr.is_multiple_of(4096) && arg == 0);
    ctx.read_write_slice_check(ptr, 481)?;
    let mut input = [0u64; 224];
    for (x, &word) in input.iter_mut().zip(ctx.mr_slice_without_prot(ptr, 224)) {
        *x = word;
    }
    // Each packed z word contains two unsigned 23-bit values, including
    // unused suffix entries if a candidate is rejected.
    assert!(input[96..].iter().all(|word| word & 0xff80_0000_ff80_0000 == 0));
    let mut out = [0u64; 257];
    for (x, &word) in out.iter_mut().zip(ctx.mr_slice_unsafe(ptr + 1792, 256)) {
        *x = word;
    }
    let mut count = 0;
    for words in input[..96].as_chunks::<3>().0 {
        for limb in 0..8 {
            let start = 24 * limb;
            let mut value = words[start / 64] >> (start % 64);
            if start % 64 > 40 {
                value |= words[start / 64 + 1] << (64 - start % 64);
            }
            let x = value & 0x7fffff;
            if x < u64::from(Q) {
                let z = (input[96 + count / 2] >> (32 * (count % 2))) & 0xffff_ffff;
                out[count] = out[count].checked_add(x * z).unwrap();
                count += 1;
            }
        }
    }
    out[256] = count as u64;
    ctx.mw_slice_without_prot(ptr + 1792, &out);
    Ok(None)
}
