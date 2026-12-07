//! Zero-dependency IEEE-754 single- (`RV32F`) and double-precision (`RV32D`) soft-float FPU.

pub const FFLAGS_NX: u32 = 1 << 0; // Inexact
pub const FFLAGS_UF: u32 = 1 << 1; // Underflow
pub const FFLAGS_OF: u32 = 1 << 2; // Overflow
pub const FFLAGS_DZ: u32 = 1 << 3; // Divide by Zero
pub const FFLAGS_NV: u32 = 1 << 4; // Invalid Operation

pub const RM_RNE: u8 = 0;
pub const RM_RTZ: u8 = 1;
pub const RM_RDN: u8 = 2;
pub const RM_RUP: u8 = 3;
pub const RM_RMM: u8 = 4;

pub const CANON_QNAN_F32: u32 = 0x7FC0_0000;
pub const CANON_QNAN_F64: u64 = 0x7FF8_0000_0000_0000;

/// Boxes a 32-bit `f32` bit pattern into a 64-bit NaN-boxed FPR value.
#[inline(always)]
pub const fn box_f32(val: u32) -> u64 {
    0xFFFF_FFFF_0000_0000 | (val as u64)
}

/// Unboxes an `f32` from a 64-bit FPR register (invalid NaN-box -> canonical quiet NaN).
#[inline(always)]
pub const fn unbox_f32(raw: u64) -> u32 {
    if (raw >> 32) == 0xFFFF_FFFF {
        raw as u32
    } else {
        CANON_QNAN_F32
    }
}

/// Format parameters unifying IEEE-754 single and double precision over `u128` significands.
#[derive(Clone, Copy)]
struct Fmt {
    mant_bits: u32,
    max_exp: i32,
    bias: i32,
    canon_qnan: u64,
    sign_bit: u64,
}

const FMT_F32: Fmt = Fmt {
    mant_bits: 23,
    max_exp: 0xFF,
    bias: 127,
    canon_qnan: CANON_QNAN_F32 as u64,
    sign_bit: 1u64 << 31,
};

const FMT_F64: Fmt = Fmt {
    mant_bits: 52,
    max_exp: 0x7FF,
    bias: 1023,
    canon_qnan: CANON_QNAN_F64,
    sign_bit: 1u64 << 63,
};

#[derive(Clone, Copy)]
enum Class {
    Zero(bool),
    Finite { sign: bool, exp: i32, sig: u128 },
    Inf(bool),
    NaN { signaling: bool },
}

fn unpack(fmt: Fmt, bits: u64) -> Class {
    let sign = (bits & fmt.sign_bit) != 0;
    let frac_mask = (1u64 << fmt.mant_bits) - 1;
    let exp_raw = ((bits >> fmt.mant_bits) & (fmt.max_exp as u64)) as i32;
    let frac = bits & frac_mask;

    if exp_raw == fmt.max_exp {
        if frac == 0 {
            Class::Inf(sign)
        } else {
            let quiet_bit = 1u64 << (fmt.mant_bits - 1);
            Class::NaN {
                signaling: (frac & quiet_bit) == 0,
            }
        }
    } else if exp_raw == 0 {
        if frac == 0 {
            Class::Zero(sign)
        } else {
            let shift = frac.leading_zeros() - (64 - fmt.mant_bits);
            let sig = (frac as u128) << shift;
            Class::Finite {
                sign,
                exp: 1 - (shift as i32),
                sig,
            }
        }
    } else {
        let sig = ((1u64 << fmt.mant_bits) | frac) as u128;
        Class::Finite {
            sign,
            exp: exp_raw,
            sig,
        }
    }
}

fn pack_raw(fmt: Fmt, sign: bool, exp: i32, sig: u128) -> u64 {
    let s = if sign { fmt.sign_bit } else { 0 };
    let frac_mask = (1u64 << fmt.mant_bits) - 1;
    s | (((exp as u64) & (fmt.max_exp as u64)) << fmt.mant_bits) | ((sig as u64) & frac_mask)
}

fn pack_inf(fmt: Fmt, sign: bool) -> u64 {
    let s = if sign { fmt.sign_bit } else { 0 };
    s | ((fmt.max_exp as u64) << fmt.mant_bits)
}

fn pack_zero(fmt: Fmt, sign: bool) -> u64 {
    if sign {
        fmt.sign_bit
    } else {
        0
    }
}

#[inline]
fn round_increment(rm: u8, sign: bool, lsb: u128, guard3: u128) -> bool {
    match rm {
        RM_RNE => guard3 > 4 || (guard3 == 4 && (lsb & 1) != 0),
        RM_RTZ => false,
        RM_RDN => sign && guard3 != 0,
        RM_RUP => !sign && guard3 != 0,
        RM_RMM => guard3 >= 4,
        _ => false,
    }
}

#[inline]
fn shift_right_sticky(val: u128, shift: u32) -> u128 {
    if shift == 0 {
        val
    } else if shift >= 128 {
        if val != 0 {
            1
        } else {
            0
        }
    } else {
        let lost_mask = (1u128 << shift) - 1;
        let sticky = if (val & lost_mask) != 0 { 1 } else { 0 };
        (val >> shift) | sticky
    }
}

/// Normalizes and rounds `(sign, exp, sig)` where bit `fmt.mant_bits + 3` is the integer bit
/// (i.e. 3 extra guard/round/sticky bits at the bottom of `sig`).
fn round_and_pack(fmt: Fmt, rm: u8, sign: bool, mut exp: i32, mut sig: u128) -> (u64, u32) {
    if sig == 0 {
        return (pack_zero(fmt, sign), 0);
    }
    let norm_pos = fmt.mant_bits + 3;
    let msb = 127 - sig.leading_zeros();
    if msb > norm_pos {
        let sh = msb - norm_pos;
        sig = shift_right_sticky(sig, sh);
        exp += sh as i32;
    } else if msb < norm_pos {
        let sh = norm_pos - msb;
        sig <<= sh;
        exp -= sh as i32;
    }

    let mut flags = 0u32;

    if exp <= 0 {
        // Compute unbounded-exponent rounded magnitude to detect tininess AFTER rounding.
        let unbounded_inexact = (sig & 0x7) != 0;
        let unbounded_inc = round_increment(rm, sign, (sig >> 3) & 1, sig & 0x7);
        let unbounded_sig = (sig >> 3) + (unbounded_inc as u128);
        let is_tiny = exp < 0 || unbounded_sig < (1u128 << fmt.mant_bits);

        let sub_shift = (1 - exp) as u32;
        sig = shift_right_sticky(sig, sub_shift);
        let guard3 = sig & 0x7;
        let inc = round_increment(rm, sign, (sig >> 3) & 1, guard3);
        let rounded = (sig >> 3) + (inc as u128);
        if guard3 != 0 || unbounded_inexact {
            flags |= FFLAGS_NX;
            if is_tiny {
                flags |= FFLAGS_UF;
            }
        }
        if rounded == 0 {
            return (pack_zero(fmt, sign), flags);
        }
        if rounded >= (1u128 << fmt.mant_bits) {
            return (pack_raw(fmt, sign, 1, 0), flags);
        }
        return (pack_raw(fmt, sign, 0, rounded), flags);
    }

    let guard3 = sig & 0x7;
    if guard3 != 0 {
        flags |= FFLAGS_NX;
    }
    let inc = round_increment(rm, sign, (sig >> 3) & 1, guard3);
    let mut rounded = (sig >> 3) + (inc as u128);
    if rounded >= (1u128 << (fmt.mant_bits + 1)) {
        rounded >>= 1;
        exp += 1;
    }

    if exp >= fmt.max_exp {
        flags |= FFLAGS_OF | FFLAGS_NX;
        let overflow_inf = match rm {
            RM_RTZ => false,
            RM_RDN => sign,
            RM_RUP => !sign,
            _ => true,
        };
        let bits = if overflow_inf {
            pack_inf(fmt, sign)
        } else {
            pack_raw(fmt, sign, fmt.max_exp - 1, (1u128 << fmt.mant_bits) - 1)
        };
        return (bits, flags);
    }

    (pack_raw(fmt, sign, exp, rounded), flags)
}

/// Core IEEE-754 `a * b + c` (or `neg` combinations) using single rounding in `u128`.
fn fma_fmt(fmt: Fmt, rm: u8, a_bits: u64, b_bits: u64, c_bits: u64) -> (u64, u32) {
    let ca = unpack(fmt, a_bits);
    let cb = unpack(fmt, b_bits);
    let cc = unpack(fmt, c_bits);

    let snan = matches!(ca, Class::NaN { signaling: true })
        || matches!(cb, Class::NaN { signaling: true })
        || matches!(cc, Class::NaN { signaling: true });
    let any_nan = matches!(ca, Class::NaN { .. })
        || matches!(cb, Class::NaN { .. })
        || matches!(cc, Class::NaN { .. });

    // Inf * 0 or 0 * Inf raises NV even when c is quiet NaN (per IEEE-754 / RISC-V).
    let inf_zero = (matches!(ca, Class::Inf(_)) && matches!(cb, Class::Zero(_)))
        || (matches!(ca, Class::Zero(_)) && matches!(cb, Class::Inf(_)));
    if inf_zero || snan {
        return (fmt.canon_qnan, FFLAGS_NV);
    }
    if any_nan {
        return (fmt.canon_qnan, 0);
    }

    let prod_sign = match (&ca, &cb) {
        (Class::Inf(sa), Class::Inf(sb))
        | (Class::Inf(sa), Class::Finite { sign: sb, .. })
        | (Class::Finite { sign: sa, .. }, Class::Inf(sb))
        | (Class::Finite { sign: sa, .. }, Class::Finite { sign: sb, .. })
        | (Class::Zero(sa), Class::Zero(sb))
        | (Class::Zero(sa), Class::Finite { sign: sb, .. })
        | (Class::Finite { sign: sa, .. }, Class::Zero(sb)) => sa ^ sb,
        _ => unreachable!(),
    };

    match (ca, cb) {
        (Class::Inf(_), _) | (_, Class::Inf(_)) => {
            if let Class::Inf(sc) = cc {
                if sc != prod_sign {
                    return (fmt.canon_qnan, FFLAGS_NV);
                }
            }
            (pack_inf(fmt, prod_sign), 0)
        }
        (Class::Zero(_), _) | (_, Class::Zero(_)) => match cc {
            Class::Inf(sc) => (pack_inf(fmt, sc), 0),
            Class::Zero(sc) => {
                let s = if prod_sign == sc { sc } else { rm == RM_RDN };
                (pack_zero(fmt, s), 0)
            }
            Class::Finite { sign: sc, exp, sig } => round_and_pack(fmt, rm, sc, exp, sig << 3),
            Class::NaN { .. } => unreachable!(),
        },
        (
            Class::Finite {
                sign: sa,
                exp: ea,
                sig: ma,
            },
            Class::Finite {
                sign: sb,
                exp: eb,
                sig: mb,
            },
        ) => {
            let p_sign = sa ^ sb;
            // ma, mb each have MSB at mant_bits (23 or 52). ma * mb fits <= 106 bits.
            // Position binary point + guard: place product MSB around bit `norm_prod`.
            // Use `align_pos = 110`: ma*mb << (110 - 2*mant_bits) gives headroom at top (bits 127..110)
            // and 110 bits for low-order alignment & sticky bit!
            let shift_base = 110 - 2 * fmt.mant_bits;
            let p_sig = (ma * mb) << shift_base;
            let p_exp = ea + eb - fmt.bias; // biased exponent relative to bit `110`!

            match cc {
                Class::Inf(sc) => (pack_inf(fmt, sc), 0),
                Class::Zero(_) => round_and_pack(
                    fmt,
                    rm,
                    p_sign,
                    p_exp - (110 - (fmt.mant_bits as i32 + 3)),
                    p_sig,
                ),
                Class::Finite {
                    sign: sc,
                    exp: ec,
                    sig: mc,
                } => {
                    let c_sig0 = mc << (110 - fmt.mant_bits);
                    let p_aligned = p_sig; // bit `110` corresponds to biased exponent `p_exp`

                    let (res_sign, res_exp, res_sig) = if p_sign == sc {
                        if p_exp >= ec {
                            let s = shift_right_sticky(c_sig0, (p_exp - ec) as u32);
                            let sum = p_aligned + s;
                            (p_sign, p_exp - (110 - (fmt.mant_bits as i32 + 3)), sum)
                        } else {
                            let s = shift_right_sticky(p_aligned, (ec - p_exp) as u32);
                            let sum = c_sig0 + s;
                            (sc, ec - (110 - (fmt.mant_bits as i32 + 3)), sum)
                        }
                    } else if p_exp > ec || (p_exp == ec && p_aligned > c_sig0) {
                        let (diff, out_exp) =
                            exact_sub(p_aligned, p_exp, c_sig0, ec, fmt.mant_bits);
                        if diff == 0 {
                            return (pack_zero(fmt, rm == RM_RDN), 0);
                        }
                        (p_sign, out_exp, diff)
                    } else if ec > p_exp || c_sig0 > p_aligned {
                        let (diff, out_exp) =
                            exact_sub(c_sig0, ec, p_aligned, p_exp, fmt.mant_bits);
                        if diff == 0 {
                            return (pack_zero(fmt, rm == RM_RDN), 0);
                        }
                        (sc, out_exp, diff)
                    } else {
                        return (pack_zero(fmt, rm == RM_RDN), 0);
                    };
                    round_and_pack(fmt, rm, res_sign, res_exp, res_sig)
                }
                Class::NaN { .. } => unreachable!(),
            }
        }
        (Class::NaN { .. }, _) | (_, Class::NaN { .. }) => unreachable!(),
    }
}

/// Exact subtraction `hi - lo` where bit `110` of `hi` has biased exponent `e_hi` and bit `110`
/// of `lo` has biased exponent `e_lo` (`val(hi) > val(lo)`). Returns `(sig, exp)` normalized to
/// `round_and_pack` bit `mant_bits + 3`.
fn exact_sub(hi: u128, e_hi: i32, lo: u128, e_lo: i32, mant_bits: u32) -> (u128, i32) {
    let diff_e = (e_hi - e_lo) as u32;
    if diff_e == 0 {
        let d = hi - lo;
        let out_e = e_hi - (110 - (mant_bits as i32 + 3));
        return (d, out_e);
    }
    if diff_e >= 120 {
        // lo < 2^-120 * bit 110 -> shift hi up by 14 (since msb <= 111, << 14 fits <= 125) and subtract 1
        let d = (hi << 14) - 1;
        let out_e = e_hi - (124 - (mant_bits as i32 + 3));
        return (d, out_e);
    }
    // Scale `hi` up slightly when diff_e is small so low bits aren't prematurely merged into sticky
    let headroom = hi.leading_zeros().min(diff_e);
    let hi_s = hi << headroom;
    let lo_shift = diff_e - headroom;
    let lo_s = shift_right_sticky(lo, lo_shift);
    let d = hi_s - lo_s;
    let out_e = e_hi - ((110 + headroom as i32) - (mant_bits as i32 + 3));
    (d, out_e)
}

fn add_sub_fmt(fmt: Fmt, rm: u8, a_bits: u64, b_bits: u64, sub: bool) -> (u64, u32) {
    let b_adj = if sub { b_bits ^ fmt.sign_bit } else { b_bits };
    let one = pack_raw(fmt, false, fmt.bias, 1u128 << fmt.mant_bits);
    fma_fmt(fmt, rm, a_bits, one, b_adj)
}

fn mul_fmt(fmt: Fmt, rm: u8, a_bits: u64, b_bits: u64) -> (u64, u32) {
    let zero_pos = 0u64;
    // Wait: fma(a, b, +0) fails exact sign of -0.0 * x + (+0) => +0 instead of -0!
    // Handle zero explicitly for mul_fmt sign preservation!
    let ca = unpack(fmt, a_bits);
    let cb = unpack(fmt, b_bits);
    if matches!(ca, Class::NaN { signaling: true }) || matches!(cb, Class::NaN { signaling: true })
    {
        return (fmt.canon_qnan, FFLAGS_NV);
    }
    if matches!(ca, Class::NaN { .. }) || matches!(cb, Class::NaN { .. }) {
        return (fmt.canon_qnan, 0);
    }
    match (ca, cb) {
        (Class::Inf(_), Class::Zero(_)) | (Class::Zero(_), Class::Inf(_)) => {
            (fmt.canon_qnan, FFLAGS_NV)
        }
        (Class::Inf(sa), Class::Inf(sb))
        | (Class::Inf(sa), Class::Finite { sign: sb, .. })
        | (Class::Finite { sign: sa, .. }, Class::Inf(sb)) => (pack_inf(fmt, sa ^ sb), 0),
        (Class::Zero(sa), Class::Zero(sb))
        | (Class::Zero(sa), Class::Finite { sign: sb, .. })
        | (Class::Finite { sign: sa, .. }, Class::Zero(sb)) => (pack_zero(fmt, sa ^ sb), 0),
        (Class::Finite { .. }, Class::Finite { .. }) => fma_fmt(fmt, rm, a_bits, b_bits, zero_pos),
        _ => unreachable!(),
    }
}

fn div_fmt(fmt: Fmt, rm: u8, a_bits: u64, b_bits: u64) -> (u64, u32) {
    let ca = unpack(fmt, a_bits);
    let cb = unpack(fmt, b_bits);
    if matches!(ca, Class::NaN { signaling: true }) || matches!(cb, Class::NaN { signaling: true })
    {
        return (fmt.canon_qnan, FFLAGS_NV);
    }
    if matches!(ca, Class::NaN { .. }) || matches!(cb, Class::NaN { .. }) {
        return (fmt.canon_qnan, 0);
    }
    match (ca, cb) {
        (Class::Inf(_), Class::Inf(_)) | (Class::Zero(_), Class::Zero(_)) => {
            (fmt.canon_qnan, FFLAGS_NV)
        }
        (Class::Inf(sa), Class::Zero(sb)) | (Class::Inf(sa), Class::Finite { sign: sb, .. }) => {
            (pack_inf(fmt, sa ^ sb), 0)
        }
        (Class::Zero(sa), Class::Inf(sb))
        | (Class::Zero(sa), Class::Finite { sign: sb, .. })
        | (Class::Finite { sign: sa, .. }, Class::Inf(sb)) => (pack_zero(fmt, sa ^ sb), 0),
        (Class::Finite { sign: sa, .. }, Class::Zero(sb)) => (pack_inf(fmt, sa ^ sb), FFLAGS_DZ),
        (
            Class::Finite {
                sign: sa,
                exp: ea,
                sig: ma,
            },
            Class::Finite {
                sign: sb,
                exp: eb,
                sig: mb,
            },
        ) => {
            let sign = sa ^ sb;
            // Scale `ma` so quotient sits comfortably >= norm_pos (`mant_bits + 3`):
            // Shift `ma` by `mant_bits + 6`: max shift `52 + 58 = 110 <= 128`.
            let sh = fmt.mant_bits + 6;
            let num = ma << sh;
            let q = num / mb;
            let rem = num % mb;
            let sticky = u128::from(rem != 0);
            let q_sig = q | sticky;
            // Unshifted bit `mant_bits` of `q` corresponds to exponent `ea - eb + bias - (sh - mant_bits)`:
            // Since `round_and_pack` expects norm bit at `mant_bits + 3`:
            let q_exp = ea - eb + fmt.bias - ((sh - (fmt.mant_bits + 3)) as i32);
            round_and_pack(fmt, rm, sign, q_exp, q_sig)
        }
        _ => unreachable!(),
    }
}

fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

fn sqrt_fmt(fmt: Fmt, rm: u8, a_bits: u64) -> (u64, u32) {
    match unpack(fmt, a_bits) {
        Class::NaN { signaling } => (fmt.canon_qnan, if signaling { FFLAGS_NV } else { 0 }),
        Class::Zero(s) => (pack_zero(fmt, s), 0),
        Class::Inf(false) => (pack_inf(fmt, false), 0),
        Class::Inf(true) | Class::Finite { sign: true, .. } => (fmt.canon_qnan, FFLAGS_NV),
        Class::Finite {
            sign: false,
            exp,
            sig,
        } => {
            let unbiased = exp - fmt.bias;
            // Make exponent even: sig is normalized at `mant_bits`.
            // Shift so `sqrt(rad)` has MSB at `mant_bits + 3`: need rad's MSB at `2 * (mant_bits + 3)`.
            let target_lsb = fmt.mant_bits + 3;
            let (rad, res_exp) = if (unbiased & 1) == 0 {
                (sig << (fmt.mant_bits + 6), (unbiased >> 1) + fmt.bias)
            } else {
                (sig << (fmt.mant_bits + 7), ((unbiased - 1) >> 1) + fmt.bias)
            };
            let q = isqrt_u128(rad);
            let sticky = u128::from(q * q != rad);
            let _ = target_lsb;
            round_and_pack(fmt, rm, false, res_exp, q | sticky)
        }
    }
}

fn fmin_fmax(fmt: Fmt, is_max: bool, a_bits: u64, b_bits: u64) -> (u64, u32) {
    let ca = unpack(fmt, a_bits);
    let cb = unpack(fmt, b_bits);
    let nv = if matches!(ca, Class::NaN { signaling: true })
        || matches!(cb, Class::NaN { signaling: true })
    {
        FFLAGS_NV
    } else {
        0
    };
    match (ca, cb) {
        (Class::NaN { .. }, Class::NaN { .. }) => (fmt.canon_qnan, nv),
        (Class::NaN { .. }, _) => (b_bits, nv),
        (_, Class::NaN { .. }) => (a_bits, nv),
        (Class::Zero(sa), Class::Zero(_sb)) => {
            if is_max {
                if !sa {
                    (a_bits, 0)
                } else {
                    (b_bits, 0)
                }
            } else if sa {
                (a_bits, 0)
            } else {
                (b_bits, 0)
            }
        }
        _ => {
            let lt = cmp_lt(fmt, a_bits, b_bits).0;
            let pick_a = if is_max { !lt } else { lt };
            (if pick_a { a_bits } else { b_bits }, 0)
        }
    }
}

fn cmp_lt(fmt: Fmt, a_bits: u64, b_bits: u64) -> (bool, bool) {
    let ca = unpack(fmt, a_bits);
    let cb = unpack(fmt, b_bits);
    if matches!(ca, Class::NaN { .. }) || matches!(cb, Class::NaN { .. }) {
        return (false, true);
    }
    match (ca, cb) {
        (Class::Zero(_), Class::Zero(_)) => (false, false),
        _ => {
            let sa = (a_bits & fmt.sign_bit) != 0;
            let sb = (b_bits & fmt.sign_bit) != 0;
            if sa != sb {
                (sa, false)
            } else if sa {
                (a_bits > b_bits, false)
            } else {
                (a_bits < b_bits, false)
            }
        }
    }
}

fn cmp_eq(fmt: Fmt, a_bits: u64, b_bits: u64) -> (u32, u32) {
    let ca = unpack(fmt, a_bits);
    let cb = unpack(fmt, b_bits);
    if matches!(ca, Class::NaN { signaling: true }) || matches!(cb, Class::NaN { signaling: true })
    {
        return (0, FFLAGS_NV);
    }
    if matches!(ca, Class::NaN { .. }) || matches!(cb, Class::NaN { .. }) {
        return (0, 0);
    }
    let eq = match (ca, cb) {
        (Class::Zero(_), Class::Zero(_)) => true,
        _ => a_bits == b_bits,
    };
    (u32::from(eq), 0)
}

fn fclass_fmt(fmt: Fmt, a_bits: u64) -> u32 {
    let sign = (a_bits & fmt.sign_bit) != 0;
    let exp = (a_bits >> fmt.mant_bits) & (fmt.max_exp as u64);
    let frac = a_bits & ((1u64 << fmt.mant_bits) - 1);
    if exp == (fmt.max_exp as u64) {
        if frac == 0 {
            if sign {
                1 << 0 // -Inf
            } else {
                1 << 7 // +Inf
            }
        } else {
            let quiet_bit = 1u64 << (fmt.mant_bits - 1);
            if (frac & quiet_bit) == 0 {
                1 << 8 // signaling NaN
            } else {
                1 << 9 // quiet NaN
            }
        }
    } else if exp == 0 {
        if frac == 0 {
            if sign {
                1 << 3 // -0
            } else {
                1 << 4 // +0
            }
        } else if sign {
            1 << 2 // -subnormal
        } else {
            1 << 5 // +subnormal
        }
    } else if sign {
        1 << 1 // -normal
    } else {
        1 << 6 // +normal
    }
}

fn float_to_int(fmt: Fmt, rm: u8, a_bits: u64, signed: bool) -> (u32, u32) {
    match unpack(fmt, a_bits) {
        Class::NaN { .. } => (if signed { i32::MAX as u32 } else { u32::MAX }, FFLAGS_NV),
        Class::Inf(sign) => (
            match (signed, sign) {
                (true, true) => i32::MIN as u32,
                (true, false) => i32::MAX as u32,
                (false, true) => 0,
                (false, false) => u32::MAX,
            },
            FFLAGS_NV,
        ),
        Class::Zero(_) => (0, 0),
        Class::Finite { sign, exp, sig } => {
            let e_unbiased = exp - fmt.bias;
            let shift = (fmt.mant_bits as i32) - e_unbiased;
            let (mag, frac_rem): (u128, u128) = if shift <= 0 {
                let lsh = (-shift) as u32;
                if lsh >= 34 {
                    // Guaranteed out of 32-bit range
                    return (
                        match (signed, sign) {
                            (true, true) => i32::MIN as u32,
                            (true, false) => i32::MAX as u32,
                            (false, true) => 0,
                            (false, false) => u32::MAX,
                        },
                        FFLAGS_NV,
                    );
                }
                (sig << lsh, 0)
            } else if shift >= 120 {
                (0, 1) // 0 < |val| < 1
            } else {
                let sh = shift as u32;
                let g3 = shift_right_sticky(sig, sh.saturating_sub(3)) & 0x7;
                (sig >> sh, g3)
            };

            let inc = if frac_rem != 0 {
                let r = if shift >= 3 {
                    frac_rem
                } else {
                    // Exact 1 or 2-bit fraction scaled into 3-bit guard position
                    (sig & ((1u128 << (shift as u32)) - 1)) << (3 - (shift as u32))
                };
                round_increment(rm, sign, mag & 1, r)
            } else {
                false
            };
            let mag_rounded = mag + (inc as u128);
            let nx = u32::from(frac_rem != 0) * FFLAGS_NX;

            if signed {
                let limit = if sign {
                    0x8000_0000u128
                } else {
                    0x7FFF_FFFFu128
                };
                if mag_rounded > limit {
                    return (
                        if sign {
                            i32::MIN as u32
                        } else {
                            i32::MAX as u32
                        },
                        FFLAGS_NV,
                    );
                }
                let val = if sign {
                    (-(mag_rounded as i64)) as i32 as u32
                } else {
                    mag_rounded as u32
                };
                (val, nx)
            } else {
                if sign && mag_rounded > 0 {
                    return (0, FFLAGS_NV);
                }
                if mag_rounded > (u32::MAX as u128) {
                    return (u32::MAX, FFLAGS_NV);
                }
                (mag_rounded as u32, nx)
            }
        }
    }
}

fn int_to_float(fmt: Fmt, rm: u8, val: u32, signed: bool) -> (u64, u32) {
    if val == 0 {
        return (pack_zero(fmt, false), 0);
    }
    let (sign, mag) = if signed {
        let s = (val as i32) < 0;
        let m = (val as i32).unsigned_abs() as u128;
        (s, m)
    } else {
        (false, val as u128)
    };
    round_and_pack(fmt, rm, sign, fmt.bias + (fmt.mant_bits as i32 + 3), mag)
}

fn convert_float(src_fmt: Fmt, dst_fmt: Fmt, rm: u8, bits: u64) -> (u64, u32) {
    match unpack(src_fmt, bits) {
        Class::NaN { signaling } => (dst_fmt.canon_qnan, if signaling { FFLAGS_NV } else { 0 }),
        Class::Inf(s) => (pack_inf(dst_fmt, s), 0),
        Class::Zero(s) => (pack_zero(dst_fmt, s), 0),
        Class::Finite { sign, exp, sig } => {
            let unbiased = exp - src_fmt.bias;
            let dst_exp =
                unbiased + dst_fmt.bias + (dst_fmt.mant_bits as i32 - src_fmt.mant_bits as i32 + 3);
            round_and_pack(dst_fmt, rm, sign, dst_exp, sig)
        }
    }
}

// --- Public Single-Precision (`RV32F`) Operations ---

pub fn f32_add(rm: u8, a: u32, b: u32) -> (u32, u32) {
    let (r, f) = add_sub_fmt(FMT_F32, rm, a as u64, b as u64, false);
    (r as u32, f)
}
pub fn f32_sub(rm: u8, a: u32, b: u32) -> (u32, u32) {
    let (r, f) = add_sub_fmt(FMT_F32, rm, a as u64, b as u64, true);
    (r as u32, f)
}
pub fn f32_mul(rm: u8, a: u32, b: u32) -> (u32, u32) {
    let (r, f) = mul_fmt(FMT_F32, rm, a as u64, b as u64);
    (r as u32, f)
}
pub fn f32_div(rm: u8, a: u32, b: u32) -> (u32, u32) {
    let (r, f) = div_fmt(FMT_F32, rm, a as u64, b as u64);
    (r as u32, f)
}
pub fn f32_sqrt(rm: u8, a: u32) -> (u32, u32) {
    let (r, f) = sqrt_fmt(FMT_F32, rm, a as u64);
    (r as u32, f)
}
pub fn f32_fma(rm: u8, a: u32, b: u32, c: u32, neg_ab: bool, neg_c: bool) -> (u32, u32) {
    let a_adj = if neg_ab { a ^ (1 << 31) } else { a };
    let c_adj = if neg_c { c ^ (1 << 31) } else { c };
    let (r, f) = fma_fmt(FMT_F32, rm, a_adj as u64, b as u64, c_adj as u64);
    (r as u32, f)
}
pub fn f32_min(a: u32, b: u32) -> (u32, u32) {
    let (r, f) = fmin_fmax(FMT_F32, false, a as u64, b as u64);
    (r as u32, f)
}
pub fn f32_max(a: u32, b: u32) -> (u32, u32) {
    let (r, f) = fmin_fmax(FMT_F32, true, a as u64, b as u64);
    (r as u32, f)
}
pub fn f32_eq(a: u32, b: u32) -> (u32, u32) {
    cmp_eq(FMT_F32, a as u64, b as u64)
}
pub fn f32_lt(a: u32, b: u32) -> (u32, u32) {
    let (lt, inv) = cmp_lt(FMT_F32, a as u64, b as u64);
    (u32::from(lt), if inv { FFLAGS_NV } else { 0 })
}
pub fn f32_le(a: u32, b: u32) -> (u32, u32) {
    let (lt, inv_lt) = cmp_lt(FMT_F32, a as u64, b as u64);
    let (eq, _) = cmp_eq(FMT_F32, a as u64, b as u64);
    (u32::from(lt || eq != 0), if inv_lt { FFLAGS_NV } else { 0 })
}
pub fn f32_class(a: u32) -> u32 {
    fclass_fmt(FMT_F32, a as u64)
}
pub fn f32_to_i32(rm: u8, a: u32) -> (u32, u32) {
    float_to_int(FMT_F32, rm, a as u64, true)
}
pub fn f32_to_u32(rm: u8, a: u32) -> (u32, u32) {
    float_to_int(FMT_F32, rm, a as u64, false)
}
pub fn i32_to_f32(rm: u8, v: u32) -> (u32, u32) {
    let (r, f) = int_to_float(FMT_F32, rm, v, true);
    (r as u32, f)
}
pub fn u32_to_f32(rm: u8, v: u32) -> (u32, u32) {
    let (r, f) = int_to_float(FMT_F32, rm, v, false);
    (r as u32, f)
}
pub fn f32_to_f64(rm: u8, a: u32) -> (u64, u32) {
    convert_float(FMT_F32, FMT_F64, rm, a as u64)
}

// --- Public Double-Precision (`RV32D`) Operations ---

pub fn f64_add(rm: u8, a: u64, b: u64) -> (u64, u32) {
    add_sub_fmt(FMT_F64, rm, a, b, false)
}
pub fn f64_sub(rm: u8, a: u64, b: u64) -> (u64, u32) {
    add_sub_fmt(FMT_F64, rm, a, b, true)
}
pub fn f64_mul(rm: u8, a: u64, b: u64) -> (u64, u32) {
    mul_fmt(FMT_F64, rm, a, b)
}
pub fn f64_div(rm: u8, a: u64, b: u64) -> (u64, u32) {
    div_fmt(FMT_F64, rm, a, b)
}
pub fn f64_sqrt(rm: u8, a: u64) -> (u64, u32) {
    sqrt_fmt(FMT_F64, rm, a)
}
pub fn f64_fma(rm: u8, a: u64, b: u64, c: u64, neg_ab: bool, neg_c: bool) -> (u64, u32) {
    let a_adj = if neg_ab { a ^ (1u64 << 63) } else { a };
    let c_adj = if neg_c { c ^ (1u64 << 63) } else { c };
    fma_fmt(FMT_F64, rm, a_adj, b, c_adj)
}
pub fn f64_min(a: u64, b: u64) -> (u64, u32) {
    fmin_fmax(FMT_F64, false, a, b)
}
pub fn f64_max(a: u64, b: u64) -> (u64, u32) {
    fmin_fmax(FMT_F64, true, a, b)
}
pub fn f64_eq(a: u64, b: u64) -> (u32, u32) {
    cmp_eq(FMT_F64, a, b)
}
pub fn f64_lt(a: u64, b: u64) -> (u32, u32) {
    let (lt, inv) = cmp_lt(FMT_F64, a, b);
    (u32::from(lt), if inv { FFLAGS_NV } else { 0 })
}
pub fn f64_le(a: u64, b: u64) -> (u32, u32) {
    let (lt, inv_lt) = cmp_lt(FMT_F64, a, b);
    let (eq, _) = cmp_eq(FMT_F64, a, b);
    (u32::from(lt || eq != 0), if inv_lt { FFLAGS_NV } else { 0 })
}
pub fn f64_class(a: u64) -> u32 {
    fclass_fmt(FMT_F64, a)
}
pub fn f64_to_i32(rm: u8, a: u64) -> (u32, u32) {
    float_to_int(FMT_F64, rm, a, true)
}
pub fn f64_to_u32(rm: u8, a: u64) -> (u32, u32) {
    float_to_int(FMT_F64, rm, a, false)
}
pub fn i32_to_f64(rm: u8, v: u32) -> (u64, u32) {
    int_to_float(FMT_F64, rm, v, true)
}
pub fn u32_to_f64(rm: u8, v: u32) -> (u64, u32) {
    int_to_float(FMT_F64, rm, v, false)
}
pub fn f64_to_f32(rm: u8, a: u64) -> (u32, u32) {
    let (r, f) = convert_float(FMT_F64, FMT_F32, rm, a);
    (r as u32, f)
}

// --- Public 64-bit Integer Conversions (`RV64F` / `RV64D`) ---

fn float_to_int64(fmt: Fmt, rm: u8, a_bits: u64, signed: bool) -> (u64, u32) {
    match unpack(fmt, a_bits) {
        Class::NaN { .. } => (if signed { i64::MAX as u64 } else { u64::MAX }, FFLAGS_NV),
        Class::Inf(sign) => (
            match (signed, sign) {
                (true, true) => i64::MIN as u64,
                (true, false) => i64::MAX as u64,
                (false, true) => 0,
                (false, false) => u64::MAX,
            },
            FFLAGS_NV,
        ),
        Class::Zero(_) => (0, 0),
        Class::Finite { sign, exp, sig } => {
            let e_unbiased = exp - fmt.bias;
            let shift = (fmt.mant_bits as i32) - e_unbiased;
            let (mag, frac_rem): (u128, u128) = if shift <= 0 {
                let lsh = (-shift) as u32;
                if lsh >= 66 {
                    return (
                        match (signed, sign) {
                            (true, true) => i64::MIN as u64,
                            (true, false) => i64::MAX as u64,
                            (false, true) => 0,
                            (false, false) => u64::MAX,
                        },
                        FFLAGS_NV,
                    );
                }
                (sig << lsh, 0)
            } else if shift >= 120 {
                (0, 1)
            } else {
                let sh = shift as u32;
                let g3 = shift_right_sticky(sig, sh.saturating_sub(3)) & 0x7;
                (sig >> sh, g3)
            };

            let inc = if frac_rem != 0 {
                let r = if shift >= 3 {
                    frac_rem
                } else {
                    (sig & ((1u128 << (shift as u32)) - 1)) << (3 - (shift as u32))
                };
                round_increment(rm, sign, mag & 1, r)
            } else {
                false
            };
            let mag_rounded = mag + (inc as u128);
            let nx = u32::from(frac_rem != 0) * FFLAGS_NX;

            if signed {
                let limit = if sign {
                    0x8000_0000_0000_0000u128
                } else {
                    0x7FFF_FFFF_FFFF_FFFFu128
                };
                if mag_rounded > limit {
                    return (
                        if sign {
                            i64::MIN as u64
                        } else {
                            i64::MAX as u64
                        },
                        FFLAGS_NV,
                    );
                }
                let val = if sign {
                    if mag_rounded == 0x8000_0000_0000_0000u128 {
                        i64::MIN as u64
                    } else {
                        (-(mag_rounded as i64)) as u64
                    }
                } else {
                    mag_rounded as u64
                };
                (val, nx)
            } else {
                if sign && mag_rounded > 0 {
                    return (0, FFLAGS_NV);
                }
                if mag_rounded > (u64::MAX as u128) {
                    return (u64::MAX, FFLAGS_NV);
                }
                (mag_rounded as u64, nx)
            }
        }
    }
}

fn int64_to_float(fmt: Fmt, rm: u8, val: u64, signed: bool) -> (u64, u32) {
    if val == 0 {
        return (pack_zero(fmt, false), 0);
    }
    let (sign, mag) = if signed {
        let s = (val as i64) < 0;
        let m = (val as i64).unsigned_abs() as u128;
        (s, m)
    } else {
        (false, val as u128)
    };
    round_and_pack(fmt, rm, sign, fmt.bias + (fmt.mant_bits as i32 + 3), mag)
}

pub fn f32_to_i64(rm: u8, a: u32) -> (u64, u32) {
    float_to_int64(FMT_F32, rm, a as u64, true)
}
pub fn f32_to_u64(rm: u8, a: u32) -> (u64, u32) {
    float_to_int64(FMT_F32, rm, a as u64, false)
}
pub fn i64_to_f32(rm: u8, v: u64) -> (u32, u32) {
    let (r, f) = int64_to_float(FMT_F32, rm, v, true);
    (r as u32, f)
}
pub fn u64_to_f32(rm: u8, v: u64) -> (u32, u32) {
    let (r, f) = int64_to_float(FMT_F32, rm, v, false);
    (r as u32, f)
}
pub fn f64_to_i64(rm: u8, a: u64) -> (u64, u32) {
    float_to_int64(FMT_F64, rm, a, true)
}
pub fn f64_to_u64(rm: u8, a: u64) -> (u64, u32) {
    float_to_int64(FMT_F64, rm, a, false)
}
pub fn i64_to_f64(rm: u8, v: u64) -> (u64, u32) {
    int64_to_float(FMT_F64, rm, v, true)
}
pub fn u64_to_f64(rm: u8, v: u64) -> (u64, u32) {
    int64_to_float(FMT_F64, rm, v, false)
}
