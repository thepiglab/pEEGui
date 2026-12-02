//! IEEE half precision to f32 (exact for every value; the f16 bundles store matrices as float16).

/// float16 bits -> f32, exact (normals, subnormals, infinities, NaN).
#[inline(always)]
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h & 0x8000) as u32) << 16;
    let em = (h & 0x7fff) as u32;
    if em >= 0x7c00 {
        return f32::from_bits(s | 0x7f80_0000 | ((em & 0x3ff) << 13));
    }
    // shift the exponent and mantissa into f32 position, then rebias by 2^112 (also right for subnormals)
    let v = f32::from_bits(em << 13) * f32::from_bits(0x7780_0000);
    f32::from_bits(v.to_bits() | s)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn known_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 5.960464477539063e-08);
        assert_eq!(f16_to_f32(0x03ff), 6.097555160522461e-05);
        assert_eq!(f16_to_f32(0x0400), 6.103515625e-05);
        assert_eq!(f16_to_f32(0x3555), 0.333251953125);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
    }
}
