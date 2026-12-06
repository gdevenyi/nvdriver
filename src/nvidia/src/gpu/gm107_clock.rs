//! Live memory clock readback for GM107.

const CRYSTAL_STRAP: u32 = 0x10_1000;
const MEMORY_SOURCE: u32 = 0x13_73f4;
const REFERENCE_SOURCE: u32 = 0x13_7320;
const REFERENCE_PLL_CONTROL: u32 = 0x13_2020;
const REFERENCE_PLL_COEFF: u32 = 0x13_2024;
const REFERENCE_PLL_MODE: u32 = 0x13_202c;
const REFERENCE_PLL_FRACTION: u32 = 0x13_2030;
const MEMORY_PLL_CONTROL: u32 = 0x13_2000;
const MEMORY_PLL_COEFF: u32 = 0x13_2004;
const PLL_ENABLED_LOCKED: u32 = 0x0002_0001;
const FRACTION_SCALE: i32 = 8192;

/// Returns the selected memory clock in kHz for the crystal-fed PLL routes.
/// An unreadable register, unlocked PLL or unsupported source yields no sample.
pub fn live_mclk_khz(mut read: impl FnMut(u32) -> Option<u32>) -> Option<u32> {
    let mut read = |reg| read(reg).filter(|&value| !super::hbm_clock::is_bus_error(value));
    let source = read(MEMORY_SOURCE)? & 0xf;
    if !matches!(source, 1 | 2) || read(REFERENCE_SOURCE)? & 0x0003_0003 != 0 {
        return None;
    }
    let crystal_khz = match read(CRYSTAL_STRAP)? & 0x0040_0040 {
        0x0000_0000 => 13_500,
        0x0000_0040 => 14_318,
        0x0040_0000 => 27_000,
        _ => 25_000,
    };

    if read(REFERENCE_PLL_CONTROL)? & PLL_ENABLED_LOCKED != PLL_ENABLED_LOCKED {
        return None;
    }
    let coeff = read(REFERENCE_PLL_COEFF)?;
    let post_divider = ((coeff >> 16) & 0x3f).max(1);
    // The reference PLL numerator combines an integer coefficient with a
    // signed fraction in units of 1/8192 and a fixed half-step offset.
    let fraction = if read(REFERENCE_PLL_MODE)? & 0x100 != 0 {
        i32::from((read(REFERENCE_PLL_FRACTION)? >> 16) as i16) + FRACTION_SCALE / 2
    } else {
        0
    };
    let reference_khz = pll_khz(crystal_khz, coeff, post_divider, fraction)?;
    let mclk_khz = if source == 2 {
        if read(MEMORY_PLL_CONTROL)? & PLL_ENABLED_LOCKED != PLL_ENABLED_LOCKED {
            return None;
        }
        let coeff = read(MEMORY_PLL_COEFF)?;
        let post_divider = if coeff & (1 << 28) != 0 {
            2
        } else {
            ((coeff >> 16) & 0x3f).max(1)
        };
        pll_khz(reference_khz, coeff, post_divider, 0)?
    } else {
        reference_khz
    };

    // Discard a sample if the active route changed between selector reads.
    (read(MEMORY_SOURCE)? & 0xf == source).then_some(mclk_khz)
}

fn pll_khz(input_khz: u32, coeff: u32, post_divider: u32, fraction: i32) -> Option<u32> {
    let divider = (coeff & 0xff) * post_divider;
    let multiplier = ((coeff >> 8) & 0xff) as i32 * FRACTION_SCALE + fraction;
    if divider == 0 || multiplier <= 0 {
        return None;
    }
    let khz =
        u64::from(input_khz) * multiplier as u64 / (u64::from(divider) * FRACTION_SCALE as u64);
    u32::try_from(khz).ok().filter(|&khz| khz != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GTX_750_TI_REFERENCE: [(u32, u32); 7] = [
        (CRYSTAL_STRAP, 0x8040_009a),
        (MEMORY_SOURCE, 0x1111),
        (REFERENCE_SOURCE, 0),
        (REFERENCE_PLL_CONTROL, 0x2003_0001),
        (REFERENCE_PLL_COEFF, 0x0003_2c01),
        (REFERENCE_PLL_MODE, 0x300),
        (REFERENCE_PLL_FRACTION, 0x1000_1009),
    ];

    fn sample(regs: &[(u32, u32)]) -> Option<u32> {
        live_mclk_khz(|off| regs.iter().find(|&&(reg, _)| reg == off).map(|&(_, v)| v))
    }

    #[test]
    fn gtx_750_ti_reference_pll_route() {
        assert_eq!(sample(&GTX_750_TI_REFERENCE), Some(405_000));
    }

    #[test]
    fn gtx_750_ti_cascaded_pll_route() {
        // Stock trace carries the second PLL coefficient forward from before
        // the selector switch. There is no intervening BAR write to it.
        let regs = [
            (CRYSTAL_STRAP, 0x8040_009a),
            (MEMORY_SOURCE, 0x12),
            (REFERENCE_SOURCE, 0),
            (REFERENCE_PLL_CONTROL, 0x2003_0001),
            (REFERENCE_PLL_COEFF, 0x000e_3701),
            (REFERENCE_PLL_MODE, 0x300),
            (REFERENCE_PLL_FRACTION, 0x1000_1009),
            (MEMORY_PLL_CONTROL, 0x9803_0001),
            (MEMORY_PLL_COEFF, 0x0001_1901),
        ];
        assert_eq!(sample(&regs), Some(2_700_000));
    }

    #[test]
    fn reference_pll_integer_mode() {
        let mut regs = GTX_750_TI_REFERENCE;
        regs[5].1 = 0;
        assert_eq!(sample(&regs[..6]), Some(396_000));
    }

    #[test]
    fn unavailable_sample() {
        assert_eq!(sample(&[]), None);
        for (index, value) in [
            (1, 0),
            (2, 2),
            (3, 0x2001_0001),
            (4, 0x0003_2c00),
            (6, 0xbad0_da00),
        ] {
            let mut regs = GTX_750_TI_REFERENCE;
            regs[index].1 = value;
            assert_eq!(sample(&regs), None);
        }
    }

    #[test]
    fn selector_changes_during_sample() {
        let mut selector_reads = 0;
        let result = live_mclk_khz(|off| {
            if off == MEMORY_SOURCE {
                selector_reads += 1;
                if selector_reads == 2 {
                    return Some(0x12);
                }
            }
            GTX_750_TI_REFERENCE
                .iter()
                .find(|&&(reg, _)| reg == off)
                .map(|&(_, v)| v)
        });
        assert_eq!(result, None);
    }
}
