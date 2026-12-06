//! The heap the 615.71.09 CPU-RM reports for an AD10x GPU run by GSP-RM (Linux, PMA): `NV2080_CTRL_FB_INFO_INDEX_
//! HEAP_SIZE` is `pmaGetTotalMemory` (mem_mgr_gm107.c `_fbGetFbInfos`), the sum of the PMA regions, and CUDA reports
//! that sum as the device's total memory.
//!
//! How the CPU-RM gets there from GSP-RM's region table (static info `fbRegionInfoParams`):
//! * `memmgrInitBaseFbRegions_FWCLIENT` (mem_mgr_gsp_client.c) copies the regions; one with `reserved != 0` is a
//!   reserved region as a whole (`bRsvdRegion`), the others make up `fbUsableMemSize`;
//! * `memmgrCalcReservedFbSpace` (mem_mgr.c) sizes the CPU-RM reserved heap with `memmgrCalcReservedFbSpaceHal_GM107`
//!   ([`reserved_heap`]) and books it on the fastest non-reserved, non-protected region large enough to hold it
//!   (`bPreferSlowRegion` is false on Linux, so the slow part joins the fast one);
//! * `memmgrRegionSetupCommon` (mem_mgr_regions.c) splits that block off the top of the region as an internal-heap
//!   region;
//! * `memmgrPmaRegisterRegions` (mem_mgr.c) registers every region that is neither reserved nor internal.
//!
//! [`reserved_heap`] holds the parts of `memmgrCalcReservedFbSpaceHal_GM107` that apply to a GSP client on Linux:
//! the circular buffer (1 MiB, fast), USERD (2 MiB, `memmgrGetUserdReservedFbSpace_GM107`), runlist entries
//! (4096 * 8 * 7 * 2, `_GM107`), small and big page PTEs for the whole usable FB (`!RMCFG_FEATURE_PLATFORM_GSP`;
//! 4 KiB pages, 128 KiB big pages `kgmmuGetMaxBigPageSize_GM107`), the maximum context size (`memmgrGetMaxContextSize_
//! AD102` -> `_GA100` -> `_TU102`: 32 MiB with PMA plus 7 MiB for CeUtils; the GA100 100 MiB applies to GSP-RM only),
//! 1 MiB for UVM (`memmgrCalcReservedFbSpaceForUVM_GM107`), and the MMU fault buffers (0: both are in system memory
//! without confidential compute, `kgmmuFaultBufferGetAddressSpace`); no registry increase, no attribute buffer
//! (`memmgrGetGrHeapReservationSize_b2b553`), no fault method buffers (GSP-RM's). The sum is rounded up to 64 KiB.
//!
//! Not yet accounted: the user register access map (`pGpu->userRegisterAccessMapSize` when the GR ucode supports
//! it) and whatever else makes up the difference to the observed stock total. On the RTX 4090 (ECC off, region
//! 0x61e0000..0x5f242ffff) stock reports 0x5e6010000 [O], a reserved heap of 0x6240000; the parts above give
//! 0x5c50000, 0x5f0000 less. `tools/probe_fb_stats.py` reads the stock reservation table (`NV2080_CTRL_CMD_FB_STATS_
//! GET`) to settle it.

use crate::gpu::gsp_gmc::FbRegion;

const MIB: u64 = 1 << 20;
const PAGE_64K: u64 = 0x1_0000;

const fn round_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

/// `memmgrCalcReservedFbSpaceHal_GM107` for an AD10x GSP client on Linux: the CPU-RM reserved heap (fast + slow)
/// for `usable` bytes of non-reserved video memory, before any capping (which needs a reservation above half of
/// `usable`).
pub const fn reserved_heap(usable: u64) -> u64 {
    let fast = MIB; // circular buffer & fudge
    let small_pte = round_up(usable / 0x1000 * 8, 0x1000);
    let big_pte = round_up(usable / 0x2_0000 * 8, 0x1000);
    let userd = 2 * MIB;
    let runlist = 4096 * 8 * 7 * 2;
    let max_context = 32 * MIB + 7 * MIB;
    let uvm = MIB;
    let fault_buffers = 0;
    let slow = userd + runlist + small_pte + big_pte + max_context + uvm + fault_buffers;
    let (fast, slow) = if fast + slow > usable / 2 {
        // `*rsvdFastSize * fbUsableMemSize / 2 / (*rsvdFastSize + *rsvdSlowSize)`, left to right
        let f = fast.saturating_mul(usable) / 2 / (fast + slow);
        (f, usable / 2 - f)
    } else {
        (fast, slow)
    };
    // !bPreferSlowRegion: everything in the fast region, rounded to 64 KiB
    round_up(fast + slow, PAGE_64K)
}

fn size(r: &FbRegion) -> u64 {
    r.limit.saturating_sub(r.base).saturating_add(1)
}

/// `pmaGetTotalMemory` after the CPU-RM's region setup: the sum of the non-reserved regions minus the reserved heap
/// carved from one of them. `None` without a usable region.
pub fn pma_total(regions: &[FbRegion]) -> Option<u64> {
    // GSP-RM's region table: a sum past u64 is a table the RM never builds, not a panic in the kernel
    let usable: u64 = regions
        .iter()
        .filter(|r| r.reserved == 0 && r.limit > r.base)
        .map(size)
        .try_fold(0u64, |acc, n| acc.checked_add(n))?;
    if usable == 0 {
        return None;
    }
    let reserve = reserved_heap(usable);
    // memmgrCalcReservedFbSpace: the fastest non-reserved, non-protected region that holds the reservation (the
    // first of equal performance)
    let mut fast: Option<&FbRegion> = None;
    for r in regions {
        if r.reserved != 0 || r.protected || r.limit <= r.base || size(r) < reserve {
            continue;
        }
        if fast.is_none_or(|f| r.performance > f.performance) {
            fast = Some(r);
        }
    }
    Some(match fast {
        Some(_) => usable - reserve,
        None => usable,
    })
}

#[cfg(test)]
#[path = "fb_heap_gmc_tests.rs"]
mod tests;
