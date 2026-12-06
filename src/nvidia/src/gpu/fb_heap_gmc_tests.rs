use super::*;

fn region(base: u64, limit: u64, reserved: u64, performance: u32) -> FbRegion {
    FbRegion {
        base,
        limit,
        reserved,
        performance,
        tag: 0,
        support_compressed: true,
        support_iso: true,
        protected: false,
    }
}

#[test]
fn rtx4090_reserved_heap_parts() {
    // the RTX 4090's heap region as GSP-RM 615 reported it in trial 615-8
    let usable = 0x5_f243_0000 - 0x61e_0000;
    // PTEs 0x2f62000 + 0x17c000, 1 + 2 MiB, 448 KiB runlists, 39 MiB contexts, 1 MiB UVM, rounded to 64 KiB
    assert_eq!(reserved_heap(usable), 0x5c5_0000);
}

#[test]
fn pma_total_carves_the_reservation_from_the_usable_region() {
    let regions = [
        region(0, 0x61d_ffff, 0x61e_0000, 0),
        region(0x61e_0000, 0x5_f242_ffff, 0, 1),
        region(0x5_f243_0000, 0x5_ff3f_ffff, 0xcfd_0000, 0),
    ];
    let usable = 0x5_f243_0000 - 0x61e_0000;
    assert_eq!(pma_total(&regions), Some(usable - 0x5c5_0000));
    // the stock total on this card [O] is 0x5e6010000: 0x5f0000 not yet accounted (see the module notes)
    assert_eq!(usable - 0x5c5_0000 - 0x5_e601_0000, 0x5f_0000);
}

#[test]
fn no_usable_region_and_no_region_large_enough() {
    assert_eq!(pma_total(&[region(0, 0xfff_ffff, 0x1000_0000, 0)]), None);
    // a small FB: the reservation is capped at half the usable memory and still carved from the one region
    assert_eq!(reserved_heap(0x40_0000), 0x20_0000);
    assert_eq!(pma_total(&[region(0, 0x3f_ffff, 0, 0)]), Some(0x20_0000));
    // three 20 MiB regions: the reservation is capped at 30 MiB and fits none of them, so nothing is carved
    let mib = 1u64 << 20;
    let three = [
        region(0, 20 * mib - 1, 0, 0),
        region(20 * mib, 40 * mib - 1, 0, 0),
        region(40 * mib, 60 * mib - 1, 0, 0),
    ];
    assert_eq!(reserved_heap(60 * mib), 30 * mib);
    assert_eq!(pma_total(&three), Some(60 * mib));
}
