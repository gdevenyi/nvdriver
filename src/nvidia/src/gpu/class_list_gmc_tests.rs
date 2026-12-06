use super::*;

/// The class list stock 615.71.09 (open-kernel flavor) answered on the RTX 4090 (AD102) in the captures of
/// 2026-12-02 ([O], `nvidia-smi -q`, NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2).
#[rustfmt::skip]
const STOCK_RTX4090: [u32; 110] = [
    0x100, 0x101, 0x2, 0x80, 0x5, 0x78, 0x7e, 0x79, 0x76, 0x81,
    0x3e, 0x71, 0x0, 0x41, 0x1, 0x2080, 0xc639, 0xc638, 0xc640, 0xc637,
    0xf, 0x906f, 0x90cc, 0x83de, 0x90, 0xb1cc, 0xb2cc, 0xc763, 0x900e, 0x20,
    0x92, 0x90ce, 0xb1, 0x82, 0x83, 0xc2, 0x3f, 0x4, 0x2081, 0x2082,
    0x208f, 0x30f1, 0xdb, 0x402c, 0x9010, 0xa0bc, 0xa0bd, 0x50, 0x90cd, 0xf1,
    0xe0, 0xf8, 0xfb, 0xf9, 0xfe, 0x90d0, 0xda, 0xb0ce, 0xb0cd, 0xc574,
    0xc365, 0xc997, 0xc9c0, 0xc56f, 0xc7b5, 0xc561, 0x9067, 0x902d, 0x90f1, 0x844c,
    0x9072, 0x90e7, 0x90e6, 0x9074, 0x9096, 0xc076, 0xa06c, 0xa080, 0xa140, 0x8f,
    0xc369, 0x60, 0x40, 0x70, 0x73, 0x7d, 0x5080, 0x50a0, 0x503b, 0x503c,
    0xa081, 0xa084, 0xc372, 0xc67a, 0xc67b, 0xc67e, 0xc770, 0xc771, 0xc773, 0xc77d,
    0xc77f, 0xc9b0, 0xc9b7, 0xc9fa, 0xcb33, 0xde, 0xc46f, 0xc461, 0xc36f, 0xc361,
];

/// The engines GSP-RM 615 reported on that card (trial 615-2: static-info engine caps 0x30083e02 / 0x80044 =
/// NV2080 types 1, 9..13, 19, 28, 29, 34, 38, 51; FIFO device info: GR0 and COPY0..4).
struct Rtx4090;
impl Engines for Rtx4090 {
    fn in_fifo(&self, t: u32) -> bool {
        matches!(t, 1 | 9..=13)
    }
    fn in_caps(&self, t: u32) -> bool {
        let caps = [0x3008_3e02u32, 0x80044, 0];
        caps.get((t / 32) as usize)
            .is_some_and(|w| w >> (t % 32) & 1 != 0)
    }
}

#[test]
fn rtx4090_class_list_equals_stock() {
    let mut out = [0u32; CLASSLIST_MAX];
    let n = class_list(ad10x_db(2).unwrap(), &Rtx4090, &mut out).unwrap();
    assert_eq!(&out[..n], &STOCK_RTX4090[..]);
}

#[test]
fn removals_follow_the_engines() {
    // NVJPG goes with its caps bit; NVENC stays while one instance (NVENC1/2) is there; HDACODEC and
    // GRID_DISPLAYLESS never on a GSP client of this kind
    let mut out = [0u32; CLASSLIST_MAX];
    let n = class_list(ad10x_db(2).unwrap(), &Rtx4090, &mut out).unwrap();
    let list = &out[..n];
    assert!(!list.contains(&0xc9d1));
    assert!(list.contains(&0xc9b7));
    assert!(!list.contains(&0x90ec));
    assert!(!list.contains(&GRID_DISPLAYLESS));
    // no CE at all: the copy class goes
    struct NoCe;
    impl Engines for NoCe {
        fn in_fifo(&self, t: u32) -> bool {
            t == 1
        }
        fn in_caps(&self, _: u32) -> bool {
            false
        }
    }
    let n = class_list(ad10x_db(2).unwrap(), &NoCe, &mut out).unwrap();
    assert!(!out[..n].contains(&0xc7b5));
    assert!(!out[..n].contains(&0xc9b0));
}

#[test]
fn too_small_a_list_is_reported_with_the_count() {
    let mut out = [0u32; 10];
    assert_eq!(
        class_list(ad10x_db(2).unwrap(), &Rtx4090, &mut out),
        Err(110)
    );
}

#[test]
fn every_ad10x_chip_has_a_database() {
    for implementation in [2, 3, 4, 6, 7] {
        assert!(ad10x_db(implementation).is_some_and(|db| !db.is_empty()));
    }
    assert!(ad10x_db(5).is_none());
}
