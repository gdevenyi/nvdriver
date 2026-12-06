//! GV100 FECS golden context initialization: `_nv031734rm` (ctxsw reset),
//! `_nv031605rm` (FECS bind instance block), `_nv033275rm` (netlist `sw_ctx_load`,
//! `sw_bundle_init`, `sw_veid_bundle_init`, `sw_method_init` replay), and
//! `_nv013582rm` mode 2 (FECS WFI golden save).
//!
//! Every register offset, bitmask, mailbox clear register (`0x409840` via
//! `_nv031679rm`), instance operand encoding (`0x8000_0000 | (phys >> 12)` via
//! `_nv033352rm`), and method class filter (`_nv041172rm`) is verified against
//! `nv-kernel.o_binary` (580.178.04) and physical GV100 transcript lines
//! 169469-177468.
use crate::mmu::ramin::Aperture;
use nv_rs_abi::NvStatus;

pub const GR_STATUS: u32 = 0x40_0700;
pub const GR_ACTIVITY_PENDING: u32 = 0x40_060c;
pub const GR_CUR_CTX: u32 = 0x40_9b00;
pub const PMC_ENABLE: u32 = 0x200;
pub const PMC_ENABLE_GR: u32 = 1 << 12;

pub const FE_CTXSW_USER_STATE: u32 = 0x40_4170;
pub const FE_CTXSW_HALT_REG: u32 = 0x40_4154;
pub const FE_BUNDLE_ADDR: u32 = 0x40_0200;
pub const FE_BUNDLE_DATA: u32 = 0x40_0204;
pub const FE_BUNDLE_CONFIG: u32 = 0x40_0208;
pub const FE_METHOD_ADDR: u32 = 0x40_4488;
pub const FE_METHOD_DATA: u32 = 0x40_448c;
pub const GR_CLK_GATE_CTRL: u32 = 0x40_0088;

pub const FECS_METHOD_DATA: u32 = 0x40_9500;
pub const FECS_METHOD_PUSH: u32 = 0x40_9504;
pub const FECS_CTXSW_RESET_CTL: u32 = 0x40_9614;
pub const FECS_MAILBOX0: u32 = 0x40_9800;
pub const FECS_MAILBOX0_CLEAR: u32 = 0x40_9840;
pub const FECS_FORCE_CLK: u32 = 0x40_988c;
pub const GPCCS_FORCE_CLK: u32 = 0x41_a88c;
pub const BE_FORCE_CLK: u32 = 0x40_8a14;

pub const FECS_METHOD_SAVE: u32 = 0x01;
pub const FECS_METHOD_BIND: u32 = 0x03;
pub const FECS_METHOD_GOLDEN_SAVE: u32 = 0x09;

pub const CWD_GPC_TPC_ID_BASE: u32 = 0x40_5870;
pub const PD_GPC_TPC_ID_BASE: u32 = 0x40_6028;
pub const CWD_FS: u32 = 0x40_5b00;
pub const CWD_SM_ID_BASE: u32 = 0x40_5b60;
pub const CWD_GPC_TPC_SM_ID_BASE: u32 = 0x40_5ba0;
pub const GPC_UNICAST_BASE: u32 = 0x50_0000;
pub const GPC_STRIDE: u32 = 0x8000;
pub const TPC_IN_GPC_BASE: u32 = 0x4000;
pub const TPC_STRIDE: u32 = 0x800;
pub const PPC_IN_GPC_BASE: u32 = 0x3000;
pub const PPC_STRIDE: u32 = 0x200;
pub const GV100_MAX_SUBCTX: u32 = 64;

pub const SCC_RM_BUNDLE_CB_BASE: u32 = 0x40_8004;
pub const SCC_RM_BUNDLE_CB_SIZE: u32 = 0x40_8008;
pub const SCC_RM_PAGEPOOL_BASE: u32 = 0x40_800c;
pub const SCC_RM_PAGEPOOL: u32 = 0x40_8010;
pub const GPCS_SWDX_RM_BUNDLE_CB_BASE: u32 = 0x41_8e24;
pub const GPCS_SWDX_RM_BUNDLE_CB_SIZE: u32 = 0x41_8e28;
pub const GPCS_GCC_RM_PAGEPOOL_BASE: u32 = 0x41_9004;
pub const GPCS_GCC_RM_PAGEPOOL: u32 = 0x41_9008;
pub const GPCS_ATTRIB_CB_BASE: u32 = 0x41_9e00;
pub const GPCS_ATTRIB_CB_SIZE: u32 = 0x41_9e04;

/// GPU virtual addresses and sizes of the GV100 global GR circular buffers
/// programmed directly to registers by `_nv033774rm(..., 0)` (Row 9 of `_nv033275rm`).
#[derive(Clone, Copy, Debug, Default)]
pub struct GlobalCtxBuffers {
    /// `BUNDLE_CB` GPU VA (e.g. `0x1_0000_6000`), size `0x3000`.
    pub bundle_cb_va: u64,
    pub bundle_cb_size: u32,
    /// `PAGEPOOL` GPU VA (e.g. `0x1_0020_0000`), size `0x2_0000`.
    pub pagepool_va: u64,
    /// `ATTRIBUTE_CB` GPU VA (e.g. `0x1_0100_0000`), size `0x98_2c00`.
    pub attrib_cb_va: u64,
    pub attrib_cb_size: u32,
}

pub const TIMEOUT: NvStatus = NvStatus(0x65);
pub const GENERIC: NvStatus = NvStatus(0xffff);

pub(crate) const MAX_POLLS: u32 = 200_000;

/// Netlist regions and floorsweep geometry replayed by `_nv033275rm` + `_nv033195rm`.
#[derive(Clone, Copy, Debug, Default)]
pub struct GoldenRegions<'a> {
    /// Netlist region 4: 8-byte `(addr, data)` pairs (`GRinfo + 0x68/0x70`).
    pub sw_bundle_init: &'a [u8],
    /// Netlist region 5: 12-byte `(addr, index, value)` triples (`GRinfo + 0x180/0x188`).
    pub sw_ctx_load: &'a [u8],
    /// Netlist region 7: 8-byte `(addr, data)` pairs (`GRinfo + 0x98/0xa0`).
    pub sw_method_init: &'a [u8],
    /// Netlist region 0x1c: 8-byte `(addr, data)` pairs (`GRinfo + 0x78/0x80`).
    pub sw_veid_bundle_init: &'a [u8],
    /// Per-GPC TPC counts (up to 32 GPCs; unused entries are 0) for `_nv033195rm`.
    pub gpc_tpc_counts: [u8; 32],
    /// Active GPC count (`Graphics+c78`) for `CWD_FS` (`0x405b00`).
    pub gpc_count: u8,
    /// Total active TPC count (`Graphics+c90`) for `CWD_FS` (`0x405b00`).
    pub tpc_count: u8,
}

/// Register and delay provider for golden context creation.
pub trait Io {
    fn read32(&mut self, offset: u32) -> u32;
    /// Non-latching diagnostic register read (defaults to [`Self::read32`]).
    /// Implementations that latch operational I/O errors override this so post-step
    /// diagnostic sampling does not reject an otherwise successful golden save.
    fn read32_diag(&mut self, offset: u32) -> u32 {
        self.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32);
    fn delay_us(&mut self, microseconds: u32);
}

/// Instance-block target field (bits 29:28) of the FECS operand; same
/// encoding as the RAMIN PDB aperture (`VID_MEM` 0, `SYS_MEM_COH` 2, `SYS_MEM_NCOH` 3).
const fn aperture_target(aperture: Aperture) -> u32 {
    match aperture {
        Aperture::Video => 0,
        Aperture::SystemCoherent => 2,
        Aperture::SystemNoncoherent => 3,
    }
}

/// `_nv033352rm(gpu, gr, phys_addr, 1)`: FECS instance operand
/// `0x8000_0000 | (target << 28) | ((phys_addr >> 12) & 0x0fff_ffff)`.
#[inline]
pub const fn inst_block_word(phys_addr: u64, aperture: Aperture) -> u32 {
    0x8000_0000 | (aperture_target(aperture) << 28) | (((phys_addr >> 12) as u32) & 0x0fff_ffff)
}

/// `inst_block_word` for `ADDR_FBMEM` (VID_MEM, target = 0).
#[inline]
pub const fn inst_block_word_vidmem(phys_addr: u64) -> u32 {
    inst_block_word(phys_addr, Aperture::Video)
}

/// `_nv041172rm(class_id)`: maps a method-init class ID to its GR class kind:
/// `0` = 3D, `1` = 2D (`0x902d`), `2` = I2M (`0xa140`/`0xcd40`), `3` = Compute, `4` = unknown.
pub const fn method_class_kind(class_id: u16) -> u32 {
    match class_id {
        0xb097 | 0xb197 | 0xc097 | 0xc197 | 0xc397 | 0xc597 | 0xc697 | 0xc797 | 0xc997 | 0xcb97
        | 0xcd97 | 0xce97 => 0,
        0x902d => 1,
        0xa140 | 0xcd40 => 2,
        0xb0c0 | 0xb1c0 | 0xc0c0 | 0xc1c0 | 0xc3c0 | 0xc5c0 | 0xc6c0 | 0xc7c0 | 0xc9c0 | 0xcbc0
        | 0xcdc0 | 0xcec0 => 3,
        _ => 4,
    }
}

/// Returns true for PCIe bus-loss (`0xffff_ffff`) or PRI error (`0xbad0_xxxx`) readbacks.
#[inline]
pub const fn is_pri_error(v: u32) -> bool {
    v == u32::MAX || (v & 0xfff0_0000) == 0xbad0_0000
}

/// Computes the `NV_PMC_ENABLE` (`0x200`) value to write during GM107 boot-failure cleanup
/// without violating the halt-before-reset order:
/// - Always holds `fifo_ce_mask` (PFIFO + Copy Engines) in reset.
/// - Clears PGRAPH bit 12 ONLY when `gr_halted` is `true` (both FECS and GPCCS halts confirmed).
/// - When `gr_halted` is `false`, preserves bit 12 from `cur_pmc` (or returns `None` if `cur_pmc`
///   is unreadable or a PRI/bus-loss sentinel so `NV_PMC_ENABLE` is never blindly overwritten).
#[inline]
pub const fn gm107_boot_failure_target_pmc(
    gr_halted: bool,
    pre_pmc: u32,
    fifo_ce_mask: u32,
    cur_pmc: Option<u32>,
) -> Option<u32> {
    let base_target = pre_pmc & !(fifo_ce_mask | (1u32 << 12));
    if gr_halted {
        Some(base_target)
    } else {
        match cur_pmc {
            Some(cur) if !is_pri_error(cur) => Some(base_target | (cur & (1u32 << 12))),
            _ => None,
        }
    }
}

/// Polls GR until idle (`_nv033729rm` core check: `0x400700`, `0x409b00`, `0x200`, `0x40060c`).
pub fn wait_gr_idle<I: Io>(io: &mut I) -> NvStatus {
    for _ in 0..MAX_POLLS {
        let status = io.read32(GR_STATUS);
        let cur = io.read32(GR_CUR_CTX);
        let pmc = io.read32(PMC_ENABLE);
        if is_pri_error(status) || is_pri_error(cur) || is_pri_error(pmc) {
            return TIMEOUT;
        }
        let enabled = (pmc & PMC_ENABLE_GR) != 0;
        if (cur & 0x8000_0000) == 0 || !enabled {
            return NvStatus::OK;
        }
        let pending = io.read32(GR_ACTIVITY_PENDING);
        if is_pri_error(pending) {
            return TIMEOUT;
        }
        if (pending & 1) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// `_nv031734rm` (slot `+0xf70`): halt FE ctxsw, force FECS/GPCCS/BE clocks,
/// assert & release ctxsw reset (`0x409614 = 0x70` -> `0x770`), restore clocks, unhalt FE.
pub fn ctxsw_reset<I: Io>(io: &mut I) -> NvStatus {
    io.write32(FE_CTXSW_USER_STATE, 0x12);
    let mut halted = false;
    for _ in 0..MAX_POLLS {
        let state = io.read32(FE_CTXSW_USER_STATE);
        if is_pri_error(state) {
            io.write32(FE_CTXSW_USER_STATE, 0x10);
            return TIMEOUT;
        }
        if (state & 0x10) == 0 {
            halted = true;
            break;
        }
        io.delay_us(1);
    }
    if !halted {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }

    // Slot +0x1240(1) (_nv031731rm): force FECS/GPCCS/BE clocks on + readback.
    // FE is halted from here until FE_CTXSW_USER_STATE = 0x10; every error exit
    // must issue a best-effort FE unhalt so context switching is not left stopped.
    let fecs_clk = io.read32(FECS_FORCE_CLK);
    if is_pri_error(fecs_clk) {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }
    io.write32(FECS_FORCE_CLK, fecs_clk | 0x10);
    let _ = io.read32(FECS_FORCE_CLK);
    let gpccs_clk = io.read32(GPCCS_FORCE_CLK);
    if is_pri_error(gpccs_clk) {
        io.write32(FECS_FORCE_CLK, fecs_clk & !0x10);
        let _ = io.read32(FECS_FORCE_CLK);
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }
    io.write32(GPCCS_FORCE_CLK, gpccs_clk | 0x10);
    let _ = io.read32(GPCCS_FORCE_CLK);
    let be_clk = io.read32(BE_FORCE_CLK);
    if is_pri_error(be_clk) {
        io.write32(GPCCS_FORCE_CLK, gpccs_clk & !0x10);
        let _ = io.read32(GPCCS_FORCE_CLK);
        io.write32(FECS_FORCE_CLK, fecs_clk & !0x10);
        let _ = io.read32(FECS_FORCE_CLK);
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }
    io.write32(BE_FORCE_CLK, be_clk | 0x10);
    let _ = io.read32(BE_FORCE_CLK);

    // Slot +0x11a0 (_nv033330rm): ctxsw reset pulse (3 us + readback each).
    let mut cleanup_ok = true;
    io.write32(FECS_CTXSW_RESET_CTL, 0x70);
    io.delay_us(3);
    if is_pri_error(io.read32(FECS_CTXSW_RESET_CTL)) {
        cleanup_ok = false;
    }
    io.write32(FECS_CTXSW_RESET_CTL, 0x770);
    io.delay_us(3);
    if is_pri_error(io.read32(FECS_CTXSW_RESET_CTL)) {
        cleanup_ok = false;
    }

    // Slot +0x1240(0) (_nv031731rm): clear force-clock bit 4 + readback.
    for (reg, prev) in [
        (FECS_FORCE_CLK, fecs_clk),
        (GPCCS_FORCE_CLK, gpccs_clk),
        (BE_FORCE_CLK, be_clk),
    ] {
        let v = io.read32(reg);
        if is_pri_error(v) {
            cleanup_ok = false;
            io.write32(reg, prev & !0x10);
        } else {
            io.write32(reg, v & !0x10);
        }
        let _ = io.read32(reg);
    }
    if !cleanup_ok {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }

    io.write32(FE_CTXSW_USER_STATE, 0x10);
    for _ in 0..MAX_POLLS {
        let state = io.read32(FE_CTXSW_USER_STATE);
        if is_pri_error(state) {
            return TIMEOUT;
        }
        if (state & 0x10) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// `_nv031605rm` for a video-memory instance block.
pub fn fecs_bind<I: Io>(io: &mut I, inst_block_phys: u64) -> NvStatus {
    fecs_bind_with_aperture(io, inst_block_phys, Aperture::Video)
}

/// `_nv031605rm`: clears `0x409840 = 0x30`, submits FECS method `0x03` with
/// `inst_block_word(inst_block_phys, aperture)`, polls `0x409800` for `0x10` (ok) or `0x21` (fail).
pub fn fecs_bind_with_aperture<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    aperture: Aperture,
) -> NvStatus {
    let inst_word = inst_block_word(inst_block_phys, aperture);
    io.write32(FECS_MAILBOX0_CLEAR, 0x30);
    io.write32(FECS_METHOD_DATA, inst_word);
    io.write32(FECS_METHOD_PUSH, FECS_METHOD_BIND);
    for _ in 0..MAX_POLLS {
        let mb0 = io.read32(FECS_MAILBOX0);
        if is_pri_error(mb0) {
            return TIMEOUT;
        }
        if mb0 == 0x10 {
            return NvStatus::OK;
        }
        if mb0 == 0x21 {
            return GENERIC;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// `_nv013582rm` for a video-memory instance block.
pub fn fecs_save<I: Io>(io: &mut I, inst_block_phys: u64, method: u32) -> NvStatus {
    fecs_save_with_aperture(io, inst_block_phys, Aperture::Video, method)
}

/// `_nv013582rm` mode 0 (method `0x01`) or mode 2 (method `0x09`):
/// clears `0x409840 = 0x03`, submits FECS method with `inst_block_word(inst_block_phys, aperture)`,
/// polls `0x409800` for `0x01` (ok) or `0x02` (fail).
pub fn fecs_save_with_aperture<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    aperture: Aperture,
    method: u32,
) -> NvStatus {
    let inst_word = inst_block_word(inst_block_phys, aperture);
    io.write32(FECS_MAILBOX0_CLEAR, 0x03);
    io.write32(FECS_METHOD_DATA, inst_word);
    io.write32(FECS_METHOD_PUSH, method);
    for _ in 0..MAX_POLLS {
        let mb0 = io.read32(FECS_MAILBOX0);
        if is_pri_error(mb0) {
            return TIMEOUT;
        }
        if mb0 == 0x01 {
            return NvStatus::OK;
        }
        if mb0 == 0x02 {
            return GENERIC;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// `_nv013582rm` mode 2: FECS WFI golden save (method `0x09`).
pub fn fecs_golden_save<I: Io>(io: &mut I, inst_block_phys: u64) -> NvStatus {
    fecs_save(io, inst_block_phys, FECS_METHOD_GOLDEN_SAVE)
}

/// `_nv033702rm`: unloads the scratch context via FECS bind (method `0x03`) +
/// save/unload (method `0x01`), then clears bit 31 of `0x409b00` (`GR_CUR_CTX`).
pub fn fecs_unload_ctx<I: Io>(io: &mut I, inst_block_phys: u64) -> NvStatus {
    let st = fecs_bind(io, inst_block_phys);
    if st != NvStatus::OK {
        return st;
    }
    let st = fecs_save(io, inst_block_phys, FECS_METHOD_SAVE);
    let cur = io.read32(GR_CUR_CTX);
    if is_pri_error(cur) {
        return if st != NvStatus::OK { st } else { TIMEOUT };
    }
    io.write32(GR_CUR_CTX, cur & 0x7fff_ffff);
    st
}

/// `_nv033774rm(..., 0)` + `_nv031689rm` (Rows 9-10 of `_nv033275rm`):
/// programs global circular buffers (`PAGEPOOL`, `BUNDLE_CB`, `ATTRIBUTE_CB`) and
/// per-PPC CB sizes directly into PGRAPH registers before `sw_bundle_init`.
/// Matches `target/trace/b3-bar0.txt` lines 170373-170505.
pub fn program_global_ctx_buffers<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    cb: &GlobalCtxBuffers,
) -> NvStatus {
    if cb.bundle_cb_va == 0 || cb.pagepool_va == 0 || cb.attrib_cb_va == 0 {
        return NvStatus::OK;
    }
    let pagepool_base = (cb.pagepool_va >> 8) as u32;
    let bundle_base = (cb.bundle_cb_va >> 8) as u32;
    let bundle_sz_word = 0x8000_0000 | (cb.bundle_cb_size >> 8);
    let attrib_base = (cb.attrib_cb_va >> 12) as u32;
    let attrib_sz_word = 0x8000_0000 | (cb.attrib_cb_size >> 7);

    // `_nv033774rm(..., 0)` direct register writes (transcript lines 170373-170389).
    io.write32(SCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(SCC_RM_PAGEPOOL, 0x8007_d800);
    io.write32(GPCS_GCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(GPCS_GCC_RM_PAGEPOOL, 0);
    io.write32(SCC_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(SCC_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    io.write32(0x40_64c8, 0x0180_1680);
    io.write32(0x41_8810, 0x8000_0000 | attrib_base);
    io.write32(0x41_9848, 0x1000_0000 | attrib_base);
    io.write32(0x41_9c2c, 0x1000_0000 | attrib_base);
    io.write32(GPCS_ATTRIB_CB_BASE, attrib_base);
    io.write32(GPCS_ATTRIB_CB_SIZE, attrib_sz_word);
    io.write32(0x40_5830, 0x480);
    io.write32(0x40_585c, 0x800);
    io.write32(0x40_64c4, 0x0200_ffff);

    // `_nv031689rm` -> `_nv031699rm`: per-PPC CB offsets & sizes (3 PPCs per GPC on GV100).
    let gpc_count = usize::from(regions.gpc_count).min(6);
    let mut beta_off = 0x1_e000u32;
    let mut alpha_off = 0u32;
    let mut ppc_global = 0u32;
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        let tpc_cnt = usize::from(tpc_cnt_u8);
        for ppc in 0..3u32 {
            let ppc_base = gpc_base + PPC_IN_GPC_BASE + ppc * PPC_STRIDE;
            let ppc_tpcs = if ppc == 0 && tpc_cnt >= 7 { 3u32 } else { 2u32 };
            io.write32(ppc_base + 0xc0, 0x2730);
            io.write32(ppc_base + 0xf4, beta_off);
            io.write32(ppc_base + 0xf0, 0xd80);
            io.write32(ppc_base + 0xe4, ppc_tpcs * 0x800);
            io.write32(ppc_base + 0xf8, alpha_off);
            io.write32(0x41_8ea0 + ppc_global * 4, 0xd80);
            beta_off += 0x2730;
            alpha_off += ppc_tpcs * 0xc00;
            ppc_global += 1;
        }
    }
    io.write32(0x41_81e4, 0x100);
    io.write32(0x41_befc, 0x100);
    let v = io.read32(0x41_980c);
    if is_pri_error(v) {
        return TIMEOUT;
    }
    io.write32(0x41_980c, v | 0x10);
    let v = io.read32(0x41_be08);
    if is_pri_error(v) {
        return TIMEOUT;
    }
    io.write32(0x41_be08, v | 0x4);
    NvStatus::OK
}

/// GM107 global circular buffers (`_nv031693rm`, `_nv031695rm`, `_nv031690rm`, `_nv031684rm`,
/// `_nv031669rm`, `_nv031637rm` in 580.178.04 `nv-kernel.o_binary`):
/// - Bundle CB: `0x3000` B (`0x4064c8 = 0x0180_02c0`)
/// - Pagepool: `0x80` pages (`0x408010/0x4064cc/0x418e30 = 0x8000_0080`, `0x419008 = 0x80`)
/// - Attrib CB: `attrib_default = 0xaa0`, `attrib_max = 0xff0`, `alpha_default = 0x1000`,
///   `alpha_max = 0x1800`, 1 PPC per GPC (`0x405830 = 0x0aa0_1000`, `0x4064c4 = 0x0400_ffff`).
pub fn program_global_ctx_buffers_gm107<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    cb: &GlobalCtxBuffers,
) -> NvStatus {
    if cb.bundle_cb_va == 0 || cb.pagepool_va == 0 || cb.attrib_cb_va == 0 {
        return NvStatus::OK;
    }
    const ATTRIB_DEFAULT: u32 = 0xaa0;
    const ATTRIB_MAX: u32 = 0xff0;
    const ALPHA_DEFAULT: u32 = 0x1000;
    const ALPHA_MAX: u32 = 0x1800;
    const PAGEPOOL_PAGES: u32 = 0x80;

    let pagepool_base = (cb.pagepool_va >> 8) as u32;
    let bundle_base = (cb.bundle_cb_va >> 8) as u32;
    let bundle_chunks = (cb.bundle_cb_size >> 8) & 0x7ff;
    let bundle_sz_word = 0x8000_0000 | bundle_chunks;
    let bundle_state_limit = ((cb.bundle_cb_size >> 5).min(0x2c0)) & 0xfff;
    let attrib_base = ((cb.attrib_cb_va >> 12) as u32) & 0x0fff_ffff;

    // `_nv031695rm`: Pagepool.
    io.write32(SCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(SCC_RM_PAGEPOOL, 0x8000_0000 | PAGEPOOL_PAGES);
    io.write32(GPCS_GCC_RM_PAGEPOOL_BASE, pagepool_base);
    io.write32(GPCS_GCC_RM_PAGEPOOL, PAGEPOOL_PAGES);
    io.write32(0x40_64cc, 0x8000_0000 | PAGEPOOL_PAGES);
    io.write32(0x41_8e30, 0x8000_0000 | PAGEPOOL_PAGES);

    // `_nv031693rm`: Bundle CB.
    io.write32(SCC_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(SCC_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_BASE, bundle_base);
    io.write32(GPCS_SWDX_RM_BUNDLE_CB_SIZE, bundle_sz_word);
    io.write32(0x40_64c8, (bundle_state_limit << 16) | 0x2c0);

    // `_nv031690rm`: Attrib CB base (GM107: SETUP + PE + MPC; no 0x419e00/0x419e04).
    io.write32(0x41_8810, 0x8000_0000 | attrib_base);
    io.write32(0x41_9848, 0x1000_0000 | attrib_base);
    io.write32(0x41_9c2c, 0x1000_0000 | attrib_base);

    // `_nv031684rm`: Attrib/Alpha CB sizes + per-PPC layout (GM107 has 1 PPC per GPC).
    io.write32(0x40_5830, (ATTRIB_DEFAULT << 16) | ALPHA_DEFAULT);
    io.write32(0x40_64c4, (ALPHA_DEFAULT << 14) | 0xffff);

    let gpc_count = usize::from(regions.gpc_count).min(32);
    let total_tpcs = u32::from(regions.tpc_count);
    let mut beta_off = 0u32;
    let mut alpha_off = total_tpcs.saturating_mul(ATTRIB_MAX);
    let mut ppc_global = 0u32;
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let tpc_cnt = u32::from(tpc_cnt_u8);
        if tpc_cnt == 0 {
            continue;
        }
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        let ppc_base = gpc_base + PPC_IN_GPC_BASE;
        let beta_size = ATTRIB_DEFAULT.saturating_mul(tpc_cnt) & 0xffff;
        let alpha_size = ALPHA_DEFAULT.saturating_mul(tpc_cnt) & 0xffff;
        io.write32(ppc_base + 0xc0, beta_size);
        io.write32(ppc_base + 0xf4, beta_off & 0x3f_ffff);
        io.write32(ppc_base + 0xe4, alpha_size);
        io.write32(ppc_base + 0xf8, alpha_off & 0x3f_ffff);
        io.write32(
            0x41_8ea0 + ppc_global * 4,
            ((beta_size / 3) << 16) | beta_size,
        );
        beta_off = beta_off.saturating_add(ATTRIB_MAX.saturating_mul(tpc_cnt));
        alpha_off = alpha_off.saturating_add(ALPHA_MAX.saturating_mul(tpc_cnt));
        ppc_global += 1;
    }

    // `_nv031687rm` (GM107 OBJGR slot `+0xd48`, called by `_nv033275rm`): enable global
    // circular buffers across PE, WWDX, PD, DS, SETUP, and MPC broadcast registers.
    for (reg, mask) in [
        (0x41_980c, 0x10),
        (0x41_be08, 0x4),
        (0x40_64c0, 0x8000_0000),
        (0x40_5800, 0x0800_0000),
        (0x41_8c6c, 0x1),
        (0x41_9c00, 0x8),
    ] {
        let v = io.read32(reg);
        if is_pri_error(v) {
            return TIMEOUT;
        }
        io.write32(reg, v | mask);
    }
    NvStatus::OK
}

/// `_nv033196rm` (`_nv033195rm` + `_nv033400rm`/`_nv033409rm` + `_nv033310rm`):
/// programs per-TPC/GPC SM ID registers, CWD/PD per-GPC TPC counts (`0x405870..0x40587c`,
/// `0x406028..0x406034`), `CWD_FS` (`0x405b00 = (tpc_count << 8) | gpc_count`),
/// and CWD SM ID lookup tables (`0x405b60..`, `0x405ba0..0x405bdc`).
pub fn program_cwd_floorsweep<I: Io>(io: &mut I, regions: &GoldenRegions<'_>) {
    if regions.gpc_count == 0 {
        return;
    }
    let gpc_count = usize::from(regions.gpc_count).min(32);

    // `_nv033400rm` -> `_nv033409rm`: program per-GPC/TPC SM IDs.
    let mut sm_id = 0u32;
    let mut cwd_sm_words = [0u32; 16];
    let mut inv_sm_words = [0u32; 16];
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let tpc_cnt = usize::from(tpc_cnt_u8);
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        for tpc in 0..tpc_cnt {
            let tpc_base = gpc_base + TPC_IN_GPC_BASE + (tpc as u32) * TPC_STRIDE;
            io.write32(tpc_base + 0x608, sm_id);
            io.write32(gpc_base + 0xc10 + (tpc as u32) * 4, sm_id & 0xff);
            io.write32(tpc_base + 0x088, sm_id);

            let word = (sm_id / 4) as usize;
            let lane = (sm_id % 4) * 8;
            if word < cwd_sm_words.len() {
                cwd_sm_words[word] |= (((gpc as u32) & 0xf) << 4 | ((tpc as u32) & 0xf)) << lane;
            }
            let inv_idx = (tpc >> 2) * gpc_count + gpc;
            if inv_idx < inv_sm_words.len() {
                inv_sm_words[inv_idx] |= (sm_id & 0xff) << ((tpc & 3) * 8);
            }
            sm_id += 1;
        }
    }

    // `_nv033195rm`: CWD and PD per-GPC TPC counts.
    for word_idx in 0..4usize {
        let base = word_idx * 8;
        let mut packed = 0u32;
        for lane in 0..8usize {
            let cnt = u32::from(regions.gpc_tpc_counts[base + lane] & 0xf);
            packed |= cnt << (lane * 4);
        }
        io.write32(CWD_GPC_TPC_ID_BASE + (word_idx as u32) * 4, packed);
        io.write32(PD_GPC_TPC_ID_BASE + (word_idx as u32) * 4, packed);
    }
    io.write32(
        CWD_FS,
        (u32::from(regions.tpc_count) << 8) | u32::from(regions.gpc_count),
    );

    // `_nv033310rm` (slot +0xa80): CWD SM-to-GPC/TPC and inverse GPC/TPC-to-SM tables.
    let num_sm_words = if sm_id == 0 {
        0
    } else {
        (((sm_id - 1) >> 2) + 1).min(16) as usize
    };
    for (i, &w) in cwd_sm_words.iter().enumerate().take(num_sm_words) {
        io.write32(CWD_SM_ID_BASE + (i as u32) * 4, w);
    }
    for (i, &w) in inv_sm_words.iter().enumerate() {
        io.write32(CWD_GPC_TPC_SM_ID_BASE + (i as u32) * 4, w);
    }
}

fn wait_fe_bundle_ready<I: Io>(io: &mut I) -> NvStatus {
    for _ in 0..MAX_POLLS {
        let st = io.read32(GR_STATUS);
        if is_pri_error(st) {
            return TIMEOUT;
        }
        if (st & 4) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

fn replay_bundle_list<I: Io>(io: &mut I, list: &[u8]) -> NvStatus {
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in list.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if first || data != last_data {
            io.write32(FE_BUNDLE_DATA, data);
            last_data = data;
            first = false;
        }
        io.write32(FE_BUNDLE_ADDR, addr);
        let st = if (addr as i16) == -0x1f00 {
            wait_gr_idle(io)
        } else {
            wait_fe_bundle_ready(io)
        };
        if st != NvStatus::OK {
            return st;
        }
    }
    NvStatus::OK
}

/// `_nv033228rm` (slot +0x1148) + `_nv033739rm` (slot +0x1150):
/// for every `sw_veid_bundle_init` entry with `(addr as i16) != -0x1f00`,
/// broadcasts `addr | ((veid & 0x3f) << 20)` across all 64 GV100 VEIDs;
/// for `(addr as i16) == -0x1f00` (`0xe100`), writes `addr` once and waits for GR idle.
fn replay_veid_bundle_list<I: Io>(io: &mut I, list: &[u8]) -> NvStatus {
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in list.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if first || data != last_data {
            io.write32(FE_BUNDLE_DATA, data);
            last_data = data;
            first = false;
        }
        if (addr as i16) == -0x1f00 {
            io.write32(FE_BUNDLE_ADDR, addr);
            let st = wait_gr_idle(io);
            if st != NvStatus::OK {
                return st;
            }
        } else {
            for veid in 0..GV100_MAX_SUBCTX {
                io.write32(FE_BUNDLE_ADDR, addr | ((veid & 0x3f) << 20));
                let st = wait_fe_bundle_ready(io);
                if st != NvStatus::OK {
                    return st;
                }
            }
        }
    }
    NvStatus::OK
}

/// `_nv033275rm`: replays `sw_ctx_load`, global CBs, `sw_bundle_init`,
/// `sw_veid_bundle_init`, and `sw_method_init` onto the bound Graphics context.
pub fn replay_init_lists<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> NvStatus {
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }

    // sw_ctx_load (netlist region 5): 12-byte (addr, index, value) triples.
    for chunk in regions.sw_ctx_load.as_chunks::<12>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let value = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        io.write32(addr, value);
    }

    // Slot +0xbb0 (_nv033574rm).
    let r = io.read32(0x41_9bd8);
    if is_pri_error(r) {
        return TIMEOUT;
    }
    io.write32(0x41_9bd8, (r & 0xffff_f8ff) | 0x300);

    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }

    // Save & clear 0x404154; abort before modifying or restoring on failed read.
    let saved_404154 = io.read32(FE_CTXSW_HALT_REG);
    if is_pri_error(saved_404154) || is_pri_error(io.read32(FE_CTXSW_HALT_REG)) {
        return TIMEOUT;
    }
    io.write32(FE_CTXSW_HALT_REG, 0);

    // Row 9 & 10: `_nv033774rm(..., 0)` global CBs + `_nv031689rm` per-PPC CBs.
    let st = program_global_ctx_buffers(io, regions, global_cbs);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }

    // Slot +0xa48 (_nv033196rm -> _nv033195rm): CWD/PD floorsweep + SM ID tables.
    program_cwd_floorsweep(io, regions);

    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }

    // Slot +0x1248(0) (_nv033490rm): clear bits 18:17 of 0x400088.
    let saved_clk = io.read32(GR_CLK_GATE_CTRL);
    if is_pri_error(saved_clk) {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return TIMEOUT;
    }
    io.write32(GR_CLK_GATE_CTRL, saved_clk & 0xfff9_ffff);

    // Enable bundle broadcast and replay sw_bundle_init + sw_veid_bundle_init.
    io.write32(FE_BUNDLE_CONFIG, 0x8000_0000);
    let st = replay_bundle_list(io, regions.sw_bundle_init);
    if st != NvStatus::OK {
        io.write32(FE_BUNDLE_CONFIG, 0);
        let clk = io.read32(GR_CLK_GATE_CTRL);
        let restore_clk = if is_pri_error(clk) { saved_clk } else { clk };
        io.write32(GR_CLK_GATE_CTRL, restore_clk | 0x6_0000);
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }
    let st = replay_veid_bundle_list(io, regions.sw_veid_bundle_init);
    io.write32(FE_BUNDLE_CONFIG, 0);
    if st != NvStatus::OK {
        let clk = io.read32(GR_CLK_GATE_CTRL);
        let restore_clk = if is_pri_error(clk) { saved_clk } else { clk };
        io.write32(GR_CLK_GATE_CTRL, restore_clk | 0x6_0000);
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }

    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        let clk = io.read32(GR_CLK_GATE_CTRL);
        let restore_clk = if is_pri_error(clk) { saved_clk } else { clk };
        io.write32(GR_CLK_GATE_CTRL, restore_clk | 0x6_0000);
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }

    // Slot +0x1248(1) (_nv033490rm) & restore 0x404154.
    let clk = io.read32(GR_CLK_GATE_CTRL);
    if is_pri_error(clk) {
        io.write32(GR_CLK_GATE_CTRL, saved_clk | 0x6_0000);
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return TIMEOUT;
    }
    io.write32(GR_CLK_GATE_CTRL, clk | 0x6_0000);
    io.write32(FE_CTXSW_HALT_REG, saved_404154);

    // sw_method_init (netlist region 7): 8-byte (addr, data) pairs.
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in regions.sw_method_init.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if method_class_kind(addr as u16) == 4 {
            continue;
        }
        if first || data != last_data {
            io.write32(FE_METHOD_DATA, data);
            last_data = data;
            first = false;
        }
        io.write32(FE_METHOD_ADDR, addr | 0x8000_0000);
    }

    // Slot +0x1008 (_nv031591rm) post-init enables observed in GV100 transcript.
    for (reg, mask) in [
        (0x41_8800, 0x20_0000),
        (0x41_be10, 0x80_0000),
        (0x40_8804, 0x400_0000),
    ] {
        let r = io.read32(reg);
        if is_pri_error(r) {
            return TIMEOUT;
        }
        io.write32(reg, r | mask);
    }

    wait_gr_idle(io)
}

/// Diagnostic outcome of [`create_golden_diag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GoldenOutcome {
    pub status: NvStatus,
    /// Step where execution stopped (or `7` on full completion):
    /// `1` = pre-idle, `2` = ctxsw_reset, `3` = fecs_bind, `4` = replay_init_lists,
    /// `5` = fecs_golden_save, `6` = fecs_unload_ctx, `7` = post-idle / done.
    pub step: u32,
    pub fecs_mailbox0: u32,
    pub gr_status: u32,
    /// True when FECS context retirement failed (bind timeout or failed cleanup/step-6 unload),
    /// signalling that the caller must quiesce/reset GR before releasing scratch state.
    pub unload_failed: bool,
}

/// Complete GV100 golden context creation sequence with per-step diagnostics.
pub fn create_golden_diag<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> GoldenOutcome {
    let finish = |io: &mut I, status: NvStatus, step: u32, unload_failed: bool| GoldenOutcome {
        status,
        step,
        fecs_mailbox0: io.read32_diag(FECS_MAILBOX0),
        gr_status: io.read32_diag(GR_STATUS),
        unload_failed,
    };
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return finish(io, st, 1, false);
    }
    let st = ctxsw_reset(io);
    if st != NvStatus::OK {
        return finish(io, st, 2, false);
    }
    let st = fecs_bind(io, inst_block_phys);
    if st != NvStatus::OK {
        // Bind may have already been accepted by FECS before polling failed; attempt
        // ctxsw reset and wait for GR idle, and always set `unload_failed` because
        // neither confirms that FECS retired the scratch instance block.
        let mut diag = finish(io, st, 3, false);
        let _ = ctxsw_reset(io);
        let _ = wait_gr_idle(io);
        diag.unload_failed = true;
        return diag;
    }
    let st = replay_init_lists(io, regions, global_cbs);
    if st != NvStatus::OK {
        let mut diag = finish(io, st, 4, false);
        if fecs_unload_ctx(io, inst_block_phys) != NvStatus::OK || wait_gr_idle(io) != NvStatus::OK
        {
            diag.unload_failed = true;
            let _ = ctxsw_reset(io);
        }
        return diag;
    }
    let st = fecs_golden_save(io, inst_block_phys);
    if st != NvStatus::OK {
        let mut diag = finish(io, st, 5, false);
        if fecs_unload_ctx(io, inst_block_phys) != NvStatus::OK || wait_gr_idle(io) != NvStatus::OK
        {
            diag.unload_failed = true;
            let _ = ctxsw_reset(io);
        }
        return diag;
    }
    // `_nv033702rm`: unload scratch context and clear GR_CUR_CTX valid bit 31.
    let st = fecs_unload_ctx(io, inst_block_phys);
    if st != NvStatus::OK {
        let diag = finish(io, st, 6, true);
        let _ = ctxsw_reset(io);
        let _ = wait_gr_idle(io);
        return diag;
    }
    let st = wait_gr_idle(io);
    finish(io, st, 7, st != NvStatus::OK)
}

/// GM107 CWD/PD floorsweep + SM ID programming (`_nv033405rm` writes `TPC + 0x698`,
/// `GPC + 0xc10 + tpc*4`, `TPC + 0x088`, and `_nv033340rm` writes `0x406500 = 1`).
pub fn program_cwd_floorsweep_gm107<I: Io>(io: &mut I, regions: &GoldenRegions<'_>) {
    if regions.gpc_count == 0 {
        return;
    }
    let gpc_count = usize::from(regions.gpc_count).min(32);

    let mut sm_id = 0u32;
    let mut cwd_sm_words = [0u32; 16];
    let mut inv_sm_words = [0u32; 16];
    for (gpc, &tpc_cnt_u8) in regions.gpc_tpc_counts.iter().enumerate().take(gpc_count) {
        let tpc_cnt = usize::from(tpc_cnt_u8);
        let gpc_base = GPC_UNICAST_BASE + (gpc as u32) * GPC_STRIDE;
        for tpc in 0..tpc_cnt {
            let tpc_base = gpc_base + TPC_IN_GPC_BASE + (tpc as u32) * TPC_STRIDE;
            io.write32(tpc_base + 0x698, sm_id);
            io.write32(gpc_base + 0xc10 + (tpc as u32) * 4, sm_id & 0xff);
            io.write32(tpc_base + 0x088, sm_id);

            let word = (sm_id / 4) as usize;
            let lane = (sm_id % 4) * 8;
            if word < cwd_sm_words.len() {
                cwd_sm_words[word] |= (((gpc as u32) & 0xf) << 4 | ((tpc as u32) & 0xf)) << lane;
            }
            let inv_idx = (tpc >> 2) * gpc_count + gpc;
            if inv_idx < inv_sm_words.len() {
                inv_sm_words[inv_idx] |= (sm_id & 0xff) << ((tpc & 3) * 8);
            }
            sm_id += 1;
        }
    }

    for word_idx in 0..4usize {
        let base = word_idx * 8;
        let mut packed = 0u32;
        for lane in 0..8usize {
            let cnt = u32::from(regions.gpc_tpc_counts[base + lane] & 0xf);
            packed |= cnt << (lane * 4);
        }
        io.write32(CWD_GPC_TPC_ID_BASE + (word_idx as u32) * 4, packed);
        io.write32(PD_GPC_TPC_ID_BASE + (word_idx as u32) * 4, packed);
    }
    for i in 0..8u32 {
        io.write32(0x40_64d0 + i * 4, 0);
    }
    io.write32(0x40_6500, 1);
    io.write32(
        CWD_FS,
        (u32::from(regions.tpc_count) << 8) | u32::from(regions.gpc_count),
    );
    if regions.tpc_count > 0 && regions.tpc_count < 32 {
        io.write32(0x40_41c4, (1u32 << regions.tpc_count) - 1);
    }

    let num_sm_words = if sm_id == 0 {
        0
    } else {
        (((sm_id - 1) >> 2) + 1).min(16) as usize
    };
    for (i, &w) in cwd_sm_words.iter().enumerate().take(num_sm_words) {
        io.write32(CWD_SM_ID_BASE + (i as u32) * 4, w);
    }
    for (i, &w) in inv_sm_words.iter().enumerate() {
        io.write32(CWD_GPC_TPC_SM_ID_BASE + (i as u32) * 4, w);
    }
}

/// Validates required GM107 netlist init-list regions and record widths before touching GR:
/// - Required: `sw_ctx_load` (non-empty, 12-byte records), `sw_bundle_init` (non-empty, 8-byte
///   records), `sw_method_init` (non-empty, 8-byte records), and live GPC/TPC counts within each
///   GPC register block's TPC slot capacity (`(GPC_STRIDE - TPC_IN_GPC_BASE) / TPC_STRIDE`).
/// - Optional on GM107: `sw_veid_bundle_init` (may be empty; if present, must be 8-byte aligned).
pub fn validate_regions_gm107(regions: &GoldenRegions<'_>) -> Result<(), NvStatus> {
    let max_tpcs_per_gpc = (GPC_STRIDE - TPC_IN_GPC_BASE) / TPC_STRIDE;
    let active_gpcs = usize::from(regions.gpc_count);
    if regions.sw_ctx_load.is_empty()
        || !regions.sw_ctx_load.len().is_multiple_of(12)
        || regions.sw_bundle_init.is_empty()
        || !regions.sw_bundle_init.len().is_multiple_of(8)
        || regions.sw_method_init.is_empty()
        || !regions.sw_method_init.len().is_multiple_of(8)
        || !regions.sw_veid_bundle_init.len().is_multiple_of(8)
        || active_gpcs == 0
        || active_gpcs > regions.gpc_tpc_counts.len()
        || regions.tpc_count == 0
        || regions.gpc_tpc_counts[..active_gpcs]
            .iter()
            .any(|&n| u32::from(n) > max_tpcs_per_gpc)
    {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    Ok(())
}

/// GM107 init-list replay (`_nv033275rm` Maxwell 1 variant): replays `sw_ctx_load`,
/// GM107 global CBs (`program_global_ctx_buffers_gm107`), `program_cwd_floorsweep_gm107`,
/// `sw_bundle_init`, `sw_method_init`, and `_nv031590rm` (`0x418800`/`0x41be10`).
pub fn replay_init_lists_gm107<I: Io>(
    io: &mut I,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> NvStatus {
    if let Err(st) = validate_regions_gm107(regions) {
        return st;
    }
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }
    for chunk in regions.sw_ctx_load.as_chunks::<12>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let value = u32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        io.write32(addr, value);
    }
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }
    let saved_404154 = io.read32(FE_CTXSW_HALT_REG);
    if is_pri_error(saved_404154) || is_pri_error(io.read32(FE_CTXSW_HALT_REG)) {
        return TIMEOUT;
    }
    io.write32(FE_CTXSW_HALT_REG, 0);

    let st = program_global_ctx_buffers_gm107(io, regions, global_cbs);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }
    program_cwd_floorsweep_gm107(io, regions);

    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        io.write32(FE_CTXSW_HALT_REG, saved_404154);
        return st;
    }
    // GM107 slot `+0x1248` (`_nv033491rm`) is a no-op; preserve `sw_non_ctx_load`'s `0x40_0088`.
    io.write32(FE_BUNDLE_CONFIG, 0x8000_0000);
    let st = replay_bundle_list(io, regions.sw_bundle_init);
    io.write32(FE_BUNDLE_CONFIG, 0);
    io.write32(FE_CTXSW_HALT_REG, saved_404154);
    if st != NvStatus::OK {
        return st;
    }
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return st;
    }
    let mut last_data = 0u32;
    let mut first = true;
    for chunk in regions.sw_method_init.as_chunks::<8>().0 {
        let addr = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let data = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if method_class_kind(addr as u16) == 4 {
            continue;
        }
        if first || data != last_data {
            io.write32(FE_METHOD_DATA, data);
            last_data = data;
            first = false;
        }
        io.write32(FE_METHOD_ADDR, addr | 0x8000_0000);
    }
    // GM107 slot `+0x1008` (`_nv031590rm`): GPC/PPC post-init enables.
    for (reg, mask) in [(0x41_8800, 0x20_0000), (0x41_be10, 0x80_0000)] {
        let r = io.read32(reg);
        if is_pri_error(r) {
            return TIMEOUT;
        }
        io.write32(reg, r | mask);
    }
    wait_gr_idle(io)
}

/// GM107 `_nv031734rm` (slot `+0xf70`): halt FE ctxsw (`0x404170 = 0x12`), assert & release
/// ctxsw reset (`_nv033330rm`: `0x409614 = 0x70` -> `0x770`), unhalt FE (`0x404170 = 0x10`).
/// Slot `+0x1240` is no-op stub `_nv031732rm` on GM107 (no Volta/Pascal force-clock writes).
pub fn ctxsw_reset_gm107<I: Io>(io: &mut I) -> NvStatus {
    io.write32(FE_CTXSW_USER_STATE, 0x12);
    let mut halted = false;
    for _ in 0..MAX_POLLS {
        let state = io.read32(FE_CTXSW_USER_STATE);
        if is_pri_error(state) {
            io.write32(FE_CTXSW_USER_STATE, 0x10);
            return TIMEOUT;
        }
        if (state & 0x10) == 0 {
            halted = true;
            break;
        }
        io.delay_us(1);
    }
    if !halted {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }

    io.write32(FECS_CTXSW_RESET_CTL, 0x70);
    io.delay_us(3);
    if is_pri_error(io.read32(FECS_CTXSW_RESET_CTL)) {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }
    io.write32(FECS_CTXSW_RESET_CTL, 0x770);
    io.delay_us(3);
    if is_pri_error(io.read32(FECS_CTXSW_RESET_CTL)) {
        io.write32(FE_CTXSW_USER_STATE, 0x10);
        return TIMEOUT;
    }

    io.write32(FE_CTXSW_USER_STATE, 0x10);
    for _ in 0..MAX_POLLS {
        let state = io.read32(FE_CTXSW_USER_STATE);
        if is_pri_error(state) {
            return TIMEOUT;
        }
        if (state & 0x10) == 0 {
            return NvStatus::OK;
        }
        io.delay_us(1);
    }
    TIMEOUT
}

/// Complete GM107 golden context creation sequence with per-step diagnostics.
pub fn create_golden_diag_gm107<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
    global_cbs: &GlobalCtxBuffers,
) -> GoldenOutcome {
    let finish = |io: &mut I, status: NvStatus, step: u32, unload_failed: bool| GoldenOutcome {
        status,
        step,
        fecs_mailbox0: io.read32_diag(FECS_MAILBOX0),
        gr_status: io.read32_diag(GR_STATUS),
        unload_failed,
    };
    if let Err(st) = validate_regions_gm107(regions) {
        return GoldenOutcome {
            status: st,
            step: 0,
            fecs_mailbox0: 0,
            gr_status: 0,
            unload_failed: false,
        };
    }
    let st = wait_gr_idle(io);
    if st != NvStatus::OK {
        return finish(io, st, 1, false);
    }
    let st = ctxsw_reset_gm107(io);
    if st != NvStatus::OK {
        return finish(io, st, 2, false);
    }
    io.write32(0x40_802c, 1);
    let st = fecs_bind(io, inst_block_phys);
    if st != NvStatus::OK {
        // Bind may have already been accepted by FECS before polling failed; reset ctxsw
        // and flag `unload_failed` so the caller quiesces GR before releasing scratch state.
        let diag = finish(io, st, 3, true);
        let _ = ctxsw_reset_gm107(io);
        return diag;
    }
    let st = replay_init_lists_gm107(io, regions, global_cbs);
    if st != NvStatus::OK {
        let mut diag = finish(io, st, 4, false);
        if fecs_unload_ctx(io, inst_block_phys) != NvStatus::OK {
            diag.unload_failed = true;
            let _ = ctxsw_reset_gm107(io);
        }
        return diag;
    }
    let st = fecs_golden_save(io, inst_block_phys);
    if st != NvStatus::OK {
        let mut diag = finish(io, st, 5, false);
        if fecs_unload_ctx(io, inst_block_phys) != NvStatus::OK {
            diag.unload_failed = true;
            let _ = ctxsw_reset_gm107(io);
        }
        return diag;
    }
    let st = fecs_unload_ctx(io, inst_block_phys);
    if st != NvStatus::OK {
        let diag = finish(io, st, 6, true);
        let _ = ctxsw_reset_gm107(io);
        return diag;
    }
    let st = wait_gr_idle(io);
    finish(io, st, 7, false)
}

/// Complete GV100 golden context creation sequence:
/// 1. `wait_gr_idle`
/// 2. `ctxsw_reset` (`_nv031734rm`)
/// 3. `fecs_bind` (`_nv031605rm`)
/// 4. `replay_init_lists` (`_nv033275rm`)
/// 5. `fecs_golden_save` (`_nv013582rm` mode 2)
/// 6. `fecs_unload_ctx` (`_nv033702rm`)
/// 7. `wait_gr_idle`
///
/// The caller must have initialized `inst_block_phys` with a valid GV100 V2 page directory
/// (`0x200/0x204`, `0x208`, `0x298/0x2a0..`) mapping the target VRAM context buffer at a GPU VA,
/// committed `NV_RAMIN_ENGINE_WFI_PTR_LO/HI` (`0x210/0x214`) to `(va & !0xfff) | 4` (`MODE_VIRTUAL`),
/// set `RAMFC + 0xac |= 0x1_0000`, flushed the MMU TLB, and written `1` to `ctx_buf + 0x1c`.
pub fn create_golden<I: Io>(
    io: &mut I,
    inst_block_phys: u64,
    regions: &GoldenRegions<'_>,
) -> NvStatus {
    create_golden_diag(io, inst_block_phys, regions, &GlobalCtxBuffers::default()).status
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec::Vec;

    struct FakeGr {
        writes: Vec<(u32, u32)>,
        last_fecs_method: u32,
        fail_save: bool,
    }

    impl FakeGr {
        fn new() -> Self {
            Self {
                writes: Vec::new(),
                last_fecs_method: 0,
                fail_save: false,
            }
        }
    }

    impl Io for FakeGr {
        fn read32(&mut self, offset: u32) -> u32 {
            match offset {
                GR_STATUS => 0,
                GR_CUR_CTX => 0x807f_db90,
                PMC_ENABLE => PMC_ENABLE_GR,
                GR_ACTIVITY_PENDING => 0,
                FE_CTXSW_USER_STATE => 0,
                FE_CTXSW_HALT_REG => 0x1800,
                GR_CLK_GATE_CTRL => 0xfe07_bfe7,
                FECS_MAILBOX0 => match self.last_fecs_method {
                    FECS_METHOD_BIND => 0x10,
                    FECS_METHOD_GOLDEN_SAVE | FECS_METHOD_SAVE => {
                        if self.fail_save {
                            0x02
                        } else {
                            0x01
                        }
                    }
                    _ => 0,
                },
                _ => 0,
            }
        }
        fn write32(&mut self, offset: u32, value: u32) {
            self.writes.push((offset, value));
            if offset == FECS_METHOD_PUSH {
                self.last_fecs_method = value;
            }
        }
        fn delay_us(&mut self, _microseconds: u32) {}
    }

    #[test]
    fn inst_block_word_matches_gv100_transcript() {
        // Observed [T]: instance block 0x7_fdb9_0000 -> 0x807f_db90.
        assert_eq!(inst_block_word_vidmem(0x7_fdb9_0000), 0x807f_db90);
    }

    #[test]
    fn inst_block_word_encodes_aperture_target() {
        let phys = 0x7_fdb9_0000;
        assert_eq!(inst_block_word(phys, Aperture::Video), 0x807f_db90);
        assert_eq!(inst_block_word(phys, Aperture::SystemCoherent), 0xa07f_db90);
        assert_eq!(
            inst_block_word(phys, Aperture::SystemNoncoherent),
            0xb07f_db90
        );
        // 40-bit sysmem address: bits above 39 are outside the 28-bit page field.
        assert_eq!(
            inst_block_word(0xff_ffff_f000, Aperture::SystemNoncoherent),
            0xbfff_ffff
        );
        assert_eq!(
            inst_block_word(0x100_0000_0000, Aperture::Video),
            0x8000_0000
        );
    }

    struct MailboxGr {
        writes: Vec<(u32, u32)>,
        reply: u32,
    }

    impl Io for MailboxGr {
        fn read32(&mut self, offset: u32) -> u32 {
            if offset == FECS_MAILBOX0 {
                self.reply
            } else {
                0
            }
        }
        fn write32(&mut self, offset: u32, value: u32) {
            self.writes.push((offset, value));
        }
        fn delay_us(&mut self, _us: u32) {}
    }

    fn mailbox_gr(reply: u32) -> MailboxGr {
        MailboxGr {
            writes: Vec::new(),
            reply,
        }
    }

    #[test]
    fn fecs_bind_and_save_with_aperture_emit_target_bits() {
        let mut gr = mailbox_gr(0x10);
        let st = fecs_bind_with_aperture(&mut gr, 0x8000_0000, Aperture::SystemNoncoherent);
        assert_eq!(st, NvStatus::OK);
        assert_eq!(
            gr.writes,
            [
                (FECS_MAILBOX0_CLEAR, 0x30),
                (FECS_METHOD_DATA, 0xb008_0000),
                (FECS_METHOD_PUSH, FECS_METHOD_BIND),
            ]
        );
        let mut gr = mailbox_gr(0x01);
        let st = fecs_save_with_aperture(
            &mut gr,
            0x8000_0000,
            Aperture::SystemCoherent,
            FECS_METHOD_GOLDEN_SAVE,
        );
        assert_eq!(st, NvStatus::OK);
        assert_eq!(
            gr.writes,
            [
                (FECS_MAILBOX0_CLEAR, 0x03),
                (FECS_METHOD_DATA, 0xa008_0000),
                (FECS_METHOD_PUSH, FECS_METHOD_GOLDEN_SAVE),
            ]
        );
    }

    #[test]
    fn fecs_bind_and_save_video_delegates_are_unchanged() {
        let phys = 0x7_fdb9_0000;
        let mut a = mailbox_gr(0x10);
        let mut b = mailbox_gr(0x10);
        assert_eq!(fecs_bind(&mut a, phys), NvStatus::OK);
        assert_eq!(
            fecs_bind_with_aperture(&mut b, phys, Aperture::Video),
            NvStatus::OK
        );
        assert_eq!(a.writes, b.writes);
        assert!(a.writes.contains(&(FECS_METHOD_DATA, 0x807f_db90)));

        let mut a = mailbox_gr(0x02);
        let mut b = mailbox_gr(0x02);
        assert_eq!(fecs_save(&mut a, phys, FECS_METHOD_SAVE), GENERIC);
        assert_eq!(
            fecs_save_with_aperture(&mut b, phys, Aperture::Video, FECS_METHOD_SAVE),
            GENERIC
        );
        assert_eq!(a.writes, b.writes);
        assert_eq!(fecs_bind(&mut mailbox_gr(0x21), phys), GENERIC);
    }

    #[test]
    fn method_class_kind_matches_nv041172rm() {
        assert_eq!(method_class_kind(0xc397), 0); // Volta 3D
        assert_eq!(method_class_kind(0x902d), 1); // 2D
        assert_eq!(method_class_kind(0xa140), 2); // I2M
        assert_eq!(method_class_kind(0xc3c0), 3); // Volta Compute
        assert_eq!(method_class_kind(0x1234), 4); // Unknown
    }

    #[test]
    fn create_golden_emits_exact_fecs_and_list_sequence() {
        let mut ctx_load = [0u8; 12];
        ctx_load[0..4].copy_from_slice(&0x40_5000u32.to_le_bytes());
        ctx_load[8..12].copy_from_slice(&0xdead_beefu32.to_le_bytes());

        let mut bundle = [0u8; 16];
        bundle[0..4].copy_from_slice(&0x0001_0004u32.to_le_bytes());
        bundle[4..8].copy_from_slice(&0x1111_2222u32.to_le_bytes());
        bundle[8..12].copy_from_slice(&0x0001_0008u32.to_le_bytes());
        bundle[12..16].copy_from_slice(&0x1111_2222u32.to_le_bytes()); // same data -> deduped

        let mut methods = [0u8; 16];
        methods[0..4].copy_from_slice(&0x0001_c3c0u32.to_le_bytes());
        methods[4..8].copy_from_slice(&0x5555_6666u32.to_le_bytes());
        methods[8..12].copy_from_slice(&0x0001_1234u32.to_le_bytes()); // unknown class -> skipped
        methods[12..16].copy_from_slice(&0x7777_8888u32.to_le_bytes());

        let mut veid_bundle = [0u8; 16];
        veid_bundle[0..4].copy_from_slice(&0x0001_000cu32.to_le_bytes()); // normal -> 64 VEIDs
        veid_bundle[4..8].copy_from_slice(&0x3333_4444u32.to_le_bytes());
        veid_bundle[8..12].copy_from_slice(&0x0001_e100u32.to_le_bytes()); // 0xe100 -> once + wait_idle
        veid_bundle[12..16].copy_from_slice(&0x0200_0001u32.to_le_bytes());

        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[..6].copy_from_slice(&[7, 7, 7, 6, 7, 6]);
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &veid_bundle,
            gpc_tpc_counts,
            gpc_count: 6,
            tpc_count: 40,
        };
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x98_2c00,
        };
        let mut gr = FakeGr::new();
        let out = create_golden_diag(&mut gr, 0x7_fdb9_0000, &regions, &global_cbs);
        assert_eq!(out.status, NvStatus::OK);
        assert_eq!(out.step, 7);

        // Verify global circular buffers (_nv033774rm + _nv031689rm).
        assert!(gr.writes.contains(&(SCC_RM_BUNDLE_CB_BASE, 0x0100_0060)));
        assert!(gr.writes.contains(&(SCC_RM_BUNDLE_CB_SIZE, 0x8000_0030)));
        assert!(gr.writes.contains(&(SCC_RM_PAGEPOOL_BASE, 0x0100_2000)));
        assert!(gr.writes.contains(&(SCC_RM_PAGEPOOL, 0x8007_d800)));
        assert!(gr.writes.contains(&(GPCS_ATTRIB_CB_BASE, 0x0010_1000)));
        assert!(gr.writes.contains(&(GPCS_ATTRIB_CB_SIZE, 0x8001_3058)));
        assert!(gr.writes.contains(&(0x50_30c0, 0x2730)));
        assert!(gr.writes.contains(&(0x50_30f4, 0x1_e000)));

        // Verify FECS bind uses 0x409840 = 0x30 and 0x807fdb90.
        assert!(gr.writes.contains(&(FECS_MAILBOX0_CLEAR, 0x30)));
        assert!(gr.writes.contains(&(FECS_METHOD_DATA, 0x807f_db90)));
        assert!(gr.writes.contains(&(FECS_METHOD_PUSH, FECS_METHOD_BIND)));
        // Verify sw_ctx_load write.
        assert!(gr.writes.contains(&(0x40_5000, 0xdead_beef)));
        // Verify CWD floorsweep + SM ID tables (_nv033195rm + _nv033409rm + _nv033310rm).
        assert!(gr.writes.contains(&(CWD_GPC_TPC_ID_BASE, 0x0067_6777)));
        assert!(gr.writes.contains(&(CWD_FS, (40 << 8) | 6)));
        assert!(gr.writes.contains(&(CWD_SM_ID_BASE, 0x0302_0100)));
        assert!(gr.writes.contains(&(CWD_GPC_TPC_SM_ID_BASE, 0x0302_0100)));
        // Verify sw_veid_bundle_init broadcasts 64 VEIDs for non-0xe100 + 1 write for 0xe100.
        let veid_writes = gr
            .writes
            .iter()
            .filter(|&&(a, v)| a == FE_BUNDLE_ADDR && (v & 0xffff) == 0x000c)
            .count();
        assert_eq!(veid_writes, 64);
        assert!(gr
            .writes
            .contains(&(FE_BUNDLE_ADDR, 0x0001_000c | (63 << 20))));
        assert!(gr.writes.contains(&(FE_BUNDLE_ADDR, 0x0001_e100)));
        // Verify bundle data written once for sw_bundle_init (deduped) + twice for sw_veid_bundle_init.
        let bundle_data_writes = gr
            .writes
            .iter()
            .filter(|&&(a, _)| a == FE_BUNDLE_DATA)
            .count();
        assert_eq!(bundle_data_writes, 3);
        assert!(gr.writes.contains(&(FE_BUNDLE_ADDR, 0x0001_0004)));
        assert!(gr.writes.contains(&(FE_BUNDLE_ADDR, 0x0001_0008)));
        // Verify valid method written with bit 31 set, unknown class skipped.
        assert!(gr.writes.contains(&(FE_METHOD_ADDR, 0x8001_c3c0)));
        assert!(!gr
            .writes
            .iter()
            .any(|&(a, v)| a == FE_METHOD_ADDR && (v & 0xffff) == 0x1234));
        // Verify 0x404154 restored to 0x1800.
        assert!(gr.writes.contains(&(FE_CTXSW_HALT_REG, 0x1800)));
        // Verify FECS golden save (0x09) and unload (_nv033702rm: 0x01 + GR_CUR_CTX bit 31 cleared).
        assert!(gr.writes.contains(&(FECS_MAILBOX0_CLEAR, 0x03)));
        assert!(gr
            .writes
            .contains(&(FECS_METHOD_PUSH, FECS_METHOD_GOLDEN_SAVE)));
        assert!(gr.writes.contains(&(FECS_METHOD_PUSH, FECS_METHOD_SAVE)));
        assert!(gr.writes.contains(&(GR_CUR_CTX, 0x007f_db90)));
    }

    #[test]
    fn fecs_golden_save_reports_failure() {
        let mut gr = FakeGr::new();
        gr.fail_save = true;
        let st = create_golden(&mut gr, 0x7_fdb9_0000, &GoldenRegions::default());
        assert_eq!(st, GENERIC);
    }

    #[test]
    fn gpu_lost_readbacks_bail_immediately_without_spinning() {
        struct DeadGpu {
            delays: u32,
        }
        impl Io for DeadGpu {
            fn read32(&mut self, _offset: u32) -> u32 {
                u32::MAX
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, us: u32) {
                self.delays += us;
            }
        }
        let mut dead = DeadGpu { delays: 0 };
        assert_eq!(wait_gr_idle(&mut dead), TIMEOUT);
        assert_eq!(ctxsw_reset(&mut dead), TIMEOUT);
        assert_eq!(fecs_bind(&mut dead, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(fecs_golden_save(&mut dead, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(dead.delays, 0);

        // 0xbad0_xxxx PRI error readbacks must also fail with TIMEOUT rather than OK.
        struct PriErrorGpu;
        impl Io for PriErrorGpu {
            fn read32(&mut self, offset: u32) -> u32 {
                match offset {
                    GR_CUR_CTX => 0x8000_0001,
                    PMC_ENABLE => PMC_ENABLE_GR,
                    _ => 0xbad0_0000,
                }
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut pri_err = PriErrorGpu;
        assert_eq!(wait_gr_idle(&mut pri_err), TIMEOUT);
        assert_eq!(ctxsw_reset(&mut pri_err), TIMEOUT);

        // 0xbad0_xxxx PRI error on FECS_MAILBOX0 must bail immediately in fecs_bind and fecs_save.
        struct MailboxPriErr {
            delays: u32,
        }
        impl Io for MailboxPriErr {
            fn read32(&mut self, _offset: u32) -> u32 {
                0xbad0_0001
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, us: u32) {
                self.delays += us;
            }
        }
        let mut mb_err = MailboxPriErr { delays: 0 };
        assert_eq!(fecs_bind(&mut mb_err, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(fecs_golden_save(&mut mb_err, 0x7_fdb9_0000), TIMEOUT);
        assert_eq!(mb_err.delays, 0);

        // Force-clock PRI error on GPCCS/BE after FECS/GPCCS was forced on must clear prior force-clock bits.
        struct PartialForceClkPriErr {
            fail_reg: u32,
            writes: Vec<(u32, u32)>,
        }
        impl Io for PartialForceClkPriErr {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == FE_CTXSW_USER_STATE {
                    0
                } else if offset == self.fail_reg {
                    0xbad0_0000
                } else {
                    0x0000_0001
                }
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.writes.push((offset, value));
            }
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut gpccs_err = PartialForceClkPriErr {
            fail_reg: GPCCS_FORCE_CLK,
            writes: Vec::new(),
        };
        assert_eq!(ctxsw_reset(&mut gpccs_err), TIMEOUT);
        assert_eq!(
            gpccs_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == FECS_FORCE_CLK)
                .map(|&(_, v)| v & 0x10),
            Some(0)
        );
        let mut be_err = PartialForceClkPriErr {
            fail_reg: BE_FORCE_CLK,
            writes: Vec::new(),
        };
        assert_eq!(ctxsw_reset(&mut be_err), TIMEOUT);
        assert_eq!(
            be_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == GPCCS_FORCE_CLK)
                .map(|&(_, v)| v & 0x10),
            Some(0)
        );
        assert_eq!(
            be_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == FECS_FORCE_CLK)
                .map(|&(_, v)| v & 0x10),
            Some(0)
        );

        // Force-clock read returning 0xbad0_0000 after healthy halt poll must bail without writing.
        struct ForceClkPriErr {
            writes: Vec<(u32, u32)>,
        }
        impl Io for ForceClkPriErr {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == FE_CTXSW_USER_STATE {
                    0
                } else {
                    0xbad0_0000
                }
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.writes.push((offset, value));
            }
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut fc_err = ForceClkPriErr { writes: Vec::new() };
        assert_eq!(ctxsw_reset(&mut fc_err), TIMEOUT);
        assert!(!fc_err.writes.iter().any(|&(r, _)| r == FECS_FORCE_CLK));
        assert_eq!(
            fc_err
                .writes
                .iter()
                .rev()
                .find(|&&(r, _)| r == FE_CTXSW_USER_STATE),
            Some(&(FE_CTXSW_USER_STATE, 0x10))
        );

        // Final FE_CTXSW_USER_STATE reset poll returning 0xbad0_0000 must return TIMEOUT, not OK.
        struct FinalPollPriErr {
            fe_reads: u32,
        }
        impl Io for FinalPollPriErr {
            fn read32(&mut self, offset: u32) -> u32 {
                if offset == FE_CTXSW_USER_STATE {
                    self.fe_reads += 1;
                    if self.fe_reads == 1 {
                        0
                    } else {
                        0xbad0_0000
                    }
                } else {
                    0
                }
            }
            fn write32(&mut self, _offset: u32, _value: u32) {}
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut final_err = FinalPollPriErr { fe_reads: 0 };
        assert_eq!(ctxsw_reset(&mut final_err), TIMEOUT);

        // Initial halt-state poll returning 0xbad0_0000 after writing 0x12 must still issue 0x10 unhalt.
        struct HaltPollPriErr {
            writes: Vec<(u32, u32)>,
        }
        impl Io for HaltPollPriErr {
            fn read32(&mut self, _offset: u32) -> u32 {
                0xbad0_0000
            }
            fn write32(&mut self, offset: u32, value: u32) {
                self.writes.push((offset, value));
            }
            fn delay_us(&mut self, _us: u32) {}
        }
        let mut halt_err = HaltPollPriErr { writes: Vec::new() };
        assert_eq!(ctxsw_reset(&mut halt_err), TIMEOUT);
        assert_eq!(
            halt_err.writes.as_slice(),
            &[(FE_CTXSW_USER_STATE, 0x12), (FE_CTXSW_USER_STATE, 0x10)]
        );
    }

    #[test]
    fn create_golden_gm107_emits_exact_fecs_and_list_sequence() {
        let mut ctx_load = [0u8; 12];
        ctx_load[0..4].copy_from_slice(&0x40_5000u32.to_le_bytes());
        ctx_load[8..12].copy_from_slice(&0xdead_beefu32.to_le_bytes());

        let mut bundle = [0u8; 8];
        bundle[0..4].copy_from_slice(&0x0001_0004u32.to_le_bytes());
        bundle[4..8].copy_from_slice(&0x1111_2222u32.to_le_bytes());

        let mut methods = [0u8; 16];
        methods[0..4].copy_from_slice(&0x0001_b0c0u32.to_le_bytes());
        methods[4..8].copy_from_slice(&0x5555_6666u32.to_le_bytes());
        methods[8..12].copy_from_slice(&0x0001_1234u32.to_le_bytes());
        methods[12..16].copy_from_slice(&0x7777_8888u32.to_le_bytes());

        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4; // Desktop GTX 750: 1 GPC, 4 TPCs
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 4,
        };
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x20_0000,
        };
        let mut gr = FakeGr::new();
        let out = create_golden_diag_gm107(&mut gr, 0x3f80_0000, &regions, &global_cbs);
        assert_eq!(out.status, NvStatus::OK);
        assert_eq!(out.step, 7);

        // GM107 ctxsw_reset skips Volta/Pascal force-clock writes (`+0x1240` is stub `_nv031732rm`).
        assert!(!gr.writes.iter().any(|&(r, _)| r == FECS_FORCE_CLK));
        assert!(!gr.writes.iter().any(|&(r, _)| r == GPCCS_FORCE_CLK));
        assert!(!gr.writes.iter().any(|&(r, _)| r == BE_FORCE_CLK));
        let reset_assert = gr
            .writes
            .iter()
            .position(|&w| w == (FECS_CTXSW_RESET_CTL, 0x70))
            .expect("reset assert written");
        let reset_release = gr
            .writes
            .iter()
            .position(|&w| w == (FECS_CTXSW_RESET_CTL, 0x770))
            .expect("reset release written");
        assert!(
            reset_assert < reset_release,
            "reset assert must precede release"
        );

        // Global circular buffers (`_nv031695rm`, `_nv031693rm`, `_nv031690rm`, `_nv031684rm`).
        assert!(gr.writes.contains(&(SCC_RM_BUNDLE_CB_BASE, 0x0100_0060)));
        assert!(gr.writes.contains(&(SCC_RM_BUNDLE_CB_SIZE, 0x8000_0030)));
        assert!(gr.writes.contains(&(SCC_RM_PAGEPOOL, 0x8000_0080)));
        assert!(gr.writes.contains(&(0x41_8810, 0x8010_1000)));
        assert!(!gr.writes.iter().any(|&(r, _)| r == GPCS_ATTRIB_CB_BASE));
        assert!(gr.writes.contains(&(0x50_30c0, 0xaa0 * 4)));
        assert!(gr.writes.contains(&(0x50_30e4, 0x1000 * 4)));

        // CWD floorsweep & SM ID table for 1 GPC / 4 TPCs (`_nv033340rm` writes 1 to 0x406500).
        assert!(gr.writes.contains(&(0x40_6500, 1)));
        assert!(gr.writes.contains(&(CWD_FS, (4 << 8) | 1)));
        assert!(gr.writes.contains(&(PD_GPC_TPC_ID_BASE, 4)));
        assert!(gr.writes.contains(&(CWD_SM_ID_BASE, 0x0302_0100)));

        // Netlist replay: sw_ctx_load, sw_bundle_init (while broadcast enabled), sw_method_init.
        let ctx_load_pos = gr
            .writes
            .iter()
            .position(|&w| w == (0x40_5000, 0xdead_beef))
            .expect("sw_ctx_load write");
        let bundle_on = gr
            .writes
            .iter()
            .position(|&w| w == (FE_BUNDLE_CONFIG, 0x8000_0000))
            .expect("bundle broadcast enabled");
        let bundle_data = gr
            .writes
            .iter()
            .position(|&w| w == (FE_BUNDLE_DATA, 0x1111_2222))
            .expect("fixture bundle data written");
        let bundle_addr = gr
            .writes
            .iter()
            .position(|&w| w == (FE_BUNDLE_ADDR, 0x0001_0004))
            .expect("fixture bundle addr written");
        let bundle_off = gr
            .writes
            .iter()
            .skip(bundle_on + 1)
            .position(|&w| w == (FE_BUNDLE_CONFIG, 0))
            .map(|off| bundle_on + 1 + off)
            .expect("bundle broadcast disabled");
        assert!(
            ctx_load_pos < bundle_on
                && bundle_on < bundle_data
                && bundle_data < bundle_addr
                && bundle_addr < bundle_off,
            "bundle data/addr must be submitted while FE_BUNDLE_CONFIG broadcast is enabled"
        );
        let method_data = gr
            .writes
            .iter()
            .position(|&w| w == (FE_METHOD_DATA, 0x5555_6666))
            .expect("method data written");
        let method_addr = gr
            .writes
            .iter()
            .position(|&w| w == (FE_METHOD_ADDR, 0x8001_b0c0))
            .expect("method addr written");
        assert!(bundle_off < method_data && method_data < method_addr);
        assert!(!gr
            .writes
            .iter()
            .any(|&(r, v)| r == FE_METHOD_ADDR && (v as u16) == 0x1234));

        // FECS bind, golden save, and unload in exact order.
        let fecs_bind_pos = gr
            .writes
            .iter()
            .position(|&w| w == (FECS_METHOD_PUSH, FECS_METHOD_BIND))
            .expect("FECS bind pushed");
        let fecs_golden_pos = gr
            .writes
            .iter()
            .position(|&w| w == (FECS_METHOD_PUSH, FECS_METHOD_GOLDEN_SAVE))
            .expect("FECS golden save pushed");
        let fecs_unload_pos = gr
            .writes
            .iter()
            .position(|&w| w == (FECS_METHOD_PUSH, FECS_METHOD_SAVE))
            .expect("FECS unload pushed");
        assert!(
            reset_release < fecs_bind_pos
                && fecs_bind_pos < ctx_load_pos
                && method_addr < fecs_golden_pos
                && fecs_golden_pos < fecs_unload_pos,
            "FECS bind -> replay -> golden save -> unload ordering violated"
        );
    }

    #[test]
    fn gm107_rejects_missing_or_malformed_required_regions_before_mmio() {
        let valid_ctx = [0u8; 12];
        let valid_bundle = [0u8; 8];
        let valid_methods = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4;
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x20_0000,
        };
        let bad_cases = [
            GoldenRegions {
                sw_bundle_init: &valid_bundle,
                sw_ctx_load: &[],
                sw_method_init: &valid_methods,
                sw_veid_bundle_init: &[],
                gpc_tpc_counts,
                gpc_count: 1,
                tpc_count: 4,
            },
            GoldenRegions {
                sw_bundle_init: &valid_bundle,
                sw_ctx_load: &[0u8; 10],
                sw_method_init: &valid_methods,
                sw_veid_bundle_init: &[],
                gpc_tpc_counts,
                gpc_count: 1,
                tpc_count: 4,
            },
            GoldenRegions {
                sw_bundle_init: &[],
                sw_ctx_load: &valid_ctx,
                sw_method_init: &valid_methods,
                sw_veid_bundle_init: &[],
                gpc_tpc_counts,
                gpc_count: 1,
                tpc_count: 4,
            },
            GoldenRegions {
                sw_bundle_init: &valid_bundle,
                sw_ctx_load: &valid_ctx,
                sw_method_init: &[0u8; 4],
                sw_veid_bundle_init: &[],
                gpc_tpc_counts,
                gpc_count: 1,
                tpc_count: 4,
            },
        ];
        for bad in bad_cases {
            let mut gr = FakeGr::new();
            let out = create_golden_diag_gm107(&mut gr, 0x3f80_0000, &bad, &global_cbs);
            assert_eq!(out.status, NvStatus::INVALID_ARGUMENT);
            assert_eq!(out.step, 0);
            assert!(
                gr.writes.is_empty(),
                "must not touch GR on malformed netlist"
            );
        }
    }

    #[test]
    fn gm107_golden_save_failure_unloads_bound_scratch_context() {
        struct FailGoldenSave {
            inner: FakeGr,
            last_method: u32,
        }
        impl Io for FailGoldenSave {
            fn read32(&mut self, reg: u32) -> u32 {
                if reg == FECS_MAILBOX0 && self.last_method == FECS_METHOD_GOLDEN_SAVE {
                    return 0xbad0_0001;
                }
                self.inner.read32(reg)
            }
            fn write32(&mut self, reg: u32, val: u32) {
                if reg == FECS_METHOD_PUSH {
                    self.last_method = val;
                }
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let methods = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4;
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 4,
        };
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x20_0000,
        };
        let mut gr = FailGoldenSave {
            inner: FakeGr::new(),
            last_method: 0,
        };
        let out = create_golden_diag_gm107(&mut gr, 0x3f80_0000, &regions, &global_cbs);
        assert_ne!(out.status, NvStatus::OK);
        assert_eq!(out.step, 5);
        assert_eq!(out.fecs_mailbox0, 0xbad0_0001);
        assert!(!out.unload_failed);
        let save_pos = gr
            .inner
            .writes
            .iter()
            .position(|&w| w == (FECS_METHOD_PUSH, FECS_METHOD_GOLDEN_SAVE))
            .expect("golden save attempted");
        let unload_pos = gr
            .inner
            .writes
            .iter()
            .position(|&w| w == (FECS_METHOD_PUSH, FECS_METHOD_SAVE))
            .expect("bound scratch context unloaded on golden save failure");
        assert!(save_pos < unload_pos);

        // If cleanup unload ALSO fails, `unload_failed` is flagged and `ctxsw_reset_gm107` runs.
        struct FailSaveAndUnload {
            inner: FakeGr,
            last_method: u32,
        }
        impl Io for FailSaveAndUnload {
            fn read32(&mut self, reg: u32) -> u32 {
                if reg == FECS_MAILBOX0
                    && matches!(self.last_method, FECS_METHOD_GOLDEN_SAVE | FECS_METHOD_SAVE)
                {
                    return 0xbad0_0002;
                }
                self.inner.read32(reg)
            }
            fn write32(&mut self, reg: u32, val: u32) {
                if reg == FECS_METHOD_PUSH {
                    self.last_method = val;
                }
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let mut gr2 = FailSaveAndUnload {
            inner: FakeGr::new(),
            last_method: 0,
        };
        let out2 = create_golden_diag_gm107(&mut gr2, 0x3f80_0000, &regions, &global_cbs);
        assert_ne!(out2.status, NvStatus::OK);
        assert_eq!(out2.step, 5);
        assert!(out2.unload_failed);
        let reset_count = gr2
            .inner
            .writes
            .iter()
            .filter(|&&w| w == (FECS_CTXSW_RESET_CTL, 0x70))
            .count();
        assert_eq!(
            reset_count, 2,
            "failed cleanup unload must trigger a recovery ctxsw reset"
        );
    }

    #[test]
    fn ctxsw_reset_gm107_rejects_pri_error_on_both_reset_readbacks() {
        for fail_on_read in [1u32, 2u32] {
            struct PriFailReset {
                inner: FakeGr,
                reset_reads: u32,
                fail_on_read: u32,
            }
            impl Io for PriFailReset {
                fn read32(&mut self, reg: u32) -> u32 {
                    if reg == FECS_CTXSW_RESET_CTL {
                        self.reset_reads += 1;
                        if self.reset_reads == self.fail_on_read {
                            return 0xbad0_0001;
                        }
                        return 0x70;
                    }
                    self.inner.read32(reg)
                }
                fn write32(&mut self, reg: u32, val: u32) {
                    self.inner.write32(reg, val);
                }
                fn delay_us(&mut self, us: u32) {
                    self.inner.delay_us(us);
                }
            }
            let mut io = PriFailReset {
                inner: FakeGr::new(),
                reset_reads: 0,
                fail_on_read,
            };
            assert_eq!(ctxsw_reset_gm107(&mut io), TIMEOUT);
            assert_eq!(io.reset_reads, fail_on_read);
            assert_eq!(
                io.inner.writes.last().copied(),
                Some((FE_CTXSW_USER_STATE, 0x10)),
                "FE ctxsw must be unhalted on PRI error during reset readback #{fail_on_read}"
            );
            if fail_on_read == 1 {
                assert!(
                    !io.inner.writes.contains(&(FECS_CTXSW_RESET_CTL, 0x770)),
                    "must abort before releasing reset when assert readback returned PRI error"
                );
            }
        }
    }

    #[test]
    fn fecs_unload_ctx_rejects_failed_cur_ctx_read_without_writing_cur_ctx() {
        for sentinel in [u32::MAX, 0xbad0_0001] {
            struct FailCurCtxRead {
                inner: FakeGr,
                sentinel: u32,
            }
            impl Io for FailCurCtxRead {
                fn read32(&mut self, reg: u32) -> u32 {
                    if reg == GR_CUR_CTX {
                        return self.sentinel;
                    }
                    self.inner.read32(reg)
                }
                fn write32(&mut self, reg: u32, val: u32) {
                    self.inner.write32(reg, val);
                }
                fn delay_us(&mut self, us: u32) {
                    self.inner.delay_us(us);
                }
            }
            let mut io = FailCurCtxRead {
                inner: FakeGr::new(),
                sentinel,
            };
            assert_eq!(fecs_unload_ctx(&mut io, 0x3f80_0000), TIMEOUT);
            assert!(
                !io.inner.writes.iter().any(|&(r, _)| r == GR_CUR_CTX),
                "must not write masked sentinel back to GR_CUR_CTX when read failed ({sentinel:#x})"
            );
        }
    }

    #[test]
    fn replay_init_lists_gm107_rejects_failed_reads_without_restoring_sentinel() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let methods = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4;
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 4,
        };
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x20_0000,
        };

        for (fail_on_read, sentinel) in [
            (1u32, u32::MAX),
            (1u32, 0xbad0_0001),
            (2u32, u32::MAX),
            (2u32, 0xbad0_0002),
        ] {
            struct FailHaltReg {
                inner: FakeGr,
                reads: u32,
                fail_on_read: u32,
                sentinel: u32,
            }
            impl Io for FailHaltReg {
                fn read32(&mut self, reg: u32) -> u32 {
                    if reg == FE_CTXSW_HALT_REG {
                        self.reads += 1;
                        if self.reads == self.fail_on_read {
                            return self.sentinel;
                        }
                    }
                    self.inner.read32(reg)
                }
                fn write32(&mut self, reg: u32, val: u32) {
                    self.inner.write32(reg, val);
                }
                fn delay_us(&mut self, us: u32) {
                    self.inner.delay_us(us);
                }
            }
            let mut io = FailHaltReg {
                inner: FakeGr::new(),
                reads: 0,
                fail_on_read,
                sentinel,
            };
            assert_eq!(
                replay_init_lists_gm107(&mut io, &regions, &global_cbs),
                TIMEOUT
            );
            assert!(
                !io.inner.writes.iter().any(|&(r, _)| r == FE_CTXSW_HALT_REG),
                "must not clear or restore FE_CTXSW_HALT_REG after failed read #{fail_on_read} ({sentinel:#x})"
            );

            // GV100 replay must also reject failed FE_CTXSW_HALT_REG read without restoring sentinel.
            let mut io_v = FailHaltReg {
                inner: FakeGr::new(),
                reads: 0,
                fail_on_read,
                sentinel,
            };
            assert_eq!(replay_init_lists(&mut io_v, &regions, &global_cbs), TIMEOUT);
            assert!(!io_v
                .inner
                .writes
                .iter()
                .any(|&(r, _)| r == FE_CTXSW_HALT_REG));
        }

        // Global CB RMW read failure must abort replay and restore the valid saved FE_CTXSW_HALT_REG.
        struct FailGlobalCbRmw {
            inner: FakeGr,
        }
        impl Io for FailGlobalCbRmw {
            fn read32(&mut self, reg: u32) -> u32 {
                if reg == 0x41_980c {
                    return u32::MAX;
                }
                self.inner.read32(reg)
            }
            fn write32(&mut self, reg: u32, val: u32) {
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let mut io = FailGlobalCbRmw {
            inner: FakeGr::new(),
        };
        assert_eq!(
            replay_init_lists_gm107(&mut io, &regions, &global_cbs),
            TIMEOUT
        );
        assert!(!io.inner.writes.iter().any(|&(r, _)| r == 0x41_980c));
        assert_eq!(
            io.inner.writes.last().copied(),
            Some((FE_CTXSW_HALT_REG, 0x1800))
        );
    }

    #[test]
    fn create_golden_diag_keeps_unload_failed_after_step6_cur_ctx_pri_error() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let methods = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4;
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 4,
        };
        let global_cbs = GlobalCtxBuffers::default();

        struct FailStep6CurCtx {
            inner: FakeGr,
            saw_save_unload: bool,
            failed_once: bool,
        }
        impl Io for FailStep6CurCtx {
            fn read32(&mut self, reg: u32) -> u32 {
                if reg == GR_CUR_CTX && self.saw_save_unload && !self.failed_once {
                    self.failed_once = true;
                    return 0xbad0_0001;
                }
                self.inner.read32(reg)
            }
            fn write32(&mut self, reg: u32, val: u32) {
                if reg == FECS_METHOD_PUSH && val == FECS_METHOD_SAVE {
                    self.saw_save_unload = true;
                }
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let mut io = FailStep6CurCtx {
            inner: FakeGr::new(),
            saw_save_unload: false,
            failed_once: false,
        };
        let out = create_golden_diag(&mut io, 0x3f80_0000, &regions, &global_cbs);
        assert_eq!(out.step, 6);
        assert_eq!(out.status, TIMEOUT);
        assert!(
            out.unload_failed,
            "step-6 unload failure must keep unload_failed set even when ctxsw_reset + wait_gr_idle return OK"
        );
        // Recovery ctxsw_reset must still have executed after step-6 unload failure.
        let reset_count = io
            .inner
            .writes
            .iter()
            .filter(|&&w| w == (FECS_CTXSW_RESET_CTL, 0x70))
            .count();
        assert_eq!(reset_count, 2);
    }

    #[test]
    fn create_golden_diag_keeps_unload_failed_after_step3_bind_timeout() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let methods = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4;
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 4,
        };
        let global_cbs = GlobalCtxBuffers::default();

        struct FailStep3Bind {
            inner: FakeGr,
            saw_bind: bool,
            post_bind_idle_reads: u32,
        }
        impl Io for FailStep3Bind {
            fn read32(&mut self, reg: u32) -> u32 {
                if self.saw_bind && reg == FECS_MAILBOX0 {
                    return 0xbad0_0001;
                }
                if self.saw_bind && reg == GR_CUR_CTX {
                    self.post_bind_idle_reads += 1;
                    // Valid GR_CUR_CTX with no pending activity: wait_gr_idle returns OK
                    // without proving FECS retired the scratch instance block.
                    return 0x8000_0001;
                }
                if self.saw_bind && reg == GR_ACTIVITY_PENDING {
                    return 0;
                }
                self.inner.read32(reg)
            }
            fn write32(&mut self, reg: u32, val: u32) {
                if reg == FECS_METHOD_PUSH && val == FECS_METHOD_BIND {
                    self.saw_bind = true;
                }
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let mut io = FailStep3Bind {
            inner: FakeGr::new(),
            saw_bind: false,
            post_bind_idle_reads: 0,
        };
        let out = create_golden_diag(&mut io, 0x3f80_0000, &regions, &global_cbs);
        assert_eq!(out.step, 3);
        assert_eq!(out.status, TIMEOUT);
        assert!(
            out.unload_failed,
            "step-3 bind timeout must always set unload_failed even when ctxsw_reset + wait_gr_idle return OK"
        );
        let reset_count = io
            .inner
            .writes
            .iter()
            .filter(|&&w| w == (FECS_CTXSW_RESET_CTL, 0x70))
            .count();
        assert_eq!(reset_count, 2, "recovery ctxsw_reset must still run");
        assert!(
            io.post_bind_idle_reads >= 1,
            "recovery wait_gr_idle must still run"
        );
    }

    #[test]
    fn create_golden_diag_gm107_uses_non_latching_diag_reads_on_finish() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let methods = [0u8; 8];
        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = 4;
        let regions = GoldenRegions {
            sw_bundle_init: &bundle,
            sw_ctx_load: &ctx_load,
            sw_method_init: &methods,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: 4,
        };
        let global_cbs = GlobalCtxBuffers {
            bundle_cb_va: 0x1_0000_6000,
            bundle_cb_size: 0x3000,
            pagepool_va: 0x1_0020_0000,
            attrib_cb_va: 0x1_0100_0000,
            attrib_cb_size: 0x20_0000,
        };

        struct LatchingTestIo {
            inner: FakeGr,
            first_io_err: Option<i32>,
            diag_reads: u32,
        }
        impl Io for LatchingTestIo {
            fn read32(&mut self, reg: u32) -> u32 {
                let v = self.inner.read32(reg);
                if is_pri_error(v) && self.first_io_err.is_none() {
                    self.first_io_err = Some(-5);
                }
                v
            }
            fn read32_diag(&mut self, _reg: u32) -> u32 {
                self.diag_reads += 1;
                // Transient PRI error on diagnostic read must NOT latch first_io_err.
                0xbad0_00ff
            }
            fn write32(&mut self, reg: u32, val: u32) {
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let mut io = LatchingTestIo {
            inner: FakeGr::new(),
            first_io_err: None,
            diag_reads: 0,
        };
        let out = create_golden_diag_gm107(&mut io, 0x3f80_0000, &regions, &global_cbs);
        assert_eq!(out.status, NvStatus::OK);
        assert_eq!(out.step, 7);
        assert_eq!(io.diag_reads, 2);
        assert_eq!(out.fecs_mailbox0, 0xbad0_00ff);
        assert_eq!(out.gr_status, 0xbad0_00ff);
        assert_eq!(
            io.first_io_err, None,
            "diagnostic read PRI errors must not latch operational first_io_err"
        );

        // Both public global-buffer helpers return TIMEOUT directly on PRI error.
        struct PriOnEnable {
            inner: FakeGr,
        }
        impl Io for PriOnEnable {
            fn read32(&mut self, reg: u32) -> u32 {
                if reg == 0x41_980c {
                    return 0xbad0_0001;
                }
                self.inner.read32(reg)
            }
            fn write32(&mut self, reg: u32, val: u32) {
                self.inner.write32(reg, val);
            }
            fn delay_us(&mut self, us: u32) {
                self.inner.delay_us(us);
            }
        }
        let mut pri_io = PriOnEnable {
            inner: FakeGr::new(),
        };
        assert_eq!(
            program_global_ctx_buffers(&mut pri_io, &regions, &global_cbs),
            TIMEOUT
        );
        assert_eq!(
            program_global_ctx_buffers_gm107(&mut pri_io, &regions, &global_cbs),
            TIMEOUT
        );
    }

    #[test]
    fn gm107_boot_failure_target_pmc_preserves_pgraph_bit_unless_halted() {
        let pre_pmc: u32 = 0x0010_0001;
        let fifo_ce_mask: u32 = (1 << 8) | (1 << 6) | (1 << 21);

        // When FECS+GPCCS halts were confirmed, bit 12 and PFIFO/CE are all held in reset.
        assert_eq!(
            gm107_boot_failure_target_pmc(
                true,
                pre_pmc | (1 << 12) | fifo_ce_mask,
                fifo_ce_mask,
                None
            ),
            Some(pre_pmc)
        );

        // When a Falcon halt failed and PGRAPH bit 12 is still set, bit 12 MUST remain set
        // while PFIFO/CE bits are still cleared so a later retry performs halt-before-reset.
        let cur_running = pre_pmc | fifo_ce_mask | (1 << 12) | (1 << 16);
        assert_eq!(
            gm107_boot_failure_target_pmc(
                false,
                pre_pmc | fifo_ce_mask,
                fifo_ce_mask,
                Some(cur_running)
            ),
            Some(pre_pmc | (1 << 12))
        );

        // When halt failed and NV_PMC_ENABLE cannot be read cleanly, refuse to write 0x200.
        assert_eq!(
            gm107_boot_failure_target_pmc(false, pre_pmc, fifo_ce_mask, None),
            None
        );
        assert_eq!(
            gm107_boot_failure_target_pmc(false, pre_pmc, fifo_ce_mask, Some(u32::MAX)),
            None
        );
        assert_eq!(
            gm107_boot_failure_target_pmc(false, pre_pmc, fifo_ce_mask, Some(0xbadf_5040)),
            None
        );
    }

    #[test]
    fn validate_regions_gm107_rejects_per_gpc_tpc_overflow() {
        let ctx_load = [0u8; 12];
        let bundle = [0u8; 8];
        let method = [0u8; 8];
        let max_per_gpc = ((GPC_STRIDE - TPC_IN_GPC_BASE) / TPC_STRIDE) as u8;
        assert_eq!(max_per_gpc, 8);

        let mut gpc_tpc_counts = [0u8; 32];
        gpc_tpc_counts[0] = max_per_gpc;
        let ok_regions = GoldenRegions {
            sw_ctx_load: &ctx_load,
            sw_bundle_init: &bundle,
            sw_method_init: &method,
            sw_veid_bundle_init: &[],
            gpc_tpc_counts,
            gpc_count: 1,
            tpc_count: max_per_gpc,
        };
        assert_eq!(validate_regions_gm107(&ok_regions), Ok(()));

        let mut overflow_counts = [0u8; 32];
        overflow_counts[0] = max_per_gpc + 1;
        let bad_regions = GoldenRegions {
            gpc_tpc_counts: overflow_counts,
            tpc_count: max_per_gpc + 1,
            ..ok_regions
        };
        assert_eq!(
            validate_regions_gm107(&bad_regions),
            Err(NvStatus::INVALID_ARGUMENT)
        );

        let mut second_gpc_overflow = [0u8; 32];
        second_gpc_overflow[0] = 4;
        second_gpc_overflow[1] = max_per_gpc + 1;
        let bad_second = GoldenRegions {
            gpc_tpc_counts: second_gpc_overflow,
            gpc_count: 2,
            tpc_count: 4 + max_per_gpc + 1,
            ..ok_regions
        };
        assert_eq!(
            validate_regions_gm107(&bad_second),
            Err(NvStatus::INVALID_ARGUMENT)
        );

        let bad_gpc_count = GoldenRegions {
            gpc_count: 33,
            ..ok_regions
        };
        assert_eq!(
            validate_regions_gm107(&bad_gpc_count),
            Err(NvStatus::INVALID_ARGUMENT)
        );
    }
}
