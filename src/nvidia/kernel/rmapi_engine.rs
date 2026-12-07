//! Hardware `rmapi::channel::Engine` provider for a live GV100 GPU.
//!
//! Connects the verified RM API channel state machine (`nv_rs_core::rmapi::channel`)
//! to real GV100 hardware registers (BAR0 FIFO/CCSR/runlist/preempt/timer/bus flush)
//! and VRAM (instance blocks, USERD clear, runlist buffers, context buffers via the
//! BAR0 PRAMIN window `0x1700` / `0x700000`, saving and restoring `0x1700`).
use crate::irq::{IrqCallbacks, NONE, WAKE_THREAD};
use crate::kernel_vec::KernelVec;
use core::ffi::c_void;
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::chip_arch::ArchFamily;
use nv_rs_core::gpu::gv100_irq_service::{
    StormGuardedServicer, PMC_BIT_PGRAPH, PMC_INTR_EN_SET_0, XVE_EOI,
};
use nv_rs_core::gpu::legacy_hal::{
    self,
    chip::{ChipId, ChipProfile as LegacyChipProfile},
    fifo as legacy_fifo, mmu_v1, mmu_v2_pascal, MmioOp,
};
use nv_rs_core::gpu::rc_recovery::{
    KernelMigManager, MigComputeInstance, MigGiProfile, MigGpuInstance,
};
use nv_rs_core::gpu::registers::RegisterIo;
use nv_rs_core::gpu::thermal_power::{
    ClockPerfTable, FanPolicyState, NvTemp, PowerPolicyState, ThermalPolicyState,
    ThermalThrottleLevel, NV_THERM_TEMP1_SENSOR_TSENSE_BASE,
};
use nv_rs_core::mmu::ramin::Aperture;
use nv_rs_core::rmapi::channel::{
    ContextBuffer, Engine, GrObject, Instance, KernelIds, Phase, PromoteEntry, RamfcPolicy,
    RunlistOwner, CONTEXT_BUFFERS, RUNQUEUES,
};
use nv_rs_core::rmapi::status;
use nv_rs_core::uvm::replayable_faults::{
    CoalescedFault, FaultPageMapper, ReplayType, ReplayableFaultRing, ServiceSummary,
};

unsafe extern "C" {
    fn nv_rs_pci_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_read32_removed(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_removed(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_is_disconnected(pci: *mut c_void) -> bool;
    fn nv_rs_pci_read32_irq(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_write32_irq(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_pci_bar1_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_bar1_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    fn nv_rs_rmapi_userd_block_available(gpu_id: u32, block: u32, owner: u64) -> bool;
    fn nv_rs_pci_bar1_bytes(pci: *mut c_void, bytes: *mut u64) -> i32;
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_os_schedule_tick();
    fn nv_rs_live_pci_irq() -> bool;
    fn nv_rs_irq_bind(irq: *mut c_void, ops: *const IrqCallbacks, context: *mut c_void) -> i32;
    fn nv_rs_irq_arm(irq: *mut c_void) -> i32;
    fn nv_rs_irq_quiesce(irq: *mut c_void) -> i32;
    fn nv_rs_uvm_alloc_fault_ring(
        gpu_id: u32,
        dma_out: *mut u64,
        cpu_out: *mut *mut c_void,
        dev_out: *mut *mut c_void,
        entries_out: *mut u32,
    ) -> i32;
    fn nv_rs_uvm_free_fault_ring(dev_ptr: *mut c_void, cpu_ptr: *mut c_void, dma_addr: u64);
    fn nv_rs_uvm_fault_poll_start();
    fn nv_rs_uvm_fault_poll_stop();
    fn nv_rs_runtime_request_gr_reset(pci: *mut c_void) -> i32;
    fn nv_rs_runtime_request_hshub_update(
        pci: *mut c_void,
        cfg0: u32,
        cfg1: u32,
        cfg2: u32,
        cfg6: u32,
    ) -> i32;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma_out: *mut u64) -> u32;
    fn nv_rs_nvlink_link_log(
        gpu_a: u32,
        link_a: u32,
        gpu_b: u32,
        link_b: u32,
        state_a: u32,
        state_b: u32,
    );
    fn nv_rs_nvlink_hshub_log(
        gpu_id: u32,
        peer_id: u32,
        link_mask: u32,
        cfg0: u32,
        cfg1: u32,
        cfg2: u32,
    );
}

static GOLDEN_SCRATCH_INST: AtomicU64 = AtomicU64::new(0);

/// Returns the scratch instance block VRAM physical address and global CB layout
/// used to recreate golden GR state after an RC `NV_PMC_ENABLE` GR reset.
pub(crate) fn golden_reset_params() -> Option<(u64, nv_rs_core::gpu::gr_golden::GlobalCtxBuffers)> {
    let inst = GOLDEN_SCRATCH_INST.load(Ordering::Acquire);
    if inst == 0 {
        return None;
    }
    Some((
        inst,
        nv_rs_core::gpu::gr_golden::GlobalCtxBuffers {
            bundle_cb_va: GOLDEN_BUNDLE_CB_VA,
            bundle_cb_size: GOLDEN_BUNDLE_CB_SIZE,
            pagepool_va: GOLDEN_PAGEPOOL_VA,
            attrib_cb_va: GOLDEN_ATTRIB_CB_VA,
            attrib_cb_size: GOLDEN_ATTRIB_CB_SIZE,
        },
    ))
}

static mut FAULT_BATCH_SCRATCH: [CoalescedFault; 32] = [CoalescedFault::empty(); 32];
static mut SCRUB_PB_SCRATCH: [u32; nv_rs_core::gpu::gv100_ce_scrub::MAX_PUSH_DWORDS] =
    [0; nv_rs_core::gpu::gv100_ce_scrub::MAX_PUSH_DWORDS];

/// Per-GPU `(pci, irq_handle, generation)` table so multi-GPU systems never overwrite or steal
/// another GPU's cold IRQ registration across probes, reactivations, or Xid recovery re-arms.
static COLD_IRQ_PCI: [AtomicPtr<c_void>; MAX_LIVE_GPUS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MAX_LIVE_GPUS];
static COLD_IRQ_HANDLE: [AtomicPtr<c_void>; MAX_LIVE_GPUS] =
    [const { AtomicPtr::new(core::ptr::null_mut()) }; MAX_LIVE_GPUS];
static COLD_IRQ_GEN: [AtomicU64; MAX_LIVE_GPUS] = [const { AtomicU64::new(0) }; MAX_LIVE_GPUS];
static NEXT_COLD_IRQ_GEN: AtomicU64 = AtomicU64::new(1);

pub(crate) fn set_cold_irq_handle(pci: *mut c_void, handle: *mut c_void) {
    if pci.is_null() {
        return;
    }
    let next_gen = if handle.is_null() {
        0
    } else {
        NEXT_COLD_IRQ_GEN.fetch_add(1, Ordering::AcqRel)
    };
    for i in 0..MAX_LIVE_GPUS {
        if COLD_IRQ_PCI[i].load(Ordering::Acquire) == pci {
            COLD_IRQ_GEN[i].store(next_gen, Ordering::Release);
            COLD_IRQ_HANDLE[i].store(handle, Ordering::Release);
            if handle.is_null() {
                COLD_IRQ_PCI[i].store(core::ptr::null_mut(), Ordering::Release);
            }
            return;
        }
    }
    if handle.is_null() {
        return;
    }
    for i in 0..MAX_LIVE_GPUS {
        if COLD_IRQ_PCI[i]
            .compare_exchange(
                core::ptr::null_mut(),
                pci,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            COLD_IRQ_GEN[i].store(next_gen, Ordering::Release);
            COLD_IRQ_HANDLE[i].store(handle, Ordering::Release);
            return;
        }
    }
}

fn lookup_cold_irq_handle(pci: *mut c_void) -> (*mut c_void, u64) {
    if pci.is_null() {
        return (core::ptr::null_mut(), 0);
    }
    for i in 0..MAX_LIVE_GPUS {
        if COLD_IRQ_PCI[i].load(Ordering::Acquire) == pci {
            let handle = COLD_IRQ_HANDLE[i].load(Ordering::Acquire);
            let r#gen = COLD_IRQ_GEN[i].load(Ordering::Acquire);
            return (handle, r#gen);
        }
    }
    (core::ptr::null_mut(), 0)
}

/// Lockless BAR0 register accessor safe in hard-IRQ context (`nv_rs_pci_read32_irq` /
/// `nv_rs_pci_write32_irq` never acquire the sleeping `p->access` mutex).
struct IrqTopIo(*mut c_void);

impl RegisterIo for IrqTopIo {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let mut val = 0u32;
        if !self.0.is_null() {
            unsafe {
                let _ = nv_rs_pci_read32_irq(self.0, u64::from(offset), &mut val);
            }
        }
        Ok(val)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        if !self.0.is_null() {
            unsafe {
                let _ = nv_rs_pci_write32_irq(self.0, u64::from(offset), value);
            }
        }
        Ok(())
    }
}

unsafe extern "C" fn live_irq_mask(ctx: *mut c_void) -> i32 {
    unsafe {
        if ctx.is_null() {
            return -22;
        }
        let eng = &mut *ctx.cast::<LiveEngine>();
        eng.irq_armed = false;
        if !eng.pci.is_null() {
            let mut irq_io = IrqTopIo(eng.pci);
            let _ = StormGuardedServicer::mask_all(&mut irq_io);
        }
        0
    }
}

unsafe extern "C" fn live_irq_unmask(ctx: *mut c_void) -> i32 {
    unsafe {
        if ctx.is_null() {
            return -22;
        }
        let eng = &mut *ctx.cast::<LiveEngine>();
        if eng.pci.is_null()
            || eng.irq_servicer.active_mask == 0
            || eng.irq_servicer.stuck_mask != 0
        {
            return -5;
        }
        let mut irq_io = IrqTopIo(eng.pci);
        let _ = irq_io.write32(XVE_EOI, 0);
        let _ = irq_io.write32(PMC_INTR_EN_SET_0, eng.irq_servicer.active_mask);
        eng.irq_armed = true;
        0
    }
}

unsafe extern "C" fn live_irq_top(ctx: *mut c_void, _vector: u32) -> u32 {
    unsafe {
        if ctx.is_null() {
            return NONE;
        }
        let eng = &mut *ctx.cast::<LiveEngine>();
        if eng.irq_top_half() {
            WAKE_THREAD
        } else {
            NONE
        }
    }
}

unsafe extern "C" fn live_irq_thread(ctx: *mut c_void, _vector: u32) {
    unsafe {
        if ctx.is_null() {
            return;
        }
        let eng = &mut *ctx.cast::<LiveEngine>();
        eng.irq_thread_service();
    }
}

static LIVE_IRQ_OPS: IrqCallbacks = IrqCallbacks {
    mask: live_irq_mask,
    unmask: live_irq_unmask,
    top: live_irq_top,
    thread: live_irq_thread,
};

const NOTE_GOLDEN: u32 = 0x474f_0001;
const NOTE_GOLDEN_STEP: u32 = 0x474f_0002;
const NOTE_GOLDEN_MB0: u32 = 0x474f_0003;
const NOTE_GOLDEN_STAT: u32 = 0x474f_0004;
const NOTE_IRQ_SERVICED: u32 = 0x4952_0001;
const NOTE_IRQ_STORM: u32 = 0x4952_0002;
const NOTE_SCRUB_CE: u32 = 0x5343_0001;
const NOTE_BAR1_EXTEND: u32 = 0x4231_0020;

const USERMODE_DOORBELL_REG: u64 = 0x81_0090;
/// GV100 internal CE scrubber channel: CE3 (`runlist 7`) has PCE 1 in 1:1 default mode
/// and PCE 1 + PCE 8 in NVLink mode (`GV100_NVLINK_PCE2LCE`). Reserved top TSG/ChID `0xffe`.
const SCRUB_RUNLIST: u32 = 7;
const SCRUB_TSG: u16 = 0xffe;
const SCRUB_CHID: u16 = 0xffe;
const SCRUB_GPFIFO_ENTRIES: u32 = 512;
const SCRUB_GPFIFO_VA: u64 = 0x1_0000_0000;
const SCRUB_PB_VA: u64 = 0x1_0000_1000;
const SCRUB_SEM_VA: u64 = 0x1_0000_2000;

const MMU_INVALIDATE_PDB_REG: u64 = 0x10_0cb8;
const MMU_INVALIDATE_REG: u64 = 0x10_0cbc;
const MMU_INVALIDATE_UPPER_REG: u64 = 0x10_0cec;
const GOLDEN_BUNDLE_CB_VA: u64 = 0x1_0000_6000;
const GOLDEN_BUNDLE_CB_SIZE: u32 = 0x3000;
const GOLDEN_PAGEPOOL_VA: u64 = 0x1_0020_0000;
const GOLDEN_PAGEPOOL_SIZE: u64 = 0x2_0000;
const GOLDEN_CTX_VA: u64 = 0x1_0040_0000;
const GOLDEN_ATTRIB_CB_VA: u64 = 0x1_0100_0000;
const GOLDEN_ATTRIB_CB_SIZE: u32 = 0x98_2c00;

const PRAMIN_WIN_REG: u64 = 0x1700;
const PRAMIN_BASE: u64 = 0x70_0000;
const BUS_FLUSH_REG: u64 = 0x7_0000;
const TIMER_LO_REG: u64 = 0x9400;
const TIMER_HI_REG: u64 = 0x9410;
const CCSR_BASE: u64 = 0x80_0000;
const RUNLIST_BASE_REG: u64 = 0x2270;
const RUNLIST_SUBMIT_REG: u64 = 0x2274;
const SCHED_DISABLE_REG: u64 = 0x2630;
const TSG_PREEMPT_REG: u64 = 0x2634;
const RUNLIST_PREEMPT_REG: u64 = 0x2638;
const MAX_RUNLISTS: usize = 16;
const RUNLIST_BYTES: u64 = 0x2_0000;

/// Per-TSG runlist tracking entry for clean preemption/teardown without a 64-TSG cap.
#[derive(Clone, Copy)]
pub struct TsgTrack {
    pub tsg_id: u32,
    pub runlist: u8,
}

/// Per-channel tracking entry associating bound/enabled channels with the runlist they were
/// scheduled on, so `deactivate()` never unbinds a channel while its runlist is unconfirmed.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ChannelTrack {
    pub ch: u32,
    pub runlist: Option<u8>,
}

/// Confirmed global GR circular-buffer root cache entry pairing a page-directory root with the
/// shared leaf-directory VRAM address backing `BUNDLE_CB`/`PAGEPOOL`/`ATTRIBUTE_CB` (`PDE0` on
/// MMU v2, `PDE.addr_small` on Maxwell MMU v1) so rolling back one root never clears shared leaves
/// still referenced by another live root.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct MappedGlobalRoot {
    pub root: u64,
    pub shared_pde_key: u64,
}

/// Returns `true` when it is safe for `deactivate()` to unbind `ct`'s CCSR entry:
/// - If `ct.runlist` is `Some(rl)`, that runlist must already be confirmed drained in
///   `remaining_runlists`.
/// - If `ct.runlist` is `None` (bound/enabled without a recorded runlist), every pending
///   runlist must be drained (`remaining_runlists == 0`) first.
#[inline]
pub(crate) const fn channel_can_unbind(ct: ChannelTrack, remaining_runlists: u32) -> bool {
    match ct.runlist {
        Some(rl) if (rl as usize) < MAX_RUNLISTS => (remaining_runlists & (1u32 << rl)) == 0,
        _ => remaining_runlists == 0,
    }
}

/// Returns the half-open Maxwell MMU v1 PDE index range covering RM's internal VA window
/// `[0x1_0000_0000 .. 0x1_2000_0000)` (512 MiB) for the given `big_shift`:
/// - `17` (128 KiB big pages, 128 MiB/PDE): `32..36` (4 entries).
/// - `16` (64 KiB big pages, 64 MiB/PDE): `64..72` (8 entries).
#[inline]
pub(crate) const fn maxwell_v1_gpfifo_pde_range(big_shift: u8) -> Option<(u64, u64)> {
    match big_shift {
        17 => Some((32, 36)),
        16 => Some((64, 72)),
        _ => None,
    }
}

/// Lifecycle state of an engine-owned Maxwell UVM root VRAM allocation tracked in place
/// so destroy/retry paths never allocate heap memory under OOM.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MaxwellUvmRootState {
    Active,
    PendingInvalidate,
    Free,
}

/// In-place record for one engine-owned Maxwell UVM root allocation `(root, bytes)`.
#[derive(Clone, Copy)]
pub struct MaxwellUvmRoot {
    pub root: u64,
    pub bytes: u64,
    pub state: MaxwellUvmRootState,
}

/// Per-TSG copy of the golden GR MAIN context buffer in VRAM (`_nv033210rm`).
#[derive(Clone, Copy)]
pub struct TsgGrCtx {
    pub active: bool,
    pub group_id: u32,
    pub vram: u64,
}

/// Internal GV100 Copy Engine (`0xC3B5`) channel state for physical-VRAM zero-scrubbing
/// (`NV01_MEMORY_LOCAL_USER` `0x40`) and fast golden GR context cloning.
/// Outcome of an internal GV100 CE scrub/copy request.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ScrubCeOutcome {
    /// CE operation completed cleanly.
    Done,
    /// CE scrubber is unavailable (never initialized or cleanly retired); no CE work is in flight,
    /// so PRAMIN fallback is safe where permitted.
    Unavailable,
    /// A timed-out CE operation could not be retired (`TSG_PREEMPT`/runlist `PENDING` or channel
    /// busy/loaded remained set). CE work may still write to VRAM; callers must fail closed and
    /// must not fall back to PRAMIN or publish/reuse the range until retirement succeeds.
    RetirePending,
}

#[derive(Clone, Copy)]
pub struct ScrubCeState {
    pub active: bool,
    pub retire_pending: bool,
    pub inst_vram: u64,
    pub userd_vram: u64,
    pub gpfifo_vram: u64,
    pub pb_vram: u64,
    pub sem_vram: u64,
    pub gp_put: u32,
    pub seq: u32,
}

impl ScrubCeState {
    pub const fn empty() -> Self {
        Self {
            active: false,
            retire_pending: false,
            inst_vram: 0,
            userd_vram: 0,
            gpfifo_vram: 0,
            pb_vram: 0,
            sem_vram: 0,
            gp_put: 0,
            seq: 0,
        }
    }
}

/// One GV100 hardware P2P peer slot (`peer_id` in `0..8`, NVLink HSHUB or PCIe Mailbox).
#[derive(Clone, Copy)]
pub struct P2pPeerSlot {
    pub remote_gpu_id: u32,
    pub remote_peer_id: u8,
    pub refcount: u32,
    pub is_nvlink: bool,
}

impl P2pPeerSlot {
    pub const fn empty() -> Self {
        Self {
            remote_gpu_id: 0,
            remote_peer_id: 0,
            refcount: 0,
            is_nvlink: false,
        }
    }
}

/// Active hardware architecture HAL mode for one `LiveEngine` instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineArchMode {
    Maxwell(ChipId),
    Pascal(ChipId),
    VoltaGv100,
    #[allow(dead_code)]
    GspRm(ArchFamily),
}

impl EngineArchMode {
    pub const fn is_legacy_8b_runlist(self) -> bool {
        matches!(self, Self::Maxwell(_) | Self::Pascal(_))
    }

    pub const fn is_maxwell(self) -> bool {
        matches!(self, Self::Maxwell(_))
    }

    pub const fn is_pascal(self) -> bool {
        matches!(self, Self::Pascal(_))
    }
}

/// Computes `(vram_cursor, vram_floor, video_last)` from the GPU's real hardware usable VRAM
/// (`placement::Placement::usable`, read from `0x100ce0`):
/// - Top 48 MiB (`0x0300_0000`) holds first-open reserved/placement/WPR/PMU surfaces + NVENC ucode.
/// - `[usable - 512 MiB .. usable - 48 MiB)` is the downward `LiveEngine` allocator window.
/// - `[0 .. usable - 512 MiB)` is the RM user video heap.
///
/// On 32 GiB V100 (`0x8_0000_0000`) this yields `(0x7_fd00_0000, 0x7_e000_0000, 0x7_dfff_ffff)`.
/// On 16 GiB V100 (`0x4_0000_0000`) this yields `(0x3_fd00_0000, 0x3_e000_0000, 0x3_dfff_ffff)`.
pub(crate) const fn gv100_vram_window(vram_usable: u64) -> (u64, u64, u64) {
    nv_rs_core::mmu::vram::gv100_vram_window(vram_usable)
}

#[derive(Clone, Copy)]
struct PascalUserdBar1 {
    data: u64,
    bytes: u64,
    previous_block: u32,
    previous_userd: u32,
    programmed_block: u32,
    programmed_userd: u32,
    ready: bool,
}

/// Result of a hardware UVM page-table mapping operation, distinguishing a confirmed
/// rollback from an unconfirmed cleanup so callers never treat an unconfirmed teardown
/// as a clean no-op.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UvmMapOutcome {
    Ok,
    FailedRolledBack,
    FailedUnconfirmedRollback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SetPageDirOutcome {
    Ok,
    Unsupported,
    FailedRolledBack,
    FailedUnconfirmed,
}

/// Live hardware state of one initialized GPU behind the RM API node.
pub struct LiveEngine {
    pub active: bool,
    pub gpu_id: u32,
    pub pci: *mut c_void,
    /// Opaque owning PCI binding token (`struct nv_rs_pci *` as `usize`) preserved while
    /// inactive teardown/quarantine state remains pending so detached cleanup matches only
    /// its own binding.
    pub owner_pci_token: usize,
    /// Temporary flag enabled only during serialized post-unbind teardown retry so MMIO
    /// routes through `nv_rs_pci_{read,write}32_removed` without loosening normal removed checks.
    removed_teardown_io: bool,
    pub arch_mode: EngineArchMode,
    pub bar1_identity_base: u64,
    pascal_userd_bar1: Option<PascalUserdBar1>,
    pub num_channels: u32,
    /// Top-down internal VRAM allocator (instance blocks, dummy page, runlists).
    pub vram_cursor: u64,
    pub vram_floor: u64,
    pub dummy_page: u64,
    /// Lazily-allocated GV100 MMU v2 root page directory (`PDE3`) for the RM-managed
    /// default VA space (used by `libnvcuvid.so.1` / `libnvidia-encode.so.1` channels).
    pub rm_default_pdb: u64,
    /// True if the most recent failed default-space map could not confirm rollback of written PTEs.
    pub last_map_unconfirmed: bool,
    /// True if the most recent failed default-space map wrote at least one PTE before failing
    /// (even when prefix rollback succeeded and cleared/sparsified those PTEs).
    pub last_map_touched_ptes: bool,
    /// Two alternating runlist VRAM buffers per runlist `[runlist][buf_idx]`.
    pub runlist_bufs: [[u64; 2]; MAX_RUNLISTS],
    pub runlist_flip: [u8; MAX_RUNLISTS],
    pub runlist_pending: [[bool; 2]; MAX_RUNLISTS],
    pub runlist_active: u32,
    pub runlist_write_pos: u32,
    pub runlist_entries: u32,
    /// Active PRAMIN window saved value during `instance_begin`..`instance_end`.
    pub saved_pramin: u32,
    pub pramin_depth: u32,
    /// FECS-queried context buffer sizes (MAIN, PATCH, PM, etc.).
    pub gr_ctx_sizes: [ContextBuffer; CONTEXT_BUFFERS],
    pub gr_ctx_count: usize,
    /// Backing VRAM physical address of the immutable FECS-saved golden GR context image.
    pub gr_ctx_vram: u64,
    /// Per-TSG copies of the golden GR MAIN context buffer so concurrent processes/contexts
    /// never clobber each other's PGRAPH context state.
    pub tsg_gr_ctxs: KernelVec<TsgGrCtx>,
    /// Backing VRAM physical addresses of the global GR circular buffers
    /// (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`) mapped into every GR channel VA space.
    pub bundle_cb_phys: u64,
    pub pagepool_phys: u64,
    pub attrib_cb_phys: u64,
    pub attrib_cb_size: u32,
    /// VRAM page-directory roots confirmed to already hold global GR circular-buffer mappings,
    /// paired with their shared leaf directory so rolling back one root never clears leaves
    /// still referenced by another live root.
    pub mapped_global_roots: KernelVec<MappedGlobalRoot>,
    /// In-place tracking table for engine-owned Maxwell UVM root VRAM allocations, pre-reserved
    /// at VA-space creation so destroy/retry transitions never allocate under OOM.
    pub maxwell_uvm_roots: KernelVec<MaxwellUvmRoot>,
    /// Set when deactivation confirmed hardware quiescence but failed to grow `quiesced_gpus`
    /// under OOM, keeping `gpu_id` discoverable so a later stop retries recording confirmation.
    pub quiesce_record_pending: bool,
    /// Set when `deactivate()` could not confirm full channel/runlist/PGRAPH quiescence on a
    /// physically present GPU; keeps the engine slot bound to `gpu_id` and blocks reactivation
    /// and non-disconnect PCI quiesce confirmation so enabled channels cannot DMA into released
    /// backing if Bus Master is re-enabled.
    pub teardown_incomplete: bool,
    /// Set when `activate()` submitted golden-context FECS/PGRAPH work that did not confirm
    /// unload/idle before returning inactive, so `deactivate()` drains GR instead of treating
    /// the inactive slot as having no pending hardware work.
    pub golden_work_pending: bool,
    /// Scratch instance block VRAM address used during golden-context creation when
    /// `golden_work_pending` is set.
    pub golden_scratch_inst: u64,
    /// GPU ID whose GM107 golden-context abort failed to confirm PGRAPH reset via readback;
    /// binds this engine slot to that GPU and blocks re-boot/reuse until reset confirmation
    /// succeeds on that same GPU before Falcon boot.
    pub gm107_quarantined_gpu: Option<u32>,
    /// Tracking state for clean preemption/unbind on `deactivate()` (unbounded TSG/ChIDs).
    pub used_runlists: u32,
    pub tracked_tsgs: KernelVec<TsgTrack>,
    pub tracked_channels: KernelVec<ChannelTrack>,
    /// Storm-guarded PGRAPH-only (`0x1000`) IRQ servicer (armed only when `live_pci_irq=1`).
    pub irq_servicer: StormGuardedServicer,
    pub irq_armed: bool,
    pub irq_handle: *mut c_void,
    pub bound_irq_handle: *mut c_void,
    pub bound_irq_gen: u64,
    /// Internal GV100 Copy Engine (`0xC3B5`) VRAM scrubber & golden-ctx copier channel.
    pub scrub_ce: ScrubCeState,
    /// Packed key of the last GV100 `NV_CE_PCE2LCE_CONFIG(0..8)` map programmed after NVLink training.
    pub ce_pce2lce_key: u64,
    /// BAR1 PDE1 VRAM address & extended directory range `[4..bar1_ext_dir_end)` for cleanup.
    pub bar1_ext_pde1: u64,
    pub bar1_ext_dir_end: u32,
    /// VRAM bytes the extended BAR1 identity window maps from 0 (0: only bar1_bringup's window).
    pub bar1_ext_bytes: u64,
    /// GV100 hardware replayable MMU fault buffer ring (`0x100e38..0x100e48`).
    pub fault_ring: ReplayableFaultRing,
    pub fault_ring_phys: u64,
    pub fault_ring_cpu: *mut c_void,
    pub fault_ring_dev: *mut c_void,
    pub fault_ring_entries: u32,
    /// Persistent kernel UVM CE channel entries per runlist so RM user runlist
    /// rebuilds (`runlist_begin`) preserve stock `nvidia-uvm.ko`'s paging channels.
    pub uvm_rl_entries: [KernelVec<(u16, u16, u64, u64)>; MAX_RUNLISTS],
    /// GV100 hardware PCIe P2P Mailbox / NVLink HSHUB peer table (`0..8`).
    pub p2p_peers: [P2pPeerSlot; 8],
    /// GV100 NVLink 2.0 MINION ready flag, one-time PHY/PLL init flag, and per-link peer topology.
    pub nvlink_ready: bool,
    pub nvlink_phy_init_done: bool,
    pub nvlink_links: [nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo; 6],
    /// MIG / SMC partition manager (`KMIGMGR`: disabled on GV100/Maxwell/Pascal, enabled on Ampere+).
    pub mig_mgr: KernelMigManager,
    /// Dynamic PMU clock/P-state, power, thermal, and fan control loop state.
    pub clock_perf: ClockPerfTable,
    pub power_policy: PowerPolicyState,
    pub thermal_policy: ThermalPolicyState,
    pub fan_policy: FanPolicyState,
    pub last_pmu_rpc: [u8; 16],
    pub last_throttle: ThermalThrottleLevel,
}

impl LiveEngine {
    pub const fn new() -> Self {
        Self {
            active: false,
            gpu_id: 0,
            pci: core::ptr::null_mut(),
            owner_pci_token: 0,
            removed_teardown_io: false,
            arch_mode: EngineArchMode::VoltaGv100,
            bar1_identity_base: 0,
            pascal_userd_bar1: None,
            num_channels: 0x1000,
            vram_cursor: 0x7_fd00_0000,
            vram_floor: 0x7_e000_0000,
            dummy_page: 0,
            rm_default_pdb: 0,
            last_map_unconfirmed: false,
            last_map_touched_ptes: false,
            runlist_bufs: [[0; 2]; MAX_RUNLISTS],
            runlist_flip: [0; MAX_RUNLISTS],
            runlist_pending: [[false; 2]; MAX_RUNLISTS],
            runlist_active: 0,
            runlist_write_pos: 0,
            runlist_entries: 0,
            saved_pramin: 0,
            pramin_depth: 0,
            gr_ctx_sizes: [ContextBuffer {
                size: 0,
                alignment: 0,
            }; CONTEXT_BUFFERS],
            gr_ctx_count: 0,
            gr_ctx_vram: 0,
            tsg_gr_ctxs: KernelVec::new(),
            bundle_cb_phys: 0,
            pagepool_phys: 0,
            attrib_cb_phys: 0,
            attrib_cb_size: GOLDEN_ATTRIB_CB_SIZE,
            mapped_global_roots: KernelVec::new(),
            maxwell_uvm_roots: KernelVec::new(),
            quiesce_record_pending: false,
            teardown_incomplete: false,
            golden_work_pending: false,
            golden_scratch_inst: 0,
            gm107_quarantined_gpu: None,
            used_runlists: 0,
            tracked_tsgs: KernelVec::new(),
            tracked_channels: KernelVec::new(),
            irq_servicer: StormGuardedServicer::new(PMC_BIT_PGRAPH),
            irq_armed: false,
            irq_handle: core::ptr::null_mut(),
            bound_irq_handle: core::ptr::null_mut(),
            bound_irq_gen: 0,
            scrub_ce: ScrubCeState::empty(),
            ce_pce2lce_key: u64::MAX,
            bar1_ext_pde1: 0,
            bar1_ext_dir_end: 0,
            bar1_ext_bytes: 0,
            fault_ring: ReplayableFaultRing::new(),
            fault_ring_phys: 0,
            fault_ring_cpu: core::ptr::null_mut(),
            fault_ring_dev: core::ptr::null_mut(),
            fault_ring_entries: 0,
            uvm_rl_entries: [const { KernelVec::new() }; MAX_RUNLISTS],
            p2p_peers: [P2pPeerSlot::empty(); 8],
            nvlink_ready: false,
            nvlink_phy_init_done: false,
            nvlink_links: [nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo {
                active: false,
                remote_gpu_id: 0,
                remote_link: 0,
            }; 6],
            mig_mgr: KernelMigManager::gv100_disabled(),
            clock_perf: ClockPerfTable::gv100_default(),
            power_policy: PowerPolicyState::gv100_default(),
            thermal_policy: ThermalPolicyState::gv100_default(),
            fan_policy: FanPolicyState::passive_board(),
            last_pmu_rpc: [0; 16],
            last_throttle: ThermalThrottleLevel::Nominal,
        }
    }

    fn record_channel(&mut self, channel: u32) {
        if !self.tracked_channels.iter().any(|c| c.ch == channel) {
            let _ = self.tracked_channels.push(ChannelTrack {
                ch: channel,
                runlist: None,
            });
        }
    }

    fn record_channel_runlist(&mut self, channel: u32, runlist: u8) {
        for slot in self.tracked_channels.iter_mut() {
            if slot.ch == channel {
                slot.runlist = Some(runlist);
                return;
            }
        }
        let _ = self.tracked_channels.push(ChannelTrack {
            ch: channel,
            runlist: Some(runlist),
        });
    }

    /// Returns `true` if this engine slot has any unquiesced hardware state (runlists,
    /// TSGs, channels, golden-context GR work, RM default PDB, or a prior incomplete teardown).
    pub(crate) fn has_pending_hw_work(&self) -> bool {
        self.used_runlists != 0
            || !self.tracked_tsgs.is_empty()
            || !self.tracked_channels.is_empty()
            || self.golden_work_pending
            || self.rm_default_pdb != 0
            || self.teardown_incomplete
    }

    fn record_tsg(&mut self, tsg_id: u32, runlist: u8) {
        for slot in self.tracked_tsgs.iter_mut() {
            if slot.tsg_id == tsg_id {
                slot.runlist = runlist;
                return;
            }
        }
        let _ = self.tracked_tsgs.push(TsgTrack { tsg_id, runlist });
    }

    fn tsg_runlist_of(&self, tsg_id: u32) -> Option<u8> {
        self.tracked_tsgs
            .iter()
            .find(|t| t.tsg_id == tsg_id)
            .map(|t| t.runlist)
    }

    pub fn clear_and_free(&mut self) {
        self.tsg_gr_ctxs.clear_and_free();
        self.tracked_tsgs.clear_and_free();
        self.tracked_channels.clear_and_free();
        self.mapped_global_roots.clear_and_free();
        self.maxwell_uvm_roots.clear_and_free();
        self.used_runlists = 0;
        self.golden_work_pending = false;
        self.golden_scratch_inst = 0;
        self.rm_default_pdb = 0;
        for rl in self.uvm_rl_entries.iter_mut() {
            rl.clear_and_free();
        }
    }

    /// Allocates a coherent 16 KiB sysmem ring and enables GV100 replayable MMU fault
    /// buffer queue 1 (`0x100e38..0x100e48`).
    #[inline(never)]
    pub fn enable_replayable_fault_buffer(&mut self) {
        if !self.active || self.pci.is_null() || self.fault_ring.enabled {
            return;
        }
        let mut phys = 0u64;
        let mut cpu: *mut c_void = core::ptr::null_mut();
        let mut dev: *mut c_void = core::ptr::null_mut();
        let mut entries = 0u32;
        if unsafe {
            nv_rs_uvm_alloc_fault_ring(self.gpu_id, &mut phys, &mut cpu, &mut dev, &mut entries)
        } != 0
        {
            return;
        }
        let mut ring = self.fault_ring;
        if ring.enable(self, phys, entries, false).is_ok() {
            self.fault_ring = ring;
            self.fault_ring_phys = phys;
            self.fault_ring_cpu = cpu;
            self.fault_ring_dev = dev;
            self.fault_ring_entries = entries;
            unsafe { nv_rs_uvm_fault_poll_start() };
        } else {
            unsafe { nv_rs_uvm_free_fault_ring(dev, cpu, phys) };
        }
    }

    /// Returns `true` when this engine currently owns an active replayable fault ring or
    /// allocated fault-ring backing that must be torn down on deactivation.
    pub fn has_fault_ring_resources(&self) -> bool {
        self.fault_ring.enabled || !self.fault_ring_cpu.is_null() || !self.fault_ring_dev.is_null()
    }

    /// Disables replayable MMU fault buffer queue 1 and frees this engine's ring backing
    /// memory. Callers at the `LiveEnginePool` level stop the shared fault-poll worker only
    /// once no surviving active engine still requires replayable fault polling.
    #[inline(never)]
    pub fn disable_replayable_fault_buffer(&mut self) {
        if self.arch_mode.is_pascal() && !self.pci.is_null() {
            if let Ok(op) =
                mmu_v2_pascal::fault_intr_mmio(mmu_v2_pascal::PASCAL_FAULT_QUEUE_REPLAYABLE, false)
            {
                self.exec_legacy_mmio(op);
            }
            self.fault_ring.enabled = false;
        } else if self.fault_ring.enabled && !self.pci.is_null() {
            let mut ring = self.fault_ring;
            let _ = ring.disable(self);
            self.fault_ring = ring;
        } else {
            self.fault_ring.enabled = false;
        }
        if !self.fault_ring_cpu.is_null() || !self.fault_ring_dev.is_null() {
            let dev = self.fault_ring_dev;
            let cpu = self.fault_ring_cpu;
            let phys = self.fault_ring_phys;
            self.fault_ring_dev = core::ptr::null_mut();
            self.fault_ring_cpu = core::ptr::null_mut();
            self.fault_ring_phys = 0;
            self.fault_ring_entries = 0;
            unsafe { nv_rs_uvm_free_fault_ring(dev, cpu, phys) };
        }
    }

    /// Services pending GV100 replayable MMU faults from the hardware ring.
    /// Caller must serialize with `nv_rs_uvm_lock`.
    #[inline(never)]
    pub fn service_replayable_faults(
        &mut self,
        mapper: &mut impl FaultPageMapper,
    ) -> Option<ServiceSummary> {
        if !self.active
            || self.pci.is_null()
            || !self.fault_ring.enabled
            || self.fault_ring_cpu.is_null()
            || self.fault_ring_entries == 0
        {
            return None;
        }
        let entries = unsafe {
            core::slice::from_raw_parts_mut(
                self.fault_ring_cpu.cast::<[u32; 8]>(),
                self.fault_ring_entries as usize,
            )
        };
        let mut ring = self.fault_ring;
        let pending = matches!(ring.has_pending_faults(self, entries), Ok(true));
        if !pending {
            self.fault_ring = ring;
            return None;
        }
        let scratch = unsafe { &mut *core::ptr::addr_of_mut!(FAULT_BATCH_SCRATCH) };
        mapper.set_faulting_gpu(self.gpu_id);
        let res = ring.service_batch(self, entries, scratch, mapper).ok();
        self.fault_ring = ring;
        res
    }

    /// Arms storm-guarded PGRAPH-only (`0x1000`) PCI interrupts when `live_pci_irq=1`.
    #[inline(never)]
    pub fn arm_pgraph_irq(&mut self) {
        // with nvdriver's own interrupt service off, the GV100's engine non-stall interrupts still become RM events
        // (ga10x_events.rs) on the GPU's cold IRQ owner
        #[cfg(not(nv_rs_edu_guest))]
        if self.active
            && !self.pci.is_null()
            && !unsafe { nv_rs_live_pci_irq() }
            && self.irq_handle.is_null()
            && matches!(self.arch_mode, EngineArchMode::VoltaGv100)
        {
            let (raw, r#gen) = lookup_cold_irq_handle(self.pci);
            if !raw.is_null()
                && r#gen != 0
                && unsafe { crate::ga10x_events::gv100_alone(raw, self.pci, self.gpu_id) } == 0
            {
                self.irq_handle = raw;
            }
            return;
        }
        if !self.active || self.pci.is_null() || !unsafe { nv_rs_live_pci_irq() } {
            return;
        }
        self.disarm_pgraph_irq();
        let mut servicer = StormGuardedServicer::new(PMC_BIT_PGRAPH);
        let _ = StormGuardedServicer::mask_all(self);
        let _ = servicer.thread_service(self);
        self.irq_servicer = servicer;
        if self.irq_servicer.active_mask != 0 && self.irq_servicer.stuck_mask == 0 {
            let (raw, r#gen) = lookup_cold_irq_handle(self.pci);
            if !raw.is_null() && r#gen != 0 {
                let err = if self.bound_irq_handle == raw && self.bound_irq_gen == r#gen {
                    0
                } else if matches!(self.arch_mode, EngineArchMode::VoltaGv100)
                    && cfg!(not(nv_rs_edu_guest))
                {
                    // on a GV100 the GA10x event code's callbacks wrap these and add RM events from the engines'
                    // non-stall interrupts (ga10x_events.rs)
                    #[cfg(not(nv_rs_edu_guest))]
                    {
                        unsafe {
                            crate::ga10x_events::gv100_chain(
                                raw,
                                self.pci,
                                self.gpu_id,
                                &LIVE_IRQ_OPS,
                                (self as *mut Self).cast(),
                            )
                        }
                    }
                    #[cfg(nv_rs_edu_guest)]
                    {
                        unsafe { nv_rs_irq_bind(raw, &LIVE_IRQ_OPS, (self as *mut Self).cast()) }
                    }
                } else {
                    unsafe { nv_rs_irq_bind(raw, &LIVE_IRQ_OPS, (self as *mut Self).cast()) }
                };
                if err == 0 {
                    self.bound_irq_handle = raw;
                    self.bound_irq_gen = r#gen;
                    self.irq_handle = raw;
                    let arm_err = unsafe { nv_rs_irq_arm(raw) };
                    if arm_err != 0 {
                        unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, arm_err as u32) };
                        self.disarm_pgraph_irq();
                    }
                } else {
                    unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, err as u32) };
                }
            }
        } else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, self.irq_servicer.stuck_mask) };
        }
    }

    /// Disarms all PMC interrupts and quiesces the bound Linux IRQ handle before teardown.
    #[inline(never)]
    pub fn disarm_pgraph_irq(&mut self) {
        if !self.irq_handle.is_null() {
            let handle = self.irq_handle;
            self.irq_handle = core::ptr::null_mut();
            unsafe {
                let _ = nv_rs_irq_quiesce(handle);
            }
        }
        if self.irq_armed && !self.pci.is_null() {
            let _ = StormGuardedServicer::mask_all(self);
        }
        self.irq_armed = false;
    }

    /// Hardirq top-half entry for `StormGuardedServicer` (masks `0x1000` in `0x180`).
    /// Uses `IrqTopIo` (`nv_rs_pci_*_irq`) so hard-IRQ context never acquires `p->access`.
    #[inline(never)]
    pub fn irq_top_half(&mut self) -> bool {
        if !self.irq_armed || self.pci.is_null() {
            return false;
        }
        let mut irq_io = IrqTopIo(self.pci);
        let servicer = self.irq_servicer;
        matches!(servicer.top_half(&mut irq_io), Ok(true))
    }

    /// Threaded bottom-half entry for `StormGuardedServicer` with storm-breaker telemetry.
    #[inline(never)]
    pub fn irq_thread_service(&mut self) {
        if !self.irq_armed || self.pci.is_null() {
            return;
        }
        let mut servicer = self.irq_servicer;
        if let Ok(outcome) = servicer.thread_service(self) {
            self.irq_servicer = servicer;
            if outcome.pgraph_serviced != 0 || outcome.sw_methods_serviced != 0 {
                unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_SERVICED, outcome.pgraph_serviced) };
            }
            if outcome.stuck_mask != 0 {
                unsafe { nv_rs_bringup_note(self.pci, NOTE_IRQ_STORM, outcome.stuck_mask) };
                if self.irq_servicer.active_mask == 0 {
                    self.irq_armed = false;
                }
            }
        }
    }

    fn rd32(&self, offset: u64) -> u32 {
        let mut val = 0u32;
        if !self.pci.is_null() {
            unsafe {
                let _ = if self.removed_teardown_io {
                    nv_rs_pci_read32_removed(self.pci, offset, &mut val)
                } else {
                    nv_rs_pci_read32(self.pci, offset, &mut val)
                };
            }
        }
        val
    }

    fn wr32(&self, offset: u64, val: u32) {
        if !self.pci.is_null() {
            unsafe {
                let _ = if self.removed_teardown_io {
                    nv_rs_pci_write32_removed(self.pci, offset, val)
                } else {
                    nv_rs_pci_write32(self.pci, offset, val)
                };
            }
        }
    }

    fn pci_read32_checked(&self, offset: u64) -> Result<u32, NvStatus> {
        if self.pci.is_null() {
            return Err(status::INVALID_STATE);
        }
        let mut val = 0u32;
        let rc = unsafe {
            if self.removed_teardown_io {
                nv_rs_pci_read32_removed(self.pci, offset, &mut val)
            } else {
                nv_rs_pci_read32(self.pci, offset, &mut val)
            }
        };
        if rc != 0 {
            return Err(status::INVALID_STATE);
        }
        Ok(val)
    }

    fn pci_write32_checked(&self, offset: u64, val: u32) -> Result<(), NvStatus> {
        if self.pci.is_null() {
            return Err(status::INVALID_STATE);
        }
        let rc = unsafe {
            if self.removed_teardown_io {
                nv_rs_pci_write32_removed(self.pci, offset, val)
            } else {
                nv_rs_pci_write32(self.pci, offset, val)
            }
        };
        if rc != 0 {
            return Err(status::INVALID_STATE);
        }
        Ok(())
    }

    fn pramin_read64_checked(&self, phys: u64) -> Result<u64, NvStatus> {
        let saved = self.pci_read32_checked(PRAMIN_WIN_REG)?;
        if saved == u32::MAX {
            return Err(status::INVALID_STATE);
        }
        let win_lo = (phys >> 16) as u32;
        let win_hi = ((phys + 4) >> 16) as u32;
        let res = (|| {
            self.pci_write32_checked(PRAMIN_WIN_REG, win_lo)?;
            let lo = self.pci_read32_checked(PRAMIN_BASE + (phys & 0xffff))?;
            if win_hi != win_lo {
                self.pci_write32_checked(PRAMIN_WIN_REG, win_hi)?;
            }
            let hi = self.pci_read32_checked(PRAMIN_BASE + ((phys + 4) & 0xffff))?;
            Ok(u64::from(lo) | (u64::from(hi) << 32))
        })();
        let restore = self.pci_write32_checked(PRAMIN_WIN_REG, saved);
        let val = res?;
        restore?;
        Ok(val)
    }

    fn pramin_write64_checked(&self, phys: u64, val: u64) -> Result<(), (NvStatus, bool)> {
        let saved = self
            .pci_read32_checked(PRAMIN_WIN_REG)
            .map_err(|st| (st, false))?;
        if saved == u32::MAX {
            return Err((status::INVALID_STATE, false));
        }
        let win_lo = (phys >> 16) as u32;
        let win_hi = ((phys + 4) >> 16) as u32;
        let mut may_have_stored = false;
        let res = (|| {
            self.pci_write32_checked(PRAMIN_WIN_REG, win_lo)?;
            may_have_stored = true;
            self.pci_write32_checked(PRAMIN_BASE + (phys & 0xffff), val as u32)?;
            if win_hi != win_lo {
                self.pci_write32_checked(PRAMIN_WIN_REG, win_hi)?;
            }
            self.pci_write32_checked(PRAMIN_BASE + ((phys + 4) & 0xffff), (val >> 32) as u32)
        })();
        let restore = self.pci_write32_checked(PRAMIN_WIN_REG, saved);
        if let Err(st) = res {
            return Err((st, may_have_stored));
        }
        restore.map_err(|st| (st, true))
    }

    fn pramin_zero_checked(&self, phys: u64, bytes: u64) -> Result<(), NvStatus> {
        let saved = self.pci_read32_checked(PRAMIN_WIN_REG)?;
        if saved == u32::MAX {
            return Err(status::INVALID_STATE);
        }
        let res = (|| {
            let mut off = 0u64;
            let mut cur_win = u32::MAX;
            while off < bytes {
                let addr = phys + off;
                let win = (addr >> 16) as u32;
                if win != cur_win {
                    self.pci_write32_checked(PRAMIN_WIN_REG, win)?;
                    cur_win = win;
                }
                self.pci_write32_checked(PRAMIN_BASE + (addr & 0xffff), 0)?;
                off += 4;
            }
            Ok(())
        })();
        let restore = self.pci_write32_checked(PRAMIN_WIN_REG, saved);
        res?;
        restore
    }

    fn alloc_vram(&mut self, bytes: u64, align: u64) -> Option<u64> {
        let align = align.max(0x1000);
        let next = self.vram_cursor.checked_sub(bytes)? & !(align - 1);
        if next < self.vram_floor {
            return None;
        }
        self.vram_cursor = next;
        Some(next)
    }

    fn pramin_write32(&self, phys: u64, val: u32) {
        let saved = self.rd32(PRAMIN_WIN_REG);
        self.wr32(PRAMIN_WIN_REG, (phys >> 16) as u32);
        self.wr32(PRAMIN_BASE + (phys & 0xffff), val);
        self.wr32(PRAMIN_WIN_REG, saved);
    }

    fn pramin_read32(&self, phys: u64) -> u32 {
        let saved = self.rd32(PRAMIN_WIN_REG);
        self.wr32(PRAMIN_WIN_REG, (phys >> 16) as u32);
        let val = self.rd32(PRAMIN_BASE + (phys & 0xffff));
        self.wr32(PRAMIN_WIN_REG, saved);
        val
    }

    fn pramin_zero(&self, phys: u64, bytes: u64) {
        let saved = self.rd32(PRAMIN_WIN_REG);
        let mut off = 0u64;
        let mut cur_win = u32::MAX;
        while off < bytes {
            let addr = phys + off;
            let win = (addr >> 16) as u32;
            if win != cur_win {
                self.wr32(PRAMIN_WIN_REG, win);
                cur_win = win;
            }
            self.wr32(PRAMIN_BASE + (addr & 0xffff), 0);
            off += 4;
        }
        self.wr32(PRAMIN_WIN_REG, saved);
    }

    fn pramin_write64(&self, phys: u64, val: u64) {
        self.pramin_write32(phys, val as u32);
        self.pramin_write32(phys + 4, (val >> 32) as u32);
    }

    fn pramin_write32_checked(&self, phys: u64, val: u32) -> bool {
        let Some(saved) = self.read_pascal_register(PRAMIN_WIN_REG as u32) else {
            return false;
        };
        let ok = self
            .write_pascal_register(PRAMIN_WIN_REG, (phys >> 16) as u32)
            .is_ok()
            && self
                .write_pascal_register(PRAMIN_BASE + (phys & 0xffff), val)
                .is_ok();
        let restore_ok = self.write_pascal_register(PRAMIN_WIN_REG, saved).is_ok();
        ok && restore_ok
    }

    fn pramin_write64_ok(&self, phys: u64, val: u64) -> bool {
        self.pramin_write32_checked(phys, val as u32)
            && self.pramin_write32_checked(phys + 4, (val >> 32) as u32)
    }

    fn pramin_zero_ok(&self, phys: u64, bytes: u64) -> bool {
        let Some(saved) = self.read_pascal_register(PRAMIN_WIN_REG as u32) else {
            return false;
        };
        let mut off = 0u64;
        let mut cur_win = u32::MAX;
        let mut ok = true;
        while off < bytes {
            let addr = phys + off;
            let win = (addr >> 16) as u32;
            if win != cur_win {
                if self.write_pascal_register(PRAMIN_WIN_REG, win).is_err() {
                    ok = false;
                    break;
                }
                cur_win = win;
            }
            if self
                .write_pascal_register(PRAMIN_BASE + (addr & 0xffff), 0)
                .is_err()
            {
                ok = false;
                break;
            }
            off += 4;
        }
        let restore_ok = self.write_pascal_register(PRAMIN_WIN_REG, saved).is_ok();
        ok && restore_ok
    }

    fn poll_legacy_mmio_checked(&self, reg: u32, mask: u32, expect: u32) -> bool {
        for _ in 0..10_000 {
            let Some(v) = self.read_pascal_register(reg) else {
                return false;
            };
            if (v & mask) == expect {
                return true;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        false
    }

    /// Copies `bytes` (4-byte aligned) of VRAM from `src` to `dst` via the BAR0 PRAMIN
    /// window in 256-byte chunks to minimize window switches while keeping stack tiny.
    #[inline(never)]
    fn pramin_copy_ok(&self, dst: u64, src: u64, bytes: u64) -> bool {
        let Some(saved) = self.read_pascal_register(PRAMIN_WIN_REG as u32) else {
            return false;
        };
        let mut buf = [core::mem::MaybeUninit::<u32>::uninit(); 64];
        let mut off = 0u64;
        let mut ok = true;
        while off < bytes && ok {
            let chunk = ((bytes - off) / 4).min(64) as usize;
            let mut cur_win = u32::MAX;
            for (i, slot) in buf.iter_mut().take(chunk).enumerate() {
                let addr = src + off + (i as u64) * 4;
                let win = (addr >> 16) as u32;
                if win != cur_win {
                    if self.write_pascal_register(PRAMIN_WIN_REG, win).is_err() {
                        ok = false;
                        break;
                    }
                    cur_win = win;
                }
                let Some(val) = self.read_pci_checked(PRAMIN_BASE + (addr & 0xffff)) else {
                    ok = false;
                    break;
                };
                slot.write(val);
            }
            if !ok {
                break;
            }
            cur_win = u32::MAX;
            for (i, slot) in buf.iter().take(chunk).enumerate() {
                let addr = dst + off + (i as u64) * 4;
                let win = (addr >> 16) as u32;
                if win != cur_win {
                    if self.write_pascal_register(PRAMIN_WIN_REG, win).is_err() {
                        ok = false;
                        break;
                    }
                    cur_win = win;
                }
                if self
                    .write_pascal_register(PRAMIN_BASE + (addr & 0xffff), unsafe {
                        slot.assume_init()
                    })
                    .is_err()
                {
                    ok = false;
                    break;
                }
            }
            off += (chunk as u64) * 4;
        }
        let restore_ok = self.write_pascal_register(PRAMIN_WIN_REG, saved).is_ok();
        ok && restore_ok
    }

    /// Maps a contiguous VRAM range `[phys_base, phys_base + bytes)` at `va_base`
    /// (must lie within the single 512 MiB PDE0 window starting at `0x1_0000_0000`)
    /// using 4 KiB V2 PTEs.
    fn map_v2_range_in_pde0(
        &mut self,
        pde0: u64,
        va_base: u64,
        phys_base: u64,
        bytes: u64,
    ) -> Option<()> {
        let total_pages = bytes.div_ceil(0x1000);
        let mut mapped = 0u64;
        while mapped < total_pages {
            let va = va_base + mapped * 0x1000;
            let slot = (va >> 21) & 0xff;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(total_pages - mapped);
            // Reuse existing PTE4K table for this PDE0 slot if already allocated.
            let pde0_entry_addr = pde0 + slot * 16 + 8;
            let existing = u64::from(self.pramin_read32(pde0_entry_addr))
                | (u64::from(self.pramin_read32(pde0_entry_addr + 4)) << 32);
            let pte4k = if (existing & 0x3) == 2 {
                (existing >> 8) << 12
            } else {
                let page = self.alloc_vram(0x1000, 0x1000)?;
                self.pramin_zero(page, 0x1000);
                self.pramin_write64(pde0_entry_addr, ((page >> 12) << 8) | 2);
                page
            };
            for i in 0..chunk {
                let phys = phys_base + (mapped + i) * 0x1000;
                self.pramin_write64(pte4k + (pte_start + i) * 8, ((phys >> 12) << 8) | 1);
            }
            mapped += chunk;
        }
        Some(())
    }

    /// Returns the live Maxwell MMU v1 big-page shift (`16` = 64 KiB, `17` = 128 KiB)
    /// from `NV_PFB_PRI_MMU_CTRL` (`0x100c80`), or `None` if not Maxwell or unreadable.
    pub(crate) fn maxwell_v1_big_page_shift(&self) -> Option<u8> {
        if !self.arch_mode.is_maxwell() {
            return None;
        }
        let mmu_ctrl = self.read_pascal_register(mmu_v2_pascal::NV_PFB_PRI_MMU_CTRL)?;
        Some(if (mmu_ctrl & 1) != 0 { 16 } else { 17 })
    }

    #[inline(never)]
    fn uvm_clear_v1_ptes(&mut self, pde_root: u64, big_shift: u8, va_base: u64, pages: u64) -> bool {
        let mut all_ok = true;
        for p in 0..pages {
            let va = va_base + p * 0x1000;
            let Ok(walk) = mmu_v1::walk_va(va, big_shift) else {
                all_ok = false;
                continue;
            };
            let pde_addr = pde_root + u64::from(walk.pde_index) * 8;
            let (Some(lo), Some(hi)) = (
                self.pramin_read32_checked(pde_addr),
                self.pramin_read32_checked(pde_addr + 4),
            ) else {
                all_ok = false;
                continue;
            };
            let raw_pde = u64::from(lo) | (u64::from(hi) << 32);
            let dec = mmu_v1::decode_pde_multi(raw_pde);
            if dec.aperture_small == mmu_v1::PdeAperture::VideoMemory && dec.addr_small != 0 {
                let max_small_ptes = (1u32 << (big_shift - 2)) >> (dec.size as u32);
                if walk.small_pte_index < max_small_ptes
                    && !self.pramin_write64_ok(
                        dec.addr_small + u64::from(walk.small_pte_index) * 8,
                        0,
                    )
                {
                    all_ok = false;
                }
            }
        }
        all_ok
    }

    #[inline(never)]
    fn rollback_v1_range(
        &mut self,
        pde_root: u64,
        big_shift: u8,
        va_base: u64,
        pages: u64,
    ) -> UvmMapOutcome {
        if pages == 0 {
            return UvmMapOutcome::FailedRolledBack;
        }
        let cleared = self.uvm_clear_v1_ptes(pde_root, big_shift, va_base, pages);
        let flushed = self.flush_pascal_bar1().is_ok();
        if cleared && flushed {
            UvmMapOutcome::FailedRolledBack
        } else {
            UvmMapOutcome::FailedUnconfirmedRollback
        }
    }

    /// Maps a contiguous 4 KiB-aligned range into a Maxwell MMU v1 PDE table in VRAM
    /// without issuing a TLB flush (caller flushes after batching writes).
    #[inline(never)]
    pub fn uvm_map_v1_range_no_flush(
        &mut self,
        pde_root: u64,
        va_base: u64,
        phys_base: u64,
        bytes: u64,
        is_video: bool,
    ) -> UvmMapOutcome {
        if !self.active || self.pci.is_null() || pde_root == 0 || bytes == 0 {
            return UvmMapOutcome::FailedRolledBack;
        }
        let Some(big_shift) = self.maxwell_v1_big_page_shift() else {
            return UvmMapOutcome::FailedRolledBack;
        };
        let full_pt_bytes = 1u64 << (big_shift + 1);
        let total_pages = bytes.div_ceil(0x1000);
        for p in 0..total_pages {
            let va = va_base + p * 0x1000;
            let Ok(walk) = mmu_v1::walk_va(va, big_shift) else {
                return self.rollback_v1_range(pde_root, big_shift, va_base, p);
            };
            let pde_addr = pde_root + u64::from(walk.pde_index) * 8;
            let (Some(pde_lo), Some(pde_hi)) = (
                self.pramin_read32_checked(pde_addr),
                self.pramin_read32_checked(pde_addr + 4),
            ) else {
                return self.rollback_v1_range(pde_root, big_shift, va_base, p);
            };
            let raw_pde = u64::from(pde_lo) | (u64::from(pde_hi) << 32);
            let dec = mmu_v1::decode_pde_multi(raw_pde);
            let pt_small = if dec.aperture_small == mmu_v1::PdeAperture::VideoMemory
                && dec.addr_small != 0
            {
                let max_small_ptes = (1u32 << (big_shift - 2)) >> (dec.size as u32);
                if walk.small_pte_index >= max_small_ptes {
                    return self.rollback_v1_range(pde_root, big_shift, va_base, p);
                }
                dec.addr_small
            } else {
                let Some(pt) = self.alloc_vram(full_pt_bytes, 0x1000) else {
                    return self.rollback_v1_range(pde_root, big_shift, va_base, p);
                };
                if !self.pramin_zero_ok(pt, full_pt_bytes) {
                    return self.rollback_v1_range(pde_root, big_shift, va_base, p);
                }
                let mut next = dec;
                next.size = mmu_v1::PdeSize::Full;
                next.aperture_small = mmu_v1::PdeAperture::VideoMemory;
                next.addr_small = pt;
                next.vol_small = false;
                if !self.pramin_write64_ok(pde_addr, mmu_v1::encode_pde_multi(next)) {
                    let restored = self.pramin_write64_ok(pde_addr, raw_pde)
                        && self.flush_pascal_bar1().is_ok();
                    let prefix = self.rollback_v1_range(pde_root, big_shift, va_base, p);
                    return if restored && prefix == UvmMapOutcome::FailedRolledBack {
                        UvmMapOutcome::FailedRolledBack
                    } else {
                        UvmMapOutcome::FailedUnconfirmedRollback
                    };
                }
                pt
            };
            let pte = mmu_v1::encode_pte(mmu_v1::PteParams {
                valid: true,
                privilege: false,
                read_only: false,
                encrypted: false,
                phys_addr: phys_base + p * 0x1000,
                peer_id: 0,
                volatile: !is_video,
                aperture: if is_video {
                    mmu_v1::PteAperture::VideoMemory
                } else {
                    mmu_v1::PteAperture::SysMemCoh
                },
                lock: false,
                kind: mmu_v1::NV_MMU_PTE_KIND_PITCH,
                comptagline: 0,
                read_disable: false,
                write_disable: false,
            });
            if !self.pramin_write64_ok(pt_small + u64::from(walk.small_pte_index) * 8, pte) {
                return self.rollback_v1_range(pde_root, big_shift, va_base, p + 1);
            }
        }
        if self.flush_pascal_bar1().is_ok() {
            return UvmMapOutcome::Ok;
        }
        self.rollback_v1_range(pde_root, big_shift, va_base, total_pages)
    }

    /// Clears a 4 KiB-aligned VA range from a Maxwell MMU v1 PDE table in VRAM.
    #[inline(never)]
    pub fn uvm_unmap_v1_range(&mut self, pde_root: u64, va_base: u64, bytes: u64) -> bool {
        if !self.active || self.pci.is_null() || pde_root == 0 || bytes == 0 {
            return false;
        }
        let Some(big_shift) = self.maxwell_v1_big_page_shift() else {
            return false;
        };
        let cleared = self.uvm_clear_v1_ptes(pde_root, big_shift, va_base, bytes.div_ceil(0x1000));
        let flushed = self.flush_pascal_bar1().is_ok();
        cleared && flushed
    }

    /// Allocates a live page directory in VRAM:
    /// - Maxwell (`GM107`–`GM206`): 2-level MMU v1 PDE table (`mmu_v1`), recycling retired roots
    ///   in place via `maxwell_uvm_roots` and pre-reserving tracking storage before VRAM allocation
    ///   so destroy/retry paths never allocate under OOM.
    /// - Pascal (`GP100`–`GP108`) & Volta (`GV100`): 5-level MMU v2 page directory.
    #[inline(never)]
    pub fn uvm_create_vas(&mut self) -> Option<(u64, u64)> {
        if !self.active || self.pci.is_null() {
            return None;
        }
        if self.arch_mode.is_maxwell() {
            self.retry_pending_uvm_roots();
            // Maxwell MMU v1: full 40-bit VA 2-level dual PDE table sized for live big_shift
            // (64 KiB = 8192 PDEs in 128 KiB mode, 128 KiB = 16384 PDEs in 64 KiB mode).
            let big_shift = self.maxwell_v1_big_page_shift()?;
            let root_bytes = (1u64 << (40 - (big_shift + 10))) * 8;
            let reuse_idx = self
                .maxwell_uvm_roots
                .iter()
                .position(|r| r.root != 0 && r.bytes == root_bytes && r.state == MaxwellUvmRootState::Free);
            let (slot_idx, pde) = if let Some(idx) = reuse_idx {
                let slot = &mut self.maxwell_uvm_roots.as_mut_slice()[idx];
                slot.state = MaxwellUvmRootState::Active;
                (idx, slot.root)
            } else {
                // Pre-reserve tracking slot BEFORE allocating monotonic VRAM so retirement
                // and TLB-retry transitions happen in place without allocating under OOM.
                if !self.maxwell_uvm_roots.reserve_one() {
                    return None;
                }
                let pde = self.alloc_vram(root_bytes, 0x1000)?;
                let idx = self.maxwell_uvm_roots.len();
                let pushed = self.maxwell_uvm_roots.push(MaxwellUvmRoot {
                    root: pde,
                    bytes: root_bytes,
                    state: MaxwellUvmRootState::Active,
                });
                if pushed.is_none() {
                    return None;
                }
                (idx, pde)
            };
            if !self.pramin_zero_ok(pde, root_bytes) || !self.flush_bus_ok() {
                self.maxwell_uvm_roots.as_mut_slice()[slot_idx].state = MaxwellUvmRootState::Free;
                return None;
            }
            return Some((pde, pde));
        }
        let pde3 = self.alloc_vram(0x1000, 0x1000)?;
        let pde2 = self.alloc_vram(0x1000, 0x1000)?;
        let pde1 = self.alloc_vram(0x1000, 0x1000)?;
        let pde0 = self.alloc_vram(0x2000, 0x1000)?;
        self.pramin_zero(pde3, 0x1000);
        self.pramin_zero(pde2, 0x1000);
        self.pramin_zero(pde1, 0x1000);
        self.pramin_zero(pde0, 0x2000);
        // VA 0x1_0000_0000: pde3_idx=0, pde2_idx=0, pde1_idx=8.
        self.pramin_write64(pde3, ((pde2 >> 12) << 8) | 2);
        self.pramin_write64(pde2, ((pde1 >> 12) << 8) | 2);
        self.pramin_write64(pde1 + 8 * 8, ((pde0 >> 12) << 8) | 2);
        self.flush_bus();
        Some((pde3, pde0))
    }

    /// Retries TLB invalidation for any previously un-reclaimed Maxwell UVM roots in place
    /// (zero heap allocations) and flips confirmed entries to `Free` for reuse.
    #[inline(never)]
    fn retry_pending_uvm_roots(&mut self) {
        if self.maxwell_uvm_roots.is_empty() || !self.active || self.pci.is_null() {
            return;
        }
        for idx in 0..self.maxwell_uvm_roots.len() {
            let entry = self.maxwell_uvm_roots.as_slice()[idx];
            if entry.root != 0
                && entry.state == MaxwellUvmRootState::PendingInvalidate
                && self.flush_tlb(entry.root)
            {
                self.maxwell_uvm_roots.as_mut_slice()[idx].state = MaxwellUvmRootState::Free;
            }
        }
    }

    /// Reclaims an engine-owned Maxwell UVM root allocation in place (zero heap allocations)
    /// once the VA space is torn down: transitions the pre-reserved entry to `Free` after
    /// confirmed TLB invalidation, or to `PendingInvalidate` so later calls retry it.
    #[inline(never)]
    pub fn uvm_destroy_vas(&mut self, engine_owned_root: u64) {
        if !self.active
            || self.pci.is_null()
            || engine_owned_root == 0
            || !self.arch_mode.is_maxwell()
        {
            return;
        }
        self.retry_pending_uvm_roots();
        let Some(pos) = self
            .maxwell_uvm_roots
            .iter()
            .position(|r| r.root == engine_owned_root)
        else {
            return;
        };
        let next_state = if self.flush_tlb(engine_owned_root) {
            MaxwellUvmRootState::Free
        } else {
            MaxwellUvmRootState::PendingInvalidate
        };
        self.maxwell_uvm_roots.as_mut_slice()[pos].state = next_state;
    }

    /// Maps a contiguous 4 KiB-aligned sysmem or VRAM range into a UVM VA space
    /// (MMU v1 2-level on Maxwell, MMU v2 5-level on Pascal/Volta) and invalidates the MMU TLB.
    #[inline(never)]
    pub fn uvm_map_range(
        &mut self,
        pde3: u64,
        pde0: u64,
        va_base: u64,
        phys_base: u64,
        bytes: u64,
        is_video: bool,
    ) -> UvmMapOutcome {
        if !self.active || self.pci.is_null() || pde3 == 0 || pde0 == 0 || bytes == 0 {
            return UvmMapOutcome::FailedRolledBack;
        }
        if self.arch_mode.is_maxwell() {
            match self.uvm_map_v1_range_no_flush(pde3, va_base, phys_base, bytes, is_video) {
                UvmMapOutcome::Ok => {}
                err => return err,
            }
            if !self.flush_tlb(pde3) {
                let unmapped = self.uvm_unmap_v1_range(pde3, va_base, bytes);
                let flushed = self.flush_tlb(pde3);
                return if unmapped && flushed {
                    UvmMapOutcome::FailedRolledBack
                } else {
                    UvmMapOutcome::FailedUnconfirmedRollback
                };
            }
            return UvmMapOutcome::Ok;
        }
        // MMU v2 GPFIFO mappings use the single pre-wired 512 MiB PDE0 window
        // `[0x1_0000_0000, 0x1_2000_0000)` (`pde1[8]`).
        if va_base < 0x1_0000_0000
            || va_base
                .checked_add(bytes)
                .is_none_or(|end| end > 0x1_2000_0000)
        {
            return UvmMapOutcome::FailedRolledBack;
        }
        // PTE flags: VALID=1, VID=0<<1 or SYS_COH=2<<1, VOL=1<<3 for sysmem.
        let pte_flags: u64 = if is_video { 0x01 } else { 0x0d };
        let total_pages = bytes.div_ceil(0x1000);
        let mut mapped = 0u64;
        while mapped < total_pages {
            let va = va_base + mapped * 0x1000;
            let slot = (va >> 21) & 0xff;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(total_pages - mapped);
            let pde0_entry_addr = pde0 + slot * 16 + 8;
            let (Some(lo), Some(hi)) = (
                self.pramin_read32_checked(pde0_entry_addr),
                self.pramin_read32_checked(pde0_entry_addr + 4),
            ) else {
                return self.rollback_v2_range(pde3, pde0, va_base, mapped);
            };
            let existing = u64::from(lo) | (u64::from(hi) << 32);
            let pte4k = if (existing & 0x3) == 2 {
                (existing >> 8) << 12
            } else {
                let Some(page) = self.alloc_vram(0x1000, 0x1000) else {
                    return self.rollback_v2_range(pde3, pde0, va_base, mapped);
                };
                if !self.pramin_zero_ok(page, 0x1000) {
                    return self.rollback_v2_range(pde3, pde0, va_base, mapped);
                }
                if !self.pramin_write64_ok(pde0_entry_addr, ((page >> 12) << 8) | 2) {
                    let restored = self.pramin_write64_ok(pde0_entry_addr, existing);
                    let rb = if mapped == 0 {
                        if self.flush_bus_ok() && self.flush_tlb(pde3) {
                            UvmMapOutcome::FailedRolledBack
                        } else {
                            UvmMapOutcome::FailedUnconfirmedRollback
                        }
                    } else {
                        self.rollback_v2_range(pde3, pde0, va_base, mapped)
                    };
                    return if restored && rb == UvmMapOutcome::FailedRolledBack {
                        UvmMapOutcome::FailedRolledBack
                    } else {
                        UvmMapOutcome::FailedUnconfirmedRollback
                    };
                }
                page
            };
            for i in 0..chunk {
                let phys = phys_base + (mapped + i) * 0x1000;
                if !self.pramin_write64_ok(
                    pte4k + (pte_start + i) * 8,
                    ((phys >> 12) << 8) | pte_flags,
                ) {
                    return self.rollback_v2_range(pde3, pde0, va_base, mapped + i + 1);
                }
            }
            mapped += chunk;
        }
        if !self.flush_bus_ok() || !self.flush_tlb(pde3) {
            return self.rollback_v2_range(pde3, pde0, va_base, total_pages);
        }
        UvmMapOutcome::Ok
    }

    /// Unmaps a contiguous GPFIFO VA range previously mapped via [`Self::uvm_map_range`]
    /// (Maxwell MMU v1 or Pascal/Volta MMU v2), flushes the bus, and invalidates TLB for both
    /// mapping-time `pde3` and any active migrated `cur_vram_pde3`. Returns `true` only when
    /// every PTE clear, bus flush, and TLB invalidation succeeded (or `bytes == 0`).
    #[inline(never)]
    #[must_use]
    pub fn uvm_unmap_range(
        &mut self,
        pde3: u64,
        cur_vram_pde3: u64,
        pde0: u64,
        va_base: u64,
        bytes: u64,
    ) -> bool {
        if bytes == 0 {
            return true;
        }
        if !self.active || self.pci.is_null() || pde3 == 0 {
            return false;
        }
        if self.arch_mode.is_maxwell() {
            let unmapped_orig = self.uvm_unmap_v1_range(pde3, va_base, bytes);
            let flushed_orig = self.flush_tlb(pde3);
            let (unmapped_cur, flushed_cur) = if cur_vram_pde3 != 0 && cur_vram_pde3 != pde3 {
                (
                    self.uvm_unmap_v1_range(cur_vram_pde3, va_base, bytes),
                    self.flush_tlb(cur_vram_pde3),
                )
            } else {
                (true, true)
            };
            return unmapped_orig && flushed_orig && unmapped_cur && flushed_cur;
        }
        if pde0 == 0
            || va_base < 0x1_0000_0000
            || va_base
                .checked_add(bytes)
                .is_none_or(|end| end > 0x1_2000_0000)
        {
            return false;
        }
        let total_pages = bytes.div_ceil(0x1000);
        let all_ok = self.clear_v2_range_ptes(pde0, va_base, total_pages);
        let bus_ok = self.flush_bus_ok();
        let flushed_orig = self.flush_tlb(pde3);
        let flushed_cur = cur_vram_pde3 == 0
            || cur_vram_pde3 == pde3
            || self.flush_tlb(cur_vram_pde3);
        all_ok && bus_ok && flushed_orig && flushed_cur
    }

    #[inline(never)]
    fn clear_v2_range_ptes(&mut self, pde0: u64, va_base: u64, mapped_pages: u64) -> bool {
        let mut all_ok = true;
        let mut cleared = 0u64;
        while cleared < mapped_pages {
            let va = va_base + cleared * 0x1000;
            let slot = (va >> 21) & 0xff;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(mapped_pages - cleared);
            let pde0_entry_addr = pde0 + slot * 16 + 8;
            let (Some(lo), Some(hi)) = (
                self.pramin_read32_checked(pde0_entry_addr),
                self.pramin_read32_checked(pde0_entry_addr + 4),
            ) else {
                all_ok = false;
                cleared += chunk;
                continue;
            };
            let existing = u64::from(lo) | (u64::from(hi) << 32);
            if (existing & 0x3) == 2 {
                let pte4k = (existing >> 8) << 12;
                for i in 0..chunk {
                    if !self.pramin_write64_ok(pte4k + (pte_start + i) * 8, 0) {
                        all_ok = false;
                    }
                }
            } else {
                all_ok = false;
            }
            cleared += chunk;
        }
        all_ok
    }

    #[inline(never)]
    fn rollback_v2_range(
        &mut self,
        pde3: u64,
        pde0: u64,
        va_base: u64,
        mapped_pages: u64,
    ) -> UvmMapOutcome {
        if mapped_pages == 0 {
            return UvmMapOutcome::FailedRolledBack;
        }
        let all_ok = self.clear_v2_range_ptes(pde0, va_base, mapped_pages);
        let bus_ok = self.flush_bus_ok();
        let flushed = self.flush_tlb(pde3);
        if all_ok && bus_ok && flushed {
            UvmMapOutcome::FailedRolledBack
        } else {
            UvmMapOutcome::FailedUnconfirmedRollback
        }
    }

    /// Walks an MMU v2 5-level tree (`pde3 -> pde2 -> pde1 -> pde0`) to look up the
    /// 8 KiB `pde0` table covering `va` without allocating.
    #[inline(never)]
    fn lookup_v2_pde0(&mut self, pde3: u64, va: u64) -> Option<u64> {
        if va >= (1u64 << 49) {
            return None;
        }
        let i3 = (va >> 47) & 0x3;
        let i2 = (va >> 38) & 0x1ff;
        let i1 = (va >> 29) & 0x1ff;
        let mut parent = pde3;
        for idx in [i3, i2, i1] {
            let addr = parent + idx * 8;
            let lo = self.pramin_read32_checked(addr)?;
            let hi = self.pramin_read32_checked(addr + 4)?;
            let entry = u64::from(lo) | (u64::from(hi) << 32);
            if (entry & 0x3) != 2 {
                return None;
            }
            parent = (entry >> 8) << 12;
        }
        Some(parent)
    }

    /// Ensures the MMU v2 `pde3 -> pde2 -> pde1 -> pde0` branch exists for `va`, allocating
    /// and zeroing missing page-directory tables on demand. On write failure, attempts to
    /// restore the overwritten entry and flush bus/TLB, returning `Err(true)` only when
    /// rollback is confirmed clean.
    #[inline(never)]
    fn ensure_v2_pde0(&mut self, pde3: u64, va: u64) -> Result<u64, bool> {
        if va >= (1u64 << 49) {
            return Err(true);
        }
        let i3 = (va >> 47) & 0x3;
        let i2 = (va >> 38) & 0x1ff;
        let i1 = (va >> 29) & 0x1ff;
        let mut parent = pde3;
        for (idx, child_bytes) in [(i3, 0x1000u64), (i2, 0x1000u64), (i1, 0x2000u64)] {
            let entry_addr = parent + idx * 8;
            let (Some(lo), Some(hi)) = (
                self.pramin_read32_checked(entry_addr),
                self.pramin_read32_checked(entry_addr + 4),
            ) else {
                return Err(true);
            };
            let existing = u64::from(lo) | (u64::from(hi) << 32);
            if (existing & 0x3) == 2 {
                parent = (existing >> 8) << 12;
                continue;
            }
            let Some(child) = self.alloc_vram(child_bytes, 0x1000) else {
                return Err(true);
            };
            if !self.pramin_zero_ok(child, child_bytes) {
                return Err(true);
            }
            if !self.pramin_write64_ok(entry_addr, ((child >> 12) << 8) | 2) {
                let restored = self.pramin_write64_ok(entry_addr, existing)
                    && self.flush_bus_ok()
                    && self.flush_tlb(pde3);
                return Err(restored);
            }
            parent = child;
        }
        Ok(parent)
    }

    #[inline(never)]
    fn clear_v2_pages_in_pde3(&mut self, pde3: u64, va_base: u64, mapped_pages: u64) -> bool {
        let mut all_ok = true;
        let mut cleared = 0u64;
        while cleared < mapped_pages {
            let va = va_base + cleared * 0x1000;
            let slot = (va >> 21) & 0xff;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(mapped_pages - cleared);
            let Some(pde0) = self.lookup_v2_pde0(pde3, va) else {
                all_ok = false;
                cleared += chunk;
                continue;
            };
            let pde0_entry_addr = pde0 + slot * 16 + 8;
            let (Some(lo), Some(hi)) = (
                self.pramin_read32_checked(pde0_entry_addr),
                self.pramin_read32_checked(pde0_entry_addr + 4),
            ) else {
                all_ok = false;
                cleared += chunk;
                continue;
            };
            let existing = u64::from(lo) | (u64::from(hi) << 32);
            if (existing & 0x3) == 2 {
                let pte4k = (existing >> 8) << 12;
                for i in 0..chunk {
                    if !self.pramin_write64_ok(pte4k + (pte_start + i) * 8, 0) {
                        all_ok = false;
                    }
                }
            } else {
                all_ok = false;
            }
            cleared += chunk;
        }
        all_ok
    }

    #[inline(never)]
    fn rollback_v2_pages_in_pde3(
        &mut self,
        pde3: u64,
        va_base: u64,
        mapped_pages: u64,
    ) -> UvmMapOutcome {
        if mapped_pages == 0 {
            return UvmMapOutcome::FailedRolledBack;
        }
        let all_ok = self.clear_v2_pages_in_pde3(pde3, va_base, mapped_pages);
        let bus_ok = self.flush_bus_ok();
        let flushed = self.flush_tlb(pde3);
        if all_ok && bus_ok && flushed {
            UvmMapOutcome::FailedRolledBack
        } else {
            UvmMapOutcome::FailedUnconfirmedRollback
        }
    }

    /// Unmaps `page_count` 4 KiB pages previously mapped via [`Self::uvm_map_pages`] into
    /// an MMU v2 UVM VA space (`pde3`), flushes the bus, and invalidates TLB for both the
    /// mapping-time `pde3` and any active migrated `cur_vram_pde3`. Returns `true` only when
    /// every PTE clear, bus flush, and TLB invalidation succeeded.
    #[inline(never)]
    #[must_use]
    pub fn uvm_unmap_pages(
        &mut self,
        pde3: u64,
        cur_vram_pde3: u64,
        _pde0: u64,
        va_base: u64,
        page_count: u64,
    ) -> bool {
        if page_count == 0 {
            return true;
        }
        if !self.active || self.pci.is_null() || pde3 == 0 || self.arch_mode.is_maxwell() {
            return false;
        }
        let all_ok = self.clear_v2_pages_in_pde3(pde3, va_base, page_count);
        let bus_ok = self.flush_bus_ok();
        let flushed_orig = self.flush_tlb(pde3);
        let flushed_cur = cur_vram_pde3 == 0
            || cur_vram_pde3 == pde3
            || self.flush_tlb(cur_vram_pde3);
        all_ok && bus_ok && flushed_orig && flushed_cur
    }

    /// Maps an arbitrary list of 4 KiB sysmem physical page addresses (`page_phys`)
    /// into an MMU v2 UVM VA space by walking `pde3 -> pde2 -> pde1 -> pde0 -> pte4k`
    /// and invalidates the MMU TLB for `pde3`.
    /// Rejects Maxwell (MMU v1) roots and uses checked PRAMIN I/O with rollback on failure.
    #[inline(never)]
    #[must_use]
    pub fn uvm_map_pages(
        &mut self,
        pde3: u64,
        _pde0: u64,
        va_base: u64,
        page_phys: &[u64],
    ) -> UvmMapOutcome {
        if !self.active
            || self.pci.is_null()
            || pde3 == 0
            || page_phys.is_empty()
            || self.arch_mode.is_maxwell()
        {
            return UvmMapOutcome::FailedRolledBack;
        }
        let total_pages = page_phys.len() as u64;
        if va_base
            .checked_add(total_pages.saturating_mul(0x1000))
            .is_none_or(|end| end > (1u64 << 49))
        {
            return UvmMapOutcome::FailedRolledBack;
        }
        // PTE flags: VALID=1 | SYS_COH=2<<1 | VOL=1<<3 = 0x0d.
        let pte_flags: u64 = 0x0d;
        let mut mapped = 0u64;
        while mapped < total_pages {
            let va = va_base + mapped * 0x1000;
            let slot = (va >> 21) & 0xff;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(total_pages - mapped);
            let pde0 = match self.ensure_v2_pde0(pde3, va) {
                Ok(p) => p,
                Err(restored) => {
                    let rb = self.rollback_v2_pages_in_pde3(pde3, va_base, mapped);
                    return if restored && rb == UvmMapOutcome::FailedRolledBack {
                        UvmMapOutcome::FailedRolledBack
                    } else {
                        UvmMapOutcome::FailedUnconfirmedRollback
                    };
                }
            };
            let pde0_entry_addr = pde0 + slot * 16 + 8;
            let (Some(lo), Some(hi)) = (
                self.pramin_read32_checked(pde0_entry_addr),
                self.pramin_read32_checked(pde0_entry_addr + 4),
            ) else {
                return self.rollback_v2_pages_in_pde3(pde3, va_base, mapped);
            };
            let existing = u64::from(lo) | (u64::from(hi) << 32);
            let pte4k = if (existing & 0x3) == 2 {
                (existing >> 8) << 12
            } else {
                let Some(page) = self.alloc_vram(0x1000, 0x1000) else {
                    return self.rollback_v2_pages_in_pde3(pde3, va_base, mapped);
                };
                if !self.pramin_zero_ok(page, 0x1000) {
                    return self.rollback_v2_pages_in_pde3(pde3, va_base, mapped);
                }
                if !self.pramin_write64_ok(pde0_entry_addr, ((page >> 12) << 8) | 2) {
                    let restored = self.pramin_write64_ok(pde0_entry_addr, existing);
                    let rb = if mapped == 0 {
                        if self.flush_bus_ok() && self.flush_tlb(pde3) {
                            UvmMapOutcome::FailedRolledBack
                        } else {
                            UvmMapOutcome::FailedUnconfirmedRollback
                        }
                    } else {
                        self.rollback_v2_pages_in_pde3(pde3, va_base, mapped)
                    };
                    return if restored && rb == UvmMapOutcome::FailedRolledBack {
                        UvmMapOutcome::FailedRolledBack
                    } else {
                        UvmMapOutcome::FailedUnconfirmedRollback
                    };
                }
                page
            };
            for i in 0..chunk {
                let phys = page_phys[(mapped + i) as usize];
                if !self.pramin_write64_ok(
                    pte4k + (pte_start + i) * 8,
                    ((phys >> 12) << 8) | pte_flags,
                ) {
                    return self.rollback_v2_pages_in_pde3(pde3, va_base, mapped + i + 1);
                }
            }
            mapped += chunk;
        }
        if !self.flush_bus_ok() || !self.flush_tlb(pde3) {
            return self.rollback_v2_pages_in_pde3(pde3, va_base, total_pages);
        }
        UvmMapOutcome::Ok
    }

    /// Lazily allocates the GV100 MMU v2 `PDE3` root page directory for the RM-managed
    /// default VA space (used by `libnvcuvid.so.1` / `libnvidia-encode.so.1` channels).
    #[inline(never)]
    pub fn ensure_rm_default_pdb(&mut self) -> Option<u64> {
        if !self.active || self.pci.is_null() {
            return None;
        }
        if self.rm_default_pdb == 0 {
            let saved_cursor = self.vram_cursor;
            let pde3 = self.alloc_vram(0x1000, 0x1000)?;
            if self.pramin_zero_checked(pde3, 0x1000).is_err() || self.flush_bus_checked().is_err()
            {
                self.vram_cursor = saved_cursor;
                return None;
            }
            self.rm_default_pdb = pde3;
        }
        Some(self.rm_default_pdb)
    }

    /// Walks (allocating intermediate tables in VRAM as needed) the 5-level GV100 MMU v2
    /// page table from `pde3` to the 4 KiB PTE table covering `va`, propagating PCI/PRAMIN errors.
    #[inline(never)]
    fn walk_or_alloc_v2_pte4k_checked(&mut self, pde3: u64, va: u64) -> Result<u64, NvStatus> {
        let mut read_or_alloc = |entry_addr: u64, bytes: u64| -> Result<u64, NvStatus> {
            let existing = self.pramin_read64_checked(entry_addr)?;
            if existing == u64::MAX {
                return Err(status::INVALID_STATE);
            }
            if (existing & 0x3) == 2 {
                Ok((existing >> 8) << 12)
            } else {
                let saved_cursor = self.vram_cursor;
                let page = self.alloc_vram(bytes, 0x1000).ok_or(status::NO_MEMORY)?;
                if let Err(st) = self.pramin_zero_checked(page, bytes) {
                    self.vram_cursor = saved_cursor;
                    return Err(st);
                }
                // Once the parent PDE write may have stored, retain the child page unless
                // retirement is confirmed (do not roll back `vram_cursor`).
                if let Err((st, may_have_stored)) =
                    self.pramin_write64_checked(entry_addr, ((page >> 12) << 8) | 2)
                {
                    if !may_have_stored {
                        self.vram_cursor = saved_cursor;
                    }
                    return Err(st);
                }
                Ok(page)
            }
        };
        let i3 = (va >> 47) & 0x3;
        let pde2 = read_or_alloc(pde3 + i3 * 8, 0x1000)?;
        let i2 = (va >> 38) & 0x1ff;
        let pde1 = read_or_alloc(pde2 + i2 * 8, 0x1000)?;
        let i1 = (va >> 29) & 0x1ff;
        let pde0 = read_or_alloc(pde1 + i1 * 8, 0x2000)?;
        let i0 = (va >> 21) & 0xff;
        read_or_alloc(pde0 + i0 * 16 + 8, 0x1000)
    }

    #[inline(never)]
    fn rollback_default_map_prefix(
        &mut self,
        va_base: u64,
        written_pages: u64,
        restore_sparse: bool,
    ) {
        if written_pages == 0 {
            return;
        }
        self.last_map_touched_ptes = true;
        if self.unmap_rm_default_vram_checked(va_base, written_pages * 0x1000, restore_sparse)
            != status::OK
        {
            self.last_map_unconfirmed = true;
        }
    }

    /// Maps `page_count` 4 KiB sysmem pages of `os_token` at `va_base` in the RM-managed
    /// default VA space with explicit MMU v2 `read_only` and `volatile` PTE attributes and
    /// invalidates the MMU TLB. Rolls back any partially written PTE prefix on failure
    /// (restoring `SPARSE_PTE` when `restore_sparse` is true) and sets `last_map_unconfirmed`
    /// if rollback invalidation cannot be confirmed.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map_rm_default_sysmem_with_flags(
        &mut self,
        va_base: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> Result<(), NvStatus> {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        let pde3 = self.ensure_rm_default_pdb().ok_or(status::NO_MEMORY)?;
        if page_count == 0 {
            return Ok(());
        }
        // `va_base` comes from the caller's dmaOffset: refuse a range that wraps the
        // address space before any PTE is written, instead of an overflow trap.
        let span = page_count.checked_mul(0x1000).ok_or(status::NO_MEMORY)?;
        va_base.checked_add(span - 1).ok_or(status::NO_MEMORY)?;
        let mut idx = 0u64;
        let mut written = 0u64;
        while idx < page_count {
            let va = va_base + idx * 0x1000;
            let pte4k = match self.walk_or_alloc_v2_pte4k_checked(pde3, va) {
                Ok(p) => p,
                Err(st) => {
                    self.rollback_default_map_prefix(va_base, written, restore_sparse);
                    return Err(st);
                }
            };
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(page_count - idx);
            for i in 0..chunk {
                let mut phys = 0u64;
                if unsafe {
                    nv_rs_rmapi_os_page_dma(self.gpu_id, os_token, start_page + idx + i, &mut phys)
                } != 0
                {
                    self.rollback_default_map_prefix(va_base, written, restore_sparse);
                    return Err(status::NO_MEMORY);
                }
                let pte = default_space_sysmem_pte(phys, read_only, volatile);
                if let Err((st, may_have_stored)) =
                    self.pramin_write64_checked(pte4k + (pte_start + i) * 8, pte)
                {
                    // Only include the current page in rollback if either 32-bit half may have
                    // been stored; a failure before any store preserves an existing exact remap.
                    let rollback_pages = written + u64::from(may_have_stored);
                    self.rollback_default_map_prefix(va_base, rollback_pages, restore_sparse);
                    return Err(st);
                }
                written += 1;
            }
            idx += chunk;
        }
        if let Err(st) = self.flush_bus_checked() {
            self.rollback_default_map_prefix(va_base, written, restore_sparse);
            return Err(st);
        }
        if let Err(st) = self.flush_tlb_checked(pde3) {
            self.rollback_default_map_prefix(va_base, written, restore_sparse);
            return Err(st);
        }
        Ok(())
    }

    /// Maps `page_count` 4 KiB sysmem pages of `os_token` at `va_base` in the RM-managed
    /// default VA space and invalidates the MMU TLB.
    #[inline(never)]
    pub fn map_rm_default_sysmem(
        &mut self,
        va_base: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
    ) -> Option<()> {
        self.map_rm_default_sysmem_with_flags(
            va_base, os_token, start_page, page_count, false, true, false,
        )
        .ok()
    }

    /// Read-only walk of the 5-level GV100 MMU v2 page table from `pde3` to the 4 KiB PTE table
    /// covering `va`, returning `Ok(None)` if any intermediate table is absent and propagating
    /// PCI/PRAMIN read errors.
    #[inline(never)]
    fn walk_v2_pte4k_checked(&mut self, pde3: u64, va: u64) -> Result<Option<u64>, NvStatus> {
        let read_next = |entry_addr: u64| -> Result<Option<u64>, NvStatus> {
            let existing = self.pramin_read64_checked(entry_addr)?;
            if existing == u64::MAX {
                return Err(status::INVALID_STATE);
            }
            if (existing & 0x3) == 2 {
                Ok(Some((existing >> 8) << 12))
            } else {
                Ok(None)
            }
        };
        let i3 = (va >> 47) & 0x3;
        let Some(pde2) = read_next(pde3 + i3 * 8)? else {
            return Ok(None);
        };
        let i2 = (va >> 38) & 0x1ff;
        let Some(pde1) = read_next(pde2 + i2 * 8)? else {
            return Ok(None);
        };
        let i1 = (va >> 29) & 0x1ff;
        let Some(pde0) = read_next(pde1 + i1 * 8)? else {
            return Ok(None);
        };
        let i0 = (va >> 21) & 0xff;
        read_next(pde0 + i0 * 16 + 8)
    }

    /// Clears 4 KiB PTEs covering `[va_base, va_base + size)` in the RM-managed default VA space
    /// (or restores `SPARSE_PTE` when `restore_sparse` is true) and invalidates the MMU TLB,
    /// returning `status::OK` only when every page-table walk/write, bus flush, and TLB
    /// invalidation completes without error.
    #[inline(never)]
    pub fn unmap_rm_default_vram_checked(
        &mut self,
        va_base: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        if size == 0 {
            return status::OK;
        }
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        if self.rm_default_pdb == 0 {
            return status::OK;
        }
        let pde3 = self.rm_default_pdb;
        let fill_pte = if restore_sparse {
            nv_rs_core::mmu::bar2_setup::SPARSE_PTE
        } else {
            0
        };
        let page_count = size.div_ceil(0x1000);
        let Some(span) = page_count.checked_mul(0x1000) else {
            return status::INVALID_ARGUMENT;
        };
        if va_base.checked_add(span - 1).is_none() {
            return status::INVALID_ARGUMENT;
        }
        let mut idx = 0u64;
        while idx < page_count {
            let va = va_base + idx * 0x1000;
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(page_count - idx);
            let pte4k = match self.walk_v2_pte4k_checked(pde3, va) {
                Ok(p) => p,
                Err(st) => {
                    let _ = self.flush_bus_checked();
                    let _ = self.flush_tlb_checked(pde3);
                    return st;
                }
            };
            if let Some(pte4k) = pte4k {
                for i in 0..chunk {
                    if let Err((st, _)) =
                        self.pramin_write64_checked(pte4k + (pte_start + i) * 8, fill_pte)
                    {
                        let _ = self.flush_bus_checked();
                        let _ = self.flush_tlb_checked(pde3);
                        return st;
                    }
                }
            }
            idx += chunk;
        }
        if let Err(st) = self.flush_bus_checked() {
            return st;
        }
        match self.flush_tlb_checked(pde3) {
            Ok(()) => status::OK,
            Err(st) => st,
        }
    }

    /// Clears 4 KiB PTEs covering `[va_base, va_base + size)` in the RM-managed default VA space
    /// and invalidates the MMU TLB (used to roll back partial scatter DMA mappings on error).
    #[inline(never)]
    pub fn unmap_rm_default_vram(&mut self, va_base: u64, size: u64) {
        let _ = self.unmap_rm_default_vram_checked(va_base, size, false);
    }

    /// Maps a contiguous VRAM range `[vram_phys, vram_phys + size)` at `va_base` in the
    /// RM-managed default VA space with explicit MMU v2 `pte_kind`, `read_only`, and `volatile`
    /// attributes and invalidates the MMU TLB. Rolls back any partially written PTEs on error
    /// (restoring `SPARSE_PTE` when `restore_sparse` is true) and sets `last_map_unconfirmed`
    /// if rollback cannot be confirmed.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn map_rm_default_vram_with_flags(
        &mut self,
        va_base: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> Result<(), NvStatus> {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        let pde3 = self.ensure_rm_default_pdb().ok_or(status::NO_MEMORY)?;
        let page_count = size.div_ceil(0x1000);
        if page_count == 0 {
            return Ok(());
        }
        // `va_base` comes from the caller's dmaOffset: refuse a range that wraps the
        // address space before any PTE is written, instead of an overflow trap.
        let span = page_count.checked_mul(0x1000).ok_or(status::NO_MEMORY)?;
        va_base.checked_add(span - 1).ok_or(status::NO_MEMORY)?;
        vram_phys.checked_add(span - 1).ok_or(status::NO_MEMORY)?;
        let mut idx = 0u64;
        let mut written = 0u64;
        while idx < page_count {
            let va = va_base + idx * 0x1000;
            let pte4k = match self.walk_or_alloc_v2_pte4k_checked(pde3, va) {
                Ok(p) => p,
                Err(st) => {
                    self.rollback_default_map_prefix(va_base, written, restore_sparse);
                    return Err(st);
                }
            };
            let pte_start = (va >> 12) & 0x1ff;
            let chunk = (512 - pte_start).min(page_count - idx);
            for i in 0..chunk {
                let phys = vram_phys + (idx + i) * 0x1000;
                let pte = default_space_vram_pte(phys, pte_kind, read_only, volatile);
                if let Err((st, may_have_stored)) =
                    self.pramin_write64_checked(pte4k + (pte_start + i) * 8, pte)
                {
                    let rollback_pages = written + u64::from(may_have_stored);
                    self.rollback_default_map_prefix(va_base, rollback_pages, restore_sparse);
                    return Err(st);
                }
                written += 1;
            }
            idx += chunk;
        }
        if let Err(st) = self.flush_bus_checked() {
            self.rollback_default_map_prefix(va_base, written, restore_sparse);
            return Err(st);
        }
        if let Err(st) = self.flush_tlb_checked(pde3) {
            self.rollback_default_map_prefix(va_base, written, restore_sparse);
            return Err(st);
        }
        Ok(())
    }

    /// Maps a contiguous VRAM range `[vram_phys, vram_phys + size)` at `va_base` in the
    /// RM-managed default VA space and invalidates the MMU TLB. Rolls back any partially written
    /// PTEs if intermediate page-table allocation fails midway.
    #[inline(never)]
    pub fn map_rm_default_vram(
        &mut self,
        va_base: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> Option<()> {
        self.map_rm_default_vram_with_flags(
            va_base, vram_phys, size, pte_kind, false, false, false,
        )
        .ok()
    }

    /// Allocates and programs a live GV100 CE GPFIFO channel instance block + CCSR bind/enable.
    #[inline(never)]
    pub fn uvm_bind_ce_channel(
        &mut self,
        hw_chid: u32,
        pde3: u64,
        gpfifo_va: u64,
        gpfifo_entries: u32,
        userd_phys: u64,
    ) -> Option<u64> {
        if !self.active || self.pci.is_null() || pde3 == 0 || !gpfifo_entries.is_power_of_two() {
            return None;
        }
        let inst = self.alloc_vram(0x1000, 0x1000)?;
        let mb = self.alloc_vram(0x1000, 0x1000)?;
        self.pramin_zero(inst, 0x1000);
        self.pramin_zero(mb, 0x1000);

        let pdb_lo = ((pde3 as u32) & !0xfff) | 0xc00;
        let pdb_hi = (pde3 >> 32) as u32;
        self.pramin_write32(inst + 0x200, pdb_lo);
        self.pramin_write32(inst + 0x204, pdb_hi);
        self.pramin_write32(inst + 0x208, 0xffff_ffff);
        self.pramin_write32(inst + 0x20c, 0x0001_ffff);

        // Subcontext 0 valid with PDB.
        self.pramin_write32(inst + 0x298, 0x1);
        self.pramin_write32(inst + 0x29c, 0x0);
        self.pramin_write32(inst + 0x2a0, pdb_lo);
        self.pramin_write32(inst + 0x2a4, pdb_hi);
        for sc in 1..64u64 {
            let off = 0x2a0 + sc * 16;
            self.pramin_write32(inst + off, 1);
            self.pramin_write32(inst + off + 4, 1);
        }

        // RAMFC words matching `fifo::initialize_ramfc` + `fifo::userd_words` bit-for-bit.
        let userd_lo = (userd_phys as u32) | 2; // Aperture::SystemCoherent = 2
        let userd_hi = ((userd_phys >> 32) as u32) & 0xff;
        self.pramin_write32(inst + 0x08, userd_lo);
        self.pramin_write32(inst + 0x0c, userd_hi);
        self.pramin_write32(inst + 0x10, 0xface);
        self.pramin_write32(inst + 0x30, 0x7fff_f902);
        self.pramin_write32(inst + 0x48, gpfifo_va as u32);
        self.pramin_write32(
            inst + 0x4c,
            (((gpfifo_va >> 32) as u32) & 0xff) | (gpfifo_entries.trailing_zeros() << 16),
        );
        self.pramin_write32(inst + 0x84, 0x2040_0000);
        self.pramin_write32(inst + 0x94, 0x3000_0001);
        self.pramin_write32(inst + 0xac, 0x0002_0000);
        // UVM channels are privileged (CE physical vidmem writes + MEM_OP TLB invalidates):
        // RAMFC 0xe4 = 0x20 (HCE_CTRL_PRIV) and 0xf4 = 0x1120 (bit 8 = flag_3f9 / PRIV).
        self.pramin_write32(inst + 0xe4, 0x20);
        self.pramin_write32(inst + 0xe8, hw_chid);
        self.pramin_write32(inst + 0xf4, 0x1120);
        self.pramin_write32(inst + 0xf8, 0x1000_3080);
        self.pramin_write32(inst + 0xfc, 0);
        self.pramin_write32(inst + 0x218, 0);
        self.pramin_write32(inst + 0x220, mb as u32);
        self.pramin_write32(inst + 0x224, (mb >> 32) as u32);
        self.flush_bus();

        let bind_word = nv_rs_core::fifo::ccsr_binding(inst, Aperture::Video).ok()?;
        let gpu_id = self.gpu_id;
        let _ = self.bind(gpu_id, hw_chid, bind_word);
        let _ = self.enable(gpu_id, hw_chid);
        Some(inst)
    }

    /// Submits a GV100 CE runlist containing all active UVM channels on `runlist`,
    /// and caches them so subsequent RM user runlist rebuilds preserve them.
    #[inline(never)]
    pub fn uvm_submit_ce_runlist(
        &mut self,
        runlist: u32,
        entries: &[(u16, u16, u64, u64)],
    ) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        if (runlist as usize) >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        let rl = runlist as usize;
        let mut next = KernelVec::new();
        for &src in entries.iter() {
            if next.push(src).is_none() {
                next.clear_and_free();
                return status::NO_MEMORY;
            }
        }
        let mut prev = core::mem::replace(&mut self.uvm_rl_entries[rl], next);
        let gpu_id = self.gpu_id;
        let st = self.runlist_begin(gpu_id, runlist);
        if st != status::OK {
            let mut failed = core::mem::replace(&mut self.uvm_rl_entries[rl], prev);
            failed.clear_and_free();
            return st;
        }
        let st = self.runlist_submit(gpu_id, runlist);
        if st != status::OK {
            let mut failed = core::mem::replace(&mut self.uvm_rl_entries[rl], prev);
            failed.clear_and_free();
            return st;
        }
        prev.clear_and_free();
        status::OK
    }

    /// Removes `hw_chid` from the cached UVM runlist entries on `runlist` so a channel whose
    /// teardown failed is never re-emitted by later RM user runlist rebuilds.
    #[inline(never)]
    pub fn remove_uvm_runlist_channel(&mut self, runlist: u32, hw_chid: u32) {
        if (runlist as usize) >= MAX_RUNLISTS {
            return;
        }
        self.uvm_rl_entries[runlist as usize].retain(|&(_, ch, _, _)| u32::from(ch) != hw_chid);
    }

    /// Phase 1 of `_nv028267rm` UVM CE channel teardown: disable channel, preempt TSG, bus flush.
    #[inline(never)]
    pub fn uvm_disable_preempt_ce_channel(&mut self, hw_tsg_id: u32, hw_chid: u32) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        let gpu_id = self.gpu_id;
        let st = self.disable(gpu_id, hw_chid);
        if st != status::OK {
            return st;
        }
        let st = self.preempt_group(gpu_id, hw_tsg_id, true, None);
        if st != status::OK {
            let _ = self.flush_bus_checked();
            return st;
        }
        if !self.flush_bus_ok() {
            return NvStatus(0x65);
        }
        status::OK
    }

    /// Phase 2 of `_nv028267rm` UVM CE channel teardown (after runlist removal): flush runlist,
    /// snapshot channel status, unbind CCSR, and confirm bus flush.
    #[inline(never)]
    pub fn uvm_finish_unbind_ce_channel(&mut self, hw_chid: u32) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::INVALID_STATE;
        }
        let gpu_id = self.gpu_id;
        self.runlist_flush(gpu_id);
        let Some(_ch_st) = self.read_pascal_register((CCSR_BASE + 4 + 8 * u64::from(hw_chid)) as u32)
        else {
            return status::RESOURCE_LOST;
        };
        let st = self.unbind(gpu_id, hw_chid);
        if st != status::OK {
            return st;
        }
        if !self.flush_bus_ok() {
            return NvStatus(0x65);
        }
        status::OK
    }

    /// Migrates a UVM VA space's top-level page directory to UVM's externally allocated root
    /// (`nvUvmInterfaceSetPageDirectory`):
    /// - Pascal/Volta (MMU v2): copies RM's `copy_src_vram_pde3[0]` (`0..128 TB`) into `new_pde3[0]`
    ///   when targeting a VRAM root, and updates PDB + subcontext 0 in every bound channel instance.
    /// - Maxwell (MMU v1): copies any non-zero PDE entry at index `0` and in the internal GPFIFO
    ///   window `[0x1_0000_0000 .. 0x1_2000_0000)` (`32..36` for 128 KiB, `64..72` for 64 KiB),
    ///   and updates the MMU v1 PDB at `inst + 0x200..0x204`.
    /// Pre-saves every copied PDE entry and every channel instance's prior words before writing,
    /// and verifies restoration on failure so callers distinguish clean rollback
    /// (`FailedRolledBack`) from unconfirmed hardware state (`FailedUnconfirmed`).
    #[inline(never)]
    pub(crate) fn uvm_set_page_directory(
        &mut self,
        old_pde3: u64,
        old_vidmem: bool,
        copy_src_vram_pde3: u64,
        require_v2_branch: bool,
        new_pde3: u64,
        vidmem: bool,
        channel_insts: &[u64],
    ) -> SetPageDirOutcome {
        // Serialized under `nv_rs_rm_api_lock`; keeps rollback scratch off the kernel stack.
        static mut SAVED_INST_WORDS: [[u32; 4]; 256] = [[0; 4]; 256];
        // Up to 9 PDE copies on Maxwell (index 0 + 8 entries for 64 KiB GPFIFO window `64..72`).
        static mut SAVED_PDE_COPIES: [(u64, u32, u32, u32, u32); 9] = [(0, 0, 0, 0, 0); 9];

        if !self.active || self.pci.is_null() || new_pde3 == 0 {
            return SetPageDirOutcome::Ok;
        }
        let maxwell_info = match self.arch_mode {
            EngineArchMode::Maxwell(chip) => {
                if !vidmem || (old_pde3 != 0 && !old_vidmem) {
                    return SetPageDirOutcome::Unsupported;
                }
                let Some(big_shift) = self.maxwell_v1_big_page_shift() else {
                    return SetPageDirOutcome::FailedRolledBack;
                };
                let Some((gpfifo_start, gpfifo_end)) = maxwell_v1_gpfifo_pde_range(big_shift)
                else {
                    return SetPageDirOutcome::FailedRolledBack;
                };
                if !channel_insts.is_empty() && copy_src_vram_pde3 == 0 {
                    return SetPageDirOutcome::FailedRolledBack;
                }
                Some((chip, big_shift, gpfifo_start, gpfifo_end))
            }
            _ => {
                if require_v2_branch && vidmem && copy_src_vram_pde3 == 0 {
                    return SetPageDirOutcome::FailedRolledBack;
                }
                None
            }
        };
        if channel_insts.len() > 256 {
            return SetPageDirOutcome::FailedRolledBack;
        }

        let saved_pdes = unsafe { &mut *core::ptr::addr_of_mut!(SAVED_PDE_COPIES) };
        let mut copy_count = 0usize;
        let mut global_pde_copy_slot: Option<usize> = None;
        let should_copy = copy_src_vram_pde3 != 0 && vidmem && copy_src_vram_pde3 != new_pde3;
        if should_copy {
            if let Some((_, _, gpfifo_start, gpfifo_end)) = maxwell_info {
                let mut copied_gpfifo = false;
                let mut try_stage_pde = |pde_idx: u64, is_gpfifo: bool| -> bool {
                    let off = pde_idx * 8;
                    let (Some(src_lo), Some(src_hi)) = (
                        self.pramin_read32_checked(copy_src_vram_pde3 + off),
                        self.pramin_read32_checked(copy_src_vram_pde3 + off + 4),
                    ) else {
                        return false;
                    };
                    if src_lo == 0 && src_hi == 0 {
                        return true;
                    }
                    let (Some(prev_lo), Some(prev_hi)) = (
                        self.pramin_read32_checked(new_pde3 + off),
                        self.pramin_read32_checked(new_pde3 + off + 4),
                    ) else {
                        return false;
                    };
                    if copy_count >= saved_pdes.len() {
                        return false;
                    }
                    saved_pdes[copy_count] = (off, src_lo, src_hi, prev_lo, prev_hi);
                    if is_gpfifo && pde_idx == gpfifo_start {
                        global_pde_copy_slot = Some(copy_count);
                    }
                    copy_count += 1;
                    if is_gpfifo {
                        copied_gpfifo = true;
                    }
                    true
                };
                if !try_stage_pde(0, false) {
                    return SetPageDirOutcome::FailedRolledBack;
                }
                for pde_idx in gpfifo_start..gpfifo_end {
                    if !try_stage_pde(pde_idx, true) {
                        return SetPageDirOutcome::FailedRolledBack;
                    }
                }
                if !channel_insts.is_empty() && !copied_gpfifo {
                    return SetPageDirOutcome::FailedRolledBack;
                }
            } else {
                let (Some(src_lo), Some(src_hi), Some(prev_lo), Some(prev_hi)) = (
                    self.pramin_read32_checked(copy_src_vram_pde3),
                    self.pramin_read32_checked(copy_src_vram_pde3 + 4),
                    self.pramin_read32_checked(new_pde3),
                    self.pramin_read32_checked(new_pde3 + 4),
                ) else {
                    return SetPageDirOutcome::FailedRolledBack;
                };
                saved_pdes[0] = (0, src_lo, src_hi, prev_lo, prev_hi);
                copy_count = 1;
                global_pde_copy_slot = Some(0);
            }
        }

        let saved_insts = unsafe { &mut *core::ptr::addr_of_mut!(SAVED_INST_WORDS) };
        for (idx, &inst) in channel_insts.iter().enumerate() {
            if inst == 0 {
                continue;
            }
            if maxwell_info.is_some() {
                let (Some(w0), Some(w1)) = (
                    self.pramin_read32_checked(inst + 0x200),
                    self.pramin_read32_checked(inst + 0x204),
                ) else {
                    return SetPageDirOutcome::FailedRolledBack;
                };
                saved_insts[idx] = [w0, w1, 0, 0];
            } else {
                let (Some(w0), Some(w1), Some(w2), Some(w3)) = (
                    self.pramin_read32_checked(inst + 0x200),
                    self.pramin_read32_checked(inst + 0x204),
                    self.pramin_read32_checked(inst + 0x2a0),
                    self.pramin_read32_checked(inst + 0x2a4),
                ) else {
                    return SetPageDirOutcome::FailedRolledBack;
                };
                saved_insts[idx] = [w0, w1, w2, w3];
            }
        }

        let dst_was_confirmed = self.has_mapped_global_root(new_pde3);
        let mut src_confirmed_key = if global_pde_copy_slot.is_some() {
            self.confirmed_global_branch_key(copy_src_vram_pde3)
        } else {
            None
        };
        let mut mapped_src_for_dst = false;
        if let Some(global_slot) = global_pde_copy_slot {
            if dst_was_confirmed && src_confirmed_key.is_none() {
                // `new_pde3` already has confirmed global GR buffer mappings that live channels
                // rely on, while `copy_src_vram_pde3` is not confirmed populated (e.g. a fresh
                // MMU v2 VA space with a prewired `PDE3[0]` and no leaf PTEs yet, or a root
                // whose global leaves were previously installed by this driver and forgotten).
                // Verify that every leaf PTE across all 3 global buffer VA ranges is either
                // empty or already matches this driver's exact global mapping (rejecting any
                // other live translation such as a colliding GPFIFO ring), then install all 3
                // global mappings BEFORE writing `new_pde3`.
                if self.source_global_ptes_compatible(copy_src_vram_pde3) != Ok(true) {
                    return SetPageDirOutcome::FailedRolledBack;
                }
                match self.uvm_map_global_ctx_in_pde3(copy_src_vram_pde3) {
                    UvmMapOutcome::Ok => {
                        mapped_src_for_dst = self.has_mapped_global_root(copy_src_vram_pde3);
                        src_confirmed_key = self.confirmed_global_branch_key(copy_src_vram_pde3);
                        let off = saved_pdes[global_slot].0;
                        let (Some(src_lo), Some(src_hi)) = (
                            self.pramin_read32_checked(copy_src_vram_pde3 + off),
                            self.pramin_read32_checked(copy_src_vram_pde3 + off + 4),
                        ) else {
                            if mapped_src_for_dst
                                && !self.uvm_unmap_global_ctx_in_pde3(copy_src_vram_pde3)
                            {
                                return SetPageDirOutcome::FailedUnconfirmed;
                            }
                            return SetPageDirOutcome::FailedRolledBack;
                        };
                        saved_pdes[global_slot].1 = src_lo;
                        saved_pdes[global_slot].2 = src_hi;
                    }
                    UvmMapOutcome::FailedRolledBack => {
                        return SetPageDirOutcome::FailedRolledBack;
                    }
                    UvmMapOutcome::FailedUnconfirmedRollback => {
                        return SetPageDirOutcome::FailedUnconfirmed;
                    }
                }
            } else if src_confirmed_key.is_some() && !dst_was_confirmed {
                // Pre-reserve tracking capacity BEFORE any hardware writes so committing a copy
                // of a confirmed branch into an untracked `new_pde3` cannot fail to record
                // sharing under OOM.
                if !self.mapped_global_roots.iter().any(|slot| slot.root == 0)
                    && !self.mapped_global_roots.reserve_one()
                {
                    return SetPageDirOutcome::FailedRolledBack;
                }
            }
        }

        let mut written_pdes = 0usize;
        let mut written_insts = 0usize;
        let mut failed = false;

        for idx in 0..copy_count {
            let (off, src_lo, src_hi, _, _) = saved_pdes[idx];
            written_pdes = idx + 1;
            if !self.pramin_write32_checked(new_pde3 + off, src_lo)
                || !self.pramin_write32_checked(new_pde3 + off + 4, src_hi)
            {
                failed = true;
                break;
            }
        }

        let (pdb_lo, pdb_hi) = if let Some((chip, big_shift, _, _)) = maxwell_info {
            let pdb = mmu_v1::encode_inst_pdb(
                chip,
                new_pde3,
                if vidmem {
                    mmu_v1::PdeAperture::VideoMemory
                } else {
                    mmu_v1::PdeAperture::SysMemCoh
                },
                false,
                big_shift == 16,
                0,
                (1u64 << 40) - 1,
            );
            (pdb.word_200, pdb.word_204)
        } else {
            let aperture_bits: u32 = if vidmem { 0x0 } else { 0x2 };
            (
                ((new_pde3 as u32) & !0xfff) | 0xc00 | aperture_bits,
                (new_pde3 >> 32) as u32,
            )
        };
        if !failed {
            for (idx, &inst) in channel_insts.iter().enumerate() {
                if inst == 0 {
                    continue;
                }
                written_insts = idx + 1;
                let ok = if maxwell_info.is_some() {
                    self.pramin_write32_checked(inst + 0x200, pdb_lo)
                        && self.pramin_write32_checked(inst + 0x204, pdb_hi)
                } else {
                    self.pramin_write32_checked(inst + 0x200, pdb_lo)
                        && self.pramin_write32_checked(inst + 0x204, pdb_hi)
                        && self.pramin_write32_checked(inst + 0x2a0, pdb_lo)
                        && self.pramin_write32_checked(inst + 0x2a4, pdb_hi)
                };
                if !ok {
                    failed = true;
                    break;
                }
            }
        }

        if !failed {
            let bus_ok = if self.arch_mode.is_maxwell() {
                self.flush_pascal_bar1().is_ok()
            } else {
                self.flush_bus_ok()
            };
            let old_tlb_ok = !(old_pde3 != 0 && old_vidmem) || self.flush_tlb(old_pde3);
            let copy_src_tlb_ok = !(copy_src_vram_pde3 != 0
                && copy_src_vram_pde3 != old_pde3
                && copy_src_vram_pde3 != new_pde3)
                || self.flush_tlb(copy_src_vram_pde3);
            let new_tlb_ok = !vidmem || self.flush_tlb(new_pde3);
            if !bus_ok || !old_tlb_ok || !copy_src_tlb_ok || !new_tlb_ok {
                failed = true;
            }
        }

        if failed {
            let mut rollback_ok = true;
            for (idx, &inst) in channel_insts[..written_insts].iter().enumerate() {
                if inst == 0 {
                    continue;
                }
                let [w0, w1, w2, w3] = saved_insts[idx];
                let r0 = self.pramin_write32_checked(inst + 0x200, w0);
                let r1 = self.pramin_write32_checked(inst + 0x204, w1);
                let ok = if maxwell_info.is_some() {
                    r0 && r1
                } else {
                    let r2 = self.pramin_write32_checked(inst + 0x2a0, w2);
                    let r3 = self.pramin_write32_checked(inst + 0x2a4, w3);
                    r0 && r1 && r2 && r3
                };
                if !ok {
                    rollback_ok = false;
                }
            }
            let mut dst_pde_restored = true;
            for idx in 0..written_pdes {
                let (off, _, _, prev_lo, prev_hi) = saved_pdes[idx];
                let lo_ok = self.pramin_write32_checked(new_pde3 + off, prev_lo);
                let hi_ok = self.pramin_write32_checked(new_pde3 + off + 4, prev_hi);
                if !(lo_ok && hi_ok) {
                    rollback_ok = false;
                    dst_pde_restored = false;
                }
            }
            let bus_ok = if self.arch_mode.is_maxwell() {
                self.flush_pascal_bar1().is_ok()
            } else {
                self.flush_bus_ok()
            };
            if !bus_ok {
                rollback_ok = false;
            }
            let old_tlb_ok = !(old_pde3 != 0 && old_vidmem) || self.flush_tlb(old_pde3);
            let new_tlb_ok = !vidmem || self.flush_tlb(new_pde3);
            if !(old_tlb_ok && new_tlb_ok) {
                rollback_ok = false;
            }
            // Only unmap the temporarily populated source global mappings when the destination
            // PDE restore, bus flush, and destination TLB invalidation all succeeded; otherwise
            // `new_pde3` (or cached TLB entries) may still reference the source branch.
            if mapped_src_for_dst {
                if dst_pde_restored && bus_ok && new_tlb_ok {
                    if !self.uvm_unmap_global_ctx_in_pde3(copy_src_vram_pde3) {
                        rollback_ok = false;
                    }
                } else {
                    rollback_ok = false;
                }
            }
            return if rollback_ok {
                SetPageDirOutcome::FailedRolledBack
            } else {
                SetPageDirOutcome::FailedUnconfirmed
            };
        }
        // Record or refresh `new_pde3` in `mapped_global_roots` ONLY when the copied branch is
        // confirmed to hold all 3 global GR buffer mappings (including when `new_pde3` was not
        // previously tracked), so retiring `copy_src_vram_pde3` later cannot leave shared leaf
        // PTEs unprotected during `rollback_v2_globals` or `uvm_unmap_global_ctx_in_pde3`, while
        // an unpopulated directory pointer is never falsely marked confirmed.
        if global_pde_copy_slot.is_some() {
            if let Some(fallback) = src_confirmed_key {
                match self.read_global_shared_pde_key(new_pde3) {
                    Ok(Some(k)) => self.record_mapped_global_root(new_pde3, k),
                    Ok(None) => self.forget_mapped_global_root(new_pde3),
                    Err(()) => self.record_mapped_global_root(new_pde3, fallback),
                }
                if mapped_src_for_dst {
                    self.forget_mapped_global_root(copy_src_vram_pde3);
                }
            } else if dst_was_confirmed {
                self.forget_mapped_global_root(new_pde3);
            }
        }
        SetPageDirOutcome::Ok
    }

    #[inline(never)]
    fn uvm_clear_v2_ptes(&mut self, pde3: u64, va_base: u64, pages: u64) -> bool {
        use nv_rs_core::uvm::mmu_v2;
        let mut all_ok = true;
        for p in 0..pages {
            let va = va_base + p * mmu_v2::PAGE_4K;
            let (i3, i2, i1, i0, ip) = mmu_v2::va_indices_4k(va);
            let read64 = |this: &Self, addr: u64| -> Option<u64> {
                let lo = this.pramin_read32_checked(addr)?;
                let hi = this.pramin_read32_checked(addr + 4)?;
                Some(u64::from(lo) | (u64::from(hi) << 32))
            };
            let Some(e3) = read64(self, pde3 + u64::from(i3) * 8) else {
                all_ok = false;
                continue;
            };
            if (e3 & 0x6) == 0 {
                continue;
            }
            let pde2 = ((e3 >> 8) & 0x01ff_ffff) << 12;
            let Some(e2) = read64(self, pde2 + u64::from(i2) * 8) else {
                all_ok = false;
                continue;
            };
            if (e2 & 0x6) == 0 {
                continue;
            }
            let pde1 = ((e2 >> 8) & 0x01ff_ffff) << 12;
            let Some(e1) = read64(self, pde1 + u64::from(i1) * 8) else {
                all_ok = false;
                continue;
            };
            if (e1 & 0x6) == 0 {
                continue;
            }
            let pde0 = ((e1 >> 8) & 0x01ff_ffff) << 12;
            let Some(e0) = read64(self, pde0 + u64::from(i0) * 16 + 8) else {
                all_ok = false;
                continue;
            };
            if (e0 & 0x6) == 0 {
                continue;
            }
            let pt = ((e0 >> 8) & 0x01ff_ffff) << 12;
            if !self.pramin_write64_ok(pt + u64::from(ip) * 8, 0) {
                all_ok = false;
            }
        }
        all_ok
    }

    /// Verifies that every leaf PTE in `pde3` across all 3 global GR circular-buffer VA ranges
    /// (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`) is either empty or already equals this driver's
    /// exact global mapping PTE, and that any existing Maxwell small-page table can cover the
    /// requested indices. Returns `Ok(true)` if safe to populate/refresh, `Ok(false)` if any
    /// unrelated live translation overlaps or a Maxwell small-page table is too small, or
    /// `Err(())` on PRAMIN readback failure.
    #[inline(never)]
    fn source_global_ptes_compatible(&self, pde3: u64) -> Result<bool, ()> {
        use nv_rs_core::uvm::mmu_v2;
        use nv_rs_core::uvm::va_space::Protection;
        if pde3 == 0 || self.pci.is_null() {
            return Err(());
        }
        let globals = self.global_ctx_buffers_phys();
        let read64 = |addr: u64| -> Result<u64, ()> {
            let lo = self.pramin_read32_checked(addr).ok_or(())?;
            let hi = self.pramin_read32_checked(addr + 4).ok_or(())?;
            Ok(u64::from(lo) | (u64::from(hi) << 32))
        };
        if self.arch_mode.is_maxwell() {
            let Some(big_shift) = self.maxwell_v1_big_page_shift() else {
                return Err(());
            };
            let big_page = 1u64 << big_shift;
            for &(va_base, phys_base, size) in &globals {
                if va_base == 0 || phys_base == 0 || size == 0 {
                    continue;
                }
                let mut cur_pde = None;
                let pages = size.div_ceil(mmu_v2::PAGE_4K);
                for p in 0..pages {
                    let va = va_base + p * mmu_v2::PAGE_4K;
                    let Ok(walk) = mmu_v1::walk_va(va, big_shift) else {
                        return Err(());
                    };
                    let dec = match cur_pde {
                        Some((idx, d)) if idx == walk.pde_index => d,
                        _ => {
                            let raw_pde = read64(pde3 + u64::from(walk.pde_index) * 8)?;
                            let d = mmu_v1::decode_pde_multi(raw_pde);
                            cur_pde = Some((walk.pde_index, d));
                            d
                        }
                    };
                    if dec.aperture_small != mmu_v1::PdeAperture::Invalid && dec.addr_small != 0 {
                        if dec.aperture_small != mmu_v1::PdeAperture::VideoMemory {
                            return Ok(false);
                        }
                        let max_small_ptes = (1u32 << (big_shift - 2)) >> (dec.size as u32);
                        if walk.small_pte_index >= max_small_ptes {
                            return Ok(false);
                        }
                        let pte = read64(dec.addr_small + u64::from(walk.small_pte_index) * 8)?;
                        if (pte & 1) != 0 {
                            let expected = mmu_v1::encode_pte(mmu_v1::PteParams {
                                valid: true,
                                privilege: false,
                                read_only: false,
                                encrypted: false,
                                phys_addr: phys_base + p * mmu_v2::PAGE_4K,
                                peer_id: 0,
                                volatile: false,
                                aperture: mmu_v1::PteAperture::VideoMemory,
                                lock: false,
                                kind: mmu_v1::NV_MMU_PTE_KIND_PITCH,
                                comptagline: 0,
                                read_disable: false,
                                write_disable: false,
                            });
                            if pte != expected {
                                return Ok(false);
                            }
                        }
                    }
                    if dec.aperture_big != mmu_v1::PdeAperture::Invalid
                        && dec.addr_big != 0
                        && (va % big_page == 0 || p == 0)
                    {
                        if dec.aperture_big != mmu_v1::PdeAperture::VideoMemory {
                            return Ok(false);
                        }
                        let max_big_ptes = (1u32 << 10) >> (dec.size as u32);
                        if walk.big_pte_index < max_big_ptes {
                            let pte = read64(dec.addr_big + u64::from(walk.big_pte_index) * 8)?;
                            if (pte & 1) != 0 {
                                return Ok(false);
                            }
                        }
                    }
                }
            }
            return Ok(true);
        }

        for &(va_base, phys_base, size) in &globals {
            if va_base == 0 || phys_base == 0 || size == 0 {
                continue;
            }
            let pages = size / mmu_v2::PAGE_4K;
            let mut cached_pde0: Option<((u16, u16, u16), Option<u64>)> = None;
            let mut cached_pt: Option<(u16, Option<u64>)> = None;
            for p in 0..pages {
                let va = va_base + p * mmu_v2::PAGE_4K;
                let (i3, i2, i1, i0, ip) = mmu_v2::va_indices_4k(va);
                let pde0_opt = match cached_pde0 {
                    Some((k, v)) if k == (i3, i2, i1) => v,
                    _ => {
                        cached_pt = None;
                        let e3 = read64(pde3 + u64::from(i3) * 8)?;
                        let v = if (e3 & 0x6) == 0 {
                            None
                        } else if (e3 & 0x6) != 0x2 {
                            return Ok(false);
                        } else {
                            let pde2 = ((e3 >> 8) & 0x01ff_ffff) << 12;
                            let e2 = read64(pde2 + u64::from(i2) * 8)?;
                            if (e2 & 0x6) == 0 {
                                None
                            } else if (e2 & 0x6) != 0x2 {
                                return Ok(false);
                            } else {
                                let pde1 = ((e2 >> 8) & 0x01ff_ffff) << 12;
                                let e1 = read64(pde1 + u64::from(i1) * 8)?;
                                if (e1 & 0x6) == 0 {
                                    None
                                } else if (e1 & 0x6) != 0x2 {
                                    return Ok(false);
                                } else {
                                    Some(((e1 >> 8) & 0x01ff_ffff) << 12)
                                }
                            }
                        };
                        cached_pde0 = Some(((i3, i2, i1), v));
                        v
                    }
                };
                let Some(pde0) = pde0_opt else {
                    continue;
                };
                let pt_opt = match cached_pt {
                    Some((k, v)) if k == i0 => v,
                    _ => {
                        let e0_big = read64(pde0 + u64::from(i0) * 16)?;
                        if (e0_big & 0x1) != 0 || (e0_big & 0x6) != 0 {
                            return Ok(false);
                        }
                        let e0_small = read64(pde0 + u64::from(i0) * 16 + 8)?;
                        let v = if (e0_small & 0x6) == 0 {
                            None
                        } else if (e0_small & 0x6) != 0x2 {
                            return Ok(false);
                        } else {
                            Some(((e0_small >> 8) & 0x01ff_ffff) << 12)
                        };
                        cached_pt = Some((i0, v));
                        v
                    }
                };
                let Some(pt) = pt_opt else {
                    continue;
                };
                let pte = read64(pt + u64::from(ip) * 8)?;
                if (pte & 1) != 0 {
                    let expected = mmu_v2::make_pte_4k(
                        phys_base + p * mmu_v2::PAGE_4K,
                        true,
                        Protection::ReadWriteAtomic,
                        true,
                    );
                    if pte != expected {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    /// Reads the deepest shared page-table directory backing the 3 global GR circular buffers
    /// (`GOLDEN_BUNDLE_CB_VA`, `GOLDEN_PAGEPOOL_VA`, `GOLDEN_ATTRIB_CB_VA`), which all fall
    /// under a single `PDE0` on MMU v2 (`PDE3[0] -> PDE2[0] -> PDE1[8]`) or a single small page
    /// table on Maxwell MMU v1 (`PDE[walk.pde_index].addr_small`).
    #[inline(never)]
    fn read_global_shared_pde_key(&self, pde3: u64) -> Result<Option<u64>, ()> {
        use nv_rs_core::uvm::mmu_v2;
        if pde3 == 0 || self.pci.is_null() {
            return Err(());
        }
        let read64 = |addr: u64| -> Result<u64, ()> {
            let lo = self.pramin_read32_checked(addr).ok_or(())?;
            let hi = self.pramin_read32_checked(addr + 4).ok_or(())?;
            Ok(u64::from(lo) | (u64::from(hi) << 32))
        };
        if self.arch_mode.is_maxwell() {
            let Some(big_shift) = self.maxwell_v1_big_page_shift() else {
                return Err(());
            };
            let Ok(walk) = mmu_v1::walk_va(GOLDEN_BUNDLE_CB_VA, big_shift) else {
                return Err(());
            };
            let raw_pde = read64(pde3 + u64::from(walk.pde_index) * 8)?;
            let dec = mmu_v1::decode_pde_multi(raw_pde);
            if dec.aperture_small == mmu_v1::PdeAperture::VideoMemory && dec.addr_small != 0 {
                return Ok(Some(dec.addr_small));
            }
            return Ok(None);
        }
        let (i3, i2, i1, _, _) = mmu_v2::va_indices_4k(GOLDEN_BUNDLE_CB_VA);
        let e3 = read64(pde3 + u64::from(i3) * 8)?;
        if (e3 & 0x6) == 0 {
            return Ok(None);
        }
        let pde2 = ((e3 >> 8) & 0x01ff_ffff) << 12;
        let e2 = read64(pde2 + u64::from(i2) * 8)?;
        if (e2 & 0x6) == 0 {
            return Ok(None);
        }
        let pde1 = ((e2 >> 8) & 0x01ff_ffff) << 12;
        let e1 = read64(pde1 + u64::from(i1) * 8)?;
        if (e1 & 0x6) == 0 {
            return Ok(None);
        }
        let pde0 = ((e1 >> 8) & 0x01ff_ffff) << 12;
        Ok((pde0 != 0).then_some(pde0))
    }

    fn global_pde_shared_with_other_root(&self, pde3: u64, key: u64) -> bool {
        key != 0
            && self
                .mapped_global_roots
                .iter()
                .any(|slot| slot.root != 0 && slot.root != pde3 && slot.shared_pde_key == key)
    }

    fn has_other_unknown_global_root(&self, pde3: u64) -> bool {
        self.mapped_global_roots
            .iter()
            .any(|slot| slot.root != 0 && slot.root != pde3 && slot.shared_pde_key == 0)
    }

    fn mapped_global_root_key(&self, pde3: u64) -> Option<u64> {
        if pde3 == 0 {
            return None;
        }
        self.mapped_global_roots
            .iter()
            .find(|slot| slot.root == pde3)
            .map(|slot| slot.shared_pde_key)
    }

    /// Returns `Some(key)` when `pde3`'s global-buffer directory branch is confirmed to contain
    /// all 3 global GR circular-buffer leaf mappings — either because `pde3` itself is tracked
    /// in `mapped_global_roots` (`key` may be `0` if unknown) or because its lower shared
    /// directory matches another confirmed root in `mapped_global_roots`.
    #[inline(never)]
    fn confirmed_global_branch_key(&self, pde3: u64) -> Option<u64> {
        if pde3 == 0 {
            return None;
        }
        if let Some(k) = self.mapped_global_root_key(pde3) {
            return Some(k);
        }
        match self.read_global_shared_pde_key(pde3) {
            Ok(Some(k)) if self.global_pde_shared_with_other_root(pde3, k) => Some(k),
            _ => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn test_rollback_v2_globals(
        &mut self,
        pde3: u64,
        completed_idx: usize,
        partial_va: u64,
        partial_pages: u64,
    ) -> UvmMapOutcome {
        let globals = self.global_ctx_buffers_phys();
        self.rollback_v2_globals(pde3, &globals, completed_idx, partial_va, partial_pages)
    }

    #[inline(never)]
    fn rollback_v2_globals(
        &mut self,
        pde3: u64,
        globals: &[(u64, u64, u64); 3],
        completed_idx: usize,
        partial_va: u64,
        partial_pages: u64,
    ) -> UvmMapOutcome {
        use nv_rs_core::uvm::mmu_v2;
        if self
            .mapped_global_roots
            .iter()
            .any(|slot| slot.root != 0 && slot.root != pde3)
        {
            match self.read_global_shared_pde_key(pde3) {
                Ok(Some(k)) if self.global_pde_shared_with_other_root(pde3, k) => {
                    return if self.flush_tlb(pde3) {
                        UvmMapOutcome::FailedRolledBack
                    } else {
                        UvmMapOutcome::FailedUnconfirmedRollback
                    };
                }
                Ok(Some(_)) if self.has_other_unknown_global_root(pde3) => {
                    // Another live root has an unknown shared PDE key; preserve leaf
                    // mappings conservatively rather than clearing potentially shared PTEs.
                    return UvmMapOutcome::FailedUnconfirmedRollback;
                }
                Ok(None) if completed_idx > 0 || partial_pages > 0 => {
                    return UvmMapOutcome::FailedUnconfirmedRollback;
                }
                Err(()) => return UvmMapOutcome::FailedUnconfirmedRollback,
                _ => {}
            }
        }
        let mut all_cleared = true;
        if partial_pages > 0 && partial_va != 0 {
            if !self.uvm_clear_v2_ptes(pde3, partial_va, partial_pages) {
                all_cleared = false;
            }
        }
        for &(prev_va, prev_phys, prev_sz) in &globals[..completed_idx] {
            if prev_va != 0 && prev_phys != 0 && prev_sz != 0 {
                if !self.uvm_clear_v2_ptes(pde3, prev_va, prev_sz / mmu_v2::PAGE_4K) {
                    all_cleared = false;
                }
            }
        }
        let bus_ok = self.flush_bus_ok();
        let flushed = self.flush_tlb(pde3);
        if all_cleared && bus_ok && flushed {
            UvmMapOutcome::FailedRolledBack
        } else {
            UvmMapOutcome::FailedUnconfirmedRollback
        }
    }

    /// Maps the 3 global GR circular buffers (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`)
    /// referenced by the saved golden context image into a VRAM page directory (`pde3`),
    /// dispatching MMU v1 on Maxwell and MMU v2 on Pascal/Volta without clobbering existing
    /// entries, then flushes the bus and invalidates the MMU TLB.
    #[inline(never)]
    #[must_use]
    pub fn uvm_map_global_ctx_in_pde3(&mut self, pde3: u64) -> UvmMapOutcome {
        use nv_rs_core::uvm::mmu_v2;
        use nv_rs_core::uvm::va_space::Protection;

        if !self.active || self.pci.is_null() || pde3 == 0 {
            return UvmMapOutcome::FailedRolledBack;
        }
        let globals = self.global_ctx_buffers_phys();
        if globals
            .iter()
            .all(|&(va_base, phys_base, size)| va_base == 0 || phys_base == 0 || size == 0)
        {
            return UvmMapOutcome::Ok;
        }
        if self.mapped_global_roots.iter().any(|slot| slot.root == pde3) {
            return UvmMapOutcome::Ok;
        }
        if !self.mapped_global_roots.iter().any(|slot| slot.root == 0)
            && !self.mapped_global_roots.reserve_one()
        {
            return UvmMapOutcome::FailedRolledBack;
        }
        match self.read_global_shared_pde_key(pde3) {
            Ok(Some(shared_key)) if self.global_pde_shared_with_other_root(pde3, shared_key) => {
                // Another live root already mapped all 3 global GR buffers into this shared
                // lower directory (for example after `uvm_set_page_directory` copied `PDE3[0]`).
                // Reuse the existing leaf mappings without rewriting them and invalidate TLB.
                if !self.flush_tlb(pde3) {
                    return UvmMapOutcome::FailedRolledBack;
                }
                self.record_mapped_global_root(pde3, shared_key);
                return UvmMapOutcome::Ok;
            }
            Err(()) => return UvmMapOutcome::FailedRolledBack,
            _ => {}
        }
        if self.arch_mode.is_maxwell() {
            for (idx, &(va_base, phys_base, size)) in globals.iter().enumerate() {
                if va_base == 0 || phys_base == 0 || size == 0 {
                    continue;
                }
                match self.uvm_map_v1_range_no_flush(pde3, va_base, phys_base, size, true) {
                    UvmMapOutcome::Ok => {}
                    err => {
                        let mut confirmed = err == UvmMapOutcome::FailedRolledBack;
                        for &(prev_va, prev_phys, prev_sz) in &globals[..idx] {
                            if prev_va != 0 && prev_phys != 0 && prev_sz != 0 {
                                if !self.uvm_unmap_v1_range(pde3, prev_va, prev_sz) {
                                    confirmed = false;
                                }
                            }
                        }
                        if !self.flush_tlb(pde3) {
                            confirmed = false;
                        }
                        return if confirmed {
                            UvmMapOutcome::FailedRolledBack
                        } else {
                            UvmMapOutcome::FailedUnconfirmedRollback
                        };
                    }
                }
            }
            let shared_key = match self.read_global_shared_pde_key(pde3) {
                Ok(Some(k)) => Some(k),
                _ => None,
            };
            if shared_key.is_none() || !self.flush_tlb(pde3) {
                let mut confirmed = true;
                for &(va_base, phys_base, size) in &globals {
                    if va_base != 0 && phys_base != 0 && size != 0 {
                        if !self.uvm_unmap_v1_range(pde3, va_base, size) {
                            confirmed = false;
                        }
                    }
                }
                if !self.flush_tlb(pde3) {
                    confirmed = false;
                }
                return if confirmed {
                    UvmMapOutcome::FailedRolledBack
                } else {
                    UvmMapOutcome::FailedUnconfirmedRollback
                };
            }
            self.record_mapped_global_root(pde3, shared_key.unwrap_or(0));
            return UvmMapOutcome::Ok;
        }
        let mut mapped_pde0 = 0u64;
        for (idx, &(va_base, phys_base, size)) in globals.iter().enumerate() {
            if va_base == 0 || phys_base == 0 || size == 0 {
                continue;
            }
            let pages = size / mmu_v2::PAGE_4K;
            for p in 0..pages {
                let va = va_base + p * mmu_v2::PAGE_4K;
                let phys = phys_base + p * mmu_v2::PAGE_4K;
                let (i3, i2, i1, i0, ip) = mmu_v2::va_indices_4k(va);

                let e3_addr = pde3 + u64::from(i3) * 8;
                let (Some(e3_lo), Some(e3_hi)) = (
                    self.pramin_read32_checked(e3_addr),
                    self.pramin_read32_checked(e3_addr + 4),
                ) else {
                    return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                };
                let e3 = u64::from(e3_lo) | (u64::from(e3_hi) << 32);
                let pde2 = if (e3 & 0x6) == 0 {
                    let Some(pg) = self.alloc_vram(0x1000, 0x1000) else {
                        return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                    };
                    if !self.pramin_zero_ok(pg, 0x1000) {
                        return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                    }
                    if !self.pramin_write64_ok(e3_addr, mmu_v2::make_single_pde(pg, true)) {
                        let restored = self.pramin_write64_ok(e3_addr, e3);
                        let rb = self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                        return if restored && rb == UvmMapOutcome::FailedRolledBack {
                            UvmMapOutcome::FailedRolledBack
                        } else {
                            UvmMapOutcome::FailedUnconfirmedRollback
                        };
                    }
                    pg
                } else {
                    ((e3 >> 8) & 0x01ff_ffff) << 12
                };

                let e2_addr = pde2 + u64::from(i2) * 8;
                let (Some(e2_lo), Some(e2_hi)) = (
                    self.pramin_read32_checked(e2_addr),
                    self.pramin_read32_checked(e2_addr + 4),
                ) else {
                    return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                };
                let e2 = u64::from(e2_lo) | (u64::from(e2_hi) << 32);
                let pde1 = if (e2 & 0x6) == 0 {
                    let Some(pg) = self.alloc_vram(0x1000, 0x1000) else {
                        return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                    };
                    if !self.pramin_zero_ok(pg, 0x1000) {
                        return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                    }
                    if !self.pramin_write64_ok(e2_addr, mmu_v2::make_single_pde(pg, true)) {
                        let restored = self.pramin_write64_ok(e2_addr, e2);
                        let rb = self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                        return if restored && rb == UvmMapOutcome::FailedRolledBack {
                            UvmMapOutcome::FailedRolledBack
                        } else {
                            UvmMapOutcome::FailedUnconfirmedRollback
                        };
                    }
                    pg
                } else {
                    ((e2 >> 8) & 0x01ff_ffff) << 12
                };

                let e1_addr = pde1 + u64::from(i1) * 8;
                let (Some(e1_lo), Some(e1_hi)) = (
                    self.pramin_read32_checked(e1_addr),
                    self.pramin_read32_checked(e1_addr + 4),
                ) else {
                    return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                };
                let e1 = u64::from(e1_lo) | (u64::from(e1_hi) << 32);
                let pde0 = if (e1 & 0x6) == 0 {
                    let Some(pg) = self.alloc_vram(0x1000, 0x1000) else {
                        return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                    };
                    if !self.pramin_zero_ok(pg, 0x1000) {
                        return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                    }
                    if !self.pramin_write64_ok(e1_addr, mmu_v2::make_single_pde(pg, true)) {
                        let restored = self.pramin_write64_ok(e1_addr, e1);
                        let rb = self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                        return if restored && rb == UvmMapOutcome::FailedRolledBack {
                            UvmMapOutcome::FailedRolledBack
                        } else {
                            UvmMapOutcome::FailedUnconfirmedRollback
                        };
                    }
                    pg
                } else {
                    ((e1 >> 8) & 0x01ff_ffff) << 12
                };
                if mapped_pde0 == 0 {
                    mapped_pde0 = pde0;
                }

                let e0_small_addr = pde0 + u64::from(i0) * 16 + 8;
                let (Some(e0_lo), Some(e0_hi)) = (
                    self.pramin_read32_checked(e0_small_addr),
                    self.pramin_read32_checked(e0_small_addr + 4),
                ) else {
                    return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                };
                let e0 = u64::from(e0_lo) | (u64::from(e0_hi) << 32);
                let pt = if (e0 & 0x6) == 0 {
                    let Some(pg) = self.alloc_vram(0x1000, 0x1000) else {
                        return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                    };
                    if !self.pramin_zero_ok(pg, 0x1000) {
                        return self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                    }
                    if !self.pramin_write64_ok(
                        e0_small_addr,
                        mmu_v2::make_dual_pde_small(pg, true),
                    ) {
                        let restored = self.pramin_write64_ok(e0_small_addr, e0);
                        let rb = self.rollback_v2_globals(pde3, &globals, idx, va_base, p);
                        return if restored && rb == UvmMapOutcome::FailedRolledBack {
                            UvmMapOutcome::FailedRolledBack
                        } else {
                            UvmMapOutcome::FailedUnconfirmedRollback
                        };
                    }
                    pg
                } else {
                    ((e0 >> 8) & 0x01ff_ffff) << 12
                };

                let pte = mmu_v2::make_pte_4k(phys, true, Protection::ReadWriteAtomic, true);
                if !self.pramin_write64_ok(pt + u64::from(ip) * 8, pte) {
                    return self.rollback_v2_globals(pde3, &globals, idx, va_base, p + 1);
                }
            }
        }
        if !self.flush_bus_ok() || !self.flush_tlb(pde3) {
            return self.rollback_v2_globals(pde3, &globals, globals.len(), 0, 0);
        }
        self.record_mapped_global_root(pde3, mapped_pde0);
        UvmMapOutcome::Ok
    }

    fn record_mapped_global_root(&mut self, pde3: u64, shared_pde_key: u64) {
        if pde3 == 0 {
            return;
        }
        for slot in self.mapped_global_roots.iter_mut() {
            if slot.root == pde3 {
                slot.shared_pde_key = shared_pde_key;
                return;
            }
        }
        for slot in self.mapped_global_roots.iter_mut() {
            if slot.root == 0 {
                slot.root = pde3;
                slot.shared_pde_key = shared_pde_key;
                return;
            }
        }
        let _ = self.mapped_global_roots.push(MappedGlobalRoot {
            root: pde3,
            shared_pde_key,
        });
    }

    /// Returns `true` when `pde3` is already recorded as holding global GR circular-buffer mappings.
    pub fn has_mapped_global_root(&self, pde3: u64) -> bool {
        pde3 != 0
            && self
                .mapped_global_roots
                .iter()
                .any(|slot| slot.root == pde3)
    }

    /// Removes `pde3` from the confirmed global-buffer root cache when a VA space tears down
    /// or switches page directories so a recycled VRAM address cannot skip mapping.
    pub fn forget_mapped_global_root(&mut self, pde3: u64) {
        if pde3 == 0 {
            return;
        }
        for slot in self.mapped_global_roots.iter_mut() {
            if slot.root == pde3 {
                slot.root = 0;
                slot.shared_pde_key = 0;
            }
        }
    }

    /// Unmaps the 3 global GR circular buffers from `pde3`, flushes the MMU TLB, and clears
    /// `pde3` from `mapped_global_roots` (used to undo a newly-installed mapping if channel
    /// promotion subsequently fails in `bind_channel_resources`). If another live root still
    /// shares the same lower global-buffer directory (e.g. a v2 page-directory switch that
    /// copied `PDE3[0]`), preserves the shared leaf PTEs and only invalidates `pde3`'s TLB.
    #[inline(never)]
    pub fn uvm_unmap_global_ctx_in_pde3(&mut self, pde3: u64) -> bool {
        use nv_rs_core::uvm::mmu_v2;

        let recorded_key = self.mapped_global_root_key(pde3);
        self.forget_mapped_global_root(pde3);
        if !self.active || self.pci.is_null() || pde3 == 0 {
            return false;
        }
        let has_other_live = self.mapped_global_roots.iter().any(|slot| slot.root != 0);
        if has_other_live {
            let has_unknown_other = self.has_other_unknown_global_root(pde3);
            let shared_key = match recorded_key {
                Some(k) if k != 0 => Ok(Some(k)),
                _ => self.read_global_shared_pde_key(pde3),
            };
            match shared_key {
                Ok(Some(k)) if self.global_pde_shared_with_other_root(pde3, k) => {
                    return self.flush_tlb(pde3);
                }
                Err(()) => {
                    // Cannot confirm whether `pde3` shares leaf tables with another live root;
                    // refuse to clear potentially shared PTEs.
                    return false;
                }
                _ if has_unknown_other => {
                    // Another live root has an unknown shared PDE key; refuse to clear
                    // potentially shared leaf PTEs.
                    return false;
                }
                _ => {}
            }
        }
        let globals = self.global_ctx_buffers_phys();
        let mut all_cleared = true;
        if self.arch_mode.is_maxwell() {
            for &(va_base, phys_base, size) in &globals {
                if va_base != 0 && phys_base != 0 && size != 0 {
                    if !self.uvm_unmap_v1_range(pde3, va_base, size) {
                        all_cleared = false;
                    }
                }
            }
        } else {
            for &(va_base, phys_base, size) in &globals {
                if va_base != 0 && phys_base != 0 && size != 0 {
                    if !self.uvm_clear_v2_ptes(pde3, va_base, size / mmu_v2::PAGE_4K) {
                        all_cleared = false;
                    }
                }
            }
            if !self.flush_bus_ok() {
                all_cleared = false;
            }
        }
        let flushed = self.flush_tlb(pde3);
        all_cleared && flushed
    }

    /// Builds a real 5-level GV100 V2 page directory in VRAM mapping `ctx_vram`
    /// and the global GR circular buffers (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`),
    /// commits the PDB + subcontext table + `NV_RAMIN_ENGINE_WFI_PTR` (`MODE_VIRTUAL = 4`)
    /// + `RAMFC + 0xac = 0x3_0000` into `scratch_inst`, and invalidates the MMU TLB.
    fn setup_golden_instance_block(
        &mut self,
        scratch_inst: u64,
        ctx_vram: u64,
        ctx_size: u64,
    ) -> Option<nv_rs_core::gpu::gr_golden::GlobalCtxBuffers> {
        let pde3 = self.alloc_vram(0x1000, 0x1000)?;
        let pde2 = self.alloc_vram(0x1000, 0x1000)?;
        let pde1 = self.alloc_vram(0x1000, 0x1000)?;
        let pde0 = self.alloc_vram(0x2000, 0x1000)?;
        self.pramin_zero(pde3, 0x1000);
        self.pramin_zero(pde2, 0x1000);
        self.pramin_zero(pde1, 0x1000);
        self.pramin_zero(pde0, 0x2000);

        let pde3_idx = (GOLDEN_CTX_VA >> 47) & 0x3;
        let pde2_idx = (GOLDEN_CTX_VA >> 38) & 0x1ff;
        let pde1_idx = (GOLDEN_CTX_VA >> 29) & 0x1ff;

        // V2 PDE entry in VID_MEM: ((child_phys >> 12) << 8) | 2 (matches bar1_setup.rs).
        self.pramin_write64(pde3 + pde3_idx * 8, ((pde2 >> 12) << 8) | 2);
        self.pramin_write64(pde2 + pde2_idx * 8, ((pde1 >> 12) << 8) | 2);
        self.pramin_write64(pde1 + pde1_idx * 8, ((pde0 >> 12) << 8) | 2);

        // Allocate VRAM for BUNDLE_CB (12 KiB), PAGEPOOL (128 KiB), ATTRIBUTE_CB (~9.5 MiB).
        let bundle_phys = self.alloc_vram(u64::from(GOLDEN_BUNDLE_CB_SIZE), 0x1000)?;
        self.pramin_zero(bundle_phys, u64::from(GOLDEN_BUNDLE_CB_SIZE));
        let pagepool_phys = self.alloc_vram(GOLDEN_PAGEPOOL_SIZE, 0x1000)?;
        self.pramin_zero(pagepool_phys, GOLDEN_PAGEPOOL_SIZE);
        let attrib_bytes = u64::from(GOLDEN_ATTRIB_CB_SIZE).div_ceil(0x1000) * 0x1000;
        let attrib_phys = self.alloc_vram(attrib_bytes, 0x1000)?;
        self.bundle_cb_phys = bundle_phys;
        self.pagepool_phys = pagepool_phys;
        self.attrib_cb_phys = attrib_phys;
        self.attrib_cb_size = GOLDEN_ATTRIB_CB_SIZE;

        self.map_v2_range_in_pde0(pde0, GOLDEN_CTX_VA, ctx_vram, ctx_size)?;
        self.map_v2_range_in_pde0(
            pde0,
            GOLDEN_BUNDLE_CB_VA,
            bundle_phys,
            u64::from(GOLDEN_BUNDLE_CB_SIZE),
        )?;
        self.map_v2_range_in_pde0(
            pde0,
            GOLDEN_PAGEPOOL_VA,
            pagepool_phys,
            GOLDEN_PAGEPOOL_SIZE,
        )?;
        self.map_v2_range_in_pde0(pde0, GOLDEN_ATTRIB_CB_VA, attrib_phys, attrib_bytes)?;

        // Instance block (`_nv040832rm` + `_nv019334rm` / `_nv027693rm`).
        let pdb_lo = ((pde3 as u32) & !0xfff) | 0xc00;
        let pdb_hi = (pde3 >> 32) as u32;
        self.pramin_write32(scratch_inst + 0x200, pdb_lo);
        self.pramin_write32(scratch_inst + 0x204, pdb_hi);
        self.pramin_write32(scratch_inst + 0x208, 0xffff_ffff);
        self.pramin_write32(scratch_inst + 0x20c, 0x0001_ffff);

        let wfi_lo = ((GOLDEN_CTX_VA as u32) & !0xfff) | 0x4;
        let wfi_hi = ((GOLDEN_CTX_VA >> 32) as u32) & 0xff;
        self.pramin_write32(scratch_inst + 0x210, wfi_lo);
        self.pramin_write32(scratch_inst + 0x214, wfi_hi);

        self.pramin_write32(scratch_inst + 0x298, 0x3);
        self.pramin_write32(scratch_inst + 0x29c, 0);
        for sc in 0..64u64 {
            let off = 0x2a0 + sc * 16;
            if sc < 2 {
                self.pramin_write32(scratch_inst + off, pdb_lo);
                self.pramin_write32(scratch_inst + off + 4, pdb_hi);
            } else {
                self.pramin_write32(scratch_inst + off, 1);
                self.pramin_write32(scratch_inst + off + 4, 1);
            }
        }
        self.pramin_write32(scratch_inst + 0xac, 0x3_0000);
        self.flush_bus();

        // Invalidate MMU TLB for this PDB (`bar1_setup.rs` INVALIDATE_ENTRIES = 0x8000_00c5).
        self.wr32(MMU_INVALIDATE_PDB_REG, ((pde3 >> 12) as u32) << 4);
        self.wr32(MMU_INVALIDATE_UPPER_REG, 0);
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00c5);
        for _ in 0..10_000 {
            let v = self.rd32(MMU_INVALIDATE_REG);
            if v == u32::MAX || v & 0x8000_0000 == 0 {
                break;
            }
        }
        self.flush_bus();
        Some(nv_rs_core::gpu::gr_golden::GlobalCtxBuffers {
            bundle_cb_va: GOLDEN_BUNDLE_CB_VA,
            bundle_cb_size: GOLDEN_BUNDLE_CB_SIZE,
            pagepool_va: GOLDEN_PAGEPOOL_VA,
            attrib_cb_va: GOLDEN_ATTRIB_CB_VA,
            attrib_cb_size: GOLDEN_ATTRIB_CB_SIZE,
        })
    }

    /// Builds a 2-level Maxwell MMU v1 page directory in VRAM mapping `ctx_vram`
    /// and the GM107 global GR circular buffers (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`),
    /// commits the v1 PDB (`_nv040835rm`), 40-bit VA limit (`_nv040839rm`),
    /// `NV_RAMIN_ENGINE_WFI_PTR` (`MODE_VIRTUAL = 4`), and `RAMFC + 0xac = 0x3_0000`
    /// into `scratch_inst`, and invalidates the MMU TLB.
    #[inline(never)]
    fn setup_golden_instance_block_v1(
        &mut self,
        scratch_inst: u64,
        ctx_vram: u64,
        ctx_size: u64,
    ) -> Option<nv_rs_core::gpu::gr_golden::GlobalCtxBuffers> {
        const GM107_ATTRIB_CB_SIZE: u32 = 0x20_0000; // 2 MiB (>= 0x13_f800 for 4-5 TPC GM107)
        // Reject oversized FECS context sizes before allocating VRAM or writing PTEs so
        // the context range [GOLDEN_CTX_VA ..) never overlaps GOLDEN_ATTRIB_CB_VA.
        const GOLDEN_CTX_MAX: u64 = GOLDEN_ATTRIB_CB_VA - GOLDEN_CTX_VA;
        let ctx_rounded = ctx_size.checked_add(0xfff).map(|n| n & !0xfff)?;
        if ctx_rounded == 0 || ctx_rounded > GOLDEN_CTX_MAX {
            return None;
        }

        let big_shift = self.maxwell_v1_big_page_shift()?;
        let pde_shift = big_shift + 10;
        let root_slots = 1u64 << (40 - pde_shift);
        let root_bytes = root_slots * 8;
        // All 4 GOLDEN_* VAs sit in [0x1_0000_0000 .. 0x1_0200_0000) (32 MiB span inside one PDE):
        // 128K mode (128 MiB/PDE) -> Quarter (32 MiB = 8192 PTEs = 64 KiB);
        //  64K mode ( 64 MiB/PDE) -> Half    (32 MiB = 8192 PTEs = 64 KiB).
        let pde_size = if big_shift == 17 {
            mmu_v1::PdeSize::Quarter
        } else {
            mmu_v1::PdeSize::Half
        };
        let pt_bytes = 8192u64 * 8;

        let root_vram = self.alloc_vram(root_bytes, 0x1000)?;
        let pt_vram = self.alloc_vram(pt_bytes, 0x1000)?;
        if !self.pramin_zero_ok(root_vram, root_bytes)
            || !self.pramin_zero_ok(pt_vram, pt_bytes)
        {
            return None;
        }

        let pde_idx = GOLDEN_BUNDLE_CB_VA >> pde_shift;
        let pde = mmu_v1::encode_pde_multi(mmu_v1::PdeMultiParams {
            aperture_big: mmu_v1::PdeAperture::Invalid,
            size: pde_size,
            addr_big: 0,
            vol_big: false,
            aperture_small: mmu_v1::PdeAperture::VideoMemory,
            vol_small: false,
            addr_small: pt_vram,
        });
        if !self.pramin_write64_ok(root_vram + pde_idx * 8, pde) {
            return None;
        }

        let bundle_phys = self.alloc_vram(u64::from(GOLDEN_BUNDLE_CB_SIZE), 0x1000)?;
        if !self.pramin_zero_ok(bundle_phys, u64::from(GOLDEN_BUNDLE_CB_SIZE)) {
            return None;
        }
        let pagepool_phys = self.alloc_vram(GOLDEN_PAGEPOOL_SIZE, 0x1000)?;
        if !self.pramin_zero_ok(pagepool_phys, GOLDEN_PAGEPOOL_SIZE) {
            return None;
        }
        let attrib_bytes = u64::from(GM107_ATTRIB_CB_SIZE);
        let attrib_phys = self.alloc_vram(attrib_bytes, 0x1000)?;
        if !self.pramin_zero_ok(attrib_phys, attrib_bytes) {
            return None;
        }

        let pde_base_va = pde_idx << pde_shift;
        let ranges = [
            (GOLDEN_CTX_VA, ctx_vram, ctx_rounded),
            (
                GOLDEN_BUNDLE_CB_VA,
                bundle_phys,
                u64::from(GOLDEN_BUNDLE_CB_SIZE),
            ),
            (GOLDEN_PAGEPOOL_VA, pagepool_phys, GOLDEN_PAGEPOOL_SIZE),
            (GOLDEN_ATTRIB_CB_VA, attrib_phys, attrib_bytes),
        ];
        for (va_start, phys_start, bytes) in ranges {
            let pages = bytes.div_ceil(0x1000);
            for p in 0..pages {
                let va = va_start + p * 0x1000;
                let slot = (va.checked_sub(pde_base_va)?) >> 12;
                if slot >= 8192 {
                    return None;
                }
                let pte = mmu_v1::encode_pte(mmu_v1::PteParams {
                    valid: true,
                    privilege: false,
                    read_only: false,
                    encrypted: false,
                    phys_addr: phys_start + p * 0x1000,
                    peer_id: 0,
                    volatile: true,
                    aperture: mmu_v1::PteAperture::VideoMemory,
                    lock: false,
                    kind: 0,
                    comptagline: 0,
                    read_disable: false,
                    write_disable: false,
                });
                if !self.pramin_write64_ok(pt_vram + slot * 8, pte) {
                    return None;
                }
            }
        }

        let chip = match self.arch_mode {
            EngineArchMode::Maxwell(id) => id,
            _ => ChipId::Gm107,
        };
        let pdb = mmu_v1::encode_inst_pdb(
            chip,
            root_vram,
            mmu_v1::PdeAperture::VideoMemory,
            false,
            big_shift == 16,
            0,
            (1u64 << 40) - 1,
        );
        let wfi_lo = ((GOLDEN_CTX_VA as u32) & !0xfff) | 0x4;
        let wfi_hi = ((GOLDEN_CTX_VA >> 32) as u32) & 0xff;
        if !self.pramin_write32_checked(scratch_inst + 0x200, pdb.word_200)
            || !self.pramin_write32_checked(scratch_inst + 0x204, pdb.word_204)
            || !self.pramin_write64_ok(scratch_inst + 0x208, pdb.va_limit_208)
            || !self.pramin_write32_checked(scratch_inst + 0x210, wfi_lo)
            || !self.pramin_write32_checked(scratch_inst + 0x214, wfi_hi)
            || !self.pramin_write32_checked(scratch_inst + 0xac, 0x3_0000)
            || !self.flush_bus_ok()
        {
            return None;
        }

        // Publish VRAM-backed Maxwell MMU v1 PDB (`_nv040940rm` + `_nv040663rm`).
        if self.wait_pascal_mmu(0x00ff_0000).is_err() {
            return None;
        }
        let ops = mmu_v1::encode_tlb_invalidate_mmio(mmu_v1::TlbInvalidateParams {
            pdb_phys: root_vram,
            pdb_is_sysmem: false,
            all_va: true,
            all_pdb: true,
            hubtlb_only: false,
            sys_membar: true,
            ack_type: 1,
        });
        for op in ops {
            match op {
                MmioOp::Write32 { reg, val } => {
                    if self.write_pascal_register(u64::from(reg), val).is_err() {
                        return None;
                    }
                }
                MmioOp::Poll32 { reg, mask, expect } => {
                    if !self.poll_legacy_mmio_checked(reg, mask, expect) {
                        return None;
                    }
                }
                _ => {
                    self.exec_legacy_mmio(op);
                }
            }
        }
        if self.flush_pascal_bar1().is_err() {
            return None;
        }

        self.bundle_cb_phys = bundle_phys;
        self.pagepool_phys = pagepool_phys;
        self.attrib_cb_phys = attrib_phys;
        self.attrib_cb_size = GM107_ATTRIB_CB_SIZE;

        Some(nv_rs_core::gpu::gr_golden::GlobalCtxBuffers {
            bundle_cb_va: GOLDEN_BUNDLE_CB_VA,
            bundle_cb_size: GOLDEN_BUNDLE_CB_SIZE,
            pagepool_va: GOLDEN_PAGEPOOL_VA,
            attrib_cb_va: GOLDEN_ATTRIB_CB_VA,
            attrib_cb_size: GM107_ATTRIB_CB_SIZE,
        })
    }

    fn flush_bus_checked(&self) -> Result<(), NvStatus> {
        self.pci_write32_checked(BUS_FLUSH_REG, 1)?;
        for _ in 0..10_000 {
            let v = self.pci_read32_checked(BUS_FLUSH_REG)?;
            if v == u32::MAX || (v & 0xfff0_0000) == 0xbad0_0000 {
                return Err(status::INVALID_STATE);
            }
            if v & 1 == 0 {
                return Ok(());
            }
        }
        Err(status::TIMEOUT)
    }

    fn flush_bus(&self) {
        let _ = self.flush_bus_checked();
    }

    fn flush_bus_ok(&self) -> bool {
        self.flush_bus_checked().is_ok()
    }

    /// W1C-clears any pending PBDMA (`0x40108`/`0x40148`), PFIFO (`0x2100`), and HUB
    /// MMU fault (`0x100e60`/`0x259c`) interrupt bits so subsequent runlists and unload
    /// see a clean PFIFO state.
    #[inline(never)]
    fn clear_pfifo_pbdma_intrs(&self) {
        if self.pci.is_null() {
            return;
        }
        for p in 0..14u64 {
            let i0 = self.rd32(0x4_0108 + p * 0x2000);
            if i0 == u32::MAX {
                return;
            }
            if i0 != 0 {
                self.wr32(0x4_0108 + p * 0x2000, i0);
            }
            let i1 = self.rd32(0x4_0148 + p * 0x2000);
            if i1 == u32::MAX {
                return;
            }
            if i1 != 0 {
                self.wr32(0x4_0148 + p * 0x2000, i1);
            }
        }
        let intr = self.rd32(0x2100);
        if intr == u32::MAX {
            return;
        }
        if intr != 0 {
            self.wr32(0x2100, intr);
        }
        let fstat = self.rd32(0x10_0e60);
        if fstat != 0 && fstat != u32::MAX {
            self.wr32(0x10_0e60, 0x8000_0000);
        }
        let fid = self.rd32(0x259c);
        if fid != 0 && fid != u32::MAX {
            self.wr32(0x259c, fid);
        }
        self.flush_bus();
    }

    /// Activates the live engine for `gpu_id` with a live PCI lease, FECS context sizes,
    /// and netlist golden-context regions. Populates `gr_ctx_vram` with a FECS-saved
    /// golden GR context image before exposing the GPU to userspace.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn activate(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        main_ctx_size: u64,
        bar1_base: u64,
        vram_usable: u64,
        golden: &nv_rs_core::gpu::gr_golden::GoldenRegions<'_>,
        runlists: &dyn RunlistOwner,
    ) {
        self.gpu_id = gpu_id;
        self.pci = pci;
        self.owner_pci_token = pci as usize;
        self.removed_teardown_io = false;
        self.arch_mode = EngineArchMode::VoltaGv100;
        let mut hw_pce_key = 0u64;
        for i in 0..9u64 {
            hw_pce_key |= u64::from(self.rd32(0x10_4040 + i * 4) & 0xf) << (i * 4);
        }
        self.ce_pce2lce_key = hw_pce_key;
        self.reset_mig_and_pmu_defaults(false);
        self.bar1_identity_base = bar1_base;
        let (vram_cursor, vram_floor, _) = gv100_vram_window(vram_usable);
        self.vram_cursor = vram_cursor;
        self.vram_floor = vram_floor;
        self.disarm_pgraph_irq();
        self.used_runlists = 0;
        self.tracked_tsgs.clear_and_free();
        self.tracked_channels.clear_and_free();
        self.golden_work_pending = false;
        self.golden_scratch_inst = 0;
        for slot in self.p2p_peers.iter_mut() {
            unsafe { core::ptr::write_volatile(slot, P2pPeerSlot::empty()) };
        }
        let num_ch = self.rd32(0x2008);
        self.num_channels = if num_ch != 0 && num_ch != u32::MAX {
            num_ch
        } else {
            0x1000
        };
        if let Some(dummy) = self.alloc_vram(0x1000, 0x1000) {
            self.pramin_zero(dummy, 0x1000);
            self.dummy_page = dummy;
        }
        for rl in 0..MAX_RUNLISTS {
            for b in 0..2 {
                if let Some(addr) = self.alloc_vram(RUNLIST_BYTES, 0x1000) {
                    self.runlist_bufs[rl][b] = addr;
                }
            }
            self.runlist_flip[rl] = 0;
            self.runlist_pending[rl] = [false; 2];
        }
        let main_sz = if main_ctx_size != 0 {
            main_ctx_size
        } else {
            0x18_0000
        };
        self.gr_ctx_sizes[0] = ContextBuffer {
            size: main_sz,
            alignment: 0x1000,
        };
        self.gr_ctx_sizes[1] = ContextBuffer {
            size: 0x1000,
            alignment: 0x1000,
        };
        self.gr_ctx_count = 2;
        let mut golden_ok = false;
        if let Some(ctx_vram) = self.alloc_vram(main_sz, 0x1000) {
            self.pramin_zero(ctx_vram, main_sz);
            // `_nv033210rm`: golden header word at +0x1c = 1 before FECS method 0x09.
            self.pramin_write32(ctx_vram + 0x1c, 1);
            self.gr_ctx_vram = ctx_vram;
            if let Some(scratch_inst) = self.alloc_vram(0x1000, 0x1000) {
                self.pramin_zero(scratch_inst, 0x1000);
                if let Some(global_cbs) =
                    self.setup_golden_instance_block(scratch_inst, ctx_vram, main_sz)
                {
                    GOLDEN_SCRATCH_INST.store(scratch_inst, Ordering::Release);
                    let out = nv_rs_core::gpu::gr_golden::create_golden_diag(
                        self,
                        scratch_inst,
                        golden,
                        &global_cbs,
                    );
                    let step_note = if out.unload_failed {
                        out.step | 0x8000_0000
                    } else {
                        out.step
                    };
                    unsafe {
                        nv_rs_bringup_note(pci, NOTE_GOLDEN, out.status.0);
                        nv_rs_bringup_note(pci, NOTE_GOLDEN_STEP, step_note);
                        nv_rs_bringup_note(pci, NOTE_GOLDEN_MB0, out.fecs_mailbox0);
                        nv_rs_bringup_note(pci, NOTE_GOLDEN_STAT, out.gr_status);
                    }
                    golden_ok = out.status == NvStatus::OK;
                    if !golden_ok && (out.step <= 2 || out.unload_failed) {
                        self.golden_work_pending = true;
                        self.golden_scratch_inst = scratch_inst;
                    }
                }
            }
            self.flush_bus();
        }
        // Fail-closed: only expose live channel scheduling if golden context creation succeeded.
        self.active = golden_ok;
        if self.active {
            self.arm_pgraph_irq();
            self.enable_replayable_fault_buffer();
            self.init_scrub_ce(runlists);
            self.extend_bar1_identity_map(vram_usable);
        }
    }

    /// Extends GV100 BAR1's 1:1 2 MiB huge-page identity map beyond `bar1_bringup`'s initial
    /// `0..2 GiB - 2 MiB` window (`dir_idx 0..=3`) to cover all usable user VRAM (`video_last + 1`),
    /// clamped to the PCI BAR1 aperture (`bar1_aperture - bar1_identity_base`).
    ///
    /// Without this, any `NV01_MEMORY_LOCAL_USER` (`0x40`) CPU BAR1 mapping — notably a second
    /// process's channel `USERD` allocated above 2 GiB VRAM after a large model is resident —
    /// lands on `SPARSE` PDE1 entries (`dir_idx >= 4`), silently dropping `GP_PUT` writes!
    #[inline(never)]
    fn extend_bar1_identity_map(&mut self, vram_usable: u64) {
        self.bar1_ext_pde1 = 0;
        self.bar1_ext_dir_end = 0;
        self.bar1_ext_bytes = 0;
        if !self.active
            || self.pci.is_null()
            || !matches!(self.arch_mode, EngineArchMode::VoltaGv100)
            || self.bar1_identity_base == 0
        {
            return;
        }
        let mut aperture = 0u64;
        if unsafe { nv_rs_pci_bar1_bytes(self.pci, &mut aperture) } != 0 || aperture <= 0x8000_0000
        {
            return;
        }
        // Read BAR1_BLOCK (0x1704): valid bit 31, Video aperture bits 29:28 == 0, addr >> 12 in 27:0.
        let bar1_blk = self.rd32(0x1704);
        if (bar1_blk & 0x8000_0000) == 0 || (bar1_blk & 0x3000_0000) != 0 {
            return;
        }
        let bar1_inst = u64::from(bar1_blk & 0x0fff_ffff) << 12;
        let pdb_lo = self.pramin_read32(bar1_inst + 0x200);
        let pdb_hi = self.pramin_read32(bar1_inst + 0x204);
        if (pdb_lo & 0x3) != 0 {
            return;
        }
        let pde3 = u64::from(pdb_lo & !0xfff) | (u64::from(pdb_hi & 0xff) << 32);
        if pde3 == 0 {
            return;
        }
        let rd64 = |eng: &Self, addr: u64| -> u64 {
            u64::from(eng.pramin_read32(addr)) | (u64::from(eng.pramin_read32(addr + 4)) << 32)
        };
        let pde3_e0 = rd64(self, pde3);
        if (pde3_e0 & 0x6) != 2 {
            return;
        }
        let pde2 = ((pde3_e0 >> 8) & 0x0fff_ffff) << 12;
        let pde2_e0 = rd64(self, pde2);
        if (pde2_e0 & 0x6) != 2 {
            return;
        }
        let pde1 = ((pde2_e0 >> 8) & 0x0fff_ffff) << 12;
        if pde1 == 0 {
            return;
        }

        let (_, _, video_last) = gv100_vram_window(vram_usable);
        let max_phys = aperture.saturating_sub(self.bar1_identity_base) & !0x1f_ffff;
        let target_phys = video_last
            .saturating_add(1)
            .div_ceil(0x20_0000)
            .saturating_mul(0x20_0000)
            .min(max_phys);
        let start_va: u64 = 0x8000_0000; // dir_idx 4 (first 512 MiB PDE0 past bar1_bringup's 0..2 GiB)
        if target_phys + self.bar1_identity_base <= start_va {
            return;
        }
        let end_va = target_phys + self.bar1_identity_base;
        let mut max_dir = 4u32;
        let mut dir_va = start_va;
        while dir_va < end_va {
            let dir_idx = (dir_va >> 29) as u32;
            if dir_idx >= 512 {
                break;
            }
            let Some(pde0) = self.alloc_vram(0x1000, 0x1000) else {
                break;
            };
            self.pramin_zero(pde0, 0x1000);
            for slot in 0..256u64 {
                let va = dir_va + (slot << 21);
                if va >= end_va {
                    break;
                }
                let phys = va - self.bar1_identity_base;
                // 2 MiB huge-page PTE in PDE0 dual entry (low 8B = PTE, high 8B = 0):
                // VALID=1 | VID_MEM(0) | VOL=0 | RO=0 | ATOMIC_DISABLE=0 | KIND=0.
                let pte_lo = ((phys >> 12) << 8) | 0x01;
                self.pramin_write64(pde0 + slot * 16, pte_lo);
                self.pramin_write64(pde0 + slot * 16 + 8, 0);
            }
            let pde1_val = ((pde0 >> 12) << 8) | 0x02; // bar2_setup::directory_pointer(pde0)
            self.pramin_write64(pde1 + u64::from(dir_idx) * 8, pde1_val);
            max_dir = dir_idx + 1;
            dir_va += 1u64 << 29;
        }
        self.bar1_ext_pde1 = pde1;
        self.bar1_ext_dir_end = max_dir;
        self.bar1_ext_bytes = 0;
        self.flush_bus();
        // Invalidate BAR1 MMU TLB (VID_MEM PDB aperture = 0, INVALIDATE_ENTRIES = 0x8000_00c5).
        let mut ready = false;
        for _ in 0..10_000 {
            let v = self.rd32(0x10_0c80);
            if v == u32::MAX {
                return;
            }
            if v & 0x00ff_0000 != 0 {
                ready = true;
                break;
            }
        }
        if !ready {
            return;
        }
        self.wr32(MMU_INVALIDATE_PDB_REG, ((pde3 >> 12) as u32) << 4);
        self.wr32(MMU_INVALIDATE_UPPER_REG, ((pde3 >> 40) & 0xf_ffff) as u32);
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00c5);
        let mut acked = false;
        for _ in 0..10_000 {
            let v = self.rd32(0x10_0c80);
            if v == u32::MAX {
                return;
            }
            if v & 0x8000 != 0 {
                acked = true;
                break;
            }
        }
        if !acked {
            return;
        }
        self.flush_bus();
        // Publish extended BAR1 extent only after invalidation completes so peer P2P
        // never observes an uninvalidated translation.
        self.bar1_ext_bytes = if max_dir > 4 {
            (u64::from(max_dir) << 29).min(end_va) - self.bar1_identity_base
        } else {
            0
        };
        let mapped_mib = ((u64::from(max_dir) << 29).min(end_va) - self.bar1_identity_base) >> 20;
        unsafe { nv_rs_bringup_note(self.pci, NOTE_BAR1_EXTEND, mapped_mib as u32) };
    }

    /// Restores extended BAR1 PDE1 entries `[4..bar1_ext_dir_end)` back to `SPARSE (8)` before
    /// `bar1_bringup` tears down `bar1_setup::Space`.
    #[inline(never)]
    fn restore_bar1_extended_pde1(&mut self) {
        if self.bar1_ext_pde1 != 0 && self.bar1_ext_dir_end > 4 && !self.pci.is_null() {
            for dir_idx in 4..self.bar1_ext_dir_end {
                self.pramin_write64(self.bar1_ext_pde1 + u64::from(dir_idx) * 8, 8);
            }
            self.flush_bus();
        }
        self.bar1_ext_pde1 = 0;
        self.bar1_ext_dir_end = 0;
        self.bar1_ext_bytes = 0;
    }

    /// Initializes the internal GV100 Copy Engine (`0xC3B5`) channel on CE3 (`SCRUB_RUNLIST = 7`,
    /// reserved top TSG/ChID `0xffe`) with VRAM-resident instance block, page tables, GPFIFO,
    /// pushbuffer, USERD, and completion semaphore. Fail-closed if self-test semaphore times out.
    #[inline(never)]
    fn init_scrub_ce(&mut self, runlists: &dyn RunlistOwner) {
        self.scrub_ce.active = false;
        self.scrub_ce.inst_vram = 0;
        self.scrub_ce.userd_vram = 0;
        self.scrub_ce.gpfifo_vram = 0;
        self.scrub_ce.pb_vram = 0;
        self.scrub_ce.sem_vram = 0;
        self.scrub_ce.gp_put = 0;
        self.scrub_ce.seq = 0;
        if !self.active
            || self.pci.is_null()
            || !matches!(self.arch_mode, EngineArchMode::VoltaGv100)
        {
            return;
        }
        let Some((pde3, pde0)) = self.uvm_create_vas() else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 1) };
            return;
        };
        // 3 contiguous 4 KiB pages in VRAM: GPFIFO (0x0000), pushbuffer (0x1000), semaphore (0x2000).
        let Some(ring_vram) = self.alloc_vram(0x3000, 0x1000) else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 2) };
            return;
        };
        let Some(userd_vram) = self.alloc_vram(0x1000, 0x1000) else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 3) };
            return;
        };
        let Some(inst_vram) = self.alloc_vram(0x1000, 0x1000) else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 4) };
            return;
        };
        let Some(mb_vram) = self.alloc_vram(0x1000, 0x1000) else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 5) };
            return;
        };
        self.pramin_zero(ring_vram, 0x3000);
        self.pramin_zero(userd_vram, 0x1000);
        self.pramin_zero(inst_vram, 0x1000);
        self.pramin_zero(mb_vram, 0x1000);

        if self
            .map_v2_range_in_pde0(pde0, SCRUB_GPFIFO_VA, ring_vram, 0x3000)
            .is_none()
        {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 6) };
            return;
        }

        // Program GV100 privileged CE instance block (matching `uvm_bind_ce_channel`,
        // with `Aperture::Video` (0) for USERD and VRAM PDB).
        let pdb_lo = ((pde3 as u32) & !0xfff) | 0xc00;
        let pdb_hi = (pde3 >> 32) as u32;
        self.pramin_write32(inst_vram + 0x200, pdb_lo);
        self.pramin_write32(inst_vram + 0x204, pdb_hi);
        self.pramin_write32(inst_vram + 0x208, 0xffff_ffff);
        self.pramin_write32(inst_vram + 0x20c, 0x0001_ffff);
        self.pramin_write32(inst_vram + 0x298, 0x1);
        self.pramin_write32(inst_vram + 0x29c, 0x0);
        self.pramin_write32(inst_vram + 0x2a0, pdb_lo);
        self.pramin_write32(inst_vram + 0x2a4, pdb_hi);
        for sc in 1..64u64 {
            let off = 0x2a0 + sc * 16;
            self.pramin_write32(inst_vram + off, 1);
            self.pramin_write32(inst_vram + off + 4, 1);
        }
        let userd_lo = userd_vram as u32; // Aperture::Video = 0
        let userd_hi = ((userd_vram >> 32) as u32) & 0xff;
        self.pramin_write32(inst_vram + 0x08, userd_lo);
        self.pramin_write32(inst_vram + 0x0c, userd_hi);
        self.pramin_write32(inst_vram + 0x10, 0xface);
        self.pramin_write32(inst_vram + 0x30, 0x7fff_f902);
        self.pramin_write32(inst_vram + 0x48, SCRUB_GPFIFO_VA as u32);
        self.pramin_write32(
            inst_vram + 0x4c,
            (((SCRUB_GPFIFO_VA >> 32) as u32) & 0xff)
                | (SCRUB_GPFIFO_ENTRIES.trailing_zeros() << 16),
        );
        self.pramin_write32(inst_vram + 0x84, 0x2040_0000);
        self.pramin_write32(inst_vram + 0x94, 0x3000_0001);
        self.pramin_write32(inst_vram + 0xac, 0x0002_0000);
        // Privileged CE channel: HCE_CTRL_PRIV (0xe4 = 0x20) + PRIV bit 8 (0xf4 = 0x1120).
        self.pramin_write32(inst_vram + 0xe4, 0x20);
        self.pramin_write32(inst_vram + 0xe8, u32::from(SCRUB_CHID));
        self.pramin_write32(inst_vram + 0xf4, 0x1120);
        self.pramin_write32(inst_vram + 0xf8, 0x1000_3080);
        self.pramin_write32(inst_vram + 0xfc, 0);
        self.pramin_write32(inst_vram + 0x218, 0);
        self.pramin_write32(inst_vram + 0x220, mb_vram as u32);
        self.pramin_write32(inst_vram + 0x224, (mb_vram >> 32) as u32);
        self.flush_bus();
        if !self.flush_tlb(pde3) {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 8) };
            return;
        }

        let Ok(bind_word) = nv_rs_core::fifo::ccsr_binding(inst_vram, Aperture::Video) else {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 7) };
            return;
        };
        let gpu_id = self.gpu_id;
        let _ = self.bind(gpu_id, u32::from(SCRUB_CHID), bind_word);
        let _ = self.enable(gpu_id, u32::from(SCRUB_CHID));

        self.scrub_ce.inst_vram = inst_vram;
        self.scrub_ce.userd_vram = userd_vram;
        self.scrub_ce.gpfifo_vram = ring_vram;
        self.scrub_ce.pb_vram = ring_vram + 0x1000;
        self.scrub_ce.sem_vram = ring_vram + 0x2000;
        self.scrub_ce.gp_put = 0;
        self.scrub_ce.seq = 0;
        self.scrub_ce.active = true;
        self.scrub_ce.retire_pending = false;

        if runlists.submit_runlist(self, gpu_id, SCRUB_RUNLIST) != status::OK {
            if self.stop_scrub_ce(runlists) {
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 8) };
            }
            return;
        }

        // Self-test: push SET_OBJECT(0xC3B5) + 1-word semaphore release (seq=1).
        let seq = 1u32;
        let dwords = unsafe {
            let scratch = &mut *core::ptr::addr_of_mut!(SCRUB_PB_SCRATCH);
            nv_rs_core::gpu::gv100_ce_scrub::encode_init_push(SCRUB_SEM_VA, seq, scratch)
        };
        match dwords {
            Some(n) if n > 0 => {
                if self.scrub_ce_submit(n, seq, 100_000, runlists) == ScrubCeOutcome::Done {
                    self.scrub_ce.seq = seq;
                    unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0) };
                } else {
                    // Self-test never touched any user VRAM (only internal SCRUB_SEM_VA).
                    // Disable CE scrubber cleanly and fall back to PRAMIN CPU scrub instead of
                    // leaving `retire_pending = true` permanently (fixes #134 after stock unload).
                    self.scrub_ce.active = false;
                    self.scrub_ce.retire_pending = false;
                }
            }
            _ => {
                let _ = self.stop_scrub_ce(runlists);
                self.scrub_ce.active = false;
                self.scrub_ce.retire_pending = false;
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 9) };
            }
        }
    }

    /// Reads GV100 PTIMER (`TIMER_HI_REG`/`TIMER_LO_REG`) as a monotonic 64-bit nanosecond clock.
    fn read_ptimer_ns(&self) -> u64 {
        for _ in 0..8 {
            let hi1 = self.rd32(TIMER_HI_REG);
            let lo = self.rd32(TIMER_LO_REG);
            let hi2 = self.rd32(TIMER_HI_REG);
            if hi1 == hi2 {
                return (u64::from(hi1) << 32) | u64::from(lo);
            }
        }
        (u64::from(self.rd32(TIMER_HI_REG)) << 32) | u64::from(self.rd32(TIMER_LO_REG))
    }

    /// Stops, preempts, removes from runlist, and unbinds the internal CE scrubber channel
    /// (`_nv028267rm` sequence) so no in-flight memset can complete late after a failure/timeout.
    /// Rebuilds `SCRUB_RUNLIST` through the complete RM runlist owner (`runlists`) so any
    /// scheduled RM CE3 channels and UVM entries on runlist 7 remain intact.
    ///
    /// Returns `true` only when both `TSG_PREEMPT` and `NV_PFIFO_ENG_RUNLIST(7)` `PENDING` bits
    /// clear, the channel is no longer busy/loaded, and CCSR unbind completes. If any wait
    /// times out with `PENDING` still set, skips CCSR unbind to avoid racing PFIFO runlist
    /// parsing (`NV_PFIFO_INTR_0_BIND_ERROR`), leaves `scrub_ce.retire_pending = true` so
    /// subsequent calls retry retirement and block PRAMIN fallback, and returns `false`.
    #[inline(never)]
    fn stop_scrub_ce(&mut self, runlists: &dyn RunlistOwner) -> bool {
        self.scrub_ce.active = false;
        self.scrub_ce.retire_pending = true;
        let gpu_id = self.gpu_id;
        let _ = self.disable(gpu_id, u32::from(SCRUB_CHID));
        if (self.rd32(TSG_PREEMPT_REG) & (1 << 20)) != 0 {
            let mut cleared = false;
            for _ in 0..50_000 {
                let v = self.rd32(TSG_PREEMPT_REG);
                if v == u32::MAX {
                    break;
                }
                if (v & (1 << 20)) == 0 {
                    cleared = true;
                    break;
                }
                unsafe { nv_rs_os_busy_us(1) };
            }
            if !cleared {
                self.flush_bus();
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0002) };
                return false;
            }
        } else {
            let preempt_st = self.preempt_group(gpu_id, u32::from(SCRUB_TSG), true, None);
            if preempt_st != status::OK || (self.rd32(TSG_PREEMPT_REG) & (1 << 20)) != 0 {
                self.flush_bus();
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0002) };
                return false;
            }
        }
        let eng_rl_reg = 0x2284u64 + 8 * u64::from(SCRUB_RUNLIST);
        if (self.rd32(eng_rl_reg) & (1 << 20)) != 0 {
            let mut cleared = false;
            for _ in 0..50_000 {
                let v = self.rd32(eng_rl_reg);
                if v == u32::MAX {
                    break;
                }
                if (v & (1 << 20)) == 0 {
                    cleared = true;
                    break;
                }
                unsafe { nv_rs_os_busy_us(1) };
            }
            if !cleared {
                self.flush_bus();
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0003) };
                return false;
            }
        }
        let submit_st = runlists.submit_runlist(self, gpu_id, SCRUB_RUNLIST);
        self.runlist_flush(gpu_id);
        if submit_st != status::OK {
            self.flush_bus();
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0003) };
            return false;
        }
        // Poll NV_PFIFO_ENG_RUNLIST(SCRUB_RUNLIST) PENDING bit (bit 20) after submit_runlist
        // so PFIFO finishes latching the updated runlist before we inspect channel status.
        if (self.rd32(eng_rl_reg) & (1 << 20)) != 0 {
            let mut cleared = false;
            for _ in 0..50_000 {
                let v = self.rd32(eng_rl_reg);
                if v == u32::MAX {
                    break;
                }
                if (v & (1 << 20)) == 0 {
                    cleared = true;
                    break;
                }
                unsafe { nv_rs_os_busy_us(1) };
            }
            if !cleared {
                self.flush_bus();
                unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0003) };
                return false;
            }
        }
        // Poll CCSR until BUSY (bit 1) and PBDMA/engine loaded bits (2, 3, 6) clear.
        let mut idle = false;
        for _ in 0..50_000 {
            let ch_flags = nv_rs_core::mmu::gv100_channel::channel_status_flags(
                self.channel_status(gpu_id, u32::from(SCRUB_CHID)),
            );
            if (ch_flags & (2 | 4 | 8 | 64)) == 0 {
                idle = true;
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        if !idle {
            self.flush_bus();
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0004) };
            return false;
        }
        let _ = self.unbind(gpu_id, u32::from(SCRUB_CHID));
        self.flush_bus();
        self.scrub_ce.retire_pending = false;
        true
    }

    /// Submits `dwords` already encoded in `SCRUB_PB_SCRATCH` to the internal GV100 CE channel,
    /// rings the GV100 usermode doorbell (`0x810090`), and polls completion semaphore == `seq`.
    #[inline(never)]
    fn scrub_ce_submit(
        &mut self,
        dwords: usize,
        seq: u32,
        timeout_us: u32,
        runlists: &dyn RunlistOwner,
    ) -> ScrubCeOutcome {
        if self.scrub_ce.retire_pending {
            return if self.stop_scrub_ce(runlists) {
                ScrubCeOutcome::Unavailable
            } else {
                ScrubCeOutcome::RetirePending
            };
        }
        if !self.scrub_ce.active || dwords == 0 {
            return ScrubCeOutcome::Unavailable;
        }
        let pb_vram = self.scrub_ce.pb_vram;
        unsafe {
            let scratch = &*core::ptr::addr_of!(SCRUB_PB_SCRATCH);
            for i in 0..dwords {
                self.pramin_write32(pb_vram + (i as u64) * 4, scratch[i]);
            }
        }
        let slot = u64::from(self.scrub_ce.gp_put & (SCRUB_GPFIFO_ENTRIES - 1));
        let gp = nv_rs_core::gpu::gv100_ce_scrub::encode_gpfifo_entry(SCRUB_PB_VA, dwords as u32);
        let gp_off = self.scrub_ce.gpfifo_vram + slot * 8;
        self.pramin_write32(gp_off, gp[0]);
        self.pramin_write32(gp_off + 4, gp[1]);
        let next_put = (self.scrub_ce.gp_put + 1) & (SCRUB_GPFIFO_ENTRIES - 1);
        self.pramin_write32(self.scrub_ce.userd_vram + 0x8c, next_put);
        self.flush_bus();
        self.wr32(USERMODE_DOORBELL_REG, u32::from(SCRUB_CHID));
        self.scrub_ce.gp_put = next_put;

        let sem_vram = self.scrub_ce.sem_vram;
        // Fast non-sleeping poll for small scrubs (<= ~500 us).
        for iter in 0..256u32 {
            if self.pramin_read32(sem_vram) == seq {
                return ScrubCeOutcome::Done;
            }
            if iter >= 32 {
                unsafe { nv_rs_os_busy_us(1) };
            }
        }
        // Yielding poll bounded by GV100 PTIMER (`TIMER_HI`/`TIMER_LO`, ns) so `timeout_us`
        // is honored accurately regardless of kernel HZ without starving a CPU.
        let start_ns = self.read_ptimer_ns();
        let timeout_ns = u64::from(timeout_us).saturating_mul(1_000);
        let safety_ticks = timeout_us.div_ceil(1_000).max(10).saturating_mul(2);
        for _ in 0..safety_ticks {
            unsafe { nv_rs_os_schedule_tick() };
            if self.pramin_read32(sem_vram) == seq {
                return ScrubCeOutcome::Done;
            }
            let elapsed_ns = self.read_ptimer_ns().wrapping_sub(start_ns);
            if elapsed_ns >= timeout_ns {
                break;
            }
        }
        // Fail-closed: stop/preempt/unbind CE scrubber so timed-out work cannot zero live VRAM later.
        crate::rmapi_node::signal_hbm_instability(
            self.gpu_id,
            nv_rs_core::gpu::hbm_clock::HbmBackoffReason::CeTimeout,
        );
        if self.stop_scrub_ce(runlists) {
            unsafe { nv_rs_bringup_note(self.pci, NOTE_SCRUB_CE, 0xdead_0001) };
            ScrubCeOutcome::Unavailable
        } else {
            ScrubCeOutcome::RetirePending
        }
    }

    /// Hardware-zeroes a physical VRAM range `[dst_phys, dst_phys + bytes)` using GV100 CE `0xC3B5`.
    #[inline(never)]
    pub fn scrub_ce_memset_zero(
        &mut self,
        dst_phys: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> ScrubCeOutcome {
        if self.scrub_ce.retire_pending {
            return if self.stop_scrub_ce(runlists) {
                ScrubCeOutcome::Unavailable
            } else {
                ScrubCeOutcome::RetirePending
            };
        }
        if !self.scrub_ce.active || bytes == 0 {
            return ScrubCeOutcome::Unavailable;
        }
        let mut cur = dst_phys;
        let mut rem = bytes;
        while rem > 0 {
            let seq = self.scrub_ce.seq.wrapping_add(1).max(1);
            let encoded = unsafe {
                let scratch = &mut *core::ptr::addr_of_mut!(SCRUB_PB_SCRATCH);
                nv_rs_core::gpu::gv100_ce_scrub::encode_memset_zero_push(
                    cur,
                    rem,
                    SCRUB_SEM_VA,
                    seq,
                    scratch,
                )
            };
            let Some((dwords, covered)) = encoded else {
                return ScrubCeOutcome::Unavailable;
            };
            if dwords == 0 || covered == 0 {
                break;
            }
            match self.scrub_ce_submit(dwords, seq, 2_000_000, runlists) {
                ScrubCeOutcome::Done => {}
                other => return other,
            }
            self.scrub_ce.seq = seq;
            cur = cur.wrapping_add(covered);
            rem -= covered;
        }
        ScrubCeOutcome::Done
    }

    /// Hardware-copies `bytes` between physical VRAM addresses using GV100 CE `0xC3B5`.
    #[inline(never)]
    pub fn scrub_ce_copy(
        &mut self,
        dst_phys: u64,
        src_phys: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> ScrubCeOutcome {
        if self.scrub_ce.retire_pending {
            return if self.stop_scrub_ce(runlists) {
                ScrubCeOutcome::Unavailable
            } else {
                ScrubCeOutcome::RetirePending
            };
        }
        if !self.scrub_ce.active || bytes == 0 {
            return ScrubCeOutcome::Unavailable;
        }
        let mut cur_dst = dst_phys;
        let mut cur_src = src_phys;
        let mut rem = bytes;
        while rem > 0 {
            let seq = self.scrub_ce.seq.wrapping_add(1).max(1);
            let encoded = unsafe {
                let scratch = &mut *core::ptr::addr_of_mut!(SCRUB_PB_SCRATCH);
                nv_rs_core::gpu::gv100_ce_scrub::encode_memcopy_push(
                    cur_dst,
                    cur_src,
                    rem,
                    SCRUB_SEM_VA,
                    seq,
                    scratch,
                )
            };
            let Some((dwords, covered)) = encoded else {
                return ScrubCeOutcome::Unavailable;
            };
            if dwords == 0 || covered == 0 {
                break;
            }
            match self.scrub_ce_submit(dwords, seq, 2_000_000, runlists) {
                ScrubCeOutcome::Done => {}
                other => return other,
            }
            self.scrub_ce.seq = seq;
            cur_dst = cur_dst.wrapping_add(covered);
            cur_src = cur_src.wrapping_add(covered);
            rem -= covered;
        }
        ScrubCeOutcome::Done
    }

    /// Resets the FECS MAIN header words on a freshly cloned Maxwell GR context and flushes
    /// PRAMIN writes to VRAM, propagating any checked PRAMIN write or bus-flush error.
    #[inline(never)]
    fn reset_maxwell_cloned_gr_ctx_header(&self, vram: u64) -> Result<(), NvStatus> {
        // Reset FECS MAIN header words on cloned context (`_nv033210rm` / `_nv031765rm`).
        for &(off, val) in &[
            (0x10u64, 0u32),
            (0x14, 0),
            (0x18, 0),
            (0x1c, 1),
            (0x20, 0),
            (0x28, 0),
            (0x2c, 0),
            (0xf4, 0),
            (0xf8, 0),
        ] {
            if !self.pramin_write32_checked(vram + off, val) {
                return Err(status::INVALID_STATE);
            }
        }
        self.flush_bus_checked()
    }

    #[inline(never)]
    fn clone_gr_ctx_pramin(&self, dst: u64, src: u64, main_sz: u64) -> Result<(), NvStatus> {
        if !self.pramin_copy_ok(dst, src, main_sz) {
            return Err(status::INVALID_STATE);
        }
        if self.arch_mode.is_maxwell() {
            self.reset_maxwell_cloned_gr_ctx_header(dst)
        } else {
            self.flush_bus_checked()
        }
    }

    /// Returns a per-TSG GR MAIN context buffer in VRAM, initializing it on first use by
    /// copying the immutable FECS-saved golden context image (`gr_ctx_vram`, `_nv033210rm`).
    /// Propagates `NV_ERR_TIMEOUT` (`0x65`) when a timed-out CE scrub/copy cannot be retired so
    /// callers fail channel registration instead of binding a GR channel without its context.
    #[inline(never)]
    pub fn gr_context_buffer_for_group(
        &mut self,
        group_id: u32,
        runlists: &dyn RunlistOwner,
    ) -> Result<(u64, u64), NvStatus> {
        let main_sz = self.gr_ctx_sizes[0].size;
        if self.gr_ctx_vram == 0 || main_sz == 0 {
            return Ok((0, 0));
        }
        for slot in self.tsg_gr_ctxs.iter() {
            if slot.active && slot.group_id == group_id {
                return Ok((slot.vram, main_sz));
            }
        }
        // Resolve any already-pending CE retirement BEFORE selecting an inactive cached slot
        // or allocating fresh VRAM from the monotonic internal arena.
        if self.scrub_ce.retire_pending && !self.stop_scrub_ce(runlists) {
            return Err(NvStatus(0x65));
        }
        let pos = if let Some(pos) = self
            .tsg_gr_ctxs
            .iter()
            .position(|s| !s.active && s.vram != 0)
            .or_else(|| self.tsg_gr_ctxs.iter().position(|s| !s.active))
        {
            if self.tsg_gr_ctxs.as_slice()[pos].vram == 0 {
                let Some(v) = self.alloc_vram(main_sz, 0x1000) else {
                    return Err(status::NO_MEMORY);
                };
                self.tsg_gr_ctxs.as_mut_slice()[pos].vram = v;
            }
            pos
        } else {
            // Reserve tracking capacity BEFORE advancing `vram_cursor` so an OOM on
            // `tsg_gr_ctxs` never leaks VRAM, and immediately retain the fresh VRAM in an
            // inactive slot so a non-CE-pending copy/header/flush failure keeps it reusable.
            if !self.tsg_gr_ctxs.reserve_one() {
                return Err(status::NO_MEMORY);
            }
            let Some(v) = self.alloc_vram(main_sz, 0x1000) else {
                return Err(status::NO_MEMORY);
            };
            let Some(pos) = self.tsg_gr_ctxs.push(TsgGrCtx {
                active: false,
                group_id: 0,
                vram: v,
            }) else {
                return Err(status::NO_MEMORY);
            };
            pos
        };
        let vram = self.tsg_gr_ctxs.as_slice()[pos].vram;
        match self.scrub_ce_copy(vram, self.gr_ctx_vram, main_sz, runlists) {
            ScrubCeOutcome::Done => {
                if self.arch_mode.is_maxwell() {
                    self.reset_maxwell_cloned_gr_ctx_header(vram)?;
                }
            }
            ScrubCeOutcome::Unavailable => {
                self.clone_gr_ctx_pramin(vram, self.gr_ctx_vram, main_sz)?;
            }
            ScrubCeOutcome::RetirePending => {
                // Quarantine only this destination that actually received a submitted copy
                // whose CE retirement failed.
                self.tsg_gr_ctxs.as_mut_slice()[pos].vram = 0;
                return Err(NvStatus(0x65));
            }
        }
        self.tsg_gr_ctxs.as_mut_slice()[pos] = TsgGrCtx {
            active: true,
            group_id,
            vram,
        };
        Ok((vram, main_sz))
    }

    /// Returns `(va, phys, size)` triples for the 3 global GR circular buffers
    /// (`BUNDLE_CB`, `PAGEPOOL`, `ATTRIBUTE_CB`) referenced by the saved golden context.
    pub fn global_ctx_buffers_phys(&self) -> [(u64, u64, u64); 3] {
        let attrib_bytes = u64::from(self.attrib_cb_size).div_ceil(0x1000) * 0x1000;
        [
            (
                GOLDEN_BUNDLE_CB_VA,
                self.bundle_cb_phys,
                u64::from(GOLDEN_BUNDLE_CB_SIZE),
            ),
            (GOLDEN_PAGEPOOL_VA, self.pagepool_phys, GOLDEN_PAGEPOOL_SIZE),
            (GOLDEN_ATTRIB_CB_VA, self.attrib_cb_phys, attrib_bytes),
        ]
    }

    #[inline(never)]
    pub fn deactivate(&mut self) -> bool {
        let mut quiesced = true;
        self.scrub_ce.active = false;
        self.scrub_ce.retire_pending = false;
        self.restore_bar1_extended_pde1();
        self.disable_replayable_fault_buffer();
        self.disarm_pgraph_irq();
        let has_hw_work = self.active || self.has_pending_hw_work();
        if has_hw_work && !self.pci.is_null() {
            // Exact `_nv028267rm` teardown order (0x20 -> 0x10 -> 0x08/0x04 -> 0x01):
            // 1. Disable all remaining bound/enabled channels (`0x800004 + 8*ch |= 0x800`).
            for idx in 0..self.tracked_channels.len() {
                let ch = self.tracked_channels.as_slice()[idx].ch;
                let reg = CCSR_BASE + 4 + 8 * u64::from(ch);
                let Some(cur) = self.read_pascal_register(reg as u32) else {
                    quiesced = false;
                    continue;
                };
                if self.write_pascal_register(reg, cur | 0x800).is_err() {
                    quiesced = false;
                }
            }
            // 2. Preempt all remaining scheduled TSGs (`_nv040364rm` + `_nv028338rm`:
            //    write `0x2634 = 0x0100_0000 | tsg`, poll `0x2634 & (1 << 20) == 0`),
            //    retaining any TSG that did not confirm drain so retries can finish it.
            let mut tsg_keep = 0usize;
            for idx in 0..self.tracked_tsgs.len() {
                let entry = self.tracked_tsgs.as_slice()[idx];
                let mut tsg_drained = false;
                if !self.arch_mode.is_pascal() && matches!(entry.runlist, 1..=5) {
                    tsg_drained = true;
                } else if self
                    .write_pascal_register(TSG_PREEMPT_REG, 0x0100_0000 | (entry.tsg_id & 0xfff))
                    .is_ok()
                {
                    for _ in 0..50_000 {
                        let Some(v) = self.read_pascal_register(TSG_PREEMPT_REG as u32) else {
                            break;
                        };
                        if v & (1 << 20) == 0 {
                            tsg_drained = true;
                            break;
                        }
                        unsafe { nv_rs_os_busy_us(1) };
                    }
                }
                if !tsg_drained {
                    quiesced = false;
                    self.tracked_tsgs.as_mut_slice()[tsg_keep] = entry;
                    tsg_keep += 1;
                }
            }
            self.tracked_tsgs.truncate(tsg_keep);
            // 3. Stop & drain all remaining used runlists (`_nv028277rm` + `_nv028181rm` +
            //    `_nv028101rm`): disable scheduling (`0x2630`), submit empty runlists
            //    (`entries = 0`), preempt (`0x2638`), wait for PENDING bit 20 == 0, and only
            //    clear runlist bits from `used_runlists` (and re-enable `0x2630`) once confirmed.
            if self.used_runlists != 0 {
                let orig_runlists = self.used_runlists;
                let mut remaining_runlists = orig_runlists;
                if let Some(sched) = self.read_pascal_register(SCHED_DISABLE_REG as u32) {
                    let sched_disable_ok = self
                        .write_pascal_register(SCHED_DISABLE_REG, sched | orig_runlists)
                        .is_ok();
                    if !sched_disable_ok {
                        quiesced = false;
                    }
                    let mut submit_ok = [false; MAX_RUNLISTS];
                    for (rl, slot_ok) in submit_ok.iter_mut().enumerate() {
                        if (orig_runlists >> rl) & 1 != 0 {
                            let idx = usize::from(self.runlist_flip[rl]);
                            let buf = self.runlist_bufs[rl][idx];
                            let bus_ok = self.flush_bus_ok();
                            let ok = bus_ok
                                && self
                                    .write_pascal_register(RUNLIST_BASE_REG, (buf >> 12) as u32)
                                    .is_ok()
                                && self
                                    .write_pascal_register(RUNLIST_SUBMIT_REG, (rl as u32) << 20)
                                    .is_ok();
                            *slot_ok = ok;
                            if !ok {
                                quiesced = false;
                            }
                            self.runlist_flip[rl] ^= 1;
                        }
                    }
                    let rl_preempt_write_ok = self
                        .write_pascal_register(RUNLIST_PREEMPT_REG, orig_runlists)
                        .is_ok();
                    if !rl_preempt_write_ok {
                        quiesced = false;
                    }
                    let mut preempt_read_ok = false;
                    let mut last_preempt_bits = orig_runlists;
                    for _ in 0..50_000 {
                        let Some(v) = self.read_pascal_register(RUNLIST_PREEMPT_REG as u32) else {
                            preempt_read_ok = false;
                            break;
                        };
                        preempt_read_ok = true;
                        last_preempt_bits = v;
                        if v & orig_runlists == 0 {
                            break;
                        }
                        unsafe { nv_rs_os_busy_us(1) };
                    }
                    if !preempt_read_ok || (last_preempt_bits & orig_runlists) != 0 {
                        quiesced = false;
                    }
                    // Wait for PFIFO to consume every submitted empty runlist (PENDING bit 20 == 0)
                    // before clearing its bit and allowing step 4 to unbind its channels.
                    for (rl, &was_submitted) in submit_ok.iter().enumerate() {
                        if (orig_runlists >> rl) & 1 == 0 {
                            continue;
                        }
                        let eng_rl_reg = 0x2284u64 + 8 * (rl as u64);
                        let mut consumed = false;
                        for _ in 0..50_000 {
                            let Some(v) = self.read_pascal_register(eng_rl_reg as u32) else {
                                break;
                            };
                            if (v & (1 << 20)) == 0 {
                                consumed = true;
                                break;
                            }
                            unsafe { nv_rs_os_busy_us(1) };
                        }
                        let rl_bit = 1u32 << rl;
                        let preempt_clear = rl_preempt_write_ok
                            && preempt_read_ok
                            && (last_preempt_bits & rl_bit) == 0;
                        if sched_disable_ok && was_submitted && preempt_clear && consumed {
                            remaining_runlists &= !rl_bit;
                        } else {
                            quiesced = false;
                        }
                    }
                    let drained_mask = orig_runlists & !remaining_runlists;
                    if drained_mask != 0 {
                        if let Some(sched) = self.read_pascal_register(SCHED_DISABLE_REG as u32) {
                            let _ = self
                                .write_pascal_register(SCHED_DISABLE_REG, sched & !drained_mask);
                        }
                    }
                } else {
                    quiesced = false;
                }
                self.used_runlists = remaining_runlists;
            }
            // 4. Unbind ONLY channels whose runlist has been confirmed drained/consumed above
            //    (`_nv027719rm`: `0x800000 + 8*ch = 0`) to avoid racing PFIFO runlist parsing
            //    (`NV_PFIFO_INTR_0_BIND_ERROR`). Confirm the CCSR writes with a checked bus
            //    flush before dropping any unbound channel record so failed flushes remain
            //    retryable (matching `uvm_finish_unbind_ce_channel`).
            let mut ch_keep = 0usize;
            let mut any_unbound = false;
            for idx in 0..self.tracked_channels.len() {
                let ct = self.tracked_channels.as_slice()[idx];
                if !channel_can_unbind(ct, self.used_runlists)
                    || self
                        .write_pascal_register(CCSR_BASE + 8 * u64::from(ct.ch), 0)
                        .is_err()
                {
                    quiesced = false;
                    self.tracked_channels.as_mut_slice().swap(ch_keep, idx);
                    ch_keep += 1;
                } else {
                    any_unbound = true;
                }
            }
            if any_unbound {
                if self.flush_bus_ok() {
                    self.tracked_channels.truncate(ch_keep);
                } else {
                    quiesced = false;
                }
            } else {
                self.tracked_channels.truncate(ch_keep);
            }
            // If a replayable MMU fault (NV_PMC_INTR_0 bit 9 = 0x200) is pending, cancel
            // all stalled replayable faults globally (`REPLAY_CANCEL_GLOBAL` = 4 << 3) so
            // PGRAPH can drain and `gr_unload` never times out.
            let pmc0 = self.rd32(0x100);
            if pmc0 != u32::MAX && (pmc0 & 0x200) != 0 {
                for _ in 0..10_000 {
                    let v = self.rd32(0x10_0c80);
                    if v == u32::MAX || (v & 0x00ff_0000) != 0 {
                        break;
                    }
                }
                self.wr32(0x10_0cb8, 0);
                self.wr32(0x10_0cec, 0);
                // TRIGGER | ALL_VA | ALL_PDB | REPLAY_CANCEL_GLOBAL (4<<3) | SYS_MEMBAR | ACK_GLOBALLY
                self.wr32(0x10_0cbc, 0x8000_00e3);
                for _ in 0..10_000 {
                    let v = self.rd32(0x10_0c80);
                    if v == u32::MAX || (v & 0x8000) != 0 {
                        break;
                    }
                }
            }
            // If a non-replayable HUB MMU fault (`0x100e60` VALID bit 31) or a stuck TSG
            // preempt (`0x2634` PENDING bit 20) is latched, reset CE0..CE8 via `NV_PMC_ENABLE`
            // and clear PFIFO/PBDMA/MMU fault status so PMU unbind (`_nv052303rm`) and ACR
            // WPR unlock never time out and leave BAR0 leaked across module reloads.
            let fstat = self.rd32(0x10_0e60);
            let tsg_preempt = self.rd32(TSG_PREEMPT_REG);
            if (fstat != u32::MAX && (fstat & 0x8000_0000) != 0)
                || (tsg_preempt != u32::MAX && (tsg_preempt & (1 << 20)) != 0)
            {
                const PMC_ENABLE_ALL_CE: u32 = (1 << 6)
                    | (1 << 7)
                    | (1 << 9)
                    | (1 << 10)
                    | (1 << 11)
                    | (1 << 21)
                    | (1 << 22)
                    | (1 << 23)
                    | (1 << 24);
                let pmc = self.rd32(0x200);
                self.wr32(0x200, pmc & !PMC_ENABLE_ALL_CE);
                let _ = self.rd32(0x200);
                unsafe { nv_rs_os_busy_us(20) };
                self.wr32(0x200, pmc | PMC_ENABLE_ALL_CE);
                let _ = self.rd32(0x200);
                unsafe { nv_rs_os_busy_us(20) };
            }
            self.clear_pfifo_pbdma_intrs();
            // Acknowledge any pending FIFO runlist/PGRAPH interrupts so PGRAPH can go idle.
            let rl_evt = self.rd32(0x2a00);
            if rl_evt != 0 {
                self.wr32(0x2a00, rl_evt);
            }
            let gr_intr = self.rd32(0x40_0100);
            if gr_intr != 0 {
                self.wr32(0x40_0100, gr_intr);
            }
            let _ = self.rd32(0x2100);
            self.flush_bus();
            struct CheckedGrIo<'a> {
                eng: &'a LiveEngine,
                read_err: bool,
                write_err: bool,
            }
            impl nv_rs_core::gpu::gr_golden::Io for CheckedGrIo<'_> {
                fn read32(&mut self, reg: u32) -> u32 {
                    match self.eng.read_pci_checked(u64::from(reg)) {
                        Some(val) if !nv_rs_core::gpu::gr_golden::is_pri_error(val) => val,
                        Some(val) => {
                            self.read_err = true;
                            val
                        }
                        None => {
                            self.read_err = true;
                            u32::MAX
                        }
                    }
                }
                fn write32(&mut self, reg: u32, val: u32) {
                    if self.eng.write_pascal_register(u64::from(reg), val).is_err() {
                        self.write_err = true;
                    }
                }
                fn delay_us(&mut self, us: u32) {
                    unsafe { nv_rs_os_busy_us(us) };
                }
            }
            if self.golden_work_pending {
                let mut gr_io = CheckedGrIo {
                    eng: self,
                    read_err: false,
                    write_err: false,
                };
                let unload_ok = if self.golden_scratch_inst != 0 {
                    nv_rs_core::gpu::gr_golden::fecs_unload_ctx(
                        &mut gr_io,
                        self.golden_scratch_inst,
                    ) == status::OK
                } else {
                    false
                };
                let ctxsw_ok = nv_rs_core::gpu::gr_golden::ctxsw_reset(&mut gr_io) == status::OK;
                let idle_ok = nv_rs_core::gpu::gr_golden::wait_gr_idle(&mut gr_io) == status::OK;
                let soft_retired = !gr_io.read_err
                    && !gr_io.write_err
                    && idle_ok
                    && if self.golden_scratch_inst != 0 {
                        unload_ok
                    } else {
                        ctxsw_ok
                    };
                // `wait_gr_idle` returning OK alone does NOT retire a bound scratch context
                // when `fecs_unload_ctx` or any register read/write failed: require either
                // confirmed unload + idle (with zero I/O errors) or a confirmed hard PGRAPH
                // reset (`NV_PMC_ENABLE` bit 12 = 0) before clearing `golden_work_pending`
                // / `golden_scratch_inst`.
                if soft_retired || self.confirm_pgraph_in_reset() {
                    self.golden_work_pending = false;
                    self.golden_scratch_inst = 0;
                } else {
                    quiesced = false;
                }
            } else {
                let mut gr_io = CheckedGrIo {
                    eng: self,
                    read_err: false,
                    write_err: false,
                };
                if nv_rs_core::gpu::gr_golden::wait_gr_idle(&mut gr_io) != status::OK
                    || gr_io.read_err
                {
                    quiesced = false;
                }
            }
            if self.rm_default_pdb != 0 {
                if self.flush_tlb(self.rm_default_pdb) {
                    self.rm_default_pdb = 0;
                } else {
                    quiesced = false;
                }
            }
        } else if has_hw_work {
            quiesced = false;
        }
        self.disarm_pgraph_irq();
        // Keep `bound_irq_handle` intact across deactivate/reactivate: `irq_adapter`
        // keeps `owner->context` bound to this `LiveEngine` slot and returns `-EBUSY`
        // on a second `nv_rs_irq_bind()` for the same handle (`arm_pgraph_irq` compares
        // `self.bound_irq_handle == raw`).
        if !self.pci.is_null() {
            for peer_id in 0..8usize {
                let slot = self.p2p_peers[peer_id];
                if slot.remote_gpu_id != 0 {
                    if slot.is_nvlink {
                        nv_rs_core::gpu::nvlink_gv100::clear_hshub_peer(self, peer_id as u8);
                    } else {
                        self.destroy_p2p_mailbox_slot(peer_id as u8);
                    }
                }
            }
        }
        for slot in self.p2p_peers.iter_mut() {
            unsafe { core::ptr::write_volatile(slot, P2pPeerSlot::empty()) };
        }
        self.nvlink_ready = false;
        self.nvlink_phy_init_done = false;
        for link in self.nvlink_links.iter_mut() {
            unsafe {
                core::ptr::write_volatile(
                    link,
                    nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo {
                        active: false,
                        remote_gpu_id: 0,
                        remote_link: 0,
                    },
                );
            }
        }
        self.tsg_gr_ctxs.clear_and_free();
        for rl in self.uvm_rl_entries.iter_mut() {
            rl.clear_and_free();
        }
        self.clear_pfifo_pbdma_intrs();
        if let Err(error) = self.restore_pascal_userd_bar1() {
            unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0076, error as u32) };
            quiesced = false;
        }
        self.active = false;
        self.gr_ctx_vram = 0;
        self.bundle_cb_phys = 0;
        self.pagepool_phys = 0;
        self.attrib_cb_phys = 0;
        self.mapped_global_roots.clear_and_free();
        self.maxwell_uvm_roots.clear_and_free();
        self.bar1_identity_base = 0;
        self.quiesce_record_pending = false;
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
        if !quiesced && !self.pci.is_null() && unsafe { nv_rs_pci_is_disconnected(self.pci) } {
            quiesced = true;
            self.pascal_userd_bar1 = None;
        }
        if quiesced {
            self.used_runlists = 0;
            self.tracked_tsgs.clear_and_free();
            self.tracked_channels.clear_and_free();
            self.golden_work_pending = false;
            self.golden_scratch_inst = 0;
            self.rm_default_pdb = 0;
        }
        self.teardown_incomplete = !quiesced;
        if self.pascal_userd_bar1.is_none()
            && !self.teardown_incomplete
            && self.gm107_quarantined_gpu.is_none()
            && !self.quiesce_record_pending
        {
            self.gpu_id = 0;
            self.owner_pci_token = 0;
        }
        self.pci = core::ptr::null_mut();
        quiesced
    }

    /// Clears one GV100 hardware PCIe P2P Mailbox peer slot (`_nv018452rm`
    /// `busDestroyMailbox_GP100`/`GV100`).
    #[inline(never)]
    pub fn destroy_p2p_mailbox_slot(&self, peer_id: u8) {
        if self.pci.is_null() || peer_id >= 8 {
            return;
        }
        let off = u64::from(peer_id) * 0x40;
        self.wr32(0x13_9048 + off, 0);
        self.wr32(0x13_904c + off, 0);
        self.wr32(0x13_9050 + off, 0);
        self.wr32(0x13_9054 + off, 0);
        self.wr32(0x13_9058 + off, 0);
        self.wr32(0x13_905c + off, 0);
        self.wr32(0x13_92fc + off, 0);
        self.wr32(0x13_9300 + off, 0);
        self.wr32(0x13_9064 + off, 0x7_ffff);
    }

    /// Issues an architecture-exact GPU MMU TLB invalidate + FB flush:
    /// - Maxwell (`GM107`–`GM206`): `_nv040940rm` + `_nv040663rm` (`0x100cb8` only, never `0x100cec`).
    /// - Pascal (`GP100`–`GP108`): `_nv040941rm` + `_nv040663rm` (`0x100cb8` + `0x100cec`).
    /// - Volta (`GV100`): existing exact GV100 sequence (unchanged).
    /// Invalidates the hardware MMU TLB for `pdb_phys`, propagating any PCI read/write,
    /// bus-flush, or hardware acknowledgement timeout error.
    #[inline(never)]
    pub fn flush_tlb_checked(&mut self, pdb_phys: u64) -> Result<(), NvStatus> {
        if (!self.active && !self.teardown_incomplete) || self.pci.is_null() || pdb_phys == 0 {
            return Err(status::INVALID_STATE);
        }
        let pdb_in_vram = pdb_phys >= self.vram_floor
            && pdb_phys < self.vram_floor.saturating_add(512 * 1024 * 1024);
        let pdb_is_sysmem = !pdb_in_vram;
        match self.arch_mode {
            EngineArchMode::Maxwell(_) => {
                if self.wait_pascal_mmu(0x00ff_0000).is_err() {
                    return Err(status::TIMEOUT);
                }
                let ops = mmu_v1::encode_tlb_invalidate_mmio(mmu_v1::TlbInvalidateParams {
                    pdb_phys,
                    pdb_is_sysmem,
                    all_va: true,
                    all_pdb: true,
                    hubtlb_only: false,
                    sys_membar: true,
                    ack_type: 1,
                });
                for op in ops {
                    self.exec_legacy_mmio_checked(op)?;
                }
                if self.flush_pascal_bar1().is_err() {
                    return Err(status::TIMEOUT);
                }
                return Ok(());
            }
            EngineArchMode::Pascal(_) => {
                let ops =
                    mmu_v2_pascal::encode_tlb_invalidate_mmio(mmu_v2_pascal::TlbInvalidateParams {
                        pdb_phys,
                        pdb_is_sysmem,
                        all_va: true,
                        all_pdb: true,
                        replay_mode: 0,
                        sys_membar: true,
                        ack_type: 1,
                        cache_level: 0,
                    });
                for op in ops {
                    self.exec_legacy_mmio_checked(op)?;
                }
                self.flush_bus_checked()?;
                return Ok(());
            }
            EngineArchMode::VoltaGv100 | EngineArchMode::GspRm(_) => {}
        }
        let mut ready = false;
        for _ in 0..10_000 {
            let v = self.pci_read32_checked(0x10_0c80)?;
            if v == u32::MAX || (v & 0xfff0_0000) == 0xbad0_0000 {
                return Err(status::INVALID_STATE);
            }
            if v & 0x00ff_0000 != 0 {
                ready = true;
                break;
            }
        }
        if !ready {
            return Err(status::TIMEOUT);
        }
        let lo = (((pdb_phys >> 12) as u32) << 4) | 0x2;
        let hi = ((pdb_phys >> 40) & 0xf_ffff) as u32;
        self.pci_write32_checked(0x10_0cb8, lo)?;
        self.pci_write32_checked(0x10_0cec, hi)?;
        self.pci_write32_checked(0x10_0cbc, 0x8000_00c3)?;
        let mut acked = false;
        for _ in 0..10_000 {
            let v = self.pci_read32_checked(0x10_0c80)?;
            if v == u32::MAX || (v & 0xfff0_0000) == 0xbad0_0000 {
                return Err(status::INVALID_STATE);
            }
            if v & 0x8000 != 0 {
                acked = true;
                break;
            }
        }
        if !acked {
            return Err(status::TIMEOUT);
        }
        // GV100 requires 2 post-invalidate membars to flush HSHUB (`uvm_volta.c:73-76`, bug 1975028).
        self.flush_bus_checked()?;
        self.flush_bus_checked()?;
        Ok(())
    }

    #[inline(never)]
    #[must_use]
    pub fn flush_tlb(&mut self, pdb_phys: u64) -> bool {
        self.flush_tlb_checked(pdb_phys).is_ok()
    }

    /// Executes one `legacy_hal::MmioOp` against this GPU's BAR0 space with checked PCI I/O.
    #[inline(never)]
    fn exec_legacy_mmio_checked(&self, op: MmioOp) -> Result<u32, NvStatus> {
        match op {
            MmioOp::Write32 { reg, val } => {
                self.pci_write32_checked(u64::from(reg), val)?;
                Ok(0)
            }
            MmioOp::Read32 { reg } => {
                let v = self.pci_read32_checked(u64::from(reg))?;
                if v == u32::MAX || (v & 0xfff0_0000) == 0xbad0_0000 {
                    return Err(status::INVALID_STATE);
                }
                Ok(v)
            }
            MmioOp::Poll32 { reg, mask, expect } => {
                for _ in 0..10_000 {
                    let v = self.pci_read32_checked(u64::from(reg))?;
                    if v == u32::MAX || (v & 0xfff0_0000) == 0xbad0_0000 {
                        return Err(status::INVALID_STATE);
                    }
                    if (v & mask) == expect {
                        return Ok(v);
                    }
                }
                Err(status::TIMEOUT)
            }
        }
    }

    fn exec_legacy_mmio(&self, op: MmioOp) -> u32 {
        match op {
            MmioOp::Write32 { reg, val } => {
                self.wr32(u64::from(reg), val);
                0
            }
            MmioOp::Read32 { reg } => self.rd32(u64::from(reg)),
            MmioOp::Poll32 { reg, mask, expect } => {
                let mut v = 0u32;
                for _ in 0..10_000 {
                    v = self.rd32(u64::from(reg));
                    if v == u32::MAX || (v & mask) == expect {
                        break;
                    }
                }
                v
            }
        }
    }

    /// Byte-wise volatile reset of MIG and PMU loop state (avoids LLVM `memset`/`memcpy` GOT relocs).
    #[inline(never)]
    fn reset_mig_and_pmu_defaults(&mut self, active_fan: bool) {
        self.mig_mgr.hw_supported = false;
        self.mig_mgr.mig_enabled = false;
        self.mig_mgr.static_info_ready = false;
        self.mig_mgr.active_swizzle_mask = 0;
        self.mig_mgr.used_mem_slices = 0;
        self.mig_mgr.instance_count = 0;
        self.mig_mgr.ci_count = 0;
        for inst in self.mig_mgr.instances.iter_mut() {
            unsafe { core::ptr::write_volatile(&mut inst.valid, false) };
        }
        for ci in self.mig_mgr.compute_instances.iter_mut() {
            unsafe { core::ptr::write_volatile(&mut ci.valid, false) };
        }
        self.clock_perf.current_pstate = 0;
        for c in self.clock_perf.perf_counters.iter_mut() {
            unsafe { core::ptr::write_volatile(c, 0) };
        }
        self.power_policy.disabled = false;
        self.power_policy.policy_type = 1;
        self.power_policy.limit_mw = self.power_policy.default_limit_mw;
        self.fan_policy = if active_fan {
            FanPolicyState::active_default()
        } else {
            FanPolicyState::passive_board()
        };
        self.last_throttle = ThermalThrottleLevel::Nominal;
    }

    fn wait_pascal_bar1_bind(&self) -> bool {
        use nv_rs_core::mmu::bar1_setup::BIND_STATUS;

        for _ in 0..1000 {
            let Some(word) = self.read_pascal_register(BIND_STATUS) else {
                return false;
            };
            if word & 3 == 0 {
                return true;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        false
    }

    fn restore_pascal_userd_bar1(&mut self) -> Result<(), i32> {
        use nv_rs_core::{fifo::load::BAR1_USERD_BASE, mmu::bar1_setup::BAR1_BLOCK};

        let Some(binding) = self.pascal_userd_bar1.as_mut() else {
            return Ok(());
        };
        binding.ready = false;
        let binding = *binding;
        let userd = self.write_pascal_register(u64::from(BAR1_USERD_BASE), binding.previous_userd);
        let block = self.write_pascal_register(u64::from(BAR1_BLOCK), binding.previous_block);
        userd.and(block)?;
        if !self.pascal_userd_registers_restored() {
            return Err(-5);
        }
        self.flush_pascal_bar1()?;
        self.pascal_userd_bar1 = None;
        Ok(())
    }

    fn pascal_userd_registers_restored(&self) -> bool {
        use nv_rs_core::{fifo::load::BAR1_USERD_BASE, mmu::bar1_setup::BAR1_BLOCK};

        self.pascal_userd_bar1.is_some_and(|binding| {
            self.wait_pascal_bar1_bind()
                && self.read_pascal_register(BAR1_BLOCK) == Some(binding.previous_block)
                && self.read_pascal_register(BAR1_USERD_BASE) == Some(binding.previous_userd)
        })
    }

    fn read_pci_checked(&self, reg: u64) -> Option<u32> {
        let mut value = 0;
        if self.pci.is_null() {
            return None;
        }
        let rc = unsafe {
            if self.removed_teardown_io {
                nv_rs_pci_read32_removed(self.pci, reg, &mut value)
            } else {
                nv_rs_pci_read32(self.pci, reg, &mut value)
            }
        };
        (rc == 0).then_some(value)
    }

    fn read_pascal_register(&self, reg: u32) -> Option<u32> {
        self.read_pci_checked(u64::from(reg))
            .filter(|&value| value != u32::MAX && value >> 20 != 0xbad)
    }

    fn write_pascal_register(&self, reg: u64, value: u32) -> Result<(), i32> {
        if self.pci.is_null() {
            return Err(-19);
        }
        let rc = unsafe {
            if self.removed_teardown_io {
                nv_rs_pci_write32_removed(self.pci, reg, value)
            } else {
                nv_rs_pci_write32(self.pci, reg, value)
            }
        };
        match rc {
            0 => Ok(()),
            error => Err(error),
        }
    }

    fn flush_pascal_bar1(&self) -> Result<(), i32> {
        self.write_pascal_register(BUS_FLUSH_REG, 1)?;
        for _ in 0..10_000 {
            let value = self.read_pascal_register(BUS_FLUSH_REG as u32).ok_or(-5)?;
            if value & 3 == 0 {
                return Ok(());
            }
        }
        Err(-110)
    }

    #[inline(never)]
    fn pramin_read32_checked(&self, phys: u64) -> Option<u32> {
        let saved = self.read_pascal_register(PRAMIN_WIN_REG as u32)?;
        let window = (phys >> 16) as u32;
        let word = self.write_pascal_register(PRAMIN_WIN_REG, window).ok()
            .filter(|_| self.read_pascal_register(PRAMIN_WIN_REG as u32) == Some(window))
            .and_then(|_| self.read_pci_checked(PRAMIN_BASE + (phys & 0xffff)));
        self.write_pascal_register(PRAMIN_WIN_REG, saved).ok()?;
        (self.read_pascal_register(PRAMIN_WIN_REG as u32) == Some(saved)).then_some(word).flatten()
    }

    #[inline(never)]
    fn pramin_zero_pascal_checked(&self, phys: u64, bytes: u64) -> Result<(), i32> {
        let saved = self.read_pascal_register(PRAMIN_WIN_REG as u32).ok_or(-5)?;
        let result = (|| {
            let mut selected = None;
            for offset in (0..bytes).step_by(4) {
                let address = phys + offset;
                let window = (address >> 16) as u32;
                if selected != Some(window) {
                    self.write_pascal_register(PRAMIN_WIN_REG, window)?;
                    if self.read_pascal_register(PRAMIN_WIN_REG as u32) != Some(window) {
                        return Err(-5);
                    }
                    selected = Some(window);
                }
                self.write_pascal_register(PRAMIN_BASE + (address & 0xffff), 0)?;
            }
            Ok(())
        })();
        self.write_pascal_register(PRAMIN_WIN_REG, saved)?;
        if self.read_pascal_register(PRAMIN_WIN_REG as u32) != Some(saved) {
            return Err(-5);
        }
        result
    }

    /// Wait for usable MMU register state and bounded queue progress.
    fn wait_pascal_mmu(&self, mask: u32) -> Result<(), i32> {
        for _ in 0..10_000 {
            let state = self
                .read_pascal_register(mmu_v2_pascal::NV_PFB_PRI_MMU_CTRL)
                .ok_or(-5)?;
            if state & mask != 0 {
                return Ok(());
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        Err(-110)
    }

    /// Publish this BAR's new, VRAM-backed root to the HUB TLB before CPU access.
    #[inline(never)]
    fn invalidate_pascal_bar1(&self, table: u64) -> Result<(), i32> {
        self.wait_pascal_mmu(0x00ff_0000)?;
        let ops = mmu_v2_pascal::encode_tlb_invalidate_mmio(mmu_v2_pascal::TlbInvalidateParams {
            pdb_phys: table,
            pdb_is_sysmem: false,
            all_va: true,
            all_pdb: false,
            replay_mode: 0,
            sys_membar: true,
            ack_type: 1,
            cache_level: 0,
        });
        for op in &ops[..3] {
            let MmioOp::Write32 { reg, mut val } = *op else {
                return Err(-22);
            };
            if reg == mmu_v2_pascal::NV_PFB_PRI_MMU_INVALIDATE {
                val |= 1 << 2; // HUB_ONLY (BAR address space)
            }
            let rc = unsafe { nv_rs_pci_write32(self.pci, u64::from(reg), val) };
            if rc != 0 {
                return Err(rc);
            }
        }
        self.wait_pascal_mmu(1 << 15)?;
        self.flush_pascal_bar1()
    }

    /// Verify the reserved pool before making a BAR1 USERD base visible to PFIFO.
    #[inline(never)]
    fn bind_pascal_userd_bar1(&mut self, data: u64, bytes: u64) -> Result<(), i32> {
        use nv_rs_core::gpu::legacy_hal::mmu_v2_pascal::Bar1VramSpan as Span;
        use nv_rs_core::mmu::{bar1_setup::BAR1_BLOCK, ramin};

        let reg = u64::from(BAR1_BLOCK);
        let previous = self.read_pascal_register(BAR1_BLOCK).ok_or(-5)?;
        let userd_reg = u64::from(nv_rs_core::fifo::load::BAR1_USERD_BASE);
        let previous_userd = self.read_pascal_register(userd_reg as u32).ok_or(-5)?;
        if self.pascal_userd_bar1.is_some()
            || previous & (1 << 31) != 0
            || previous_userd & (1 << 28) != 0
            || !self.wait_pascal_bar1_bind()
        {
            return Err(-16);
        }
        let mut aperture = 0;
        if unsafe { nv_rs_pci_bar1_bytes(self.pci, &mut aperture) } != 0
            || Span::VA + bytes > aperture
        {
            return Err(-22);
        }
        let table = self
            .alloc_vram(Span::TABLE_BYTES + Span::PAGE, Span::PAGE)
            .ok_or(-12)?;
        let layout = Span::new(table, data, bytes).ok_or(-22)?;
        let instance = table + Span::TABLE_BYTES;
        let pdb = ramin::encode_pdb(
            Some(ramin::RootDescriptor {
                dma_address: table,
                aperture: ramin::Aperture::Video,
                volatile: false,
            }),
            ramin::Target::Base,
            false,
            ramin::BaseFeatures {
                version2: true,
                big_page_64k: true,
            },
        )
        .map_err(|_| -22)?;
        self.pramin_zero_pascal_checked(table, Span::TABLE_BYTES + Span::PAGE)?;
        for (offset, word) in layout.directories() {
            self.pramin_write64(table + offset, word);
        }
        for page in 0..(bytes / Span::PAGE) as u16 {
            let (offset, word) = layout.pte(page).ok_or(-22)?;
            self.pramin_write64(table + offset, word);
        }
        self.pramin_write32(instance + u64::from(pdb.low.offset), pdb.low.value);
        self.pramin_write32(instance + u64::from(pdb.high.offset), pdb.high.value);
        let limit = Span::VA + bytes - 1;
        self.pramin_write64(instance + 0x208, limit);
        let samples = [(0x400, 0x73c1_0001), (bytes - 4, 0x73c1_0002)];
        for (off, value) in samples {
            self.pramin_write32(data + off, value);
        }
        let flushed = self.flush_pascal_bar1();
        let valid = flushed.is_ok()
            && self.pramin_read32_checked(instance + u64::from(pdb.low.offset))
                == Some(pdb.low.value)
            && self.pramin_read32_checked(instance + u64::from(pdb.high.offset)) == Some(pdb.high.value)
            && self.pramin_read32_checked(instance + 0x208) == Some(limit as u32)
            && self.pramin_read32_checked(instance + 0x20c) == Some((limit >> 32) as u32)
            && self.pascal_bar1_tables_match(&layout, table, bytes)
            && samples
                .iter()
                .all(|&(off, expected)| self.pramin_read32_checked(data + off) == Some(expected));
        unsafe { nv_rs_bringup_note(self.pci, 0x4c47_007a, u32::from(valid)) };
        let mapped = if valid {
            unsafe { nv_rs_pci_bar1_map(self.pci, Span::VA, bytes) }
        } else {
            -5
        };
        if mapped != 0 {
            for (off, _) in samples {
                self.pramin_write32(data + off, 0);
            }
            self.flush_bus();
            return Err(mapped);
        }

        let bind = (1 << 31) | (instance >> 12) as u32;
        let userd = (1 << 28) | (Span::VA >> 12) as u32;
        self.pascal_userd_bar1 = Some(PascalUserdBar1 {
            data,
            bytes,
            previous_block: previous,
            previous_userd,
            programmed_block: bind,
            programmed_userd: userd,
            ready: false,
        });
        let result = (|| {
            self.write_pascal_register(reg, bind)?;
            if !self.wait_pascal_bar1_bind() || self.read_pascal_register(BAR1_BLOCK) != Some(bind) {
                return Err(-5);
            }
            let invalidate = self.invalidate_pascal_bar1(table);
            unsafe {
                nv_rs_bringup_note(self.pci, 0x4c47_007b, invalidate.err().unwrap_or(0) as u32)
            };
            invalidate?;
            for (off, expected) in samples {
                let mut value = 0;
                let rc = unsafe { nv_rs_pci_bar1_read32(self.pci, off, &mut value) };
                unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0072, value) };
                if rc != 0 || value != expected {
                    return Err(-5);
                }
                let rc = unsafe { nv_rs_pci_bar1_write32(self.pci, off, !expected) };
                if rc != 0 {
                    return Err(rc);
                }
            }
            self.flush_pascal_bar1()?;
            for (off, expected) in samples {
                let observed = self.pramin_read32_checked(data + off);
                unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0073, observed.unwrap_or(u32::MAX)) };
                if observed != Some(!expected) {
                    return Err(-5);
                }
            }
            Ok(())
        })();
        unsafe { nv_rs_pci_bar1_unmap(self.pci) };
        for (off, _) in samples {
            self.pramin_write32(data + off, 0);
        }
        let flushed = self.flush_pascal_bar1();
        if let Err(error) = result.and(flushed) {
            self.restore_pascal_userd_bar1()?;
            return Err(error);
        }
        if self.write_pascal_register(userd_reg, userd).is_err()
            || self.read_pascal_register(userd_reg as u32) != Some(userd)
        {
            self.restore_pascal_userd_bar1()?;
            return Err(-5);
        }
        if let Some(binding) = &mut self.pascal_userd_bar1 {
            binding.ready = true;
        }
        unsafe { nv_rs_bringup_note(self.pci, 0x4c47_0075, userd) };
        Ok(())
    }

    #[inline(never)]
    fn pascal_bar1_tables_match(
        &self,
        layout: &mmu_v2_pascal::Bar1VramSpan,
        table: u64,
        bytes: u64,
    ) -> bool {
        use mmu_v2_pascal::Bar1VramSpan as Span;

        let matches = |offset, word: u64| {
            self.pramin_read32_checked(table + offset) == Some(word as u32)
                && self.pramin_read32_checked(table + offset + 4) == Some((word >> 32) as u32)
        };
        layout
            .directories()
            .into_iter()
            .all(|(offset, word)| matches(offset, word))
            && (0..(bytes / Span::PAGE) as u16).all(|page| {
                layout
                    .pte(page)
                    .is_some_and(|(offset, word)| matches(offset, word))
            })
    }

    pub(crate) fn has_pascal_userd_bar1(&self) -> bool {
        self.pascal_userd_bar1.is_some()
    }

    fn live_pascal_userd(&self) -> Option<PascalUserdBar1> {
        use nv_rs_core::{fifo::load::BAR1_USERD_BASE, mmu::bar1_setup::BAR1_BLOCK};

        let binding = self.pascal_userd_bar1?;
        (self.active
            && binding.ready
            && self.read_pascal_register(BAR1_BLOCK) == Some(binding.programmed_block)
            && self.read_pascal_register(BAR1_USERD_BASE) == Some(binding.programmed_userd))
            .then_some(binding)
    }

    pub(crate) fn pascal_userd_offset(&self, address: u64, length: u64, block: u32) -> Option<u64> {
        use nv_rs_core::gpu::legacy_hal::mmu_v2_pascal::Bar1VramSpan as Span;

        let binding = self.live_pascal_userd()?;
        let delta = address.checked_sub(binding.data)?;
        let slot_bytes = nv_rs_core::fifo::USERD_BYTES as u64;
        let pool_bytes = u64::from(self.num_channels) * slot_bytes;
        (length != 0
            && delta < pool_bytes
            && delta / Span::PAGE == u64::from(block)
            && length <= slot_bytes - delta % slot_bytes
            && length <= pool_bytes - delta)
            .then_some(Span::VA + delta)
    }

    #[inline(never)]
    fn init_pascal_userd_bar1(&mut self, chip: ChipId) -> Result<(), i32> {
        use nv_rs_core::gpu::mc_load::PMC_ENABLE;
        const PMC_ENABLE_PFIFO: u32 = 1 << 8;
        const PFIFO_INTR: u32 = 0x2100;
        use mmu_v2_pascal::Bar1VramSpan as Span;

        if !matches!(chip, ChipId::Gp100 | ChipId::Gp104) {
            return Ok(());
        }
        let pmc = self.read_pascal_register(PMC_ENABLE).ok_or(-5)?;
        if pmc & PMC_ENABLE_PFIFO == 0 || self.read_pascal_register(PFIFO_INTR).is_none() {
            return Err(-95);
        }
        let bytes = (u64::from(self.num_channels) * nv_rs_core::fifo::USERD_BYTES as u64)
            .next_multiple_of(Span::PAGE);
        if bytes == 0 || bytes > Span::VA {
            return Err(-22);
        }
        let cursor = self.vram_cursor;
        let data = self.alloc_vram(bytes, Span::PAGE).ok_or(-12)?;
        let result = self.bind_pascal_userd_bar1(data, bytes);
        if result.is_err() && self.pascal_userd_bar1.is_none() {
            self.vram_cursor = cursor;
        }
        result
    }

    /// Halts FECS/GPCCS and puts PGRAPH into reset (`NV_PMC_ENABLE` bit 12 = 0), returning
    /// `true` only when the halt and reset writes succeed and readbacks confirm FECS/GPCCS
    /// halted and bit 12 clear (rejecting `u32::MAX` and `0xbad0_0000..=0xbadf_ffff`).
    #[inline(never)]
    fn confirm_pgraph_in_reset(&self) -> bool {
        if self.pci.is_null() {
            return false;
        }
        confirm_gm107_reset_with_io(
            Gm107QuarantineReq::PGRAPH,
            |reg| self.read_pci_checked(reg),
            |reg, val| self.write_pascal_register(reg, val).is_ok(),
            |us| unsafe { nv_rs_os_busy_us(us) },
        )
    }

    /// Activates the live engine for a Maxwell (`GM107`–`GM206`) or Pascal (`GP100`–`GP108`)
    /// GPU using `nv_rs_core::gpu::legacy_hal`.
    #[inline(never)]
    pub fn activate_legacy(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        profile: &'static LegacyChipProfile,
        main_ctx_size: u64,
        vram_bytes: u64,
        vram_probed: bool,
        golden: Option<&nv_rs_core::gpu::gr_golden::GoldenRegions<'_>>,
    ) -> Result<(), i32> {
        if self.gm107_quarantined_gpu.is_some() {
            // Quarantine must be cleared BEFORE booting FECS/GPCCS on the owning GPU.
            return Err(-5);
        }
        self.gpu_id = gpu_id;
        self.pci = pci;
        self.owner_pci_token = pci as usize;
        self.removed_teardown_io = false;
        self.arch_mode = if profile.id.is_maxwell() {
            EngineArchMode::Maxwell(profile.id)
        } else {
            EngineArchMode::Pascal(profile.id)
        };
        self.num_channels = profile.max_channels;
        let (cursor, floor, _video_last) = nv_rs_core::mmu::vram::legacy_vram_window(vram_bytes);
        self.vram_floor = floor;
        self.vram_cursor = cursor;
        if vram_probed {
            if let Err(error) = self.init_pascal_userd_bar1(profile.id) {
                unsafe { nv_rs_bringup_note(pci, 0x4c47_0074, error as u32) };
                // On an uncertain rollback, abort before publishing the engine.
                if self.has_pascal_userd_bar1() {
                    let _ = self.restore_pascal_userd_bar1();
                    self.pci = core::ptr::null_mut();
                    if self.pascal_userd_bar1.is_none() {
                        self.gpu_id = 0;
                        self.owner_pci_token = 0;
                    }
                    return Err(error);
                }
            }
        }
        self.reset_mig_and_pmu_defaults(true);
        self.used_runlists = 0;
        self.tracked_tsgs.clear_and_free();
        self.tracked_channels.clear_and_free();
        if let Some(dummy) = self.alloc_vram(0x1000, 0x1000) {
            self.pramin_zero(dummy, 0x1000);
            self.dummy_page = dummy;
        }
        for rl in 0..MAX_RUNLISTS {
            for b in 0..2 {
                if let Some(addr) = self.alloc_vram(RUNLIST_BYTES, 0x1000) {
                    self.runlist_bufs[rl][b] = addr;
                }
            }
            self.runlist_flip[rl] = 0;
            self.runlist_pending[rl] = [false; 2];
        }
        let main_sz = if main_ctx_size != 0 {
            main_ctx_size.div_ceil(0x1000) * 0x1000
        } else {
            0x18_0000
        };
        self.gr_ctx_sizes[0] = ContextBuffer {
            size: main_sz,
            alignment: 0x1000,
        };
        self.gr_ctx_sizes[1] = ContextBuffer {
            size: 0x1000,
            alignment: 0x1000,
        };
        self.gr_ctx_count = 2;
        if profile.id == ChipId::Gm107 {
            let abort_gm107 = |this: &mut Self, err: i32, reset_gr: bool| -> Result<(), i32> {
                if reset_gr && !this.confirm_pgraph_in_reset() {
                    // Could not confirm PGRAPH is in reset: quarantine this slot tied to its
                    // exact GPU ID so unrelated GPUs cannot claim it and this GPU cannot reuse
                    // scratch/golden VRAM until a reset readback confirms before Falcon boot.
                    this.gm107_quarantined_gpu = Some(this.gpu_id);
                }
                this.gr_ctx_vram = 0;
                this.bundle_cb_phys = 0;
                this.pagepool_phys = 0;
                this.attrib_cb_phys = 0;
                this.attrib_cb_size = 0;
                this.mapped_global_roots.clear_and_free();
                this.maxwell_uvm_roots.clear_and_free();
                if this.has_pascal_userd_bar1() {
                    let _ = this.restore_pascal_userd_bar1();
                }
                this.pci = core::ptr::null_mut();
                if this.pascal_userd_bar1.is_none() && this.gm107_quarantined_gpu.is_none() {
                    this.gpu_id = 0;
                    this.owner_pci_token = 0;
                }
                this.active = false;
                Err(err)
            };
            let Some(regions) = golden else {
                return abort_gm107(self, -2, true);
            };
            let Some(ctx_vram) = self.alloc_vram(main_sz, 0x1000) else {
                return abort_gm107(self, -12, true);
            };
            if !self.pramin_zero_ok(ctx_vram, main_sz) {
                return abort_gm107(self, -5, true);
            }
            self.gr_ctx_vram = ctx_vram;
            if !self.pramin_write32_checked(ctx_vram + 0x1c, 1) {
                return abort_gm107(self, -5, true);
            }
            let Some(scratch_inst) = self.alloc_vram(0x1000, 0x1000) else {
                return abort_gm107(self, -12, true);
            };
            if !self.pramin_zero_ok(scratch_inst, 0x1000) {
                return abort_gm107(self, -5, true);
            }
            let Some(global_cbs) =
                self.setup_golden_instance_block_v1(scratch_inst, ctx_vram, main_sz)
            else {
                return abort_gm107(self, -5, true);
            };
            struct LatchingGrIo<'a> {
                eng: &'a LiveEngine,
                first_io_err: Option<i32>,
            }
            impl nv_rs_core::gpu::gr_golden::Io for LatchingGrIo<'_> {
                fn read32(&mut self, offset: u32) -> u32 {
                    match self.eng.read_pci_checked(u64::from(offset)) {
                        Some(val) if !nv_rs_core::gpu::gr_golden::is_pri_error(val) => val,
                        Some(val) => {
                            if self.first_io_err.is_none() {
                                self.first_io_err = Some(-5);
                            }
                            val
                        }
                        None => {
                            if self.first_io_err.is_none() {
                                self.first_io_err = Some(-5);
                            }
                            u32::MAX
                        }
                    }
                }
                fn read32_diag(&mut self, offset: u32) -> u32 {
                    self.eng
                        .read_pci_checked(u64::from(offset))
                        .unwrap_or(u32::MAX)
                }
                fn write32(&mut self, offset: u32, value: u32) {
                    if let Err(err) = self.eng.write_pascal_register(u64::from(offset), value) {
                        if self.first_io_err.is_none() {
                            self.first_io_err = Some(err);
                        }
                    }
                }
                fn delay_us(&mut self, microseconds: u32) {
                    unsafe { nv_rs_os_busy_us(microseconds) };
                }
            }
            let mut golden_io = LatchingGrIo {
                eng: self,
                first_io_err: None,
            };
            let out = nv_rs_core::gpu::gr_golden::create_golden_diag_gm107(
                &mut golden_io,
                scratch_inst,
                regions,
                &global_cbs,
            );
            let io_err = golden_io.first_io_err;
            let step_note = if out.unload_failed {
                out.step | 0x8000_0000
            } else {
                out.step
            };
            unsafe {
                nv_rs_bringup_note(pci, NOTE_GOLDEN, out.status.0);
                nv_rs_bringup_note(pci, NOTE_GOLDEN_STEP, step_note);
                nv_rs_bringup_note(pci, NOTE_GOLDEN_MB0, out.fecs_mailbox0);
                nv_rs_bringup_note(pci, NOTE_GOLDEN_STAT, out.gr_status);
            }
            if out.status != NvStatus::OK || io_err.is_some() {
                // Quiesce/reset PGRAPH before aborting so FECS/GPCCS cannot retain
                // `scratch_inst` or publish a golden image missing a rejected PCI write.
                return abort_gm107(self, -5, true);
            }
            if self.write_pascal_register(0x40_0100, 0xffff_ffff).is_err() {
                return abort_gm107(self, -5, true);
            }
            let Some(ctl) = self.read_pascal_register(0x40_0500) else {
                return abort_gm107(self, -5, true);
            };
            if self
                .write_pascal_register(0x40_0500, ctl | 0x0001_0001)
                .is_err()
                || !self.flush_bus_ok()
            {
                return abort_gm107(self, -5, true);
            }
            self.active = true;
            self.arm_pgraph_irq();
            return Ok(());
        }
        if let Some(ctx_vram) = self.alloc_vram(main_sz, 0x1000) {
            self.pramin_zero(ctx_vram, main_sz);
            self.gr_ctx_vram = ctx_vram;
        }
        self.active = true;
        Ok(())
    }

    /// Configures MIG hardware capability based on GPU architecture family:
    /// Ampere (`GA100`+), Hopper (`GH100`), Blackwell (`GB100`+) support MIG;
    /// Volta (`GV100`), Maxwell, Pascal remain hardware-faithfully disabled.
    #[allow(dead_code)]
    pub fn configure_mig_for_arch(&mut self, family: ArchFamily) {
        let supported = matches!(
            family,
            ArchFamily::Ampere
                | ArchFamily::Hopper
                | ArchFamily::Blackwell1
                | ArchFamily::Blackwell2
                | ArchFamily::Rubin
        );
        self.mig_mgr.hw_supported = supported;
        self.mig_mgr.static_info_ready = supported;
    }

    #[allow(dead_code)]
    pub fn mig_set_mode(&mut self, enable: bool) -> NvStatus {
        match self.mig_mgr.set_mig_mode(enable) {
            Ok(()) => NvStatus::OK,
            Err(code) => NvStatus(code),
        }
    }

    #[allow(dead_code)]
    pub fn mig_create_gpu_instance(
        &mut self,
        swizzle_id: u32,
        profile: MigGiProfile,
    ) -> Result<MigGpuInstance, NvStatus> {
        self.mig_mgr
            .create_gpu_instance(swizzle_id, profile)
            .map_err(NvStatus)
    }

    #[allow(dead_code)]
    pub fn mig_create_compute_instance(
        &mut self,
        gi_swizzle_id: u32,
        gpc_count: u8,
    ) -> Result<MigComputeInstance, NvStatus> {
        self.mig_mgr
            .create_compute_instance(gi_swizzle_id, gpc_count)
            .map_err(NvStatus)
    }

    #[allow(dead_code)]
    pub fn mig_get_partition(&self, swizzle_id: u32) -> Result<MigGpuInstance, NvStatus> {
        self.mig_mgr
            .get_partition_by_swizzle_id(swizzle_id)
            .map_err(NvStatus)
    }

    /// Dynamic PMU thermal/fan/power/P-state control loop tick:
    /// reads `NV_THERM_TEMP1_SENSOR_TSENSE(0)` (`0x20460`), evaluates `ThermalPolicyState`,
    /// updates `FanPolicyState` PWM curve, and steps `ClockPerfTable` P-state when throttling.
    #[inline(never)]
    pub fn pmu_control_tick(&mut self) -> (NvTemp, ThermalThrottleLevel, u8) {
        let raw = self.rd32(u64::from(NV_THERM_TEMP1_SENSOR_TSENSE_BASE));
        let temp = if (raw & 0x6000_0000) != 0 {
            NvTemp::from_tsense_raw(raw)
        } else {
            NvTemp::from_celsius(45)
        };
        let level = self.thermal_policy.evaluate(temp);
        self.last_throttle = level;
        let pct = self.fan_policy.curve_pct(
            temp,
            NvTemp::from_celsius(40),
            self.thermal_policy.target_temp,
        );
        self.fan_policy.current_pct = pct;
        let target_pstate = match level {
            ThermalThrottleLevel::Nominal => 0,
            ThermalThrottleLevel::AcousticCap | ThermalThrottleLevel::HardwareSlowdown => 2,
            ThermalThrottleLevel::EmergencyShutdown => 8,
        };
        let _ = self.clock_perf.set_pstate(target_pstate);
        (temp, level, pct)
    }

    /// `_nv058605rm` (`0x20802609`): serialize 0x38-byte power policy status.
    #[inline(never)]
    pub fn pmu_get_power_status(&self, out: &mut [u8; 0x38]) -> NvStatus {
        match self.power_policy.serialize_status_0x38(out) {
            Ok(()) => NvStatus::OK,
            Err(code) => NvStatus(code),
        }
    }

    /// `_nv058606rm` (`0x20802620`): apply 0x38-byte power policy control and latch 16B PMU RPC.
    #[inline(never)]
    pub fn pmu_apply_power_control(&mut self, inp: &[u8; 0x38]) -> NvStatus {
        match self.power_policy.apply_control_0x38(inp) {
            Ok(rpc) => {
                self.last_pmu_rpc = rpc;
                NvStatus::OK
            }
            Err(code) => NvStatus(code),
        }
    }

    /// `_nv058570rm` (`0x20802608`): return fan cooler control mode (`0=Auto, 1=Manual, 2=Unsupported`).
    pub const fn pmu_get_fan_mode(&self) -> u8 {
        self.fan_policy.mode as u8
    }

    /// `_nv058684rm` (`0x20802607`): validate single clock domain bit.
    pub const fn pmu_validate_clock_domain(&self, domain_bit: u32) -> NvStatus {
        match self.clock_perf.validate_single_domain(domain_bit) {
            Ok(()) => NvStatus::OK,
            Err(code) => NvStatus(code),
        }
    }

    /// `_nv058506rm` (`0x20802069`): read perf counter by index (`0..5`).
    #[allow(dead_code)]
    pub const fn pmu_get_perf_counter(&self, index: u32) -> Result<u32, NvStatus> {
        match self.clock_perf.get_perf_counter(index) {
            Ok(v) => Ok(v),
            Err(code) => Err(NvStatus(code)),
        }
    }

    /// Clears GV100 PGRAPH HWW / SM warp+global exception status registers matching
    /// 580.178.04 (`_nv032269rm` + `_nv032291rm`) so `NV_PGRAPH_INTR` bit 21 (`0x200000`)
    /// deasserts and FECS can preempt the faulting TSG cleanly.
    #[inline(never)]
    pub fn rc_clear_pgraph_exceptions(&mut self) {
        if !self.active || self.pci.is_null() {
            return;
        }
        // Clear FE / MEMFMT / SKED HWW ESRs (bit 30 = RESET, `_nv032269rm`).
        for reg in [0x40_4000u64, 0x40_4600, 0x40_4490] {
            let v = self.rd32(reg);
            self.wr32(reg, v | 0x4000_0000);
        }
        // Broadcast TPC (`0x419800`): GV100 SM0/SM1 HWW warp & global ESRs (`_nv032291rm`).
        // SM0/SM1 HWW_WARP_ESR (`+0x730` / `+0x7b0`) = 0;
        // SM0/SM1 HWW_GLOBAL_ESR (`+0x734` / `+0x7b4`) = W1C;
        // TPC SM_HWW_GLOBAL_ESR (`+0x614`) = W1C.
        self.wr32(0x41_9f30, 0);
        self.wr32(0x41_9fb0, 0);
        self.wr32(0x41_9f34, 0xffff_ffff);
        self.wr32(0x41_9fb4, 0xffff_ffff);
        self.wr32(0x41_9e14, 0xffff_ffff);
        // Broadcast GPC HWW ESRs (`_nv032269rm` / `_nv032296rm` / `_nv032287rm`).
        for reg in [0x41_8900u64, 0x41_8824, 0x41_9028] {
            let v = self.rd32(reg);
            if v != u32::MAX {
                self.wr32(reg, v | 0x4000_0000);
            }
        }
        // Acknowledge PGRAPH_INTR and ensure PGRAPH_FIFO is enabled.
        for _ in 0..16 {
            let gr_intr = self.rd32(0x40_0100);
            if gr_intr == 0 || gr_intr == u32::MAX {
                break;
            }
            self.wr32(0x40_0100, gr_intr);
            let ctl = self.rd32(0x40_0500);
            if ctl != u32::MAX && (ctl & 1) == 0 {
                self.wr32(0x40_0500, ctl | 1);
            }
        }
        self.flush_bus();
    }

    /// Clears post-fault HUB/PFIFO/PGRAPH exception interrupts, resets stuck PGRAPH ctxsw
    /// state, preempts `runlist`, and drains PGRAPH back to idle.
    /// Returns `(gr_status_0x400700, fecs_ctx_0x409b00, eng_status_0x2640)`.
    #[inline(never)]
    pub fn rc_clear_engine_faults(&mut self, runlist: u32) -> (u32, u32, u32) {
        if !self.active || self.pci.is_null() {
            return (0, 0, 0);
        }
        let rl_bit = 1u32 << (runlist & 31);
        // 1. Disable scheduling on the faulting runlist (`0x2630`).
        let sched = self.rd32(SCHED_DISABLE_REG);
        if sched == u32::MAX {
            return (u32::MAX, u32::MAX, u32::MAX);
        }
        self.wr32(SCHED_DISABLE_REG, sched | rl_bit);

        // 2. Cancel any remaining stalled replayable faults if HUB fault bit (bit 9) is asserted,
        //    and clear `NV_PFB_PRI_MMU_FAULT_STATUS` (`0x100e60` bit 31 = VALID_CLEAR).
        let pmc0 = self.rd32(0x100);
        if pmc0 != u32::MAX && (pmc0 & 0x200) != 0 {
            for _ in 0..10_000 {
                let v = self.rd32(0x10_0c80);
                if v == u32::MAX || (v & 0x00ff_0000) != 0 {
                    break;
                }
            }
            self.wr32(0x10_0cb8, 0);
            self.wr32(0x10_0cec, 0);
            // TRIGGER | ALL_VA | ALL_PDB | REPLAY_CANCEL_GLOBAL (4<<3) | SYS_MEMBAR | ACK_GLOBALLY
            self.wr32(0x10_0cbc, 0x8000_00e3);
            for _ in 0..10_000 {
                let v = self.rd32(0x10_0c80);
                if v == u32::MAX || (v & 0x8000) != 0 {
                    break;
                }
            }
        }
        let fstat = self.rd32(0x10_0e60);
        if fstat != 0 && fstat != u32::MAX {
            self.wr32(0x10_0e60, 0x8000_0000);
        }
        self.rc_clear_pgraph_exceptions();

        // 3. Isolate the faulted engine in PFIFO (`_nv028316rm` -> `_nv028297rm`):
        //    mask `NV_PFIFO_INTR_EN_0` bit 28 (`0x2140`), trigger `0x2a30 + eng*4 = 0x100`,
        //    poll & W1C `0x259c`, then restore `0x2140`.
        let eng_reg = 0x2a30u64 + u64::from(runlist & 31) * 4;
        let saved_intr_en = self.rd32(0x2140);
        if saved_intr_en == u32::MAX {
            let cur_sched = self.rd32(SCHED_DISABLE_REG);
            if cur_sched != u32::MAX {
                self.wr32(SCHED_DISABLE_REG, cur_sched & !rl_bit);
            }
            return (u32::MAX, u32::MAX, u32::MAX);
        }
        self.wr32(0x2140, saved_intr_en & 0xefff_ffff);
        self.wr32(eng_reg, 0x100);
        for _ in 0..10_000 {
            let fault_id = self.rd32(0x259c);
            if fault_id == u32::MAX {
                break;
            }
            if fault_id != 0 {
                self.wr32(0x259c, fault_id);
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        self.wr32(0x2140, saved_intr_en);

        // 4. Exact 580.178.04 `_nv033167rm` (`grHaltAndReset`): if PGRAPH is still busy
        //    or stuck on a faulted context, reset GR0 via `NV_PMC_ENABLE` bit 12 + re-run
        //    GR StateLoad (`_nv033298rm`) + PMU ACR FECS/GPCCS bootstrap (`_nv033633rm`)
        //    on the live runtime bring-up thread. Fall back to FECS ctxsw pulse if runtime
        //    reset is unavailable.
        if self.rd32(0x40_0700) != 0
            || (self.rd32(0x40_9b00) & 0x8000_0000) != 0
            || (self.rd32(0x2640) & 0x8000_0000) != 0
        {
            let reset_rc = unsafe { nv_rs_runtime_request_gr_reset(self.pci) };
            if reset_rc != 0 {
                for clk_reg in [0x40_988cu64, 0x41_a88c, 0x40_8a14] {
                    let v = self.rd32(clk_reg);
                    self.wr32(clk_reg, v | 0x10);
                    let _ = self.rd32(clk_reg);
                }
                self.wr32(0x40_9614, 0x70);
                unsafe { nv_rs_os_busy_us(10) };
                let _ = self.rd32(0x40_9614);
                self.wr32(0x40_9614, 0x770);
                unsafe { nv_rs_os_busy_us(10) };
                let _ = self.rd32(0x40_9614);
                for clk_reg in [0x40_988cu64, 0x41_a88c, 0x40_8a14] {
                    let v = self.rd32(clk_reg);
                    self.wr32(clk_reg, v & !0x10);
                    let _ = self.rd32(clk_reg);
                }
            }
            let cur_ctx = self.rd32(0x40_9b00);
            self.wr32(0x40_9b00, cur_ctx & 0x7fff_ffff);
            self.rc_clear_pgraph_exceptions();
        }

        // 5. Clear PFIFO engine fault state (`_nv028142rm`: `0x2a30 + eng*4 = 0`;
        //    `_nv028126rm` / `_nv028124rm`: `0x262c = 1 << runlist`), clear
        //    `NV_PFB_PRI_MMU_FAULT_STATUS` (`0x100e60`), and invalidate MMU TLB.
        self.wr32(eng_reg, 0);
        self.wr32(0x262c, rl_bit);
        if self.rd32(0x10_0e60) != 0 {
            self.wr32(0x10_0e60, 0x8000_0000);
        }
        self.wr32(MMU_INVALIDATE_PDB_REG, 0);
        self.wr32(MMU_INVALIDATE_UPPER_REG, 0);
        // Global HUB + GPC TLB invalidate + REPLAY_START_ACK_ALL so replayable faults
        // are un-cancelled and all TLB entries are flushed.
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00d3);
        for _ in 0..10_000 {
            let v = self.rd32(MMU_INVALIDATE_REG);
            if v == u32::MAX || v & 0x8000_0000 == 0 {
                break;
            }
        }
        self.wr32(MMU_INVALIDATE_REG, 0x8000_00c3);
        for _ in 0..10_000 {
            let v = self.rd32(MMU_INVALIDATE_REG);
            if v == u32::MAX || v & 0x8000_0000 == 0 {
                break;
            }
        }
        self.flush_bus();
        self.arm_pgraph_irq();

        // 6. Preempt the runlist (`0x2638`) and re-enable scheduling (`0x2630`).
        self.wr32(RUNLIST_PREEMPT_REG, rl_bit);
        for _ in 0..50_000 {
            let v = self.rd32(RUNLIST_PREEMPT_REG);
            if v == u32::MAX || (v & rl_bit) == 0 {
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        let sched = self.rd32(SCHED_DISABLE_REG);
        if sched != u32::MAX {
            self.wr32(SCHED_DISABLE_REG, sched & !rl_bit);
        }

        // 5. Acknowledge PFIFO runlist and top-level PFIFO interrupts.
        let rl_evt = self.rd32(0x2a00);
        if rl_evt != 0 && rl_evt != u32::MAX {
            self.wr32(0x2a00, rl_evt);
        }
        let fifo = self.rd32(0x2100);
        if fifo != u32::MAX {
            if (fifo & 1) != 0 {
                let _ = self.rd32(0x252c);
            }
            let fifo_w1c = fifo & !0x4000_0000;
            if fifo_w1c != 0 {
                self.wr32(0x2100, fifo_w1c);
            }
        }
        self.flush_bus();
        let _ = nv_rs_core::gpu::gr_golden::wait_gr_idle(self);
        (
            self.rd32(0x40_0700),
            self.rd32(0x40_9b00),
            self.rd32(0x2640),
        )
    }

    /// Services pending PFIFO runlist events (`0x2a00`, `_nv028258rm`) and PGRAPH
    /// interrupts/SW methods (`0x400100`, `_nv032696rm` -> `_nv031677rm`:
    /// `0x023c` `_nv033593rm`, `0x0238` `_nv033606rm`, `0x0250` `_nv033585rm`).
    #[inline(never)]
    pub fn service_interrupts(&mut self) {
        if !self.active || self.pci.is_null() {
            return;
        }
        let fifo = self.rd32(0x2100);
        if fifo == u32::MAX {
            return;
        }
        if (fifo & 0x4000_0000) != 0 {
            let rl_evt = self.rd32(0x2a00);
            if rl_evt != 0 && rl_evt != u32::MAX {
                self.wr32(0x2a00, rl_evt);
            }
        }
        if (fifo & !0x4000_0000) != 0 {
            self.clear_pfifo_pbdma_intrs();
        }
        for _ in 0..64 {
            let gr_intr = self.rd32(0x40_0100);
            if gr_intr == 0 || gr_intr == u32::MAX {
                break;
            }
            if (gr_intr & 0x10) != 0 {
                let trap_addr = self.rd32(0x40_0704);
                let trap_data = self.rd32(0x40_0708);
                let method = trap_addr & 0x3ffc;
                let ctl = self.rd32(0x40_0500);
                self.wr32(0x40_0500, ctl | 0x1_0000);
                match method {
                    // NVC3C0_SET_RESERVED_SW_METHOD07 (`_nv033593rm`, slot +0xb70)
                    0x023c => match trap_data & 3 {
                        1 => {
                            let v = self.rd32(0x40_7024);
                            self.wr32(0x40_7024, v & !0x0200_0000);
                        }
                        2 => {
                            let v = self.rd32(0x40_7024);
                            self.wr32(0x40_7024, v | 0x0200_0000);
                        }
                        _ => {}
                    },
                    // NVC3C0_SET_RESERVED_SW_METHOD06 (`_nv033606rm`, slot +0xb60)
                    0x0238 => {
                        let mut v = self.rd32(0x41_9bf0);
                        if (trap_data & 2) != 0 {
                            v |= 0x20;
                        } else {
                            v &= !0x20;
                        }
                        if (trap_data & 4) != 0 {
                            v |= 0x400;
                        } else {
                            v &= !0x400;
                        }
                        self.wr32(0x41_9bf0, v);
                    }
                    // NVC3C0_SET_RESERVED_SW_METHOD12 (`_nv033585rm`, slot +0xb78)
                    0x0250 => {
                        let v = self.rd32(0x41_9bf0);
                        let next = if (trap_data & 1) != 0 {
                            v | 0x1000_0000
                        } else {
                            v & !0x1000_0000
                        };
                        self.wr32(0x41_9bf0, next);
                    }
                    _ => {}
                }
                self.wr32(0x40_0100, 0x10);
            }
            let other = gr_intr & !0x10;
            if other != 0 {
                self.wr32(0x40_0100, other);
            }
            let ctl = self.rd32(0x40_0500);
            if (ctl & 1) == 0 {
                self.wr32(0x40_0500, ctl | 1);
            }
        }
    }
}

impl nv_rs_core::gpu::gr_golden::Io for LiveEngine {
    fn read32(&mut self, offset: u32) -> u32 {
        self.rd32(u64::from(offset))
    }
    fn write32(&mut self, offset: u32, value: u32) {
        self.wr32(u64::from(offset), value);
    }
    fn delay_us(&mut self, microseconds: u32) {
        unsafe { nv_rs_os_busy_us(microseconds) };
    }
}

impl RegisterIo for LiveEngine {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        Ok(self.rd32(u64::from(offset)))
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.wr32(u64::from(offset), value);
        Ok(())
    }
}

#[inline]
fn runlist_wait_loop(mut read_eng_rl: impl FnMut() -> u32, mut delay_1us: impl FnMut()) -> bool {
    for _ in 0..50_000 {
        let v = read_eng_rl();
        if v == u32::MAX {
            return false;
        }
        if (v & (1 << 20)) == 0 {
            return true;
        }
        delay_1us();
    }
    false
}

#[inline]
fn preempt_wait_loop(
    timeout_us: Option<u32>,
    mut read_preempt: impl FnMut() -> u32,
    mut delay_1us: impl FnMut(),
) -> NvStatus {
    let budget = timeout_us.unwrap_or(50_000);
    let mut elapsed = 0u32;
    loop {
        let v = read_preempt();
        if v == u32::MAX {
            return NvStatus(0x65);
        }
        if (v & (1 << 20)) == 0 {
            return status::OK;
        }
        if elapsed >= budget {
            return NvStatus(0x65);
        }
        delay_1us();
        elapsed += 1;
    }
}

impl Engine for LiveEngine {
    fn present(&self, gpu: u32) -> bool {
        self.active && self.gpu_id == gpu
    }

    fn kernel_ids(&mut self, _gpu: u32) -> KernelIds {
        KernelIds {
            channel_blocks: 0,
            groups: 0,
            channels: self.num_channels,
        }
    }

    fn engine_runlist(&mut self, _gpu: u32, engine: u32) -> Option<u32> {
        // GV100 PTOP device-info table (BAR0 0x22700, verified on physical 0000:b3:00.0):
        // - Runlist 0: GR0 (0x01), CE0 (0x09), CE1 (0x0a)
        // - Runlist 1: NVDEC0 (0x13)
        // - Runlist 2: NVENC0 (0x1b)
        // - Runlist 3: SEC2 (0x26)
        // - Runlist 4: NVENC1 (0x1c)
        // - Runlist 5: NVENC2 (0x1d)
        // - Runlists 6..=12: CE2..CE8 (0x0b..=0x11)
        match engine {
            // Maxwell: CE2 (engine 11) is GRCE and shares runlist 0 with GR0.
            11 if matches!(self.arch_mode, EngineArchMode::Maxwell(_)) => Some(0),
            9..=17
                if matches!(
                    self.arch_mode,
                    EngineArchMode::Pascal(ChipId::Gp100 | ChipId::Gp102 | ChipId::Gp104)
                ) =>
            {
                let words = (0..64).map(|index| {
                    let offset = mmu_v1::NV_PTOP_DEVICE_INFO_BASE + index * 4;
                    let mut word = 0;
                    // Preserve BAR0 read failures instead of treating them as empty PTOP slots.
                    if unsafe { nv_rs_pci_read32(self.pci, u64::from(offset), &mut word) } == 0 {
                        word
                    } else {
                        u32::MAX
                    }
                });
                legacy_fifo::pascal_copy_runlists(words)?[(engine - 9) as usize].map(u32::from)
            }
            1 | 9 | 10 => Some(0),
            11..=17 => Some(engine - 5),
            0x13 => Some(1),
            0x1b => Some(2),
            0x26 => Some(3),
            0x1c => Some(4),
            0x1d => Some(5),
            _ => None,
        }
    }

    fn ramfc_policy(&mut self, _gpu: u32) -> RamfcPolicy {
        RamfcPolicy {
            flag_3f9: false,
            engine_mode_84c: Some(2),
            subdevice: 0,
        }
    }

    fn timestamp(&mut self, _gpu: u32) -> [u32; 2] {
        for _ in 0..8 {
            let hi1 = self.rd32(TIMER_HI_REG);
            let lo = self.rd32(TIMER_LO_REG);
            let hi2 = self.rd32(TIMER_HI_REG);
            if hi1 == hi2 {
                return [hi1, lo];
            }
        }
        [self.rd32(TIMER_HI_REG), self.rd32(TIMER_LO_REG)]
    }

    fn dummy_page(&mut self, _gpu: u32) -> Option<u64> {
        (self.dummy_page != 0).then_some(self.dummy_page)
    }

    fn default_page_dir(&mut self, _gpu: u32) -> Option<u64> {
        self.ensure_rm_default_pdb()
    }

    fn map_default_sysmem(
        &mut self,
        _gpu: u32,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
    ) -> NvStatus {
        if self
            .map_rm_default_sysmem(va, os_token, start_page, page_count)
            .is_some()
        {
            status::OK
        } else {
            status::NO_MEMORY
        }
    }

    fn map_default_vram(
        &mut self,
        _gpu: u32,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> NvStatus {
        if self
            .map_rm_default_vram(va, vram_phys, size, pte_kind)
            .is_some()
        {
            status::OK
        } else {
            status::NO_MEMORY
        }
    }

    fn unmap_default_vram(&mut self, _gpu: u32, va: u64, size: u64) {
        self.unmap_rm_default_vram(va, size);
    }

    fn unmap_default_vram_checked(
        &mut self,
        _gpu: u32,
        va: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        self.unmap_rm_default_vram_checked(va, size, restore_sparse)
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_sysmem_with_flags(
        &mut self,
        _gpu: u32,
        pdb_phys: u64,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        if pdb_phys != 0 || pte_kind != 0 {
            return status::NOT_SUPPORTED;
        }
        match self.map_rm_default_sysmem_with_flags(
            va,
            os_token,
            start_page,
            page_count,
            read_only,
            volatile,
            restore_sparse,
        ) {
            Ok(()) => status::OK,
            Err(st) => st,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_vram_with_flags(
        &mut self,
        _gpu: u32,
        pdb_phys: u64,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        if pdb_phys != 0 {
            return status::NOT_SUPPORTED;
        }
        match self.map_rm_default_vram_with_flags(
            va,
            vram_phys,
            size,
            pte_kind,
            read_only,
            volatile,
            restore_sparse,
        ) {
            Ok(()) => status::OK,
            Err(st) => st,
        }
    }

    fn clear_last_map_unconfirmed(&mut self, _gpu: u32) {
        self.last_map_unconfirmed = false;
        self.last_map_touched_ptes = false;
    }

    fn take_last_map_unconfirmed(&mut self, _gpu: u32) -> bool {
        let was = self.last_map_unconfirmed;
        self.last_map_unconfirmed = false;
        was
    }

    fn take_last_map_touched_ptes(&mut self, _gpu: u32) -> bool {
        let was = self.last_map_touched_ptes;
        self.last_map_touched_ptes = false;
        was
    }

    fn last_map_unconfirmed(&self) -> bool {
        self.last_map_unconfirmed
    }

    fn method_buffers_alloc(
        &mut self,
        _gpu: u32,
        _group: u32,
    ) -> Result<[u64; RUNQUEUES], NvStatus> {
        let b0 = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
        let b1 = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
        self.pramin_zero(b0, 0x1000);
        self.pramin_zero(b1, 0x1000);
        Ok([b0, b1])
    }

    fn method_buffers_free(&mut self, _gpu: u32, group: u32) {
        for slot in self.tsg_gr_ctxs.iter_mut() {
            if slot.active && slot.group_id == group {
                slot.active = false;
            }
        }
    }

    fn instance_alloc(&mut self, _gpu: u32, _channel: u32) -> Result<Instance, NvStatus> {
        let addr = self.alloc_vram(0x1000, 0x1000).ok_or(status::NO_MEMORY)?;
        self.pramin_zero(addr, 0x1000);
        self.flush_bus();
        Ok(Instance {
            address: addr,
            aperture: Aperture::Video,
        })
    }

    fn instance_free(&mut self, _gpu: u32, _channel: u32, _instance: Instance) {}

    fn instance_begin(&mut self, _gpu: u32, _instance: Instance, _phase: Phase) -> NvStatus {
        if self.pramin_depth == 0 {
            self.saved_pramin = self.rd32(PRAMIN_WIN_REG);
        }
        self.pramin_depth += 1;
        status::OK
    }

    fn instance_end(&mut self, _gpu: u32, _instance: Instance, _phase: Phase) {
        self.flush_bus();
        self.pramin_depth = self.pramin_depth.saturating_sub(1);
        if self.pramin_depth == 0 {
            self.wr32(PRAMIN_WIN_REG, self.saved_pramin);
        }
    }

    fn instance_zero(
        &mut self,
        _gpu: u32,
        instance: Instance,
        offset: u32,
        bytes: u32,
    ) -> NvStatus {
        self.pramin_zero(instance.address + u64::from(offset), u64::from(bytes));
        status::OK
    }

    fn instance_write(&mut self, _gpu: u32, instance: Instance, words: &[(u32, u32)]) -> NvStatus {
        for &(offset, val) in words {
            self.pramin_write32(instance.address + u64::from(offset), val);
        }
        status::OK
    }

    fn instance_write64(
        &mut self,
        _gpu: u32,
        instance: Instance,
        offset: u32,
        value: u64,
    ) -> NvStatus {
        let base = instance.address + u64::from(offset);
        self.pramin_write32(base, value as u32);
        self.pramin_write32(base + 4, (value >> 32) as u32);
        status::OK
    }

    fn instance_flush(&mut self, _gpu: u32, _instance: Instance) {
        self.flush_bus();
    }

    fn instance_modify(
        &mut self,
        _gpu: u32,
        instance: Instance,
        offset: u32,
        clear: u32,
        set: u32,
    ) -> NvStatus {
        let addr = instance.address + u64::from(offset);
        let cur = self.pramin_read32(addr);
        self.pramin_write32(addr, (cur & !clear) | set);
        status::OK
    }

    fn pascal_userd_slot(&self, _gpu: u32, channel: u32) -> Result<Option<(u64, u64)>, NvStatus> {
        if !matches!(self.arch_mode, EngineArchMode::Pascal(ChipId::Gp100 | ChipId::Gp104)) {
            return Ok(None);
        }
        let binding = self.live_pascal_userd().ok_or(status::NOT_SUPPORTED)?;
        let offset = u64::from(channel) * nv_rs_core::fifo::USERD_BYTES as u64;
        if channel >= self.num_channels || offset >= binding.bytes {
            return Err(status::INVALID_ADDRESS);
        }
        Ok(Some((binding.data, binding.data + offset)))
    }

    #[inline(never)]
    fn clear_pascal_userd_block(&mut self, _gpu: u32, userd: u64) -> NvStatus {
        use mmu_v2_pascal::Bar1VramSpan as Span;

        let Some(binding) = self.live_pascal_userd() else {
            return status::INVALID_STATE;
        };
        let page = userd & !(Span::PAGE - 1);
        if page < binding.data || page - binding.data >= binding.bytes {
            return status::INVALID_ADDRESS;
        }
        if self.pramin_zero_pascal_checked(page, Span::PAGE).is_err()
            || self.flush_pascal_bar1().is_err()
        {
            return status::INVALID_STATE;
        }
        for offset in (0..Span::PAGE).step_by(4) {
            if self.pramin_read32_checked(page + offset) != Some(0) {
                return status::INVALID_STATE;
            }
        }
        status::OK
    }

    fn userd_clear(&mut self, _gpu: u32, address: u64, bytes: u32) -> NvStatus {
        let slot_bytes = nv_rs_core::fifo::USERD_BYTES as u64;
        let internal = self
            .pascal_userd_bar1
            .is_some_and(|binding| (binding.data..binding.data + binding.bytes).contains(&address));
        if internal && (u64::from(bytes) != slot_bytes || address % slot_bytes != 0) {
            return status::INVALID_ARGUMENT;
        }
        if internal {
            if self.pramin_zero_pascal_checked(address, slot_bytes).is_err()
                || self.flush_pascal_bar1().is_err()
                || self.pramin_read32_checked(address) != Some(0)
                || self.pramin_read32_checked(address + slot_bytes - 4) != Some(0)
            {
                return status::INVALID_STATE;
            }
        } else {
            self.pramin_zero(address, u64::from(bytes));
            self.flush_bus();
        }
        status::OK
    }

    fn bind(&mut self, _gpu: u32, channel: u32, word: u32) -> NvStatus {
        self.record_channel(channel);
        self.wr32(CCSR_BASE + 8 * u64::from(channel), word);
        status::OK
    }

    fn enable(&mut self, _gpu: u32, channel: u32) -> NvStatus {
        self.record_channel(channel);
        let reg = CCSR_BASE + 4 + 8 * u64::from(channel);
        let cur = self.rd32(reg);
        if self.arch_mode.is_legacy_8b_runlist() && !self.arch_mode.is_pascal() {
            self.exec_legacy_mmio(legacy_fifo::ccsr_enable_mmio(channel, cur));
        } else {
            self.wr32(reg, cur | 0x400);
        }
        let _ = self.rd32(reg);
        status::OK
    }

    fn disable(&mut self, _gpu: u32, channel: u32) -> NvStatus {
        if self.pci.is_null() {
            return status::INVALID_STATE;
        }
        let reg = CCSR_BASE + 4 + 8 * u64::from(channel);
        let Some(cur) = self.read_pascal_register(reg as u32) else {
            return status::RESOURCE_LOST;
        };
        if self.arch_mode.is_legacy_8b_runlist() {
            if let Err(st) = self.exec_legacy_mmio_checked(legacy_fifo::ccsr_disable_mmio(channel, cur))
            {
                return st;
            }
        } else if self.write_pascal_register(reg, cur | 0x800).is_err() {
            return status::RESOURCE_LOST;
        }
        status::OK
    }

    fn channel_idle(&mut self, _gpu: u32, _channel: u32) {}

    fn unbind(&mut self, _gpu: u32, channel: u32) -> NvStatus {
        if self.pci.is_null() {
            return status::INVALID_STATE;
        }
        if self.arch_mode.is_legacy_8b_runlist() {
            if let Err(st) = self.exec_legacy_mmio_checked(legacy_fifo::ccsr_unbind_mmio(channel)) {
                return st;
            }
        } else if self
            .write_pascal_register(CCSR_BASE + 8 * u64::from(channel), 0)
            .is_err()
        {
            return status::RESOURCE_LOST;
        }
        if self.read_pascal_register(0x2100).is_some_and(|v| v != 0) {
            self.clear_pfifo_pbdma_intrs();
        }
        status::OK
    }

    fn channel_status(&mut self, _gpu: u32, channel: u32) -> u32 {
        self.rd32(CCSR_BASE + 4 + 8 * u64::from(channel))
    }

    fn bus_flush(&mut self, _gpu: u32) {
        self.flush_bus();
    }

    fn runlist_flush(&mut self, _gpu: u32) {
        let _ = self.rd32(0x2100);
    }

    fn runlist_wait(&mut self, _gpu: u32, runlist: u32) -> NvStatus {
        if (runlist as usize) >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        let rl = runlist as usize;
        if !self.runlist_pending[rl][0] && !self.runlist_pending[rl][1] {
            return status::OK;
        }
        let eng_rl_reg = 0x2284u64 + 8 * u64::from(runlist);
        let cleared = runlist_wait_loop(
            || self.rd32(eng_rl_reg),
            || unsafe { nv_rs_os_busy_us(1) },
        );
        if cleared {
            self.runlist_pending[rl] = [false; 2];
            status::OK
        } else {
            NvStatus(0x65)
        }
    }

    fn runlist_begin(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        if (runlist as usize) >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        let rl = runlist as usize;
        if self.runlist_pending[rl][0] || self.runlist_pending[rl][1] {
            let eng_rl_reg = 0x2284u64 + 8 * u64::from(runlist);
            let v = self.rd32(eng_rl_reg);
            if v == u32::MAX || (v & (1 << 20)) != 0 {
                return NvStatus(0x65);
            }
            self.runlist_pending[rl] = [false; 2];
        }
        self.runlist_active = runlist;
        self.runlist_write_pos = 0;
        self.runlist_entries = 0;
        if self.scrub_ce.active && runlist == SCRUB_RUNLIST {
            if let Ok(words) =
                nv_rs_core::fifo::single_channel_runlist(nv_rs_core::fifo::RunlistChannel {
                    tsg: SCRUB_TSG,
                    channel: SCRUB_CHID,
                    runqueue: 0,
                    instance_address: self.scrub_ce.inst_vram,
                    instance_aperture: Aperture::Video,
                    userd_address: self.scrub_ce.userd_vram,
                    userd_aperture: Aperture::Video,
                    timeslice_scale: 3,
                    timeslice_timeout: 0x80,
                })
            {
                let _ = self.runlist_group(gpu, [words[0], words[1], words[2], words[3]]);
                let _ = self.runlist_channel(gpu, [words[4], words[5], words[6], words[7]]);
            }
        }
        let n = self.uvm_rl_entries[rl].len();
        for i in 0..n {
            let (tsg, ch, inst, userd) = self.uvm_rl_entries[rl].as_slice()[i];
            if let Ok(words) =
                nv_rs_core::fifo::single_channel_runlist(nv_rs_core::fifo::RunlistChannel {
                    tsg,
                    channel: ch,
                    runqueue: 0,
                    instance_address: inst,
                    instance_aperture: Aperture::Video,
                    userd_address: userd,
                    userd_aperture: Aperture::SystemCoherent,
                    timeslice_scale: 3,
                    timeslice_timeout: 0x80,
                })
            {
                let _ = self.runlist_group(gpu, [words[0], words[1], words[2], words[3]]);
                let _ = self.runlist_channel(gpu, [words[4], words[5], words[6], words[7]]);
            }
        }
        status::OK
    }

    fn runlist_prefix_entries(&self, _gpu: u32, _runlist: u32) -> usize {
        self.runlist_entries as usize
    }

    fn runlist_max_entries(&self, _gpu: u32) -> usize {
        if self.arch_mode.is_legacy_8b_runlist() {
            0x2_0000 / 8
        } else {
            0x2_0000 / 16
        }
    }

    fn runlist_group(&mut self, _gpu: u32, header: [u32; 4]) -> NvStatus {
        let entry_bytes = if self.arch_mode.is_legacy_8b_runlist() {
            8u32
        } else {
            16u32
        };
        if self.runlist_write_pos.saturating_add(entry_bytes) > 0x2_0000 {
            return status::INSUFFICIENT_RESOURCES;
        }
        let tsg_id = header[2] & 0xfff;
        let active_rl = self.runlist_active as u8;
        self.record_tsg(tsg_id, active_rl);
        let rl = self.runlist_active as usize;
        let buf = self.runlist_bufs[rl][usize::from(self.runlist_flip[rl])];
        let base = buf + u64::from(self.runlist_write_pos);
        if self.arch_mode.is_legacy_8b_runlist() {
            // Maxwell & Pascal (`_nv040406rm`): 8-byte TSG header entry.
            // `channel_image::runlist_header`: header[1] = length, header[0][19:16] = scale,
            // header[0][31:24] = timeout.
            let tsg_len = (header[1] & 0xff) as u8;
            let ts_scale = ((header[0] >> 16) & 0xf) as u8;
            let ts_timeout = ((header[0] >> 24) & 0xff) as u8;
            let v1 = if self.arch_mode.is_pascal() {
                let Some(words) = legacy_fifo::encode_pascal_runlist_tsg(tsg_id, tsg_len, ts_scale, ts_timeout) else {
                    return status::INVALID_ARGUMENT;
                };
                words
            } else {
                legacy_fifo::encode_runlist_tsg_v1(tsg_id, tsg_len, ts_scale, ts_timeout)
            };
            self.pramin_write32(base, v1[0]);
            self.pramin_write32(base + 4, v1[1]);
            self.runlist_write_pos += 8;
        } else {
            for (i, &w) in header.iter().enumerate() {
                self.pramin_write32(base + 4 * (i as u64), w);
            }
            self.runlist_write_pos += 16;
        }
        self.runlist_entries += 1;
        status::OK
    }

    fn runlist_channel(&mut self, _gpu: u32, entry: [u32; 4]) -> NvStatus {
        let entry_bytes = if self.arch_mode.is_legacy_8b_runlist() {
            8u32
        } else {
            16u32
        };
        if self.runlist_write_pos.saturating_add(entry_bytes) > 0x2_0000 {
            return status::INSUFFICIENT_RESOURCES;
        }
        let rl = self.runlist_active as usize;
        let chid = entry[2] & 0x0fff;
        self.record_channel_runlist(chid, self.runlist_active as u8);
        let buf = self.runlist_bufs[rl][usize::from(self.runlist_flip[rl])];
        let base = buf + u64::from(self.runlist_write_pos);
        if self.arch_mode.is_legacy_8b_runlist() {
            // Maxwell & Pascal (`_nv040406rm`): 8-byte CHID runlist entry.
            // `fifo::single_channel_runlist`: CHID lives in entry[2][11:0].
            let v1 = if self.arch_mode.is_pascal() {
                let Some(words) = legacy_fifo::encode_pascal_runlist_channel(entry) else {
                    return status::INVALID_ARGUMENT;
                };
                words
            } else {
                legacy_fifo::encode_runlist_channel_v1(chid)
            };
            self.pramin_write32(base, v1[0]);
            self.pramin_write32(base + 4, v1[1]);
            self.runlist_write_pos += 8;
        } else {
            for (i, &w) in entry.iter().enumerate() {
                self.pramin_write32(base + 4 * (i as u64), w);
            }
            self.runlist_write_pos += 16;
        }
        self.runlist_entries += 1;
        status::OK
    }

    fn runlist_submit(&mut self, _gpu: u32, runlist: u32) -> NvStatus {
        let rl = runlist as usize;
        if rl >= MAX_RUNLISTS {
            return status::INVALID_ARGUMENT;
        }
        self.used_runlists |= 1u32 << rl;
        let idx = usize::from(self.runlist_flip[rl]);
        let buf = self.runlist_bufs[rl][idx];
        self.flush_bus();
        self.wr32(RUNLIST_BASE_REG, (buf >> 12) as u32);
        self.wr32(RUNLIST_SUBMIT_REG, (runlist << 20) | self.runlist_entries);
        // `_nv028101rm` (slot +0x1e0): wait for NV_PFIFO_ENG_RUNLIST(rl) PENDING (bit 20) to
        // clear before returning, so subsequent CCSR unbind (`0x800000 + 8*ch = 0`) never races
        // with PFIFO runlist parsing and raises NV_PFIFO_INTR_0_BIND_ERROR (0x2100 bit 0).
        let eng_rl_reg = 0x2284u64 + 8 * u64::from(runlist);
        let mut cleared = false;
        for _ in 0..50_000 {
            let v = self.rd32(eng_rl_reg);
            if v == u32::MAX {
                break;
            }
            if v & (1 << 20) == 0 {
                cleared = true;
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        if cleared {
            self.runlist_pending[rl] = [false; 2];
        } else {
            self.runlist_pending[rl][idx] = true;
        }
        self.runlist_flip[rl] ^= 1;
        if cleared {
            status::OK
        } else {
            if self.arch_mode.is_pascal() {
                let pending = self.rd32(eng_rl_reg);
                unsafe {
                    nv_rs_bringup_note(self.pci, 0x4c47_00de, runlist);
                    nv_rs_bringup_note(self.pci, 0x4c47_00df, pending);
                }
            }
            NvStatus(0x65) // NV_ERR_TIMEOUT
        }
    }

    fn timeslice_fields(&mut self, _gpu: u32, microseconds: u64) -> Result<(u8, u8), NvStatus> {
        let mut timeout = microseconds.max(1);
        let mut scale = 0u8;
        while timeout > 0xff && scale < 15 {
            timeout >>= 1;
            scale += 1;
        }
        Ok((timeout.min(0xff) as u8, scale))
    }

    fn set_timeslice(
        &mut self,
        _gpu: u32,
        _runlist: Option<u32>,
        _group: u32,
        _microseconds: u64,
    ) -> NvStatus {
        status::OK
    }

    fn preempt_group(
        &mut self,
        _gpu: u32,
        group: u32,
        wait: bool,
        timeout_us: Option<u32>,
    ) -> NvStatus {
        // Video-engine runlists (NVDEC/NVENC/SEC2, runlists 1..=5) do not support hardware
        // TSG_PREEMPT (0x2634) without running decode/encode falcon firmware; writing
        // 0x2634 would leave bit 20 PENDING stuck and stall host PFIFO. Caller's empty
        // runlist submit and CCSR unbind cleanly retire the channel.
        // Note: GR0 (runlist 0) and LCEs CE2..CE8 (runlists 6..=12) MUST use real hardware
        // TSG_PREEMPT (0x2634).
        if let Some(rl_u8) = self.tsg_runlist_of(group) {
            // Pascal routes CE by PTOP. A numeric runlist in 1..=5 can
            // belong to a copy engine and must use the hardware preempt.
            if !self.arch_mode.is_pascal() && matches!(rl_u8, 1..=5) {
                let rl = rl_u8 as u32;
                let rl_bit = 1u32 << (rl & 31);
                let Some(sched) = self.read_pascal_register(SCHED_DISABLE_REG as u32) else {
                    return NvStatus(0x65);
                };
                if self
                    .write_pascal_register(SCHED_DISABLE_REG, sched | rl_bit)
                    .is_err()
                {
                    return NvStatus(0x65);
                }
                self.clear_pfifo_pbdma_intrs();
                if self
                    .write_pascal_register(SCHED_DISABLE_REG, sched & !rl_bit)
                    .is_err()
                {
                    return NvStatus(0x65);
                }
                if !self.flush_bus_ok() {
                    return NvStatus(0x65);
                }
                return status::OK;
            }
        }
        if self
            .write_pascal_register(TSG_PREEMPT_REG, 0x0100_0000 | (group & 0xfff))
            .is_err()
        {
            return NvStatus(0x65);
        }
        if wait {
            let st = preempt_wait_loop(
                timeout_us,
                || {
                    self.read_pascal_register(TSG_PREEMPT_REG as u32)
                        .unwrap_or(u32::MAX)
                },
                || unsafe { nv_rs_os_busy_us(1) },
            );
            if st != status::OK {
                let _ = self.flush_bus_checked();
                return st;
            }
            if !self.flush_bus_ok() {
                return NvStatus(0x65);
            }
            return status::OK;
        }
        status::OK
    }

    fn video_notify_begin(&mut self, _gpu: u32, _address: u64, _size: u64) -> NvStatus {
        status::OK
    }

    fn video_notify_write(
        &mut self,
        _gpu: u32,
        address: u64,
        offset: u64,
        bytes: &[u8],
    ) -> NvStatus {
        let mut i = 0usize;
        while i + 4 <= bytes.len() {
            let w = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
            self.pramin_write32(address + offset + (i as u64), w);
            i += 4;
        }
        self.flush_bus();
        status::OK
    }

    fn video_notify_end(&mut self, _gpu: u32, _address: u64) {}

    fn video_object_alloc(
        &mut self,
        _gpu: u32,
        channel: u32,
        runlist: u32,
        instance: Instance,
        _class: u32,
    ) -> NvStatus {
        if !self.active || self.pci.is_null() {
            return status::OK;
        }
        // `_nv028382rm` -> `_nv019334rm` -> `_nv028292rm`:
        // 1. Disable & preempt the channel's runlist BEFORE allocating VRAM or modifying
        //    page tables / `NV_RAMIN_ENGINE_WFI_PTR_LO/HI` (0x210/0x214) / `NV_RAMFC_TARGET`
        //    (0xac |= 0x1_0000), so a bus-loss or preemption timeout never leaks `ctx_phys`
        //    or leaves orphaned page-table entries.
        let rl_bit = 1u32 << (runlist & 31);
        let sched = self.rd32(SCHED_DISABLE_REG);
        if sched == u32::MAX {
            return NvStatus(0x65); // NV_ERR_TIMEOUT
        }
        self.wr32(SCHED_DISABLE_REG, sched | rl_bit);
        self.wr32(RUNLIST_PREEMPT_REG, rl_bit);
        let mut preempted = false;
        for _ in 0..50_000 {
            let v = self.rd32(RUNLIST_PREEMPT_REG);
            if v == u32::MAX {
                break;
            }
            if (v & rl_bit) == 0 {
                preempted = true;
                break;
            }
            unsafe { nv_rs_os_busy_us(1) };
        }
        if !preempted {
            let cur_sched = self.rd32(SCHED_DISABLE_REG);
            if cur_sched != u32::MAX {
                self.wr32(SCHED_DISABLE_REG, cur_sched & !rl_bit);
                self.flush_bus();
            }
            return NvStatus(0x65); // NV_ERR_TIMEOUT
        }
        // 2. Allocate 4 KiB zeroed Falcon engine context buffer in VRAM and map into the
        //    channel's VA space (`PDE3` at instance + 0x200).
        let Some(ctx_phys) = self.alloc_vram(0x1000, 0x1000) else {
            let cur_sched = self.rd32(SCHED_DISABLE_REG);
            if cur_sched != u32::MAX {
                self.wr32(SCHED_DISABLE_REG, cur_sched & !rl_bit);
                self.flush_bus();
            }
            return status::NO_MEMORY;
        };
        self.pramin_zero(ctx_phys, 0x1000);
        let pdb_lo = self.pramin_read32(instance.address + 0x200);
        let pdb_hi = self.pramin_read32(instance.address + 0x204);
        let pde3 = u64::from(pdb_lo & !0xfff) | (u64::from(pdb_hi & 0xff) << 32);
        let (wfi_lo, wfi_hi) = if pde3 != 0 && (pdb_lo & 0x3) == 0 {
            let va = 0x7f_fff0_0000u64 + u64::from(channel & 0xfff) * 0x1000;
            if let Ok(pte4k) = self.walk_or_alloc_v2_pte4k_checked(pde3, va) {
                let pte_idx = (va >> 12) & 0x1ff;
                self.pramin_write64(pte4k + pte_idx * 8, ((ctx_phys >> 12) << 8) | 0x01);
                self.flush_bus();
                if self.flush_tlb(pde3) {
                    (((va as u32) & !0xfff) | 0x4, ((va >> 32) as u32) & 0xff)
                } else {
                    self.pramin_write64(pte4k + pte_idx * 8, 0);
                    ((ctx_phys as u32) & !0xfff, ((ctx_phys >> 32) as u32) & 0xff)
                }
            } else {
                ((ctx_phys as u32) & !0xfff, ((ctx_phys >> 32) as u32) & 0xff)
            }
        } else {
            ((ctx_phys as u32) & !0xfff, ((ctx_phys >> 32) as u32) & 0xff)
        };
        self.pramin_write32(instance.address + 0x210, wfi_lo);
        self.pramin_write32(instance.address + 0x214, wfi_hi);
        let ramfc_ac = self.pramin_read32(instance.address + 0xac);
        self.pramin_write32(instance.address + 0xac, ramfc_ac | 0x1_0000);
        self.flush_bus();
        self.wr32(SCHED_DISABLE_REG, sched & !rl_bit);
        self.flush_bus();
        status::OK
    }

    fn gr_object_alloc(&mut self, _gpu: u32, _object: &GrObject) -> NvStatus {
        status::OK
    }

    fn gr_object_free(&mut self, _gpu: u32, _object: &GrObject) {}

    fn gr_context_buffers(
        &mut self,
        _gpu: u32,
        _group: u32,
        buffers: &mut [ContextBuffer; CONTEXT_BUFFERS],
    ) -> Result<usize, NvStatus> {
        let count = self.gr_ctx_count.min(CONTEXT_BUFFERS);
        for (dst, src) in buffers.iter_mut().zip(self.gr_ctx_sizes.iter()).take(count) {
            *dst = *src;
        }
        Ok(count)
    }

    fn promote_ctx(
        &mut self,
        _gpu: u32,
        _group: u32,
        _channel: u32,
        instance: Instance,
        entries: &[PromoteEntry],
    ) -> NvStatus {
        for entry in entries {
            if entry.buffer_id == 0 && entry.gpu_virt_addr != 0 {
                // Commit NV_RAMIN_ENGINE_WFI_PTR_LO/HI (0x210/0x214): `_nv027693rm`
                // writes `(va & !0xfff) | 4` (VIRTUAL=4, VID_MEM=0) and `(va >> 32) & 0xff`,
                // and `_nv028292rm` sets RAMFC +0xac bit 16 (matching `_nv019334rm`).
                let va = entry.gpu_virt_addr;
                let lo = ((va as u32) & !0xfff) | 0x4;
                let hi = ((va >> 32) as u32) & 0xff;
                self.pramin_write32(instance.address + 0x210, lo);
                self.pramin_write32(instance.address + 0x214, hi);
                let ramfc_ac = self.pramin_read32(instance.address + 0xac);
                self.pramin_write32(instance.address + 0xac, ramfc_ac | 0x1_0000);
                self.flush_bus();
            }
        }
        status::OK
    }

    fn evict_ctx(&mut self, gpu: u32, group: u32, channel: u32, instance: Instance) -> NvStatus {
        // Disable channel and preempt its TSG BEFORE clearing NV_RAMIN_ENGINE_WFI_PTR
        // (instance + 0x210/0x214), so FECS cleanly saves/unloads any resident GR context
        // instead of faulting with NV_PGRAPH_INTR_FECS_ERROR (0x80000) on later preemption.
        let _ = self.disable(gpu, channel);
        let _ = self.preempt_group(gpu, group, true, None);
        self.flush_bus();
        self.pramin_write32(instance.address + 0x210, 0x4);
        self.pramin_write32(instance.address + 0x214, 0);
        self.flush_bus();
        status::OK
    }

    fn scrub_video_memory(
        &mut self,
        _gpu: u32,
        offset: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> NvStatus {
        if !self.active || bytes == 0 || !matches!(self.arch_mode, EngineArchMode::VoltaGv100) {
            return status::OK;
        }
        match self.scrub_ce_memset_zero(offset, bytes, runlists) {
            ScrubCeOutcome::Done => status::OK,
            ScrubCeOutcome::RetirePending => NvStatus(0x65), // NV_ERR_TIMEOUT: CE work may still be in flight
            ScrubCeOutcome::Unavailable => {
                if bytes <= 0x1_0000 {
                    self.pramin_zero(offset, bytes);
                    self.flush_bus();
                    status::OK
                } else {
                    NvStatus(0x65) // NV_ERR_TIMEOUT
                }
            }
        }
    }
}

/// Maximum number of concurrently active live GPUs supported by `LiveEnginePool`.
pub const MAX_LIVE_GPUS: usize = 8;

/// Maximum number of concurrently registered GPUs that can carry an independent GM107
/// PGRAPH-reset quarantine marker (matches `gpu_registry::MAX_GPUS` so quarantine tracking
/// never fails when all `MAX_LIVE_GPUS` engine slots are occupied).
pub const MAX_GM107_QUARANTINE_GPUS: usize = 32;

/// Required hardware reset confirmations for a quarantined GM107 GPU before
/// flush-page retirement, Bus Master re-enable, or Falcon/VRAM reuse.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gm107QuarantineReq {
    /// PGRAPH (`NV_PMC_ENABLE` bit 12) + FECS/GPCCS halt must be confirmed in reset.
    pub need_pgraph_reset: bool,
    /// PFIFO (bit 8) and affected copy-engine bits in `NV_PMC_ENABLE` (`0x200`)
    /// that must be confirmed clear (in reset).
    pub need_pfifo_ce_mask: u32,
}

impl Gm107QuarantineReq {
    pub const NONE: Self = Self {
        need_pgraph_reset: false,
        need_pfifo_ce_mask: 0,
    };

    pub const PGRAPH: Self = Self {
        need_pgraph_reset: true,
        need_pfifo_ce_mask: 0,
    };

    #[cfg(test)]
    pub const fn pfifo_ce(mask: u32) -> Self {
        Self {
            need_pgraph_reset: false,
            need_pfifo_ce_mask: mask,
        }
    }

    pub const fn is_empty(self) -> bool {
        !self.need_pgraph_reset && self.need_pfifo_ce_mask == 0
    }

    pub fn merge(&mut self, other: Self) {
        self.need_pgraph_reset |= other.need_pgraph_reset;
        self.need_pfifo_ce_mask |= other.need_pfifo_ce_mask;
    }

    /// Combined `NV_PMC_ENABLE` (`0x200`) bitmask that must read back `0`.
    pub const fn pmc_clear_mask(self) -> u32 {
        self.need_pfifo_ce_mask | if self.need_pgraph_reset { 1u32 << 12 } else { 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gm107Quarantine {
    gpu_id: u32,
    /// Opaque owning PCI binding token (`struct nv_rs_pci *` as `usize`), or `0` if untagged.
    pci_token: usize,
    req: Gm107QuarantineReq,
}

/// Confirms all required GM107 engine resets (`NV_PMC_ENABLE` PFIFO+CE bits and/or
/// PGRAPH bit 12 + FECS/GPCCS halt) using caller-supplied MMIO hooks.
/// Rejects transport failures, `u32::MAX`, and `0xbad0_0000..=0xbadf_ffff` PRI sentinels.
#[inline(never)]
fn confirm_gm107_reset_with_io<R, W, D>(
    req: Gm107QuarantineReq,
    mut read_reg: R,
    mut write_reg: W,
    mut delay_us: D,
) -> bool
where
    R: FnMut(u64) -> Option<u32>,
    W: FnMut(u64, u32) -> bool,
    D: FnMut(u32),
{
    const FECS_CTXSW_RESET_CTL: u64 = 0x40_9614;
    const FECS_FALCON_CPUCTL: u64 = 0x40_9100;
    const GPCCS_FALCON_CPUCTL: u64 = 0x41_a100;
    const FALCON_CPUCTL_HALTED: u32 = 0x10;

    let clear_mask = req.pmc_clear_mask();
    if clear_mask == 0 {
        return true;
    }
    let is_valid = |val: u32| val != u32::MAX && (val & 0xfff0_0000) != 0xbad0_0000;
    let mut read_valid = |reg: u64| read_reg(reg).filter(|&val| is_valid(val));
    let Some(pmc) = read_valid(0x200) else {
        return false;
    };
    // When PGRAPH (`NV_PMC_ENABLE` bit 12) is still out of reset, assert FECS/GPCCS
    // ctxsw halt/reset (`0x40_9614 = 0x70`) and confirm both Falcons report CPUCTL.HALTED
    // (`0x40_9100` / `0x41_a100` bit 4) before asserting hard PGRAPH reset via `0x200`.
    // When bit 12 is already 0, PGRAPH (including FECS/GPCCS) is already held in hardware
    // reset where PGRAPH PRI reads are gated; confirm via the `0x200` write + readback.
    if req.need_pgraph_reset && (pmc & (1u32 << 12)) != 0 {
        if !write_reg(FECS_CTXSW_RESET_CTL, 0x70) {
            return false;
        }
        let mut halted = false;
        for _ in 0..20 {
            let fecs_halted =
                read_valid(FECS_FALCON_CPUCTL).is_some_and(|v| (v & FALCON_CPUCTL_HALTED) != 0);
            let gpccs_halted =
                read_valid(GPCCS_FALCON_CPUCTL).is_some_and(|v| (v & FALCON_CPUCTL_HALTED) != 0);
            if fecs_halted && gpccs_halted {
                halted = true;
                break;
            }
            delay_us(5);
        }
        if !halted {
            return false;
        }
    }
    if req.need_pgraph_reset || (pmc & clear_mask) != 0 {
        if !write_reg(0x200, pmc & !clear_mask) {
            return false;
        }
        delay_us(20);
        let Some(rb) = read_valid(0x200) else {
            return false;
        };
        (rb & clear_mask) == 0
    } else {
        // PFIFO/CE-only quarantine and valid readback already confirms all required bits clear.
        true
    }
}

/// Multi-GPU dispatcher routing `rmapi::channel::Engine` calls by `gpu_id` to per-GPU
/// `LiveEngine` instances.
pub struct LiveEnginePool {
    engines: [LiveEngine; MAX_LIVE_GPUS],
    /// Growable set of GPU IDs whose most recent `deactivate_gpu()` (or confirmed PCI
    /// disconnect/DMA drain) confirmed full hardware quiescence (cleared on reactivation).
    quiesced_gpus: KernelVec<u32>,
    /// Independent per-GPU GM107 reset quarantine table sized for all registered GPUs
    /// (`gpu_registry::MAX_GPUS`) so quarantine never fails when the 8-slot engine pool is full.
    gm107_quarantined_gpus: [Option<Gm107Quarantine>; MAX_GM107_QUARANTINE_GPUS],
}

impl LiveEnginePool {
    pub const fn new() -> Self {
        Self {
            engines: [const { LiveEngine::new() }; MAX_LIVE_GPUS],
            quiesced_gpus: KernelVec::new(),
            gm107_quarantined_gpus: [None; MAX_GM107_QUARANTINE_GPUS],
        }
    }

    /// Returns the merged GM107 reset-confirmation requirements currently pending for `gpu_id`
    /// (scoped to `pci_token` when non-zero).
    pub fn gm107_quarantine_req_for_pci(
        &self,
        gpu_id: u32,
        pci_token: usize,
    ) -> Gm107QuarantineReq {
        let matches = |entry_token: usize| pci_token == 0 || entry_token == pci_token;
        let mut req = Gm107QuarantineReq::NONE;
        for q in self.gm107_quarantined_gpus.iter().flatten() {
            if q.gpu_id == gpu_id && matches(q.pci_token) {
                req.merge(q.req);
            }
        }
        if self
            .engines
            .iter()
            .any(|e| e.gm107_quarantined_gpu == Some(gpu_id) && matches(e.owner_pci_token))
        {
            req.need_pgraph_reset = true;
        }
        req
    }

    /// Returns the merged GM107 reset-confirmation requirements currently pending for `gpu_id`.
    pub fn gm107_quarantine_req(&self, gpu_id: u32) -> Gm107QuarantineReq {
        self.gm107_quarantine_req_for_pci(gpu_id, 0)
    }

    pub fn is_gm107_quarantined(&self, gpu_id: u32) -> bool {
        !self.gm107_quarantine_req(gpu_id).is_empty()
    }

    fn clear_quiesced(&mut self, gpu_id: u32) {
        self.quiesced_gpus.retain(|&id| id != gpu_id);
        for eng in self.engines.iter_mut() {
            if !eng.active && eng.gpu_id == gpu_id && eng.quiesce_record_pending {
                eng.quiesce_record_pending = false;
                if !eng.has_pascal_userd_bar1()
                    && !eng.teardown_incomplete
                    && eng.gm107_quarantined_gpu.is_none()
                {
                    eng.gpu_id = 0;
                    eng.owner_pci_token = 0;
                }
            }
        }
    }

    fn record_quiesced(&mut self, gpu_id: u32) -> bool {
        if self.quiesced_gpus.as_slice().contains(&gpu_id) {
            return true;
        }
        self.quiesced_gpus.push(gpu_id).is_some()
    }

    /// Returns `true` when `gpu_id` has an unconfirmed hardware teardown or quarantine that has
    /// not yet been resolved on hardware.
    pub fn has_pending_teardown(&self, gpu_id: u32) -> bool {
        self.is_gm107_quarantined(gpu_id) || self.has_non_gm107_pending_teardown(gpu_id)
    }

    /// Returns `true` when `gpu_id` has an unresolved non-GM107 pending teardown (incomplete
    /// channel/runlist/PGRAPH deactivation or unrestored Pascal USERD BAR1 mapping), scoped to
    /// exact `pci_token` when non-zero.
    pub fn has_non_gm107_pending_teardown_for_pci(&self, gpu_id: u32, pci_token: usize) -> bool {
        self.engines.iter().any(|e| {
            !e.active
                && e.gpu_id == gpu_id
                && (pci_token == 0 || e.owner_pci_token == pci_token)
                && (e.has_pascal_userd_bar1() || e.teardown_incomplete)
        })
    }

    /// Returns `true` when `gpu_id` has an unrecorded quiescence marker parked on an inactive
    /// slot, scoped to exact `pci_token` when non-zero.
    pub fn has_quiesce_record_pending_for_pci(&self, gpu_id: u32, pci_token: usize) -> bool {
        self.engines.iter().any(|e| {
            !e.active
                && e.gpu_id == gpu_id
                && (pci_token == 0 || e.owner_pci_token == pci_token)
                && e.quiesce_record_pending
        })
    }

    /// Returns `true` when `gpu_id` has an unresolved non-GM107 pending teardown (incomplete
    /// channel/runlist/PGRAPH deactivation or unrestored Pascal USERD BAR1 mapping).
    pub fn has_non_gm107_pending_teardown(&self, gpu_id: u32) -> bool {
        self.has_non_gm107_pending_teardown_for_pci(gpu_id, 0)
    }

    /// Returns `Some(&LiveEngine)` when `gpu_id` has an active `LiveEngine` owned by exact
    /// `pci_token` (or any binding when `pci_token == 0`).
    pub fn by_gpu_for_pci(&self, gpu_id: u32, pci_token: usize) -> Option<&LiveEngine> {
        self.engines.iter().find(|e| {
            e.active && e.gpu_id == gpu_id && (pci_token == 0 || e.owner_pci_token == pci_token)
        })
    }

    /// Returns `true` when zero active engines, incomplete teardowns, unrestored Pascal USERD
    /// BAR1 bindings, unrecorded quiescences, or GM107 quarantines remain across all GPUs.
    pub fn all_engines_quiesced(&self) -> bool {
        !self.engines.iter().any(|e| {
            e.active
                || e.teardown_incomplete
                || e.quiesce_record_pending
                || e.has_pascal_userd_bar1()
                || e.gm107_quarantined_gpu.is_some()
        }) && !self.gm107_quarantined_gpus.iter().any(Option::is_some)
    }

    /// Returns `true` when `gpu_id` has an incomplete channel/runlist/PGRAPH teardown OR a
    /// pending quiescence record that must succeed (and release retained UVM backing) before
    /// re-enabling PCI Bus Master or reactivating the GPU on first open.
    pub fn has_incomplete_teardown(&self, gpu_id: u32) -> bool {
        self.engines.iter().any(|e| {
            !e.active && e.gpu_id == gpu_id && (e.teardown_incomplete || e.quiesce_record_pending)
        })
    }

    /// Returns `true` ONLY when `gpu_id` is not active on any live engine, has no pending
    /// BAR1/GM107/teardown quarantine or unrecorded stop confirmation, and its most recent
    /// deactivation or PCI disconnect/drain confirmed full hardware quiescence.
    pub fn is_gpu_confirmed_quiesced(&self, gpu_id: u32) -> bool {
        let has_unrecorded = self
            .engines
            .iter()
            .any(|e| !e.active && e.gpu_id == gpu_id && e.quiesce_record_pending);
        self.by_gpu(gpu_id).is_none()
            && !self.has_pending_teardown(gpu_id)
            && !has_unrecorded
            && self.quiesced_gpus.as_slice().contains(&gpu_id)
    }

    /// Marks `gpu_id` confirmed quiesced after PCI removal. When `disconnected` is `false`
    /// (device is still physically present and may be rebound with Bus Master re-enabled), refuses
    /// to clear or mark quiesced if any incomplete teardown or quarantine remains pending.
    /// When `disconnected` is `true`, clears only quarantine and inactive teardown records tagged
    /// with `pci_token` (or any record when `pci_token == 0`), so a delayed disconnect completion
    /// from an old binding can never clear a replacement GPU's quarantine.
    pub fn mark_pci_quiesced(
        &mut self,
        gpu_id: u32,
        disconnected: bool,
        pci_token: usize,
    ) -> bool {
        let token_matches = |entry_token: usize| pci_token == 0 || entry_token == pci_token;
        if !disconnected {
            if self.by_gpu(gpu_id).is_some() || self.has_pending_teardown(gpu_id) {
                return false;
            }
            if !self.record_quiesced(gpu_id) {
                return false;
            }
            for eng in self.engines.iter_mut() {
                if !eng.active
                    && (eng.gpu_id == gpu_id || eng.gm107_quarantined_gpu == Some(gpu_id))
                    && token_matches(eng.owner_pci_token)
                {
                    eng.pci = core::ptr::null_mut();
                    eng.pascal_userd_bar1 = None;
                    eng.gm107_quarantined_gpu = None;
                    eng.teardown_incomplete = false;
                    eng.quiesce_record_pending = false;
                    eng.used_runlists = 0;
                    eng.tracked_tsgs.clear_and_free();
                    eng.tracked_channels.clear_and_free();
                    eng.golden_work_pending = false;
                    eng.golden_scratch_inst = 0;
                    eng.rm_default_pdb = 0;
                    eng.gpu_id = 0;
                    eng.owner_pci_token = 0;
                }
            }
            return self.is_gpu_confirmed_quiesced(gpu_id);
        }
        if !self.quiesced_gpus.as_slice().contains(&gpu_id) && !self.quiesced_gpus.reserve_one() {
            return false;
        }
        for slot in self.gm107_quarantined_gpus.iter_mut() {
            if slot.is_some_and(|q| q.gpu_id == gpu_id && token_matches(q.pci_token)) {
                *slot = None;
            }
        }
        for eng in self.engines.iter_mut() {
            if !eng.active
                && (eng.gpu_id == gpu_id || eng.gm107_quarantined_gpu == Some(gpu_id))
                && token_matches(eng.owner_pci_token)
            {
                eng.pci = core::ptr::null_mut();
                eng.pascal_userd_bar1 = None;
                eng.gm107_quarantined_gpu = None;
                eng.teardown_incomplete = false;
                eng.quiesce_record_pending = false;
                eng.used_runlists = 0;
                eng.tracked_tsgs.clear_and_free();
                eng.tracked_channels.clear_and_free();
                eng.golden_work_pending = false;
                eng.golden_scratch_inst = 0;
                eng.rm_default_pdb = 0;
                eng.gpu_id = 0;
                eng.owner_pci_token = 0;
            }
        }
        if self.by_gpu(gpu_id).is_some() || self.has_pending_teardown(gpu_id) {
            return false;
        }
        self.record_quiesced(gpu_id) && self.is_gpu_confirmed_quiesced(gpu_id)
    }

    /// Removes a teardown-failed UVM channel from the engine's cached runlist entries.
    #[inline(never)]
    pub fn remove_uvm_runlist_channel(&mut self, gpu_id: u32, runlist: u32, hw_chid: u32) {
        if let Some(eng) = self.by_gpu_mut(gpu_id) {
            eng.remove_uvm_runlist_channel(runlist, hw_chid);
        }
    }

    pub fn by_gpu(&self, gpu_id: u32) -> Option<&LiveEngine> {
        self.engines.iter().find(|e| e.active && e.gpu_id == gpu_id)
    }

    pub fn by_gpu_mut(&mut self, gpu_id: u32) -> Option<&mut LiveEngine> {
        self.engines
            .iter_mut()
            .find(|e| e.active && e.gpu_id == gpu_id)
    }

    pub fn any_fault_buffer_enabled(&self) -> bool {
        self.engines
            .iter()
            .any(|e| e.active && e.fault_ring.enabled)
    }

    /// Returns `true` only when a fault ring was just disabled/freed and no surviving active
    /// engine in the pool still requires the shared replayable fault-poll worker.
    pub fn should_stop_fault_poll(&self, disabled_fault_ring: bool) -> bool {
        disabled_fault_ring && !self.any_fault_buffer_enabled()
    }

    pub fn service_all_replayable_faults(
        &mut self,
        mapper: &mut impl FaultPageMapper,
    ) -> Option<(ServiceSummary, u32)> {
        let mut total = ServiceSummary {
            raw_fetched: 0,
            coalesced_count: 0,
            pages_mapped: 0,
            already_mapped: 0,
            cancelled: 0,
            replay_issued: ReplayType::None,
            first_cancelled: None,
        };
        let mut cancelled_gpu_id = 0u32;
        let mut any = false;
        for eng in self.engines.iter_mut() {
            if eng.active && eng.fault_ring.enabled {
                if let Some(s) = eng.service_replayable_faults(mapper) {
                    any = true;
                    total.raw_fetched = total.raw_fetched.saturating_add(s.raw_fetched);
                    total.coalesced_count = total.coalesced_count.saturating_add(s.coalesced_count);
                    total.pages_mapped = total.pages_mapped.saturating_add(s.pages_mapped);
                    total.already_mapped = total.already_mapped.saturating_add(s.already_mapped);
                    total.cancelled = total.cancelled.saturating_add(s.cancelled);
                    if s.replay_issued != ReplayType::None {
                        total.replay_issued = s.replay_issued;
                    }
                    if total.first_cancelled.is_none() && s.first_cancelled.is_some() {
                        total.first_cancelled = s.first_cancelled;
                        cancelled_gpu_id = eng.gpu_id;
                    }
                }
            }
        }
        any.then_some((total, cancelled_gpu_id))
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn activate(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        main_ctx_size: u64,
        bar1_base: u64,
        vram_usable: u64,
        golden: &nv_rs_core::gpu::gr_golden::GoldenRegions<'_>,
        runlists: &dyn RunlistOwner,
    ) {
        if self.is_gm107_quarantined(gpu_id)
            || self.engines.iter().any(|e| {
                e.gpu_id == gpu_id
                    && !e.active
                    && (e.has_pascal_userd_bar1()
                        || e.teardown_incomplete
                        || e.quiesce_record_pending
                        || e.gm107_quarantined_gpu.is_some())
            })
        {
            return;
        }
        let slot = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_id)
            .or_else(|| {
                self.engines.iter().position(|e| {
                    !e.active
                        && !e.has_pascal_userd_bar1()
                        && !e.teardown_incomplete
                        && e.gm107_quarantined_gpu.is_none()
                        && !e.quiesce_record_pending
                })
            });
        if let Some(idx) = slot {
            self.clear_quiesced(gpu_id);
            self.engines[idx].activate(
                gpu_id,
                pci,
                main_ctx_size,
                bar1_base,
                vram_usable,
                golden,
                runlists,
            );
        }
    }

    /// Records a GM107 reset quarantine requirement (`need_pgraph_reset` and/or
    /// `need_pfifo_ce_mask`) for `(gpu_id, pci_token)` in the dedicated 32-device quarantine
    /// table so quarantine succeeds even when all 8 live engine slots are occupied. Merges via
    /// bitwise OR only when both `gpu_id` and `pci_token` match, and clears any prior quiesced
    /// confirmation until every required reset readback succeeds via [`Self::clear_gm107_quarantine`].
    #[inline(never)]
    pub fn record_gm107_quarantine(
        &mut self,
        gpu_id: u32,
        pci_token: usize,
        req: Gm107QuarantineReq,
    ) -> bool {
        if req.is_empty() {
            return true;
        }
        self.quiesced_gpus.retain(|&id| id != gpu_id);
        for slot in self.gm107_quarantined_gpus.iter_mut() {
            if let Some(existing) = slot.as_mut() {
                if existing.gpu_id == gpu_id && existing.pci_token == pci_token {
                    existing.req.merge(req);
                    return true;
                }
            }
        }
        for slot in self.gm107_quarantined_gpus.iter_mut() {
            if slot.is_none() {
                *slot = Some(Gm107Quarantine {
                    gpu_id,
                    pci_token,
                    req,
                });
                return true;
            }
        }
        false
    }

    #[inline(never)]
    fn retry_incomplete_teardown_with_mode(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        removed_io: bool,
    ) -> bool {
        let pci_token = pci as usize;
        let matches_slot = |e: &LiveEngine| {
            !e.active && e.gpu_id == gpu_id && (pci_token == 0 || e.owner_pci_token == pci_token)
        };
        let has_any_pending = self.engines.iter().any(|e| {
            matches_slot(e)
                && (e.teardown_incomplete
                    || e.has_pascal_userd_bar1()
                    || (!removed_io && e.quiesce_record_pending))
        });
        if !has_any_pending {
            return if removed_io {
                true
            } else {
                !self.has_incomplete_teardown(gpu_id)
                    && !self.has_non_gm107_pending_teardown(gpu_id)
            };
        }
        let has_hw_incomplete = self
            .engines
            .iter()
            .any(|e| matches_slot(e) && (e.teardown_incomplete || e.has_pascal_userd_bar1()));
        if has_hw_incomplete && pci.is_null() {
            return false;
        }
        if !removed_io {
            let _ = self.quiesced_gpus.reserve_one();
        }
        let mut all_ok = true;
        let mut disabled_fault_ring = false;
        let mut last_slot: Option<(usize, usize)> = None;
        let mut pending_record_slot: Option<(usize, usize)> = None;
        for (idx, eng) in self.engines.iter_mut().enumerate() {
            if !matches_slot(eng) {
                continue;
            }
            let saved_token = if eng.owner_pci_token != 0 {
                eng.owner_pci_token
            } else {
                pci_token
            };
            if eng.teardown_incomplete {
                last_slot = Some((idx, saved_token));
                if eng.has_fault_ring_resources() {
                    disabled_fault_ring = true;
                }
                eng.pci = pci;
                eng.removed_teardown_io = removed_io;
                let ok = eng.deactivate();
                eng.removed_teardown_io = false;
                if !ok {
                    all_ok = false;
                }
            } else if eng.has_pascal_userd_bar1() {
                last_slot = Some((idx, saved_token));
                eng.pci = pci;
                eng.removed_teardown_io = removed_io;
                let ok = eng.restore_pascal_userd_bar1().is_ok();
                eng.removed_teardown_io = false;
                eng.pci = core::ptr::null_mut();
                if !ok {
                    all_ok = false;
                } else if !eng.quiesce_record_pending && eng.gm107_quarantined_gpu.is_none() {
                    eng.gpu_id = 0;
                    eng.owner_pci_token = 0;
                }
            } else if !removed_io && eng.quiesce_record_pending {
                pending_record_slot = Some((idx, saved_token));
            }
        }
        if self.should_stop_fault_poll(disabled_fault_ring) {
            unsafe { nv_rs_uvm_fault_poll_stop() };
        }
        if removed_io {
            return all_ok && !self.has_non_gm107_pending_teardown_for_pci(gpu_id, pci_token);
        }
        if all_ok && !self.has_pending_teardown(gpu_id) {
            if self.record_quiesced(gpu_id) {
                for eng in self.engines.iter_mut() {
                    if matches_slot(eng) && eng.quiesce_record_pending {
                        eng.quiesce_record_pending = false;
                        if !eng.has_pascal_userd_bar1()
                            && !eng.teardown_incomplete
                            && eng.gm107_quarantined_gpu.is_none()
                        {
                            eng.gpu_id = 0;
                            eng.owner_pci_token = 0;
                        }
                    }
                }
            } else {
                if let Some((idx, saved_token)) = last_slot.or(pending_record_slot) {
                    let eng = &mut self.engines[idx];
                    eng.gpu_id = gpu_id;
                    eng.owner_pci_token = saved_token;
                    eng.quiesce_record_pending = true;
                }
                return false;
            }
        }
        all_ok && !self.has_incomplete_teardown(gpu_id) && !self.has_non_gm107_pending_teardown(gpu_id)
    }

    /// Retries hardware teardown on any inactive slot for `gpu_id` marked `teardown_incomplete`
    /// or holding an unrestored Pascal USERD BAR1 binding (or retries recording quiescence for
    /// `quiesce_record_pending`) using a fresh live `pci` lease.
    #[inline(never)]
    pub fn retry_incomplete_teardown(&mut self, gpu_id: u32, pci: *mut c_void) -> bool {
        self.retry_incomplete_teardown_with_mode(gpu_id, pci, false)
    }

    /// Retries hardware teardown on any inactive slot for `(gpu_id, pci)` during serialized
    /// post-unbind cleanup (while `nv_rs_pci_removed_teardown_begin` holds `device_lock` and
    /// enables `nv_rs_pci_{read,write}32_removed`). Defers `record_quiesced` to
    /// `mark_pci_quiesced` after PCI DMA quiesce and flush-page clear complete.
    #[inline(never)]
    pub fn retry_incomplete_teardown_removed(&mut self, gpu_id: u32, pci: *mut c_void) -> bool {
        self.retry_incomplete_teardown_with_mode(gpu_id, pci, true)
    }

    /// Clears only the GM107 quarantine bits already confirmed in reset on hardware by an
    /// external serialized path (e.g. post-unbind removed-PCI flush drain). When `pci_token` is
    /// non-zero, restricts cleanup to records owned by that binding.
    #[inline(never)]
    pub fn clear_gm107_quarantine_confirmed(
        &mut self,
        gpu_id: u32,
        pci_token: usize,
        confirmed_pmc_mask: u32,
        confirmed_pgraph_halt: bool,
    ) {
        let token_matches = |entry_token: usize| pci_token == 0 || entry_token == pci_token;
        let pgraph_ok = confirmed_pgraph_halt && (confirmed_pmc_mask & (1u32 << 12)) != 0;
        for slot in self.gm107_quarantined_gpus.iter_mut() {
            if let Some(q) = slot.as_mut() {
                if q.gpu_id == gpu_id && token_matches(q.pci_token) {
                    if pgraph_ok {
                        q.req.need_pgraph_reset = false;
                    }
                    q.req.need_pfifo_ce_mask &= !confirmed_pmc_mask;
                    if q.req.is_empty() {
                        *slot = None;
                    }
                }
            }
        }
        if pgraph_ok {
            for engine in self.engines.iter_mut() {
                if engine.gm107_quarantined_gpu == Some(gpu_id)
                    && token_matches(engine.owner_pci_token)
                {
                    engine.gm107_quarantined_gpu = None;
                    if !engine.has_pascal_userd_bar1()
                        && !engine.teardown_incomplete
                        && !engine.quiesce_record_pending
                    {
                        engine.gpu_id = 0;
                        engine.owner_pci_token = 0;
                    }
                }
            }
        }
    }

    /// Confirms every required GM107 reset (`need_pfifo_ce_mask` and/or `need_pgraph_reset`)
    /// for `(gpu_id, pci_token)` using caller-supplied MMIO hooks, clearing ONLY that binding's
    /// quarantine once all its required bits read back clear (`0`). Any quarantine owned by a
    /// different PCI binding at `gpu_id` is left untouched and keeps returning `Err(-5)`.
    #[inline(never)]
    pub fn clear_gm107_quarantine_with_io<R, W, D>(
        &mut self,
        gpu_id: u32,
        pci_token: usize,
        read_reg: R,
        write_reg: W,
        delay_us: D,
    ) -> Result<(), i32>
    where
        R: FnMut(u64) -> Option<u32>,
        W: FnMut(u64, u32) -> bool,
        D: FnMut(u32),
    {
        let req = self.gm107_quarantine_req_for_pci(gpu_id, pci_token);
        if !req.is_empty() {
            if !confirm_gm107_reset_with_io(req, read_reg, write_reg, delay_us) {
                return Err(-5);
            }
            self.clear_gm107_quarantine_confirmed(
                gpu_id,
                pci_token,
                req.pmc_clear_mask(),
                req.need_pgraph_reset,
            );
        }
        if self.is_gm107_quarantined(gpu_id) {
            return Err(-5);
        }
        Ok(())
    }

    /// Checks whether `gpu_id` carries a GM107 reset quarantine whose prior PFIFO/CE or PGRAPH
    /// reset could not be confirmed, and attempts to confirm ALL required engine resets for
    /// `pci`'s binding BEFORE retiring a retained flush page, booting FECS/GPCCS, or reusing
    /// VRAM. Returns `Err(-5)` if any required reset for `gpu_id` remains unconfirmed.
    #[inline(never)]
    pub fn clear_gm107_quarantine(&mut self, gpu_id: u32, pci: *mut c_void) -> Result<(), i32> {
        if !self.is_gm107_quarantined(gpu_id) {
            return Ok(());
        }
        if pci.is_null() {
            return Err(-5);
        }
        self.clear_gm107_quarantine_with_io(
            gpu_id,
            pci as usize,
            |reg| {
                let mut val = 0u32;
                (unsafe { nv_rs_pci_read32(pci, reg, &mut val) } == 0).then_some(val)
            },
            |reg, val| unsafe { nv_rs_pci_write32(pci, reg, val) } == 0,
            |us| unsafe { nv_rs_os_busy_us(us) },
        )
    }

    #[inline(never)]
    pub fn activate_legacy(
        &mut self,
        gpu_id: u32,
        pci: *mut c_void,
        profile: &'static LegacyChipProfile,
        main_ctx_size: u64,
        vram_bytes: u64,
        vram_probed: bool,
        golden: Option<&nv_rs_core::gpu::gr_golden::GoldenRegions<'_>>,
    ) -> Result<(), i32> {
        if self.by_gpu(gpu_id).is_some() {
            return Ok(());
        }
        if self.is_gm107_quarantined(gpu_id)
            || self.engines.iter().any(|e| {
                !e.active && e.gpu_id == gpu_id && (e.teardown_incomplete || e.quiesce_record_pending)
            })
        {
            return Err(-5);
        }
        // A failed retirement retains the binding and GPU identity, but no
        // PCI pointer. Retry only on the owning lease and after a read-only
        // check that the old BAR1 registers have already been restored.
        if let Some(engine) = self
            .engines
            .iter_mut()
            .find(|e| e.gpu_id == gpu_id && e.has_pascal_userd_bar1())
        {
            if engine.owner_pci_token != 0 && engine.owner_pci_token != pci as usize {
                return Err(-16);
            }
            engine.pci = pci;
            let restored =
                engine.pascal_userd_registers_restored() && engine.flush_pascal_bar1().is_ok();
            engine.pci = core::ptr::null_mut();
            if !restored {
                return Err(-16);
            }
            engine.pascal_userd_bar1 = None;
            engine.gpu_id = 0;
            engine.owner_pci_token = 0;
        }
        let idx = self
            .engines
            .iter()
            .position(|e| {
                !e.active
                    && !e.has_pascal_userd_bar1()
                    && !e.teardown_incomplete
                    && e.gm107_quarantined_gpu.is_none()
                    && !e.quiesce_record_pending
            })
            .ok_or(-28)?;
        let res = self.engines[idx].activate_legacy(
            gpu_id,
            pci,
            profile,
            main_ctx_size,
            vram_bytes,
            vram_probed,
            golden,
        );
        if self.engines[idx].gm107_quarantined_gpu == Some(gpu_id)
            && self.record_gm107_quarantine(gpu_id, pci as usize, Gm107QuarantineReq::PGRAPH)
        {
            self.engines[idx].gm107_quarantined_gpu = None;
            if !self.engines[idx].has_pascal_userd_bar1()
                && !self.engines[idx].teardown_incomplete
                && !self.engines[idx].quiesce_record_pending
            {
                self.engines[idx].gpu_id = 0;
                self.engines[idx].owner_pci_token = 0;
            }
        }
        if res.is_ok()
            || self.is_gm107_quarantined(gpu_id)
            || self
                .engines
                .iter()
                .any(|e| !e.active && e.gpu_id == gpu_id && e.has_pascal_userd_bar1())
        {
            // Clear any earlier stop confirmation once activation succeeds OR leaves an
            // unconfirmed GM107 PGRAPH reset / Pascal BAR1 rollback behind.
            self.clear_quiesced(gpu_id);
        }
        res
    }

    /// Runs one dynamic PMU thermal/fan/power/P-state control tick across all active GPUs.
    #[allow(dead_code)]
    #[inline(never)]
    pub fn pmu_control_tick_all(&mut self) {
        for eng in self.engines.iter_mut() {
            if eng.active && !eng.pci.is_null() {
                let _ = eng.pmu_control_tick();
            }
        }
    }

    /// Handles live PMU & MIG subdevice controls (`0x20802609`, `0x20802620`, `0x20802608`,
    /// `0x20802607`, `0x20803801`) on an active `LiveEngine`.
    /// Returns `Some(NvStatus)` if handled by the live engine, or `None` to fall through.
    #[inline(never)]
    pub fn handle_pmu_mig_control(
        &mut self,
        gpu_id: u32,
        cmd: u32,
        params: &mut [u8],
    ) -> Option<NvStatus> {
        let eng = if gpu_id != 0 {
            self.by_gpu_mut(gpu_id)?
        } else {
            self.engines.iter_mut().find(|e| e.active)?
        };
        let _ = legacy_hal::chip::profile_for_chip; // keep legacy_hal import cleanly used
        match cmd {
            // NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_STATUS (`_nv058605rm`, 0x38 bytes)
            0x2080_2609 if params.len() >= 0x38 => {
                let _ = eng.pmu_control_tick();
                let mut buf = [0u8; 0x38];
                let st = eng.pmu_get_power_status(&mut buf);
                if st == NvStatus::OK {
                    for (i, &b) in buf.iter().enumerate() {
                        params[i] = core::hint::black_box(b);
                    }
                }
                Some(st)
            }
            // NV2080_CTRL_CMD_PMGR_PWR_POLICY_SET_CONTROL (`_nv058606rm`, 0x38 bytes)
            0x2080_2620 if params.len() >= 0x38 => {
                let mut buf = [0u8; 0x38];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = core::hint::black_box(params[i]);
                }
                Some(eng.pmu_apply_power_control(&buf))
            }
            // NV2080_CTRL_CMD_THERMAL_COOLER_GET_MODE (`_nv058570rm`)
            0x2080_2608 if !params.is_empty() => {
                let _ = eng.pmu_control_tick();
                params[0] = eng.pmu_get_fan_mode();
                Some(NvStatus::OK)
            }
            // NV2080_CTRL_CMD_CLK_VALIDATE_DOMAIN (`_nv058684rm`)
            0x2080_2607 if params.len() >= 4 => {
                let dom = u32::from_le_bytes([params[0], params[1], params[2], params[3]]);
                Some(eng.pmu_validate_clock_domain(dom))
            }
            // NV2080_CTRL_CMD_GPU_GET_MIG_MODE / KMIGMGR active query (`_nv041838rm`, 4 bytes)
            // Must NOT hijack 1928-byte `NV2080_CTRL_CMD_GRMGR_GET_GR_FS_INFO` (`_nv057954rm`).
            0x2080_3801 if params.len() == 4 => {
                let flags = u32::from(eng.mig_mgr.is_mig_active())
                    | (u32::from(eng.mig_mgr.hw_supported) << 1);
                let b = flags.to_le_bytes();
                params[0] = b[0];
                params[1] = b[1];
                params[2] = b[2];
                params[3] = b[3];
                Some(NvStatus::OK)
            }
            _ => None,
        }
    }

    #[allow(dead_code)]
    #[inline(never)]
    pub fn deactivate_gpu(&mut self, gpu_id: u32) -> bool {
        self.deactivate_gpu_with_pci(gpu_id, core::ptr::null_mut())
    }

    #[inline(never)]
    pub fn deactivate_gpu_with_pci(&mut self, gpu_id: u32, retry_pci: *mut c_void) -> bool {
        for eng in self.engines.iter_mut() {
            if eng.active && eng.gpu_id != gpu_id {
                for link in eng.nvlink_links.iter_mut() {
                    if link.remote_gpu_id == gpu_id {
                        link.active = false;
                        link.remote_gpu_id = 0;
                        link.remote_link = 0;
                    }
                }
            }
        }
        // Pre-reserve quiescence history capacity BEFORE tearing down hardware so a confirmed
        // stop does not lose its confirmation to a transient allocation failure.
        let _ = self.quiesced_gpus.reserve_one();
        let retry_token = retry_pci as usize;
        let mut found = false;
        let mut all_quiesced = true;
        let mut disabled_fault_ring = false;
        let mut last_slot: Option<(usize, usize)> = None;
        let mut pending_record_idx = None;
        for (idx, eng) in self.engines.iter_mut().enumerate() {
            if eng.gpu_id == gpu_id && (eng.active || !eng.pci.is_null()) {
                found = true;
                let saved_token = if eng.owner_pci_token != 0 {
                    eng.owner_pci_token
                } else {
                    eng.pci as usize
                };
                last_slot = Some((idx, saved_token));
                if eng.has_fault_ring_resources() {
                    disabled_fault_ring = true;
                }
                if !eng.deactivate() {
                    all_quiesced = false;
                }
            } else if !eng.active
                && eng.gpu_id == gpu_id
                && eng.teardown_incomplete
                && !retry_pci.is_null()
                && eng.owner_pci_token == retry_token
            {
                found = true;
                last_slot = Some((idx, eng.owner_pci_token));
                if eng.has_fault_ring_resources() {
                    disabled_fault_ring = true;
                }
                eng.pci = retry_pci;
                if !eng.deactivate() {
                    all_quiesced = false;
                }
            } else if !eng.active
                && eng.gpu_id == gpu_id
                && eng.quiesce_record_pending
                && (retry_token == 0 || eng.owner_pci_token == retry_token)
            {
                pending_record_idx = Some(idx);
            }
        }
        if self.should_stop_fault_poll(disabled_fault_ring) {
            unsafe { nv_rs_uvm_fault_poll_stop() };
        }
        if !found {
            if let Some(idx) = pending_record_idx {
                if self.record_quiesced(gpu_id) {
                    let eng = &mut self.engines[idx];
                    eng.quiesce_record_pending = false;
                    if !eng.has_pascal_userd_bar1() && eng.gm107_quarantined_gpu.is_none() {
                        eng.gpu_id = 0;
                        eng.owner_pci_token = 0;
                    }
                    return self.is_gpu_confirmed_quiesced(gpu_id);
                }
                return false;
            }
            return self.is_gpu_confirmed_quiesced(gpu_id);
        }
        if all_quiesced {
            if self.record_quiesced(gpu_id) {
                if let Some(idx) = pending_record_idx {
                    let eng = &mut self.engines[idx];
                    eng.quiesce_record_pending = false;
                    if !eng.has_pascal_userd_bar1() && eng.gm107_quarantined_gpu.is_none() {
                        eng.gpu_id = 0;
                        eng.owner_pci_token = 0;
                    }
                }
            } else {
                // Retain a retryable stopped-GPU marker AND its owning PCI token on the
                // deactivated slot so a later mark_pci_quiesced(gpu_id, _, pci_token) or
                // stop retry matches the exact removed binding once memory is available.
                if let Some((idx, saved_token)) = last_slot {
                    let eng = &mut self.engines[idx];
                    eng.gpu_id = gpu_id;
                    eng.owner_pci_token = saved_token;
                    eng.quiesce_record_pending = true;
                }
                all_quiesced = false;
            }
        } else {
            self.clear_quiesced(gpu_id);
        }
        all_quiesced
    }

    /// Marks `gpu_id` as MINION-ready and automatically discovers & trains all GV100
    /// NVLink 2.0 peer links across all currently active `nvlink_ready` GPUs.
    #[inline(never)]
    pub fn set_nvlink_ready_and_train(&mut self, gpu_id: u32, runlists: &dyn RunlistOwner) {
        use nv_rs_core::gpu::nvlink_gv100 as nvl;
        if let Some(eng) = self.by_gpu_mut(gpu_id) {
            eng.nvlink_ready = true;
        } else {
            return;
        }
        let ready_count = self
            .engines
            .iter()
            .filter(|e| e.active && e.nvlink_ready)
            .count();
        if ready_count < 2 {
            return;
        }

        // 1a. Exact GV100 `_nv038279rm` (`ioctrlSetupLinkPlls_GV100`) + `nvlink_initialize.c` order —
        //     run ONCE per GPU (`!eng.nvlink_phy_init_done`) so probing later GPUs never re-sends
        //     INITPLL/INITPHY to already-initialized PLL pairs or links waiting in HWCFG/ACTIVE:
        //     - Step 0: INITRXTERM (0x05) on links in INIT (enables RX termination for peer RX_DET).
        //     - Step 1 (`_nv047367rm`): INITPLL (0x20, 25.78125 Gbps) ONLY on PLL master links (0, 2, 4)
        //       when neither master nor slave is already in SWCFG/ACTIVE.
        //     - Step 2 (`_nv037939rm`): IOCTRL+0x800 |= 0x40.
        //     - Step 3 (`_nv038543rm` -> `_nv021147rm`): GV100 TX clock switch to PLL via
        //       `0x132410 |= 0x1000`, `0x22424 = (rd & 0xffffc3f8) | 0x1c17`,
        //       `0x132420 + link*0x10 &= !1`, poll `(0x132424 + link*0x10) & 0x20 == 0`.
        //     - Step 4: INITPHY (1) on links still in INIT (0).
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                if nvl::link_state(eng, link) == nvl::LINK_STATE_INIT {
                    let _ = nvl::send_dlcmd(eng, link, nvl::DLCMD_INITRXTERM, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
            for &master in &nvl::GV100_PLL_MASTER_LINKS {
                let slave = master + 1;
                let st_m = nvl::link_state(eng, master);
                let st_s = nvl::link_state(eng, slave);
                let pll_in_use = st_m == nvl::LINK_STATE_SWCFG
                    || st_m == nvl::LINK_STATE_ACTIVE
                    || st_s == nvl::LINK_STATE_SWCFG
                    || st_s == nvl::LINK_STATE_ACTIVE;
                if !pll_in_use {
                    let _ = nvl::send_dlcmd(eng, master, nvl::DLCMD_INITPLL, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
            // `_nv037939rm`: IOCTRL+0x800 |= 0x40 between INITPLL and clk switch.
            nvl::enable_ioctrl_pll_clk(eng);
            // `_nv038543rm` -> `_nv021147rm`: GV100 NVLink TX clock switch to PLL.
            nvl::enable_nvlink_refclk(eng, |us| unsafe {
                nv_rs_os_busy_us(us);
            });
        }
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                if nvl::link_state(eng, link) == nvl::LINK_STATE_INIT {
                    let _ = nvl::send_dlcmd(eng, link, nvl::DLCMD_INITPHY, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
        }
        // 1b. RXCAL (`_nv038447rm`): enable RXCAL on newly-initialized links not yet in SWCFG/ACTIVE,
        //     wait 200 us, poll done.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                let st = nvl::link_state(eng, link);
                if st != nvl::LINK_STATE_SWCFG && st != nvl::LINK_STATE_ACTIVE {
                    nvl::start_rxcal(eng, link);
                }
            }
        }
        unsafe { nv_rs_os_busy_us(200) };
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                continue;
            }
            for link in 0..6u8 {
                let st = nvl::link_state(eng, link);
                if st != nvl::LINK_STATE_SWCFG && st != nvl::LINK_STATE_ACTIVE {
                    let _ = nvl::wait_rxcal_done(eng, link, 20, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
        }
        // 1c. TX_DATA_READY (`_nv037898rm`): INITLANEENABLE (3) -> INITDLPL (4) on newly-initialized
        //     links not yet in SWCFG/ACTIVE (covers both fresh-boot INIT and reload-stale HWCFG).
        for &cmd in &[nvl::DLCMD_INITLANEENABLE, nvl::DLCMD_INITDLPL] {
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready && !eng.nvlink_phy_init_done) {
                    continue;
                }
                for link in 0..6u8 {
                    let st = nvl::link_state(eng, link);
                    if st != nvl::LINK_STATE_SWCFG && st != nvl::LINK_STATE_ACTIVE {
                        let _ = nvl::send_dlcmd(eng, link, cmd, |us| unsafe {
                            nv_rs_os_busy_us(us);
                        });
                    }
                }
            }
        }
        // 1d. Init NVLTLC (`_nv038166rm`) + per-link NVLMIF (`_nv038151rm`) on newly-initialized
        //     GPUs, then request SWCFG/SAFE (0xf0014 / 0xf0024). Also nudge any non-active link
        //     on previously-initialized GPUs that dropped back to INIT (0) without touching PLL/PHY.
        //     Per `nvlink_initialize.c`, do NOT write TX_SAFE (0x64) before SWCFG.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            if !eng.nvlink_phy_init_done {
                for link in 0..6u8 {
                    let st = nvl::link_state(eng, link);
                    nvl::init_tlc(eng, link);
                    nvl::init_mif(eng, link);
                    if st == nvl::LINK_STATE_ACTIVE {
                        nvl::request_active_to_safe(eng, link);
                    } else if st != nvl::LINK_STATE_SWCFG {
                        nvl::request_safe_state(eng, link);
                    }
                }
                eng.nvlink_phy_init_done = true;
            } else {
                for link in 0..6u8 {
                    if !eng.nvlink_links[link as usize].active
                        && nvl::link_state(eng, link) == nvl::LINK_STATE_INIT
                    {
                        nvl::request_safe_state(eng, link);
                    }
                }
            }
        }
        // Wait 100 ms for newly paired physical links to complete HWCFG -> SAFE (SWCFG == 2).
        for _ in 0..100u32 {
            unsafe { nv_rs_os_busy_us(1000) };
        }

        // 2. Write unique AN0 discovery tokens on every SAFE non-ACTIVE link.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            let gid = eng.gpu_id;
            for link in 0..6u8 {
                if !eng.nvlink_links[link as usize].active
                    && nvl::link_state(eng, link) == nvl::LINK_STATE_SWCFG
                {
                    let tok = nvl::make_discovery_token(gid, link);
                    let _ = nvl::write_discovery_token(eng, link, tok, |us| unsafe {
                        nv_rs_os_busy_us(us);
                    });
                }
            }
        }
        for _ in 0..20u32 {
            unsafe { nv_rs_os_busy_us(1000) };
        }

        // 3. Read AN0 discovery tokens and record newly discovered remote peers.
        let mut newly_discovered = false;
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            let gid = eng.gpu_id;
            for link in 0..6u8 {
                if !eng.nvlink_links[link as usize].active
                    && nvl::link_state(eng, link) == nvl::LINK_STATE_SWCFG
                {
                    if let Some(tok) =
                        nvl::read_discovery_token(eng, link, |us| unsafe { nv_rs_os_busy_us(us) })
                    {
                        if let Some((rem_gpu, rem_link)) = nvl::parse_discovery_token(tok) {
                            if rem_gpu != gid {
                                eng.nvlink_links[link as usize].remote_gpu_id = rem_gpu;
                                eng.nvlink_links[link as usize].remote_link = rem_link;
                                newly_discovered = true;
                            }
                        }
                    }
                }
            }
        }
        if !newly_discovered {
            return;
        }

        // 3b. Run GV100 MINION link negotiation & equalization (`_nv038499rm` modes
        //     0x13/0x14/0x16 -> DLCMD 0x0d INITNEGOTIATE, 0x0e INITOPTIMIZE, 0x0f POST_INITOPTIMIZE)
        //     simultaneously across both ends of all newly discovered links before SAFE -> HS.
        for &dlcmd in &[
            nvl::DLCMD_INITNEGOTIATE,
            nvl::DLCMD_INITOPTIMIZE,
            nvl::DLCMD_POST_INITOPTIMIZE,
        ] {
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready) {
                    continue;
                }
                for link in 0..6u8 {
                    let info = eng.nvlink_links[link as usize];
                    if !info.active && info.remote_gpu_id != 0 {
                        nvl::start_dlcmd(eng, link, dlcmd);
                    }
                }
            }
            for _ in 0..500u32 {
                let mut all_ready = true;
                for eng in self.engines.iter_mut() {
                    if !(eng.active && eng.nvlink_ready) {
                        continue;
                    }
                    for link in 0..6u8 {
                        let info = eng.nvlink_links[link as usize];
                        if !info.active && info.remote_gpu_id != 0 {
                            if !nvl::dlcmd_is_ready(eng, link) {
                                all_ready = false;
                            }
                        }
                    }
                }
                if all_ready {
                    break;
                }
                unsafe { nv_rs_os_busy_us(1000) };
            }
        }

        // 4a. Issue NON-BLOCKING sublink SAFE -> HS (0x04) simultaneously on all discovered links.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            for link in 0..6u8 {
                let info = eng.nvlink_links[link as usize];
                if !info.active && info.remote_gpu_id != 0 {
                    nvl::start_sublink_hs(eng, link);
                }
            }
        }
        // Poll SUBLINK_CHANGE status (bits 1:0 == 0 -> DONE, 1 -> BUSY, 2 -> FAULT, `_nv038539rm`)
        // up to 500 ms before SAFE -> ACTIVE.
        for _ in 0..500u32 {
            let mut all_hs = true;
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready) {
                    continue;
                }
                for link in 0..6u8 {
                    let info = eng.nvlink_links[link as usize];
                    if !info.active && info.remote_gpu_id != 0 {
                        if (nvl::sublink_change_status(eng, link) & 0x3) == 1 {
                            all_hs = false;
                        }
                    }
                }
            }
            if all_hs {
                break;
            }
            unsafe { nv_rs_os_busy_us(1000) };
        }
        // 4b. Issue NON-BLOCKING link SAFE -> ACTIVE (0xf0034) simultaneously on all discovered links.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            for link in 0..6u8 {
                let info = eng.nvlink_links[link as usize];
                if !info.active && info.remote_gpu_id != 0 {
                    nvl::request_active_state(eng, link);
                }
            }
        }

        // 5. Poll up to 500 ms until discovered links reach ACTIVE (state == 3).
        for _ in 0..500u32 {
            let mut all_up = true;
            for eng in self.engines.iter_mut() {
                if !(eng.active && eng.nvlink_ready) {
                    continue;
                }
                for link in 0..6u8 {
                    let info = eng.nvlink_links[link as usize];
                    if !info.active && info.remote_gpu_id != 0 {
                        if nvl::link_state(eng, link) != nvl::LINK_STATE_ACTIVE {
                            all_up = false;
                        }
                    }
                }
            }
            if all_up {
                break;
            }
            unsafe { nv_rs_os_busy_us(1000) };
        }

        // 6. Finalize active flags and log every newly trained link.
        for eng in self.engines.iter_mut() {
            if !(eng.active && eng.nvlink_ready) {
                continue;
            }
            let gid = eng.gpu_id;
            for link in 0..6u8 {
                let info = eng.nvlink_links[link as usize];
                if !info.active && info.remote_gpu_id != 0 {
                    let st = nvl::link_state(eng, link);
                    if st == nvl::LINK_STATE_ACTIVE {
                        eng.nvlink_links[link as usize].active = true;
                    } else {
                        eng.nvlink_links[link as usize].remote_gpu_id = 0;
                        eng.nvlink_links[link as usize].remote_link = 0;
                    }
                    unsafe {
                        nv_rs_nvlink_link_log(
                            gid,
                            u32::from(link),
                            info.remote_gpu_id,
                            u32::from(info.remote_link),
                            u32::from(st),
                            u32::from(nvl::LINK_STATE_ACTIVE),
                        );
                    }
                }
            }
            // Reprogram GV100 CE PCE2LCE topology for the actual discovered peer count.
            let mut peer_ids = [0u32; 6];
            let mut peer_counts = [0u32; 6];
            let mut num_peers = 0usize;
            for link in 0..6usize {
                let info = eng.nvlink_links[link];
                if info.active && info.remote_gpu_id != 0 {
                    let mut found = false;
                    for p in 0..num_peers {
                        if peer_ids[p] == info.remote_gpu_id {
                            peer_counts[p] += 1;
                            found = true;
                            break;
                        }
                    }
                    if !found && num_peers < 6 {
                        peer_ids[num_peers] = info.remote_gpu_id;
                        peer_counts[num_peers] = 1;
                        num_peers += 1;
                    }
                }
            }
            if num_peers > 0 {
                let mut max_links = 0u32;
                for p in 0..num_peers {
                    if peer_counts[p] > max_links {
                        max_links = peer_counts[p];
                    }
                }
                let fused_off = nvl::nvlink_is_fused_off(eng);
                let topo =
                    nvl::select_gv100_pce2lce_topology(fused_off, 0, max_links, num_peers as u32);
                let mut topo_key = 0u64;
                for i in 0..9usize {
                    topo_key |= u64::from(topo.pce2lce[i] & 0xf) << (i * 4);
                }
                if eng.ce_pce2lce_key != topo_key {
                    // Quiesce & unbind the internal CE3 scrubber, then reset CE0..CE8 in
                    // NV_PMC_ENABLE (0x200) before changing PCE2LCE so newly-bonded PCEs
                    // (notably PCE8 -> LCE3) latch the updated PCE-to-LCE mapping cleanly
                    // instead of faulting with UNBOUND_INST_BLOCK.
                    let had_scrub = eng.scrub_ce.active;
                    let quiesced = !had_scrub || eng.stop_scrub_ce(runlists);
                    if quiesced {
                        const PMC_ENABLE_ALL_CE: u32 = (1 << 6)
                            | (1 << 7)
                            | (1 << 9)
                            | (1 << 10)
                            | (1 << 11)
                            | (1 << 21)
                            | (1 << 22)
                            | (1 << 23)
                            | (1 << 24);
                        let pmc = eng.rd32(0x200);
                        eng.wr32(0x200, pmc & !PMC_ENABLE_ALL_CE);
                        let _ = eng.rd32(0x200);
                        unsafe { nv_rs_os_busy_us(20) };
                        eng.wr32(0x200, pmc | PMC_ENABLE_ALL_CE);
                        let _ = eng.rd32(0x200);
                        unsafe { nv_rs_os_busy_us(20) };
                        let _ = nvl::configure_gv100_ce_pce2lce_for_topology(eng, topo);
                        eng.ce_pce2lce_key = topo_key;
                        if had_scrub {
                            eng.init_scrub_ce(runlists);
                        }
                    }
                }
            }
        }
    }

    /// Returns the 6-bit mask of ACTIVE NVLinks from `local_gpu` to `remote_gpu`.
    pub fn nvlink_mask_between(&self, local_gpu: u32, remote_gpu: u32) -> u8 {
        let Some(eng) = self.by_gpu(local_gpu) else {
            return 0;
        };
        let mut mask = 0u8;
        for (idx, link) in eng.nvlink_links.iter().enumerate() {
            if link.active && link.remote_gpu_id == remote_gpu {
                mask |= 1u8 << idx;
            }
        }
        mask
    }

    /// Iterates over all active engines with their `(gpu_id, active_mask, links)`.
    pub fn for_each_nvlink_state(
        &self,
        mut f: impl FnMut(u32, u32, [nv_rs_core::gpu::nvlink::NvlinkLiveLinkInfo; 6]),
    ) {
        for eng in self.engines.iter() {
            if !eng.active {
                continue;
            }
            let mut mask = 0u32;
            for (idx, link) in eng.nvlink_links.iter().enumerate() {
                if link.active {
                    mask |= 1u32 << idx;
                }
            }
            f(eng.gpu_id, mask, eng.nvlink_links);
        }
    }

    #[inline(never)]
    pub fn service_all_interrupts(&mut self) {
        for eng in self.engines.iter_mut() {
            if eng.active {
                eng.service_interrupts();
            }
        }
    }

    /// Programs one direction of the GV100 hardware PCIe P2P Mailbox (`_nv039581rm` ->
    /// `_nv018646rm` on `local`, `_nv018649rm` + `_nv039666rm` on `remote`).
    #[inline(never)]
    fn program_p2p_mailbox_one_way(
        local: &LiveEngine,
        bar0_l: u64,
        peer_l: u8,
        remote: &LiveEngine,
        bar0_r: u64,
        bar1_r: u64,
        peer_r: u8,
    ) {
        let local_to_remote = bar0_l.wrapping_add(0x13_9000);
        let remote_to_local = bar0_r.wrapping_add(0x13_9000);
        let remote_bar1_off = u64::from(peer_r) * 0x1_0000;
        let wmbox_addr = bar1_r.wrapping_add(remote_bar1_off);
        let off_l = u64::from(peer_l) * 0x40;
        let off_r = u64::from(peer_r) * 0x40;

        // 1. `0x20800a71` -> `_nv018646rm` (`busSetupMailboxLocal_GP100`/`GV100`) on `local`:
        let rreqmb = remote_to_local.wrapping_add(off_r).wrapping_add(0x68);
        let wreqmb = remote_to_local.wrapping_add(off_r).wrapping_add(0x70);
        local.wr32(0x13_9048 + off_l, rreqmb as u32);
        local.wr32(0x13_904c + off_l, (rreqmb >> 32) as u32);
        local.wr32(0x13_9050 + off_l, wmbox_addr as u32);
        local.wr32(0x13_9054 + off_l, (wmbox_addr >> 32) as u32);
        local.wr32(0x13_9058 + off_l, wreqmb as u32);
        local.wr32(0x13_905c + off_l, (wreqmb >> 32) as u32);
        let local_wmbox_lo = local.rd32(0x13_9040 + off_l);
        let local_wmbox_hi = local.rd32(0x13_9044 + off_l);
        let local_wmbox = (u64::from(local_wmbox_hi) << 32) | u64::from(local_wmbox_lo);

        // 2. `0x20800a72` -> `_nv018649rm` (`busSetupMailboxRemote_GP100`/`GV100`) on `remote`:
        let bar1_slot_cfg = (((remote_bar1_off >> 16) as u32) * 2) & 0x7_fffe;
        let rresp = local_to_remote
            .wrapping_add(0x1000)
            .wrapping_add(u64::from(peer_l) * 0x100);
        remote.wr32(0x13_9064 + off_r, bar1_slot_cfg);
        remote.wr32(0x13_92fc + off_r, rresp as u32);
        remote.wr32(0x13_9300 + off_r, (rresp >> 32) as u32);

        // 3. `_nv039666rm` (`kbusWriteP2PMailbox_GP100`/`GV100`) on `remote`:
        let _ = remote.rd32(0x13_9068 + off_r);
        remote.wr32(0x13_9068 + off_r, local_wmbox as u32);
        remote.wr32(0x13_906c + off_r, (local_wmbox >> 32) as u32);
    }

    /// Returns the assigned hardware peer ID (`0..7`) on `local_gpu` targeting `remote_gpu`,
    /// if a PCIe P2P Mailbox link is already active.
    pub fn peer_id_for(&self, local_gpu: u32, remote_gpu: u32) -> Option<u8> {
        let eng = self.by_gpu(local_gpu)?;
        eng.p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == remote_gpu && s.refcount > 0)
            .map(|idx| idx as u8)
    }

    /// Allocates peer IDs and programs the bidirectional GV100 hardware PCIe P2P Mailbox
    /// (`_nv039348rm` -> `_nv039581rm` in both directions) between `gpu_a` and `gpu_b`.
    #[inline(never)]
    pub fn setup_p2p_mailbox(
        &mut self,
        gpu_a: u32,
        bar0_a: u64,
        bar1_a: u64,
        gpu_b: u32,
        bar0_b: u64,
        bar1_b: u64,
    ) -> Option<(u8, u8)> {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return None;
        }
        let idx_a = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_a)?;
        let idx_b = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_b)?;
        if idx_a == idx_b {
            return None;
        }
        if let Some(peer_a) = self.engines[idx_a]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == gpu_b && s.refcount > 0)
        {
            let peer_b = self.engines[idx_a].p2p_peers[peer_a].remote_peer_id as usize;
            if peer_b < 8 && self.engines[idx_b].p2p_peers[peer_b].remote_gpu_id == gpu_a {
                self.engines[idx_a].p2p_peers[peer_a].refcount = self.engines[idx_a].p2p_peers
                    [peer_a]
                    .refcount
                    .saturating_add(1);
                self.engines[idx_b].p2p_peers[peer_b].refcount = self.engines[idx_b].p2p_peers
                    [peer_b]
                    .refcount
                    .saturating_add(1);
                return Some((peer_a as u8, peer_b as u8));
            }
        }
        let peer_a = self.engines[idx_a]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == 0)? as u8;
        let peer_b = self.engines[idx_b]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == 0)? as u8;

        let mask_a = self.nvlink_mask_between(gpu_a, gpu_b);
        let mask_b = self.nvlink_mask_between(gpu_b, gpu_a);
        let use_nvlink = mask_a != 0 && mask_b != 0;

        if use_nvlink {
            let apply_hshub =
                |eng: &mut LiveEngine, peer_id: u8, link_mask: u8| -> (u32, u32, u32) {
                    use nv_rs_core::gpu::nvlink_gv100 as nvl;
                    let mask = u32::from(link_mask & nvl::GV100_LINK_MASK);
                    let mut c0 = eng.rd32(u64::from(nvl::HSHUB_CONFIG0));
                    let mut c1 = eng.rd32(u64::from(nvl::HSHUB_CONFIG1));
                    let mut c2 = eng.rd32(u64::from(nvl::HSHUB_CONFIG2));
                    let c6 = eng.rd32(0x001f_bc18);
                    c0 &= !(1u32 << (16 + u32::from(peer_id)));
                    if peer_id < 4 {
                        let shift = u32::from(peer_id) * 8;
                        c1 = (c1 & !(0xffu32 << shift)) | (mask << shift);
                    } else {
                        let shift = u32::from(peer_id - 4) * 8;
                        c2 = (c2 & !(0xffu32 << shift)) | (mask << shift);
                    }
                    let rc = unsafe { nv_rs_runtime_request_hshub_update(eng.pci, c0, c1, c2, c6) };
                    if rc != 0 {
                        // Fallback direct write when PMU is not booted/enforcing priv level.
                        let _ = nvl::program_hshub_peer(eng, peer_id, link_mask);
                    }
                    let _ = nvl::set_use_nvlink_peer(eng, peer_id, true);
                    (
                        eng.rd32(u64::from(nvl::HSHUB_CONFIG0)),
                        eng.rd32(u64::from(nvl::HSHUB_CONFIG1)),
                        eng.rd32(u64::from(nvl::HSHUB_NUM_ACTIVE_LTCS)),
                    )
                };
            let (c0a, c1a, c2a) = apply_hshub(&mut self.engines[idx_a], peer_a, mask_a);
            let (c0b, c1b, c2b) = apply_hshub(&mut self.engines[idx_b], peer_b, mask_b);
            unsafe {
                nv_rs_nvlink_hshub_log(gpu_a, u32::from(peer_a), u32::from(mask_a), c0a, c1a, c2a);
                nv_rs_nvlink_hshub_log(gpu_b, u32::from(peer_b), u32::from(mask_b), c0b, c1b, c2b);
            }
        } else {
            Self::program_p2p_mailbox_one_way(
                &self.engines[idx_a],
                bar0_a,
                peer_a,
                &self.engines[idx_b],
                bar0_b,
                bar1_b,
                peer_b,
            );
            Self::program_p2p_mailbox_one_way(
                &self.engines[idx_b],
                bar0_b,
                peer_b,
                &self.engines[idx_a],
                bar0_a,
                bar1_a,
                peer_a,
            );
        }

        self.engines[idx_a].p2p_peers[peer_a as usize] = P2pPeerSlot {
            remote_gpu_id: gpu_b,
            remote_peer_id: peer_b,
            refcount: 1,
            is_nvlink: use_nvlink,
        };
        self.engines[idx_b].p2p_peers[peer_b as usize] = P2pPeerSlot {
            remote_gpu_id: gpu_a,
            remote_peer_id: peer_a,
            refcount: 1,
            is_nvlink: use_nvlink,
        };
        Some((peer_a, peer_b))
    }

    /// Decrements the refcount on the P2P Mailbox link between `gpu_a` and `gpu_b` and
    /// tears down both hardware slots (`_nv018452rm`) when the refcount reaches 0.
    #[inline(never)]
    pub fn teardown_p2p_mailbox(&mut self, gpu_a: u32, gpu_b: u32) {
        if gpu_a == 0 || gpu_b == 0 || gpu_a == gpu_b {
            return;
        }
        let Some(idx_a) = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_a)
        else {
            return;
        };
        let Some(idx_b) = self
            .engines
            .iter()
            .position(|e| e.active && e.gpu_id == gpu_b)
        else {
            return;
        };
        if let Some(peer_a) = self.engines[idx_a]
            .p2p_peers
            .iter()
            .position(|s| s.remote_gpu_id == gpu_b && s.refcount > 0)
        {
            let peer_b = self.engines[idx_a].p2p_peers[peer_a].remote_peer_id as usize;
            let new_rc = self.engines[idx_a].p2p_peers[peer_a]
                .refcount
                .saturating_sub(1);
            self.engines[idx_a].p2p_peers[peer_a].refcount = new_rc;
            if peer_b < 8 && self.engines[idx_b].p2p_peers[peer_b].remote_gpu_id == gpu_a {
                self.engines[idx_b].p2p_peers[peer_b].refcount = new_rc;
            }
            if new_rc == 0 {
                let clear_hshub = |eng: &mut LiveEngine, peer_id: u8| {
                    use nv_rs_core::gpu::nvlink_gv100 as nvl;
                    if peer_id >= 8 {
                        return;
                    }
                    let mut c0 = eng.rd32(u64::from(nvl::HSHUB_CONFIG0));
                    let mut c1 = eng.rd32(u64::from(nvl::HSHUB_CONFIG1));
                    let mut c2 = eng.rd32(u64::from(nvl::HSHUB_CONFIG2));
                    let c6 = eng.rd32(u64::from(nvl::HSHUB_CONFIG6));
                    c0 |= 1u32 << (16 + u32::from(peer_id));
                    if peer_id < 4 {
                        c1 &= !(0xffu32 << (u32::from(peer_id) * 8));
                    } else {
                        c2 &= !(0xffu32 << (u32::from(peer_id - 4) * 8));
                    }
                    let rc = unsafe { nv_rs_runtime_request_hshub_update(eng.pci, c0, c1, c2, c6) };
                    if rc != 0 {
                        nvl::clear_hshub_peer(eng, peer_id);
                    }
                };
                if self.engines[idx_a].p2p_peers[peer_a].is_nvlink {
                    clear_hshub(&mut self.engines[idx_a], peer_a as u8);
                } else {
                    self.engines[idx_a].destroy_p2p_mailbox_slot(peer_a as u8);
                }
                self.engines[idx_a].p2p_peers[peer_a] = P2pPeerSlot::empty();
                if peer_b < 8 && self.engines[idx_b].p2p_peers[peer_b].remote_gpu_id == gpu_a {
                    if self.engines[idx_b].p2p_peers[peer_b].is_nvlink {
                        clear_hshub(&mut self.engines[idx_b], peer_b as u8);
                    } else {
                        self.engines[idx_b].destroy_p2p_mailbox_slot(peer_b as u8);
                    }
                    self.engines[idx_b].p2p_peers[peer_b] = P2pPeerSlot::empty();
                }
            }
        }
    }

    #[inline(never)]
    pub fn clear_and_free(&mut self) {
        for eng in self.engines.iter_mut() {
            eng.clear_and_free();
        }
        self.quiesced_gpus.clear_and_free();
    }

    #[inline(never)]
    pub fn flush_gpu_tlb(&mut self, gpu_id: u32, pdb_phys: u64) {
        if pdb_phys == 0 {
            return;
        }
        if gpu_id != 0 {
            if let Some(eng) = self.by_gpu_mut(gpu_id) {
                let _ = eng.flush_tlb(pdb_phys);
            }
        } else {
            for eng in self.engines.iter_mut() {
                if eng.active {
                    let _ = eng.flush_tlb(pdb_phys);
                }
            }
        }
    }

    /// Flushes the MMU TLB for the exact GPU `gpu_id` (including valid GPU ID `0`) without
    /// falling back to a broadcast across other GPUs.
    #[inline(never)]
    pub fn flush_gpu_tlb_exact(&mut self, gpu_id: u32, pdb_phys: u64) {
        if pdb_phys == 0 {
            return;
        }
        if let Some(eng) = self.by_gpu_mut(gpu_id) {
            let _ = eng.flush_tlb(pdb_phys);
        }
    }
}

impl Engine for LiveEnginePool {
    fn present(&self, gpu: u32) -> bool {
        self.by_gpu(gpu).is_some()
    }

    fn kernel_ids(&mut self, gpu: u32) -> KernelIds {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.kernel_ids(gpu),
            None => KernelIds {
                channel_blocks: 0,
                groups: 0,
                channels: 0,
            },
        }
    }

    fn engine_runlist(&mut self, gpu: u32, engine: u32) -> Option<u32> {
        self.by_gpu_mut(gpu)?.engine_runlist(gpu, engine)
    }

    fn ramfc_policy(&mut self, gpu: u32) -> RamfcPolicy {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.ramfc_policy(gpu),
            None => RamfcPolicy {
                flag_3f9: false,
                engine_mode_84c: Some(2),
                subdevice: 0,
            },
        }
    }

    fn timestamp(&mut self, gpu: u32) -> [u32; 2] {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.timestamp(gpu),
            None => [0, 0],
        }
    }

    fn dummy_page(&mut self, gpu: u32) -> Option<u64> {
        self.by_gpu_mut(gpu)?.dummy_page(gpu)
    }

    fn method_buffers_alloc(&mut self, gpu: u32, group: u32) -> Result<[u64; RUNQUEUES], NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.method_buffers_alloc(gpu, group),
            None => Err(status::INVALID_STATE),
        }
    }

    fn method_buffers_free(&mut self, gpu: u32, group: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.method_buffers_free(gpu, group);
        }
    }

    fn instance_alloc(&mut self, gpu: u32, channel: u32) -> Result<Instance, NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_alloc(gpu, channel),
            None => Err(status::INVALID_STATE),
        }
    }

    fn instance_free(&mut self, gpu: u32, channel: u32, instance: Instance) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.instance_free(gpu, channel, instance);
        }
    }

    fn instance_begin(&mut self, gpu: u32, instance: Instance, phase: Phase) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_begin(gpu, instance, phase),
            None => status::INVALID_STATE,
        }
    }

    fn instance_end(&mut self, gpu: u32, instance: Instance, phase: Phase) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.instance_end(gpu, instance, phase);
        }
    }

    fn instance_zero(&mut self, gpu: u32, instance: Instance, offset: u32, bytes: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_zero(gpu, instance, offset, bytes),
            None => status::INVALID_STATE,
        }
    }

    fn instance_write(&mut self, gpu: u32, instance: Instance, words: &[(u32, u32)]) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_write(gpu, instance, words),
            None => status::INVALID_STATE,
        }
    }

    fn instance_write64(
        &mut self,
        gpu: u32,
        instance: Instance,
        offset: u32,
        value: u64,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_write64(gpu, instance, offset, value),
            None => status::INVALID_STATE,
        }
    }

    fn instance_flush(&mut self, gpu: u32, instance: Instance) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.instance_flush(gpu, instance);
        }
    }

    fn instance_modify(
        &mut self,
        gpu: u32,
        instance: Instance,
        offset: u32,
        clear: u32,
        set: u32,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.instance_modify(gpu, instance, offset, clear, set),
            None => status::INVALID_STATE,
        }
    }

    fn userd_block_available(&self, gpu: u32, block: u32, owner: u64) -> bool {
        self.by_gpu(gpu).is_none_or(|engine| {
            !engine.has_pascal_userd_bar1()
                || unsafe { nv_rs_rmapi_userd_block_available(gpu, block, owner) }
        })
    }

    fn pascal_userd_slot(&self, gpu: u32, channel: u32) -> Result<Option<(u64, u64)>, NvStatus> {
        self.by_gpu(gpu)
            .ok_or(status::NOT_SUPPORTED)?
            .pascal_userd_slot(gpu, channel)
    }

    fn clear_pascal_userd_block(&mut self, gpu: u32, userd: u64) -> NvStatus {
        self.by_gpu_mut(gpu)
            .map_or(status::INVALID_STATE, |engine| {
                engine.clear_pascal_userd_block(gpu, userd)
            })
    }

    fn userd_clear(&mut self, gpu: u32, address: u64, bytes: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.userd_clear(gpu, address, bytes),
            None => status::INVALID_STATE,
        }
    }

    fn bind(&mut self, gpu: u32, channel: u32, word: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.bind(gpu, channel, word),
            None => status::INVALID_STATE,
        }
    }

    fn enable(&mut self, gpu: u32, channel: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.enable(gpu, channel),
            None => status::INVALID_STATE,
        }
    }

    fn disable(&mut self, gpu: u32, channel: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.disable(gpu, channel),
            None => status::INVALID_STATE,
        }
    }

    fn channel_idle(&mut self, gpu: u32, channel: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.channel_idle(gpu, channel);
        }
    }

    fn unbind(&mut self, gpu: u32, channel: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.unbind(gpu, channel),
            None => status::INVALID_STATE,
        }
    }

    fn channel_status(&mut self, gpu: u32, channel: u32) -> u32 {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.channel_status(gpu, channel),
            None => 0,
        }
    }

    fn bus_flush(&mut self, gpu: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.bus_flush(gpu);
        }
    }

    fn runlist_flush(&mut self, gpu: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.runlist_flush(gpu);
        }
    }

    fn runlist_begin(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_begin(gpu, runlist),
            None => status::INVALID_STATE,
        }
    }

    fn runlist_wait(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_wait(gpu, runlist),
            None => status::INVALID_STATE,
        }
    }

    fn runlist_prefix_entries(&self, gpu: u32, runlist: u32) -> usize {
        self.by_gpu(gpu)
            .map_or(0, |e| e.runlist_prefix_entries(gpu, runlist))
    }

    fn runlist_max_entries(&self, gpu: u32) -> usize {
        self.by_gpu(gpu)
            .map_or(0x2_0000 / 16, |e| e.runlist_max_entries(gpu))
    }

    fn runlist_group(&mut self, gpu: u32, header: [u32; 4]) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_group(gpu, header),
            None => status::INVALID_STATE,
        }
    }

    fn runlist_channel(&mut self, gpu: u32, entry: [u32; 4]) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_channel(gpu, entry),
            None => status::INVALID_STATE,
        }
    }

    fn runlist_submit(&mut self, gpu: u32, runlist: u32) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.runlist_submit(gpu, runlist),
            None => status::INVALID_STATE,
        }
    }

    fn timeslice_fields(&mut self, gpu: u32, microseconds: u64) -> Result<(u8, u8), NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.timeslice_fields(gpu, microseconds),
            None => Err(status::INVALID_STATE),
        }
    }

    fn set_timeslice(
        &mut self,
        gpu: u32,
        runlist: Option<u32>,
        group: u32,
        microseconds: u64,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.set_timeslice(gpu, runlist, group, microseconds),
            None => status::INVALID_STATE,
        }
    }

    fn preempt_group(
        &mut self,
        gpu: u32,
        group: u32,
        wait: bool,
        timeout_us: Option<u32>,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.preempt_group(gpu, group, wait, timeout_us),
            None => status::INVALID_STATE,
        }
    }

    fn video_notify_begin(&mut self, gpu: u32, address: u64, size: u64) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.video_notify_begin(gpu, address, size),
            None => status::INVALID_STATE,
        }
    }

    fn video_notify_write(
        &mut self,
        gpu: u32,
        address: u64,
        offset: u64,
        bytes: &[u8],
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.video_notify_write(gpu, address, offset, bytes),
            None => status::INVALID_STATE,
        }
    }

    fn video_notify_end(&mut self, gpu: u32, address: u64) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.video_notify_end(gpu, address);
        }
    }

    fn video_object_alloc(
        &mut self,
        gpu: u32,
        channel: u32,
        runlist: u32,
        instance: Instance,
        class: u32,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.video_object_alloc(gpu, channel, runlist, instance, class),
            None => status::OK,
        }
    }
    fn gr_object_alloc(&mut self, gpu: u32, object: &GrObject) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.gr_object_alloc(gpu, object),
            None => status::INVALID_STATE,
        }
    }

    fn gr_object_free(&mut self, gpu: u32, object: &GrObject) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.gr_object_free(gpu, object);
        }
    }

    fn gr_context_buffers(
        &mut self,
        gpu: u32,
        group: u32,
        buffers: &mut [ContextBuffer; CONTEXT_BUFFERS],
    ) -> Result<usize, NvStatus> {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.gr_context_buffers(gpu, group, buffers),
            None => Err(status::INVALID_STATE),
        }
    }

    fn forget_global_ctx_root(&mut self, gpu: u32, root: u64) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.forget_mapped_global_root(root);
        }
    }

    fn destroy_uvm_vas(&mut self, gpu: u32, root: u64) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.uvm_destroy_vas(root);
        }
    }

    fn promote_ctx(
        &mut self,
        gpu: u32,
        group: u32,
        channel: u32,
        instance: Instance,
        entries: &[PromoteEntry],
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.promote_ctx(gpu, group, channel, instance, entries),
            None => status::INVALID_STATE,
        }
    }

    fn evict_ctx(&mut self, gpu: u32, group: u32, channel: u32, instance: Instance) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.evict_ctx(gpu, group, channel, instance),
            None => status::INVALID_STATE,
        }
    }

    fn scrub_video_memory(
        &mut self,
        gpu: u32,
        offset: u64,
        bytes: u64,
        runlists: &dyn RunlistOwner,
    ) -> NvStatus {
        #[cfg(not(nv_rs_edu_guest))]
        match crate::gsp_route::zero_video(gpu, offset, bytes) {
            Some(true) => return status::OK,
            Some(false) => return NvStatus(0x65), // NV_ERR_TIMEOUT
            None => {}
        }
        match self.by_gpu_mut(gpu) {
            Some(e) => e.scrub_video_memory(gpu, offset, bytes, runlists),
            None => status::OK,
        }
    }

    fn p2p_mailbox_setup(
        &mut self,
        gpu_a: u32,
        bar0_a: u64,
        bar1_a: u64,
        gpu_b: u32,
        bar0_b: u64,
        bar1_b: u64,
    ) -> Option<(u8, u8)> {
        self.setup_p2p_mailbox(gpu_a, bar0_a, bar1_a, gpu_b, bar0_b, bar1_b)
    }

    fn p2p_mailbox_teardown(&mut self, gpu_a: u32, gpu_b: u32) {
        self.teardown_p2p_mailbox(gpu_a, gpu_b);
    }

    fn default_page_dir(&mut self, gpu: u32) -> Option<u64> {
        self.by_gpu_mut(gpu).and_then(|e| e.default_page_dir(gpu))
    }

    fn map_default_sysmem(
        &mut self,
        gpu: u32,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_default_sysmem(gpu, va, os_token, start_page, page_count),
            None => status::OK,
        }
    }

    fn map_default_vram(
        &mut self,
        gpu: u32,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_default_vram(gpu, va, vram_phys, size, pte_kind),
            None => status::OK,
        }
    }

    fn unmap_default_vram(&mut self, gpu: u32, va: u64, size: u64) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.unmap_default_vram(gpu, va, size);
        }
    }

    fn unmap_default_vram_checked(
        &mut self,
        gpu: u32,
        va: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        if size == 0 {
            return status::OK;
        }
        if let Some(e) = self.by_gpu_mut(gpu) {
            return e.unmap_default_vram_checked(gpu, va, size, restore_sparse);
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::gsp_route::take_pre_unmapped_dma(gpu, 0, 0, va, size) {
                return status::OK;
            }
            if let Some(st) =
                crate::gsp_route::ga10x_unmap_default_root(gpu, va, size, restore_sparse)
            {
                return st;
            }
        }
        // Fail closed when no live engine slot retired these PTEs.
        status::NOT_SUPPORTED
    }

    fn defers_dma_map_commit(&self, gpu: u32) -> bool {
        if self.by_gpu(gpu).is_some() {
            return false;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            crate::gsp_route::ga10x_gpu(gpu)
        }
        #[cfg(nv_rs_edu_guest)]
        {
            false
        }
    }

    fn unmap_space(&mut self, gpu: u32, pdb_phys: u64, va: u64, size: u64) -> NvStatus {
        self.unmap_space_checked(gpu, pdb_phys, 0, va, size, false)
    }

    fn unmap_space_checked(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        space_id: u64,
        va: u64,
        size: u64,
        restore_sparse: bool,
    ) -> NvStatus {
        if size == 0 {
            return status::OK;
        }
        if let Some(e) = self.by_gpu_mut(gpu) {
            return e.unmap_space(gpu, pdb_phys, va, size);
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            if crate::gsp_route::take_pre_unmapped_dma(gpu, pdb_phys, space_id, va, size) {
                return status::OK;
            }
            if let Some(st) = crate::gsp_route::ga10x_unmap_root(
                gpu,
                pdb_phys,
                space_id,
                va,
                size,
                restore_sparse,
            ) {
                return st;
            }
        }
        status::NOT_SUPPORTED
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_sysmem_with_flags(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        va: u64,
        os_token: u64,
        start_page: u64,
        page_count: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_space_sysmem_with_flags(
                gpu,
                pdb_phys,
                va,
                os_token,
                start_page,
                page_count,
                pte_kind,
                read_only,
                volatile,
                restore_sparse,
            ),
            None => {
                #[cfg(not(nv_rs_edu_guest))]
                let gsp_pdb_ok =
                    pdb_phys == 0 || crate::gsp_route::ga10x_has_vas_root(gpu, pdb_phys);
                #[cfg(nv_rs_edu_guest)]
                let gsp_pdb_ok = pdb_phys == 0;
                if !gsp_pdb_ok || !matches!(pte_kind, 0 | 0x06) {
                    return status::NOT_SUPPORTED;
                }
                status::OK
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn map_space_vram_with_flags(
        &mut self,
        gpu: u32,
        pdb_phys: u64,
        va: u64,
        vram_phys: u64,
        size: u64,
        pte_kind: u8,
        read_only: bool,
        volatile: bool,
        restore_sparse: bool,
    ) -> NvStatus {
        match self.by_gpu_mut(gpu) {
            Some(e) => e.map_space_vram_with_flags(
                gpu,
                pdb_phys,
                va,
                vram_phys,
                size,
                pte_kind,
                read_only,
                volatile,
                restore_sparse,
            ),
            None => {
                #[cfg(not(nv_rs_edu_guest))]
                let gsp_pdb_ok =
                    pdb_phys == 0 || crate::gsp_route::ga10x_has_vas_root(gpu, pdb_phys);
                #[cfg(nv_rs_edu_guest)]
                let gsp_pdb_ok = pdb_phys == 0;
                if !gsp_pdb_ok {
                    return status::NOT_SUPPORTED;
                }
                status::OK
            }
        }
    }

    fn clear_last_map_unconfirmed(&mut self, gpu: u32) {
        if let Some(e) = self.by_gpu_mut(gpu) {
            e.clear_last_map_unconfirmed(gpu);
        }
    }

    fn take_last_map_unconfirmed(&mut self, gpu: u32) -> bool {
        self.by_gpu_mut(gpu)
            .is_some_and(|e| e.take_last_map_unconfirmed(gpu))
    }

    fn take_last_map_touched_ptes(&mut self, gpu: u32) -> bool {
        self.by_gpu_mut(gpu)
            .is_some_and(|e| e.take_last_map_touched_ptes(gpu))
    }

    fn last_map_unconfirmed(&self) -> bool {
        self.engines
            .iter()
            .any(|e| e.active && e.last_map_unconfirmed())
    }

    fn address_space_active(&self, gpu: u32) -> bool {
        if self.by_gpu(gpu).is_some() {
            return true;
        }
        #[cfg(not(nv_rs_edu_guest))]
        if crate::gsp_route::ga10x_gpu(gpu) {
            return true;
        }
        false
    }

    fn space_active(&self, gpu: u32, pdb_phys: u64, space_id: u64) -> bool {
        if self.by_gpu(gpu).is_some() {
            return true;
        }
        #[cfg(not(nv_rs_edu_guest))]
        {
            return crate::gsp_route::ga10x_space_active(gpu, pdb_phys, space_id);
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (pdb_phys, space_id);
            false
        }
    }
}

/// Encodes a GV100 MMU v2 4 KiB coherent sysmem PTE (`NV_MMU_VER2_PTE_*`) with `read_only`
/// (bit 6) and `volatile` (bit 3) attributes.
pub(crate) const fn default_space_sysmem_pte(phys: u64, read_only: bool, volatile: bool) -> u64 {
    nv_rs_core::mmu::v2_map::encode_v2_pte(phys, 2, 0, read_only, volatile)
}

/// Encodes a GV100 MMU v2 4 KiB VRAM PTE (`NV_MMU_VER2_PTE_*`) with `pte_kind` (bits 63:56),
/// `read_only` (bit 6), and `volatile` (bit 3) attributes.
pub(crate) const fn default_space_vram_pte(
    phys: u64,
    pte_kind: u8,
    read_only: bool,
    volatile: bool,
) -> u64 {
    nv_rs_core::mmu::v2_map::encode_v2_pte(phys, 0, pte_kind, read_only, volatile)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    #[test]
    fn preempt_wait_honors_manual_timeout_budget_and_default() {
        let mut sleeps = 0u32;
        let st_5ms = preempt_wait_loop(Some(5_000), || 1 << 20, || sleeps += 1);
        assert_eq!(st_5ms, NvStatus(0x65));
        assert_eq!(sleeps, 5_000);

        let mut zero_sleeps = 0u32;
        let st_0 = preempt_wait_loop(Some(0), || 1 << 20, || zero_sleeps += 1);
        assert_eq!(st_0, NvStatus(0x65));
        assert_eq!(zero_sleeps, 0);

        let ok_sleeps = Cell::new(0u32);
        let st_ok = preempt_wait_loop(
            Some(5_000),
            || if ok_sleeps.get() >= 3 { 0 } else { 1 << 20 },
            || ok_sleeps.set(ok_sleeps.get() + 1),
        );
        assert_eq!(st_ok, status::OK);
        assert_eq!(ok_sleeps.get(), 3);

        let mut def_sleeps = 0u32;
        let st_def = preempt_wait_loop(None, || 1 << 20, || def_sleeps += 1);
        assert_eq!(st_def, NvStatus(0x65));
        assert_eq!(def_sleeps, 50_000);
    }

    #[test]
    fn runlist_wait_loop_clears_or_times_out() {
        let sleeps = Cell::new(0u32);
        assert!(runlist_wait_loop(
            || if sleeps.get() >= 2 { 0 } else { 1 << 20 },
            || sleeps.set(sleeps.get() + 1),
        ));
        assert_eq!(sleeps.get(), 2);

        let mut timeout_sleeps = 0u32;
        assert!(!runlist_wait_loop(|| 1 << 20, || timeout_sleeps += 1));
        assert_eq!(timeout_sleeps, 50_000);
    }

    #[test]
    fn maxwell_v1_gpfifo_pde_range_covers_internal_va_window() {
        // 128 KiB big pages -> 128 MiB/PDE: [0x1_0000_0000 .. 0x1_2000_0000) == PDEs 32..36.
        assert_eq!(maxwell_v1_gpfifo_pde_range(17), Some((32, 36)));
        assert_eq!(0x1_0000_0000u64 >> (17 + 10), 32);
        assert_eq!(0x1_2000_0000u64 >> (17 + 10), 36);
        // 64 KiB big pages -> 64 MiB/PDE: [0x1_0000_0000 .. 0x1_2000_0000) == PDEs 64..72.
        assert_eq!(maxwell_v1_gpfifo_pde_range(16), Some((64, 72)));
        assert_eq!(0x1_0000_0000u64 >> (16 + 10), 64);
        assert_eq!(0x1_2000_0000u64 >> (16 + 10), 72);
        assert_eq!(maxwell_v1_gpfifo_pde_range(12), None);
    }

    #[test]
    fn channel_can_unbind_waits_for_confirmed_runlist_drain() {
        let rl0_ch = ChannelTrack {
            ch: 3,
            runlist: Some(0),
        };
        let rl7_ch = ChannelTrack {
            ch: 9,
            runlist: Some(7),
        };
        let unknown_ch = ChannelTrack {
            ch: 11,
            runlist: None,
        };
        // Runlist 0 drained, runlist 7 still pending:
        let pending = 1u32 << 7;
        assert!(channel_can_unbind(rl0_ch, pending));
        assert!(!channel_can_unbind(rl7_ch, pending));
        assert!(!channel_can_unbind(unknown_ch, pending));
        // All runlists drained:
        assert!(channel_can_unbind(rl0_ch, 0));
        assert!(channel_can_unbind(rl7_ch, 0));
        assert!(channel_can_unbind(unknown_ch, 0));
    }

    #[test]
    fn inactive_engine_without_hw_work_vs_pending_golden_work() {
        let mut clean = LiveEngine::new();
        clean.gpu_id = 7;
        assert!(!clean.has_pending_hw_work());

        let mut golden_stuck = LiveEngine::new();
        golden_stuck.gpu_id = 7;
        golden_stuck.golden_work_pending = true;
        golden_stuck.golden_scratch_inst = 0x7_fc00_0000;
        assert!(golden_stuck.has_pending_hw_work());
    }

    #[test]
    fn gm107_quarantine_records_when_all_engine_slots_are_occupied() {
        let mut pool = LiveEnginePool::new();
        for (i, eng) in pool.engines.iter_mut().enumerate() {
            eng.active = true;
            eng.gpu_id = (i as u32) + 1;
        }
        // A 9th registered GM107 must still retain quarantine even with all 8 engine slots full.
        assert!(pool.record_gm107_quarantine(9, 0x9000, Gm107QuarantineReq::PGRAPH));
        assert!(pool.is_gm107_quarantined(9));
        assert!(pool.has_pending_teardown(9));
        assert!(!pool.is_gpu_confirmed_quiesced(9));
        assert!(!pool.all_engines_quiesced());
        // Null PCI cannot confirm reset, so quarantine stays armed.
        assert_eq!(pool.clear_gm107_quarantine(9, core::ptr::null_mut()), Err(-5));
        assert!(pool.is_gm107_quarantined(9));
        assert_eq!(
            pool.activate_legacy(
                9,
                core::ptr::null_mut(),
                legacy_hal::chip::profile_for_chip(ChipId::Gm107),
                0x18_0000,
                2 << 30,
                false,
                None,
            ),
            Err(-5)
        );
    }

    #[test]
    fn gm107_pfifo_quarantine_requires_pfifo_and_ce_reset_confirmation() {
        let mut pool = LiveEnginePool::new();
        let fifo_ce_mask: u32 = (1 << 8) | (1 << 6) | (1 << 21);
        assert!(pool.record_gm107_quarantine(
            17,
            0x1700,
            Gm107QuarantineReq::pfifo_ce(fifo_ce_mask),
        ));
        assert_eq!(
            pool.gm107_quarantine_req(17),
            Gm107QuarantineReq::pfifo_ce(fifo_ce_mask)
        );

        // PGRAPH bit 12 is already clear, but PFIFO+CE bits refuse to clear: must stay quarantined.
        let mut writes: [u32; 4] = [0; 4];
        let mut write_n = 0usize;
        let stuck_pmc = fifo_ce_mask | (1 << 16);
        let res = pool.clear_gm107_quarantine_with_io(
            17,
            0x1700,
            |reg| (reg == 0x200).then_some(stuck_pmc),
            |reg, val| {
                if reg == 0x200 && write_n < writes.len() {
                    writes[write_n] = val;
                    write_n += 1;
                }
                true
            },
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert!(pool.is_gm107_quarantined(17));
        assert_eq!(write_n, 1);
        assert_eq!(writes[0], 1 << 16);

        // Clearing PFIFO (bit 8) while an affected CE bit (bit 21) remains set must still reject.
        let pmc = core::cell::Cell::new(fifo_ce_mask | (1 << 16));
        let res = pool.clear_gm107_quarantine_with_io(
            17,
            0x1700,
            |reg| (reg == 0x200).then_some(pmc.get()),
            |reg, val| {
                if reg == 0x200 {
                    // Simulate CE bit 21 stuck high despite write.
                    pmc.set(val | (1 << 21));
                }
                true
            },
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert!(pool.is_gm107_quarantined(17));

        // PRI error sentinel on initial read must reject even though PGRAPH bit 12 is 0.
        let res = pool.clear_gm107_quarantine_with_io(
            17,
            0x1700,
            |reg| (reg == 0x200).then_some(0xbadf_5040),
            |_, _| true,
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert!(pool.is_gm107_quarantined(17));

        // PRI error sentinel on the post-write readback must keep quarantine armed even though
        // 0xbad0_0000 has all required PFIFO/CE bits clear.
        let pmc = core::cell::Cell::new(fifo_ce_mask | (1 << 16));
        let reads = core::cell::Cell::new(0u32);
        let res = pool.clear_gm107_quarantine_with_io(
            17,
            0x1700,
            |reg| {
                if reg != 0x200 {
                    return None;
                }
                reads.set(reads.get() + 1);
                Some(if reads.get() == 1 {
                    pmc.get()
                } else {
                    0xbad0_0000
                })
            },
            |reg, val| {
                if reg == 0x200 {
                    pmc.set(val);
                }
                true
            },
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert!(pool.is_gm107_quarantined(17));

        // Valid write + readback confirming PFIFO and all affected CEs are in reset clears quarantine.
        let pmc = core::cell::Cell::new(fifo_ce_mask | (1 << 16));
        let mut halted_gr = false;
        let res = pool.clear_gm107_quarantine_with_io(
            17,
            0x1700,
            |reg| (reg == 0x200).then_some(pmc.get()),
            |reg, val| {
                if reg == 0x40_9614 {
                    halted_gr = true;
                } else if reg == 0x200 {
                    pmc.set(val);
                }
                true
            },
            |_| {},
        );
        assert_eq!(res, Ok(()));
        assert!(!halted_gr, "PFIFO-only quarantine need not touch GR ctxsw");
        assert_eq!(pmc.get() & fifo_ce_mask, 0);
        assert!(!pool.is_gm107_quarantined(17));
    }

    #[test]
    fn gm107_gr_and_pfifo_quarantines_merge_and_require_both_confirmations() {
        let mut pool = LiveEnginePool::new();
        let fifo_ce_mask: u32 = (1 << 8) | (1 << 6);
        assert!(pool.record_gm107_quarantine(21, 0x2100, Gm107QuarantineReq::PGRAPH));
        assert!(pool.record_gm107_quarantine(
            21,
            0x2100,
            Gm107QuarantineReq::pfifo_ce(fifo_ce_mask),
        ));
        let req = pool.gm107_quarantine_req(21);
        assert!(req.need_pgraph_reset);
        assert_eq!(req.need_pfifo_ce_mask, fifo_ce_mask);

        // Failing the 0x40_9614 = 0x70 FECS/GPCCS halt write must keep quarantine armed even if
        // NV_PMC_ENABLE write + readback would otherwise succeed.
        let pmc = core::cell::Cell::new((1 << 12) | fifo_ce_mask | (1 << 16));
        let res = pool.clear_gm107_quarantine_with_io(
            21,
            0x2100,
            |reg| match reg {
                0x200 => Some(pmc.get()),
                0x40_9100 | 0x41_a100 => Some(0x50),
                _ => None,
            },
            |reg, val| {
                if reg == 0x40_9614 {
                    return false;
                }
                if reg == 0x200 {
                    pmc.set(val);
                }
                true
            },
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert!(pool.is_gm107_quarantined(21));

        // Succeeding on 0x40_9614 = 0x70 while GPCCS CPUCTL never reports HALTED (bit 4) must
        // keep quarantine armed and not touch NV_PMC_ENABLE.
        let pmc = core::cell::Cell::new((1 << 12) | fifo_ce_mask | (1 << 16));
        let pmc_written = core::cell::Cell::new(false);
        let res = pool.clear_gm107_quarantine_with_io(
            21,
            0x2100,
            |reg| match reg {
                0x200 => Some(pmc.get()),
                0x40_9100 => Some(0x50),
                0x41_a100 => Some(0x00),
                _ => None,
            },
            |reg, val| {
                if reg == 0x200 {
                    pmc_written.set(true);
                    pmc.set(val);
                }
                true
            },
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert!(!pmc_written.get());
        assert!(pool.is_gm107_quarantined(21));

        // PRI error sentinel on FECS CPUCTL poll must keep quarantine armed.
        let res = pool.clear_gm107_quarantine_with_io(
            21,
            0x2100,
            |reg| match reg {
                0x200 => Some((1 << 12) | fifo_ce_mask | (1 << 16)),
                0x40_9100 => Some(0xbadf_5040),
                0x41_a100 => Some(0x50),
                _ => None,
            },
            |_, _| true,
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert!(pool.is_gm107_quarantined(21));

        // Clearing only PGRAPH (bit 12) after confirmed Falcon halt while PFIFO/CE stays set must
        // keep quarantine armed.
        let pmc = core::cell::Cell::new((1 << 12) | fifo_ce_mask | (1 << 16));
        let gr_halted = core::cell::Cell::new(false);
        let res = pool.clear_gm107_quarantine_with_io(
            21,
            0x2100,
            |reg| match reg {
                0x200 => Some(pmc.get()),
                0x40_9100 | 0x41_a100 => Some(if gr_halted.get() { 0x50 } else { 0 }),
                _ => None,
            },
            |reg, val| {
                if reg == 0x40_9614 && val == 0x70 {
                    gr_halted.set(true);
                } else if reg == 0x200 {
                    pmc.set(val | (1 << 8));
                }
                true
            },
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert!(pool.is_gm107_quarantined(21));

        // Confirming FECS/GPCCS halt (0x409614 = 0x70 + CPUCTL.HALTED) + PGRAPH bit 12 + PFIFO + CE
        // clears both requirements.
        let pmc = core::cell::Cell::new((1 << 12) | fifo_ce_mask | (1 << 16));
        let gr_halt_val = core::cell::Cell::new(0u32);
        let polls = core::cell::Cell::new(0u32);
        let res = pool.clear_gm107_quarantine_with_io(
            21,
            0x2100,
            |reg| match reg {
                0x200 => Some(pmc.get()),
                0x40_9100 => {
                    polls.set(polls.get() + 1);
                    Some(if gr_halt_val.get() == 0x70 && polls.get() >= 2 {
                        0x50
                    } else {
                        0
                    })
                }
                0x41_a100 => Some(if gr_halt_val.get() == 0x70 && polls.get() >= 2 {
                    0x10
                } else {
                    0
                }),
                _ => None,
            },
            |reg, val| {
                if reg == 0x40_9614 {
                    gr_halt_val.set(val);
                } else if reg == 0x200 {
                    pmc.set(val);
                }
                true
            },
            |_| {},
        );
        assert_eq!(res, Ok(()));
        assert_eq!(gr_halt_val.get(), 0x70);
        assert_eq!(pmc.get() & ((1 << 12) | fifo_ce_mask), 0);
        assert!(!pool.is_gm107_quarantined(21));
    }

    #[test]
    fn delayed_disconnect_completion_does_not_clear_replacement_gpu_quarantine() {
        let mut pool = LiveEnginePool::new();
        let old_pci: usize = 0xaaaa_0001;
        let new_pci: usize = 0xbbbb_0002;
        assert!(pool.record_gm107_quarantine(17, old_pci, Gm107QuarantineReq::PGRAPH));
        // Replacement GPU binds at the same PCI address (same numeric gpu_id=17), fails its boot,
        // and records quarantine under `new_pci` before the old binding's disconnect worker runs.
        assert!(pool.record_gm107_quarantine(17, new_pci, Gm107QuarantineReq::PGRAPH));

        // Delayed disconnect completion for `(gpu_id=17, old_pci)` clears only `old_pci`'s entry
        // and MUST leave `new_pci`'s quarantine armed and unquiesced.
        assert!(!pool.mark_pci_quiesced(17, true, old_pci));
        assert!(pool.is_gm107_quarantined(17));
        assert!(pool.gm107_quarantine_req_for_pci(17, old_pci).is_empty());
        assert!(pool.gm107_quarantine_req_for_pci(17, new_pci).need_pgraph_reset);
        assert!(!pool.is_gpu_confirmed_quiesced(17));
        assert!(!pool.all_engines_quiesced());

        // Disconnect completion for `(gpu_id=17, new_pci)` clears `new_pci`'s entry and confirms
        // quiescence cleanly.
        assert!(pool.mark_pci_quiesced(17, true, new_pci));
        assert!(!pool.is_gm107_quarantined(17));
        assert!(pool.is_gpu_confirmed_quiesced(17));
        assert!(pool.all_engines_quiesced());
    }

    #[test]
    fn pending_quiesce_record_blocks_reactivation_until_recorded() {
        let mut pool = LiveEnginePool::new();
        pool.engines[0].active = false;
        pool.engines[0].gpu_id = 42;
        pool.engines[0].owner_pci_token = 0x4200;
        pool.engines[0].teardown_incomplete = false;
        pool.engines[0].quiesce_record_pending = true;

        assert!(pool.has_incomplete_teardown(42));
        assert!(pool.has_quiesce_record_pending_for_pci(42, 0x4200));
        assert!(!pool.has_quiesce_record_pending_for_pci(42, 0x9999));
        assert!(!pool.is_gpu_confirmed_quiesced(42));
        assert_eq!(
            pool.activate_legacy(
                42,
                core::ptr::null_mut(),
                legacy_hal::chip::profile_for_chip(ChipId::Gm107),
                0x18_0000,
                2 << 30,
                false,
                None,
            ),
            Err(-5)
        );
    }

    #[test]
    fn live_teardown_retry_is_scoped_to_owning_pci_binding() {
        let mut pool = LiveEnginePool::new();
        let old_pci = 0x1111_0001usize as *mut c_void;
        let new_pci = 0x2222_0002usize as *mut c_void;
        pool.engines[0].active = false;
        pool.engines[0].gpu_id = 17;
        pool.engines[0].owner_pci_token = old_pci as usize;
        pool.engines[0].teardown_incomplete = true;
        pool.engines[0].used_runlists = 1 << 0;

        // Replacement binding at the same gpu_id must NOT touch or clear old_pci's incomplete
        // teardown slot, and must return false in live mode while old_pci's teardown remains.
        assert!(!pool.has_non_gm107_pending_teardown_for_pci(17, new_pci as usize));
        assert!(pool.has_non_gm107_pending_teardown_for_pci(17, old_pci as usize));
        assert!(!pool.retry_incomplete_teardown(17, new_pci));
        assert!(pool.engines[0].teardown_incomplete);
        assert_eq!(pool.engines[0].owner_pci_token, old_pci as usize);
        assert_eq!(pool.engines[0].used_runlists, 1 << 0);

        // Removed-mode retry for new_pci also sees no slot of its own and leaves old_pci intact.
        assert!(pool.retry_incomplete_teardown_removed(17, new_pci));
        assert!(pool.engines[0].teardown_incomplete);
        assert_eq!(pool.engines[0].owner_pci_token, old_pci as usize);

        // Same-binding retry selects old_pci's slot (with no pending hw work left, clears cleanly).
        pool.engines[0].used_runlists = 0;
        assert!(pool.retry_incomplete_teardown(17, old_pci));
        assert!(!pool.engines[0].teardown_incomplete);
        assert_eq!(pool.engines[0].gpu_id, 0);
        assert_eq!(pool.engines[0].owner_pci_token, 0);
        assert!(pool.is_gpu_confirmed_quiesced(17));
    }

    #[test]
    fn fault_poll_stays_running_while_another_gpu_has_active_fault_ring() {
        let mut pool = LiveEnginePool::new();
        // GPU 1 (e.g. GV100) has an active replayable fault buffer.
        pool.engines[0].active = true;
        pool.engines[0].gpu_id = 1;
        pool.engines[0].fault_ring.enabled = true;
        // GPU 2 (e.g. detached GM107) has no fault ring.
        pool.engines[1].active = false;
        pool.engines[1].gpu_id = 2;
        pool.engines[1].owner_pci_token = 0x2000;
        pool.engines[1].teardown_incomplete = true;

        assert!(pool.any_fault_buffer_enabled());
        assert!(!pool.should_stop_fault_poll(false));
        assert!(!pool.should_stop_fault_poll(true));

        // Detached retry on GPU 2 must leave GPU 1's active fault ring untouched.
        assert!(pool.retry_incomplete_teardown_removed(2, 0x2000usize as *mut c_void));
        assert!(pool.any_fault_buffer_enabled());
        assert!(!pool.should_stop_fault_poll(false));

        // Disabling GPU 1's fault ring finally allows stopping the shared poll worker.
        pool.engines[0].fault_ring.enabled = false;
        pool.engines[0].active = false;
        assert!(!pool.any_fault_buffer_enabled());
        assert!(!pool.should_stop_fault_poll(false));
        assert!(pool.should_stop_fault_poll(true));
    }

    #[test]
    fn startup_quarantine_clear_scopes_to_owning_pci_binding() {
        let mut pool = LiveEnginePool::new();
        let old_pci: usize = 0xaaaa_0001;
        let new_pci: usize = 0xbbbb_0002;
        assert!(pool.record_gm107_quarantine(17, old_pci, Gm107QuarantineReq::PGRAPH));
        assert!(pool.record_gm107_quarantine(
            17,
            new_pci,
            Gm107QuarantineReq::pfifo_ce(1 << 8),
        ));

        // Replacement binding's startup reset confirmation clears ONLY new_pci's quarantine and
        // leaves old_pci's PGRAPH quarantine armed (returning Err(-5) until old_pci clears).
        let pmc_new = core::cell::Cell::new((1 << 8) | (1 << 16));
        let res = pool.clear_gm107_quarantine_with_io(
            17,
            new_pci,
            |reg| (reg == 0x200).then_some(pmc_new.get()),
            |reg, val| {
                if reg == 0x200 {
                    pmc_new.set(val);
                }
                true
            },
            |_| {},
        );
        assert_eq!(res, Err(-5));
        assert!(pool.gm107_quarantine_req_for_pci(17, new_pci).is_empty());
        assert!(pool.gm107_quarantine_req_for_pci(17, old_pci).need_pgraph_reset);
        assert!(pool.is_gm107_quarantined(17));

        // Original binding's reset confirmation clears old_pci's quarantine and succeeds.
        let pmc_old = core::cell::Cell::new((1 << 12) | (1 << 16));
        let res = pool.clear_gm107_quarantine_with_io(
            17,
            old_pci,
            |reg| match reg {
                0x200 => Some(pmc_old.get()),
                0x40_9100 | 0x41_a100 => Some(0x50),
                _ => None,
            },
            |reg, val| {
                if reg == 0x200 {
                    pmc_old.set(val);
                }
                true
            },
            |_| {},
        );
        assert_eq!(res, Ok(()));
        assert!(!pool.is_gm107_quarantined(17));
    }

    #[test]
    fn quiesce_record_pending_preserves_pci_token_until_mark_pci_quiesced() {
        let mut pool = LiveEnginePool::new();
        let pci_token: usize = 0xfeed_0042;
        let wrong_token: usize = 0xdead_0099;
        pool.engines[0].active = false;
        pool.engines[0].gpu_id = 42;
        pool.engines[0].owner_pci_token = pci_token;
        pool.engines[0].teardown_incomplete = false;
        pool.engines[0].quiesce_record_pending = true;

        // Mismatched PCI token must NOT clear the pending slot or mark gpu_id quiesced.
        assert!(!pool.mark_pci_quiesced(42, false, wrong_token));
        assert!(pool.engines[0].quiesce_record_pending);
        assert_eq!(pool.engines[0].owner_pci_token, pci_token);
        assert!(!pool.is_gpu_confirmed_quiesced(42));
        assert!(!pool.all_engines_quiesced());

        // Matching owning PCI token records quiescence and releases the slot + token cleanly.
        assert!(pool.mark_pci_quiesced(42, false, pci_token));
        assert!(!pool.engines[0].quiesce_record_pending);
        assert_eq!(pool.engines[0].gpu_id, 0);
        assert_eq!(pool.engines[0].owner_pci_token, 0);
        assert!(pool.is_gpu_confirmed_quiesced(42));
        assert!(pool.all_engines_quiesced());
    }

    #[test]
    fn live_engine_unmap_default_vram_checked_and_sysmem_flags_contracts() {
        let mut eng = LiveEngine::new();
        // Inactive LiveEngine fails closed on nonzero unmap and accepts zero-size unmap.
        assert_eq!(eng.unmap_default_vram_checked(1, 0x1_0000, 0, false), status::OK);
        assert_eq!(
            eng.unmap_default_vram_checked(1, 0x1_0000, 0x1000, false),
            status::INVALID_STATE
        );
        // LiveEngine accepts valid read_only / volatile combinations on default space (reaching
        // `ensure_rm_default_pdb` -> NO_MEMORY when inactive), while still rejecting nonzero
        // sysmem pte_kind or nonzero explicit PDBs with NOT_SUPPORTED.
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0, 0x1_0000, 1, 0, 1, 0x06, false, true, false),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0, 0x1_0000, 1, 0, 1, 0x00, true, true, false),
            status::NO_MEMORY
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0, 0x1_0000, 1, 0, 1, 0x00, false, false, true),
            status::NO_MEMORY
        );
        assert_eq!(
            eng.map_space_sysmem_with_flags(1, 0x2000, 0x1_0000, 1, 0, 1, 0x00, false, true, false),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            eng.map_space_vram_with_flags(
                1, 0, 0x1_0000, 0x2_0000, 0x1000, 0xfe, true, true, true
            ),
            status::NO_MEMORY
        );
        assert_eq!(
            eng.map_space_vram_with_flags(
                1, 0x2000, 0x1_0000, 0x2_0000, 0x1000, 0xfe, false, false, false
            ),
            status::NOT_SUPPORTED
        );

        // `last_map_unconfirmed` and `last_map_touched_ptes` lifecycle on LiveEngine.
        assert!(!eng.last_map_unconfirmed());
        assert!(!eng.take_last_map_touched_ptes(1));
        eng.last_map_unconfirmed = true;
        eng.last_map_touched_ptes = true;
        assert!(eng.last_map_unconfirmed());
        assert!(eng.take_last_map_unconfirmed(1));
        assert!(!eng.last_map_unconfirmed());
        assert!(eng.take_last_map_touched_ptes(1));
        assert!(!eng.take_last_map_touched_ptes(1));
        eng.last_map_unconfirmed = true;
        eng.last_map_touched_ptes = true;
        eng.clear_last_map_unconfirmed(1);
        assert!(!eng.last_map_unconfirmed());
        assert!(!eng.take_last_map_touched_ptes(1));

        // Verify MMU v2 PTE encoding bits for default-space sysmem & VRAM (`read_only` bit 6,
        // `volatile` bit 3, `APERTURE` bits 2:1, `VALID` bit 0, `KIND` bits 63:56).
        let phys = 0x0012_3450_0000u64;
        let addr_bits = (phys >> 12) << 8;
        assert_eq!(default_space_sysmem_pte(phys, false, false), addr_bits | 0x05);
        assert_eq!(default_space_sysmem_pte(phys, false, true), addr_bits | 0x0d);
        assert_eq!(default_space_sysmem_pte(phys, true, false), addr_bits | 0x45);
        assert_eq!(default_space_sysmem_pte(phys, true, true), addr_bits | 0x4d);
        let kind_bits = 0xfeu64 << 56;
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, false, false),
            kind_bits | addr_bits | 0x01
        );
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, false, true),
            kind_bits | addr_bits | 0x09
        );
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, true, false),
            kind_bits | addr_bits | 0x41
        );
        assert_eq!(
            default_space_vram_pte(phys, 0xfe, true, true),
            kind_bits | addr_bits | 0x49
        );

        // LiveEnginePool allows GA10x default-root generic sysmem (0x06) and VRAM flags when
        // GSP-routed (no LiveEngine entry), while rejecting unrepresentable kinds and unknown
        // nonzero PDBs, returning OK on default-root unmap when no GPU or GSP session exists,
        // and failing closed with NOT_SUPPORTED when retirement on an explicit PDB cannot be
        // confirmed.
        let mut pool = LiveEnginePool::new();
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                1,
                0,
                1,
                0x06,
                false,
                true,
                false
            ),
            status::OK
        );
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                1,
                0,
                1,
                0x06,
                true,
                false,
                true
            ),
            status::OK
        );
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                1,
                0,
                1,
                0x08,
                false,
                true,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            pool.map_space_sysmem_with_flags(
                0x1060,
                0x2000_0000,
                0x1_2000_0000,
                1,
                0,
                1,
                0x06,
                false,
                true,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            pool.map_space_vram_with_flags(
                0x1060,
                0,
                0x1_2000_0000,
                0x4000_0000,
                0x1000,
                0x06,
                true,
                true,
                true
            ),
            status::OK
        );
        assert_eq!(
            pool.map_space_vram_with_flags(
                0x1060,
                0x2000_0000,
                0x1_2000_0000,
                0x4000_0000,
                0x1000,
                0x06,
                false,
                false,
                false
            ),
            status::NOT_SUPPORTED
        );
        assert_eq!(
            pool.unmap_default_vram_checked(0x1060, 0x1_2000_0000, 0, false),
            status::OK
        );
        #[cfg(not(nv_rs_edu_guest))]
        assert_eq!(
            pool.unmap_default_vram_checked(0x1060, 0x1_2000_0000, 0x1000, false),
            status::OK
        );
        #[cfg(nv_rs_edu_guest)]
        assert_eq!(
            pool.unmap_default_vram_checked(0x1060, 0x1_2000_0000, 0x1000, false),
            status::NOT_SUPPORTED
        );
        // An explicit non-zero PDB with no live engine or active GSP VAS cannot confirm
        // retirement and must fail closed with NOT_SUPPORTED.
        assert_eq!(
            pool.unmap_space_checked(0x1060, 0x2000_0000, 1, 0x1_2000_0000, 0x1000, false),
            status::NOT_SUPPORTED
        );
    }
}
