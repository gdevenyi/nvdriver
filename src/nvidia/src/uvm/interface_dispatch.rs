//! RM-side `nvUvmInterface*` dispatch state machine for stock `nvidia-uvm.ko` (580.178.04).
//!
//! Implements the exact lifecycle, ref-counting, error codes, and C-ABI struct filling of
//! `/usr/src/nvidia-srv-580.178.04/nvidia/nv_uvm_interface.c` across all supported NVIDIA
//! architectures (Maxwell through Blackwell) without heap allocation.

use super::device::{ARCH_VOLTA, ARCH_VOLTA2};
use super::va_space::GpuProperties;
use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::gv11b_gr::{GV11B_GPC_COUNT, GV11B_TPC_PER_GPC};
use crate::gpu::multi_gpu::PeerLink;
use crate::rmapi::slab::{DefaultAlloc, DynVec, RmAlloc};
use crate::uvm::interface_abi::{
    arch_uvm_classes_for_chip, ce_cap_bits, UvmGpuAccessCntrConfig, UvmGpuAccessCntrInfo,
    UvmGpuAddressSpaceInfo, UvmGpuAllocInfo, UvmGpuCaps, UvmGpuChannelAllocParams,
    UvmGpuClientInfo, UvmGpuConfComputeCaps, UvmGpuCopyEngineCaps, UvmGpuCopyEnginesCaps,
    UvmGpuEccInfo, UvmGpuFbInfo, UvmGpuInfo, UvmGpuNvlinkInfo, UvmGpuP2PCapsParams,
    UvmGpuPagingChannelAllocParams, UvmGpuTsgAllocParams, UvmLinkType, UvmPlatformInfo,
    UVM_GPU_NAME_LENGTH,
};
use core::ptr;
use nv_rs_abi::NvStatus;

pub const NV_ERR_IN_USE: NvStatus = NvStatus(0x17);
pub const NV_ERR_GPU_UUID_NOT_FOUND: NvStatus = NvStatus(0x12);
pub const NV_ERR_INVALID_OBJECT_HANDLE: NvStatus = NvStatus(0x33);
pub const NV_ERR_INSUFFICIENT_RESOURCES: NvStatus = NvStatus(0x1a);
pub const NV_ERR_NOT_SUPPORTED: NvStatus = NvStatus(0x56);

pub const MAX_UVM_GPUS: usize = 16;
pub const MAX_UVM_SESSIONS: usize = 32;
pub const MAX_UVM_DEVICES: usize = 64;
pub const MAX_UVM_ADDRESS_SPACES: usize = 64;
pub const MAX_UVM_P2P_OBJECTS: usize = 64;
pub const MAX_UVM_TSGS: usize = 128;
pub const MAX_UVM_CHANNELS: usize = 256;
pub const MAX_UVM_PAGING_CHANNELS: usize = 32;
pub const MAX_UVM_ALLOCS: usize = 1024;
pub const MAX_UVM_QUARANTINED_ALLOCS: usize = 1024;
pub const MAX_UVM_QUARANTINED_PDBS: usize = 32;
const MAX_FREE_INTERNAL_VAS: usize = MAX_UVM_ALLOCS + MAX_UVM_QUARANTINED_ALLOCS + MAX_UVM_CHANNELS;
pub const MAX_UVM_ACCESS_CNTRS: usize = 32;
pub const MAX_UVM_ACCESS_BITS_BUFS: usize = 32;
pub const UVM_ACCESS_BITS_WORDS: usize = 64;
pub const UVM_ACCESS_BITS_DUMP_MODE_AGGREGATE: u32 = 0;
pub const UVM_ACCESS_BITS_DUMP_MODE_DIFF: u32 = 1;
pub const UVM_ACCESS_BITS_DUMP_MODE_CURRENT: u32 = 2;
pub const MAX_UVM_DUPED_HANDLES: usize = 2048;
pub const MAX_UVM_RETAINED_CHANNELS: usize = 512;
pub const MAX_UVM_FAULT_INFOS: usize = 32;
pub const MAX_UVM_CSL_CONTEXTS: usize = 32;

/// Probed hardware geometry and metadata for registering a live Maxwell/Pascal GPU in UVM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LegacyUvmGeometry {
    pub pci_subsystem_id: u32,
    pub gpc_count: u32,
    pub max_gpc_count: u32,
    pub tpc_count: u32,
    pub max_tpc_per_gpc_count: u32,
    pub reserved_fb_bytes: u64,
    pub ecc_enabled: bool,
}

/// Static hardware description of a GPU exposed to `nvidia-uvm.ko`.
#[derive(Clone, Copy, Debug)]
pub struct UvmGpuDescriptor {
    pub uuid: [u8; 16],
    pub name: [u8; UVM_GPU_NAME_LENGTH],
    pub family: ArchFamily,
    pub gpu_arch: u32,
    pub gpu_implementation: u32,
    pub gpc_count: u32,
    pub max_gpc_count: u32,
    pub tpc_count: u32,
    pub max_tpc_per_gpc_count: u32,
    pub fb_size_bytes: u64,
    pub reserved_fb_bytes: u64,
    pub ecc_enabled: bool,
    pub nvlink_recovery_enabled: bool,
    pub numa_enabled: bool,
    pub numa_node_id: u32,
    pub pci_dev_cookie: usize,
    pub dma_addressable_start: u64,
    pub dma_addressable_limit: u64,
    pub bar0_vaddr: usize,
    pub fault_ring_cpu: usize,
    pub fault_ring_size: u32,
    pub gpu_id: u32,
    /// Monotonic PCI attachment incarnation (`nv_rs_pci_incarnation`), distinguishing
    /// separate physical attachments that reuse the same BDF or GPU UUID.
    pub incarnation: u64,
    /// `true` when populated from a live kernel GPU probe (distinguishing a live legacy GPU
    /// numbered `0` with `bar0_vaddr == 0` from an unprobed synthetic descriptor).
    pub live_probe: bool,
}

static ECC_ERROR_ZERO: u8 = 0;

const fn copy_gpu_name(src: &[u8]) -> [u8; UVM_GPU_NAME_LENGTH] {
    let mut name = [0u8; UVM_GPU_NAME_LENGTH];
    let mut i = 0;
    while i < src.len() && i < UVM_GPU_NAME_LENGTH - 1 {
        name[i] = src[i];
        i += 1;
    }
    name
}

/// Runtime counterpart of [`copy_gpu_name`] using `black_box` writes so LLVM's
/// loop-idiom pass never lowers the byte copy into a `memcpy`/`memset` libcall in
/// `nv-rust.o_binary`.
fn copy_gpu_name_runtime(src: &[u8]) -> [u8; UVM_GPU_NAME_LENGTH] {
    let mut name = [0u8; UVM_GPU_NAME_LENGTH];
    let limit = src.len().min(UVM_GPU_NAME_LENGTH - 1);
    for i in 0..limit {
        name[i] = core::hint::black_box(src[i]);
    }
    name
}

impl UvmGpuDescriptor {
    /// Helper for Tesla V100-SXM2-32GB (GV100).
    pub const fn tesla_v100_32gb(uuid: [u8; 16]) -> Self {
        Self::tesla_v100(uuid, 0x1db5 << 16, 32 * 1024 * 1024 * 1024)
    }

    /// Helper for any GV100 Tesla V100 SKU (16 GiB or 32 GiB, SXM2/PCIe/SXM3).
    pub const fn tesla_v100(uuid: [u8; 16], pci_device_id: u32, fb_size_bytes: u64) -> Self {
        let src: &[u8] = match pci_device_id >> 16 {
            0x1db1 => b"Tesla V100-SXM2-16GB",
            0x1db4 => b"Tesla V100-PCIE-16GB",
            0x1db5 => b"Tesla V100-SXM2-32GB",
            0x1db6 => b"Tesla V100-PCIE-32GB",
            0x1db8 => b"Tesla V100-SXM3-32GB",
            _ if fb_size_bytes <= 16 * 1024 * 1024 * 1024 => b"Tesla V100-SXM2-16GB",
            _ => b"Tesla V100-SXM2-32GB",
        };
        let name = copy_gpu_name(src);
        let fb_size = if fb_size_bytes > 0 {
            fb_size_bytes
        } else {
            32 * 1024 * 1024 * 1024
        };
        let reserved_fb_bytes = if fb_size / 8 < 256 * 1024 * 1024 {
            fb_size / 8
        } else {
            256 * 1024 * 1024
        };
        Self {
            uuid,
            name,
            family: ArchFamily::Volta,
            gpu_arch: ARCH_VOLTA,
            gpu_implementation: 0x0,
            gpc_count: 6,
            max_gpc_count: 6,
            tpc_count: 40,
            max_tpc_per_gpc_count: 7,
            fb_size_bytes: fb_size,
            reserved_fb_bytes,
            ecc_enabled: true,
            nvlink_recovery_enabled: false,
            numa_enabled: false,
            numa_node_id: 0,
            pci_dev_cookie: 0,
            dma_addressable_start: 0,
            dma_addressable_limit: (1u64 << 47) - 1,
            bar0_vaddr: 0,
            fault_ring_cpu: 0,
            fault_ring_size: 0,
            gpu_id: 0,
            incarnation: 0,
            live_probe: false,
        }
    }

    /// Helper for the Tegra194 Jetson AGX Xavier integrated GPU (`GV11B`, architecture
    /// `0x150`, implementation `0xb`): unified system memory only (`fb_size_bytes == 0`,
    /// `PDB_PROP_GPU_ZERO_FB`), a streaming DMA limit from
    /// [`GpuProperties::dma_bits_for_arch`], no NVLink, and the `gv11b_gr` GPC/TPC count.
    pub const fn gv11b(uuid: [u8; 16]) -> Self {
        let dma_bits = GpuProperties::dma_bits_for_arch(ARCH_VOLTA2);
        Self {
            uuid,
            name: copy_gpu_name(b"NVIDIA Jetson AGX Xavier (GV11B)"),
            family: ArchFamily::Volta,
            gpu_arch: ARCH_VOLTA2,
            gpu_implementation: 0xb,
            gpc_count: GV11B_GPC_COUNT,
            max_gpc_count: GV11B_GPC_COUNT,
            tpc_count: GV11B_GPC_COUNT * GV11B_TPC_PER_GPC,
            max_tpc_per_gpc_count: GV11B_TPC_PER_GPC,
            fb_size_bytes: 0,
            reserved_fb_bytes: 0,
            ecc_enabled: false,
            nvlink_recovery_enabled: false,
            numa_enabled: false,
            numa_node_id: 0,
            pci_dev_cookie: 0,
            dma_addressable_start: 0,
            dma_addressable_limit: (1u64 << dma_bits) - 1,
            bar0_vaddr: 0,
            fault_ring_cpu: 0,
            fault_ring_size: 0,
            gpu_id: 0,
            incarnation: 0,
            live_probe: false,
        }
    }

    /// Architectural `(max_gpc_count, max_tpc_per_gpc_count, fallback_name)` for each
    /// Maxwell (`GM107`–`GM206`) and Pascal (`GP100`–`GP108`) chip profile.
    pub const fn legacy_chip_defaults(
        id: crate::gpu::legacy_hal::chip::ChipId,
    ) -> (u32, u32, &'static [u8]) {
        use crate::gpu::legacy_hal::chip::ChipId;
        match id {
            ChipId::Gm107 => (1, 5, b"NVIDIA Maxwell GM107"),
            ChipId::Gm108 => (1, 3, b"NVIDIA Maxwell GM108"),
            ChipId::Gm200 => (6, 4, b"NVIDIA Maxwell GM200"),
            ChipId::Gm204 => (4, 4, b"NVIDIA Maxwell GM204"),
            ChipId::Gm206 => (2, 4, b"NVIDIA Maxwell GM206"),
            ChipId::Gp100 => (6, 5, b"Tesla P100"),
            ChipId::Gp102 => (6, 5, b"NVIDIA Pascal GP102"),
            ChipId::Gp104 => (4, 5, b"NVIDIA Pascal GP104"),
            ChipId::Gp106 => (2, 5, b"NVIDIA Pascal GP106"),
            ChipId::Gp107 => (2, 3, b"NVIDIA Pascal GP107"),
            ChipId::Gp108 => (1, 3, b"NVIDIA Pascal GP108"),
        }
    }

    /// Builds a UVM GPU descriptor for a Maxwell (`GM107`–`GM206`) or Pascal (`GP100`–`GP108`)
    /// chip from its chip profile and probed hardware geometry without using the Tesla V100
    /// descriptor template.
    pub fn for_legacy_chip(
        uuid: [u8; 16],
        pci_device_id: u32,
        fb_size_bytes: u64,
        profile: &'static crate::gpu::legacy_hal::chip::ChipProfile,
        geom: LegacyUvmGeometry,
    ) -> Self {
        let family = match profile.arch {
            0x11 => ArchFamily::Maxwell1,
            0x12 => ArchFamily::Maxwell2,
            _ => ArchFamily::Pascal,
        };
        let gpu_arch = u32::from(profile.arch) << 4;
        let (def_max_gpc, def_max_tpc_per_gpc, fallback_name) =
            Self::legacy_chip_defaults(profile.id);
        let vendor = (pci_device_id & 0xffff) as u16;
        let device = (pci_device_id >> 16) as u16;
        let subvendor = (geom.pci_subsystem_id & 0xffff) as u16;
        let subdevice = (geom.pci_subsystem_id >> 16) as u16;
        let name_bytes = if device != 0 && (vendor == 0x10de || vendor == 0) {
            crate::hardware::product(device, subvendor, subdevice)
                .map_or(fallback_name, |p| p.name.as_bytes())
        } else {
            fallback_name
        };
        let max_gpc_count = if geom.max_gpc_count != 0 {
            geom.max_gpc_count
        } else {
            def_max_gpc
        };
        let max_tpc_per_gpc_count = if geom.max_tpc_per_gpc_count != 0 {
            geom.max_tpc_per_gpc_count
        } else {
            def_max_tpc_per_gpc
        };
        let gpc_count = if geom.gpc_count != 0 {
            geom.gpc_count.min(max_gpc_count)
        } else {
            max_gpc_count
        };
        let tpc_count = if geom.tpc_count != 0 {
            geom.tpc_count
                .min(max_gpc_count.saturating_mul(max_tpc_per_gpc_count))
        } else {
            gpc_count.saturating_mul(max_tpc_per_gpc_count)
        };
        let reserved_fb_bytes = if geom.reserved_fb_bytes != 0 || fb_size_bytes == 0 {
            geom.reserved_fb_bytes.min(fb_size_bytes)
        } else {
            let (_, _, video_last) = crate::mmu::vram::legacy_vram_window(fb_size_bytes);
            fb_size_bytes.saturating_sub(video_last.saturating_add(1))
        };
        let dma_bits = GpuProperties::dma_bits_for_arch(gpu_arch);
        let dma_addressable_limit = if dma_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << dma_bits) - 1
        };
        Self {
            uuid,
            name: copy_gpu_name_runtime(name_bytes),
            family,
            gpu_arch,
            gpu_implementation: u32::from(profile.impl_id),
            gpc_count,
            max_gpc_count,
            tpc_count,
            max_tpc_per_gpc_count,
            fb_size_bytes,
            reserved_fb_bytes,
            ecc_enabled: geom.ecc_enabled,
            nvlink_recovery_enabled: false,
            numa_enabled: false,
            numa_node_id: 0,
            pci_dev_cookie: 0,
            dma_addressable_start: 0,
            dma_addressable_limit,
            bar0_vaddr: 0,
            fault_ring_cpu: 0,
            fault_ring_size: 0,
            gpu_id: 0,
            incarnation: 0,
            live_probe: false,
        }
    }

    /// Whether this is an integrated GPU without vidmem (`PDB_PROP_GPU_ZERO_FB`).
    pub const fn is_zero_fb(&self) -> bool {
        self.fb_size_bytes == 0
    }
}

/// Mirrors `UvmGpuPlatformInfo` from `nv_uvm_interface.h:54-61`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmGpuPlatformInfo {
    pub pci_dev_cookie: usize,
    pub dma_addressable_start: u64,
    pub dma_addressable_limit: u64,
}

const MAX_PMA_OVERFLOW_INCARNATIONS: usize = 8;

#[inline]
fn incarnation_matches_freeze(rec_inc: u64, freeze_inc: u64) -> bool {
    freeze_inc == 0 || rec_inc == 0 || rec_inc <= freeze_inc
}

#[derive(Clone, Copy)]
struct PmaOverflowEntry {
    active: bool,
    incarnation: u64,
    frozen: bool,
}

impl PmaOverflowEntry {
    const EMPTY: Self = Self {
        active: false,
        incarnation: 0,
        frozen: false,
    };
}

/// Per-GPU per-incarnation tracking for `quarantined_pdbs` table overflow.
/// Tracks each overflowing attachment incarnation independently (with a sticky fail-closed
/// fallback if more than `MAX_PMA_OVERFLOW_INCARNATIONS` distinct incarnations simultaneously
/// overflow) so a newer incarnation's quiescence never clears an older or frozen incarnation's
/// unrecorded page-directory root protection.
#[derive(Clone, Copy)]
struct PmaGpuOverflow {
    entries: [PmaOverflowEntry; MAX_PMA_OVERFLOW_INCARNATIONS],
    sticky: bool,
    sticky_frozen: bool,
    sticky_max_incarnation: u64,
}

impl PmaGpuOverflow {
    const EMPTY: Self = Self {
        entries: [PmaOverflowEntry::EMPTY; MAX_PMA_OVERFLOW_INCARNATIONS],
        sticky: false,
        sticky_frozen: false,
        sticky_max_incarnation: 0,
    };

    fn clear(&mut self) {
        for e in self.entries.iter_mut() {
            e.active = core::hint::black_box(false);
            e.incarnation = core::hint::black_box(0);
            e.frozen = core::hint::black_box(false);
        }
        self.sticky = false;
        self.sticky_frozen = false;
        self.sticky_max_incarnation = 0;
    }

    fn has_any(&self) -> bool {
        self.sticky || self.entries.iter().any(|e| e.active)
    }

    fn record(&mut self, incarnation: u64) {
        for e in self.entries.iter_mut() {
            if e.active && e.incarnation == incarnation {
                return;
            }
        }
        for e in self.entries.iter_mut() {
            if !e.active {
                e.active = true;
                e.incarnation = incarnation;
                e.frozen = false;
                return;
            }
        }
        self.sticky = true;
        if incarnation > self.sticky_max_incarnation {
            self.sticky_max_incarnation = incarnation;
        }
    }

    fn freeze(&mut self, freeze_inc: u64) -> bool {
        let mut any = false;
        for e in self.entries.iter_mut() {
            if e.active && incarnation_matches_freeze(e.incarnation, freeze_inc) {
                e.frozen = true;
                any = true;
            }
        }
        if self.sticky {
            self.sticky_frozen = true;
            any = true;
        }
        any
    }

    /// Clears only the non-frozen overflow entry belonging strictly to `incarnation`.
    fn clear_unfrozen_for_incarnation(&mut self, incarnation: u64) {
        for e in self.entries.iter_mut() {
            if e.active && e.incarnation == incarnation && !e.frozen {
                e.active = false;
                e.incarnation = 0;
                e.frozen = false;
            }
        }
    }

    /// Returns `true` when an active (or sticky) overflow still blocks reclaiming a quarantined
    /// PMA extent tagged with `incarnation`.
    fn blocks_incarnation(&self, incarnation: u64) -> bool {
        if self.sticky {
            return true;
        }
        if incarnation == 0 {
            return self.has_any();
        }
        self.entries
            .iter()
            .any(|e| e.active && (e.incarnation == 0 || e.incarnation == incarnation))
    }

    fn tag_for_free(&self, dev_inc: u64) -> Option<(u64, bool)> {
        if !self.has_any() {
            return None;
        }
        let mut any_frozen = self.sticky_frozen;
        let mut max_frozen_inc = if self.sticky_frozen {
            self.sticky_max_incarnation
        } else {
            0
        };
        let mut matches_dev = false;
        let mut max_active_inc = if self.sticky {
            self.sticky_max_incarnation
        } else {
            0
        };
        for e in self.entries.iter() {
            if !e.active {
                continue;
            }
            if e.frozen {
                any_frozen = true;
                if e.incarnation > max_frozen_inc {
                    max_frozen_inc = e.incarnation;
                }
            }
            if e.incarnation == dev_inc {
                matches_dev = true;
            }
            if e.incarnation > max_active_inc {
                max_active_inc = e.incarnation;
            }
        }
        if any_frozen {
            let inc = if max_frozen_inc != 0 {
                max_frozen_inc
            } else {
                dev_inc
            };
            return Some((inc, true));
        }
        if self.sticky {
            return Some((max_active_inc.max(dev_inc), false));
        }
        let inc = if matches_dev { dev_inc } else { max_active_inc };
        Some((inc, false))
    }
}

#[derive(Clone, Copy)]
struct RegisteredGpu {
    desc: UvmGpuDescriptor,
    refcount: u32,
    probe_epoch: u64,
    pma_next_phys: u64,
    pma_allocated_pages: usize,
}

#[derive(Clone, Copy)]
struct SessionSlot {
    handle: u64,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct DeviceSlot {
    handle: u64,
    session_handle: u64,
    gpu_index: usize,
    /// Attachment incarnation captured at `device_create` time so VA spaces, TSGs, channels,
    /// and allocations owned by an earlier attachment keep their original incarnation even if
    /// the same GPU UUID is later re-registered by a replacement attachment.
    gpu_incarnation: u64,
    owns_page_fault_intr: bool,
    prefetch_faults_enabled: bool,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AddressSpaceSlot {
    handle: u64,
    device_handle: u64,
    va_base: u64,
    va_size: u64,
    ats_enabled: bool,
    page_dir_phys: Option<u64>,
    page_dir_entries: u32,
    page_dir_vidmem: bool,
    page_dir_pasid: u32,
    hw_pde3: u64,
    hw_pde0: u64,
    user_client: u32,
    user_va_space: u32,
    has_quarantine_overflow: bool,
    has_unstopped_channels: bool,
    unstopped_pdb_phys: u64,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct P2pObjectSlot {
    handle: u32,
    session_handle: u64,
    dev1: u64,
    dev2: u64,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct TsgSlot {
    handle: u64,
    va_space_handle: u64,
    engine_type: u32,
    engine_index: u32,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct ChannelSlot {
    handle: u64,
    tsg_handle: u64,
    num_gp_fifo_entries: u32,
    gpu_incarnation: u64,
    hw_gpu_bound: bool,
    hw_gpu_id: u32,
    hw_runlist: u32,
    hw_tsg_id: u16,
    hw_chid: u16,
    hw_inst_phys: u64,
    hw_userd_phys: u64,
    hw_gpfifo_va: u64,
    hw_gpfifo_len: u64,
    hw_vas_pde3: u64,
    hw_vas_pde0: u64,
    teardown_failed: bool,
    permanently_frozen: bool,
}

impl ChannelSlot {
    /// Returns `true` when this channel has acquired GPU hardware state (bound channel,
    /// instance/USERD phys, mapped GPFIFO VA) or entered an uncertain teardown state.
    /// Pure software-only channels never touched hardware and can be released cleanly even
    /// when their TSG's GPU incarnation is permanently frozen.
    #[inline]
    fn has_hw_or_uncertain_state(&self) -> bool {
        self.hw_gpu_bound
            || self.hw_inst_phys != 0
            || self.hw_userd_phys != 0
            || (self.hw_gpfifo_va != 0 && self.hw_gpfifo_len != 0)
            || self.teardown_failed
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct PagingChannelSlot {
    handle: u64,
    device_handle: u64,
    engine_index: u32,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct MemoryAllocSlot {
    va_space_handle: u64,
    gpu_va: u64,
    length: u64,
    is_vidmem: bool,
    hw_mapped: bool,
    phys_handle: u32,
    quarantined: bool,
    quarantined_gpu_id: u32,
    gpu_incarnation: u64,
    ptes_cleared: bool,
    permanently_frozen: bool,
}

/// Failed sysmem mapping whose GPU TLB rollback could not be confirmed (`0x65`), tracked
/// separately from live caller-owned allocations so `allocs` slots are not exhausted and
/// teardown can reclaim quarantined records once invalidation or GPU quiescence is confirmed.
#[allow(dead_code)]
#[derive(Clone, Copy)]
struct QuarantinedAllocSlot {
    va_space_handle: u64,
    gpu_id: u32,
    gpu_incarnation: u64,
    gpu_va: u64,
    length: u64,
    ptes_cleared: bool,
    permanently_frozen: bool,
}

/// Candidate page-directory root that was already installed on an unstopped channel
/// during a failed `nvUvmInterfaceSetPageDirectory` (`FailedChannelsUnstopped`), kept
/// quarantined from PMA reuse and backing teardown until affected channels are confirmed
/// stopped or GPU quiescence is established.
#[derive(Clone, Copy)]
struct QuarantinedPdbSlot {
    va_space_handle: u64,
    gpu_id: u32,
    gpu_incarnation: u64,
    phys_address: u64,
    bytes: u64,
    permanently_frozen: bool,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AccessCntrSlot {
    handle: u32,
    device_handle: u64,
    enabled: bool,
    granularity: u32,
    threshold: u32,
}

#[derive(Clone, Copy)]
struct AccessBitsBufSlot {
    in_use: bool,
    hw_populated: bool,
    gsp_backed: bool,
    handle: u64,
    device_handle: u64,
    dirty_bits: bool,
    granularity: u32,
    enabled_mask: [u64; UVM_ACCESS_BITS_WORDS],
    live_bits: [u64; UVM_ACCESS_BITS_WORDS],
    accumulated_bits: [u64; UVM_ACCESS_BITS_WORDS],
    prev_bits: [u64; UVM_ACCESS_BITS_WORDS],
}

impl AccessBitsBufSlot {
    const EMPTY: Self = Self {
        in_use: false,
        hw_populated: false,
        gsp_backed: false,
        handle: 0,
        device_handle: 0,
        dirty_bits: false,
        granularity: 0,
        enabled_mask: [0u64; UVM_ACCESS_BITS_WORDS],
        live_bits: [0u64; UVM_ACCESS_BITS_WORDS],
        accumulated_bits: [0u64; UVM_ACCESS_BITS_WORDS],
        prev_bits: [0u64; UVM_ACCESS_BITS_WORDS],
    };
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct DupedHandleSlot {
    handle: u32,
    device_handle: u64,
    user_client: u32,
    user_object: u32,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct RetainedChannelSlot {
    handle: u64,
    va_space_handle: u64,
    user_client: u32,
    user_channel: u32,
    stopped: bool,
    bound_resources: u32,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct FaultInfoSlot {
    device_handle: u64,
    replayable_buffer_size: u32,
    non_replayable_buffer_size: u32,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct CslContextSlot {
    handle: u64,
    channel_handle: u64,
    key_rotation_id: u32,
    iv_counter: u64,
    message_pool_remaining: u64,
    bytes_encrypted: u64,
}

/// Dynamic coalescing extent pool `(phys_start, length)` (`(0, 0)` = reusable empty slot).
/// Uses `DynVec` backed by `A: RmAlloc` (`KernelAlloc` in kernel, `HostAlloc` in tests) so
/// arbitrarily fragmented interior frees never drop ranges; `max_slots > 0` caps growth for
/// bounded-capacity / OOM unit tests.
struct PmaExtentPool<A: RmAlloc = DefaultAlloc> {
    extents: DynVec<(u64, u64), A>,
    max_slots: usize,
}

impl<A: RmAlloc> PmaExtentPool<A> {
    const fn new() -> Self {
        Self {
            extents: DynVec::new(),
            max_slots: 0,
        }
    }

    #[inline]
    fn can_push(&self) -> bool {
        self.max_slots == 0 || self.extents.len() < self.max_slots
    }

    fn clear(&mut self) {
        self.extents.clear();
    }

    fn release_storage(&mut self) {
        self.extents = DynVec::new();
    }

    #[inline(never)]
    fn copy_from(&mut self, src: &Self) -> bool {
        self.extents.clear();
        self.max_slots = src.max_slots;
        for &(s, l) in src.extents.iter() {
            if !self.extents.try_push((s, l)) {
                self.extents.clear();
                return false;
            }
        }
        true
    }
}

struct PmaQuarantinePool<A: RmAlloc = DefaultAlloc> {
    /// `(phys_start, length, gpu_incarnation, permanently_frozen)` (`length == 0` = empty slot).
    extents: DynVec<(u64, u64, u64, bool), A>,
    max_slots: usize,
}

impl<A: RmAlloc> PmaQuarantinePool<A> {
    const fn new() -> Self {
        Self {
            extents: DynVec::new(),
            max_slots: 0,
        }
    }

    #[inline]
    fn can_push(&self) -> bool {
        self.max_slots == 0 || self.extents.len() < self.max_slots
    }

    fn clear(&mut self) {
        self.extents.clear();
    }

    fn release_storage(&mut self) {
        self.extents = DynVec::new();
    }
}

/// RM-side state backing all `nvUvmInterface*` exports.
pub struct UvmInterfaceRegistry<A: RmAlloc = DefaultAlloc> {
    gpus: [Option<RegisteredGpu>; MAX_UVM_GPUS],
    sessions: [Option<SessionSlot>; MAX_UVM_SESSIONS],
    devices: [Option<DeviceSlot>; MAX_UVM_DEVICES],
    address_spaces: [Option<AddressSpaceSlot>; MAX_UVM_ADDRESS_SPACES],
    p2p_objects: [Option<P2pObjectSlot>; MAX_UVM_P2P_OBJECTS],
    tsgs: [Option<TsgSlot>; MAX_UVM_TSGS],
    channels: [Option<ChannelSlot>; MAX_UVM_CHANNELS],
    paging_channels: [Option<PagingChannelSlot>; MAX_UVM_PAGING_CHANNELS],
    allocs: [Option<MemoryAllocSlot>; MAX_UVM_ALLOCS],
    quarantined_allocs: [Option<QuarantinedAllocSlot>; MAX_UVM_QUARANTINED_ALLOCS],
    quarantined_pdbs: [Option<QuarantinedPdbSlot>; MAX_UVM_QUARANTINED_PDBS],
    /// Per-GPU reusable PMA page free-extent pools `(phys_start, length)`.
    pma_free_extents: [PmaExtentPool<A>; MAX_UVM_GPUS],
    /// Per-GPU PMA ranges withheld from the reusable pool by quarantine until GPU quiescence.
    pma_quarantined_extents: [PmaQuarantinePool<A>; MAX_UVM_GPUS],
    /// Per-GPU per-incarnation PDB-quarantine overflow state.
    pma_overflows: [PmaGpuOverflow; MAX_UVM_GPUS],
    /// Per-GPU reusable off-stack scratch buffers for atomic PMA alloc/free transactions so one
    /// GPU's small allocation swap can never shrink another GPU's pre-reserved free scratch.
    pma_scratch_extents: [PmaExtentPool<A>; MAX_UVM_GPUS],
    pma_scratch_merged: [PmaExtentPool<A>; MAX_UVM_GPUS],
    pma_scratch_quarantined: [PmaQuarantinePool<A>; MAX_UVM_GPUS],
    pma_scratch_pages: DynVec<u64, A>,
    free_internal_vas: [Option<(u64, u64)>; MAX_FREE_INTERNAL_VAS],
    active_internal_va_allocs: usize,
    reclaimed_vas_queue: [u64; MAX_UVM_ADDRESS_SPACES],
    unconfirmed_vas_queue: [u64; MAX_UVM_ADDRESS_SPACES],
    access_cntrs: [Option<AccessCntrSlot>; MAX_UVM_ACCESS_CNTRS],
    access_bits_bufs: [AccessBitsBufSlot; MAX_UVM_ACCESS_BITS_BUFS],
    duped_handles: [Option<DupedHandleSlot>; MAX_UVM_DUPED_HANDLES],
    retained_channels: [Option<RetainedChannelSlot>; MAX_UVM_RETAINED_CHANNELS],
    fault_infos: [Option<FaultInfoSlot>; MAX_UVM_FAULT_INFOS],
    csl_contexts: [Option<CslContextSlot>; MAX_UVM_CSL_CONTEXTS],
    uvm_events_cookie: usize,
    pma_eviction_cookie: usize,
    pma_next_phys: u64,
    ats_supported: bool,
    conf_computing_enabled: bool,
    fatal_error: NvStatus,
    next_handle: u64,
    next_gpu_va: u64,
    next_probe_epoch: u64,
}

impl Default for UvmInterfaceRegistry<DefaultAlloc> {
    fn default() -> Self {
        Self::new(false, false)
    }
}

impl UvmInterfaceRegistry<DefaultAlloc> {
    pub const fn new(ats_supported: bool, conf_computing_enabled: bool) -> Self {
        Self::new_in(ats_supported, conf_computing_enabled)
    }
}

impl<A: RmAlloc> UvmInterfaceRegistry<A> {
    pub const fn new_in(ats_supported: bool, conf_computing_enabled: bool) -> Self {
        Self {
            gpus: [None; MAX_UVM_GPUS],
            sessions: [None; MAX_UVM_SESSIONS],
            devices: [None; MAX_UVM_DEVICES],
            address_spaces: [None; MAX_UVM_ADDRESS_SPACES],
            p2p_objects: [None; MAX_UVM_P2P_OBJECTS],
            tsgs: [None; MAX_UVM_TSGS],
            channels: [None; MAX_UVM_CHANNELS],
            paging_channels: [None; MAX_UVM_PAGING_CHANNELS],
            allocs: [None; MAX_UVM_ALLOCS],
            quarantined_allocs: [None; MAX_UVM_QUARANTINED_ALLOCS],
            quarantined_pdbs: [None; MAX_UVM_QUARANTINED_PDBS],
            pma_free_extents: [const { PmaExtentPool::new() }; MAX_UVM_GPUS],
            pma_quarantined_extents: [const { PmaQuarantinePool::new() }; MAX_UVM_GPUS],
            pma_overflows: [PmaGpuOverflow::EMPTY; MAX_UVM_GPUS],
            pma_scratch_extents: [const { PmaExtentPool::new() }; MAX_UVM_GPUS],
            pma_scratch_merged: [const { PmaExtentPool::new() }; MAX_UVM_GPUS],
            pma_scratch_quarantined: [const { PmaQuarantinePool::new() }; MAX_UVM_GPUS],
            pma_scratch_pages: DynVec::new(),
            free_internal_vas: [None; MAX_FREE_INTERNAL_VAS],
            active_internal_va_allocs: 0,
            reclaimed_vas_queue: [0; MAX_UVM_ADDRESS_SPACES],
            unconfirmed_vas_queue: [0; MAX_UVM_ADDRESS_SPACES],
            access_cntrs: [None; MAX_UVM_ACCESS_CNTRS],
            access_bits_bufs: [AccessBitsBufSlot::EMPTY; MAX_UVM_ACCESS_BITS_BUFS],
            duped_handles: [None; MAX_UVM_DUPED_HANDLES],
            retained_channels: [None; MAX_UVM_RETAINED_CHANNELS],
            fault_infos: [None; MAX_UVM_FAULT_INFOS],
            csl_contexts: [None; MAX_UVM_CSL_CONTEXTS],
            uvm_events_cookie: 0,
            pma_eviction_cookie: 0,
            pma_next_phys: 0x100_0000,
            ats_supported,
            conf_computing_enabled,
            fatal_error: NvStatus::OK,
            next_handle: 0x1000,
            next_gpu_va: 0x1_0000_0000,
            next_probe_epoch: 0,
        }
    }

    /// Releases all dynamic PMA extent storage before module teardown.
    #[inline(never)]
    pub fn release_storage(&mut self) {
        for pool in self.pma_free_extents.iter_mut() {
            pool.release_storage();
        }
        for pool in self.pma_quarantined_extents.iter_mut() {
            pool.release_storage();
        }
        for pool in self.pma_scratch_extents.iter_mut() {
            pool.release_storage();
        }
        for pool in self.pma_scratch_merged.iter_mut() {
            pool.release_storage();
        }
        for pool in self.pma_scratch_quarantined.iter_mut() {
            pool.release_storage();
        }
        self.pma_scratch_pages = DynVec::new();
    }

    fn alloc_handle(&mut self) -> u64 {
        let h = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(0x1000);
        h
    }

    /// Registers a probed GPU in the RM table so UVM can discover it by UUID.
    /// Registers or refreshes a probed GPU in `self.gpus`.
    /// Uses `core::hint::black_box` field-by-field writes so kernel LTO builds never
    /// synthesize a `memcpy`/`memset` call for the 184-byte `UvmGpuDescriptor`.
    #[inline(never)]
    pub fn add_probed_gpu(&mut self, desc: UvmGpuDescriptor) -> Result<usize, NvStatus> {
        fn copy_desc(dst: &mut UvmGpuDescriptor, src: &UvmGpuDescriptor) {
            for i in 0..dst.uuid.len() {
                dst.uuid[i] = core::hint::black_box(src.uuid[i]);
            }
            for i in 0..dst.name.len() {
                dst.name[i] = core::hint::black_box(src.name[i]);
            }
            dst.family = core::hint::black_box(src.family);
            dst.gpu_arch = core::hint::black_box(src.gpu_arch);
            dst.gpu_implementation = core::hint::black_box(src.gpu_implementation);
            dst.gpc_count = core::hint::black_box(src.gpc_count);
            dst.max_gpc_count = core::hint::black_box(src.max_gpc_count);
            dst.tpc_count = core::hint::black_box(src.tpc_count);
            dst.max_tpc_per_gpc_count = core::hint::black_box(src.max_tpc_per_gpc_count);
            dst.fb_size_bytes = core::hint::black_box(src.fb_size_bytes);
            dst.reserved_fb_bytes = core::hint::black_box(src.reserved_fb_bytes);
            dst.ecc_enabled = core::hint::black_box(src.ecc_enabled);
            dst.nvlink_recovery_enabled = core::hint::black_box(src.nvlink_recovery_enabled);
            dst.numa_enabled = core::hint::black_box(src.numa_enabled);
            dst.numa_node_id = core::hint::black_box(src.numa_node_id);
            dst.pci_dev_cookie = core::hint::black_box(src.pci_dev_cookie);
            dst.dma_addressable_start = core::hint::black_box(src.dma_addressable_start);
            dst.dma_addressable_limit = core::hint::black_box(src.dma_addressable_limit);
            dst.bar0_vaddr = core::hint::black_box(src.bar0_vaddr);
            dst.fault_ring_cpu = core::hint::black_box(src.fault_ring_cpu);
            dst.fault_ring_size = core::hint::black_box(src.fault_ring_size);
            dst.gpu_id = core::hint::black_box(src.gpu_id);
            dst.incarnation = core::hint::black_box(src.incarnation);
            dst.live_probe = core::hint::black_box(src.live_probe);
        }
        self.next_probe_epoch = self.next_probe_epoch.saturating_add(1);
        let epoch = self.next_probe_epoch;
        if let Some(idx) = self.find_gpu_index(&desc.uuid) {
            if let Some(slot) = self.gpus[idx].as_mut() {
                copy_desc(&mut slot.desc, &desc);
                slot.probe_epoch = epoch;
                return Ok(idx);
            }
        }
        let pma_next_phys = self.pma_next_phys;
        for idx in 0..self.gpus.len() {
            if self.gpus[idx].is_none() {
                let g = self.gpus[idx].insert(RegisteredGpu {
                    desc: UvmGpuDescriptor {
                        uuid: [core::hint::black_box(0); 16],
                        name: [core::hint::black_box(0); UVM_GPU_NAME_LENGTH],
                        family: ArchFamily::Volta,
                        gpu_arch: 0,
                        gpu_implementation: 0,
                        gpc_count: 0,
                        max_gpc_count: 0,
                        tpc_count: 0,
                        max_tpc_per_gpc_count: 0,
                        fb_size_bytes: 0,
                        reserved_fb_bytes: 0,
                        ecc_enabled: false,
                        nvlink_recovery_enabled: false,
                        numa_enabled: false,
                        numa_node_id: 0,
                        pci_dev_cookie: 0,
                        dma_addressable_start: 0,
                        dma_addressable_limit: 0,
                        bar0_vaddr: 0,
                        fault_ring_cpu: 0,
                        fault_ring_size: 0,
                        gpu_id: 0,
                        incarnation: 0,
                        live_probe: false,
                    },
                    refcount: 0,
                    probe_epoch: epoch,
                    pma_next_phys,
                    pma_allocated_pages: 0,
                });
                copy_desc(&mut g.desc, &desc);
                self.pma_free_extents[idx].clear();
                self.pma_quarantined_extents[idx].clear();
                self.pma_overflows[idx].clear();
                return Ok(idx);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    fn find_gpu_index(&self, uuid: &[u8; 16]) -> Option<usize> {
        for (idx, slot) in self.gpus.iter().enumerate() {
            if let Some(g) = slot {
                if &g.desc.uuid == uuid {
                    return Some(idx);
                }
            }
        }
        None
    }

    /// `nvUvmInterfaceRegisterUvmCallbacks` (`nv_uvm_interface.c:1050-1075`).
    pub fn register_uvm_callbacks(&mut self, ops_cookie: usize) -> NvStatus {
        if ops_cookie == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if self.uvm_events_cookie != 0 {
            return NV_ERR_IN_USE;
        }
        self.uvm_events_cookie = ops_cookie;
        NvStatus::OK
    }

    /// `nvUvmInterfaceDeRegisterUvmOps` (`nv_uvm_interface.c:1084-1106`).
    pub fn deregister_uvm_ops(&mut self) {
        self.uvm_events_cookie = 0;
    }

    pub const fn uvm_callbacks_registered(&self) -> bool {
        self.uvm_events_cookie != 0
    }

    /// `nvUvmInterfaceRegisterGpu` (`nv_uvm_interface.c:149-187`).
    pub fn register_gpu(&mut self, uuid: &[u8; 16]) -> Result<UvmGpuPlatformInfo, NvStatus> {
        let idx = self.find_gpu_index(uuid).ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?;
        let gpu = self.gpus[idx].as_mut().ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?;
        gpu.refcount = gpu.refcount.saturating_add(1);
        Ok(UvmGpuPlatformInfo {
            pci_dev_cookie: gpu.desc.pci_dev_cookie,
            dma_addressable_start: gpu.desc.dma_addressable_start,
            dma_addressable_limit: gpu.desc.dma_addressable_limit,
        })
    }

    /// `nvUvmInterfaceUnregisterGpu` (`nv_uvm_interface.c:189-196`).
    pub fn unregister_gpu(&mut self, uuid: &[u8; 16]) {
        if let Some(idx) = self.find_gpu_index(uuid) {
            if let Some(gpu) = self.gpus[idx].as_mut() {
                gpu.refcount = gpu.refcount.saturating_sub(1);
            }
        }
    }

    pub fn gpu_refcount(&self, uuid: &[u8; 16]) -> u32 {
        self.find_gpu_index(uuid)
            .and_then(|i| self.gpus[i].as_ref())
            .map_or(0, |g| g.refcount)
    }

    /// Resolves the RM `gpu_id` for a registered GPU UUID, treating live-probed GPUs
    /// (including a live legacy GPU numbered `0` with `bar0_vaddr == 0`) as present while
    /// ignoring unprobed synthetic descriptors (`!live_probe && gpu_id == 0`).
    pub fn gpu_id_for_uuid(&self, uuid: &[u8; 16]) -> Option<u32> {
        self.find_gpu_index(uuid)
            .and_then(|i| self.gpus[i].as_ref())
            .filter(|g| g.desc.live_probe || g.desc.gpu_id != 0)
            .map(|g| g.desc.gpu_id)
    }

    /// `nvUvmInterfaceSessionCreate` (`nv_uvm_interface.c:198-218`).
    pub fn session_create(&mut self) -> Result<(u64, UvmPlatformInfo), NvStatus> {
        let handle = self.alloc_handle();
        for slot in &mut self.sessions {
            if slot.is_none() {
                *slot = Some(SessionSlot { handle });
                return Ok((
                    handle,
                    UvmPlatformInfo {
                        ats_supported: u8::from(self.ats_supported),
                        conf_computing_enabled: u8::from(self.conf_computing_enabled),
                    },
                ));
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceSessionDestroy` (`nv_uvm_interface.c:220-230`).
    pub fn session_destroy(&mut self, session: u64) -> NvStatus {
        for slot in &mut self.sessions {
            if slot.is_some_and(|s| s.handle == session) {
                *slot = None;
                for idx in 0..MAX_UVM_DEVICES {
                    if let Some(d) = self.devices[idx] {
                        if d.session_handle == session {
                            self.device_destroy(d.handle);
                        }
                    }
                }
                for p2p in self.p2p_objects.iter_mut() {
                    if p2p.is_some_and(|p| p.session_handle == session) {
                        *p2p = None;
                    }
                }
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceDeviceCreate` (`nv_uvm_interface.c:232-256`).
    pub fn device_create(&mut self, session: u64, uuid: &[u8; 16]) -> Result<u64, NvStatus> {
        let valid_session = self
            .sessions
            .iter()
            .any(|s| s.is_some_and(|x| x.handle == session));
        if !valid_session {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        let gpu_index = self.find_gpu_index(uuid).ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?;
        let gpu_incarnation = self.gpus[gpu_index]
            .as_ref()
            .map_or(0, |g| g.desc.incarnation);
        let handle = self.alloc_handle();
        for slot in &mut self.devices {
            if slot.is_none() {
                *slot = Some(DeviceSlot {
                    handle,
                    session_handle: session,
                    gpu_index,
                    gpu_incarnation,
                    owns_page_fault_intr: false,
                    prefetch_faults_enabled: false,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceDeviceDestroy` (`nv_uvm_interface.c:258-266`).
    pub fn device_destroy(&mut self, device: u64) {
        let mut found = false;
        for slot in &mut self.devices {
            if slot.is_some_and(|d| d.handle == device) {
                *slot = None;
                found = true;
                break;
            }
        }
        if !found {
            return;
        }
        for pch in self.paging_channels.iter_mut() {
            if pch.is_some_and(|c| c.device_handle == device) {
                *pch = None;
            }
        }
        for idx in 0..MAX_UVM_ADDRESS_SPACES {
            if let Some(vas) = self.address_spaces[idx] {
                if vas.device_handle == device {
                    let _ = self.address_space_destroy(vas.handle);
                }
            }
        }
        for slot in self.access_bits_bufs.iter_mut() {
            if slot.in_use && slot.device_handle == device {
                slot.in_use = false;
                slot.handle = 0;
                slot.device_handle = 0;
            }
        }
        for slot in self.access_cntrs.iter_mut() {
            if slot.is_some_and(|s| s.device_handle == device) {
                *slot = None;
            }
        }
        for slot in self.duped_handles.iter_mut() {
            if slot.is_some_and(|s| s.device_handle == device) {
                *slot = None;
            }
        }
        for slot in self.fault_infos.iter_mut() {
            if slot.is_some_and(|s| s.device_handle == device) {
                *slot = None;
            }
        }
        for slot in self.p2p_objects.iter_mut() {
            if slot.is_some_and(|p| p.dev1 == device || p.dev2 == device) {
                *slot = None;
            }
        }
    }

    fn device_gpu(&self, device: u64) -> Result<&UvmGpuDescriptor, NvStatus> {
        for d in self.devices.iter().flatten() {
            if d.handle == device {
                return self.gpus[d.gpu_index]
                    .as_ref()
                    .map(|g| &g.desc)
                    .ok_or(NV_ERR_GPU_UUID_NOT_FOUND);
            }
        }
        Err(NV_ERR_INVALID_OBJECT_HANDLE)
    }

    /// `nvUvmInterfaceGetGpuInfo` (`nv_uvm_interface.c:655-672`).
    pub fn get_gpu_info(
        &self,
        uuid: &[u8; 16],
        client_info: UvmGpuClientInfo,
    ) -> Result<UvmGpuInfo, NvStatus> {
        let idx = self.find_gpu_index(uuid).ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?;
        let g = &self.gpus[idx]
            .as_ref()
            .ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?
            .desc;
        let (host_class, ce_class, compute_class, access_cntr_buffer_count) =
            arch_uvm_classes_for_chip(g.family, g.gpu_arch, g.gpu_implementation);
        Ok(UvmGpuInfo {
            name: g.name,
            uuid: g.uuid,
            gpu_arch: g.gpu_arch,
            gpu_implementation: g.gpu_implementation,
            host_class,
            ce_class,
            compute_class,
            gpu_in_tcc: 0,
            subdevice_count: 1,
            virt_mode: 0,
            is_simulated: 0,
            gpc_count: g.gpc_count,
            max_gpc_count: g.max_gpc_count,
            tpc_count: g.tpc_count,
            max_tpc_per_gpc_count: g.max_tpc_per_gpc_count,
            access_cntr_buffer_count,
            smc_enabled: 0,
            smc_swizz_id: 0,
            smc_user_client_info: client_info,
            gpu_conf_compute_caps: UvmGpuConfComputeCaps {
                b_conf_computing_enabled: u8::from(self.conf_computing_enabled),
                b_key_rotation_enabled: 0,
            },
            sysmem_link: UvmLinkType::Pcie as u32,
            sysmem_link_rate_mbps: 16_000,
            system_memory_window_start: 0,
            system_memory_window_size: 0,
            connected_to_switch: 0,
            nvswitch_memory_window_start: 0,
            egm_enabled: 0,
            egm_peer_id: 0,
            egm_base_addr: 0,
            nvswitch_egm_memory_window_start: 0,
            ats_support: u8::from(self.ats_supported),
            non_pasid_ats_support: 0,
            cdmm_enabled: 0,
            nvl_direct_connect: 0,
            nvl_direct_connect_memory_window_start: 0,
        })
    }

    /// `nvUvmInterfaceQueryCaps` (`nv_uvm_interface.c:621-635`).
    pub fn query_caps(&self, device: u64) -> Result<UvmGpuCaps, NvStatus> {
        let g = self.device_gpu(device)?;
        Ok(UvmGpuCaps {
            numa_enabled: u8::from(g.numa_enabled),
            numa_node_id: g.numa_node_id,
        })
    }

    /// `nvUvmInterfaceGetFbInfo` (`nv_uvm_interface.c:794-811`).
    pub fn get_fb_info(&self, device: u64) -> Result<UvmGpuFbInfo, NvStatus> {
        let g = self.device_gpu(device)?;
        // queryFbInfo (`uvm::device`, replayed against the original by
        // `gpu_ops2_tests`): on a zero-FB integrated GPU the device's fbInfo stays zeroed
        // and none of the FB controls are issued, so every field reads back as 0.
        if g.is_zero_fb() {
            return Ok(UvmGpuFbInfo {
                max_allocatable_address: 0,
                heap_size: 0,
                reserved_heap_size: 0,
                b_zero_fb: 0,
                max_vidmem_page_size: 0,
                b_static_bar1_enabled: 0,
                b_static_bar1_write_combined: 0,
                static_bar1_start_offset: 0,
                static_bar1_size: 0,
                heap_start: 0,
            });
        }
        let max_vidmem_page_size = match g.family {
            ArchFamily::Hopper
            | ArchFamily::Blackwell1
            | ArchFamily::Blackwell2
            | ArchFamily::Rubin => 512 * 1024 * 1024,
            _ => 2 * 1024 * 1024,
        };
        Ok(UvmGpuFbInfo {
            max_allocatable_address: g.fb_size_bytes.saturating_sub(1),
            heap_size: (g.fb_size_bytes / 1024) as u32,
            reserved_heap_size: (g.reserved_fb_bytes / 1024) as u32,
            b_zero_fb: 0,
            max_vidmem_page_size,
            b_static_bar1_enabled: 0,
            b_static_bar1_write_combined: 0,
            static_bar1_start_offset: 0,
            static_bar1_size: 0,
            heap_start: 0,
        })
    }

    /// `nvUvmInterfaceGetEccInfo` (`nv_uvm_interface.c:813-830`).
    /// Never advertises `b_ecc_enabled = 1` without valid architecture-specific ECC backing
    /// (nonzero mask + valid BAR0 read location + valid error notifier pointer).
    pub fn get_ecc_info(&self, device: u64) -> Result<UvmGpuEccInfo, NvStatus> {
        let g = self.device_gpu(device)?;
        if g.ecc_enabled {
            if g.bar0_vaddr != 0 && matches!(g.family, ArchFamily::Volta) {
                return Ok(UvmGpuEccInfo {
                    ecc_mask: 0x0200_3000,
                    ecc_offset: 0x100,
                    ecc_read_location: g.bar0_vaddr as *mut u8,
                    ecc_error_notifier: ptr::addr_of!(ECC_ERROR_ZERO).cast_mut(),
                    b_ecc_enabled: 1,
                });
            }
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        Ok(UvmGpuEccInfo {
            ecc_mask: 0,
            ecc_offset: 0,
            ecc_read_location: ptr::null_mut(),
            ecc_error_notifier: ptr::null_mut(),
            b_ecc_enabled: 0,
        })
    }

    /// `nvUvmInterfaceGetNvlinkInfo` (`nv_uvm_interface.c:1220-1241`).
    pub fn get_nvlink_info(&self, device: u64) -> Result<UvmGpuNvlinkInfo, NvStatus> {
        let g = self.device_gpu(device)?;
        Ok(UvmGpuNvlinkInfo {
            nvlink_mask: 0,
            nvlink_offset: 0,
            nvlink_read_location: ptr::null_mut(),
            nvlink_error_notifier: ptr::null_mut(),
            b_nvlink_recovery_enabled: u8::from(g.nvlink_recovery_enabled),
        })
    }

    /// `nvUvmInterfaceOwnPageFaultIntr` (`nv_uvm_interface.c:832-846`).
    pub fn own_page_fault_intr(&mut self, device: u64, own: bool) -> NvStatus {
        for d in self.devices.iter_mut().flatten() {
            if d.handle == device {
                d.owns_page_fault_intr = own;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceGetP2PCaps` (`nv_uvm_interface.c:379-398`).
    pub fn get_p2p_caps(
        &self,
        dev_a: u64,
        dev_b: u64,
        link: PeerLink,
    ) -> Result<UvmGpuP2PCapsParams, NvStatus> {
        let _ = self.device_gpu(dev_a)?;
        let _ = self.device_gpu(dev_b)?;
        Ok(link.to_uvm_p2p_caps())
    }

    /// `nvUvmInterfaceAddressSpaceCreate` (`nv_uvm_interface.c:294-320`).
    pub fn address_space_create(
        &mut self,
        device: u64,
        va_base: u64,
        va_size: u64,
        enable_ats: bool,
    ) -> Result<(u64, UvmGpuAddressSpaceInfo), NvStatus> {
        let g = *self.device_gpu(device)?;
        if va_size == 0 || va_base.checked_add(va_size).is_none() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if enable_ats && !self.ats_supported {
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        let handle = self.alloc_handle();
        for slot in self.address_spaces.iter_mut() {
            if slot.is_none() {
                *slot = Some(AddressSpaceSlot {
                    handle,
                    device_handle: device,
                    va_base,
                    va_size,
                    ats_enabled: enable_ats,
                    page_dir_phys: None,
                    page_dir_entries: 0,
                    page_dir_vidmem: false,
                    page_dir_pasid: 0,
                    hw_pde3: 0,
                    hw_pde0: 0,
                    user_client: 0,
                    user_va_space: 0,
                    has_quarantine_overflow: false,
                    has_unstopped_channels: false,
                    unstopped_pdb_phys: 0,
                });
                let (time0_offset, time1_offset) = if g.bar0_vaddr != 0 {
                    // Exact Maxwell–Blackwell NV_USERMODE_TIME_0 / TIME_1 (REA _nv029315rm).
                    let (t0, t1) = usermode_time_bar0_offsets(g.family);
                    (
                        (g.bar0_vaddr + t0 as usize) as *mut u32,
                        (g.bar0_vaddr + t1 as usize) as *mut u32,
                    )
                } else {
                    (ptr::null_mut(), ptr::null_mut())
                };
                let info = UvmGpuAddressSpaceInfo {
                    big_page_size: 64 * 1024,
                    ats_enabled: u8::from(enable_ats),
                    time0_offset,
                    time1_offset,
                    max_subctx_count: match g.family {
                        ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal => 1,
                        _ => 64,
                    },
                    smc_enabled: 0,
                    smc_swizz_id: 0,
                    smc_gpc_count: g.gpc_count,
                };
                return Ok((handle, info));
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceAddressSpaceDestroy` (`nv_uvm_interface.c:322-331`).
    pub fn address_space_destroy(&mut self, va_space: u64) -> NvStatus {
        let mut found_hw_pde3 = None;
        for slot in self.address_spaces.iter_mut() {
            if let Some(s) = *slot {
                if s.handle == va_space {
                    found_hw_pde3 = Some(s.hw_pde3);
                    *slot = None;
                    break;
                }
            }
        }
        let Some(hw_pde3) = found_hw_pde3 else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        // Reclaim live caller allocations belonging to this VA space without dropping any
        // in-place quarantined fallback slots (which are reclaimed or detached separately).
        // Return internal GPU VA for non-hardware-mapped allocations before deleting their
        // records so repeated alloc + VAS-destroy cycles cannot exhaust the internal VA window.
        for idx in 0..self.allocs.len() {
            if let Some(a) = self.allocs[idx] {
                if !a.quarantined && a.va_space_handle == va_space {
                    self.allocs[idx] = None;
                    if !a.hw_mapped && a.gpu_va != 0 && a.length != 0 {
                        self.release_internal_gpu_va(a.gpu_va, a.length);
                    }
                }
            }
        }
        // When no live hardware PDB was programmed (e.g. unit/edu mode), reclaim any
        // quarantined records for this VA space directly; for live hardware, FFI reclaims
        // only after confirmed TLB invalidation or detaches them to GPU teardown.
        if hw_pde3 == 0 {
            self.reclaim_quarantined_allocs_for_vas(va_space);
        }
        // Cascade-destroy TSGs and channels belonging to this VA space.
        for tsg in self.tsgs.iter_mut() {
            if let Some(t) = *tsg {
                if t.va_space_handle == va_space {
                    for ch in self.channels.iter_mut() {
                        if let Some(c) = ch.as_mut() {
                            if c.tsg_handle == t.handle {
                                if c.hw_inst_phys == 0 && !c.teardown_failed {
                                    *ch = None;
                                } else if c.teardown_failed {
                                    c.tsg_handle = 0;
                                }
                            }
                        }
                    }
                    *tsg = None;
                }
            }
        }
        NvStatus::OK
    }

    /// Pre-validates `set_page_directory` arguments and handle existence before mutating hardware.
    pub fn validate_set_page_directory(
        &self,
        va_space: u64,
        phys_address: u64,
        num_entries: u32,
    ) -> Result<(), NvStatus> {
        if phys_address == 0 || num_entries == 0 || (phys_address & 0xfff) != 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if self
            .address_spaces
            .iter()
            .flatten()
            .any(|slot| slot.handle == va_space)
        {
            Ok(())
        } else {
            Err(NV_ERR_INVALID_OBJECT_HANDLE)
        }
    }

    /// `nvUvmInterfaceSetPageDirectory` (`nv_uvm_interface.c:692-712`).
    pub fn set_page_directory(
        &mut self,
        va_space: u64,
        phys_address: u64,
        num_entries: u32,
        vidmem_aperture: bool,
        pasid: u32,
    ) -> Result<u64, NvStatus> {
        if phys_address == 0 || num_entries == 0 || (phys_address & 0xfff) != 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == va_space {
                slot.page_dir_phys = Some(phys_address);
                slot.page_dir_entries = num_entries;
                slot.page_dir_vidmem = vidmem_aperture;
                slot.page_dir_pasid = pasid;
                return Ok(phys_address);
            }
        }
        Err(NV_ERR_INVALID_OBJECT_HANDLE)
    }

    /// `nvUvmInterfaceUnsetPageDirectory` (`nv_uvm_interface.c:714-724`).
    pub fn unset_page_directory(&mut self, va_space: u64) -> NvStatus {
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == va_space {
                slot.page_dir_phys = None;
                slot.page_dir_entries = 0;
                slot.page_dir_vidmem = false;
                slot.page_dir_pasid = 0;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceP2pObjectCreate` (`nv_uvm_interface.c:1291-1310`).
    pub fn p2p_object_create(&mut self, dev1: u64, dev2: u64) -> Result<u32, NvStatus> {
        if dev1 == dev2 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut session = None;
        let mut dev2_ok = false;
        for d in self.devices.iter().flatten() {
            if d.handle == dev1 {
                session = Some(d.session_handle);
            }
            if d.handle == dev2 {
                dev2_ok = true;
            }
        }
        let Some(session_handle) = session else {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        };
        if !dev2_ok {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        let handle = self.alloc_handle() as u32;
        for slot in self.p2p_objects.iter_mut() {
            if slot.is_none() {
                *slot = Some(P2pObjectSlot {
                    handle,
                    session_handle,
                    dev1,
                    dev2,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// Returns `(dev1, dev2)` for a P2P object handle before destruction.
    pub fn p2p_object_devices(&self, session: u64, p2p_handle: u32) -> Option<(u64, u64)> {
        self.p2p_objects
            .iter()
            .flatten()
            .find(|p| p.session_handle == session && p.handle == p2p_handle)
            .map(|p| (p.dev1, p.dev2))
    }

    fn device_in_session(&self, device: u64, session: u64) -> bool {
        self.devices
            .iter()
            .flatten()
            .any(|d| d.handle == device && d.session_handle == session)
    }

    /// Removes and returns `(dev1, dev2)` for the next P2P object referencing `device`,
    /// so callers can release one hardware mailbox reference per object while device IDs
    /// remain live before `device_destroy`.
    pub fn take_p2p_object_for_device(&mut self, device: u64) -> Option<(u64, u64)> {
        for slot in self.p2p_objects.iter_mut() {
            if let Some(p) = *slot {
                if p.dev1 == device || p.dev2 == device {
                    *slot = None;
                    return Some((p.dev1, p.dev2));
                }
            }
        }
        None
    }

    /// Removes and returns `(dev1, dev2)` for the next P2P object belonging to `session`
    /// (either owned by `session` or referencing any device owned by `session`), so callers
    /// can release one hardware mailbox reference per object while device IDs remain live
    /// before `session_destroy`.
    pub fn take_p2p_object_for_session(&mut self, session: u64) -> Option<(u64, u64)> {
        for idx in 0..MAX_UVM_P2P_OBJECTS {
            if let Some(p) = self.p2p_objects[idx] {
                if p.session_handle == session
                    || self.device_in_session(p.dev1, session)
                    || self.device_in_session(p.dev2, session)
                {
                    self.p2p_objects[idx] = None;
                    return Some((p.dev1, p.dev2));
                }
            }
        }
        None
    }

    /// `nvUvmInterfaceP2pObjectDestroy` (`nv_uvm_interface.c:1312-1321`).
    pub fn p2p_object_destroy(&mut self, session: u64, p2p_handle: u32) -> NvStatus {
        for slot in self.p2p_objects.iter_mut() {
            if slot.is_some_and(|p| p.session_handle == session && p.handle == p2p_handle) {
                *slot = None;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceTsgAllocate` (`nv_uvm_interface.c:554-575`).
    pub fn tsg_allocate(
        &mut self,
        va_space: u64,
        params: UvmGpuTsgAllocParams,
    ) -> Result<u64, NvStatus> {
        let Some(vas_slot) = self
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)
            .copied()
        else {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        };
        let gpu_id = self
            .devices
            .iter()
            .flatten()
            .find(|d| d.handle == vas_slot.device_handle)
            .and_then(|d| self.gpus[d.gpu_index])
            .map(|g| g.desc.gpu_id);
        let handle = self.alloc_handle();
        for idx in 0..self.tsgs.len() {
            if self.tsgs[idx].is_some() {
                continue;
            }
            let hw_tsg_id = (32 + idx) as u16;
            let reserved_by_failed_ch = gpu_id.is_some_and(|gid| {
                self.channels
                    .iter()
                    .flatten()
                    .any(|c| c.teardown_failed && c.hw_gpu_id == gid && c.hw_tsg_id == hw_tsg_id)
            });
            if reserved_by_failed_ch {
                continue;
            }
            self.tsgs[idx] = Some(TsgSlot {
                handle,
                va_space_handle: va_space,
                engine_type: params.engine_type,
                engine_index: params.engine_index,
            });
            return Ok(handle);
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceTsgDestroy` (`nv_uvm_interface.c:577-583`).
    pub fn tsg_destroy(&mut self, tsg: u64) -> NvStatus {
        let mut found = false;
        for slot in self.tsgs.iter_mut() {
            if slot.is_some_and(|t| t.handle == tsg) {
                *slot = None;
                found = true;
                break;
            }
        }
        if !found {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        for ch in self.channels.iter_mut() {
            if let Some(c) = ch.as_mut() {
                if c.tsg_handle == tsg {
                    if !c.has_hw_or_uncertain_state() {
                        *ch = None;
                    } else if c.teardown_failed {
                        c.tsg_handle = 0;
                    }
                }
            }
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceChannelAllocate` (`nv_uvm_interface.c:586-609`).
    pub fn channel_allocate(
        &mut self,
        tsg: u64,
        params: UvmGpuChannelAllocParams,
    ) -> Result<u64, NvStatus> {
        if params.num_gp_fifo_entries == 0 || !params.num_gp_fifo_entries.is_power_of_two() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let Some(va_space) = self
            .tsgs
            .iter()
            .flatten()
            .find(|t| t.handle == tsg)
            .map(|t| t.va_space_handle)
        else {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        };
        let gpu_incarnation = self.vas_gpu_incarnation(va_space);
        let handle = self.alloc_handle();
        for slot in self.channels.iter_mut() {
            if slot.is_none() {
                *slot = Some(ChannelSlot {
                    handle,
                    tsg_handle: tsg,
                    num_gp_fifo_entries: params.num_gp_fifo_entries,
                    gpu_incarnation,
                    hw_gpu_bound: false,
                    hw_gpu_id: 0,
                    hw_runlist: 0,
                    hw_tsg_id: 0,
                    hw_chid: 0,
                    hw_inst_phys: 0,
                    hw_userd_phys: 0,
                    hw_gpfifo_va: 0,
                    hw_gpfifo_len: 0,
                    hw_vas_pde3: 0,
                    hw_vas_pde0: 0,
                    teardown_failed: false,
                    permanently_frozen: false,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceChannelDestroy` (`nv_uvm_interface.c:611-617`).
    pub fn channel_destroy(&mut self, channel: u64) -> NvStatus {
        for slot in self.channels.iter_mut() {
            if slot.is_some_and(|c| c.handle == channel) {
                *slot = None;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfacePagingChannelAllocate` (`nv_uvm_interface.c:1480-1513`).
    pub fn paging_channel_allocate(
        &mut self,
        device: u64,
        params: UvmGpuPagingChannelAllocParams,
    ) -> Result<u64, NvStatus> {
        let _ = self.device_gpu(device)?;
        let handle = self.alloc_handle();
        for slot in self.paging_channels.iter_mut() {
            if slot.is_none() {
                *slot = Some(PagingChannelSlot {
                    handle,
                    device_handle: device,
                    engine_index: params.engine_index,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfacePagingChannelDestroy` (`nv_uvm_interface.c:1515-1527`).
    pub fn paging_channel_destroy(&mut self, channel: u64) -> NvStatus {
        for slot in self.paging_channels.iter_mut() {
            if slot.is_some_and(|c| c.handle == channel) {
                *slot = None;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceTogglePrefetchFaults` (`nv_uvm_interface.c:1005-1018`).
    pub fn toggle_prefetch_faults(&mut self, device: u64, enable: bool) -> NvStatus {
        for d in self.devices.iter_mut().flatten() {
            if d.handle == device {
                d.prefetch_faults_enabled = enable;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceReportFatalError` (`nv_uvm_interface.c:1576-1582`).
    pub fn report_fatal_error(&mut self, error: NvStatus) {
        if self.fatal_error == NvStatus::OK && error != NvStatus::OK {
            self.fatal_error = error;
        }
    }

    pub fn fatal_error(&self) -> NvStatus {
        self.fatal_error
    }

    /// `nvUvmInterfaceQueryCopyEnginesCaps` (`nv_uvm_interface.c:637-652`) in-place
    /// so kernel FFI avoids a 512-byte by-value stack return and `memcpy` GOT relocation.
    pub fn query_copy_engines_caps_into(
        &self,
        device: u64,
        caps: &mut UvmGpuCopyEnginesCaps,
    ) -> NvStatus {
        let g = match self.device_gpu(device) {
            Ok(g) => *g,
            Err(st) => return st,
        };
        // GV11B has four LCEs (`rmapi::gpu::ce_all_caps_for_arch`, architecture 0x150) and
        // no NVLink, so none of them is an NVLink P2P engine.
        let integrated_volta = g.gpu_arch == ARCH_VOLTA2;
        let num_ces = match g.family {
            ArchFamily::Maxwell1 | ArchFamily::Maxwell2 => 3,
            ArchFamily::Pascal => 6,
            ArchFamily::Volta if integrated_volta => 4,
            ArchFamily::Volta => 9,
            ArchFamily::Turing => 5,
            ArchFamily::Ampere | ArchFamily::Ada => 10,
            ArchFamily::Hopper
            | ArchFamily::Blackwell1
            | ArchFamily::Blackwell2
            | ArchFamily::Rubin => 10,
        };
        let mut idx = 0usize;
        while idx < caps.copy_engine_caps.len() {
            if idx < num_ces {
                let mut flags = ce_cap_bits::SUPPORTED | ce_cap_bits::SYSMEM | ce_cap_bits::P2P;
                if idx < 2 {
                    flags |= ce_cap_bits::GRCE;
                }
                if idx == 2 {
                    flags |= ce_cap_bits::SYSMEM_READ | ce_cap_bits::SYSMEM_WRITE;
                }
                if idx >= 3
                    && !integrated_volta
                    && matches!(
                        g.family,
                        ArchFamily::Pascal
                            | ArchFamily::Volta
                            | ArchFamily::Ampere
                            | ArchFamily::Hopper
                            | ArchFamily::Blackwell1
                            | ArchFamily::Blackwell2
                            | ArchFamily::Rubin
                    )
                {
                    flags |= ce_cap_bits::NVLINK_P2P;
                }
                caps.copy_engine_caps[idx] = UvmGpuCopyEngineCaps {
                    flags,
                    ce_pce_mask: 1u32 << (idx & 31),
                };
            } else {
                caps.copy_engine_caps[idx] = UvmGpuCopyEngineCaps {
                    flags: 0,
                    ce_pce_mask: 0,
                };
            }
            idx += 1;
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceQueryCopyEnginesCaps` (`nv_uvm_interface.c:637-652`).
    pub fn query_copy_engines_caps(&self, device: u64) -> Result<UvmGpuCopyEnginesCaps, NvStatus> {
        let mut caps = UvmGpuCopyEnginesCaps::default();
        let st = self.query_copy_engines_caps_into(device, &mut caps);
        if st == NvStatus::OK {
            Ok(caps)
        } else {
            Err(st)
        }
    }

    fn alloc_memory_common(
        &mut self,
        va_space: u64,
        length: u64,
        is_vidmem: bool,
        alloc_info: &mut UvmGpuAllocInfo,
    ) -> Result<u64, NvStatus> {
        if length == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if !self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == va_space)
        {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        let align = alloc_info.alignment.max(0x1000);
        if !align.is_power_of_two() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let slot_idx = self
            .allocs
            .iter()
            .position(Option::is_none)
            .ok_or(NV_ERR_INSUFFICIENT_RESOURCES)?;
        let gpu_va = self
            .alloc_internal_gpu_va(length, align)
            .ok_or(NV_ERR_INSUFFICIENT_RESOURCES)?;
        let gpu_incarnation = self.vas_gpu_incarnation(va_space);
        let phys_handle = if alloc_info.h_phys_handle != 0 {
            alloc_info.h_phys_handle
        } else {
            self.alloc_handle() as u32
        };
        self.allocs[slot_idx] = Some(MemoryAllocSlot {
            va_space_handle: va_space,
            gpu_va,
            length,
            is_vidmem,
            hw_mapped: false,
            phys_handle,
            quarantined: false,
            quarantined_gpu_id: 0,
            gpu_incarnation,
            ptes_cleared: false,
            permanently_frozen: false,
        });
        alloc_info.h_phys_handle = phys_handle;
        if alloc_info.b_contiguous_phys_alloc != 0 {
            alloc_info.gpu_phys_offset = gpu_va & 0xffff_ffff;
        }
        Ok(gpu_va)
    }

    /// `nvUvmInterfaceMemoryAllocFB` (`nv_uvm_interface.c:333-353`).
    pub fn memory_alloc_fb(
        &mut self,
        va_space: u64,
        length: u64,
        alloc_info: &mut UvmGpuAllocInfo,
    ) -> Result<u64, NvStatus> {
        self.alloc_memory_common(va_space, length, true, alloc_info)
    }

    /// `nvUvmInterfaceMemoryAllocSys` (`nv_uvm_interface.c:355-375`).
    pub fn memory_alloc_sys(
        &mut self,
        va_space: u64,
        length: u64,
        alloc_info: &mut UvmGpuAllocInfo,
    ) -> Result<u64, NvStatus> {
        self.alloc_memory_common(va_space, length, false, alloc_info)
    }

    /// `nvUvmInterfaceMemoryFree` (`nv_uvm_interface.c:497-506`).
    /// Returns internal GPU VA reservations immediately for unmapped spans (`!hw_mapped`),
    /// while leaving hardware-mapped spans (`hw_mapped`) on the confirmed-unmap path.
    pub fn memory_free(&mut self, va_space: u64, gpu_va: u64) -> NvStatus {
        for idx in 0..self.allocs.len() {
            if let Some(a) = self.allocs[idx] {
                if !a.quarantined && a.va_space_handle == va_space && a.gpu_va == gpu_va {
                    self.allocs[idx] = None;
                    if !a.hw_mapped && a.gpu_va != 0 && a.length != 0 {
                        self.release_internal_gpu_va(a.gpu_va, a.length);
                    }
                    return NvStatus::OK;
                }
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceInitAccessCntrInfo` (`nv_uvm_interface.c:912-932`).
    pub fn init_access_cntr_info(&mut self, device: u64) -> Result<UvmGpuAccessCntrInfo, NvStatus> {
        let g = *self.device_gpu(device)?;
        let (_, _, _, count) =
            arch_uvm_classes_for_chip(g.family, g.gpu_arch, g.gpu_implementation);
        if count == 0 {
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        let handle = self.alloc_handle() as u32;
        for slot in self.access_cntrs.iter_mut() {
            if slot.is_none() {
                *slot = Some(AccessCntrSlot {
                    handle,
                    device_handle: device,
                    enabled: false,
                    granularity: 0,
                    threshold: 0,
                });
                return Ok(UvmGpuAccessCntrInfo {
                    access_cntr_buffer_get: ptr::null_mut(),
                    access_cntr_buffer_put: ptr::null_mut(),
                    access_cntr_buffer_full: ptr::null_mut(),
                    hub_intr: ptr::null_mut(),
                    hub_intr_en_set: ptr::null_mut(),
                    hub_intr_en_clear: ptr::null_mut(),
                    access_counter_mask: 1,
                    buffer_address: ptr::null_mut(),
                    buffer_size: 16 * 1024,
                    access_cntr_buffer_handle: handle,
                });
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceDestroyAccessCntrInfo` (`nv_uvm_interface.c:1020-1033`).
    pub fn destroy_access_cntr_info(&mut self, device: u64, handle: u32) -> NvStatus {
        for slot in self.access_cntrs.iter_mut() {
            if slot.is_some_and(|c| c.device_handle == device && c.handle == handle) {
                *slot = None;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceEnableAccessCntr` (`nv_uvm_interface.c:934-954`).
    pub fn enable_access_cntr(
        &mut self,
        device: u64,
        handle: u32,
        config: UvmGpuAccessCntrConfig,
    ) -> NvStatus {
        for slot in self.access_cntrs.iter_mut().flatten() {
            if slot.device_handle == device && slot.handle == handle {
                slot.enabled = true;
                slot.granularity = config.granularity;
                slot.threshold = config.threshold;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceDisableAccessCntr` (`nv_uvm_interface.c:1035-1048`).
    pub fn disable_access_cntr(&mut self, device: u64, handle: u32) -> NvStatus {
        for slot in self.access_cntrs.iter_mut().flatten() {
            if slot.device_handle == device && slot.handle == handle {
                slot.enabled = false;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceFlushReplayableFaultBuffer` (`nv_uvm_interface.c:990-1003`).
    pub fn flush_replayable_fault_buffer(&self, device: u64) -> NvStatus {
        match self.device_gpu(device) {
            Ok(_) => NvStatus::OK,
            Err(e) => e,
        }
    }

    /// `nvUvmInterfaceHasPendingNonReplayableFaults` (`nv_uvm_interface.c:970-988`).
    pub fn has_pending_non_replayable_faults(&self, device: u64) -> Result<bool, NvStatus> {
        let _ = self.device_gpu(device)?;
        Ok(false)
    }

    /// `nvUvmInterfaceServiceDeviceInterruptsRM` (`nv_uvm_interface.c:674-690`).
    pub fn service_device_interrupts_rm(&self, device: u64) -> NvStatus {
        match self.device_gpu(device) {
            Ok(_) => NvStatus::OK,
            Err(e) => e,
        }
    }

    /// `nvUvmInterfaceDupAddressSpace` (`nv_uvm_interface.c:268-292`).
    pub fn dup_address_space(
        &mut self,
        device: u64,
        user_client: u32,
        user_va_space: u32,
    ) -> Result<(u64, UvmGpuAddressSpaceInfo), NvStatus> {
        if user_client == 0 || user_va_space == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let (handle, info) = self.address_space_create(device, 0, 1u64 << 49, false)?;
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == handle {
                slot.user_client = user_client;
                slot.user_va_space = user_va_space;
                break;
            }
        }
        Ok((handle, info))
    }

    /// Sets the PMA physical VRAM allocation cursor base (used on live hardware to keep
    /// PMA page tables cleanly disjoint from RM user VRAM allocations).
    pub fn set_pma_base(&mut self, base: u64) {
        if self.pma_next_phys < base {
            self.pma_next_phys = base;
        }
        for gpu in self.gpus.iter_mut().flatten() {
            if gpu.pma_next_phys < base {
                gpu.pma_next_phys = base;
            }
        }
    }

    /// Sets the PMA physical VRAM allocation cursor base for one specific GPU (by UUID),
    /// allowing 16 GiB and 32 GiB GPUs to keep PMA allocations within their own VRAM.
    pub fn set_gpu_pma_base(&mut self, uuid: &[u8; 16], base: u64) {
        if let Some(idx) = self.find_gpu_index(uuid) {
            if let Some(gpu) = self.gpus[idx].as_mut() {
                if gpu.pma_next_phys < base {
                    gpu.pma_next_phys = base;
                }
            }
        }
    }

    /// Returns `(user_client, user_va_space)` for a duped user VA space, or `None` for
    /// UVM-internal VA spaces.
    pub fn vas_user_handles(&self, va_space: u64) -> Option<(u32, u32)> {
        let s = self
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)?;
        if s.user_client != 0 && s.user_va_space != 0 {
            Some((s.user_client, s.user_va_space))
        } else {
            None
        }
    }

    /// Returns `(device_handle, user_client, user_object)` for a duped RM memory handle.
    pub fn duped_handle_info(&self, duped_handle: u32) -> Option<(u64, u32, u32)> {
        self.duped_handles
            .iter()
            .flatten()
            .find(|h| h.handle == duped_handle)
            .map(|h| (h.device_handle, h.user_client, h.user_object))
    }

    /// Returns `(va_space_handle, user_client, user_channel)` for a retained user channel.
    pub fn retained_channel_info(&self, retained_channel: u64) -> Option<(u64, u32, u32)> {
        self.retained_channels
            .iter()
            .flatten()
            .find(|c| c.handle == retained_channel)
            .map(|c| (c.va_space_handle, c.user_client, c.user_channel))
    }

    /// Returns the 16-byte GPU UUID for a UVM device handle.
    pub fn device_uuid(&self, device: u64) -> Option<[u8; 16]> {
        self.device_gpu(device).ok().map(|g| g.uuid)
    }

    /// Returns the authoritative 16-byte GPU UUID and attachment incarnation for a live UVM
    /// device handle.
    pub fn device_gpu_identity(&self, device: u64) -> Option<([u8; 16], u64)> {
        let dev = self.devices.iter().flatten().find(|d| d.handle == device)?;
        let g = self.gpus.get(dev.gpu_index)?.as_ref()?;
        Some((g.desc.uuid, dev.gpu_incarnation))
    }

    /// Returns the authoritative 16-byte GPU UUID for a live UVM VA space handle.
    pub fn vas_gpu_uuid(&self, va_space: u64) -> Option<[u8; 16]> {
        self.vas_gpu_identity(va_space).map(|(uuid, _)| uuid)
    }

    /// Returns the authoritative `(gpu_uuid, attachment_incarnation)` for a live UVM VA space.
    pub fn vas_gpu_identity(&self, va_space: u64) -> Option<([u8; 16], u64)> {
        let vas = self
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)?;
        self.device_gpu_identity(vas.device_handle)
    }

    /// Returns the authoritative 16-byte GPU UUID for a live UVM TSG handle.
    pub fn tsg_gpu_uuid(&self, tsg: u64) -> Option<[u8; 16]> {
        self.tsg_gpu_identity(tsg).map(|(uuid, _)| uuid)
    }

    /// Returns the authoritative `(gpu_uuid, attachment_incarnation)` for a live UVM TSG.
    pub fn tsg_gpu_identity(&self, tsg: u64) -> Option<([u8; 16], u64)> {
        let t = self.tsgs.iter().flatten().find(|t| t.handle == tsg)?;
        self.vas_gpu_identity(t.va_space_handle)
    }

    /// Returns the currently registered attachment incarnation for `uuid` (0 if unprobed/unknown).
    pub fn gpu_incarnation_for_uuid(&self, uuid: &[u8; 16]) -> u64 {
        self.find_gpu_index(uuid)
            .and_then(|i| self.gpus[i].as_ref())
            .map_or(0, |g| g.desc.incarnation)
    }

    /// Returns the 16-byte GPU UUID for the most recently probed GPU at `gpu_id`,
    /// never allowing an older historical descriptor at the same BDF to override it.
    pub fn gpu_uuid_by_id(&self, gpu_id: u32) -> Option<[u8; 16]> {
        self.gpus
            .iter()
            .flatten()
            .filter(|g| g.desc.gpu_id == gpu_id)
            .max_by_key(|g| g.probe_epoch)
            .map(|g| g.desc.uuid)
    }

    /// Returns the 16-byte GPU UUID registered for the exact PCI attachment
    /// `(gpu_id, pci_dev_cookie)` (highest `probe_epoch`).
    pub fn gpu_uuid_for_pci(&self, gpu_id: u32, pci_dev_cookie: usize) -> Option<[u8; 16]> {
        if pci_dev_cookie == 0 {
            return None;
        }
        self.gpus
            .iter()
            .flatten()
            .filter(|g| g.desc.gpu_id == gpu_id && g.desc.pci_dev_cookie == pci_dev_cookie)
            .max_by_key(|g| g.probe_epoch)
            .map(|g| g.desc.uuid)
    }

    /// `nvUvmInterfaceDupAllocation` (`nv_uvm_interface.c:726-750`).
    pub fn dup_allocation(
        &mut self,
        src_va_space: u64,
        src_address: u64,
        dst_va_space: u64,
        dst_va_alignment: u64,
    ) -> Result<u64, NvStatus> {
        let src = self
            .allocs
            .iter()
            .flatten()
            .find(|a| {
                !a.quarantined && a.va_space_handle == src_va_space && a.gpu_va == src_address
            })
            .copied()
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 4096,
            alignment: dst_va_alignment.max(4096),
            b_contiguous_phys_alloc: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: src.phys_handle,
            b_unprotected: 0,
        };
        self.alloc_memory_common(dst_va_space, src.length, src.is_vidmem, &mut info)
    }

    /// `nvUvmInterfaceDupMemory` (`nv_uvm_interface.c:752-777`).
    pub fn dup_memory(
        &mut self,
        device: u64,
        user_client: u32,
        user_memory: u32,
    ) -> Result<u32, NvStatus> {
        let _ = self.device_gpu(device)?;
        if user_client == 0 || user_memory == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let handle = self.alloc_handle() as u32;
        for slot in self.duped_handles.iter_mut() {
            if slot.is_none() {
                *slot = Some(DupedHandleSlot {
                    handle,
                    device_handle: device,
                    user_client,
                    user_object: user_memory,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceFreeDupedHandle` (`nv_uvm_interface.c:779-792`).
    pub fn free_duped_handle(&mut self, device: u64, duped_handle: u32) -> NvStatus {
        for slot in self.duped_handles.iter_mut() {
            if slot.is_some_and(|h| h.device_handle == device && h.handle == duped_handle) {
                *slot = None;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceMemoryCpuMap` (`nv_uvm_interface.c:524-543`).
    pub fn memory_cpu_map(&self, va_space: u64, gpu_va: u64, length: u64) -> Result<u64, NvStatus> {
        if length == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let alloc = self
            .allocs
            .iter()
            .flatten()
            .find(|a| !a.quarantined && a.va_space_handle == va_space && a.gpu_va == gpu_va)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        if length > alloc.length {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        Ok(gpu_va)
    }

    /// `nvUvmInterfaceMemoryCpuUnMap` (`nv_uvm_interface.c:545-552`).
    pub fn memory_cpu_unmap(&self, va_space: u64, _cpu_ptr: u64) -> NvStatus {
        if self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == va_space)
        {
            NvStatus::OK
        } else {
            NV_ERR_INVALID_OBJECT_HANDLE
        }
    }

    /// `nvUvmInterfaceRetainChannel` (`nv_uvm_interface.c:1375-1399`).
    pub fn retain_channel(
        &mut self,
        va_space: u64,
        user_client: u32,
        user_channel: u32,
    ) -> Result<u64, NvStatus> {
        if user_client == 0 || user_channel == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if !self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == va_space)
        {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        let handle = self.alloc_handle();
        for slot in self.retained_channels.iter_mut() {
            if slot.is_none() {
                *slot = Some(RetainedChannelSlot {
                    handle,
                    va_space_handle: va_space,
                    user_client,
                    user_channel,
                    stopped: false,
                    bound_resources: 0,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceBindChannelResources` (`nv_uvm_interface.c:1401-1419`).
    pub fn bind_channel_resources(&mut self, retained_channel: u64, count: u32) -> NvStatus {
        for slot in self.retained_channels.iter_mut().flatten() {
            if slot.handle == retained_channel {
                slot.bound_resources = count;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceStopChannel` (`nv_uvm_interface.c:1431-1439`).
    pub fn stop_channel(&mut self, retained_channel: u64, _immediate: bool) -> NvStatus {
        for slot in self.retained_channels.iter_mut().flatten() {
            if slot.handle == retained_channel {
                slot.stopped = true;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceReleaseChannel` (`nv_uvm_interface.c:1421-1429`).
    pub fn release_channel(&mut self, retained_channel: u64) -> NvStatus {
        for slot in self.retained_channels.iter_mut() {
            if slot.is_some_and(|c| c.handle == retained_channel) {
                *slot = None;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfacePagingChannelsMap` (`nv_uvm_interface.c:1529-1550`).
    pub fn paging_channels_map(
        &self,
        src_va_space: u64,
        src_address: u64,
        device: u64,
    ) -> Result<u64, NvStatus> {
        let _ = self.device_gpu(device)?;
        if !self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == src_va_space)
        {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        Ok(src_address)
    }

    /// `nvUvmInterfacePagingChannelsUnmap` (`nv_uvm_interface.c:1552-1563`).
    pub fn paging_channels_unmap(&self, src_va_space: u64, device: u64) -> NvStatus {
        if self.device_gpu(device).is_err() {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        if self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == src_va_space)
        {
            NvStatus::OK
        } else {
            NV_ERR_INVALID_OBJECT_HANDLE
        }
    }

    /// `nvUvmInterfacePagingChannelPushStream` (`nv_uvm_interface.c:1565-1574`).
    pub fn paging_channel_push_stream(&self, channel: u64, method_stream: &[u8]) -> NvStatus {
        if method_stream.is_empty() || (method_stream.len() & 3) != 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if self
            .paging_channels
            .iter()
            .flatten()
            .any(|c| c.handle == channel)
        {
            NvStatus::OK
        } else {
            NV_ERR_INVALID_OBJECT_HANDLE
        }
    }

    /// `nvUvmInterfaceReportNonReplayableFault` (`nv_uvm_interface.c:1467-1478`).
    pub fn report_non_replayable_fault(&self, device: u64) -> NvStatus {
        match self.device_gpu(device) {
            Ok(_) => NvStatus::OK,
            Err(e) => e,
        }
    }

    /// `nvUvmInterfaceGetNonReplayableFaults` (`nv_uvm_interface.c:965-969`).
    pub fn get_non_replayable_faults(&self, device: u64) -> Result<u32, NvStatus> {
        let _ = self.device_gpu(device)?;
        Ok(0)
    }

    /// `nvUvmInterfaceGetPmaObject` (`nv_uvm_interface.c:400-418`).
    pub fn get_pma_object(&self, device: u64) -> Result<u64, NvStatus> {
        let _ = self.device_gpu(device)?;
        Ok(device)
    }

    /// `nvUvmInterfacePmaRegisterEvictionCallbacks` (`nv_uvm_interface.c:420-438`).
    pub fn pma_register_eviction_callbacks(&mut self, cookie: usize) -> NvStatus {
        if cookie == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        self.pma_eviction_cookie = cookie;
        NvStatus::OK
    }

    /// `nvUvmInterfacePmaUnregisterEvictionCallbacks` (`nv_uvm_interface.c:440-448`).
    pub fn pma_unregister_eviction_callbacks(&mut self) {
        self.pma_eviction_cookie = 0;
    }

    /// `nvUvmInterfaceInitFaultInfo` (`nv_uvm_interface.c:849-910`).
    pub fn init_fault_info(&mut self, device: u64) -> Result<(u32, u32), NvStatus> {
        let g = *self.device_gpu(device)?;
        if matches!(g.family, ArchFamily::Maxwell1 | ArchFamily::Maxwell2) {
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        if self
            .fault_infos
            .iter()
            .flatten()
            .any(|f| f.device_handle == device)
        {
            return Err(NV_ERR_IN_USE);
        }
        for slot in self.fault_infos.iter_mut() {
            if slot.is_none() {
                let rep = if g.fault_ring_size != 0 {
                    g.fault_ring_size
                } else {
                    64 * 1024
                };
                let non_rep = 16 * 1024;
                *slot = Some(FaultInfoSlot {
                    device_handle: device,
                    replayable_buffer_size: rep,
                    non_replayable_buffer_size: non_rep,
                });
                return Ok((rep, non_rep));
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// Returns `(bar0_vaddr, fault_ring_cpu, fault_buffer_handle)` for a live device.
    pub fn device_live_fault_backing(&self, device: u64) -> Result<(usize, usize, u32), NvStatus> {
        let g = self.device_gpu(device)?;
        Ok((
            g.bar0_vaddr,
            g.fault_ring_cpu,
            (device as u32) | 0x4600_0000,
        ))
    }

    /// Returns `(gpu_id, bar0_vaddr)` for a live probed hardware device (including live
    /// GPU ID `0`), returning `None` for unprobed synthetic descriptors (`!live_probe && gpu_id == 0`).
    pub fn device_hw_ids(&self, device: u64) -> Option<(u32, usize)> {
        let g = self.device_gpu(device).ok()?;
        if !g.live_probe && g.gpu_id == 0 {
            return None;
        }
        Some((g.gpu_id, g.bar0_vaddr))
    }

    /// Associates a live GV100 V2 page directory `(pde3, pde0)` with a UVM VA space.
    pub fn set_vas_hw_pdb(&mut self, va_space: u64, pde3: u64, pde0: u64) {
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == va_space {
                slot.hw_pde3 = pde3;
                slot.hw_pde0 = pde0;
                return;
            }
        }
    }

    /// Returns `(gpu_id, bar0_vaddr, hw_pde3, hw_pde0)` for a UVM VA space.
    pub fn vas_hw_info(&self, va_space: u64) -> Option<(u32, usize, u64, u64)> {
        let vas = self
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)?;
        let (gpu_id, bar0) = self.device_hw_ids(vas.device_handle)?;
        Some((gpu_id, bar0, vas.hw_pde3, vas.hw_pde0))
    }

    /// Returns the attachment incarnation captured on the device owning `va_space` (`0` if none).
    fn vas_gpu_incarnation(&self, va_space: u64) -> u64 {
        self.address_spaces
            .iter()
            .flatten()
            .find(|v| v.handle == va_space)
            .and_then(|v| {
                self.devices
                    .iter()
                    .flatten()
                    .find(|d| d.handle == v.device_handle)
            })
            .map_or(0, |d| d.gpu_incarnation)
    }

    #[inline]
    fn incarnation_matches_freeze(rec_inc: u64, freeze_inc: u64) -> bool {
        incarnation_matches_freeze(rec_inc, freeze_inc)
    }

    /// Moves a failed sysmem allocation whose GPU rollback was unconfirmed (`0x65`) out of
    /// `self.allocs` and into `self.quarantined_allocs` so caller-visible slots are not leaked.
    /// If `self.quarantined_allocs` is full, keeps the existing record in `self.allocs` marked
    /// `quarantined = true` (never removing it untracked) and returns `false` so the caller can
    /// also flag quarantine overflow on `va_space`.
    pub fn quarantine_memory_alloc(
        &mut self,
        va_space: u64,
        gpu_va: u64,
        gpu_id: u32,
        ptes_cleared: bool,
    ) -> bool {
        let vas_inc = self.vas_gpu_incarnation(va_space);
        let alloc_idx = self.allocs.iter().position(|slot| {
            slot.is_some_and(|a| {
                !a.quarantined && a.va_space_handle == va_space && a.gpu_va == gpu_va
            })
        });
        let q_idx = self.quarantined_allocs.iter().position(Option::is_none);
        if let Some(qi) = q_idx {
            let (length, gpu_incarnation, permanently_frozen) = alloc_idx
                .and_then(|ai| self.allocs[ai].take())
                .map_or((0, vas_inc, false), |a| {
                    let inc = if a.gpu_incarnation != 0 {
                        a.gpu_incarnation
                    } else {
                        vas_inc
                    };
                    (a.length, inc, a.permanently_frozen)
                });
            self.quarantined_allocs[qi] = Some(QuarantinedAllocSlot {
                va_space_handle: va_space,
                gpu_id,
                gpu_incarnation,
                gpu_va,
                length,
                ptes_cleared,
                permanently_frozen,
            });
            return true;
        }
        // Quarantine table full: retain the mapping in-place inside `self.allocs` so VAS/GPU
        // teardown still discovers it and never mistakes a missing record for clean teardown.
        if let Some(ai) = alloc_idx {
            if let Some(a) = self.allocs[ai].as_mut() {
                a.quarantined = true;
                a.quarantined_gpu_id = gpu_id;
                if a.gpu_incarnation == 0 {
                    a.gpu_incarnation = vas_inc;
                }
                a.ptes_cleared = ptes_cleared;
            }
        }
        false
    }

    /// Flags `va_space` as having experienced quarantine-table overflow so teardown will not
    /// reclaim backing via a flush-only path.
    pub fn mark_vas_quarantine_overflow(&mut self, va_space: u64) {
        if va_space == 0 {
            return;
        }
        for vas in self.address_spaces.iter_mut().flatten() {
            if vas.handle == va_space {
                vas.has_quarantine_overflow = true;
                return;
            }
        }
    }

    /// Marks `va_space` as having unstopped channels whose stop could not be confirmed.
    pub fn mark_vas_unstopped_channels(&mut self, va_space: u64) {
        if va_space == 0 {
            return;
        }
        for vas in self.address_spaces.iter_mut().flatten() {
            if vas.handle == va_space {
                vas.has_unstopped_channels = true;
                return;
            }
        }
    }

    /// Returns `true` when `va_space` has unstopped channels recorded by a failed root switch.
    pub fn vas_has_unstopped_channels(&self, va_space: u64) -> bool {
        va_space != 0
            && self
                .address_spaces
                .iter()
                .flatten()
                .any(|s| s.handle == va_space && s.has_unstopped_channels)
    }

    /// Returns any candidate PDB physical address pinned on `va_space` by `FailedChannelsUnstopped`.
    pub fn vas_unstopped_pdb_phys(&self, va_space: u64) -> u64 {
        if va_space == 0 {
            return 0;
        }
        self.address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)
            .map_or(0, |s| s.unstopped_pdb_phys)
    }

    /// Quarantines a candidate page-directory root `[phys_address .. phys_address + bytes)`
    /// that was already installed on an unstopped channel during a failed
    /// `nvUvmInterfaceSetPageDirectory` (`FailedChannelsUnstopped { new_pdb_installed: true }`).
    /// Updates `hw_pde3` and live channel `hw_vas_pde3` to `phys_address`, quarantines any
    /// overlapping RM allocation records, and records the physical range in `quarantined_pdbs`
    /// so PMA cannot reuse it until channels are confirmed stopped or GPU quiescence completes.
    pub fn quarantine_unstopped_pdb(
        &mut self,
        va_space: u64,
        gpu_id: u32,
        phys_address: u64,
        bytes: u64,
    ) -> bool {
        if va_space == 0 || phys_address == 0 || bytes == 0 {
            return false;
        }
        self.set_vas_hw_pde3(va_space, phys_address);
        for vas in self.address_spaces.iter_mut().flatten() {
            if vas.handle == va_space {
                vas.has_unstopped_channels = true;
                vas.unstopped_pdb_phys = phys_address;
                break;
            }
        }
        // Quarantine any live allocation in `va_space` whose GPU VA or contiguous phys offset
        // overlaps `[phys_address .. phys_address + bytes)` so `memory_free` retains its backing.
        let end = phys_address.saturating_add(bytes);
        let mut idx = 0usize;
        while idx < MAX_UVM_ALLOCS {
            let hit = self.allocs[idx].filter(|a| {
                if a.quarantined || a.va_space_handle != va_space {
                    return false;
                }
                let va_end = a.gpu_va.saturating_add(a.length);
                let low = a.gpu_va & 0xffff_ffff;
                let low_end = low.saturating_add(a.length);
                (a.gpu_va < end && phys_address < va_end) || (low < end && phys_address < low_end)
            });
            if let Some(a) = hit {
                if !self.quarantine_memory_alloc(va_space, a.gpu_va, gpu_id, false) {
                    self.mark_vas_quarantine_overflow(va_space);
                }
            }
            idx += 1;
        }
        // Record or merge the physical range in `quarantined_pdbs`.
        let gpu_incarnation = self.vas_gpu_incarnation(va_space);
        for slot in self.quarantined_pdbs.iter_mut().flatten() {
            if !slot.permanently_frozen
                && slot.gpu_id == gpu_id
                && slot.gpu_incarnation == gpu_incarnation
                && slot.phys_address == phys_address
            {
                slot.va_space_handle = va_space;
                slot.bytes = slot.bytes.max(bytes);
                return true;
            }
        }
        for slot in self.quarantined_pdbs.iter_mut() {
            if slot.is_none() {
                *slot = Some(QuarantinedPdbSlot {
                    va_space_handle: va_space,
                    gpu_id,
                    gpu_incarnation,
                    phys_address,
                    bytes,
                    permanently_frozen: false,
                });
                return true;
            }
        }
        // Table overflow: fail closed on PMA allocations for this GPU incarnation until quiescence.
        self.mark_vas_quarantine_overflow(va_space);
        for gpu_idx in 0..MAX_UVM_GPUS {
            if self.gpus[gpu_idx]
                .as_ref()
                .is_some_and(|g| g.desc.gpu_id == gpu_id)
            {
                self.pma_overflows[gpu_idx].record(gpu_incarnation);
            }
        }
        false
    }

    /// Releases unstopped-PDB quarantine records belonging to `va_space` (excluding `keep_phys`
    /// if non-zero) once affected channels are confirmed stopped/switched and TLB-flushed.
    pub fn release_vas_unstopped_pdb(&mut self, va_space: u64, keep_phys: u64) {
        if va_space == 0 {
            return;
        }
        let mut removed_gpu_id: Option<u32> = None;
        for slot in self.quarantined_pdbs.iter_mut() {
            if let Some(q) = *slot {
                if !q.permanently_frozen
                    && q.va_space_handle == va_space
                    && (keep_phys == 0 || q.phys_address != keep_phys)
                {
                    removed_gpu_id = Some(q.gpu_id);
                    *slot = None;
                }
            }
        }
        for vas in self.address_spaces.iter_mut().flatten() {
            if vas.handle == va_space {
                vas.has_unstopped_channels = false;
                vas.unstopped_pdb_phys = 0;
            }
        }
        if let Some(gpu_id) = removed_gpu_id {
            for gpu_idx in 0..MAX_UVM_GPUS {
                if self.gpus[gpu_idx]
                    .as_ref()
                    .is_some_and(|g| g.desc.gpu_id == gpu_id)
                {
                    let mut next_phys = self.gpus[gpu_idx].as_ref().unwrap().pma_next_phys;
                    Self::reclaim_pma_quarantined_pool(
                        &mut self.pma_free_extents[gpu_idx],
                        &mut self.pma_quarantined_extents[gpu_idx],
                        &self.quarantined_pdbs,
                        &self.pma_overflows[gpu_idx],
                        gpu_id,
                        &mut next_phys,
                        false,
                    );
                    self.gpus[gpu_idx].as_mut().unwrap().pma_next_phys = next_phys;
                }
            }
        }
    }

    /// Detaches any `va_space`-scoped unstopped-PDB quarantine records to GPU-level retention
    /// so they remain pinned until confirmed GPU quiescence.
    pub fn detach_quarantined_pdbs_for_vas(&mut self, va_space: u64) {
        if va_space == 0 {
            return;
        }
        for slot in self.quarantined_pdbs.iter_mut().flatten() {
            if slot.va_space_handle == va_space {
                slot.va_space_handle = 0;
            }
        }
        for vas in self.address_spaces.iter_mut().flatten() {
            if vas.handle == va_space {
                vas.has_unstopped_channels = false;
                vas.unstopped_pdb_phys = 0;
            }
        }
    }

    pub fn has_quarantined_allocs_for_vas(&self, va_space: u64) -> bool {
        if va_space == 0 {
            return false;
        }
        self.quarantined_allocs
            .iter()
            .flatten()
            .any(|q| q.va_space_handle == va_space)
            || self
                .allocs
                .iter()
                .flatten()
                .any(|a| a.quarantined && a.va_space_handle == va_space)
            || self
                .address_spaces
                .iter()
                .flatten()
                .any(|s| s.handle == va_space && s.has_quarantine_overflow)
    }

    /// Returns `true` only when every quarantined allocation on `va_space` confirmed all PTE
    /// clears during its original rollback (and no quarantine overflow occurred), making a
    /// TLB-flush-only retry sufficient to reclaim host backing.
    pub fn vas_quarantined_ptes_all_cleared(&self, va_space: u64) -> bool {
        if va_space == 0 {
            return false;
        }
        if self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == va_space && s.has_quarantine_overflow)
        {
            return false;
        }
        self.quarantined_allocs
            .iter()
            .flatten()
            .filter(|q| q.va_space_handle == va_space)
            .all(|q| q.ptes_cleared && !q.permanently_frozen)
            && self
                .allocs
                .iter()
                .flatten()
                .filter(|a| a.quarantined && a.va_space_handle == va_space)
                .all(|a| a.ptes_cleared && !a.permanently_frozen)
    }

    /// Returns `true` when the live allocation `(va_space, gpu_va)` belongs to a frozen prior
    /// PCI incarnation and must never touch replacement hardware or release backing.
    pub fn is_live_alloc_frozen(&self, va_space: u64, gpu_va: u64) -> bool {
        self.allocs.iter().flatten().any(|a| {
            !a.quarantined
                && a.va_space_handle == va_space
                && a.gpu_va == gpu_va
                && a.permanently_frozen
        })
    }

    /// Returns `(gpu_id, gpu_incarnation)` for a live allocation `(va_space, gpu_va)`.
    pub fn live_alloc_gpu_incarnation(&self, va_space: u64, gpu_va: u64) -> Option<(u32, u64)> {
        let alloc = self
            .allocs
            .iter()
            .flatten()
            .find(|a| !a.quarantined && a.va_space_handle == va_space && a.gpu_va == gpu_va)?;
        let (gpu_id, _, _, _) = self.vas_hw_info(va_space)?;
        let inc = if alloc.gpu_incarnation != 0 {
            alloc.gpu_incarnation
        } else {
            self.vas_gpu_incarnation(va_space)
        };
        Some((gpu_id, inc))
    }

    /// Marks a live allocation as having installed hardware PTEs in its VA space.
    pub fn mark_alloc_hw_mapped(&mut self, va_space: u64, gpu_va: u64) {
        for slot in self.allocs.iter_mut().flatten() {
            if !slot.quarantined && slot.va_space_handle == va_space && slot.gpu_va == gpu_va {
                slot.hw_mapped = true;
                return;
            }
        }
    }

    /// Returns `(gpu_id, hw_pde3, hw_pde0, length, hw_mapped)` for a live allocation.
    pub fn live_alloc_hw_info(
        &self,
        va_space: u64,
        gpu_va: u64,
    ) -> Option<(u32, u64, u64, u64, bool)> {
        let alloc = self
            .allocs
            .iter()
            .flatten()
            .find(|a| !a.quarantined && a.va_space_handle == va_space && a.gpu_va == gpu_va)?;
        let (gpu_id, _, pde3, pde0) = self.vas_hw_info(va_space).unwrap_or((0, 0, 0, 0));
        Some((gpu_id, pde3, pde0, alloc.length, alloc.hw_mapped))
    }

    /// Returns the next live hardware-mapped allocation's GPU VA in `va_space`.
    pub fn next_live_hw_mapped_alloc_in_vas(&self, va_space: u64) -> Option<u64> {
        self.allocs
            .iter()
            .flatten()
            .find(|a| !a.quarantined && a.hw_mapped && a.va_space_handle == va_space)
            .map(|a| a.gpu_va)
    }

    /// Returns the next live VA space handle owned by `device`.
    pub fn next_vas_in_device(&self, device: u64) -> Option<u64> {
        self.address_spaces
            .iter()
            .flatten()
            .find(|v| v.device_handle == device)
            .map(|v| v.handle)
    }

    /// Returns the next live VA space handle owned by any device in `session`.
    pub fn next_vas_in_session(&self, session: u64) -> Option<u64> {
        for dev in self.devices.iter().flatten() {
            if dev.session_handle == session {
                if let Some(vas) = self.next_vas_in_device(dev.handle) {
                    return Some(vas);
                }
            }
        }
        None
    }

    /// Returns `true` when both parent-teardown VAS notification queues have at least one free
    /// slot so tearing down another VA space is guaranteed not to drop a notification.
    pub fn has_vas_queue_space(&self) -> bool {
        self.reclaimed_vas_queue.contains(&0) && self.unconfirmed_vas_queue.contains(&0)
    }

    /// Queues a VA space handle whose cleanup/TLB invalidation was confirmed so the C bridge
    /// can drain its quarantined and live host backing after parent device/session destroy.
    /// Returns `false` if the queue is full.
    pub fn push_reclaimed_vas(&mut self, va_space: u64) -> bool {
        if va_space == 0 || self.reclaimed_vas_queue.contains(&va_space) {
            return true;
        }
        for slot in self.reclaimed_vas_queue.iter_mut() {
            if *slot == 0 {
                *slot = va_space;
                return true;
            }
        }
        false
    }

    pub fn pop_reclaimed_vas(&mut self) -> u64 {
        for slot in self.reclaimed_vas_queue.iter_mut() {
            if *slot != 0 {
                let vas = *slot;
                *slot = 0;
                return vas;
            }
        }
        0
    }

    /// Queues a VA space handle whose cleanup was unconfirmed during parent destroy so the
    /// C bridge moves its `g_bridge_mems` entries to quarantine without freeing live pages.
    /// Returns `false` if the queue is full.
    pub fn push_unconfirmed_vas(&mut self, va_space: u64) -> bool {
        if va_space == 0 || self.unconfirmed_vas_queue.contains(&va_space) {
            return true;
        }
        for slot in self.unconfirmed_vas_queue.iter_mut() {
            if *slot == 0 {
                *slot = va_space;
                return true;
            }
        }
        false
    }

    pub fn pop_unconfirmed_vas(&mut self) -> u64 {
        for slot in self.unconfirmed_vas_queue.iter_mut() {
            if *slot != 0 {
                let vas = *slot;
                *slot = 0;
                return vas;
            }
        }
        0
    }

    pub fn reclaim_quarantined_allocs_for_vas(&mut self, va_space: u64) {
        if va_space == 0 {
            return;
        }
        for idx in 0..MAX_UVM_QUARANTINED_ALLOCS {
            if let Some(q) = self.quarantined_allocs[idx] {
                if !q.permanently_frozen && q.va_space_handle == va_space {
                    self.release_internal_gpu_va(q.gpu_va, q.length);
                    self.quarantined_allocs[idx] = None;
                }
            }
        }
        for idx in 0..MAX_UVM_ALLOCS {
            if let Some(a) = self.allocs[idx] {
                if a.quarantined && !a.permanently_frozen && a.va_space_handle == va_space {
                    self.release_internal_gpu_va(a.gpu_va, a.length);
                    self.allocs[idx] = None;
                }
            }
        }
        for vas in self.address_spaces.iter_mut().flatten() {
            if vas.handle == va_space {
                vas.has_quarantine_overflow = false;
            }
        }
    }

    pub fn detach_quarantined_allocs_for_vas(&mut self, va_space: u64) {
        if va_space == 0 {
            return;
        }
        for slot in self.quarantined_allocs.iter_mut().flatten() {
            if slot.va_space_handle == va_space {
                slot.va_space_handle = 0;
            }
        }
        for slot in self.allocs.iter_mut().flatten() {
            if slot.quarantined && slot.va_space_handle == va_space {
                slot.va_space_handle = 0;
            }
        }
        for vas in self.address_spaces.iter_mut().flatten() {
            if vas.handle == va_space {
                vas.has_quarantine_overflow = false;
            }
        }
    }

    /// Permanently freezes currently quarantined and live UVM registry records belonging to
    /// `(gpu_id, <= incarnation)` (in-place, zero allocation) so a later replacement
    /// incarnation's quiescence cannot release VA ranges, PDBs, PMA extents, or
    /// teardown-failed channel GPFIFO ranges owned by an unconfirmed prior incarnation, while
    /// leaving newer incarnations' entries reclaimable.
    pub fn freeze_quarantined_for_gpu(&mut self, gpu_id: u32, incarnation: u64) -> bool {
        let mut any_frozen = false;
        for q in self.quarantined_allocs.iter_mut().flatten() {
            if q.gpu_id == gpu_id
                && Self::incarnation_matches_freeze(q.gpu_incarnation, incarnation)
            {
                q.permanently_frozen = true;
                any_frozen = true;
            }
        }
        // Freeze BOTH already-quarantined and still-live allocations/channels belonging to
        // `(gpu_id, <= incarnation)` so records entering quarantine after freeze retain
        // `permanently_frozen`.
        let devices = &self.devices;
        let gpus = &self.gpus;
        let address_spaces = &self.address_spaces;
        let tsgs = &self.tsgs;
        let vas_on_gpu = |vas_h: u64| -> bool {
            vas_h != 0
                && address_spaces
                    .iter()
                    .flatten()
                    .find(|v| v.handle == vas_h)
                    .and_then(|v| {
                        devices
                            .iter()
                            .flatten()
                            .find(|d| d.handle == v.device_handle)
                    })
                    .and_then(|d| gpus.get(d.gpu_index).and_then(Option::as_ref))
                    .is_some_and(|g| g.desc.gpu_id == gpu_id)
        };
        for a in self.allocs.iter_mut().flatten() {
            if ((a.quarantined && a.quarantined_gpu_id == gpu_id) || vas_on_gpu(a.va_space_handle))
                && Self::incarnation_matches_freeze(a.gpu_incarnation, incarnation)
            {
                a.permanently_frozen = true;
                any_frozen = true;
            }
        }
        for q in self.quarantined_pdbs.iter_mut().flatten() {
            if q.gpu_id == gpu_id
                && Self::incarnation_matches_freeze(q.gpu_incarnation, incarnation)
            {
                q.permanently_frozen = true;
                any_frozen = true;
            }
        }
        for c in self.channels.iter_mut().flatten() {
            // Pure software-only channels that never acquired hardware state (no hardware
            // channel binding, no instance/USERD phys, no mapped GPFIFO VA, not teardown_failed)
            // do not need to be permanently frozen and can be released cleanly without
            // exhausting the fixed channel table.
            if !c.has_hw_or_uncertain_state() {
                continue;
            }
            let owned_by_gpu = if c.hw_gpu_bound {
                c.hw_gpu_id == gpu_id
            } else {
                c.tsg_handle != 0
                    && tsgs
                        .iter()
                        .flatten()
                        .find(|t| t.handle == c.tsg_handle)
                        .is_some_and(|t| vas_on_gpu(t.va_space_handle))
            };
            if owned_by_gpu && Self::incarnation_matches_freeze(c.gpu_incarnation, incarnation) {
                c.permanently_frozen = true;
                any_frozen = true;
            }
        }
        for gpu_idx in 0..MAX_UVM_GPUS {
            if self.gpus[gpu_idx]
                .as_ref()
                .is_some_and(|g| g.desc.gpu_id == gpu_id)
            {
                if self.pma_overflows[gpu_idx].freeze(incarnation) {
                    any_frozen = true;
                }
                for ext in self.pma_quarantined_extents[gpu_idx].extents.iter_mut() {
                    if ext.1 != 0 && Self::incarnation_matches_freeze(ext.2, incarnation) {
                        ext.3 = true;
                        any_frozen = true;
                    }
                }
            }
        }
        any_frozen
    }

    /// Reclaims non-frozen quarantined UVM sysmem allocation records, PDB quarantines, PMA
    /// quarantined extents, and VA-space quarantine flags belonging strictly to
    /// `(gpu_id, incarnation)` — never letting an older attachment's quiescence proof release
    /// records belonging to a newer incarnation at the same `gpu_id`.
    pub fn reclaim_quarantined_allocs_for_gpu(&mut self, gpu_id: u32, incarnation: u64) {
        for idx in 0..MAX_UVM_QUARANTINED_ALLOCS {
            if let Some(q) = self.quarantined_allocs[idx] {
                if !q.permanently_frozen && q.gpu_id == gpu_id && q.gpu_incarnation == incarnation {
                    self.release_internal_gpu_va(q.gpu_va, q.length);
                    self.quarantined_allocs[idx] = None;
                }
            }
        }
        for idx in 0..MAX_UVM_ALLOCS {
            if let Some(a) = self.allocs[idx] {
                if a.quarantined
                    && !a.permanently_frozen
                    && a.quarantined_gpu_id == gpu_id
                    && a.gpu_incarnation == incarnation
                {
                    self.release_internal_gpu_va(a.gpu_va, a.length);
                    self.allocs[idx] = None;
                }
            }
        }
        for slot in self.quarantined_pdbs.iter_mut() {
            if slot.is_some_and(|q| {
                !q.permanently_frozen && q.gpu_id == gpu_id && q.gpu_incarnation == incarnation
            }) {
                *slot = None;
            }
        }
        for gpu_idx in 0..MAX_UVM_GPUS {
            let matches = self.gpus[gpu_idx]
                .as_ref()
                .is_some_and(|g| g.desc.gpu_id == gpu_id);
            if !matches {
                continue;
            }
            let mut next_phys = self.gpus[gpu_idx].as_ref().unwrap().pma_next_phys;
            self.pma_overflows[gpu_idx].clear_unfrozen_for_incarnation(incarnation);
            Self::reclaim_pma_quarantined_pool(
                &mut self.pma_free_extents[gpu_idx],
                &mut self.pma_quarantined_extents[gpu_idx],
                &self.quarantined_pdbs,
                &self.pma_overflows[gpu_idx],
                gpu_id,
                &mut next_phys,
                false,
            );
            self.gpus[gpu_idx].as_mut().unwrap().pma_next_phys = next_phys;
        }
        let devices = &self.devices;
        let gpus = &self.gpus;
        for vas in self.address_spaces.iter_mut().flatten() {
            let owned_by_inc = devices
                .iter()
                .flatten()
                .find(|d| d.handle == vas.device_handle)
                .is_some_and(|d| {
                    d.gpu_incarnation == incarnation
                        && gpus
                            .get(d.gpu_index)
                            .and_then(Option::as_ref)
                            .is_some_and(|g| g.desc.gpu_id == gpu_id)
                });
            if owned_by_inc {
                vas.has_quarantine_overflow = false;
                vas.has_unstopped_channels = false;
                vas.unstopped_pdb_phys = 0;
            }
        }
    }

    /// Explicit all-GPU quarantine reclamation for full module teardown.
    #[allow(dead_code)]
    pub fn reclaim_all_quarantined_allocs(&mut self) {
        for idx in 0..MAX_UVM_QUARANTINED_ALLOCS {
            if let Some(q) = self.quarantined_allocs[idx] {
                self.release_internal_gpu_va(q.gpu_va, q.length);
                self.quarantined_allocs[idx] = None;
            }
        }
        for slot in self.quarantined_pdbs.iter_mut() {
            *slot = None;
        }
        for gpu_idx in 0..MAX_UVM_GPUS {
            if let Some(g) = self.gpus[gpu_idx].as_mut() {
                let gpu_id = g.desc.gpu_id;
                let mut next_phys = g.pma_next_phys;
                self.pma_overflows[gpu_idx].clear();
                Self::reclaim_pma_quarantined_pool(
                    &mut self.pma_free_extents[gpu_idx],
                    &mut self.pma_quarantined_extents[gpu_idx],
                    &self.quarantined_pdbs,
                    &self.pma_overflows[gpu_idx],
                    gpu_id,
                    &mut next_phys,
                    true,
                );
                if let Some(g) = self.gpus[gpu_idx].as_mut() {
                    g.pma_next_phys = next_phys;
                }
            }
        }
        for idx in 0..MAX_UVM_ALLOCS {
            if let Some(a) = self.allocs[idx] {
                if a.quarantined {
                    self.release_internal_gpu_va(a.gpu_va, a.length);
                    self.allocs[idx] = None;
                }
            }
        }
        for vas in self.address_spaces.iter_mut().flatten() {
            vas.has_quarantine_overflow = false;
            vas.has_unstopped_channels = false;
            vas.unstopped_pdb_phys = 0;
        }
    }

    pub fn next_vas_with_quarantined_allocs_in_device(&self, device: u64) -> Option<u64> {
        for vas in self.address_spaces.iter().flatten() {
            if vas.device_handle == device && self.has_quarantined_allocs_for_vas(vas.handle) {
                return Some(vas.handle);
            }
        }
        None
    }

    pub fn next_vas_with_quarantined_allocs_in_session(&self, session: u64) -> Option<u64> {
        for dev in self.devices.iter().flatten() {
            if dev.session_handle == session {
                if let Some(vas) = self.next_vas_with_quarantined_allocs_in_device(dev.handle) {
                    return Some(vas);
                }
            }
        }
        None
    }

    /// Allocates an aligned internal GPU VA strictly inside the single 512 MiB PDE0 window
    /// `[0x1_0000_0000, 0x1_2000_0000)`, reusing previously released ranges (splitting around
    /// alignment gaps so skipped space is preserved) and refusing any allocation that would
    /// cross `0x1_2000_0000` (which would alias PDE0 slot 0).
    pub fn alloc_internal_gpu_va(&mut self, bytes: u64, align: u64) -> Option<u64> {
        const INTERNAL_GPU_VA_BASE: u64 = 0x1_0000_0000;
        const INTERNAL_GPU_VA_END: u64 = 0x1_2000_0000;
        let align = align.max(0x1000);
        if !align.is_power_of_two() {
            return None;
        }
        let aligned_bytes = bytes.checked_add(0xfff)? & !0xfff;
        if aligned_bytes == 0 || aligned_bytes > INTERNAL_GPU_VA_END - INTERNAL_GPU_VA_BASE {
            return None;
        }
        // Guarantee that every confirmed release of an active allocation can always be recorded
        // in `free_internal_vas` without ever overflowing or dropping a freed range: because
        // free extents are maximally coalesced and rewind `next_gpu_va` whenever adjacent to it,
        // every stored free extent is immediately followed by a distinct active allocation, so
        // `free_extents <= active_allocs` always holds. Capping active allocations at
        // `MAX_FREE_INTERNAL_VAS` ensures every subsequent release leaves at most
        // `MAX_FREE_INTERNAL_VAS - 1` free extents and always has a slot.
        if self.active_internal_va_allocs >= MAX_FREE_INTERNAL_VAS {
            return None;
        }
        let has_spare = self.free_internal_vas.iter().any(Option::is_none);
        for idx in 0..self.free_internal_vas.len() {
            if let Some((free_va, free_len)) = self.free_internal_vas[idx] {
                let Some(free_end) = free_va.checked_add(free_len) else {
                    continue;
                };
                let Some(aligned_va) = free_va.checked_add(align - 1).map(|v| v & !(align - 1))
                else {
                    continue;
                };
                let Some(alloc_end) = aligned_va.checked_add(aligned_bytes) else {
                    continue;
                };
                if aligned_va < INTERNAL_GPU_VA_BASE
                    || alloc_end > INTERNAL_GPU_VA_END
                    || alloc_end > free_end
                {
                    continue;
                }
                let prefix_len = aligned_va - free_va;
                let suffix_len = free_end - alloc_end;
                if prefix_len > 0 && suffix_len > 0 && !has_spare {
                    continue;
                }
                self.free_internal_vas[idx] = None;
                if prefix_len > 0 {
                    self.free_internal_vas[idx] = Some((free_va, prefix_len));
                    if suffix_len > 0 {
                        for spare in self.free_internal_vas.iter_mut() {
                            if spare.is_none() {
                                *spare = Some((alloc_end, suffix_len));
                                break;
                            }
                        }
                    }
                } else if suffix_len > 0 {
                    self.free_internal_vas[idx] = Some((alloc_end, suffix_len));
                }
                self.active_internal_va_allocs += 1;
                return Some(aligned_va);
            }
        }
        let old_cursor = self.next_gpu_va;
        let va = old_cursor.checked_add(align - 1)? & !(align - 1);
        let next = va.checked_add(aligned_bytes)?;
        if va < INTERNAL_GPU_VA_BASE || next > INTERNAL_GPU_VA_END {
            return None;
        }
        let gap = va - old_cursor;
        if gap > 0 {
            let can_track_gap = self.free_internal_vas.iter().any(|slot| match *slot {
                None => true,
                Some((fva, flen)) => fva.checked_add(flen) == Some(old_cursor),
            });
            if !can_track_gap {
                return None;
            }
        }
        self.next_gpu_va = next;
        self.active_internal_va_allocs += 1;
        if gap > 0 {
            self.insert_free_internal_va(old_cursor, gap);
        }
        Some(va)
    }

    fn insert_free_internal_va(&mut self, va: u64, aligned_bytes: u64) {
        if aligned_bytes == 0 || va == 0 {
            return;
        }
        let mut start = va;
        let mut len = aligned_bytes;
        // Coalesce with any already-free adjacent ranges in `free_internal_vas`.
        loop {
            let mut merged = false;
            for slot in self.free_internal_vas.iter_mut() {
                if let Some((fva, flen)) = *slot {
                    if fva.checked_add(flen) == Some(start) {
                        if let Some(total) = flen.checked_add(len) {
                            start = fva;
                            len = total;
                            *slot = None;
                            merged = true;
                            break;
                        }
                    } else if start.checked_add(len) == Some(fva) {
                        if let Some(total) = len.checked_add(flen) {
                            len = total;
                            *slot = None;
                            merged = true;
                            break;
                        }
                    }
                }
            }
            if !merged {
                break;
            }
        }
        if start.checked_add(len) == Some(self.next_gpu_va) {
            self.next_gpu_va = start;
            return;
        }
        for slot in self.free_internal_vas.iter_mut() {
            if slot.is_none() {
                *slot = Some((start, len));
                return;
            }
        }
    }

    /// Returns a previously reserved GPU VA back to the internal allocator after a confirmed
    /// rollback or confirmed quarantine reclamation (must NOT be called after an unconfirmed
    /// `0x65` rollback or detach).
    pub fn release_internal_gpu_va(&mut self, va: u64, bytes: u64) {
        let Some(aligned_bytes) = bytes.checked_add(0xfff).map(|b| b & !0xfff) else {
            return;
        };
        if aligned_bytes == 0 || va == 0 {
            return;
        }
        self.active_internal_va_allocs = self.active_internal_va_allocs.saturating_sub(1);
        self.insert_free_internal_va(va, aligned_bytes);
    }

    /// Returns the architecture-appropriate GPFIFO host class (e.g. `0xa16f` GM10x, `0xb06f`
    /// GM20x, `0xc06f` GP10x, `0xc36f` GV100) for the GPU owning `tsg`.
    pub fn tsg_host_class(&self, tsg: u64) -> u32 {
        let Some(t) = self.tsgs.iter().flatten().find(|x| x.handle == tsg) else {
            return 0xc36f;
        };
        let Some(vas) = self
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == t.va_space_handle)
        else {
            return 0xc36f;
        };
        let Some(dev) = self
            .devices
            .iter()
            .flatten()
            .find(|d| d.handle == vas.device_handle)
        else {
            return 0xc36f;
        };
        let Some(gpu) = self.gpus.get(dev.gpu_index).and_then(Option::as_ref) else {
            return 0xc36f;
        };
        arch_uvm_classes_for_chip(
            gpu.desc.family,
            gpu.desc.gpu_arch,
            gpu.desc.gpu_implementation,
        )
        .0
    }

    /// Returns `(va_space_handle, gpu_id, bar0_vaddr, hw_pde3, hw_pde0, hw_runlist, hw_tsg_id)`
    /// for a TSG handle.
    pub fn tsg_hw_info(&self, tsg: u64) -> Option<(u64, u32, usize, u64, u64, u32, u16)> {
        let (idx, t) = self
            .tsgs
            .iter()
            .enumerate()
            .find_map(|(i, s)| s.filter(|x| x.handle == tsg).map(|x| (i, x)))?;
        let (gpu_id, bar0, pde3, pde0) = self.vas_hw_info(t.va_space_handle)?;
        // GV100: CE2..CE8 -> runlists 6..=12; CE0/1 -> runlist 0.
        let runlist = if t.engine_index >= 2 && t.engine_index <= 8 {
            t.engine_index + 4
        } else {
            0
        };
        let hw_tsg_id = (32 + idx) as u16;
        Some((
            t.va_space_handle,
            gpu_id,
            bar0,
            pde3,
            pde0,
            runlist,
            hw_tsg_id,
        ))
    }

    /// Assigns live GV100 hardware channel metadata and returns its `(hw_chid, slot_idx)`.
    pub fn channel_set_hw(
        &mut self,
        channel: u64,
        gpu_id: u32,
        runlist: u32,
        hw_tsg_id: u16,
        hw_inst_phys: u64,
        hw_userd_phys: u64,
    ) -> Option<u16> {
        for (idx, slot) in self.channels.iter_mut().enumerate() {
            if let Some(c) = slot.as_mut() {
                if c.handle == channel {
                    let hw_chid = (64 + idx) as u16;
                    c.hw_gpu_bound = true;
                    c.hw_gpu_id = gpu_id;
                    c.hw_runlist = runlist;
                    c.hw_tsg_id = hw_tsg_id;
                    c.hw_chid = hw_chid;
                    c.hw_inst_phys = hw_inst_phys;
                    c.hw_userd_phys = hw_userd_phys;
                    return Some(hw_chid);
                }
            }
        }
        None
    }

    /// Returns the deterministic `hw_chid` (`64 + slot_idx`) for a channel handle.
    pub fn channel_hw_chid(&self, channel: u64) -> Option<u16> {
        self.channels
            .iter()
            .enumerate()
            .find_map(|(i, s)| s.filter(|c| c.handle == channel).map(|_| (64 + i) as u16))
    }

    /// Returns `(hw_gpu_id, hw_runlist, hw_tsg_id, hw_chid)` for a channel handle if hardware-bound.
    pub fn channel_hw_info(&self, channel: u64) -> Option<(u32, u32, u16, u16)> {
        self.channels.iter().flatten().find_map(|c| {
            if c.handle == channel && c.hw_inst_phys != 0 {
                Some((c.hw_gpu_id, c.hw_runlist, c.hw_tsg_id, c.hw_chid))
            } else {
                None
            }
        })
    }

    /// Records the hardware-mapped GPFIFO VA span and VA-space PDE addresses owned by `channel`.
    pub fn channel_set_hw_gpfifo(
        &mut self,
        channel: u64,
        gpfifo_va: u64,
        gpfifo_len: u64,
        vas_pde3: u64,
        vas_pde0: u64,
    ) {
        for slot in self.channels.iter_mut() {
            if let Some(c) = slot.as_mut() {
                if c.handle == channel {
                    c.hw_gpfifo_va = gpfifo_va;
                    c.hw_gpfifo_len = gpfifo_len;
                    c.hw_vas_pde3 = vas_pde3;
                    c.hw_vas_pde0 = vas_pde0;
                    break;
                }
            }
        }
    }

    /// Returns `(hw_gpu_id, hw_vas_pde3, hw_vas_pde0, hw_gpfifo_va, hw_gpfifo_len)` for a channel.
    pub fn channel_hw_gpfifo_info(&self, channel: u64) -> Option<(u32, u64, u64, u64, u64)> {
        self.channels.iter().flatten().find_map(|c| {
            if c.handle == channel && c.hw_gpfifo_va != 0 && c.hw_gpfifo_len != 0 {
                Some((
                    c.hw_gpu_id,
                    c.hw_vas_pde3,
                    c.hw_vas_pde0,
                    c.hw_gpfifo_va,
                    c.hw_gpfifo_len,
                ))
            } else {
                None
            }
        })
    }

    /// Clears recorded GPFIFO VA metadata on `channel` after confirmed unmap + VA release.
    pub fn channel_clear_hw_gpfifo(&mut self, channel: u64) {
        for slot in self.channels.iter_mut() {
            if let Some(c) = slot.as_mut() {
                if c.handle == channel {
                    c.hw_gpfifo_va = 0;
                    c.hw_gpfifo_len = 0;
                    break;
                }
            }
        }
    }

    /// Returns the owning VA-space handle for `channel`, if its TSG is still live.
    pub fn channel_va_space(&self, channel: u64) -> Option<u64> {
        let tsg = self
            .channels
            .iter()
            .flatten()
            .find(|c| c.handle == channel)
            .map(|c| c.tsg_handle)?;
        self.tsgs
            .iter()
            .flatten()
            .find(|t| t.handle == tsg)
            .map(|t| t.va_space_handle)
    }

    /// Returns `true` when `channel` belongs to a permanently-frozen prior incarnation and
    /// must not issue any hardware teardown writes against replacement hardware.
    pub fn is_channel_frozen(&self, channel: u64) -> bool {
        channel != 0
            && self
                .channels
                .iter()
                .flatten()
                .any(|c| c.handle == channel && c.permanently_frozen)
    }

    /// Returns `true` when `channel` has acquired any GPU hardware state (hardware binding,
    /// instance/USERD phys, mapped GPFIFO VA) or entered an uncertain teardown state.
    pub fn channel_has_hw_or_uncertain_state(&self, channel: u64) -> bool {
        channel != 0
            && self
                .channels
                .iter()
                .flatten()
                .any(|c| c.handle == channel && c.has_hw_or_uncertain_state())
    }

    /// Returns `(gpu_id, gpu_incarnation)` for `channel` if resolvable.
    pub fn channel_gpu_incarnation(&self, channel: u64) -> Option<(u32, u64)> {
        let c = self
            .channels
            .iter()
            .flatten()
            .find(|c| c.handle == channel)?;
        let gpu_id = if c.hw_gpu_bound {
            c.hw_gpu_id
        } else {
            let vas = self.channel_va_space(channel)?;
            self.vas_hw_info(vas)?.0
        };
        let inc = if c.gpu_incarnation != 0 {
            c.gpu_incarnation
        } else {
            self.channel_va_space(channel)
                .map_or(0, |vas| self.vas_gpu_incarnation(vas))
        };
        Some((gpu_id, inc))
    }

    /// Marks `channel` as permanently frozen and teardown-failed without touching hardware so
    /// its record and GPFIFO VA reservation remain retained indefinitely.
    pub fn channel_mark_frozen_teardown_failed(&mut self, channel: u64) {
        for slot in self.channels.iter_mut() {
            if let Some(c) = slot.as_mut() {
                if c.handle == channel {
                    c.permanently_frozen = true;
                    c.teardown_failed = true;
                    break;
                }
            }
        }
    }

    /// Marks `channel` as having failed hardware teardown so it is excluded from all future
    /// runlist submissions and teardown loops while retaining its GPFIFO VA reservation until
    /// confirmed GPU quiescence purges it.
    pub fn channel_mark_teardown_failed(&mut self, channel: u64) {
        for slot in self.channels.iter_mut() {
            if let Some(c) = slot.as_mut() {
                if c.handle == channel {
                    c.teardown_failed = true;
                    break;
                }
            }
        }
    }

    /// Records an unpublished channel's unconfirmed GPFIFO VA reservation in GPU-scoped
    /// quarantine before discarding (or detaching on overflow) `channel`, so confirmed GPU
    /// quiescence always returns `(gpfifo_va, gpfifo_len)` to the internal GPU VA window.
    pub fn quarantine_unpublished_gpfifo(
        &mut self,
        channel: u64,
        gpu_id: u32,
        gpfifo_va: u64,
        gpfifo_len: u64,
    ) {
        let (gpu_incarnation, permanently_frozen) = self
            .channels
            .iter()
            .flatten()
            .find(|c| c.handle == channel)
            .map_or((0, false), |c| (c.gpu_incarnation, c.permanently_frozen));
        if gpfifo_va != 0 && gpfifo_len != 0 {
            if let Some(qi) = self.quarantined_allocs.iter().position(Option::is_none) {
                self.quarantined_allocs[qi] = Some(QuarantinedAllocSlot {
                    va_space_handle: 0,
                    gpu_id,
                    gpu_incarnation,
                    gpu_va: gpfifo_va,
                    length: gpfifo_len,
                    ptes_cleared: false,
                    permanently_frozen,
                });
                let _ = self.channel_destroy(channel);
                return;
            }
            for slot in self.channels.iter_mut() {
                if let Some(c) = slot.as_mut() {
                    if c.handle == channel {
                        c.tsg_handle = 0;
                        c.hw_gpu_bound = true;
                        c.hw_gpu_id = gpu_id;
                        c.hw_inst_phys = 0;
                        c.hw_gpfifo_va = gpfifo_va;
                        c.hw_gpfifo_len = gpfifo_len;
                        c.hw_vas_pde3 = 0;
                        c.hw_vas_pde0 = 0;
                        c.teardown_failed = true;
                        return;
                    }
                }
            }
        }
        let _ = self.channel_destroy(channel);
    }

    /// Purges every non-frozen `teardown_failed` channel belonging strictly to
    /// `(gpu_id, incarnation)` after GPU quiescence is confirmed, returning any retained
    /// GPFIFO VA reservations to the internal allocator.
    pub fn purge_teardown_failed_channels(&mut self, gpu_id: u32, incarnation: u64) -> usize {
        let mut purged = 0usize;
        for idx in 0..self.channels.len() {
            if let Some(c) = self.channels[idx] {
                let owned_by_gpu = if c.hw_gpu_bound {
                    c.hw_gpu_id == gpu_id
                } else {
                    c.tsg_handle != 0
                        && self
                            .tsgs
                            .iter()
                            .flatten()
                            .find(|t| t.handle == c.tsg_handle)
                            .and_then(|t| {
                                self.address_spaces
                                    .iter()
                                    .flatten()
                                    .find(|v| v.handle == t.va_space_handle)
                            })
                            .and_then(|v| {
                                self.devices
                                    .iter()
                                    .flatten()
                                    .find(|d| d.handle == v.device_handle)
                            })
                            .and_then(|d| self.gpus.get(d.gpu_index).and_then(Option::as_ref))
                            .is_some_and(|g| g.desc.gpu_id == gpu_id)
                };
                if c.teardown_failed
                    && !c.permanently_frozen
                    && owned_by_gpu
                    && c.gpu_incarnation == incarnation
                {
                    self.channels[idx] = None;
                    if c.hw_gpfifo_va != 0 && c.hw_gpfifo_len != 0 {
                        self.release_internal_gpu_va(c.hw_gpfifo_va, c.hw_gpfifo_len);
                    }
                    purged += 1;
                }
            }
        }
        purged
    }

    /// Returns `true` if `channel` is still tracked in the registry (either live or
    /// `teardown_failed`), so the C bridge must quarantine rather than free its backing.
    pub fn channel_exists(&self, channel: u64) -> bool {
        channel != 0 && self.channels.iter().flatten().any(|c| c.handle == channel)
    }

    /// Returns `true` if `channel` is still live (not `teardown_failed`) under `tsg`.
    pub fn channel_is_live(&self, channel: u64, tsg: u64) -> bool {
        channel != 0
            && tsg != 0
            && self
                .channels
                .iter()
                .flatten()
                .any(|c| c.handle == channel && c.tsg_handle == tsg && !c.teardown_failed)
    }

    /// Returns the next live (non-`teardown_failed`) channel handle belonging to `tsg`.
    pub fn next_channel_in_tsg(&self, tsg: u64) -> Option<u64> {
        self.channels
            .iter()
            .flatten()
            .find(|c| c.tsg_handle == tsg && !c.teardown_failed)
            .map(|c| c.handle)
    }

    /// Returns the next channel handle belonging to any TSG under `va_space`.
    pub fn next_channel_in_va_space(&self, va_space: u64) -> Option<u64> {
        self.tsgs
            .iter()
            .flatten()
            .filter(|t| t.va_space_handle == va_space)
            .find_map(|t| self.next_channel_in_tsg(t.handle))
    }

    /// Returns the next channel handle belonging to any VA space under `device`.
    pub fn next_channel_in_device(&self, device: u64) -> Option<u64> {
        self.address_spaces
            .iter()
            .flatten()
            .filter(|vas| vas.device_handle == device)
            .find_map(|vas| self.next_channel_in_va_space(vas.handle))
    }

    /// Returns the next channel handle belonging to any device under `session`.
    pub fn next_channel_in_session(&self, session: u64) -> Option<u64> {
        self.devices
            .iter()
            .flatten()
            .filter(|d| d.session_handle == session)
            .find_map(|d| self.next_channel_in_device(d.handle))
    }

    /// Collects all hardware-bound channels on `(gpu_id, runlist)` into `out`.
    pub fn collect_runlist_channels(
        &self,
        gpu_id: u32,
        runlist: u32,
        out: &mut [(u16, u16, u64, u64)],
    ) -> usize {
        self.collect_runlist_channels_excluding_for_incarnation(gpu_id, 0, runlist, 0, out)
    }

    /// Collects all active hardware-bound channels on `(gpu_id, incarnation, runlist)`, excluding
    /// frozen channels and records belonging to prior GPU attachment incarnations.
    pub fn collect_runlist_channels_for_incarnation(
        &self,
        gpu_id: u32,
        incarnation: u64,
        runlist: u32,
        out: &mut [(u16, u16, u64, u64)],
    ) -> usize {
        self.collect_runlist_channels_excluding_for_incarnation(
            gpu_id,
            incarnation,
            runlist,
            0,
            out,
        )
    }

    /// Collects all hardware-bound channels on `(gpu_id, runlist)` except `exclude_channel`
    /// (`0` excludes none), allowing hardware runlist removal before the channel's registry
    /// entry is dropped.
    pub fn collect_runlist_channels_excluding(
        &self,
        gpu_id: u32,
        runlist: u32,
        exclude_channel: u64,
        out: &mut [(u16, u16, u64, u64)],
    ) -> usize {
        self.collect_runlist_channels_excluding_for_incarnation(
            gpu_id,
            0,
            runlist,
            exclude_channel,
            out,
        )
    }

    /// Collects active hardware-bound channels on `(gpu_id, incarnation, runlist)` except
    /// `exclude_channel` (`0` excludes none), always excluding `teardown_failed` and
    /// `permanently_frozen` channels and (when `incarnation != 0`) prior attachment incarnations.
    pub fn collect_runlist_channels_excluding_for_incarnation(
        &self,
        gpu_id: u32,
        incarnation: u64,
        runlist: u32,
        exclude_channel: u64,
        out: &mut [(u16, u16, u64, u64)],
    ) -> usize {
        let mut n = 0usize;
        for c in self.channels.iter().flatten() {
            if c.handle != exclude_channel
                && !c.teardown_failed
                && !c.permanently_frozen
                && (incarnation == 0 || c.gpu_incarnation == incarnation)
                && c.hw_inst_phys != 0
                && c.hw_gpu_id == gpu_id
                && c.hw_runlist == runlist
                && n < out.len()
            {
                out[n] = (c.hw_tsg_id, c.hw_chid, c.hw_inst_phys, c.hw_userd_phys);
                n += 1;
            }
        }
        n
    }

    /// Returns `true` if any channel bound to `va_space` (or detached from a destroyed TSG
    /// while still referencing `(gpu_id, old_pde3)`) failed hardware teardown and may still
    /// be live on the GPU.
    pub fn vas_has_teardown_failed_channel(
        &self,
        va_space: u64,
        gpu_id: u32,
        old_pde3: u64,
    ) -> bool {
        self.channels.iter().flatten().any(|c| {
            if !c.teardown_failed {
                return false;
            }
            let in_vas = c.tsg_handle != 0
                && self
                    .tsgs
                    .iter()
                    .flatten()
                    .any(|t| t.handle == c.tsg_handle && t.va_space_handle == va_space);
            let same_hw_pdb = old_pde3 != 0 && c.hw_gpu_id == gpu_id && c.hw_vas_pde3 == old_pde3;
            in_vas || same_hw_pdb
        })
    }

    /// Collects `(hw_tsg_id, hw_chid, hw_inst_phys)` for all live (non-`teardown_failed`)
    /// channels belonging to `va_space`.
    pub fn collect_vas_channels(&self, va_space: u64, out: &mut [(u32, u32, u64)]) -> usize {
        let mut n = 0usize;
        for c in self.channels.iter().flatten() {
            if c.hw_inst_phys == 0 || c.teardown_failed {
                continue;
            }
            let in_vas = self
                .tsgs
                .iter()
                .flatten()
                .any(|t| t.handle == c.tsg_handle && t.va_space_handle == va_space);
            if in_vas && n < out.len() {
                out[n] = (u32::from(c.hw_tsg_id), u32::from(c.hw_chid), c.hw_inst_phys);
                n += 1;
            }
        }
        n
    }

    /// Collects all hardware instance-block VRAM physical addresses belonging to `va_space`.
    pub fn collect_vas_channel_insts(&self, va_space: u64, out: &mut [u64]) -> usize {
        let mut n = 0usize;
        for c in self.channels.iter().flatten() {
            if c.hw_inst_phys == 0 {
                continue;
            }
            let in_vas = self
                .tsgs
                .iter()
                .flatten()
                .any(|t| t.handle == c.tsg_handle && t.va_space_handle == va_space);
            if in_vas && n < out.len() {
                out[n] = c.hw_inst_phys;
                n += 1;
            }
        }
        n
    }

    /// Updates `hw_pde3` on `va_space` and keeps `hw_vas_pde3` current on every live channel
    /// bound to `va_space` after a confirmed `nvUvmInterfaceSetPageDirectory`.
    pub fn set_vas_hw_pde3(&mut self, va_space: u64, new_pde3: u64) {
        let mut found = false;
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == va_space {
                slot.hw_pde3 = new_pde3;
                found = true;
                break;
            }
        }
        if !found {
            return;
        }
        let tsgs = &self.tsgs;
        for c in self.channels.iter_mut().flatten() {
            if !c.teardown_failed
                && c.tsg_handle != 0
                && tsgs
                    .iter()
                    .flatten()
                    .any(|t| t.handle == c.tsg_handle && t.va_space_handle == va_space)
            {
                c.hw_vas_pde3 = new_pde3;
            }
        }
    }

    /// `nvUvmInterfaceDestroyFaultInfo` (`nv_uvm_interface.c:956-968`).
    pub fn destroy_fault_info(&mut self, device: u64) -> NvStatus {
        for slot in self.fault_infos.iter_mut() {
            if slot.is_some_and(|f| f.device_handle == device) {
                *slot = None;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// Validates `(va_space, duped_handle, offset, size)` for external allocation PTE/phys
    /// queries without computing any placeholder physical address. Rejects zero/misaligned or
    /// overflowing `(offset, size)` ranges before any backing lookup runs.
    pub fn validate_external_alloc_range(
        &self,
        va_space: u64,
        duped_handle: u32,
        offset: u64,
        size: u64,
    ) -> Result<(), NvStatus> {
        if size == 0
            || (offset & 0xfff) != 0
            || (size & 0xfff) != 0
            || offset.checked_add(size).is_none()
        {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if !self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == va_space)
        {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        if !self
            .duped_handles
            .iter()
            .flatten()
            .any(|h| h.handle == duped_handle)
        {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        Ok(())
    }

    /// `nvUvmInterfaceGetExternalAllocPtes` (`nv_uvm_interface.c:1323-1347`).
    pub fn get_external_alloc_ptes(
        &self,
        va_space: u64,
        duped_handle: u32,
        offset: u64,
        size: u64,
    ) -> Result<u32, NvStatus> {
        self.validate_external_alloc_range(va_space, duped_handle, offset, size)?;
        Ok((size >> 12) as u32)
    }

    /// `nvUvmInterfaceGetExternalAllocPhysAddrs` (`nv_uvm_interface.c:1349-1373`).
    pub fn get_external_alloc_phys_addrs(
        &self,
        va_space: u64,
        duped_handle: u32,
        offset: u64,
        size: u64,
    ) -> Result<u64, NvStatus> {
        self.validate_external_alloc_range(va_space, duped_handle, offset, size)?;
        0x200_0000u64
            .checked_add(offset)
            .ok_or(NvStatus::INVALID_ARGUMENT)
    }

    /// `nvUvmInterfaceGetChannelResourcePtes` (`nv_uvm_interface.c:1441-1465`).
    pub fn get_channel_resource_ptes(
        &self,
        va_space: u64,
        resource_descriptor: u64,
        offset: u64,
        size: u64,
    ) -> Result<u32, NvStatus> {
        if resource_descriptor == 0 || size == 0 || (offset & 0xfff) != 0 || (size & 0xfff) != 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if !self
            .address_spaces
            .iter()
            .flatten()
            .any(|s| s.handle == va_space)
        {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        Ok((size >> 12) as u32)
    }

    fn pma_range_overlaps_quarantined_pdb(
        quarantined_pdbs: &[Option<QuarantinedPdbSlot>],
        gpu_id: u32,
        start: u64,
        end: u64,
    ) -> Option<u64> {
        for q in quarantined_pdbs.iter().flatten() {
            if q.gpu_id != gpu_id || q.bytes == 0 {
                continue;
            }
            let q_end = q.phys_address.saturating_add(q.bytes);
            if start < q_end && q.phys_address < end {
                return Some(q_end);
            }
        }
        None
    }

    #[inline(never)]
    fn reclaim_pma_quarantined_pool(
        free_pool: &mut PmaExtentPool<A>,
        quarantined_pool: &mut PmaQuarantinePool<A>,
        quarantined_pdbs: &[Option<QuarantinedPdbSlot>],
        pma_overflow: &PmaGpuOverflow,
        gpu_id: u32,
        pma_next_phys: &mut u64,
        include_frozen: bool,
    ) {
        // Iterate to fixed point so ranges adjacent to `pma_next_phys` rewind even under
        // tight slot caps, leaving any frozen, overflow-blocked, PDB-overlapping, or
        // un-returnable range recorded rather than dropping it. Retries any non-frozen
        // extent whose last overlapping PDB root has been removed regardless of which
        // incarnation originally tagged it, while keeping overflow-protected and
        // still-overlapped extents quarantined.
        loop {
            let mut progress = false;
            for idx in 0..quarantined_pool.extents.len() {
                let (start, len, ext_inc, frozen) = quarantined_pool.extents[idx];
                if len == 0 || (frozen && !include_frozen) {
                    continue;
                }
                if !include_frozen && pma_overflow.blocks_incarnation(ext_inc) {
                    continue;
                }
                if !include_frozen
                    && Self::pma_range_overlaps_quarantined_pdb(
                        quarantined_pdbs,
                        gpu_id,
                        start,
                        start.saturating_add(len),
                    )
                    .is_some()
                {
                    continue;
                }
                if Self::pma_return_extent(free_pool, pma_next_phys, start, len) {
                    quarantined_pool.extents[idx] = (0, 0, 0, false);
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        if quarantined_pool
            .extents
            .iter()
            .all(|&(_, len, _, _)| len == 0)
        {
            quarantined_pool.clear();
        }
    }

    #[inline(never)]
    fn pma_carve_page_from_extents(
        pool: &mut PmaExtentPool<A>,
        quarantined_pdbs: &[Option<QuarantinedPdbSlot>],
        gpu_id: u32,
        page_size: u64,
        fb_size_bytes: u64,
    ) -> Option<u64> {
        let has_spare_slot = pool.extents.iter().any(|&(_, len)| len == 0);
        let can_grow = pool.can_push();
        for idx in 0..pool.extents.len() {
            let (ext_start, ext_len) = pool.extents[idx];
            if ext_len == 0 {
                continue;
            }
            let Some(ext_end) = ext_start.checked_add(ext_len) else {
                continue;
            };
            let mut cur = ext_start;
            while let Some(aligned) = cur.checked_add(page_size - 1).map(|v| v & !(page_size - 1)) {
                let Some(end) = aligned.checked_add(page_size) else {
                    break;
                };
                if end > ext_end || (fb_size_bytes != 0 && end > fb_size_bytes) {
                    break;
                }
                if let Some(q_end) =
                    Self::pma_range_overlaps_quarantined_pdb(quarantined_pdbs, gpu_id, aligned, end)
                {
                    if q_end <= cur {
                        break;
                    }
                    cur = q_end;
                    continue;
                }
                let prefix = aligned - ext_start;
                let suffix = ext_end - end;
                if prefix > 0 && suffix > 0 {
                    if has_spare_slot {
                        pool.extents[idx] = (ext_start, prefix);
                        for spare in pool.extents.iter_mut() {
                            if spare.1 == 0 {
                                *spare = (end, suffix);
                                break;
                            }
                        }
                        return Some(aligned);
                    } else if can_grow && pool.extents.try_push((end, suffix)) {
                        pool.extents[idx] = (ext_start, prefix);
                        return Some(aligned);
                    } else {
                        break;
                    }
                } else if prefix > 0 {
                    pool.extents[idx] = (ext_start, prefix);
                } else if suffix > 0 {
                    pool.extents[idx] = (end, suffix);
                } else {
                    pool.extents[idx] = (0, 0);
                }
                return Some(aligned);
            }
        }
        None
    }

    /// Iterative O(N log N) heapsort over `u64` page addresses (zero recursion, O(1) stack,
    /// zero `memcpy`/`memmove`).
    #[inline(never)]
    fn heapsort_u64(items: &mut [u64]) {
        let n = items.len();
        if n < 2 {
            return;
        }
        let sift_down = |a: &mut [u64], mut root: usize, end: usize| loop {
            let left = root * 2 + 1;
            if left >= end {
                break;
            }
            let mut largest = root;
            if a[left] > a[largest] {
                largest = left;
            }
            let right = left + 1;
            if right < end && a[right] > a[largest] {
                largest = right;
            }
            if largest == root {
                break;
            }
            a.swap(root, largest);
            root = largest;
        };
        let mut start = n / 2;
        while start > 0 {
            start -= 1;
            sift_down(items, start, n);
        }
        let mut end = n;
        while end > 1 {
            end -= 1;
            items.swap(0, end);
            sift_down(items, 0, end);
        }
    }

    /// Iterative O(N log N) heapsort over `(phys_start, length)` extents by `phys_start`.
    #[inline(never)]
    fn heapsort_extents(items: &mut [(u64, u64)]) {
        let n = items.len();
        if n < 2 {
            return;
        }
        let sift_down = |a: &mut [(u64, u64)], mut root: usize, end: usize| loop {
            let left = root * 2 + 1;
            if left >= end {
                break;
            }
            let mut largest = root;
            if a[left].0 > a[largest].0 {
                largest = left;
            }
            let right = left + 1;
            if right < end && a[right].0 > a[largest].0 {
                largest = right;
            }
            if largest == root {
                break;
            }
            a.swap(root, largest);
            root = largest;
        };
        let mut start = n / 2;
        while start > 0 {
            start -= 1;
            sift_down(items, start, n);
        }
        let mut end = n;
        while end > 1 {
            end -= 1;
            items.swap(0, end);
            sift_down(items, 0, end);
        }
    }

    /// Two-pointer O(M + K) coalescing merge of sorted existing non-empty extents and sorted
    /// freed page addresses (each of size `page_size`) into `out`, rewinding `pma_next_phys`
    /// whenever a coalesced run meets it. Returns `false` if `out.max_slots` or backing storage
    /// cannot fit the minimal coalesced extent set.
    #[inline(never)]
    fn pma_merge_free_sorted(
        existing: &[(u64, u64)],
        pages: &[u64],
        page_size: u64,
        pma_next_phys: &mut u64,
        out: &mut PmaExtentPool<A>,
    ) -> bool {
        let mut ei = 0usize;
        let mut pi = 0usize;
        let mut cur: Option<(u64, u64)> = None;
        while ei < existing.len() || pi < pages.len() {
            let (next_s, next_e) =
                if ei < existing.len() && (pi >= pages.len() || existing[ei].0 <= pages[pi]) {
                    let (s, l) = existing[ei];
                    ei += 1;
                    (s, s.saturating_add(l))
                } else {
                    let s = pages[pi];
                    pi += 1;
                    (s, s.saturating_add(page_size))
                };
            match cur {
                None => cur = Some((next_s, next_e)),
                Some((cs, ce)) if next_s <= ce => cur = Some((cs, ce.max(next_e))),
                Some((cs, ce)) => {
                    if ce == *pma_next_phys {
                        *pma_next_phys = cs;
                    } else if !out.can_push() || !out.extents.try_push((cs, ce - cs)) {
                        return false;
                    }
                    cur = Some((next_s, next_e));
                }
            }
        }
        if let Some((cs, ce)) = cur {
            if ce == *pma_next_phys {
                *pma_next_phys = cs;
            } else if !out.can_push() || !out.extents.try_push((cs, ce - cs)) {
                return false;
            }
        }
        true
    }

    /// Two-pointer O(M + K) coalescing merge of sorted existing quarantined extents for
    /// `(incarnation, frozen)` and sorted newly quarantined page addresses into `out` (after
    /// any unrelated-incarnation or frozen entries have already been copied into `out`).
    #[inline(never)]
    fn pma_merge_quarantined_sorted(
        existing: &[(u64, u64)],
        pages: &[u64],
        page_size: u64,
        incarnation: u64,
        frozen: bool,
        out: &mut PmaQuarantinePool<A>,
    ) -> bool {
        let mut ei = 0usize;
        let mut pi = 0usize;
        let mut cur: Option<(u64, u64)> = None;
        while ei < existing.len() || pi < pages.len() {
            let (next_s, next_e) =
                if ei < existing.len() && (pi >= pages.len() || existing[ei].0 <= pages[pi]) {
                    let (s, l) = existing[ei];
                    ei += 1;
                    (s, s.saturating_add(l))
                } else {
                    let s = pages[pi];
                    pi += 1;
                    (s, s.saturating_add(page_size))
                };
            match cur {
                None => cur = Some((next_s, next_e)),
                Some((cs, ce)) if next_s <= ce => cur = Some((cs, ce.max(next_e))),
                Some((cs, ce)) => {
                    if !out.can_push() || !out.extents.try_push((cs, ce - cs, incarnation, frozen))
                    {
                        return false;
                    }
                    cur = Some((next_s, next_e));
                }
            }
        }
        if let Some((cs, ce)) = cur {
            if !out.can_push() || !out.extents.try_push((cs, ce - cs, incarnation, frozen)) {
                return false;
            }
        }
        true
    }

    fn pma_page_quarantine_tag(
        quarantined_pdbs: &[Option<QuarantinedPdbSlot>],
        gpu_id: u32,
        overflow: &PmaGpuOverflow,
        dev_inc: u64,
        start: u64,
        end: u64,
    ) -> Option<(u64, bool)> {
        let mut pdb_hit = false;
        let mut pdb_frozen = false;
        let mut pdb_inc = 0u64;
        for q in quarantined_pdbs.iter().flatten() {
            if q.gpu_id != gpu_id || q.bytes == 0 {
                continue;
            }
            let q_end = q.phys_address.saturating_add(q.bytes);
            if q.phys_address < end && start < q_end {
                pdb_hit = true;
                if q.permanently_frozen {
                    pdb_frozen = true;
                }
                if q.gpu_incarnation > pdb_inc {
                    pdb_inc = q.gpu_incarnation;
                }
            }
        }
        let ov_tag = overflow.tag_for_free(dev_inc);
        if !pdb_hit && ov_tag.is_none() {
            return None;
        }
        let frozen = pdb_frozen || ov_tag.is_some_and(|(_, f)| f);
        let mut inc = if pdb_hit {
            pdb_inc
        } else {
            ov_tag.map_or(0, |(i, _)| i)
        };
        if inc == 0 {
            inc = dev_inc;
        }
        Some((inc, frozen))
    }

    /// Attempts to absorb `[start, start + len)` into `pool` / `pma_next_phys` ONLY if it
    /// coalesces with an existing extent or rewinds `pma_next_phys` (never consuming a new slot).
    #[inline(never)]
    fn pma_try_merge_or_rewind(
        pool: &mut PmaExtentPool<A>,
        pma_next_phys: &mut u64,
        mut start: u64,
        len: u64,
    ) -> bool {
        if start == 0 || len == 0 {
            return true;
        }
        let Some(mut end) = start.checked_add(len) else {
            return false;
        };
        let touches_existing = pool
            .extents
            .iter()
            .any(|&(s, l)| l != 0 && s <= end && start <= s.saturating_add(l));
        if !touches_existing && end != *pma_next_phys {
            return false;
        }
        let mut first_merged: Option<usize> = None;
        loop {
            let mut merged = false;
            for idx in 0..pool.extents.len() {
                let (s, l) = pool.extents[idx];
                if l == 0 {
                    continue;
                }
                let e = s.saturating_add(l);
                if s <= end && start <= e {
                    start = start.min(s);
                    end = end.max(e);
                    pool.extents[idx] = (0, 0);
                    if first_merged.is_none() {
                        first_merged = Some(idx);
                    }
                    merged = true;
                }
            }
            if !merged {
                break;
            }
        }
        if end == *pma_next_phys {
            *pma_next_phys = start;
            loop {
                let mut rewound = false;
                for slot in pool.extents.iter_mut() {
                    let (s, l) = *slot;
                    if l != 0 && s.saturating_add(l) == *pma_next_phys {
                        *pma_next_phys = s;
                        *slot = (0, 0);
                        rewound = true;
                    }
                }
                if !rewound {
                    break;
                }
            }
            return true;
        }
        if let Some(slot_idx) = first_merged {
            pool.extents[slot_idx] = (start, end - start);
            return true;
        }
        false
    }

    /// Returns `[start, start + len)` to `pool` / `pma_next_phys`, coalescing adjacent extents
    /// and rewinding `pma_next_phys` when contiguous with the cursor. Returns `true` iff the
    /// range was recorded/rewound, or `false` if storage allocation failed (never drops silently).
    #[inline(never)]
    fn pma_return_extent(
        pool: &mut PmaExtentPool<A>,
        pma_next_phys: &mut u64,
        start: u64,
        len: u64,
    ) -> bool {
        if start == 0 || len == 0 {
            return true;
        }
        if Self::pma_try_merge_or_rewind(pool, pma_next_phys, start, len) {
            return true;
        }
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        let actual_len = end - start;
        for slot in pool.extents.iter_mut() {
            if slot.1 == 0 {
                *slot = (start, actual_len);
                return true;
            }
        }
        pool.can_push() && pool.extents.try_push((start, actual_len))
    }

    fn next_unquarantined_pma_page(
        &self,
        gpu_id: u32,
        mut cursor: u64,
        page_size: u64,
        fb_size_bytes: u64,
    ) -> Option<(u64, u64)> {
        loop {
            let aligned = cursor.checked_add(page_size - 1)? & !(page_size - 1);
            let next = aligned.checked_add(page_size)?;
            if fb_size_bytes != 0 && next > fb_size_bytes {
                return None;
            }
            if let Some(q_end) = Self::pma_range_overlaps_quarantined_pdb(
                &self.quarantined_pdbs,
                gpu_id,
                aligned,
                next,
            ) {
                if q_end <= cursor {
                    return None;
                }
                cursor = q_end;
                continue;
            }
            return Some((aligned, next));
        }
    }

    /// `nvUvmInterfacePmaAllocPages` (`nv_uvm_interface.c:450-474`).
    /// Runs a single transactional carve pass over off-stack scratch state and pre-reserves
    /// sufficient free/quarantine/scratch extent capacity for all live allocated pages BEFORE
    /// committing so later `nvUvmInterfacePmaFreePages` (`void` C ABI) cannot fail due to
    /// heap-allocation OOM under arbitrary interior fragmentation.
    #[inline(never)]
    pub fn pma_alloc_pages(&mut self, pma: u64, page_size: u64, out_pages: &mut [u64]) -> NvStatus {
        let Some(gpu_idx) = self
            .devices
            .iter()
            .flatten()
            .find(|d| d.handle == pma)
            .map(|d| d.gpu_index)
        else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        let Some(gpu) = self.gpus[gpu_idx].as_ref() else {
            return NV_ERR_GPU_UUID_NOT_FOUND;
        };
        if page_size == 0 || !page_size.is_power_of_two() || out_pages.is_empty() {
            return NvStatus::INVALID_ARGUMENT;
        }
        if self.pma_overflows[gpu_idx].has_any() {
            return NV_ERR_INSUFFICIENT_RESOURCES;
        }
        let gpu_id = gpu.desc.gpu_id;
        let fb_size_bytes = gpu.desc.fb_size_bytes;
        let prev_alloc_pages = gpu.pma_allocated_pages;
        let mut cursor = gpu.pma_next_phys;
        if !self.pma_scratch_extents[gpu_idx].copy_from(&self.pma_free_extents[gpu_idx]) {
            return NV_ERR_INSUFFICIENT_RESOURCES;
        }
        self.pma_scratch_pages.clear();
        for _ in 0..out_pages.len() {
            let page = if let Some(reused) = Self::pma_carve_page_from_extents(
                &mut self.pma_scratch_extents[gpu_idx],
                &self.quarantined_pdbs,
                gpu_id,
                page_size,
                fb_size_bytes,
            ) {
                reused
            } else {
                let Some((aligned, next)) =
                    self.next_unquarantined_pma_page(gpu_id, cursor, page_size, fb_size_bytes)
                else {
                    return NV_ERR_INSUFFICIENT_RESOURCES;
                };
                cursor = next;
                aligned
            };
            if !self.pma_scratch_pages.try_push(page) {
                return NV_ERR_INSUFFICIENT_RESOURCES;
            }
        }
        // Pre-reserve worst-case free, quarantined, and scratch extent capacity for every
        // allocated page BEFORE committing so the `void` C export `nvUvmInterfacePmaFreePages`
        // (and subsequent quarantine reclamation) executes with zero heap allocations.
        let live_free = self.pma_scratch_extents[gpu_idx]
            .extents
            .iter()
            .filter(|&&(_, l)| l != 0)
            .count();
        let live_quar = self.pma_quarantined_extents[gpu_idx]
            .extents
            .iter()
            .filter(|&&(_, l, _, _)| l != 0)
            .count();
        let new_alloc_pages = prev_alloc_pages.saturating_add(out_pages.len());
        let raw_free_cap = live_free
            .saturating_add(live_quar)
            .saturating_add(new_alloc_pages);
        let raw_quar_cap = live_quar.saturating_add(new_alloc_pages);
        let free_max = self.pma_free_extents[gpu_idx].max_slots;
        let quar_max = self.pma_quarantined_extents[gpu_idx].max_slots;
        let free_cap = if free_max > 0 {
            raw_free_cap.min(free_max)
        } else {
            raw_free_cap
        };
        let quar_cap = if quar_max > 0 {
            raw_quar_cap.min(quar_max)
        } else {
            raw_quar_cap
        };
        if !self.pma_free_extents[gpu_idx].extents.try_reserve(free_cap)
            || !self.pma_scratch_extents[gpu_idx]
                .extents
                .try_reserve(free_cap)
            || !self.pma_scratch_merged[gpu_idx]
                .extents
                .try_reserve(free_cap)
            || !self.pma_quarantined_extents[gpu_idx]
                .extents
                .try_reserve(quar_cap)
            || !self.pma_scratch_quarantined[gpu_idx]
                .extents
                .try_reserve(quar_cap)
            || !self.pma_scratch_pages.try_reserve(new_alloc_pages)
        {
            return NV_ERR_INSUFFICIENT_RESOURCES;
        }
        core::mem::swap(
            &mut self.pma_free_extents[gpu_idx],
            &mut self.pma_scratch_extents[gpu_idx],
        );
        if let Some(gpu) = self.gpus[gpu_idx].as_mut() {
            gpu.pma_next_phys = cursor;
            gpu.pma_allocated_pages = new_alloc_pages;
        }
        for (dst, &src) in out_pages.iter_mut().zip(self.pma_scratch_pages.iter()) {
            *dst = src;
        }
        NvStatus::OK
    }

    /// `nvUvmInterfacePmaPinPages` (`nv_uvm_interface.c:476-495`).
    pub fn pma_pin_pages(&self, pma: u64, pages: &[u64], page_size: u64) -> NvStatus {
        if self.device_gpu(pma).is_err() {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        if page_size == 0 || !page_size.is_power_of_two() || pages.is_empty() {
            return NvStatus::INVALID_ARGUMENT;
        }
        NvStatus::OK
    }

    /// `nvUvmInterfacePmaFreePages` (`nv_uvm_interface.c:510-522`).
    /// Transactionally returns freed pages to the GPU's coalescing reusable PMA pool in
    /// O((M + K) log(M + K)) time using off-stack scratch buffers pre-reserved by
    /// `pma_alloc_pages`, recording any range overlapping a quarantined PDB (or freed while
    /// `pma_quarantine_overflow` is set) in `pma_quarantined_extents` until confirmed GPU
    /// quiescence returns them. Never silently drops a free or mutates committed state on error.
    #[inline(never)]
    pub fn pma_free_pages(&mut self, pma: u64, pages: &[u64], page_size: u64) -> NvStatus {
        let Some((gpu_idx, dev_inc)) = self
            .devices
            .iter()
            .flatten()
            .find(|d| d.handle == pma)
            .map(|d| (d.gpu_index, d.gpu_incarnation))
        else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        let Some(gpu) = self.gpus[gpu_idx].as_ref() else {
            return NV_ERR_GPU_UUID_NOT_FOUND;
        };
        if page_size == 0 || !page_size.is_power_of_two() {
            return NvStatus::INVALID_ARGUMENT;
        }
        let gpu_id = gpu.desc.gpu_id;
        let fb_size_bytes = gpu.desc.fb_size_bytes;
        let has_overflow = self.pma_overflows[gpu_idx].has_any();
        let mut pma_next_phys = gpu.pma_next_phys;
        for &addr in pages {
            let Some(end) = addr.checked_add(page_size) else {
                return NvStatus::INVALID_ARGUMENT;
            };
            if addr == 0
                || (addr & (page_size - 1)) != 0
                || (fb_size_bytes != 0 && end > fb_size_bytes)
            {
                return NvStatus::INVALID_ARGUMENT;
            }
        }
        if pages.is_empty() {
            return NvStatus::OK;
        }

        // Pass 1: partition quarantined pages by each page's exact `(incarnation, frozen)` tag
        // in strictly ascending tag order before merging, so mixed batches keep every page
        // associated with its own quarantine incarnation and frozen flag without extra heap
        // allocations.
        let mut touched_quarantined = false;
        let mut prev_tag: Option<(u64, bool)> = None;
        loop {
            let mut next_tag: Option<(u64, bool)> = None;
            for &addr in pages {
                if let Some(tag) = Self::pma_page_quarantine_tag(
                    &self.quarantined_pdbs,
                    gpu_id,
                    &self.pma_overflows[gpu_idx],
                    dev_inc,
                    addr,
                    addr + page_size,
                ) {
                    if prev_tag.is_none_or(|p| tag > p) && next_tag.is_none_or(|n| tag < n) {
                        next_tag = Some(tag);
                    }
                }
            }
            let Some((tag_inc, tag_frozen)) = next_tag else {
                break;
            };
            if !touched_quarantined {
                touched_quarantined = true;
                self.pma_scratch_quarantined[gpu_idx].clear();
                self.pma_scratch_quarantined[gpu_idx].max_slots =
                    self.pma_quarantined_extents[gpu_idx].max_slots;
            }
            prev_tag = Some((tag_inc, tag_frozen));

            self.pma_scratch_extents[gpu_idx].clear();
            self.pma_scratch_extents[gpu_idx].max_slots = 0;
            for &(s, l, ext_inc, ext_frozen) in self.pma_quarantined_extents[gpu_idx].extents.iter()
            {
                if l != 0
                    && ext_inc == tag_inc
                    && ext_frozen == tag_frozen
                    && !self.pma_scratch_extents[gpu_idx].extents.try_push((s, l))
                {
                    return NV_ERR_INSUFFICIENT_RESOURCES;
                }
            }
            self.pma_scratch_pages.clear();
            for &addr in pages {
                if Self::pma_page_quarantine_tag(
                    &self.quarantined_pdbs,
                    gpu_id,
                    &self.pma_overflows[gpu_idx],
                    dev_inc,
                    addr,
                    addr + page_size,
                ) == Some((tag_inc, tag_frozen))
                    && !self.pma_scratch_pages.try_push(addr)
                {
                    return NV_ERR_INSUFFICIENT_RESOURCES;
                }
            }
            Self::heapsort_u64(self.pma_scratch_pages.as_mut_slice());
            Self::heapsort_extents(self.pma_scratch_extents[gpu_idx].extents.as_mut_slice());
            if !Self::pma_merge_quarantined_sorted(
                self.pma_scratch_extents[gpu_idx].extents.as_slice(),
                self.pma_scratch_pages.as_slice(),
                page_size,
                tag_inc,
                tag_frozen,
                &mut self.pma_scratch_quarantined[gpu_idx],
            ) {
                return NV_ERR_INSUFFICIENT_RESOURCES;
            }
        }
        if touched_quarantined {
            // Preserve all existing quarantined extents whose `(incarnation, frozen)` tag did not
            // appear in this batch. The prefix `[..merged_len]` is sorted by `(inc, frozen)`
            // because the loop above emitted tags in strictly ascending order.
            let merged_len = self.pma_scratch_quarantined[gpu_idx].extents.len();
            for &(s, l, ext_inc, ext_frozen) in self.pma_quarantined_extents[gpu_idx].extents.iter()
            {
                if l == 0 {
                    continue;
                }
                let already_merged = self.pma_scratch_quarantined[gpu_idx].extents.as_slice()
                    [..merged_len]
                    .binary_search_by(|e| (e.2, e.3).cmp(&(ext_inc, ext_frozen)))
                    .is_ok();
                if !already_merged
                    && (!self.pma_scratch_quarantined[gpu_idx].can_push()
                        || !self.pma_scratch_quarantined[gpu_idx]
                            .extents
                            .try_push((s, l, ext_inc, ext_frozen)))
                {
                    return NV_ERR_INSUFFICIENT_RESOURCES;
                }
            }
        }

        // Pass 2: sort and coalesce all normal freed pages with existing free extents in
        // O((M + K) log(M + K)), rewinding `pma_next_phys` on any contiguous tail run.
        let mut touched_free = false;
        self.pma_scratch_pages.clear();
        if !has_overflow {
            for &addr in pages {
                if Self::pma_range_overlaps_quarantined_pdb(
                    &self.quarantined_pdbs,
                    gpu_id,
                    addr,
                    addr + page_size,
                )
                .is_none()
                    && !self.pma_scratch_pages.try_push(addr)
                {
                    return NV_ERR_INSUFFICIENT_RESOURCES;
                }
            }
        }
        if !self.pma_scratch_pages.is_empty() {
            touched_free = true;
            Self::heapsort_u64(self.pma_scratch_pages.as_mut_slice());
            self.pma_scratch_extents[gpu_idx].clear();
            self.pma_scratch_extents[gpu_idx].max_slots = 0;
            for &(s, l) in self.pma_free_extents[gpu_idx].extents.iter() {
                if l != 0 && !self.pma_scratch_extents[gpu_idx].extents.try_push((s, l)) {
                    return NV_ERR_INSUFFICIENT_RESOURCES;
                }
            }
            Self::heapsort_extents(self.pma_scratch_extents[gpu_idx].extents.as_mut_slice());
            self.pma_scratch_merged[gpu_idx].clear();
            self.pma_scratch_merged[gpu_idx].max_slots = self.pma_free_extents[gpu_idx].max_slots;
            if !Self::pma_merge_free_sorted(
                self.pma_scratch_extents[gpu_idx].extents.as_slice(),
                self.pma_scratch_pages.as_slice(),
                page_size,
                &mut pma_next_phys,
                &mut self.pma_scratch_merged[gpu_idx],
            ) {
                return NV_ERR_INSUFFICIENT_RESOURCES;
            }
        }

        if touched_free {
            core::mem::swap(
                &mut self.pma_free_extents[gpu_idx],
                &mut self.pma_scratch_merged[gpu_idx],
            );
        }
        if touched_quarantined {
            core::mem::swap(
                &mut self.pma_quarantined_extents[gpu_idx],
                &mut self.pma_scratch_quarantined[gpu_idx],
            );
        }
        if let Some(gpu) = self.gpus[gpu_idx].as_mut() {
            gpu.pma_next_phys = pma_next_phys;
            gpu.pma_allocated_pages = gpu.pma_allocated_pages.saturating_sub(pages.len());
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceCslInitContext` (`nv_uvm_interface.c:1584-1612`).
    pub fn csl_init_context(&mut self, channel: u64) -> Result<u64, NvStatus> {
        if !self.conf_computing_enabled {
            return Err(NV_ERR_NOT_SUPPORTED);
        }
        if !self.channels.iter().flatten().any(|c| c.handle == channel) {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        }
        let handle = self.alloc_handle();
        for slot in self.csl_contexts.iter_mut() {
            if slot.is_none() {
                *slot = Some(CslContextSlot {
                    handle,
                    channel_handle: channel,
                    key_rotation_id: 1,
                    iv_counter: 1,
                    message_pool_remaining: 1u64 << 32,
                    bytes_encrypted: 0,
                });
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceDeinitCslContext` (`nv_uvm_interface.c:1614-1620`).
    pub fn deinit_csl_context(&mut self, csl_ctx: u64) -> NvStatus {
        for slot in self.csl_contexts.iter_mut() {
            if slot.is_some_and(|c| c.handle == csl_ctx) {
                *slot = None;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// `nvUvmInterfaceCslRotateKey` (`nv_uvm_interface.c:1622-1638`).
    pub fn csl_rotate_key(&mut self, ctx_handles: &[u64]) -> NvStatus {
        if ctx_handles.is_empty() {
            return NvStatus::INVALID_ARGUMENT;
        }
        for &h in ctx_handles {
            let Some(slot) = self
                .csl_contexts
                .iter_mut()
                .flatten()
                .find(|c| c.handle == h)
            else {
                return NV_ERR_INVALID_OBJECT_HANDLE;
            };
            slot.key_rotation_id = slot.key_rotation_id.wrapping_add(1);
            slot.iv_counter = 1;
            slot.message_pool_remaining = 1u64 << 32;
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceCslRotateIv` (`nv_uvm_interface.c:1640-1650`).
    pub fn csl_rotate_iv(&mut self, csl_ctx: u64) -> NvStatus {
        let Some(slot) = self
            .csl_contexts
            .iter_mut()
            .flatten()
            .find(|c| c.handle == csl_ctx)
        else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        slot.iv_counter = slot.iv_counter.wrapping_add(1);
        NvStatus::OK
    }

    /// `nvUvmInterfaceCslIncrementIv` (`nv_uvm_interface.c:1726-1738`).
    pub fn csl_increment_iv(&mut self, csl_ctx: u64, increment: u64) -> Result<u64, NvStatus> {
        let Some(slot) = self
            .csl_contexts
            .iter_mut()
            .flatten()
            .find(|c| c.handle == csl_ctx)
        else {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        };
        slot.iv_counter = slot.iv_counter.wrapping_add(increment);
        Ok(slot.iv_counter)
    }

    /// `nvUvmInterfaceCslQueryMessagePool` (`nv_uvm_interface.c:1713-1724`).
    pub fn csl_query_message_pool(&self, csl_ctx: u64) -> Result<u64, NvStatus> {
        let slot = self
            .csl_contexts
            .iter()
            .flatten()
            .find(|c| c.handle == csl_ctx)
            .ok_or(NV_ERR_INVALID_OBJECT_HANDLE)?;
        Ok(slot.message_pool_remaining)
    }

    /// `nvUvmInterfaceCslLogEncryption` (`nv_uvm_interface.c:1740-1751`).
    pub fn csl_log_encryption(&mut self, csl_ctx: u64, buffer_size: u32) -> NvStatus {
        let Some(slot) = self
            .csl_contexts
            .iter_mut()
            .flatten()
            .find(|c| c.handle == csl_ctx)
        else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        slot.bytes_encrypted = slot.bytes_encrypted.saturating_add(u64::from(buffer_size));
        slot.message_pool_remaining = slot.message_pool_remaining.saturating_sub(1);
        NvStatus::OK
    }

    /// `nvUvmInterfaceCslEncrypt` (`nv_uvm_interface.c:1652-1669`).
    /// Confidential Computing AES-GCM hardware offload is not wired yet; fail closed with
    /// `NV_ERR_NOT_SUPPORTED` instead of copying plaintext and returning `OK`.
    pub fn csl_encrypt(&mut self, csl_ctx: u64, input: &[u8], output: &mut [u8]) -> NvStatus {
        if input.len() != output.len() {
            return NvStatus::INVALID_ARGUMENT;
        }
        if !self
            .csl_contexts
            .iter()
            .flatten()
            .any(|c| c.handle == csl_ctx)
        {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        NV_ERR_NOT_SUPPORTED
    }

    /// `nvUvmInterfaceCslDecrypt` (`nv_uvm_interface.c:1671-1697`).
    /// Confidential Computing AES-GCM hardware offload is not wired yet; fail closed with
    /// `NV_ERR_NOT_SUPPORTED` instead of returning `OK` without authenticated decryption.
    pub fn csl_decrypt(&self, csl_ctx: u64, input: &[u8], output: &mut [u8]) -> NvStatus {
        if input.len() != output.len() {
            return NvStatus::INVALID_ARGUMENT;
        }
        if !self
            .csl_contexts
            .iter()
            .flatten()
            .any(|c| c.handle == csl_ctx)
        {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        NV_ERR_NOT_SUPPORTED
    }

    /// `nvUvmInterfaceCslSign` (`nv_uvm_interface.c:1699-1711`).
    /// Confidential Computing signing is not wired yet; fail closed with `NV_ERR_NOT_SUPPORTED`
    /// instead of returning an all-zero tag with `OK`.
    pub fn csl_sign(&self, csl_ctx: u64, _input: &[u8], _auth_tag: &mut [u8; 16]) -> NvStatus {
        if !self
            .csl_contexts
            .iter()
            .flatten()
            .any(|c| c.handle == csl_ctx)
        {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        NV_ERR_NOT_SUPPORTED
    }

    /// R620 `nvUvmInterfaceAccessBitsBufAlloc`: allocates a tracked per-GPU access-bits
    /// buffer slot (`NVC763` / `MMU_VIDMEM_ACCESS_BIT_BUFFER` semantics), released on
    /// `access_bits_buf_free`, `device_destroy`, or `session_destroy`.
    pub fn access_bits_buf_alloc(&mut self, device: u64) -> Result<u64, NvStatus> {
        let fb_size_bytes = self.device_gpu(device)?.fb_size_bytes;
        // R620 stores this handle in NvHandle (NvU32). Reject before consuming a
        // handle or creating a slot once the shared counter leaves that range.
        if self.next_handle > u32::MAX as u64 {
            return Err(NV_ERR_INSUFFICIENT_RESOURCES);
        }
        let handle = self.alloc_handle();
        let total_64k_pages = fb_size_bytes / 0x10000;
        let active_bits = if total_64k_pages == 0 {
            (UVM_ACCESS_BITS_WORDS * 64) as u64
        } else {
            total_64k_pages.min((UVM_ACCESS_BITS_WORDS * 64) as u64)
        };
        for slot in self.access_bits_bufs.iter_mut() {
            if !slot.in_use {
                slot.in_use = true;
                slot.hw_populated = false;
                slot.gsp_backed = false;
                slot.handle = handle;
                slot.device_handle = device;
                slot.dirty_bits = false;
                slot.granularity = 0; // NVC763_CTRL_VIDMEM_ACCESS_BIT_BUFFER_GRANULARITY_64KB
                for i in 0..UVM_ACCESS_BITS_WORDS {
                    let word_start = (i as u64) * 64;
                    let mask = if active_bits <= word_start {
                        0u64
                    } else if active_bits - word_start >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << (active_bits - word_start)) - 1
                    };
                    slot.enabled_mask[i] = core::hint::black_box(mask);
                    slot.live_bits[i] = core::hint::black_box(0u64);
                    slot.accumulated_bits[i] = core::hint::black_box(0u64);
                    slot.prev_bits[i] = core::hint::black_box(0u64);
                }
                return Ok(handle);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// Marks whether `(device, handle)` is backed by a live GSP-RM `0xc763`/`0xc863` object.
    pub fn access_bits_buf_set_gsp_backed(&mut self, device: u64, handle: u64, backed: bool) {
        for slot in self.access_bits_bufs.iter_mut() {
            if slot.in_use && slot.handle == handle && slot.device_handle == device {
                slot.gsp_backed = backed;
                return;
            }
        }
    }

    /// Returns whether `(device, handle)` is backed by a live GSP-RM `0xc763`/`0xc863` object.
    pub fn access_bits_buf_is_gsp_backed(&self, device: u64, handle: u64) -> bool {
        self.access_bits_bufs.iter().any(|slot| {
            slot.in_use && slot.handle == handle && slot.device_handle == device && slot.gsp_backed
        })
    }

    /// Collects `(gpu_id, handle_u32)` pairs for all GSP-backed access-bits buffer slots owned by `device`.
    pub fn collect_access_bits_bufs_for_device(
        &self,
        device: u64,
        out: &mut [core::mem::MaybeUninit<(u32, u32)>; MAX_UVM_ACCESS_BITS_BUFS],
    ) -> usize {
        let Some((gpu_id, _)) = self.device_hw_ids(device) else {
            return 0;
        };
        let mut n = 0usize;
        for slot in self.access_bits_bufs.iter() {
            if slot.in_use && slot.gsp_backed && slot.device_handle == device && n < out.len() {
                out[n].write((gpu_id, slot.handle as u32));
                n += 1;
            }
        }
        n
    }

    /// Collects `(gpu_id, handle_u32)` pairs for all GSP-backed access-bits buffer slots owned by `session`.
    pub fn collect_access_bits_bufs_for_session(
        &self,
        session: u64,
        out: &mut [core::mem::MaybeUninit<(u32, u32)>; MAX_UVM_ACCESS_BITS_BUFS],
    ) -> usize {
        let mut n = 0usize;
        for slot in self.access_bits_bufs.iter() {
            if !slot.in_use || !slot.gsp_backed || n >= out.len() {
                continue;
            }
            let dev_in_session = self
                .devices
                .iter()
                .flatten()
                .any(|d| d.handle == slot.device_handle && d.session_handle == session);
            if dev_in_session {
                if let Some((gpu_id, _)) = self.device_hw_ids(slot.device_handle) {
                    out[n].write((gpu_id, slot.handle as u32));
                    n += 1;
                }
            }
        }
        n
    }

    /// Validates that `(device, handle)` refers to an active allocated access-bits buffer slot.
    pub fn access_bits_buf_has_slot(&self, device: u64, handle: u64) -> NvStatus {
        if handle == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if let Err(st) = self.device_gpu(device) {
            return st;
        }
        if self
            .access_bits_bufs
            .iter()
            .any(|slot| slot.in_use && slot.handle == handle && slot.device_handle == device)
        {
            NvStatus::OK
        } else {
            NV_ERR_INVALID_OBJECT_HANDLE
        }
    }

    /// Reads the allocation metadata (`dirty_bits`, `granularity`, `enabled_mask`) for an
    /// allocated access-bits buffer slot, matching `nvGpuOpsAccessBitsBufAlloc` output fields.
    pub fn access_bits_buf_get_info(
        &self,
        device: u64,
        handle: u64,
        dirty_out: &mut bool,
        granularity_out: &mut u32,
        enabled_mask_out: &mut [u64; UVM_ACCESS_BITS_WORDS],
    ) -> NvStatus {
        if handle == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if let Err(st) = self.device_gpu(device) {
            return st;
        }
        for slot in self.access_bits_bufs.iter() {
            if slot.in_use && slot.handle == handle && slot.device_handle == device {
                *dirty_out = slot.dirty_bits;
                *granularity_out = slot.granularity;
                for i in 0..UVM_ACCESS_BITS_WORDS {
                    enabled_mask_out[i] = core::hint::black_box(slot.enabled_mask[i]);
                }
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// Updates a live 64-bit word in an allocated access-bits buffer slot (used by MMU/BAR0
    /// access-bit readers and deterministic parity tests).
    pub fn access_bits_buf_set_live_word(
        &mut self,
        device: u64,
        handle: u64,
        word_idx: usize,
        bits: u64,
    ) -> NvStatus {
        if handle == 0 || word_idx >= UVM_ACCESS_BITS_WORDS {
            return NvStatus::INVALID_ARGUMENT;
        }
        if let Err(st) = self.device_gpu(device) {
            return st;
        }
        for slot in self.access_bits_bufs.iter_mut() {
            if slot.in_use && slot.handle == handle && slot.device_handle == device {
                slot.live_bits[word_idx] = bits;
                slot.hw_populated = true;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// R620 `nvUvmInterfaceAccessBitsBufFree`: releases a tracked access-bits buffer slot.
    pub fn access_bits_buf_free(&mut self, device: u64, handle: u64) -> NvStatus {
        if handle == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if let Err(st) = self.device_gpu(device) {
            return st;
        }
        for slot in self.access_bits_bufs.iter_mut() {
            if slot.in_use && slot.handle == handle && slot.device_handle == device {
                slot.in_use = false;
                slot.handle = 0;
                slot.device_handle = 0;
                return NvStatus::OK;
            }
        }
        NV_ERR_INVALID_OBJECT_HANDLE
    }

    /// R620 `nvUvmInterfaceAccessBitsDump`: executes `NVC763_CTRL_CMD_VIDMEM_ACCESS_BIT_DUMP`
    /// semantics (`AGGREGATE` = 0, `DIFF` = 1, `CURRENT` = 2) over the 64-word access-bit
    /// vector masked by `enabled_mask`, returning the total number of set bits in the snapshot.
    pub fn access_bits_buf_dump(
        &mut self,
        device: u64,
        handle: u64,
        mode: u32,
        mut out_bits: Option<&mut [u64; UVM_ACCESS_BITS_WORDS]>,
    ) -> Result<u32, NvStatus> {
        if handle == 0 || mode > UVM_ACCESS_BITS_DUMP_MODE_CURRENT {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let _ = self.device_gpu(device)?;
        for slot in self.access_bits_bufs.iter_mut() {
            if slot.in_use && slot.handle == handle && slot.device_handle == device {
                if !slot.hw_populated {
                    return Err(NV_ERR_NOT_SUPPORTED);
                }
                let mut total_set_bits: u32 = 0;
                for i in 0..UVM_ACCESS_BITS_WORDS {
                    let masked = slot.live_bits[i] & slot.enabled_mask[i];
                    let word = match mode {
                        UVM_ACCESS_BITS_DUMP_MODE_AGGREGATE => {
                            slot.accumulated_bits[i] |= masked;
                            slot.prev_bits[i] = masked;
                            slot.accumulated_bits[i]
                        }
                        UVM_ACCESS_BITS_DUMP_MODE_DIFF => {
                            let diff = masked & !slot.prev_bits[i];
                            slot.prev_bits[i] = masked;
                            diff
                        }
                        UVM_ACCESS_BITS_DUMP_MODE_CURRENT => {
                            slot.accumulated_bits[i] = core::hint::black_box(0u64);
                            slot.prev_bits[i] = masked;
                            masked
                        }
                        _ => return Err(NvStatus::INVALID_ARGUMENT),
                    };
                    if let Some(ref mut out) = out_bits {
                        out[i] = core::hint::black_box(word);
                    }
                    total_set_bits = total_set_bits.saturating_add(word.count_ones());
                }
                return Ok(total_set_bits);
            }
        }
        Err(NV_ERR_INVALID_OBJECT_HANDLE)
    }

    /// R620 `nvUvmInterfaceRegisterUvmEvents`: registers UVM event callbacks (`cookie != 0`).
    pub fn register_uvm_events(&mut self, cookie: usize) -> NvStatus {
        if cookie == 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if self.uvm_events_cookie == 0 {
            self.uvm_events_cookie = cookie;
        }
        NvStatus::OK
    }

    /// R620 `nvUvmInterfaceDeRegisterUvmEvents`: unregisters UVM event callbacks.
    pub fn deregister_uvm_events(&mut self) {
        self.uvm_events_cookie = 0;
    }
}

/// Returns the exact bare-metal BAR0 offsets for `(TIME_0, TIME_1)` matching `_nv029315rm`:
/// - Maxwell / Pascal (`arch < 0x140`): `(0x9400, 0x9410)` (`NV_PTIMER_TIME_0/1`)
/// - Volta (`0x140 <= arch < 0x160`): `(0x81_0080, 0x81_0084)` (`VOLTA_USERMODE_A + 0x80/0x84`)
/// - Turing / Ampere / Ada / Hopper / Blackwell (`arch >= 0x160`):
///   `(0x00bb_0080, 0x00bb_0084)` (`NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET (0xb8_0000) + 0x30080/0x30084`).
pub const fn usermode_time_bar0_offsets(family: ArchFamily) -> (u64, u64) {
    match family {
        ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal => (0x9400, 0x9410),
        ArchFamily::Volta => (0x0081_0080, 0x0081_0084),
        ArchFamily::Turing
        | ArchFamily::Ampere
        | ArchFamily::Ada
        | ArchFamily::Hopper
        | ArchFamily::Blackwell1
        | ArchFamily::Blackwell2
        | ArchFamily::Rubin => (0x00bb_0080, 0x00bb_0084),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::multi_gpu::{arch_nvlink_uvm_type, nvlink_line_rate_mbps};

    #[test]
    fn uvm_interface_lifecycle_and_gv100_queries() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid0 = [0x11u8; 16];
        let uuid1 = [0x22u8; 16];

        // Callback registration rules (`nv_uvm_interface.c:1055-1070`).
        assert_eq!(reg.register_uvm_callbacks(0), NvStatus::INVALID_ARGUMENT);
        assert_eq!(reg.register_uvm_callbacks(0xdead_beef), NvStatus::OK);
        assert_eq!(reg.register_uvm_callbacks(0xfeed_face), NV_ERR_IN_USE);
        assert!(reg.uvm_callbacks_registered());

        let mut v100_0 = UvmGpuDescriptor::tesla_v100_32gb(uuid0);
        v100_0.bar0_vaddr = 0x1000;
        reg.add_probed_gpu(v100_0).unwrap();
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid1))
            .unwrap();

        // Ref-counted GPU registration.
        assert_eq!(
            reg.register_gpu(&[0x99u8; 16]),
            Err(NV_ERR_GPU_UUID_NOT_FOUND)
        );
        let plat0 = reg.register_gpu(&uuid0).unwrap();
        assert_eq!(plat0.dma_addressable_limit, (1u64 << 47) - 1);
        reg.register_gpu(&uuid0).unwrap();
        assert_eq!(reg.gpu_refcount(&uuid0), 2);
        reg.unregister_gpu(&uuid0);
        assert_eq!(reg.gpu_refcount(&uuid0), 1);

        // Session + Devices.
        let (sess, pinfo) = reg.session_create().unwrap();
        assert_eq!(pinfo.ats_supported, 0);
        assert_eq!(pinfo.conf_computing_enabled, 0);
        let d0 = reg.device_create(sess, &uuid0).unwrap();
        let d1 = reg.device_create(sess, &uuid1).unwrap();

        // GPU info, FB info, ECC, NVLink, Fault Intr ownership.
        let info = reg
            .get_gpu_info(
                &uuid0,
                UvmGpuClientInfo {
                    h_client: 0xc1d0_0001,
                    h_smc_part_ref: 0,
                },
            )
            .unwrap();
        assert_eq!(info.gpu_arch, 0x140);
        assert_eq!(info.host_class, 0xc36f);
        assert_eq!(info.ce_class, 0xc3b5);
        assert_eq!(info.compute_class, 0xc3c0);
        assert_eq!(info.access_cntr_buffer_count, 1);

        let fb = reg.get_fb_info(d0).unwrap();
        assert_eq!(fb.max_vidmem_page_size, 2 * 1024 * 1024);
        assert_eq!(fb.heap_size, 32 * 1024 * 1024);
        assert_eq!(reg.get_ecc_info(d0).unwrap().b_ecc_enabled, 1);
        assert_eq!(
            reg.get_nvlink_info(d0).unwrap().b_nvlink_recovery_enabled,
            0
        );
        assert_eq!(reg.own_page_fault_intr(d0, true), NvStatus::OK);

        // P2P NVLink2 caps between two V100s.
        let link = PeerLink {
            link_type: arch_nvlink_uvm_type(ArchFamily::Volta),
            peer_id_a_to_b: 0,
            peer_id_b_to_a: 1,
            total_line_rate_mbps: nvlink_line_rate_mbps(ArchFamily::Volta, 2),
            ..PeerLink::none()
        };
        let p2p = reg.get_p2p_caps(d0, d1, link).unwrap();
        assert_eq!(p2p.p2p_link, UvmLinkType::NvLink2 as u32);
        assert_eq!(p2p.total_link_line_rate_mbps, 50_000);

        // AddressSpace + PageDirectory + P2P object + TSG + Channel + PagingChannel + Prefetch + FatalError.
        assert_eq!(
            reg.address_space_create(d0, 0, 1 << 40, true),
            Err(NV_ERR_NOT_SUPPORTED)
        );
        let (vas, vas_info) = reg.address_space_create(d0, 0, 1 << 40, false).unwrap();
        assert_eq!(vas_info.big_page_size, 64 * 1024);
        assert_eq!(vas_info.max_subctx_count, 64);
        assert_eq!(
            reg.set_page_directory(vas, 0x10_0000, 512, true, 0),
            Ok(0x10_0000)
        );
        assert_eq!(reg.unset_page_directory(vas), NvStatus::OK);

        assert_eq!(
            reg.p2p_object_create(d0, d0),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        let p2p_h = reg.p2p_object_create(d0, d1).unwrap();
        assert_eq!(reg.p2p_object_destroy(sess, p2p_h), NvStatus::OK);

        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let ch = reg
            .channel_allocate(
                tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 1024,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        assert_eq!(reg.channel_destroy(ch), NvStatus::OK);
        assert_eq!(reg.tsg_destroy(tsg), NvStatus::OK);

        let pch = reg
            .paging_channel_allocate(d0, UvmGpuPagingChannelAllocParams { engine_index: 0 })
            .unwrap();
        assert_eq!(reg.paging_channel_destroy(pch), NvStatus::OK);
        assert_eq!(reg.toggle_prefetch_faults(d0, true), NvStatus::OK);

        // CopyEngine caps, MemoryAllocFB/Sys/Free, AccessCntr lifecycle, Fault flush, ServiceIntr.
        let ce_caps = reg.query_copy_engines_caps(d0).unwrap();
        assert_ne!(ce_caps.copy_engine_caps[0].flags & ce_cap_bits::GRCE, 0);
        assert_ne!(
            ce_caps.copy_engine_caps[3].flags & ce_cap_bits::NVLINK_P2P,
            0
        );
        assert_eq!(ce_caps.copy_engine_caps[9].flags, 0);

        let mut fb_alloc = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 64 * 1024,
            alignment: 64 * 1024,
            b_contiguous_phys_alloc: 1,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        let va_fb = reg.memory_alloc_fb(vas, 128 * 1024, &mut fb_alloc).unwrap();
        assert_ne!(fb_alloc.h_phys_handle, 0);
        assert_eq!(reg.memory_free(vas, va_fb), NvStatus::OK);
        let va_sys = reg.memory_alloc_sys(vas, 4096, &mut fb_alloc).unwrap();
        assert_eq!(reg.memory_free(vas, va_sys), NvStatus::OK);

        let ac = reg.init_access_cntr_info(d0).unwrap();
        assert_eq!(ac.buffer_size, 16 * 1024);
        assert_eq!(
            reg.enable_access_cntr(
                d0,
                ac.access_cntr_buffer_handle,
                UvmGpuAccessCntrConfig {
                    granularity: 2,
                    threshold: 64,
                }
            ),
            NvStatus::OK
        );
        assert_eq!(
            reg.disable_access_cntr(d0, ac.access_cntr_buffer_handle),
            NvStatus::OK
        );
        assert_eq!(
            reg.destroy_access_cntr_info(d0, ac.access_cntr_buffer_handle),
            NvStatus::OK
        );
        assert_eq!(reg.flush_replayable_fault_buffer(d0), NvStatus::OK);
        assert_eq!(reg.has_pending_non_replayable_faults(d0), Ok(false));
        assert_eq!(reg.service_device_interrupts_rm(d0), NvStatus::OK);

        // DupAddressSpace, DupAllocation, DupMemory/FreeDupedHandle, CpuMap/Unmap,
        // Retain/Bind/Stop/ReleaseChannel, PagingChannelsMap/Unmap/PushStream, Faults, PMA.
        let (vas2, _) = reg.dup_address_space(d0, 0xc1d0_0001, 0xbeef_0001).unwrap();
        let va2 = reg.memory_alloc_fb(vas, 4096, &mut fb_alloc).unwrap();
        let dup_va = reg.dup_allocation(vas, va2, vas2, 4096).unwrap();
        assert_eq!(reg.memory_cpu_map(vas2, dup_va, 4096), Ok(dup_va));
        assert_eq!(reg.memory_cpu_unmap(vas2, dup_va), NvStatus::OK);
        assert_eq!(reg.memory_free(vas2, dup_va), NvStatus::OK);
        assert_eq!(reg.memory_free(vas, va2), NvStatus::OK);
        let dm = reg.dup_memory(d0, 0xc1d0_0001, 0xfeed_0001).unwrap();
        assert_eq!(reg.free_duped_handle(d0, dm), NvStatus::OK);
        let rch = reg.retain_channel(vas, 0xc1d0_0001, 0xaaaa_0001).unwrap();
        assert_eq!(reg.bind_channel_resources(rch, 4), NvStatus::OK);
        assert_eq!(reg.stop_channel(rch, true), NvStatus::OK);
        assert_eq!(reg.release_channel(rch), NvStatus::OK);
        let pch2 = reg
            .paging_channel_allocate(d0, UvmGpuPagingChannelAllocParams { engine_index: 1 })
            .unwrap();
        assert_eq!(reg.paging_channels_map(vas, 0x1000, d0), Ok(0x1000));
        assert_eq!(
            reg.paging_channel_push_stream(pch2, &[0u8; 8]),
            NvStatus::OK
        );
        assert_eq!(reg.paging_channels_unmap(vas, d0), NvStatus::OK);
        assert_eq!(reg.paging_channel_destroy(pch2), NvStatus::OK);
        assert_eq!(reg.report_non_replayable_fault(d0), NvStatus::OK);
        assert_eq!(reg.get_non_replayable_faults(d0), Ok(0));
        assert_eq!(reg.get_pma_object(d0), Ok(d0));
        assert_eq!(reg.pma_register_eviction_callbacks(0x1234), NvStatus::OK);
        reg.pma_unregister_eviction_callbacks();

        // FaultInfo, ExternalAllocPtes/PhysAddrs, ChannelResourcePtes, PMA pages, CSL (non-CC).
        assert_eq!(reg.init_fault_info(d0), Ok((64 * 1024, 16 * 1024)));
        assert_eq!(reg.destroy_fault_info(d0), NvStatus::OK);
        let dm2 = reg.dup_memory(d0, 0xc1d0_0001, 0xfeed_0002).unwrap();
        assert_eq!(reg.get_external_alloc_ptes(vas, dm2, 0, 8192), Ok(2));
        assert_eq!(
            reg.get_external_alloc_phys_addrs(vas, dm2, 4096, 4096),
            Ok(0x200_1000)
        );
        assert_eq!(reg.free_duped_handle(d0, dm2), NvStatus::OK);
        assert_eq!(reg.get_channel_resource_ptes(vas, 1, 0, 4096), Ok(1));
        let mut pages = [0u64; 2];
        assert_eq!(reg.pma_alloc_pages(d0, 64 * 1024, &mut pages), NvStatus::OK);
        assert_eq!(reg.pma_pin_pages(d0, &pages, 64 * 1024), NvStatus::OK);
        assert_eq!(reg.pma_free_pages(d0, &pages, 64 * 1024), NvStatus::OK);
        assert_eq!(reg.csl_init_context(0x9999), Err(NV_ERR_NOT_SUPPORTED));

        // Confidential Computing CSL path (Hopper/Blackwell CC).
        let mut cc_reg = UvmInterfaceRegistry::new(false, true);
        cc_reg
            .add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid0))
            .unwrap();
        let (cc_s, _) = cc_reg.session_create().unwrap();
        let cc_d = cc_reg.device_create(cc_s, &uuid0).unwrap();
        let (cc_vas, _) = cc_reg
            .address_space_create(cc_d, 0, 1 << 40, false)
            .unwrap();
        let cc_tsg = cc_reg
            .tsg_allocate(
                cc_vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let cc_ch = cc_reg
            .channel_allocate(
                cc_tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        let csl = cc_reg.csl_init_context(cc_ch).unwrap();
        assert_eq!(cc_reg.csl_rotate_iv(csl), NvStatus::OK);
        assert_eq!(cc_reg.csl_increment_iv(csl, 3), Ok(5));
        let mut out_buf = [0u8; 4];
        assert_eq!(
            cc_reg.csl_encrypt(csl, &[1, 2, 3, 4], &mut out_buf),
            NV_ERR_NOT_SUPPORTED
        );
        let mut dec_buf = [0u8; 4];
        assert_eq!(
            cc_reg.csl_decrypt(csl, &out_buf, &mut dec_buf),
            NV_ERR_NOT_SUPPORTED
        );
        let mut tag = [0xffu8; 16];
        assert_eq!(
            cc_reg.csl_sign(csl, &[1, 2, 3, 4], &mut tag),
            NV_ERR_NOT_SUPPORTED
        );
        assert_eq!(cc_reg.csl_log_encryption(csl, 4), NvStatus::OK);
        assert!(cc_reg.csl_query_message_pool(csl).unwrap() < (1u64 << 32));
        assert_eq!(cc_reg.csl_rotate_key(&[csl]), NvStatus::OK);
        assert_eq!(cc_reg.deinit_csl_context(csl), NvStatus::OK);

        assert_eq!(reg.address_space_destroy(vas2), NvStatus::OK);

        assert_eq!(reg.address_space_destroy(vas), NvStatus::OK);
        assert_eq!(reg.fatal_error(), NvStatus::OK);
        reg.report_fatal_error(NvStatus(0x60));
        assert_eq!(reg.fatal_error(), NvStatus(0x60));

        // Teardown cascades devices when session is destroyed.
        assert_eq!(reg.session_destroy(sess), NvStatus::OK);
        assert_eq!(reg.query_caps(d0), Err(NV_ERR_INVALID_OBJECT_HANDLE));
        reg.deregister_uvm_ops();
        assert!(!reg.uvm_callbacks_registered());
    }

    #[test]
    fn query_copy_engines_caps_into_matches_by_value_and_zeroes_tail() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x42u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        let expected = reg.query_copy_engines_caps(dev).unwrap();
        let mut out = UvmGpuCopyEnginesCaps {
            copy_engine_caps: [UvmGpuCopyEngineCaps {
                flags: 0xffff,
                ce_pce_mask: 0xdead_beef,
            }; 64],
        };
        assert_eq!(
            reg.query_copy_engines_caps_into(dev, &mut out),
            NvStatus::OK
        );
        assert_eq!(out, expected);
        assert_eq!(out.copy_engine_caps[9].flags, 0);
        assert_eq!(out.copy_engine_caps[9].ce_pce_mask, 0);
        assert_eq!(
            reg.query_copy_engines_caps_into(0x9999, &mut out),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
    }

    #[test]
    fn usermode_time_bar0_offsets_match_nv029315rm_across_families() {
        assert_eq!(
            usermode_time_bar0_offsets(ArchFamily::Maxwell1),
            (0x9400, 0x9410)
        );
        assert_eq!(
            usermode_time_bar0_offsets(ArchFamily::Pascal),
            (0x9400, 0x9410)
        );
        assert_eq!(
            usermode_time_bar0_offsets(ArchFamily::Volta),
            (0x0081_0080, 0x0081_0084)
        );
        for fam in [
            ArchFamily::Turing,
            ArchFamily::Ampere,
            ArchFamily::Ada,
            ArchFamily::Hopper,
            ArchFamily::Blackwell1,
            ArchFamily::Blackwell2,
        ] {
            assert_eq!(usermode_time_bar0_offsets(fam), (0x00bb_0080, 0x00bb_0084));
        }
    }

    #[test]
    fn get_gpu_info_uses_per_chip_uvm_classes_for_ampere_and_pascal() {
        let mut reg = UvmInterfaceRegistry::new(false, false);

        let mut ga100 = UvmGpuDescriptor::tesla_v100_32gb([0x70u8; 16]);
        ga100.family = ArchFamily::Ampere;
        ga100.gpu_arch = 0x170;
        ga100.gpu_implementation = 0x0;
        reg.add_probed_gpu(ga100).unwrap();

        let mut ga102 = UvmGpuDescriptor::tesla_v100_32gb([0x72u8; 16]);
        ga102.family = ArchFamily::Ampere;
        ga102.gpu_arch = 0x170;
        ga102.gpu_implementation = 0x2;
        reg.add_probed_gpu(ga102).unwrap();

        let mut gp100 = UvmGpuDescriptor::tesla_v100_32gb([0x30u8; 16]);
        gp100.family = ArchFamily::Pascal;
        gp100.gpu_arch = 0x130;
        gp100.gpu_implementation = 0x0;
        reg.add_probed_gpu(gp100).unwrap();

        let mut gp102 = UvmGpuDescriptor::tesla_v100_32gb([0x32u8; 16]);
        gp102.family = ArchFamily::Pascal;
        gp102.gpu_arch = 0x130;
        gp102.gpu_implementation = 0x2;
        reg.add_probed_gpu(gp102).unwrap();

        let client = UvmGpuClientInfo {
            h_client: 0xc1d0_0001,
            h_smc_part_ref: 0,
        };

        let info_ga100 = reg.get_gpu_info(&ga100.uuid, client).unwrap();
        assert_eq!(
            (
                info_ga100.host_class,
                info_ga100.ce_class,
                info_ga100.compute_class,
                info_ga100.access_cntr_buffer_count
            ),
            (0xc56f, 0xc6b5, 0xc6c0, 1)
        );

        let info_ga102 = reg.get_gpu_info(&ga102.uuid, client).unwrap();
        assert_eq!(
            (
                info_ga102.host_class,
                info_ga102.ce_class,
                info_ga102.compute_class,
                info_ga102.access_cntr_buffer_count
            ),
            (0xc56f, 0xc7b5, 0xc7c0, 1)
        );

        let info_gp100 = reg.get_gpu_info(&gp100.uuid, client).unwrap();
        assert_eq!(
            (
                info_gp100.host_class,
                info_gp100.ce_class,
                info_gp100.compute_class,
                info_gp100.access_cntr_buffer_count
            ),
            (0xc06f, 0xc0b5, 0xc0c0, 0)
        );

        let info_gp102 = reg.get_gpu_info(&gp102.uuid, client).unwrap();
        assert_eq!(
            (
                info_gp102.host_class,
                info_gp102.ce_class,
                info_gp102.compute_class,
                info_gp102.access_cntr_buffer_count
            ),
            (0xc06f, 0xc1b5, 0xc1c0, 0)
        );
    }

    #[test]
    fn tesla_v100_16gb_and_32gb_descriptors_and_per_gpu_pma_base() {
        let uuid16 = [0x16u8; 16];
        let uuid32 = [0x32u8; 16];
        let d16 = UvmGpuDescriptor::tesla_v100(uuid16, 0x1db1 << 16, 16 * 1024 * 1024 * 1024);
        let d32 = UvmGpuDescriptor::tesla_v100(uuid32, 0x1db5 << 16, 32 * 1024 * 1024 * 1024);
        assert_eq!(d16.fb_size_bytes, 16 * 1024 * 1024 * 1024);
        assert!(d16.name.starts_with(b"Tesla V100-SXM2-16GB\0"));
        assert_eq!(d32.fb_size_bytes, 32 * 1024 * 1024 * 1024);
        assert!(d32.name.starts_with(b"Tesla V100-SXM2-32GB\0"));

        // Sub-1 GiB clamped VRAM limits must be preserved (never expanded to 32 GiB), while
        // fb_size_bytes == 0 retains the 32 GiB unknown-size fallback.
        let d_small = UvmGpuDescriptor::tesla_v100(uuid16, 0x1db1 << 16, 512 * 1024 * 1024);
        assert_eq!(d_small.fb_size_bytes, 512 * 1024 * 1024);
        assert_eq!(d_small.reserved_fb_bytes, 64 * 1024 * 1024);
        let d_unknown = UvmGpuDescriptor::tesla_v100(uuid32, 0x1db5 << 16, 0);
        assert_eq!(d_unknown.fb_size_bytes, 32 * 1024 * 1024 * 1024);
        assert_eq!(d_unknown.reserved_fb_bytes, 256 * 1024 * 1024);

        let mut reg = UvmInterfaceRegistry::new(false, false);
        reg.add_probed_gpu(d32).unwrap();
        reg.set_gpu_pma_base(&uuid32, 0x4_0000_0000);
        reg.add_probed_gpu(d16).unwrap();
        reg.set_gpu_pma_base(&uuid16, 0x2_0000_0000);

        let (sess, _) = reg.session_create().unwrap();
        let h32 = reg.device_create(sess, &uuid32).unwrap();
        let h16 = reg.device_create(sess, &uuid16).unwrap();
        assert_eq!(reg.get_fb_info(h16).unwrap().heap_size, 16 * 1024 * 1024);
        assert_eq!(reg.get_fb_info(h32).unwrap().heap_size, 32 * 1024 * 1024);

        let mut p16 = [0u64; 1];
        let mut p32 = [0u64; 1];
        assert_eq!(reg.pma_alloc_pages(h16, 0x20_0000, &mut p16), NvStatus::OK);
        assert_eq!(reg.pma_alloc_pages(h32, 0x20_0000, &mut p32), NvStatus::OK);
        assert_eq!(p16[0], 0x2_0000_0000);
        assert_eq!(p32[0], 0x4_0000_0000);

        // Re-applying the base on re-registration must not rewind past allocated pages.
        reg.set_gpu_pma_base(&uuid16, 0x2_0000_0000);
        assert_eq!(reg.pma_alloc_pages(h16, 0x20_0000, &mut p16), NvStatus::OK);
        assert_eq!(p16[0], 0x2_0020_0000);

        // R620 5 new nvUvmInterface* symbols: AccessBitsBuf* + Register/DeRegisterUvmEvents.
        let ab = reg.access_bits_buf_alloc(h32).unwrap();
        assert_ne!(ab, 0);
        // Unobserved slots fail closed with NV_ERR_NOT_SUPPORTED (never fabricate an empty snapshot).
        let mut bits = [0u64; UVM_ACCESS_BITS_WORDS];
        assert_eq!(
            reg.access_bits_buf_dump(h32, ab, UVM_ACCESS_BITS_DUMP_MODE_CURRENT, Some(&mut bits)),
            Err(NV_ERR_NOT_SUPPORTED)
        );
        assert_eq!(
            reg.access_bits_buf_dump(h32, ab, 3, Some(&mut bits)),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        // Wrong device cannot dump or free another device's access-bits buffer.
        assert_eq!(
            reg.access_bits_buf_dump(h16, ab, UVM_ACCESS_BITS_DUMP_MODE_CURRENT, None),
            Err(NV_ERR_INVALID_OBJECT_HANDLE)
        );
        assert_eq!(
            reg.access_bits_buf_free(h16, ab),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
        assert_eq!(reg.access_bits_buf_free(h32, ab), NvStatus::OK);
        // Double-free and dump-after-free are rejected.
        assert_eq!(
            reg.access_bits_buf_free(h32, ab),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
        assert_eq!(
            reg.access_bits_buf_dump(h32, ab, UVM_ACCESS_BITS_DUMP_MODE_CURRENT, None),
            Err(NV_ERR_INVALID_OBJECT_HANDLE)
        );
        assert_eq!(reg.register_uvm_events(0x1234), NvStatus::OK);
        reg.deregister_uvm_events();
        assert!(!reg.uvm_callbacks_registered());
    }

    #[test]
    fn access_bits_slots_released_on_device_and_session_destroy() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x99u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess1, _) = reg.session_create().unwrap();
        let dev1 = reg.device_create(sess1, &uuid).unwrap();

        // Fill every access-bits slot on dev1, verifying exhaustion returns INSUFFICIENT_RESOURCES.
        for _ in 0..MAX_UVM_ACCESS_BITS_BUFS {
            assert!(reg.access_bits_buf_alloc(dev1).is_ok());
        }
        assert_eq!(
            reg.access_bits_buf_alloc(dev1),
            Err(NV_ERR_INSUFFICIENT_RESOURCES)
        );

        // Destroying dev1 must release all of its access-bits buffer slots.
        reg.device_destroy(dev1);
        let dev2 = reg.device_create(sess1, &uuid).unwrap();
        for _ in 0..MAX_UVM_ACCESS_BITS_BUFS {
            assert!(reg.access_bits_buf_alloc(dev2).is_ok());
        }
        assert_eq!(
            reg.access_bits_buf_alloc(dev2),
            Err(NV_ERR_INSUFFICIENT_RESOURCES)
        );

        // Destroying the owning session must cascade through device_destroy and release
        // all access-bits buffer slots (plus child resources) owned by its devices.
        assert_eq!(reg.session_destroy(sess1), NvStatus::OK);
        let (sess2, _) = reg.session_create().unwrap();
        let dev3 = reg.device_create(sess2, &uuid).unwrap();
        let h = reg.access_bits_buf_alloc(dev3).unwrap();
        assert_eq!(
            reg.access_bits_buf_dump(dev3, h, UVM_ACCESS_BITS_DUMP_MODE_CURRENT, None),
            Err(NV_ERR_NOT_SUPPORTED)
        );
        assert_eq!(reg.access_bits_buf_free(dev3, h), NvStatus::OK);
    }

    #[test]
    fn access_bits_handle_rejects_values_outside_nv_handle_width() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0xa5u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();

        // NvHandle is NvU32: a handle above that range would truncate in the bridge.
        reg.next_handle = u32::MAX as u64 + 1;
        assert_eq!(
            reg.access_bits_buf_alloc(dev),
            Err(NV_ERR_INSUFFICIENT_RESOURCES)
        );
        assert_eq!(reg.access_bits_bufs.iter().filter(|s| s.in_use).count(), 0);

        // The rejected attempt must not consume a slot; a valid handle still works.
        reg.next_handle = 0x1000;
        let handle = reg.access_bits_buf_alloc(dev).unwrap();
        assert!(handle <= u32::MAX as u64);
        assert_eq!(reg.access_bits_buf_free(dev, handle), NvStatus::OK);
    }

    #[test]
    fn access_bits_buf_dump_matches_nvc763_aggregate_diff_current_semantics() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0xb6u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        let handle = reg.access_bits_buf_alloc(dev).unwrap();

        let mut dirty = true;
        let mut gran = 99;
        let mut mask = [0u64; UVM_ACCESS_BITS_WORDS];
        assert_eq!(
            reg.access_bits_buf_get_info(dev, handle, &mut dirty, &mut gran, &mut mask),
            NvStatus::OK
        );
        assert!(!dirty);
        assert_eq!(gran, 0);
        assert_eq!(mask[0], u64::MAX);

        // Unobserved slot fails closed before any hardware word is recorded.
        let mut out = [0u64; UVM_ACCESS_BITS_WORDS];
        assert_eq!(
            reg.access_bits_buf_dump(
                dev,
                handle,
                UVM_ACCESS_BITS_DUMP_MODE_CURRENT,
                Some(&mut out)
            ),
            Err(NV_ERR_NOT_SUPPORTED)
        );

        // Set word 0 = 0b0101 and word 1 = 0b1000; AGGREGATE ORs across dumps and advances DIFF baseline.
        assert_eq!(
            reg.access_bits_buf_set_live_word(dev, handle, 0, 0b0101),
            NvStatus::OK
        );
        assert_eq!(
            reg.access_bits_buf_set_live_word(dev, handle, 1, 0b1000),
            NvStatus::OK
        );
        assert_eq!(
            reg.access_bits_buf_dump(
                dev,
                handle,
                UVM_ACCESS_BITS_DUMP_MODE_AGGREGATE,
                Some(&mut out)
            ),
            Ok(3)
        );
        assert_eq!(out[0], 0b0101);
        assert_eq!(out[1], 0b1000);

        // Unchanged DIFF immediately after AGGREGATE reports 0 new transitions.
        assert_eq!(
            reg.access_bits_buf_dump(dev, handle, UVM_ACCESS_BITS_DUMP_MODE_DIFF, Some(&mut out)),
            Ok(0)
        );
        assert_eq!(out[0], 0);
        assert_eq!(out[1], 0);

        // Next live state changes word 0 to 0b0010 (bits 0 and 2 cleared, bit 1 set).
        // AGGREGATE preserves prior bits via bitwise OR -> 0b0111.
        assert_eq!(
            reg.access_bits_buf_set_live_word(dev, handle, 0, 0b0010),
            NvStatus::OK
        );
        assert_eq!(
            reg.access_bits_buf_dump(
                dev,
                handle,
                UVM_ACCESS_BITS_DUMP_MODE_AGGREGATE,
                Some(&mut out)
            ),
            Ok(4)
        );
        assert_eq!(out[0], 0b0111);
        assert_eq!(out[1], 0b1000);

        // CURRENT returns raw live bits (0b0010, 0b1000) and clears aggregation.
        assert_eq!(
            reg.access_bits_buf_dump(
                dev,
                handle,
                UVM_ACCESS_BITS_DUMP_MODE_CURRENT,
                Some(&mut out)
            ),
            Ok(2)
        );
        assert_eq!(out[0], 0b0010);
        assert_eq!(out[1], 0b1000);

        // After CURRENT, DIFF only reports 0 -> 1 transitions (word 0: 0b0010 -> 0b1010 => 0b1000;
        // word 1: 0b1000 -> 0b0000 => 0).
        assert_eq!(
            reg.access_bits_buf_set_live_word(dev, handle, 0, 0b1010),
            NvStatus::OK
        );
        assert_eq!(
            reg.access_bits_buf_set_live_word(dev, handle, 1, 0),
            NvStatus::OK
        );
        assert_eq!(
            reg.access_bits_buf_dump(dev, handle, UVM_ACCESS_BITS_DUMP_MODE_DIFF, Some(&mut out)),
            Ok(1)
        );
        assert_eq!(out[0], 0b1000);
        assert_eq!(out[1], 0);

        // A second DIFF with unchanged live bits reports 0 transitions.
        assert_eq!(
            reg.access_bits_buf_dump(dev, handle, UVM_ACCESS_BITS_DUMP_MODE_DIFF, Some(&mut out)),
            Ok(0)
        );
        assert_eq!(out[0], 0);

        assert_eq!(reg.access_bits_buf_free(dev, handle), NvStatus::OK);
    }

    #[test]
    fn hw_bound_channel_enumeration_and_protection_on_cascade_destroy() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x88u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();
        let (vas, _) = reg.address_space_create(dev, 0, 1u64 << 49, false).unwrap();
        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let ch = reg
            .channel_allocate(
                tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 1024,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        let chid = reg
            .channel_set_hw(ch, 1, 2, 3, 0x10_0000, 0x20_0000)
            .unwrap();

        // Cascade helpers discover the channel at every parent level.
        assert_eq!(reg.next_channel_in_tsg(tsg), Some(ch));
        assert_eq!(reg.next_channel_in_va_space(vas), Some(ch));
        assert_eq!(reg.next_channel_in_device(dev), Some(ch));
        assert_eq!(reg.next_channel_in_session(sess), Some(ch));

        // Direct session_destroy without explicit hardware unbind must retain the
        // hardware-bound channel metadata so hw_chid cannot be reused before unbind.
        assert_eq!(reg.session_destroy(sess), NvStatus::OK);
        assert_eq!(reg.channel_hw_info(ch), Some((1, 2, 3, chid)));

        // Explicit channel_destroy removes the hardware-bound channel slot cleanly.
        assert_eq!(reg.channel_destroy(ch), NvStatus::OK);
        assert_eq!(reg.channel_hw_info(ch), None);
    }

    #[test]
    fn runlist_excluding_and_p2p_cascade_drain_preserve_surviving_entries() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid_a = [0x11u8; 16];
        let uuid_b = [0x22u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid_a))
            .unwrap();
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid_b))
            .unwrap();

        let (sess1, _) = reg.session_create().unwrap();
        let dev1a = reg.device_create(sess1, &uuid_a).unwrap();
        let dev1b = reg.device_create(sess1, &uuid_b).unwrap();
        let (sess2, _) = reg.session_create().unwrap();
        let dev2a = reg.device_create(sess2, &uuid_a).unwrap();
        let dev2b = reg.device_create(sess2, &uuid_b).unwrap();

        // Two hardware channels on the same (gpu_id=1, runlist=2): excluding ch1 omits only ch1
        // while keeping ch1 registered until explicit channel_destroy.
        let (vas, _) = reg
            .address_space_create(dev1a, 0, 1u64 << 49, false)
            .unwrap();
        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let ch_params = UvmGpuChannelAllocParams {
            num_gp_fifo_entries: 1024,
            gp_fifo_loc: 1,
            gp_put_loc: 1,
        };
        let ch1 = reg.channel_allocate(tsg, ch_params).unwrap();
        let ch2 = reg.channel_allocate(tsg, ch_params).unwrap();
        let chid1 = reg
            .channel_set_hw(ch1, 1, 2, 3, 0x10_0000, 0x20_0000)
            .unwrap();
        let chid2 = reg
            .channel_set_hw(ch2, 1, 2, 3, 0x30_0000, 0x40_0000)
            .unwrap();

        let mut scratch = [(0u16, 0u16, 0u64, 0u64); 8];
        let n_all = reg.collect_runlist_channels(1, 2, &mut scratch);
        assert_eq!(n_all, 2);
        let n_excl = reg.collect_runlist_channels_excluding(1, 2, ch1, &mut scratch);
        assert_eq!(n_excl, 1);
        assert_eq!(scratch[0].1, chid2);
        assert_eq!(reg.channel_hw_info(ch1), Some((1, 2, 3, chid1)));

        // P2P objects: two in sess1 on (dev1a, dev1b) plus one surviving object in sess2.
        let p1 = reg.p2p_object_create(dev1a, dev1b).unwrap();
        let p2 = reg.p2p_object_create(dev1a, dev1b).unwrap();
        let p_other = reg.p2p_object_create(dev2a, dev2b).unwrap();

        // Draining dev1a removes p1 and p2 once each while keeping dev1a/dev1b IDs intact
        // and leaving sess2's p_other untouched.
        assert_eq!(reg.take_p2p_object_for_device(dev1a), Some((dev1a, dev1b)));
        assert_eq!(reg.take_p2p_object_for_device(dev1a), Some((dev1a, dev1b)));
        assert_eq!(reg.take_p2p_object_for_device(dev1a), None);
        assert_eq!(
            reg.p2p_object_destroy(sess1, p1),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
        assert_eq!(
            reg.p2p_object_destroy(sess1, p2),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
        assert_eq!(reg.p2p_object_devices(sess2, p_other), Some((dev2a, dev2b)));

        // Draining sess2 removes p_other once.
        assert_eq!(reg.take_p2p_object_for_session(sess2), Some((dev2a, dev2b)));
        assert_eq!(reg.take_p2p_object_for_session(sess2), None);
        assert_eq!(
            reg.p2p_object_destroy(sess2, p_other),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
    }

    #[test]
    fn gv11b_zero_fb_descriptor_gpu_fb_and_ce_info() {
        let uuid = [0x0bu8; 16];
        let desc = UvmGpuDescriptor::gv11b(uuid);
        assert!(desc.is_zero_fb());
        assert_eq!(desc.reserved_fb_bytes, 0);
        assert_eq!(desc.dma_addressable_limit, (1u64 << 40) - 1);
        assert_eq!(
            desc.dma_addressable_limit,
            (1u64 << GpuProperties::dma_bits_for_arch(ARCH_VOLTA2)) - 1
        );
        assert!(desc.name.starts_with(b"NVIDIA Jetson AGX Xavier (GV11B)\0"));

        let mut reg = UvmInterfaceRegistry::new(false, false);
        reg.add_probed_gpu(desc).unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &uuid).unwrap();

        let client = UvmGpuClientInfo {
            h_client: 0,
            h_smc_part_ref: 0,
        };
        let info = reg.get_gpu_info(&uuid, client).unwrap();
        assert_eq!((info.gpu_arch, info.gpu_implementation), (0x150, 0xb));
        assert_eq!(
            (info.host_class, info.ce_class, info.compute_class),
            (0xc36f, 0xc3b5, 0xc3c0)
        );
        assert_eq!((info.gpc_count, info.tpc_count), (1, 4));

        // Zero FB: queryFbInfo leaves every field zeroed, never "size - 1" wrapping.
        let fb = reg.get_fb_info(dev).unwrap();
        assert_eq!(fb.max_allocatable_address, 0);
        assert_eq!(fb.heap_size, 0);
        assert_eq!(fb.reserved_heap_size, 0);
        assert_eq!(fb.max_vidmem_page_size, 0);

        // Four LCEs, none of them an NVLink P2P engine.
        let caps = reg.query_copy_engines_caps(dev).unwrap();
        for (idx, ce) in caps.copy_engine_caps.iter().enumerate() {
            assert_eq!(ce.flags & ce_cap_bits::SUPPORTED != 0, idx < 4, "CE {idx}");
            assert_eq!(ce.flags & ce_cap_bits::NVLINK_P2P, 0, "CE {idx}");
        }

        // A discrete GV100 keeps nine CEs with NVLink P2P from CE 3.
        let v100 = [0x64u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(v100))
            .unwrap();
        let dev_v100 = reg.device_create(sess, &v100).unwrap();
        let caps = reg.query_copy_engines_caps(dev_v100).unwrap();
        assert_ne!(caps.copy_engine_caps[8].flags & ce_cap_bits::SUPPORTED, 0);
        assert_ne!(caps.copy_engine_caps[3].flags & ce_cap_bits::NVLINK_P2P, 0);
        assert_ne!(
            reg.get_fb_info(dev_v100).unwrap().max_allocatable_address,
            0
        );
    }

    #[test]
    fn va_and_pma_allocators_reject_overflow_and_vram_overrun() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb([0x55; 16]);
        desc.fb_size_bytes = 0x0400_0000; // 64 MiB
        reg.add_probed_gpu(desc).unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &[0x55; 16]).unwrap();

        // Overflowing internal GPU VA request returns None without mutating next_gpu_va.
        let before = reg.next_gpu_va;
        assert_eq!(reg.alloc_internal_gpu_va(u64::MAX, 0x1000), None);
        assert_eq!(reg.alloc_internal_gpu_va(0x1000, 0x3000), None);
        assert_eq!(reg.next_gpu_va, before);

        // PMA allocation exceeding VRAM fails atomically without mutating pma_next_phys.
        let mut pages = [0u64; 33]; // 33 * 2 MiB = 66 MiB > 64 MiB
        assert_eq!(
            reg.pma_alloc_pages(dev, 0x20_0000, &mut pages),
            NV_ERR_INSUFFICIENT_RESOURCES
        );
        // Smaller allocation still succeeds cleanly starting at 0x100_0000 (initial pma_next_phys).
        let mut ok_pages = [0u64; 2];
        assert_eq!(
            reg.pma_alloc_pages(dev, 0x20_0000, &mut ok_pages),
            NvStatus::OK
        );
        assert!(ok_pages[1] > ok_pages[0]);
    }

    #[test]
    fn quarantined_sysmem_and_internal_gpu_va_rollback_are_reclaimable() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb([0x77; 16]);
        desc.gpu_id = 42;
        reg.add_probed_gpu(desc).unwrap();
        let (sess, _) = reg.session_create().unwrap();
        let dev = reg.device_create(sess, &[0x77; 16]).unwrap();
        let (vas, _) = reg.address_space_create(dev, 0, 1u64 << 49, false).unwrap();

        // 1. Confirmed rollback of an internal GPFIFO VA reclaims the VA for reuse (both tail
        //    rewind and non-tail free-list reuse).
        let va1 = reg.alloc_internal_gpu_va(0x4000, 0x1000).unwrap();
        reg.release_internal_gpu_va(va1, 0x4000);
        let va1_again = reg.alloc_internal_gpu_va(0x4000, 0x1000).unwrap();
        assert_eq!(va1_again, va1);
        let va2 = reg.alloc_internal_gpu_va(0x4000, 0x1000).unwrap();
        assert!(va2 >= va1 + 0x4000);
        reg.release_internal_gpu_va(va1, 0x4000);
        let va1_reused = reg.alloc_internal_gpu_va(0x4000, 0x1000).unwrap();
        assert_eq!(va1_reused, va1);

        // 2. Quarantined failed sysmem mappings move out of `allocs`, keep `next_gpu_va`
        //    advancing, and are reclaimed on VAS/GPU teardown without exhausting `allocs`.
        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 4096,
            alignment: 4096,
            b_contiguous_phys_alloc: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        let sys_va = reg.memory_alloc_sys(vas, 0x2000, &mut info).unwrap();
        let cursor_after_alloc = reg.next_gpu_va;
        assert!(reg.quarantine_memory_alloc(vas, sys_va, 42, true));
        assert_eq!(reg.allocs.iter().flatten().count(), 0);
        assert_eq!(reg.next_gpu_va, cursor_after_alloc);
        assert!(reg.has_quarantined_allocs_for_vas(vas));
        assert!(reg.vas_quarantined_ptes_all_cleared(vas));
        assert_eq!(
            reg.next_vas_with_quarantined_allocs_in_device(dev),
            Some(vas)
        );

        // An allocation whose PTE clears were NOT confirmed blocks flush-only reclamation.
        let sys_va2 = reg.memory_alloc_sys(vas, 0x2000, &mut info).unwrap();
        assert!(reg.quarantine_memory_alloc(vas, sys_va2, 42, false));
        assert!(!reg.vas_quarantined_ptes_all_cleared(vas));

        // GPU ID 0 must NOT act as an all-GPU wildcard when reclaiming GPU 42's records.
        reg.reclaim_quarantined_allocs_for_gpu(0, 0);
        assert_eq!(reg.quarantined_allocs.iter().flatten().count(), 2);

        // Detaching on unconfirmed VAS teardown keeps GPU-owned quarantine AND preserves
        // the quarantined VA ranges until GPU quiescence.
        reg.detach_quarantined_allocs_for_vas(vas);
        assert!(!reg.has_quarantined_allocs_for_vas(vas));
        assert_eq!(reg.quarantined_allocs.iter().flatten().count(), 2);
        let probe_va = reg.memory_alloc_sys(vas, 0x2000, &mut info).unwrap();
        assert_ne!(probe_va, sys_va);
        assert_ne!(probe_va, sys_va2);
        assert_eq!(reg.memory_free(vas, probe_va), NvStatus::OK);

        // Confirmed VA-space quarantine reclaim returns its saved VA range to the allocator.
        let (vas_reclaim, _) = reg.address_space_create(dev, 0, 1u64 << 49, false).unwrap();
        let rec_va = reg
            .memory_alloc_sys(vas_reclaim, 0x2000, &mut info)
            .unwrap();
        assert!(reg.quarantine_memory_alloc(vas_reclaim, rec_va, 42, true));
        reg.reclaim_quarantined_allocs_for_vas(vas_reclaim);
        let reused_after_vas_reclaim = reg
            .memory_alloc_sys(vas_reclaim, 0x2000, &mut info)
            .unwrap();
        assert_eq!(reused_after_vas_reclaim, rec_va);
        assert_eq!(
            reg.memory_free(vas_reclaim, reused_after_vas_reclaim),
            NvStatus::OK
        );
        assert_eq!(reg.address_space_destroy(vas_reclaim), NvStatus::OK);

        // 3. Full quarantine table retains failed mappings in-place inside `allocs` so they
        //    remain discoverable for teardown and are never dropped untracked, while live
        //    lookups (`memory_free`, `dup_allocation`, `memory_cpu_map`) exclude them.
        for slot in reg.quarantined_allocs.iter_mut() {
            if slot.is_none() {
                *slot = Some(QuarantinedAllocSlot {
                    va_space_handle: 0,
                    gpu_id: 99,
                    gpu_incarnation: 0,
                    gpu_va: 0x9000,
                    length: 0x1000,
                    ptes_cleared: false,
                    permanently_frozen: false,
                });
            }
        }
        let overflow_va = reg.memory_alloc_sys(vas, 0x2000, &mut info).unwrap();
        assert!(!reg.quarantine_memory_alloc(vas, overflow_va, 42, true));
        reg.mark_vas_quarantine_overflow(vas);
        assert!(reg.has_quarantined_allocs_for_vas(vas));
        assert!(!reg.vas_quarantined_ptes_all_cleared(vas));
        assert_eq!(
            reg.memory_free(vas, overflow_va),
            NV_ERR_INVALID_OBJECT_HANDLE
        );
        assert_eq!(
            reg.dup_allocation(vas, overflow_va, vas, 4096),
            Err(NV_ERR_INVALID_OBJECT_HANDLE)
        );
        assert_eq!(
            reg.memory_cpu_map(vas, overflow_va, 0x1000),
            Err(NV_ERR_INVALID_OBJECT_HANDLE)
        );
        reg.detach_quarantined_allocs_for_vas(vas);
        assert_eq!(reg.allocs.iter().flatten().count(), 1);
        reg.reclaim_quarantined_allocs_for_gpu(42, 0);
        assert_eq!(reg.allocs.iter().flatten().count(), 0);
        assert!(reg
            .quarantined_allocs
            .iter()
            .flatten()
            .all(|q| q.gpu_id == 99));
        // Confirmed GPU-quiescence reclaim returned GPU 42's quarantined VA ranges for reuse.
        let reused_after_gpu_reclaim = reg.memory_alloc_sys(vas, 0x2000, &mut info).unwrap();
        assert!(
            reused_after_gpu_reclaim == sys_va
                || reused_after_gpu_reclaim == sys_va2
                || reused_after_gpu_reclaim == overflow_va
        );
        assert_eq!(reg.memory_free(vas, reused_after_gpu_reclaim), NvStatus::OK);
        reg.reclaim_all_quarantined_allocs();
        assert_eq!(reg.quarantined_allocs.iter().flatten().count(), 0);
    }

    #[test]
    fn internal_gpu_va_stays_within_single_512mib_pde0_window_and_gpu_id_zero_supported() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        // Oversized allocation exceeding the 512 MiB PDE0 window must be rejected before bump.
        assert_eq!(reg.alloc_internal_gpu_va(0x2000_1000, 0x1000), None);
        // Exact 512 MiB allocation fits cleanly, and any further allocation must be rejected
        // rather than crossing 0x1_2000_0000 and aliasing PDE0 slot 0.
        assert_eq!(
            reg.alloc_internal_gpu_va(0x2000_0000, 0x1000),
            Some(0x1_0000_0000)
        );
        assert_eq!(reg.alloc_internal_gpu_va(0x1000, 0x1000), None);
        reg.release_internal_gpu_va(0x1_0000_0000, 0x2000_0000);

        // Alignment gap preservation: 4 KiB @ 4 KiB then 4 KiB @ 2 MiB must track the skipped
        // [base + 4K, base + 2M) gap without letting live ranges be reused; releasing both must
        // coalesce back to the full 512 MiB window.
        let va_a = reg.alloc_internal_gpu_va(0x1000, 0x1000).unwrap();
        let va_b = reg.alloc_internal_gpu_va(0x1000, 0x20_0000).unwrap();
        assert_eq!(va_a, 0x1_0000_0000);
        assert_eq!(va_b, 0x1_0020_0000);
        // Live ranges stay reserved while allocated, yet the gap is reusable.
        let va_gap = reg.alloc_internal_gpu_va(0x1000, 0x1000).unwrap();
        assert_eq!(va_gap, 0x1_0000_1000);
        reg.release_internal_gpu_va(va_gap, 0x1000);
        reg.release_internal_gpu_va(va_a, 0x1000);
        reg.release_internal_gpu_va(va_b, 0x1000);
        assert_eq!(
            reg.alloc_internal_gpu_va(0x2000_0000, 0x1000),
            Some(0x1_0000_0000)
        );
        reg.release_internal_gpu_va(0x1_0000_0000, 0x2000_0000);

        // Live legacy GPU with PCI ID 0 and BAR0 0 (`live_probe == true`) resolves to Some(0),
        // while unprobed synthetic descriptors (`live_probe == false`, `gpu_id == 0`) resolve to None.
        let synthetic_uuid = [0x11u8; 16];
        let mut synth = UvmGpuDescriptor::tesla_v100_32gb(synthetic_uuid);
        synth.gpu_id = 0;
        synth.bar0_vaddr = 0;
        reg.add_probed_gpu(synth).unwrap();
        assert_eq!(reg.gpu_id_for_uuid(&synthetic_uuid), None);

        let live_zero_uuid = [0x22u8; 16];
        let mut live0 = UvmGpuDescriptor::tesla_v100_32gb(live_zero_uuid);
        live0.gpu_id = 0;
        live0.bar0_vaddr = 0;
        live0.live_probe = true;
        reg.add_probed_gpu(live0).unwrap();
        assert_eq!(reg.gpu_id_for_uuid(&live_zero_uuid), Some(0));

        // Channel GPFIFO VA retention across failed teardown and release on confirmed quiescence.
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &live_zero_uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let ch = reg
            .channel_allocate(
                tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        let gp_va = reg.alloc_internal_gpu_va(0x1000, 0x1000).unwrap();
        reg.channel_set_hw(ch, 0, 6, 32, 0x20_0000, 0x90_0000);
        reg.channel_set_hw_gpfifo(ch, gp_va, 0x1000, 0x10_0000, 0x11_0000);
        assert!(reg.channel_is_live(ch, tsg));
        assert!(reg.channel_exists(ch));
        reg.channel_mark_teardown_failed(ch);
        assert!(!reg.channel_is_live(ch, tsg));
        assert!(reg.channel_exists(ch));
        let mut rl = [(0u16, 0u16, 0u64, 0u64); 4];
        assert_eq!(reg.collect_runlist_channels(0, 6, &mut rl), 0);
        assert_eq!(reg.next_channel_in_device(d), None);

        // Destroying the TSG must NOT let a newly allocated TSG on GPU 0 reuse hardware
        // TSG ID 32 while the failed channel still references it.
        assert_eq!(reg.tsg_destroy(tsg), NvStatus::OK);
        assert!(reg.channel_exists(ch));
        let tsg2 = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let (_, _, _, _, _, _, hw_tsg_id2) = reg.tsg_hw_info(tsg2).unwrap();
        assert_eq!(hw_tsg_id2, 33);

        // Cannot reuse the full 512 MiB window while gp_va is held by the failed channel.
        assert_eq!(reg.alloc_internal_gpu_va(0x2000_0000, 0x1000), None);
        assert_eq!(reg.purge_teardown_failed_channels(0, 0), 1);
        assert!(!reg.channel_exists(ch));
        assert_eq!(
            reg.alloc_internal_gpu_va(0x2000_0000, 0x1000),
            Some(0x1_0000_0000)
        );
        reg.release_internal_gpu_va(0x1_0000_0000, 0x2000_0000);

        // After quiescence purge clears ch, hardware TSG ID 32 becomes reusable again.
        let tsg3 = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let (_, _, _, _, _, _, hw_tsg_id3) = reg.tsg_hw_info(tsg3).unwrap();
        assert_eq!(hw_tsg_id3, 32);

        // Unpublished channel GPFIFO quarantine: fill all `quarantined_allocs` slots so
        // `quarantine_unpublished_gpfifo` takes the full-table overflow path (retaining the
        // channel slot with `teardown_failed = true`), and verify ONLY purging the matching
        // GPU returns its VA span.
        for slot in reg.quarantined_allocs.iter_mut() {
            *slot = Some(QuarantinedAllocSlot {
                va_space_handle: 0,
                gpu_id: 99,
                gpu_incarnation: 0,
                gpu_va: 0,
                length: 0,
                ptes_cleared: false,
                permanently_frozen: false,
            });
        }
        let ch_q = reg
            .channel_allocate(
                tsg3,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        let gp_q = reg.alloc_internal_gpu_va(0x2000, 0x1000).unwrap();
        reg.quarantine_unpublished_gpfifo(ch_q, 7, gp_q, 0x2000);
        assert!(reg.channel_exists(ch_q));
        assert_eq!(reg.alloc_internal_gpu_va(0x2000_0000, 0x1000), None);
        // Purging a different GPU must NOT release ch_q's unpublished GPFIFO span.
        assert_eq!(reg.purge_teardown_failed_channels(8, 0), 0);
        reg.reclaim_quarantined_allocs_for_gpu(8, 0);
        assert_eq!(reg.alloc_internal_gpu_va(0x2000_0000, 0x1000), None);
        // Purging matching GPU 7 releases ch_q and restores the full 512 MiB window.
        assert_eq!(reg.purge_teardown_failed_channels(7, 0), 1);
        assert!(!reg.channel_exists(ch_q));
        assert_eq!(
            reg.alloc_internal_gpu_va(0x2000_0000, 0x1000),
            Some(0x1_0000_0000)
        );
        reg.release_internal_gpu_va(0x1_0000_0000, 0x2000_0000);
        reg.reclaim_quarantined_allocs_for_gpu(99, 0);

        // Repeated 64 MiB unmapped FB alloc + address_space_destroy without memory_free must not
        // exhaust the 512 MiB internal VA window across >8 cycles.
        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 4096,
            alignment: 4096,
            b_contiguous_phys_alloc: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        for _ in 0..10 {
            let (v, _) = reg
                .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
                .unwrap();
            let va = reg.memory_alloc_fb(v, 0x0400_0000, &mut info).unwrap();
            assert!(va >= 0x1_0000_0000);
            assert_eq!(reg.address_space_destroy(v), NvStatus::OK);
        }
    }

    #[test]
    fn internal_gpu_va_never_drops_free_after_1024_alignment_gaps() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        // Create 1,030 persistent 4 KiB alignment gaps by alternating 12 KiB (4 KiB-aligned)
        // allocations with 16 KiB (16 KiB-aligned) allocations: every request is strictly larger
        // than the 4 KiB gap left behind, so earlier gaps stay free and accumulate past 1,024.
        let mut allocs = [(0u64, 0u64); 2060];
        for i in 0..1030 {
            let a = reg.alloc_internal_gpu_va(0x3000, 0x1000).unwrap();
            allocs[i * 2] = (a, 0x3000u64);
            let b = reg.alloc_internal_gpu_va(0x4000, 0x4000).unwrap();
            allocs[i * 2 + 1] = (b, 0x4000u64);
        }
        let gaps_before = reg.free_internal_vas.iter().filter(|s| s.is_some()).count();
        assert_eq!(
            gaps_before, 1030,
            "allocator stress fixture must accumulate >1,024 distinct free gaps"
        );
        let gp1 = reg.alloc_internal_gpu_va(0x4000, 0x1000).unwrap();
        let gp2 = reg.alloc_internal_gpu_va(0x4000, 0x1000).unwrap();
        let gp3 = reg.alloc_internal_gpu_va(0x4000, 0x1000).unwrap();
        // Free the middle GPFIFO first; it MUST be recorded, never dropped.
        reg.release_internal_gpu_va(gp2, 0x4000);
        assert_eq!(
            reg.free_internal_vas.iter().filter(|s| s.is_some()).count(),
            1031
        );
        reg.release_internal_gpu_va(gp1, 0x4000);
        reg.release_internal_gpu_va(gp3, 0x4000);
        for (va, len) in allocs {
            reg.release_internal_gpu_va(va, len);
        }
        assert_eq!(reg.active_internal_va_allocs, 0);
        assert_eq!(
            reg.free_internal_vas.iter().filter(|s| s.is_some()).count(),
            0
        );
        // Entire 512 MiB window must be recoverable once all allocations are released.
        assert_eq!(
            reg.alloc_internal_gpu_va(0x2000_0000, 0x1000),
            Some(0x1_0000_0000)
        );
    }

    #[test]
    fn teardown_failed_channel_detected_and_excluded_from_vas_channels() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x44u8; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb(uuid);
        desc.gpu_id = 7;
        desc.bar0_vaddr = 0x1000;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas, 0x5000, 0x6000);
        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let ch_ok = reg
            .channel_allocate(
                tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        let ch_bad = reg
            .channel_allocate(
                tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        reg.channel_set_hw(ch_ok, 7, 6, 32, 0x8_0000, 0x90_0000);
        reg.channel_set_hw_gpfifo(ch_ok, 0x1_0000_0000, 0x1000, 0x5000, 0x6000);
        reg.channel_set_hw(ch_bad, 7, 6, 32, 0x9_0000, 0x91_0000);
        reg.channel_set_hw_gpfifo(ch_bad, 0x1_0000_1000, 0x1000, 0x5000, 0x6000);
        let (_, _, ch_ok_hw_tsg, ch_ok_hw_chid) = reg.channel_hw_info(ch_ok).unwrap();
        assert!(!reg.vas_has_teardown_failed_channel(vas, 7, 0x5000));
        let mut buf = [(0u32, 0u32, 0u64); 8];
        assert_eq!(reg.collect_vas_channels(vas, &mut buf), 2);

        // Once ch_bad fails teardown, `vas_has_teardown_failed_channel` detects it and
        // `collect_vas_channels` excludes it so a page-directory switch can never resume it.
        reg.channel_mark_teardown_failed(ch_bad);
        assert!(reg.vas_has_teardown_failed_channel(vas, 7, 0x5000));
        assert_eq!(reg.collect_vas_channels(vas, &mut buf), 1);
        assert_eq!(buf[0].0, u32::from(ch_ok_hw_tsg));
        assert_eq!(buf[0].1, u32::from(ch_ok_hw_chid));

        // Even after TSG teardown detaches `ch_bad.tsg_handle = 0`, matching `(gpu_id, old_pde3)`
        // still reports the pending teardown failure until the GPU purges it.
        assert_eq!(reg.tsg_destroy(tsg), NvStatus::OK);
        assert!(reg.vas_has_teardown_failed_channel(vas, 7, 0x5000));
        assert_eq!(reg.purge_teardown_failed_channels(7, 0), 1);
        assert!(!reg.vas_has_teardown_failed_channel(vas, 7, 0x5000));
    }

    #[test]
    fn legacy_maxwell_pascal_arch_uvm_classes_match_chip_family() {
        assert_eq!(
            arch_uvm_classes_for_chip(ArchFamily::Maxwell1, 0x110, 0x07).0,
            0xa16f
        );
        assert_eq!(
            arch_uvm_classes_for_chip(ArchFamily::Maxwell2, 0x120, 0x04).0,
            0xb06f
        );
        assert_eq!(
            arch_uvm_classes_for_chip(ArchFamily::Pascal, 0x130, 0x04).0,
            0xc06f
        );
        assert_eq!(
            arch_uvm_classes_for_chip(ArchFamily::Volta, 0x140, 0x00).0,
            0xc36f
        );
    }

    #[test]
    fn legacy_descriptor_uses_chip_profile_and_geometry_not_v100() {
        use crate::gpu::legacy_hal::chip::{profile_for_chip, ChipId};
        let gm107 = UvmGpuDescriptor::for_legacy_chip(
            [0x11; 16],
            0x1381_10de,
            2 * 1024 * 1024 * 1024,
            profile_for_chip(ChipId::Gm107),
            LegacyUvmGeometry::default(),
        );
        let gm107_name = core::str::from_utf8(
            &gm107.name[..gm107.name.iter().position(|&b| b == 0).unwrap_or(0)],
        )
        .unwrap();
        assert!(!gm107_name.contains("V100"), "got {gm107_name}");
        assert_eq!(gm107.family, ArchFamily::Maxwell1);
        assert_eq!((gm107.gpu_arch, gm107.gpu_implementation), (0x110, 0x7));
        assert_eq!((gm107.gpc_count, gm107.max_gpc_count), (1, 1));
        assert_eq!((gm107.tpc_count, gm107.max_tpc_per_gpc_count), (5, 5));
        assert_eq!(gm107.dma_addressable_limit, (1u64 << 40) - 1);
        let (_, _, last107) = crate::mmu::vram::legacy_vram_window(2 * 1024 * 1024 * 1024);
        assert_eq!(
            gm107.reserved_fb_bytes,
            (2 * 1024 * 1024 * 1024u64).saturating_sub(last107 + 1)
        );

        let gp104 = UvmGpuDescriptor::for_legacy_chip(
            [0x34; 16],
            0x1b80_10de,
            8 * 1024 * 1024 * 1024,
            profile_for_chip(ChipId::Gp104),
            LegacyUvmGeometry {
                pci_subsystem_id: 0,
                gpc_count: 4,
                max_gpc_count: 4,
                tpc_count: 20,
                max_tpc_per_gpc_count: 5,
                reserved_fb_bytes: 0,
                ecc_enabled: false,
            },
        );
        let gp104_name = core::str::from_utf8(
            &gp104.name[..gp104.name.iter().position(|&b| b == 0).unwrap_or(0)],
        )
        .unwrap();
        assert!(!gp104_name.contains("V100"), "got {gp104_name}");
        assert_eq!(gp104.family, ArchFamily::Pascal);
        assert_eq!((gp104.gpu_arch, gp104.gpu_implementation), (0x130, 0x4));
        assert_eq!((gp104.gpc_count, gp104.max_gpc_count), (4, 4));
        assert_eq!((gp104.tpc_count, gp104.max_tpc_per_gpc_count), (20, 5));
        assert_eq!(gp104.dma_addressable_limit, (1u64 << 47) - 1);
    }

    #[test]
    fn live_gpu_id_zero_resolves_hw_ids_while_synthetic_stays_none() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let synth_uuid = [0x61; 16];
        let mut synth = UvmGpuDescriptor::tesla_v100_32gb(synth_uuid);
        synth.gpu_id = 0;
        synth.live_probe = false;
        reg.add_probed_gpu(synth).unwrap();

        let live0_uuid = [0x62; 16];
        let mut live0 = UvmGpuDescriptor::tesla_v100_32gb(live0_uuid);
        live0.gpu_id = 0;
        live0.bar0_vaddr = 0;
        live0.live_probe = true;
        reg.add_probed_gpu(live0).unwrap();

        let (s, _) = reg.session_create().unwrap();
        let d_synth = reg.device_create(s, &synth_uuid).unwrap();
        let d_live0 = reg.device_create(s, &live0_uuid).unwrap();
        assert_eq!(reg.device_hw_ids(d_synth), None);
        assert_eq!(reg.device_hw_ids(d_live0), Some((0, 0)));
    }

    #[test]
    fn reclaim_quarantined_allocs_for_gpu_clears_only_quiesced_gpu_vas_overflow() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid_a = [0x71; 16];
        let mut desc_a = UvmGpuDescriptor::tesla_v100_32gb(uuid_a);
        desc_a.gpu_id = 10;
        desc_a.live_probe = true;
        reg.add_probed_gpu(desc_a).unwrap();
        let uuid_b = [0x72; 16];
        let mut desc_b = UvmGpuDescriptor::tesla_v100_32gb(uuid_b);
        desc_b.gpu_id = 20;
        desc_b.live_probe = true;
        reg.add_probed_gpu(desc_b).unwrap();

        let (s, _) = reg.session_create().unwrap();
        let da = reg.device_create(s, &uuid_a).unwrap();
        let db = reg.device_create(s, &uuid_b).unwrap();
        let (vas_a, _) = reg
            .address_space_create(da, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let (vas_b, _) = reg
            .address_space_create(db, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        reg.mark_vas_quarantine_overflow(vas_a);
        reg.mark_vas_quarantine_overflow(vas_b);
        assert!(reg.has_quarantined_allocs_for_vas(vas_a));
        assert!(reg.has_quarantined_allocs_for_vas(vas_b));

        reg.reclaim_quarantined_allocs_for_gpu(10, 0);
        assert!(
            !reg.has_quarantined_allocs_for_vas(vas_a),
            "quiescing GPU 10 must clear overflow flag on GPU 10's VAS"
        );
        assert!(
            reg.has_quarantined_allocs_for_vas(vas_b),
            "quiescing GPU 10 must preserve overflow flag on GPU 20's VAS"
        );
    }

    #[test]
    fn set_vas_hw_pde3_updates_bound_channels_for_post_switch_teardown_failure() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x81; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb(uuid);
        desc.gpu_id = 9;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas, 0x5000, 0x6000);
        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let ch = reg
            .channel_allocate(
                tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        reg.channel_set_hw(ch, 9, 6, 32, 0x8_0000, 0x90_0000);
        reg.channel_set_hw_gpfifo(ch, 0x1_0000_0000, 0x1000, 0x5000, 0x6000);

        // Root switch succeeds: update VAS + bound channel hw_vas_pde3 to 0x9000.
        reg.set_vas_hw_pde3(vas, 0x9000);
        // Channel fails teardown AFTER the switch and its TSG is then destroyed.
        reg.channel_mark_teardown_failed(ch);
        assert_eq!(reg.tsg_destroy(tsg), NvStatus::OK);
        // Next switch checks against current old_pde3 (0x9000) and MUST still detect `ch`.
        assert!(reg.vas_has_teardown_failed_channel(vas, 9, 0x9000));
        assert_eq!(reg.purge_teardown_failed_channels(9, 0), 1);
        assert!(!reg.vas_has_teardown_failed_channel(vas, 9, 0x9000));
    }

    #[test]
    fn set_page_directory_rejects_zero_phys_address_without_mutating_registry() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x91; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        assert_eq!(
            reg.set_page_directory(vas, 0x20_0000, 512, true, 0),
            Ok(0x20_0000)
        );
        // Zero physical address must be rejected by both validate and set without mutating state.
        assert_eq!(
            reg.validate_set_page_directory(vas, 0, 512),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            reg.set_page_directory(vas, 0, 512, true, 0),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        // Existing page directory remains intact.
        let slot = reg
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == vas)
            .unwrap();
        assert_eq!(slot.page_dir_phys, Some(0x20_0000));
    }

    #[test]
    fn get_ecc_info_rejects_ecc_enabled_without_valid_backing_and_keeps_disabled_ok() {
        use crate::gpu::legacy_hal::chip::{profile_for_chip, ChipId};

        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid_ecc_on = [0x92; 16];
        let uuid_ecc_off = [0x93; 16];
        let uuid_v100_bar0 = [0x94; 16];

        // ECC-enabled Pascal GPU with bar0_vaddr == 0 has no ECC backing -> NV_ERR_NOT_SUPPORTED.
        let mut gp100_on = UvmGpuDescriptor::for_legacy_chip(
            uuid_ecc_on,
            0x15f8_10de,
            16 * 1024 * 1024 * 1024,
            profile_for_chip(ChipId::Gp100),
            LegacyUvmGeometry {
                ecc_enabled: true,
                ..LegacyUvmGeometry::default()
            },
        );
        gp100_on.live_probe = true;
        reg.add_probed_gpu(gp100_on).unwrap();

        // ECC-disabled Pascal GPU works normally with b_ecc_enabled == 0.
        let mut gp100_off = UvmGpuDescriptor::for_legacy_chip(
            uuid_ecc_off,
            0x15f8_10de,
            16 * 1024 * 1024 * 1024,
            profile_for_chip(ChipId::Gp100),
            LegacyUvmGeometry {
                ecc_enabled: false,
                ..LegacyUvmGeometry::default()
            },
        );
        gp100_off.live_probe = true;
        reg.add_probed_gpu(gp100_off).unwrap();

        // ECC-enabled GV100 with live BAR0 backing returns valid nonzero mask + non-null pointers.
        let mut v100 = UvmGpuDescriptor::tesla_v100_32gb(uuid_v100_bar0);
        v100.bar0_vaddr = 0x2000;
        reg.add_probed_gpu(v100).unwrap();

        let (s, _) = reg.session_create().unwrap();
        let d_on = reg.device_create(s, &uuid_ecc_on).unwrap();
        let d_off = reg.device_create(s, &uuid_ecc_off).unwrap();
        let d_v100 = reg.device_create(s, &uuid_v100_bar0).unwrap();

        assert_eq!(reg.get_ecc_info(d_on), Err(NV_ERR_NOT_SUPPORTED));
        let off = reg.get_ecc_info(d_off).unwrap();
        assert_eq!(off.b_ecc_enabled, 0);
        assert_eq!(off.ecc_mask, 0);
        assert!(off.ecc_read_location.is_null());
        assert!(off.ecc_error_notifier.is_null());

        let v = reg.get_ecc_info(d_v100).unwrap();
        assert_eq!(v.b_ecc_enabled, 1);
        assert_ne!(v.ecc_mask, 0);
        assert!(!v.ecc_read_location.is_null());
        assert!(!v.ecc_error_notifier.is_null());
    }

    #[test]
    fn quarantine_unstopped_pdb_pins_candidate_backing_until_stop_or_quiescence() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x95; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb(uuid);
        desc.gpu_id = 11;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 0x100_0000);
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas, 0x5000, 0x6000);

        // Quarantine candidate PDB at 0x100_0000 (128 KiB) as unstopped on GPU 11.
        assert!(reg.quarantine_unstopped_pdb(vas, 11, 0x100_0000, 0x2_0000));
        assert!(reg.vas_has_unstopped_channels(vas));
        assert_eq!(reg.vas_unstopped_pdb_phys(vas), 0x100_0000);
        assert_eq!(reg.vas_hw_info(vas).unwrap().2, 0x100_0000);

        // PMA must skip past [0x100_0000 .. 0x102_0000) while quarantined.
        let mut pages = [0u64; 1];
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut pages), NvStatus::OK);
        assert_eq!(pages[0], 0x102_0000);

        // Detaching on unconfirmed teardown keeps the PDB pinned at GPU scope until quiescence.
        reg.detach_quarantined_pdbs_for_vas(vas);
        assert!(!reg.vas_has_unstopped_channels(vas));
        reg.gpus[0].as_mut().unwrap().pma_next_phys = 0x100_0000;
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut pages), NvStatus::OK);
        assert_eq!(pages[0], 0x102_0000);

        // Confirmed GPU quiescence releases the pinned PDB range.
        reg.reclaim_quarantined_allocs_for_gpu(11, 0);
        reg.gpus[0].as_mut().unwrap().pma_next_phys = 0x100_0000;
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut pages), NvStatus::OK);
        assert_eq!(pages[0], 0x100_0000);
    }

    #[test]
    fn memory_free_returns_internal_va_for_unmapped_allocs_only() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x91; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();

        // 12 sequential 64 MiB FB allocate/free cycles exceed the 512 MiB internal VA window
        // and must all succeed because unmapped `memory_free` returns the internal VA.
        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 0,
            alignment: 0,
            b_contiguous_phys_alloc: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        for _ in 0..12 {
            let va = reg
                .memory_alloc_fb(vas, 64 * 1024 * 1024, &mut info)
                .expect("64 MiB FB alloc must reuse returned internal VA");
            assert_eq!(reg.memory_free(vas, va), NvStatus::OK);
        }

        // Hardware-mapped spans must NOT return their internal VA in `memory_free` alone.
        let va_hw = reg
            .memory_alloc_sys(vas, 256 * 1024 * 1024, &mut info)
            .unwrap();
        reg.mark_alloc_hw_mapped(vas, va_hw);
        assert_eq!(reg.memory_free(vas, va_hw), NvStatus::OK);
        // Only 256 MiB remains in the 512 MiB window until explicit confirmed-unmap release.
        let va_other = reg
            .memory_alloc_fb(vas, 256 * 1024 * 1024, &mut info)
            .unwrap();
        assert_ne!(va_other, va_hw);
        assert!(reg
            .memory_alloc_fb(vas, 64 * 1024 * 1024, &mut info)
            .is_err());
        reg.release_internal_gpu_va(va_hw, 256 * 1024 * 1024);
        let va_after = reg
            .memory_alloc_fb(vas, 64 * 1024 * 1024, &mut info)
            .expect("explicit confirmed-unmap release must restore internal VA");
        assert_eq!(reg.memory_free(vas, va_other), NvStatus::OK);
        assert_eq!(reg.memory_free(vas, va_after), NvStatus::OK);
    }

    #[test]
    fn validate_external_alloc_range_rejects_overflow_without_placeholder_panic() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x92; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let dm = reg.dup_memory(d, 0xc1d0_0001, 0xfeed_0009).unwrap();

        // Offset + size overflow must return INVALID_ARGUMENT cleanly.
        assert_eq!(
            reg.validate_external_alloc_range(vas, dm, u64::MAX - 0xfff, 0x2000),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        // Large aligned non-overflowing offset that would overflow `0x200_0000 + offset`
        // must succeed validation cleanly so FFI can apply real backing-bounds checks,
        // and `get_external_alloc_phys_addrs` must return Err rather than panicking.
        let high_aligned = u64::MAX - 0x100_ffff; // page-aligned (low 12 bits == 0)
        assert_eq!(high_aligned & 0xfff, 0);
        assert_eq!(
            reg.validate_external_alloc_range(vas, dm, high_aligned, 0x1000),
            Ok(())
        );
        assert_eq!(
            reg.get_external_alloc_phys_addrs(vas, dm, high_aligned, 0x1000),
            Err(NvStatus::INVALID_ARGUMENT)
        );
    }

    #[test]
    fn pma_free_pages_reuses_pool_while_excluding_quarantined_pdbs() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x93; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, 0x140_0000);
        desc.gpu_id = 15;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 0x100_0000);
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();

        // Total PMA window is [0x100_0000 .. 0x140_0000) = 4 MiB = 64 x 64 KiB pages.
        // Repeatedly allocate and free 32 x 64 KiB pages (2 MiB) 10 times (20 MiB total).
        let mut batch = [0u64; 32];
        for _ in 0..10 {
            assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut batch), NvStatus::OK);
            assert_eq!(reg.pma_free_pages(d, &batch, 0x1_0000), NvStatus::OK);
        }

        // Allocate two non-adjacent chunks so freeing the first uses `pma_free_extents` (not cursor rewind).
        let mut first = [0u64; 2];
        let mut second = [0u64; 2];
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut first), NvStatus::OK);
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut second), NvStatus::OK);
        // Quarantine `first[0]` as an unstopped PDB and attempt to free `first`.
        assert!(reg.quarantine_unstopped_pdb(vas, 15, first[0], 0x1_0000));
        assert_eq!(reg.pma_free_pages(d, &first, 0x1_0000), NvStatus::OK);

        // Next alloc must reuse `first[1]` (unquarantined), NEVER `first[0]` (quarantined).
        let mut reused = [0u64; 1];
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut reused), NvStatus::OK);
        assert_eq!(reused[0], first[1]);
        assert_ne!(reused[0], first[0]);
    }

    #[test]
    fn gpu_uuid_lookup_prefers_latest_probe_and_exact_pci_cookie() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid_a = [0xa1; 16];
        let mut desc_a = UvmGpuDescriptor::tesla_v100_32gb(uuid_a);
        desc_a.gpu_id = 0x0000_b300;
        desc_a.pci_dev_cookie = 0x1111_0000;
        desc_a.live_probe = true;
        reg.add_probed_gpu(desc_a).unwrap();

        let uuid_b = [0xb2; 16];
        let mut desc_b = UvmGpuDescriptor::tesla_v100_32gb(uuid_b);
        desc_b.gpu_id = 0x0000_b300;
        desc_b.pci_dev_cookie = 0x2222_0000;
        desc_b.live_probe = true;
        reg.add_probed_gpu(desc_b).unwrap();

        assert_eq!(reg.gpu_uuid_by_id(0x0000_b300), Some(uuid_b));
        assert_eq!(reg.gpu_uuid_for_pci(0x0000_b300, 0x2222_0000), Some(uuid_b));
        assert_eq!(reg.gpu_uuid_for_pci(0x0000_b300, 0x1111_0000), Some(uuid_a));
        assert_eq!(reg.gpu_uuid_for_pci(0x0000_b300, 0x3333_0000), None);
    }

    #[test]
    fn pma_alloc_pages_atomic_with_full_extent_table_and_exact_fit_slot_reuse() {
        extern crate std;
        use std::vec::Vec;
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x94; 16];
        let fb_size = 0x800_0000u64;
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, fb_size);
        desc.gpu_id = 16;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 0x100_0000);
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();

        // Exhaust bump cursor and fill all 64 capped slots:
        // - slot 0 & slot 62 each hold an unaligned 256 KiB extent that requires a spare slot to
        //   split for a 128 KiB page (`prefix = 64 KiB`, `suffix = 64 KiB`);
        // - slots 1..=61 hold 64 KiB extents too small for a 128 KiB page;
        // - slot 63 holds an exact-fit 128 KiB extent whose carve frees one slot, letting slot 0
        //   split (re-filling all 64 slots) while slot 62 still cannot split.
        reg.gpus[0].as_mut().unwrap().pma_next_phys = fb_size;
        reg.pma_free_extents[0].max_slots = 64;
        assert!(reg.pma_free_extents[0]
            .extents
            .try_push((0x101_0000, 0x4_0000)));
        for i in 1..62u64 {
            assert!(reg.pma_free_extents[0]
                .extents
                .try_push((0x200_0000 + i * 0x4_0000, 0x1_0000)));
        }
        assert!(reg.pma_free_extents[0]
            .extents
            .try_push((0x501_0000, 0x4_0000)));
        assert!(reg.pma_free_extents[0]
            .extents
            .try_push((0x600_0000, 0x2_0000)));
        assert_eq!(reg.pma_free_extents[0].extents.len(), 64);

        let snapshot: Vec<(u64, u64)> = reg.pma_free_extents[0].extents.iter().copied().collect();

        // Asking for 3 x 128 KiB pages fails atomically: neither `out_pages`, `pma_next_phys`,
        // nor `pma_free_extents` may be mutated.
        let mut three = [0xdead_beefu64; 3];
        assert_eq!(
            reg.pma_alloc_pages(d, 0x2_0000, &mut three),
            NV_ERR_INSUFFICIENT_RESOURCES
        );
        assert_eq!(three, [0xdead_beefu64; 3]);
        assert_eq!(reg.gpus[0].as_ref().unwrap().pma_next_phys, fb_size);
        let after_fail: Vec<(u64, u64)> = reg.pma_free_extents[0].extents.iter().copied().collect();
        assert_eq!(after_fail, snapshot);

        // Asking for 2 x 128 KiB pages succeeds: exact-fit slot 63 frees a slot, allowing
        // slot 0 to split cleanly in the same transaction.
        let mut two = [0u64; 2];
        assert_eq!(reg.pma_alloc_pages(d, 0x2_0000, &mut two), NvStatus::OK);
        assert_eq!(two, [0x600_0000, 0x102_0000]);
    }

    #[test]
    fn pma_free_pages_scales_past_64_isolated_extents_and_fails_atomically_on_cap() {
        extern crate std;
        use std::vec::Vec;
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x95; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, 0x400_0000);
        desc.gpu_id = 17;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 0x100_0000);
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();

        // Unbounded pool: allocate 160 pages and free all 80 even (non-adjacent interior) pages,
        // well beyond the former 64-extent static cap; zero freed pages may be lost.
        let mut pages = [0u64; 160];
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut pages), NvStatus::OK);
        let mut even = [0u64; 80];
        for i in 0..80 {
            even[i] = pages[i * 2];
        }
        assert_eq!(reg.pma_free_pages(d, &even, 0x1_0000), NvStatus::OK);
        let mut reused = [0u64; 80];
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut reused), NvStatus::OK);
        reused.sort_unstable();
        even.sort_unstable();
        assert_eq!(reused, even);

        // Bounded pool (`max_slots = 4` simulating allocator failure): never silently drop a free
        // or return `OK`, and leave existing extents untouched on failure.
        let mut reg2 = UvmInterfaceRegistry::new(false, false);
        let uuid2 = [0x96; 16];
        let mut desc2 = UvmGpuDescriptor::tesla_v100(uuid2, 0x1db5, 0x400_0000);
        desc2.gpu_id = 18;
        desc2.live_probe = true;
        reg2.add_probed_gpu(desc2).unwrap();
        reg2.set_gpu_pma_base(&uuid2, 0x100_0000);
        let (s2, _) = reg2.session_create().unwrap();
        let d2 = reg2.device_create(s2, &uuid2).unwrap();
        reg2.pma_free_extents[0].max_slots = 4;

        let mut p = [0u64; 12];
        assert_eq!(reg2.pma_alloc_pages(d2, 0x1_0000, &mut p), NvStatus::OK);
        assert_eq!(
            reg2.pma_free_pages(d2, &[p[0], p[2], p[4], p[6]], 0x1_0000),
            NvStatus::OK
        );
        let cursor_before = reg2.gpus[0].as_ref().unwrap().pma_next_phys;
        let snap_before: Vec<(u64, u64)> =
            reg2.pma_free_extents[0].extents.iter().copied().collect();

        // Single non-merging interior free must fail with INSUFFICIENT_RESOURCES.
        assert_eq!(
            reg2.pma_free_pages(d2, &[p[8]], 0x1_0000),
            NV_ERR_INSUFFICIENT_RESOURCES
        );
        // Mixed batch `[p[1], p[8], p[10]]`: `p[1]` merges `p[0]`+`p[2]` (freeing 1 slot), `p[8]`
        // consumes that slot, and `p[10]` overflows `max_slots = 4` — the entire batch must fail
        // atomically without committing `p[1]` or `p[8]`.
        assert_eq!(
            reg2.pma_free_pages(d2, &[p[1], p[8], p[10]], 0x1_0000),
            NV_ERR_INSUFFICIENT_RESOURCES
        );
        assert_eq!(reg2.gpus[0].as_ref().unwrap().pma_next_phys, cursor_before);
        let snap_after: Vec<(u64, u64)> =
            reg2.pma_free_extents[0].extents.iter().copied().collect();
        assert_eq!(snap_after, snap_before);

        // Coalescing batch `[p[1], p[8]]` succeeds because `p[1]` frees a slot before `p[8]`
        // allocates one, and `[p[11]]` rewinds `pma_next_phys` even with all 4 slots full.
        assert_eq!(
            reg2.pma_free_pages(d2, &[p[1], p[8]], 0x1_0000),
            NvStatus::OK
        );
        assert_eq!(reg2.pma_free_pages(d2, &[p[11]], 0x1_0000), NvStatus::OK);
        assert_eq!(reg2.gpus[0].as_ref().unwrap().pma_next_phys, p[11]);
    }

    #[test]
    fn pma_free_pages_records_and_reclaims_quarantined_and_overflow_extents() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x97; 16];
        // Window [0x100_0000 .. 0x106_0000) = 6 x 64 KiB pages total.
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, 0x106_0000);
        desc.gpu_id = 19;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 0x100_0000);
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();

        let mut p = [0u64; 6];
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut p), NvStatus::OK);

        // Quarantine `p[1]` via PDB quarantine and free `[p[1], p[2]]`:
        // `p[1]` is held in `pma_quarantined_extents`, `p[2]` enters reusable pool.
        assert!(reg.quarantine_unstopped_pdb(vas, 19, p[1], 0x1_0000));
        assert_eq!(reg.pma_free_pages(d, &[p[1], p[2]], 0x1_0000), NvStatus::OK);

        // Trigger overflow quarantine and free `[p[3], p[4]]`: both are recorded in
        // `pma_quarantined_extents` rather than leaked.
        reg.pma_overflows[0].record(0);
        assert_eq!(reg.pma_free_pages(d, &[p[3], p[4]], 0x1_0000), NvStatus::OK);
        let mut blocked = [0u64; 1];
        assert_eq!(
            reg.pma_alloc_pages(d, 0x1_0000, &mut blocked),
            NV_ERR_INSUFFICIENT_RESOURCES
        );

        // Temporarily inspect pool exclusion before reclaim: only `p[2]` is reusable;
        // `p[1]`, `p[3]`, `p[4]` remain withheld until confirmed GPU quiescence.
        reg.pma_overflows[0].clear();
        let mut one = [0u64; 1];
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut one), NvStatus::OK);
        assert_eq!(one[0], p[2]);
        assert_eq!(
            reg.pma_alloc_pages(d, 0x1_0000, &mut one),
            NV_ERR_INSUFFICIENT_RESOURCES
        );

        // Confirm GPU quiescence: all three withheld ranges (`p[1]`, `p[3]`, `p[4]`) are
        // reclaimed back into the reusable PMA pool and immediately allocatable.
        reg.pma_overflows[0].record(0);
        reg.reclaim_quarantined_allocs_for_gpu(19, 0);
        assert!(reg.pma_quarantined_extents[0].extents.is_empty());

        let mut reclaimed = [0u64; 3];
        assert_eq!(
            reg.pma_alloc_pages(d, 0x1_0000, &mut reclaimed),
            NvStatus::OK
        );
        reclaimed.sort_unstable();
        assert_eq!(reclaimed, [p[1], p[3], p[4]]);
    }

    #[test]
    fn pma_free_pages_4096_nonadjacent_pages_scales_in_n_log_n_and_prereserves_capacity() {
        extern crate std;
        use std::vec;
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x98; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, 0x4000_0000);
        desc.gpu_id = 20;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 0x100_0000);
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();

        // Allocate 8,192 x 64 KiB pages, then free all 4,096 even (non-adjacent interior) pages
        // in reverse order to stress worst-case non-coalescing batch input.
        let mut pages = vec![0u64; 8192];
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut pages), NvStatus::OK);

        // Verify `pma_alloc_pages` pre-reserved capacity for all allocated pages BEFORE free so
        // `pma_free_pages` requires zero heap allocations under arbitrary fragmentation.
        assert!(reg.pma_free_extents[0].extents.capacity() >= 8192);
        assert!(reg.pma_quarantined_extents[0].extents.capacity() >= 8192);
        assert!(reg.pma_scratch_extents[0].extents.capacity() >= 8192);
        assert!(reg.pma_scratch_merged[0].extents.capacity() >= 8192);
        assert!(reg.pma_scratch_quarantined[0].extents.capacity() >= 8192);
        assert!(reg.pma_scratch_pages.capacity() >= 8192);

        let cap_free_before = reg.pma_free_extents[0].extents.capacity();
        let cap_merged_before = reg.pma_scratch_merged[0].extents.capacity();
        let cap_pages_before = reg.pma_scratch_pages.capacity();

        let mut even: std::vec::Vec<u64> = (0..4096).rev().map(|i| pages[i * 2]).collect();
        assert_eq!(reg.pma_free_pages(d, &even, 0x1_0000), NvStatus::OK);
        assert_eq!(reg.pma_free_extents[0].extents.len(), 4096);
        assert_eq!(reg.pma_free_extents[0].extents.capacity(), cap_free_before);
        assert_eq!(
            reg.pma_scratch_merged[0].extents.capacity(),
            cap_merged_before
        );
        assert_eq!(reg.pma_scratch_pages.capacity(), cap_pages_before);

        // Free all 4,096 odd pages too: all 8,192 pages must coalesce back and rewind cursor!
        let odd: std::vec::Vec<u64> = (0..4096).map(|i| pages[i * 2 + 1]).collect();
        assert_eq!(reg.pma_free_pages(d, &odd, 0x1_0000), NvStatus::OK);
        assert!(reg.pma_free_extents[0].extents.is_empty());
        assert_eq!(reg.gpus[0].as_ref().unwrap().pma_next_phys, 0x100_0000);
        let _ = &mut even;
    }

    #[test]
    fn freeze_quarantined_for_gpu_preserves_old_incarnation_while_replacement_reclaims() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x99; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, 0x200_0000);
        desc.gpu_id = 21;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 0x100_0000);
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas1, _) = reg
            .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let (vas2, _) = reg
            .address_space_create(d, 0x2000_0000, 0x1_0000_0000, false)
            .unwrap();

        let mut p = [0u64; 4];
        assert_eq!(reg.pma_alloc_pages(d, 0x1_0000, &mut p), NvStatus::OK);

        // Old incarnation quarantines PDB `p[0]` and frees `p[0]` into `pma_quarantined_extents`.
        assert!(reg.quarantine_unstopped_pdb(vas1, 21, p[0], 0x1_0000));
        assert_eq!(reg.pma_free_pages(d, &[p[0]], 0x1_0000), NvStatus::OK);

        // Freeze ONLY old incarnation's quarantined entries.
        assert!(reg.freeze_quarantined_for_gpu(21, 0));

        // Replacement incarnation quarantines PDB `p[2]` and frees `p[2]`.
        assert!(reg.quarantine_unstopped_pdb(vas2, 21, p[2], 0x1_0000));
        assert_eq!(reg.pma_free_pages(d, &[p[2]], 0x1_0000), NvStatus::OK);

        // Replacement confirms quiescence: `p[2]` reclaims, while frozen `p[0]` stays withheld.
        reg.reclaim_quarantined_allocs_for_gpu(21, 0);
        assert!(
            reg.pma_quarantined_extents[0]
                .extents
                .iter()
                .any(|&(s, l, _, frozen)| s == p[0] && l == 0x1_0000 && frozen),
            "old incarnation's frozen PMA range must remain withheld across replacement quiescence"
        );
        assert!(
            !reg.pma_quarantined_extents[0]
                .extents
                .iter()
                .any(|&(s, l, _, _)| s == p[2] && l != 0),
            "replacement incarnation's non-frozen PMA range must reclaim cleanly"
        );
        assert!(
            reg.quarantined_pdbs
                .iter()
                .flatten()
                .any(|q| q.gpu_id == 21 && q.phys_address == p[0] && q.permanently_frozen),
            "old incarnation's frozen PDB quarantine must remain held"
        );
        assert!(
            !reg.quarantined_pdbs
                .iter()
                .flatten()
                .any(|q| q.gpu_id == 21 && q.phys_address == p[2]),
            "replacement incarnation's non-frozen PDB quarantine must reclaim cleanly"
        );
    }

    #[test]
    fn quiescence_proof_for_old_incarnation_preserves_newer_incarnation_quarantine() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x9a; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, 0x200_0000);
        desc.gpu_id = 22;
        desc.incarnation = 1;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 0x100_0000);
        let (s, _) = reg.session_create().unwrap();

        // Attachment incarnation 1 creates device, VAS, TSG, channel, alloc, and quarantined PDB/PMA.
        let d1 = reg.device_create(s, &uuid).unwrap();
        let (vas1, _) = reg
            .address_space_create(d1, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let tsg1 = reg
            .tsg_allocate(
                vas1,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let ch1 = reg
            .channel_allocate(
                tsg1,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        reg.channel_set_hw(ch1, 22, 6, 32, 0x8_0000, 0x90_0000);
        let gp1 = reg.alloc_internal_gpu_va(0x2000, 0x1000).unwrap();
        reg.channel_set_hw_gpfifo(ch1, gp1, 0x2000, 0x5000, 0x6000);
        reg.channel_mark_teardown_failed(ch1);

        let mut info = UvmGpuAllocInfo {
            gpu_phys_offset: 0,
            page_size: 4096,
            alignment: 4096,
            b_contiguous_phys_alloc: 0,
            b_mem_grows_down: 0,
            b_persistent_vidmem: 0,
            h_phys_handle: 0,
            b_unprotected: 0,
        };
        let va1 = reg.memory_alloc_sys(vas1, 0x2000, &mut info).unwrap();
        assert!(reg.quarantine_memory_alloc(vas1, va1, 22, false));
        reg.mark_vas_quarantine_overflow(vas1);

        let mut p = [0u64; 4];
        assert_eq!(reg.pma_alloc_pages(d1, 0x1_0000, &mut p), NvStatus::OK);
        assert!(reg.quarantine_unstopped_pdb(vas1, 22, p[0], 0x1_0000));
        assert_eq!(reg.pma_free_pages(d1, &[p[0]], 0x1_0000), NvStatus::OK);

        // Replacement attachment incarnation 2 probes at the same GPU ID and UUID.
        desc.incarnation = 2;
        reg.add_probed_gpu(desc).unwrap();
        let d2 = reg.device_create(s, &uuid).unwrap();
        let (vas2, _) = reg
            .address_space_create(d2, 0x2000_0000, 0x1_0000_0000, false)
            .unwrap();
        let tsg2 = reg
            .tsg_allocate(
                vas2,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let ch2 = reg
            .channel_allocate(
                tsg2,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        reg.channel_set_hw(ch2, 22, 6, 33, 0x9_0000, 0x91_0000);
        let gp2 = reg.alloc_internal_gpu_va(0x2000, 0x1000).unwrap();
        reg.channel_set_hw_gpfifo(ch2, gp2, 0x2000, 0x7000, 0x8000);
        reg.channel_mark_teardown_failed(ch2);

        let va2 = reg.memory_alloc_sys(vas2, 0x2000, &mut info).unwrap();
        assert!(reg.quarantine_memory_alloc(vas2, va2, 22, false));
        reg.mark_vas_quarantine_overflow(vas2);
        assert!(reg.quarantine_unstopped_pdb(vas2, 22, p[2], 0x1_0000));
        assert_eq!(reg.pma_free_pages(d2, &[p[2]], 0x1_0000), NvStatus::OK);

        // Late quiescence proof for incarnation 1 MUST release ONLY incarnation 1's records,
        // leaving incarnation 2's failed channel, quarantined alloc, PDB, PMA extent, and VAS
        // overflow completely untouched.
        assert_eq!(reg.purge_teardown_failed_channels(22, 1), 1);
        reg.reclaim_quarantined_allocs_for_gpu(22, 1);

        assert!(!reg.channel_exists(ch1));
        assert!(reg.channel_exists(ch2));
        assert!(!reg.has_quarantined_allocs_for_vas(vas1));
        assert!(reg.has_quarantined_allocs_for_vas(vas2));
        assert!(reg
            .quarantined_allocs
            .iter()
            .flatten()
            .any(|q| q.gpu_id == 22 && q.gpu_incarnation == 2 && q.gpu_va == va2));
        assert!(!reg
            .quarantined_allocs
            .iter()
            .flatten()
            .any(|q| q.gpu_id == 22 && q.gpu_incarnation == 1));
        assert!(reg
            .quarantined_pdbs
            .iter()
            .flatten()
            .any(|q| q.gpu_id == 22 && q.gpu_incarnation == 2 && q.phys_address == p[2]));
        assert!(!reg
            .quarantined_pdbs
            .iter()
            .flatten()
            .any(|q| q.gpu_id == 22 && q.gpu_incarnation == 1));
        assert!(reg.pma_quarantined_extents[0]
            .extents
            .iter()
            .any(|&(s, l, inc, _)| s == p[2] && l == 0x1_0000 && inc == 2));
        assert!(!reg.pma_quarantined_extents[0]
            .extents
            .iter()
            .any(|&(s, l, inc, _)| s == p[0] && l != 0 && inc == 1));

        // Quiescence proof for incarnation 2 now reclaims incarnation 2 cleanly.
        assert_eq!(reg.purge_teardown_failed_channels(22, 2), 1);
        reg.reclaim_quarantined_allocs_for_gpu(22, 2);
        assert!(!reg.channel_exists(ch2));
        assert!(!reg.has_quarantined_allocs_for_vas(vas2));
        assert!(reg.pma_quarantined_extents[0].extents.is_empty());
    }

    #[test]
    fn pma_free_preserves_gpu_a_scratch_capacity_after_gpu_b_alloc() {
        extern crate std;
        use crate::rmapi::slab::{RmAlloc, SlotStorage, VecStorage};
        use core::cell::Cell;
        use std::thread_local;
        use std::vec::Vec;

        thread_local! {
            static ALLOW_GROW: Cell<bool> = const { Cell::new(true) };
        }

        struct GatedSlots<T>(Vec<Option<T>>);
        impl<T> SlotStorage<T> for GatedSlots<T> {
            const EMPTY: Self = Self(Vec::new());
            fn as_slice(&self) -> &[Option<T>] {
                self.0.as_slice()
            }
            fn as_mut_slice(&mut self) -> &mut [Option<T>] {
                self.0.as_mut_slice()
            }
            fn push_none(&mut self) -> Option<usize> {
                if self.0.len() == self.0.capacity() && !ALLOW_GROW.with(|c| c.get()) {
                    return None;
                }
                let idx = self.0.len();
                self.0.push(None);
                Some(idx)
            }
        }

        struct GatedVec<T>(Vec<T>);
        impl<T> VecStorage<T> for GatedVec<T> {
            const EMPTY: Self = Self(Vec::new());
            fn as_slice(&self) -> &[T] {
                self.0.as_slice()
            }
            fn as_mut_slice(&mut self) -> &mut [T] {
                self.0.as_mut_slice()
            }
            fn capacity(&self) -> usize {
                self.0.capacity()
            }
            fn clear(&mut self) {
                self.0.clear();
            }
            fn try_reserve(&mut self, min_cap: usize) -> bool {
                if self.0.capacity() >= min_cap {
                    return true;
                }
                if !ALLOW_GROW.with(|c| c.get()) {
                    return false;
                }
                self.0.try_reserve(min_cap - self.0.len()).is_ok()
            }
            fn try_push(&mut self, value: T) -> bool {
                if self.0.len() == self.0.capacity() && !ALLOW_GROW.with(|c| c.get()) {
                    return false;
                }
                self.0.push(value);
                true
            }
        }

        struct GatedAlloc;
        impl RmAlloc for GatedAlloc {
            type Slots<T> = GatedSlots<T>;
            type Vec<T> = GatedVec<T>;
        }

        ALLOW_GROW.with(|c| c.set(true));
        let mut reg = UvmInterfaceRegistry::<GatedAlloc>::new_in(false, false);

        let uuid_a = [0xA1; 16];
        let mut desc_a = UvmGpuDescriptor::tesla_v100(uuid_a, 0x1db5, 0x2000_0000);
        desc_a.gpu_id = 31;
        desc_a.live_probe = true;
        reg.add_probed_gpu(desc_a).unwrap();
        reg.set_gpu_pma_base(&uuid_a, 0x100_0000);

        let uuid_b = [0xB2; 16];
        let mut desc_b = UvmGpuDescriptor::tesla_v100(uuid_b, 0x1db5, 0x2000_0000);
        desc_b.gpu_id = 32;
        desc_b.live_probe = true;
        reg.add_probed_gpu(desc_b).unwrap();
        reg.set_gpu_pma_base(&uuid_b, 0x100_0000);

        let (s, _) = reg.session_create().unwrap();
        let dev_a = reg.device_create(s, &uuid_a).unwrap();
        let dev_b = reg.device_create(s, &uuid_b).unwrap();

        // GPU A allocates 64 pages and frees 16 non-adjacent interior pages so it holds
        // 16 reusable extents alongside 48 outstanding pages.
        let mut pages_a = [0u64; 64];
        assert_eq!(
            reg.pma_alloc_pages(dev_a, 0x1_0000, &mut pages_a),
            NvStatus::OK
        );
        let free_first: Vec<u64> = (0..16).map(|i| pages_a[i * 2]).collect();
        assert_eq!(
            reg.pma_free_pages(dev_a, &free_first, 0x1_0000),
            NvStatus::OK
        );
        assert_eq!(reg.pma_free_extents[0].extents.len(), 16);

        // GPU B performs a small 1-page allocation. Previously this swapped GPU B's smaller
        // free-extent buffer into a shared `pma_scratch_extents`, shrinking scratch capacity
        // below GPU A's needs.
        let mut pages_b = [0u64; 1];
        assert_eq!(
            reg.pma_alloc_pages(dev_b, 0x1_0000, &mut pages_b),
            NvStatus::OK
        );

        // Disable heap growth completely and verify GPU A's subsequent free of non-adjacent
        // pages still succeeds using GPU A's pre-reserved per-GPU scratch storage.
        ALLOW_GROW.with(|c| c.set(false));
        let free_more: Vec<u64> = (16..31).map(|i| pages_a[i * 2]).collect();
        let status = reg.pma_free_pages(dev_a, &free_more, 0x1_0000);
        ALLOW_GROW.with(|c| c.set(true));
        assert_eq!(status, NvStatus::OK);
        assert_eq!(reg.pma_free_extents[0].extents.len(), 31);
    }

    #[test]
    fn pma_free_mixed_batch_preserves_per_page_incarnation_under_reverse_proofs() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x9b; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, 0x104_0000);
        desc.gpu_id = 23;
        desc.incarnation = 1;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 0x100_0000);
        let (s, _) = reg.session_create().unwrap();

        let d1 = reg.device_create(s, &uuid).unwrap();
        let (vas1, _) = reg
            .address_space_create(d1, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let mut p = [0u64; 4];
        assert_eq!(reg.pma_alloc_pages(d1, 0x1_0000, &mut p), NvStatus::OK);
        assert!(reg.quarantine_unstopped_pdb(vas1, 23, p[0], 0x1_0000));

        // Replacement incarnation 2 probes at the same GPU ID and UUID and quarantines `p[2]`.
        desc.incarnation = 2;
        reg.add_probed_gpu(desc).unwrap();
        let d2 = reg.device_create(s, &uuid).unwrap();
        let (vas2, _) = reg
            .address_space_create(d2, 0x2000_0000, 0x1_0000_0000, false)
            .unwrap();
        assert!(reg.quarantine_unstopped_pdb(vas2, 23, p[2], 0x1_0000));

        // Free both `p[0]` (incarnation 1) and `p[2]` (incarnation 2) together in one mixed batch.
        assert_eq!(
            reg.pma_free_pages(d1, &[p[0], p[2]], 0x1_0000),
            NvStatus::OK
        );
        assert!(reg.pma_quarantined_extents[0].extents.iter().any(
            |&(start, len, inc, frozen)| start == p[0] && len == 0x1_0000 && inc == 1 && !frozen
        ));
        assert!(reg.pma_quarantined_extents[0].extents.iter().any(
            |&(start, len, inc, frozen)| start == p[2] && len == 0x1_0000 && inc == 2 && !frozen
        ));

        // Deliver quiescence proof 2 FIRST: `p[2]` reclaims while `p[0]` stays withheld.
        reg.reclaim_quarantined_allocs_for_gpu(23, 2);
        assert!(reg.pma_quarantined_extents[0]
            .extents
            .iter()
            .any(|&(start, len, inc, _)| start == p[0] && len == 0x1_0000 && inc == 1));
        assert!(!reg.pma_quarantined_extents[0]
            .extents
            .iter()
            .any(|&(start, len, _, _)| start == p[2] && len != 0));

        // Deliver quiescence proof 1 SECOND: `p[0]` now reclaims cleanly too.
        reg.reclaim_quarantined_allocs_for_gpu(23, 1);
        assert!(reg.pma_quarantined_extents[0].extents.is_empty());

        let mut reclaimed = [0u64; 2];
        assert_eq!(
            reg.pma_alloc_pages(d2, 0x1_0000, &mut reclaimed),
            NvStatus::OK
        );
        reclaimed.sort_unstable();
        assert_eq!(reclaimed, [p[0], p[2]]);
    }

    #[test]
    fn pma_quarantine_overflow_per_incarnation_freeze_and_reclaim() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x9c; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, 0x200_0000);
        desc.gpu_id = 24;
        desc.incarnation = 1;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 0x100_0000);
        let (s, _) = reg.session_create().unwrap();

        let d1 = reg.device_create(s, &uuid).unwrap();
        let (vas1, _) = reg
            .address_space_create(d1, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        for i in 0..MAX_UVM_QUARANTINED_PDBS {
            assert!(reg.quarantine_unstopped_pdb(
                vas1,
                24,
                0x2000_0000 + (i as u64) * 0x1_0000,
                0x1_0000,
            ));
        }
        // Incarnation 1 overflows `quarantined_pdbs`.
        assert!(!reg.quarantine_unstopped_pdb(vas1, 24, 0x2100_0000, 0x1_0000));

        // Incarnation 2 probes at the same GPU ID and also overflows `quarantined_pdbs`.
        desc.incarnation = 2;
        reg.add_probed_gpu(desc).unwrap();
        let d2 = reg.device_create(s, &uuid).unwrap();
        let (vas2, _) = reg
            .address_space_create(d2, 0x2000_0000, 0x1_0000_0000, false)
            .unwrap();
        assert!(!reg.quarantine_unstopped_pdb(vas2, 24, 0x2200_0000, 0x1_0000));

        // Freeze incarnation 1, then reclaim incarnation 2: incarnation 1's frozen overflow
        // must remain active so `pma_alloc_pages` still returns `NV_ERR_INSUFFICIENT_RESOURCES`.
        assert!(reg.freeze_quarantined_for_gpu(24, 1));
        reg.reclaim_quarantined_allocs_for_gpu(24, 2);
        let mut out = [0u64; 1];
        assert_eq!(
            reg.pma_alloc_pages(d2, 0x1_0000, &mut out),
            NV_ERR_INSUFFICIENT_RESOURCES
        );

        // Non-frozen cross-incarnation control on a fresh registry: reclaiming incarnation 1 while
        // incarnation 2 holds an active overflow must still drain incarnation 1's quarantined
        // PMA extents without leaking them once incarnation 2 also confirms quiescence.
        let uuid2 = [0x9d; 16];
        let mut desc2 = UvmGpuDescriptor::tesla_v100(uuid2, 0x1db5, 0x102_0000);
        desc2.gpu_id = 25;
        desc2.incarnation = 1;
        desc2.live_probe = true;
        let mut reg2 = UvmInterfaceRegistry::new(false, false);
        reg2.add_probed_gpu(desc2).unwrap();
        reg2.set_gpu_pma_base(&uuid2, 0x100_0000);
        let (s2, _) = reg2.session_create().unwrap();
        let r2_d1 = reg2.device_create(s2, &uuid2).unwrap();
        let (r2_vas1, _) = reg2
            .address_space_create(r2_d1, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let mut p2 = [0u64; 2];
        assert_eq!(reg2.pma_alloc_pages(r2_d1, 0x1_0000, &mut p2), NvStatus::OK);
        assert!(reg2.quarantine_unstopped_pdb(r2_vas1, 25, p2[0], 0x1_0000));
        assert_eq!(reg2.pma_free_pages(r2_d1, &[p2[0]], 0x1_0000), NvStatus::OK);

        desc2.incarnation = 2;
        reg2.add_probed_gpu(desc2).unwrap();
        let r2_d2 = reg2.device_create(s2, &uuid2).unwrap();
        let (r2_vas2, _) = reg2
            .address_space_create(r2_d2, 0x2000_0000, 0x1_0000_0000, false)
            .unwrap();
        for i in 1..MAX_UVM_QUARANTINED_PDBS {
            assert!(reg2.quarantine_unstopped_pdb(
                r2_vas2,
                25,
                0x3000_0000 + (i as u64) * 0x1_0000,
                0x1_0000,
            ));
        }
        // Incarnation 2 overflows while incarnation 1's `p2[0]` sits in `pma_quarantined_extents`.
        assert!(!reg2.quarantine_unstopped_pdb(r2_vas2, 25, 0x3100_0000, 0x1_0000));

        // Incarnation 1 confirms quiescence first: its quarantined extent drains back to the
        // free pool, while `pma_alloc_pages` stays blocked by incarnation 2's active overflow.
        reg2.reclaim_quarantined_allocs_for_gpu(25, 1);
        assert!(reg2.pma_quarantined_extents[0].extents.is_empty());
        assert_eq!(
            reg2.pma_alloc_pages(r2_d2, 0x1_0000, &mut out),
            NV_ERR_INSUFFICIENT_RESOURCES
        );

        // Incarnation 2 confirms quiescence next: overflow clears and `p2[0]` is allocatable.
        reg2.reclaim_quarantined_allocs_for_gpu(25, 2);
        assert_eq!(
            reg2.pma_alloc_pages(r2_d2, 0x1_0000, &mut out),
            NvStatus::OK
        );
        assert_eq!(out[0], p2[0]);
    }

    #[test]
    fn freeze_gpu0_does_not_freeze_unbound_channel_on_other_gpu() {
        let mut reg = UvmInterfaceRegistry::new(false, false);

        let uuid0 = [0x0a; 16];
        let mut desc0 = UvmGpuDescriptor::tesla_v100(uuid0, 0x1db5, 0x200_0000);
        desc0.gpu_id = 0;
        desc0.incarnation = 8;
        desc0.live_probe = true;
        reg.add_probed_gpu(desc0).unwrap();

        let uuid7 = [0x07; 16];
        let mut desc7 = UvmGpuDescriptor::tesla_v100(uuid7, 0x1db5, 0x200_0000);
        desc7.gpu_id = 7;
        desc7.incarnation = 3;
        desc7.live_probe = true;
        reg.add_probed_gpu(desc7).unwrap();

        let (s, _) = reg.session_create().unwrap();
        let d0 = reg.device_create(s, &uuid0).unwrap();
        let (vas0, _) = reg
            .address_space_create(d0, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let tsg0 = reg
            .tsg_allocate(
                vas0,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let ch0 = reg
            .channel_allocate(
                tsg0,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        reg.channel_set_hw(ch0, 0, 6, 32, 0x8_0000, 0x90_0000);

        let d7 = reg.device_create(s, &uuid7).unwrap();
        let (vas7, _) = reg
            .address_space_create(d7, 0x2000_0000, 0x1_0000_0000, false)
            .unwrap();
        let tsg7 = reg
            .tsg_allocate(
                vas7,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        // Pure software-only channel on GPU 7: `hw_gpu_id == 0` default, `hw_gpu_bound == false`,
        // never acquired hardware state.
        let ch7_sw_only = reg
            .channel_allocate(
                tsg7,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        // Unbound channel on GPU 7 with uncertain teardown state (`hw_gpu_bound == false`,
        // default `hw_gpu_id == 0`, `teardown_failed == true`): ownership resolves via TSG.
        let ch7_uncertain = reg
            .channel_allocate(
                tsg7,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        reg.channel_mark_teardown_failed(ch7_uncertain);
        // Bound & detached channel on GPU 7: retains recorded hardware ownership after TSG destroy.
        let tsg7_det = reg
            .tsg_allocate(
                vas7,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let ch7_detached = reg
            .channel_allocate(
                tsg7_det,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        reg.channel_set_hw(ch7_detached, 7, 6, 33, 0x9_0000, 0x91_0000);
        reg.channel_mark_teardown_failed(ch7_detached);
        assert_eq!(reg.tsg_destroy(tsg7_det), NvStatus::OK);

        // Freezing GPU 0 through incarnation 8 must freeze GPU 0's channel only, NOT GPU 7's
        // channels (despite default `hw_gpu_id == 0` on `ch7_sw_only` and `ch7_uncertain`).
        assert!(reg.freeze_quarantined_for_gpu(0, 8));
        assert!(reg.is_channel_frozen(ch0));
        assert!(!reg.is_channel_frozen(ch7_sw_only));
        assert!(!reg.is_channel_frozen(ch7_uncertain));
        assert!(!reg.is_channel_frozen(ch7_detached));

        // Freezing GPU 7 through incarnation 3 freezes channels with hardware or uncertain state
        // (`ch7_uncertain` and `ch7_detached`), while leaving pure software-only `ch7_sw_only`
        // unfrozen and cleanly releasable.
        assert!(reg.freeze_quarantined_for_gpu(7, 3));
        assert!(!reg.is_channel_frozen(ch7_sw_only));
        assert!(!reg.channel_has_hw_or_uncertain_state(ch7_sw_only));
        assert!(reg.is_channel_frozen(ch7_uncertain));
        assert!(reg.channel_has_hw_or_uncertain_state(ch7_uncertain));
        assert!(reg.is_channel_frozen(ch7_detached));
        assert!(reg.channel_has_hw_or_uncertain_state(ch7_detached));
        assert_eq!(reg.channel_destroy(ch7_sw_only), NvStatus::OK);
        assert!(!reg.channel_exists(ch7_sw_only));
    }

    #[test]
    fn freeze_releases_software_only_channels_while_protecting_hw_and_uncertain_channels() {
        let mut reg = UvmInterfaceRegistry::new(false, false);

        let uuid = [0x1c; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, 0x200_0000);
        desc.gpu_id = 12;
        desc.incarnation = 1;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();

        let (s, _) = reg.session_create().unwrap();
        let dev = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(dev, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();

        // Repeatedly allocate, freeze, and destroy software-only channels beyond the fixed
        // 256-slot table capacity to prove software-only channels never leak slots on freeze.
        for iter in 0..(MAX_UVM_CHANNELS + 16) {
            let ch = reg
                .channel_allocate(
                    tsg,
                    UvmGpuChannelAllocParams {
                        num_gp_fifo_entries: 64,
                        gp_fifo_loc: 1,
                        gp_put_loc: 1,
                    },
                )
                .unwrap_or_else(|e| panic!("sw-only channel alloc failed at iter {iter}: {e:?}"));
            assert!(!reg.channel_has_hw_or_uncertain_state(ch));
            assert!(!reg.freeze_quarantined_for_gpu(12, 1));
            assert!(!reg.is_channel_frozen(ch));
            assert_eq!(reg.channel_destroy(ch), NvStatus::OK);
            assert!(!reg.channel_exists(ch));
        }

        // A channel with a mapped GPFIFO VA (even if not `hw_gpu_bound`) and a hardware-bound
        // channel MUST still be frozen and protected.
        let ch_gpfifo = reg
            .channel_allocate(
                tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        reg.channel_set_hw_gpfifo(ch_gpfifo, 0x1_0000_0000, 0x1000, 0x5000, 0x6000);
        let ch_hw = reg
            .channel_allocate(
                tsg,
                UvmGpuChannelAllocParams {
                    num_gp_fifo_entries: 64,
                    gp_fifo_loc: 1,
                    gp_put_loc: 1,
                },
            )
            .unwrap();
        reg.channel_set_hw(ch_hw, 12, 6, 32, 0x8_0000, 0x90_0000);

        assert!(reg.channel_has_hw_or_uncertain_state(ch_gpfifo));
        assert!(reg.channel_has_hw_or_uncertain_state(ch_hw));
        assert!(reg.freeze_quarantined_for_gpu(12, 1));
        assert!(reg.is_channel_frozen(ch_gpfifo));
        assert!(reg.is_channel_frozen(ch_hw));
    }

    #[test]
    fn pma_overlapping_roots_reclaim_after_reverse_order_proofs_and_respect_freeze() {
        // Case 1: Freed page `p[0]` overlaps PDB roots from BOTH incarnations 1 and 2.
        // Proof 2 removes root 2 (page must stay quarantined because root 1 still overlaps).
        // Proof 1 then removes root 1 (last overlapping root): `p[0]` MUST be reclaimed
        // even though it was tagged with incarnation 2.
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x9e; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, 0x102_0000);
        desc.gpu_id = 26;
        desc.incarnation = 1;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();
        reg.set_gpu_pma_base(&uuid, 0x100_0000);
        let (s, _) = reg.session_create().unwrap();

        let d1 = reg.device_create(s, &uuid).unwrap();
        let (vas1, _) = reg
            .address_space_create(d1, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let mut p = [0u64; 2];
        assert_eq!(reg.pma_alloc_pages(d1, 0x1_0000, &mut p), NvStatus::OK);
        assert!(reg.quarantine_unstopped_pdb(vas1, 26, p[0], 0x1_0000));

        desc.incarnation = 2;
        reg.add_probed_gpu(desc).unwrap();
        let d2 = reg.device_create(s, &uuid).unwrap();
        let (vas2, _) = reg
            .address_space_create(d2, 0x2000_0000, 0x1_0000_0000, false)
            .unwrap();
        assert!(reg.quarantine_unstopped_pdb(vas2, 26, p[0], 0x1_0000));

        // Free `p[0]` while both roots overlap it -> tagged with max overlapping incarnation 2.
        assert_eq!(reg.pma_free_pages(d2, &[p[0]], 0x1_0000), NvStatus::OK);
        assert!(reg.pma_quarantined_extents[0].extents.iter().any(
            |&(start, len, inc, frozen)| start == p[0] && len == 0x1_0000 && inc == 2 && !frozen
        ));

        // Proof 2 FIRST: removes root 2, but root 1 still overlaps `p[0]`, so `p[0]` stays withheld.
        reg.reclaim_quarantined_allocs_for_gpu(26, 2);
        assert!(reg.pma_quarantined_extents[0]
            .extents
            .iter()
            .any(|&(start, len, _, _)| start == p[0] && len == 0x1_0000));
        let mut out = [0u64; 1];
        assert_eq!(
            reg.pma_alloc_pages(d2, 0x1_0000, &mut out),
            NV_ERR_INSUFFICIENT_RESOURCES
        );

        // Proof 1 SECOND: removes root 1 (last overlapping root) -> `p[0]` MUST be reclaimed.
        reg.reclaim_quarantined_allocs_for_gpu(26, 1);
        assert!(reg.pma_quarantined_extents[0].extents.is_empty());
        assert_eq!(reg.pma_alloc_pages(d2, 0x1_0000, &mut out), NvStatus::OK);
        assert_eq!(out[0], p[0]);

        // Case 2: If incarnation 1 is frozen before reverse-order proofs, frozen root 1 MUST
        // continue blocking `p[0]` across both proof 2 and proof 1.
        let mut reg_f1 = UvmInterfaceRegistry::new(false, false);
        let uuid_f1 = [0x9f; 16];
        let mut desc_f1 = UvmGpuDescriptor::tesla_v100(uuid_f1, 0x1db5, 0x102_0000);
        desc_f1.gpu_id = 27;
        desc_f1.incarnation = 1;
        desc_f1.live_probe = true;
        reg_f1.add_probed_gpu(desc_f1).unwrap();
        reg_f1.set_gpu_pma_base(&uuid_f1, 0x100_0000);
        let (sf1, _) = reg_f1.session_create().unwrap();
        let f1_d1 = reg_f1.device_create(sf1, &uuid_f1).unwrap();
        let (f1_vas1, _) = reg_f1
            .address_space_create(f1_d1, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let mut pf1 = [0u64; 2];
        assert_eq!(
            reg_f1.pma_alloc_pages(f1_d1, 0x1_0000, &mut pf1),
            NvStatus::OK
        );
        assert!(reg_f1.quarantine_unstopped_pdb(f1_vas1, 27, pf1[0], 0x1_0000));
        desc_f1.incarnation = 2;
        reg_f1.add_probed_gpu(desc_f1).unwrap();
        let f1_d2 = reg_f1.device_create(sf1, &uuid_f1).unwrap();
        let (f1_vas2, _) = reg_f1
            .address_space_create(f1_d2, 0x2000_0000, 0x1_0000_0000, false)
            .unwrap();
        assert!(reg_f1.quarantine_unstopped_pdb(f1_vas2, 27, pf1[0], 0x1_0000));
        assert_eq!(
            reg_f1.pma_free_pages(f1_d2, &[pf1[0]], 0x1_0000),
            NvStatus::OK
        );
        assert!(reg_f1.freeze_quarantined_for_gpu(27, 1));
        reg_f1.reclaim_quarantined_allocs_for_gpu(27, 2);
        reg_f1.reclaim_quarantined_allocs_for_gpu(27, 1);
        assert!(reg_f1.pma_quarantined_extents[0]
            .extents
            .iter()
            .any(|&(start, len, _, _)| start == pf1[0] && len == 0x1_0000));
        assert_eq!(
            reg_f1.pma_alloc_pages(f1_d2, 0x1_0000, &mut out),
            NV_ERR_INSUFFICIENT_RESOURCES
        );

        // Case 3: If incarnation 2 is frozen while `pf2[0]` is tagged with incarnation 2,
        // proof 1 MUST NOT release the frozen extent.
        let mut reg_f2 = UvmInterfaceRegistry::new(false, false);
        let uuid_f2 = [0xa0; 16];
        let mut desc_f2 = UvmGpuDescriptor::tesla_v100(uuid_f2, 0x1db5, 0x102_0000);
        desc_f2.gpu_id = 28;
        desc_f2.incarnation = 1;
        desc_f2.live_probe = true;
        reg_f2.add_probed_gpu(desc_f2).unwrap();
        reg_f2.set_gpu_pma_base(&uuid_f2, 0x100_0000);
        let (sf2, _) = reg_f2.session_create().unwrap();
        let f2_d1 = reg_f2.device_create(sf2, &uuid_f2).unwrap();
        let (f2_vas1, _) = reg_f2
            .address_space_create(f2_d1, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let mut pf2 = [0u64; 2];
        assert_eq!(
            reg_f2.pma_alloc_pages(f2_d1, 0x1_0000, &mut pf2),
            NvStatus::OK
        );
        assert!(reg_f2.quarantine_unstopped_pdb(f2_vas1, 28, pf2[0], 0x1_0000));
        desc_f2.incarnation = 2;
        reg_f2.add_probed_gpu(desc_f2).unwrap();
        let f2_d2 = reg_f2.device_create(sf2, &uuid_f2).unwrap();
        let (f2_vas2, _) = reg_f2
            .address_space_create(f2_d2, 0x2000_0000, 0x1_0000_0000, false)
            .unwrap();
        assert!(reg_f2.quarantine_unstopped_pdb(f2_vas2, 28, pf2[0], 0x1_0000));
        assert_eq!(
            reg_f2.pma_free_pages(f2_d2, &[pf2[0]], 0x1_0000),
            NvStatus::OK
        );
        assert!(reg_f2.freeze_quarantined_for_gpu(28, 2));
        reg_f2.reclaim_quarantined_allocs_for_gpu(28, 1);
        assert!(reg_f2.pma_quarantined_extents[0]
            .extents
            .iter()
            .any(|&(start, len, _, frozen)| start == pf2[0] && len == 0x1_0000 && frozen));
        assert_eq!(
            reg_f2.pma_alloc_pages(f2_d2, 0x1_0000, &mut out),
            NV_ERR_INSUFFICIENT_RESOURCES
        );
    }

    #[test]
    fn collect_runlist_channels_for_incarnation_excludes_prior_and_frozen_attachments() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x99; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100(uuid, 0x1db5, 0x103_0000);
        desc.gpu_id = 31;
        desc.incarnation = 1;
        desc.live_probe = true;
        reg.add_probed_gpu(desc).unwrap();

        let (sess, _) = reg.session_create().unwrap();
        let dev1 = reg.device_create(sess, &uuid).unwrap();
        let (vas1, _) = reg
            .address_space_create(dev1, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let tsg_params = UvmGpuTsgAllocParams {
            engine_type: 0,
            engine_index: 0,
        };
        let tsg1 = reg.tsg_allocate(vas1, tsg_params).unwrap();
        let ch_params = UvmGpuChannelAllocParams {
            num_gp_fifo_entries: 64,
            gp_fifo_loc: 1,
            gp_put_loc: 1,
        };
        let ch1 = reg.channel_allocate(tsg1, ch_params).unwrap();
        reg.channel_set_hw(ch1, 31, 0, 10, 0x8_0000, 0x90_0000);

        // Advance to replacement incarnation 2 on the same GPU slot and allocate ch2.
        desc.incarnation = 2;
        reg.add_probed_gpu(desc).unwrap();
        let dev2 = reg.device_create(sess, &uuid).unwrap();
        let (vas2, _) = reg
            .address_space_create(dev2, 0x2000_0000, 0x1_0000_0000, false)
            .unwrap();
        let tsg2 = reg.tsg_allocate(vas2, tsg_params).unwrap();
        let ch2 = reg.channel_allocate(tsg2, ch_params).unwrap();
        reg.channel_set_hw(ch2, 31, 0, 11, 0xa_0000, 0xb0_0000);

        let mut entries = [(0u16, 0u16, 0u64, 0u64); 8];
        let ch1_hw = reg.channel_hw_info(ch1).unwrap().3;
        let ch2_hw = reg.channel_hw_info(ch2).unwrap().3;

        // Before freezing inc 1, incarnation isolation alone must exclude ch1 from inc 2 while
        // inc 1 itself still reports ch1 as live.
        let n_inc2_before = reg.collect_runlist_channels_for_incarnation(31, 2, 0, &mut entries);
        assert_eq!(
            n_inc2_before, 1,
            "incarnation 2 collection must exclude prior-incarnation ch1 even before freeze"
        );
        assert_eq!(entries[0].1, ch2_hw);
        assert_ne!(entries[0].1, ch1_hw);
        assert_eq!(
            reg.collect_runlist_channels_excluding_for_incarnation(31, 2, 0, ch2, &mut entries),
            0,
            "excluding ch2 before freeze must not leak prior-incarnation ch1"
        );
        let n_inc1_before = reg.collect_runlist_channels_for_incarnation(31, 1, 0, &mut entries);
        assert_eq!(n_inc1_before, 1);
        assert_eq!(entries[0].1, ch1_hw);

        // Now freeze incarnation 1 (leaves incarnation 2 live): frozen-state filter alone must
        // exclude ch1 when collecting incarnation 1, while inc 2 remains intact.
        assert!(reg.freeze_quarantined_for_gpu(31, 1));

        let n_inc1_after = reg.collect_runlist_channels_for_incarnation(31, 1, 0, &mut entries);
        assert_eq!(
            n_inc1_after, 0,
            "frozen incarnation 1 must exclude frozen channel ch1"
        );
        let n_inc2_after = reg.collect_runlist_channels_for_incarnation(31, 2, 0, &mut entries);
        assert_eq!(
            n_inc2_after, 1,
            "freezing inc 1 must keep replacement inc 2 channel live"
        );
        assert_eq!(entries[0].1, ch2_hw);
    }
}
