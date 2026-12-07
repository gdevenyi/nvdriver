//! RM-side `nvUvmInterface*` dispatch state machine for stock `nvidia-uvm.ko` (580.178.04).
//!
//! Implements the exact lifecycle, ref-counting, error codes, and C-ABI struct filling of
//! `/usr/src/nvidia-srv-580.178.04/nvidia/nv_uvm_interface.c` across all supported NVIDIA
//! architectures (Maxwell through Blackwell) without heap allocation.

use super::device::{ARCH_VOLTA, ARCH_VOLTA2};
use super::va_space::GpuProperties;
use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::gv11b_gr::{GV11B_GPC_COUNT, GV11B_TPC_PER_GPC};
use crate::gpu::legacy_hal::chip::{ChipId as LegacyChipId, ChipProfile as LegacyChipProfile};
use crate::gpu::multi_gpu::PeerLink;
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
    /// `true` when populated from a live kernel GPU probe (distinguishing a live GPU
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

const fn legacy_chip_name_bytes(id: LegacyChipId) -> &'static [u8] {
    match id {
        LegacyChipId::Gm107 => b"NVIDIA Maxwell (GM107)",
        LegacyChipId::Gm108 => b"NVIDIA Maxwell (GM108)",
        LegacyChipId::Gm200 => b"NVIDIA Maxwell (GM200)",
        LegacyChipId::Gm204 => b"NVIDIA Maxwell (GM204)",
        LegacyChipId::Gm206 => b"NVIDIA Maxwell (GM206)",
        LegacyChipId::Gp100 => b"Tesla P100",
        LegacyChipId::Gp102 => b"NVIDIA Pascal (GP102)",
        LegacyChipId::Gp104 => b"NVIDIA Pascal (GP104)",
        LegacyChipId::Gp106 => b"NVIDIA Pascal (GP106)",
        LegacyChipId::Gp107 => b"NVIDIA Pascal (GP107)",
        LegacyChipId::Gp108 => b"NVIDIA Pascal (GP108)",
    }
}

/// Result of looking up an RM channel object during UVM channel retention, separating a
/// missing RM lookup from a GR context-clone failure on an existing channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetainedChannelLookup {
    /// Channel found in RM (with GR context ready when on runlist 0).
    Found {
        runlist_id: u32,
        group_id: u32,
        chid: u32,
        inst_addr: u64,
        ctx_vram: u64,
        ctx_size: u64,
    },
    /// RM API node not ready or channel handle absent; preserve fallback zeroed metadata.
    Missing(NvStatus),
    /// Channel exists in RM, but cloning/preparing its GR context buffer failed; abort retention.
    ContextCloneError(NvStatus),
}

/// Active and maximum GPC/TPC geometry for Maxwell (`GM107`–`GM206`) and Pascal
/// (`GP100`–`GP108`) GPUs reported via `UvmGpuInfo` and `UvmGpuAddressSpaceInfo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LegacyGrTopology {
    pub gpc_count: u32,
    pub max_gpc_count: u32,
    pub tpc_count: u32,
    pub max_tpc_per_gpc_count: u32,
}

impl LegacyGrTopology {
    /// Per-chip Maxwell/Pascal full-die GPC/TPC geometry (`NV_SCAL_LITTER_NUM_GPCS` and
    /// `NV_SCAL_LITTER_NUM_TPC_PER_GPC` in 580.178.04) used when live BAR0 floorsweeping
    /// registers are unavailable.
    pub const fn for_chip(id: LegacyChipId) -> Self {
        let (max_gpc, max_tpc_per_gpc) = match id {
            LegacyChipId::Gm107 => (1, 5),
            LegacyChipId::Gm108 => (1, 3),
            LegacyChipId::Gm200 => (6, 4),
            LegacyChipId::Gm204 => (4, 4),
            LegacyChipId::Gm206 => (2, 4),
            LegacyChipId::Gp100 => (6, 5),
            LegacyChipId::Gp102 => (6, 5),
            LegacyChipId::Gp104 => (4, 5),
            LegacyChipId::Gp106 => (2, 5),
            LegacyChipId::Gp107 => (2, 3),
            LegacyChipId::Gp108 => (1, 3),
        };
        Self {
            gpc_count: max_gpc,
            max_gpc_count: max_gpc,
            tpc_count: max_gpc * max_tpc_per_gpc,
            max_tpc_per_gpc_count: max_tpc_per_gpc,
        }
    }

    /// Uses live probed counts when valid (all counts positive and active/maximum counts within
    /// per-chip architectural maxima), falling back to [`Self::for_chip`] otherwise.
    pub const fn resolve(id: LegacyChipId, probed: Option<Self>) -> Self {
        let chip_max = Self::for_chip(id);
        match probed {
            Some(t)
                if t.gpc_count > 0
                    && t.max_gpc_count >= t.gpc_count
                    && t.max_gpc_count <= chip_max.max_gpc_count
                    && t.tpc_count > 0
                    && t.max_tpc_per_gpc_count > 0
                    && t.max_tpc_per_gpc_count <= chip_max.max_tpc_per_gpc_count
                    && t.tpc_count <= t.gpc_count.saturating_mul(t.max_tpc_per_gpc_count) =>
            {
                t
            }
            _ => chip_max,
        }
    }
}

struct LegacyChipMeta {
    name: &'static [u8],
    family: ArchFamily,
    gpu_arch: u32,
    gpu_implementation: u32,
    default_dma_limit: u64,
    reserved_fb_bytes: u64,
    topology: LegacyGrTopology,
}

const fn derive_legacy_chip_meta(
    profile: &LegacyChipProfile,
    fb_size_bytes: u64,
    probed_topology: Option<LegacyGrTopology>,
) -> LegacyChipMeta {
    let name = legacy_chip_name_bytes(profile.id);
    let family = match profile.arch {
        0x11 => ArchFamily::Maxwell1,
        0x12 => ArchFamily::Maxwell2,
        0x13 => ArchFamily::Pascal,
        _ => ArchFamily::Volta,
    };
    let gpu_arch = (profile.arch as u32) << 4;
    let gpu_implementation = profile.impl_id as u32;
    let dma_bits = GpuProperties::dma_bits_for_arch(gpu_arch);
    let default_dma_limit = if dma_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << dma_bits) - 1
    };
    let reserved_fb_bytes = if fb_size_bytes / 8 < 256 * 1024 * 1024 {
        fb_size_bytes / 8
    } else {
        256 * 1024 * 1024
    };
    let topology = LegacyGrTopology::resolve(profile.id, probed_topology);
    LegacyChipMeta {
        name,
        family,
        gpu_arch,
        gpu_implementation,
        default_dma_limit,
        reserved_fb_bytes,
        topology,
    }
}

/// Writes `src` into a fixed-size NUL-padded GPU name buffer without letting LLVM lower the
/// runtime-length copy/zero-tail into `memcpy`/`memset` GOT calls in kernel objects.
fn write_gpu_name_no_libc(dst: &mut [u8; UVM_GPU_NAME_LENGTH], src: &[u8]) {
    let mut i = 0;
    while i < UVM_GPU_NAME_LENGTH {
        let b = if i < src.len() && i < UVM_GPU_NAME_LENGTH - 1 {
            src[i]
        } else {
            0
        };
        dst[i] = core::hint::black_box(b);
        i += 1;
    }
}

/// Copies a `UvmGpuDescriptor` field-by-field so kernel objects never synthesize a `memcpy`
/// GOT relocation for the 184-byte struct.
fn copy_uvm_desc_no_libc(dst: &mut UvmGpuDescriptor, src: &UvmGpuDescriptor) {
    dst.uuid = src.uuid;
    let mut i = 0;
    while i < UVM_GPU_NAME_LENGTH {
        dst.name[i] = core::hint::black_box(src.name[i]);
        i += 1;
    }
    dst.family = src.family;
    dst.gpu_arch = src.gpu_arch;
    dst.gpu_implementation = src.gpu_implementation;
    dst.gpc_count = src.gpc_count;
    dst.max_gpc_count = src.max_gpc_count;
    dst.tpc_count = src.tpc_count;
    dst.max_tpc_per_gpc_count = src.max_tpc_per_gpc_count;
    dst.fb_size_bytes = src.fb_size_bytes;
    dst.reserved_fb_bytes = src.reserved_fb_bytes;
    dst.ecc_enabled = src.ecc_enabled;
    dst.nvlink_recovery_enabled = src.nvlink_recovery_enabled;
    dst.numa_enabled = src.numa_enabled;
    dst.numa_node_id = src.numa_node_id;
    dst.pci_dev_cookie = src.pci_dev_cookie;
    dst.dma_addressable_start = src.dma_addressable_start;
    dst.dma_addressable_limit = src.dma_addressable_limit;
    dst.bar0_vaddr = src.bar0_vaddr;
    dst.fault_ring_cpu = src.fault_ring_cpu;
    dst.fault_ring_size = src.fault_ring_size;
    dst.gpu_id = src.gpu_id;
    dst.live_probe = src.live_probe;
}

impl UvmGpuDescriptor {
    const EMPTY: Self = Self {
        uuid: [0u8; 16],
        name: [0u8; UVM_GPU_NAME_LENGTH],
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
        live_probe: false,
    };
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
            live_probe: false,
        }
    }

    /// Helper for live Maxwell (`GM107`–`GM206`) and Pascal (`GP100`–`GP108`) GPUs probed
    /// through the pre-GSP legacy runtime path, preserving the exact chip family/arch/impl so
    /// `arch_uvm_classes_for_chip` selects `0xa16f` (GM10x), `0xb06f` (GM20x), or `0xc06f` (GP10x).
    pub const fn for_legacy_chip(
        profile: &LegacyChipProfile,
        uuid: [u8; 16],
        fb_size_bytes: u64,
        ecc_enabled: bool,
    ) -> Self {
        Self::for_legacy_chip_with_topology(profile, uuid, fb_size_bytes, ecc_enabled, None)
    }

    /// Variant of [`Self::for_legacy_chip`] accepting live probed GPC/TPC geometry (falling
    /// back to per-chip 580.178.04 HAL counts when `probed_topology` is `None` or invalid).
    pub const fn for_legacy_chip_with_topology(
        profile: &LegacyChipProfile,
        uuid: [u8; 16],
        fb_size_bytes: u64,
        ecc_enabled: bool,
        probed_topology: Option<LegacyGrTopology>,
    ) -> Self {
        let meta = derive_legacy_chip_meta(profile, fb_size_bytes, probed_topology);
        Self {
            uuid,
            name: copy_gpu_name(meta.name),
            family: meta.family,
            gpu_arch: meta.gpu_arch,
            gpu_implementation: meta.gpu_implementation,
            gpc_count: meta.topology.gpc_count,
            max_gpc_count: meta.topology.max_gpc_count,
            tpc_count: meta.topology.tpc_count,
            max_tpc_per_gpc_count: meta.topology.max_tpc_per_gpc_count,
            fb_size_bytes,
            reserved_fb_bytes: meta.reserved_fb_bytes,
            ecc_enabled,
            nvlink_recovery_enabled: false,
            numa_enabled: false,
            numa_node_id: 0,
            pci_dev_cookie: 0,
            dma_addressable_start: 0,
            dma_addressable_limit: meta.default_dma_limit,
            bar0_vaddr: 0,
            fault_ring_cpu: 0,
            fault_ring_size: 0,
            gpu_id: 0,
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

#[derive(Clone, Copy)]
struct RegisteredGpu {
    present: bool,
    desc: UvmGpuDescriptor,
    refcount: u32,
    pma_next_phys: u64,
    removing: bool,
    bind_epoch: u64,
}

impl RegisteredGpu {
    const EMPTY: Self = Self {
        present: false,
        desc: UvmGpuDescriptor::EMPTY,
        refcount: 0,
        pma_next_phys: 0,
        removing: false,
        bind_epoch: 0,
    };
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
    owns_page_fault_intr: bool,
    prefetch_faults_enabled: bool,
}

/// Snapshot of all VRAM root physical addresses owned or referenced by a VA space prior to teardown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VasCleanupRoots {
    pub gpu_id: u32,
    pub hw_root: u64,
    pub committed_root: u64,
    pub rm_root: u64,
    pub last_vram_pde3: u64,
    pub engine_owned_root: u64,
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
struct AddressSpaceSlot {
    handle: u64,
    device_handle: u64,
    /// Hardware GPU ID active on `device_handle` at creation time (`None` for unprobed synthetic
    /// descriptors with `!live_probe && gpu_id == 0`), keeping cleanup roots and root-use checks
    /// tied to the GPU binding that allocated this VA space even across same-UUID rebinds.
    hw_gpu_id: Option<u32>,
    /// Monotonic `RegisteredGpu::bind_epoch` active on `device_handle` at creation time, letting
    /// admission paths (such as `channel_allocate`) reject pre-rebind VA spaces while preserving
    /// the creation-time `hw_gpu_id` used for cleanup.
    bind_epoch: u64,
    hw_bar0_vaddr: usize,
    va_base: u64,
    va_size: u64,
    ats_enabled: bool,
    page_dir_phys: Option<u64>,
    page_dir_entries: u32,
    page_dir_vidmem: bool,
    page_dir_pasid: u32,
    hw_pde3: u64,
    hw_pde3_vidmem: bool,
    hw_pde0: u64,
    last_vram_pde3: u64,
    engine_owned_root: u64,
    user_client: u32,
    user_va_space: u32,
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
    hw_gpu_id: u32,
    has_hw_gpu_uuid: bool,
    hw_gpu_uuid: [u8; 16],
    hw_runlist: u32,
    hw_tsg_id: u16,
    hw_chid: u16,
    hw_inst_phys: u64,
    hw_userd_phys: u64,
    hw_gpfifo_va: u64,
    hw_gpfifo_bytes: u64,
    hw_gpfifo_pde3: u64,
    hw_gpfifo_pde0: u64,
    /// Set when hardware channel teardown failed: excludes the channel from all
    /// subsequent runlist submissions while retaining its `hw_inst_phys` and GPFIFO VA
    /// until teardown succeeds or GPU quiescence purges it.
    teardown_failed: bool,
}

/// Compact 32-byte per-channel quarantine entry indexed by `hw_chid - 64` inside the owning
/// GPU's [`FailedChannelPool`], keeping uncertain `hw_chid`/`hw_tsg_id` and backing reserved
/// on that GPU without consuming shared live channel admission slots for other GPUs.
#[derive(Clone, Copy)]
struct FailedChannelEntry {
    handle: u64,
    hw_inst_pfn: u32,
    hw_gpfifo_off: u32,
    hw_gpfifo_bytes: u32,
    hw_gpfifo_pde3_pfn: u32,
    hw_gpfifo_pde0_pfn: u32,
    hw_tsg_id: u16,
    /// `tsg_idx + 1` into `UvmInterfaceRegistry::tsgs` while attached (`0` when detached).
    tsg_slot_plus1: u8,
    /// Bits `0..=3`: `hw_runlist`; bit `6`: `in_use`; bit `7`: `teardown_failed`.
    meta: u8,
}

impl FailedChannelEntry {
    const FLAG_IN_USE: u8 = 1 << 6;
    const FLAG_TEARDOWN_FAILED: u8 = 1 << 7;
    const RUNLIST_MASK: u8 = 0x0f;

    const EMPTY: Self = Self {
        handle: 0,
        hw_inst_pfn: 0,
        hw_gpfifo_off: 0,
        hw_gpfifo_bytes: 0,
        hw_gpfifo_pde3_pfn: 0,
        hw_gpfifo_pde0_pfn: 0,
        hw_tsg_id: 0,
        tsg_slot_plus1: 0,
        meta: 0,
    };

    #[inline]
    const fn in_use(self) -> bool {
        (self.meta & Self::FLAG_IN_USE) != 0
    }

    #[inline]
    const fn teardown_failed(self) -> bool {
        (self.meta & Self::FLAG_TEARDOWN_FAILED) != 0
    }

    #[inline]
    const fn hw_runlist(self) -> u32 {
        (self.meta & Self::RUNLIST_MASK) as u32
    }

    #[inline]
    const fn hw_inst_phys(self) -> u64 {
        (self.hw_inst_pfn as u64) << 12
    }

    #[inline]
    const fn hw_gpfifo_va(self) -> u64 {
        if self.hw_gpfifo_bytes == 0 {
            0
        } else {
            GPFIFO_VA_BASE + (self.hw_gpfifo_off as u64)
        }
    }

    #[inline]
    const fn hw_gpfifo_pde3(self) -> u64 {
        (self.hw_gpfifo_pde3_pfn as u64) << 12
    }

    #[inline]
    const fn hw_gpfifo_pde0(self) -> u64 {
        (self.hw_gpfifo_pde0_pfn as u64) << 12
    }

    #[inline]
    fn clear(&mut self) {
        self.handle = 0;
        self.hw_inst_pfn = 0;
        self.hw_gpfifo_off = 0;
        self.hw_gpfifo_bytes = 0;
        self.hw_gpfifo_pde3_pfn = 0;
        self.hw_gpfifo_pde0_pfn = 0;
        self.hw_tsg_id = 0;
        self.tsg_slot_plus1 = 0;
        self.meta = 0;
    }
}

/// Per-GPU quarantine pool for channels whose hardware teardown was not confirmed.
#[derive(Clone, Copy)]
struct FailedChannelPool {
    in_use: bool,
    has_uuid: bool,
    gpu_id: u32,
    uuid: [u8; 16],
    count: usize,
    entries: [FailedChannelEntry; MAX_UVM_CHANNELS],
}

impl FailedChannelPool {
    const EMPTY: Self = Self {
        in_use: false,
        has_uuid: false,
        gpu_id: 0,
        uuid: [0; 16],
        count: 0,
        entries: [FailedChannelEntry::EMPTY; MAX_UVM_CHANNELS],
    };

    fn release_if_empty(&mut self) {
        if self.count == 0 {
            self.in_use = false;
            self.has_uuid = false;
            self.gpu_id = 0;
            self.uuid = [0; 16];
        }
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
    phys_handle: u32,
    hw_mapped: bool,
    free_pending: bool,
    hw_mapped_gpu_id: u32,
    has_hw_mapped_uuid: bool,
    hw_mapped_uuid: [u8; 16],
    hw_mapped_pde3: u64,
    hw_mapped_pde0: u64,
    hw_mapped_pages: u64,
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

// Keep internal GPFIFO rings strictly disjoint from the golden global GR circular buffers
// (`SCRUB_*`, `BUNDLE_CB`, `PAGEPOOL`, `GOLDEN_CTX`, `ATTRIBUTE_CB`) in `[0x1_0000_0000, 0x1_0200_0000)`.
const GPFIFO_VA_BASE: u64 = 0x1_0200_0000;
const GPFIFO_VA_LIMIT: u64 = 0x1_2000_0000;
const GPFIFO_WINDOW_BYTES: u32 = (GPFIFO_VA_LIMIT - GPFIFO_VA_BASE) as u32;
const MAX_UNCONFIRMED_GPFIFO_VAS: usize = MAX_UVM_CHANNELS;
const MAX_GPFIFO_FREE_EXTENTS: usize = MAX_UVM_CHANNELS * 3;
const ORDINARY_GPU_VA_BASE: u64 = 0x1_2000_0000;
const ORDINARY_GPU_VA_LIMIT: u64 = 1u64 << 47;
pub const MAX_PENDING_ENGINE_VAS_DESTROYS: usize = MAX_UVM_ADDRESS_SPACES * 2;

/// Isolated per-GPU GPFIFO internal VA allocator and unconfirmed-teardown ledger.
///
/// Storing relative `(start_off, end_off)` / `(start_off, len)` offsets inside the
/// 480 MiB `[GPFIFO_VA_BASE, GPFIFO_VA_LIMIT)` window (disjoint from `[0x1_0000_0000, 0x1_0200_0000)`
/// global GR buffers) keeps each per-GPU pool compact while guaranteeing that saturating
/// unconfirmed reservations on GPU A can never deny GPFIFO VA allocation or channel creation on GPU B.
#[derive(Clone, Copy)]
struct GpfifoVaPool {
    in_use: bool,
    has_uuid: bool,
    gpu_id: u32,
    uuid: [u8; 16],
    next_offset: u32,
    active_count: usize,
    unconfirmed_count: usize,
    free_count: usize,
    /// Free extents `(start_off, end_off)` relative to `GPFIFO_VA_BASE`; empty slots have `end_off == 0`.
    free_extents: [(u32, u32); MAX_GPFIFO_FREE_EXTENTS],
    /// Unconfirmed reservations `(start_off, aligned_bytes)` relative to `GPFIFO_VA_BASE`; empty slots have `len == 0`.
    unconfirmed: [(u32, u32); MAX_UNCONFIRMED_GPFIFO_VAS],
}

impl GpfifoVaPool {
    const EMPTY: Self = Self {
        in_use: false,
        has_uuid: false,
        gpu_id: 0,
        uuid: [0; 16],
        next_offset: 0,
        active_count: 0,
        unconfirmed_count: 0,
        free_count: 0,
        free_extents: [(0, 0); MAX_GPFIFO_FREE_EXTENTS],
        unconfirmed: [(0, 0); MAX_UNCONFIRMED_GPFIFO_VAS],
    };

    const fn is_empty(&self) -> bool {
        self.active_count == 0
            && self.unconfirmed_count == 0
            && self.free_count == 0
            && self.next_offset == 0
    }

    fn release_if_empty(&mut self) {
        if self.is_empty() {
            self.in_use = false;
            self.has_uuid = false;
            self.gpu_id = 0;
            self.uuid = [0; 16];
        }
    }

    fn alloc(&mut self, aligned_bytes: u32, align: u32) -> Option<u64> {
        if self.active_count + self.unconfirmed_count >= MAX_UNCONFIRMED_GPFIFO_VAS {
            return None;
        }
        let used_extents = self.free_count + self.active_count + self.unconfirmed_count;
        let mut best: Option<(usize, u32, u32, u32, u32)> = None;
        for (idx, &(start, end)) in self.free_extents.iter().enumerate() {
            if end == 0 {
                continue;
            }
            let Some(aligned_start) = start.checked_add(align - 1).map(|v| v & !(align - 1)) else {
                continue;
            };
            let Some(alloc_end) = aligned_start.checked_add(aligned_bytes) else {
                continue;
            };
            if alloc_end > end {
                continue;
            }
            let delta = match (aligned_start > start, alloc_end < end) {
                (false, false) => 0,
                (false, true) | (true, false) => 1,
                (true, true) => 2,
            };
            if used_extents + delta > MAX_GPFIFO_FREE_EXTENTS {
                continue;
            }
            if best.is_none_or(|(_, _, _, prev_off, _)| aligned_start < prev_off) {
                best = Some((idx, start, end, aligned_start, alloc_end));
            }
        }
        if let Some((idx, start, end, aligned_start, alloc_end)) = best {
            match (aligned_start > start, alloc_end < end) {
                (false, false) => {
                    self.free_extents[idx] = (0, 0);
                    self.free_count -= 1;
                }
                (false, true) => self.free_extents[idx] = (alloc_end, end),
                (true, false) => self.free_extents[idx] = (start, aligned_start),
                (true, true) => {
                    let empty_idx = self.free_extents.iter().position(|&(_, e)| e == 0)?;
                    self.free_extents[idx] = (start, aligned_start);
                    self.free_extents[empty_idx] = (alloc_end, end);
                    self.free_count += 1;
                }
            }
            self.active_count += 1;
            return Some(GPFIFO_VA_BASE + u64::from(aligned_start));
        }
        let prev_next = self.next_offset;
        let off = prev_next.checked_add(align - 1)? & !(align - 1);
        let next = off.checked_add(aligned_bytes)?;
        if next > GPFIFO_WINDOW_BYTES {
            return None;
        }
        let has_align_gap = off > prev_next;
        let delta = if has_align_gap { 2 } else { 1 };
        if used_extents + delta > MAX_GPFIFO_FREE_EXTENTS {
            return None;
        }
        if has_align_gap {
            let empty_idx = self.free_extents.iter().position(|&(_, e)| e == 0)?;
            self.free_extents[empty_idx] = (prev_next, off);
            self.free_count += 1;
        }
        self.next_offset = next;
        self.active_count += 1;
        Some(GPFIFO_VA_BASE + u64::from(off))
    }

    fn free_extent(&mut self, start_off: u32, aligned_bytes: u32) -> bool {
        if aligned_bytes == 0 {
            return false;
        }
        let mut start = start_off;
        let Some(mut end) = start_off.checked_add(aligned_bytes) else {
            return false;
        };
        if end > self.next_offset {
            return false;
        }
        if self
            .free_extents
            .iter()
            .any(|&(s, e)| e != 0 && s < end && start < e)
        {
            return false;
        }
        loop {
            let mut merged = false;
            for slot in self.free_extents.iter_mut() {
                let (s, e) = *slot;
                if e != 0 && (e == start || s == end) {
                    start = start.min(s);
                    end = end.max(e);
                    *slot = (0, 0);
                    self.free_count -= 1;
                    merged = true;
                }
            }
            if !merged {
                break;
            }
        }
        if end == self.next_offset {
            self.next_offset = start;
            return true;
        }
        for slot in self.free_extents.iter_mut() {
            if slot.1 == 0 {
                *slot = (start, end);
                self.free_count += 1;
                return true;
            }
        }
        false
    }

    fn free_active(&mut self, start_off: u32, aligned_bytes: u32) -> bool {
        if self.active_count == 0 || aligned_bytes == 0 {
            return false;
        }
        let Some(end) = start_off.checked_add(aligned_bytes) else {
            return false;
        };
        if self
            .unconfirmed
            .iter()
            .any(|&(s, len)| len != 0 && s < end && start_off < s.saturating_add(len))
        {
            return false;
        }
        if !self.free_extent(start_off, aligned_bytes) {
            return false;
        }
        self.active_count -= 1;
        self.release_if_empty();
        true
    }

    fn retain_unconfirmed(&mut self, start_off: u32, aligned_bytes: u32) -> bool {
        if aligned_bytes == 0 {
            return false;
        }
        let Some(end) = start_off.checked_add(aligned_bytes) else {
            return false;
        };
        if end > self.next_offset {
            return false;
        }
        if self
            .unconfirmed
            .iter()
            .any(|&(s, len)| len != 0 && s == start_off && len == aligned_bytes)
        {
            return true;
        }
        if self.active_count == 0 {
            return false;
        }
        if self
            .unconfirmed
            .iter()
            .any(|&(s, len)| len != 0 && s < end && start_off < s.saturating_add(len))
            || self
                .free_extents
                .iter()
                .any(|&(s, e)| e != 0 && s < end && start_off < e)
        {
            return false;
        }
        for slot in self.unconfirmed.iter_mut() {
            if slot.1 == 0 {
                *slot = (start_off, aligned_bytes);
                self.unconfirmed_count += 1;
                self.active_count -= 1;
                return true;
            }
        }
        false
    }

    fn purge_unconfirmed(&mut self) -> usize {
        let mut purged = 0usize;
        for idx in 0..self.unconfirmed.len() {
            let (start_off, len) = self.unconfirmed[idx];
            if len != 0 {
                let freed = self.free_extent(start_off, len);
                debug_assert!(freed);
                if freed {
                    self.unconfirmed[idx] = (0, 0);
                    self.unconfirmed_count = self.unconfirmed_count.saturating_sub(1);
                    purged += 1;
                }
            }
        }
        self.release_if_empty();
        purged
    }
}

/// RM-side state backing all `nvUvmInterface*` exports.
pub struct UvmInterfaceRegistry {
    gpus: [RegisteredGpu; MAX_UVM_GPUS],
    sessions: [Option<SessionSlot>; MAX_UVM_SESSIONS],
    devices: [Option<DeviceSlot>; MAX_UVM_DEVICES],
    address_spaces: [Option<AddressSpaceSlot>; MAX_UVM_ADDRESS_SPACES],
    pending_engine_vas_destroys: [Option<(u32, u64)>; MAX_PENDING_ENGINE_VAS_DESTROYS],
    p2p_objects: [Option<P2pObjectSlot>; MAX_UVM_P2P_OBJECTS],
    tsgs: [Option<TsgSlot>; MAX_UVM_TSGS],
    channels: [Option<ChannelSlot>; MAX_UVM_CHANNELS],
    failed_channels: [FailedChannelPool; MAX_UVM_GPUS],
    gpfifo_pools: [GpfifoVaPool; MAX_UVM_GPUS],
    paging_channels: [Option<PagingChannelSlot>; MAX_UVM_PAGING_CHANNELS],
    allocs: [Option<MemoryAllocSlot>; MAX_UVM_ALLOCS],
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
    next_bind_epoch: u64,
}

impl Default for UvmInterfaceRegistry {
    fn default() -> Self {
        Self::new(false, false)
    }
}

impl UvmInterfaceRegistry {
    pub const fn new(ats_supported: bool, conf_computing_enabled: bool) -> Self {
        Self {
            gpus: [RegisteredGpu::EMPTY; MAX_UVM_GPUS],
            sessions: [None; MAX_UVM_SESSIONS],
            devices: [None; MAX_UVM_DEVICES],
            address_spaces: [None; MAX_UVM_ADDRESS_SPACES],
            pending_engine_vas_destroys: [None; MAX_PENDING_ENGINE_VAS_DESTROYS],
            p2p_objects: [None; MAX_UVM_P2P_OBJECTS],
            tsgs: [None; MAX_UVM_TSGS],
            channels: [None; MAX_UVM_CHANNELS],
            failed_channels: [FailedChannelPool::EMPTY; MAX_UVM_GPUS],
            gpfifo_pools: [GpfifoVaPool::EMPTY; MAX_UVM_GPUS],
            paging_channels: [None; MAX_UVM_PAGING_CHANNELS],
            allocs: [None; MAX_UVM_ALLOCS],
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
            next_gpu_va: ORDINARY_GPU_VA_BASE,
            next_bind_epoch: 0,
        }
    }

    fn alloc_handle(&mut self) -> u64 {
        let h = self.next_handle;
        self.next_handle = self.next_handle.wrapping_add(1).max(0x1000);
        h
    }

    fn alloc_bind_epoch(&mut self) -> u64 {
        self.next_bind_epoch = self.next_bind_epoch.wrapping_add(1).max(1);
        self.next_bind_epoch
    }

    fn gpu_at(&self, idx: usize) -> Option<&RegisteredGpu> {
        self.gpus.get(idx).filter(|g| g.present)
    }

    fn gpu_at_mut(&mut self, idx: usize) -> Option<&mut RegisteredGpu> {
        self.gpus.get_mut(idx).filter(|g| g.present)
    }

    fn alloc_or_reuse_gpu_slot(&mut self, uuid: &[u8; 16]) -> Result<usize, NvStatus> {
        let epoch = self.alloc_bind_epoch();
        if let Some(idx) = self.find_gpu_index(uuid) {
            let slot = &mut self.gpus[idx];
            slot.removing = false;
            slot.bind_epoch = epoch;
            return Ok(idx);
        }
        let default_pma = self.pma_next_phys;
        for (idx, slot) in self.gpus.iter_mut().enumerate() {
            if !slot.present {
                slot.present = true;
                slot.refcount = 0;
                slot.pma_next_phys = default_pma;
                slot.removing = false;
                slot.bind_epoch = epoch;
                return Ok(idx);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// Registers a probed GPU in the RM table so UVM can discover it by UUID.
    pub fn add_probed_gpu(&mut self, desc: UvmGpuDescriptor) -> Result<usize, NvStatus> {
        self.add_probed_gpu_ref(&desc)
    }

    fn add_probed_gpu_ref(&mut self, desc: &UvmGpuDescriptor) -> Result<usize, NvStatus> {
        let idx = self.alloc_or_reuse_gpu_slot(&desc.uuid)?;
        copy_uvm_desc_no_libc(&mut self.gpus[idx].desc, desc);
        Ok(idx)
    }

    /// Registers a live GV100 GPU probed by the kernel runtime, setting `live_probe = true`,
    /// DMA limit (when `dma_limit_override` is `Some`), and per-GPU PMA base.
    #[allow(clippy::too_many_arguments)]
    pub fn register_live_gv100_gpu(
        &mut self,
        gpu_id: u32,
        uuid: [u8; 16],
        pci_device_id: u32,
        fb_size_bytes: u64,
        pci_dev_cookie: usize,
        bar0_vaddr: usize,
        fault_ring_cpu: usize,
        fault_ring_size: u32,
        dma_limit_override: Option<u64>,
    ) -> Result<usize, NvStatus> {
        let src: &[u8] = match pci_device_id >> 16 {
            0x1db1 => b"Tesla V100-SXM2-16GB",
            0x1db4 => b"Tesla V100-PCIE-16GB",
            0x1db5 => b"Tesla V100-SXM2-32GB",
            0x1db6 => b"Tesla V100-PCIE-32GB",
            0x1db8 => b"Tesla V100-SXM3-32GB",
            _ if fb_size_bytes <= 16 * 1024 * 1024 * 1024 => b"Tesla V100-SXM2-16GB",
            _ => b"Tesla V100-SXM2-32GB",
        };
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
        let idx = self.alloc_or_reuse_gpu_slot(&uuid)?;
        let slot = &mut self.gpus[idx];
        slot.desc.uuid = uuid;
        write_gpu_name_no_libc(&mut slot.desc.name, src);
        slot.desc.family = ArchFamily::Volta;
        slot.desc.gpu_arch = ARCH_VOLTA;
        slot.desc.gpu_implementation = 0x0;
        slot.desc.gpc_count = 6;
        slot.desc.max_gpc_count = 6;
        slot.desc.tpc_count = 40;
        slot.desc.max_tpc_per_gpc_count = 7;
        slot.desc.fb_size_bytes = fb_size;
        slot.desc.reserved_fb_bytes = reserved_fb_bytes;
        slot.desc.ecc_enabled = true;
        slot.desc.nvlink_recovery_enabled = false;
        slot.desc.numa_enabled = false;
        slot.desc.numa_node_id = 0;
        slot.desc.pci_dev_cookie = pci_dev_cookie;
        slot.desc.dma_addressable_start = 0;
        slot.desc.dma_addressable_limit = dma_limit_override.unwrap_or((1u64 << 47) - 1);
        slot.desc.bar0_vaddr = bar0_vaddr;
        slot.desc.fault_ring_cpu = fault_ring_cpu;
        slot.desc.fault_ring_size = fault_ring_size;
        slot.desc.gpu_id = gpu_id;
        slot.desc.live_probe = true;
        let pma_base = (fb_size / 2) & !0x1f_ffff;
        if slot.pma_next_phys < pma_base {
            slot.pma_next_phys = pma_base;
        }
        Ok(idx)
    }

    /// Registers a live Maxwell/Pascal legacy GPU probed by `activate_legacy_runtime`,
    /// preserving the exact chip family/arch/implementation and live probed GPC/TPC geometry
    /// (falling back to 580.178.04 per-chip counts when `probed_topology` is unavailable).
    #[allow(clippy::too_many_arguments)]
    pub fn register_live_legacy_gpu(
        &mut self,
        gpu_id: u32,
        profile: &LegacyChipProfile,
        uuid: [u8; 16],
        fb_size_bytes: u64,
        ecc_enabled: bool,
        pci_dev_cookie: usize,
        bar0_vaddr: usize,
        fault_ring_cpu: usize,
        fault_ring_size: u32,
        dma_limit_override: Option<u64>,
        probed_topology: Option<LegacyGrTopology>,
    ) -> Result<usize, NvStatus> {
        let meta = derive_legacy_chip_meta(profile, fb_size_bytes, probed_topology);
        let idx = self.alloc_or_reuse_gpu_slot(&uuid)?;
        let slot = &mut self.gpus[idx];
        slot.desc.uuid = uuid;
        write_gpu_name_no_libc(&mut slot.desc.name, meta.name);
        slot.desc.family = meta.family;
        slot.desc.gpu_arch = meta.gpu_arch;
        slot.desc.gpu_implementation = meta.gpu_implementation;
        slot.desc.gpc_count = meta.topology.gpc_count;
        slot.desc.max_gpc_count = meta.topology.max_gpc_count;
        slot.desc.tpc_count = meta.topology.tpc_count;
        slot.desc.max_tpc_per_gpc_count = meta.topology.max_tpc_per_gpc_count;
        slot.desc.fb_size_bytes = fb_size_bytes;
        slot.desc.reserved_fb_bytes = meta.reserved_fb_bytes;
        slot.desc.ecc_enabled = ecc_enabled;
        slot.desc.nvlink_recovery_enabled = false;
        slot.desc.numa_enabled = false;
        slot.desc.numa_node_id = 0;
        slot.desc.pci_dev_cookie = pci_dev_cookie;
        slot.desc.dma_addressable_start = 0;
        slot.desc.dma_addressable_limit = dma_limit_override.unwrap_or(meta.default_dma_limit);
        slot.desc.bar0_vaddr = bar0_vaddr;
        slot.desc.fault_ring_cpu = fault_ring_cpu;
        slot.desc.fault_ring_size = fault_ring_size;
        slot.desc.gpu_id = gpu_id;
        slot.desc.live_probe = true;
        let pma_base = (fb_size_bytes / 2) & !0x1f_ffff;
        if slot.pma_next_phys < pma_base {
            slot.pma_next_phys = pma_base;
        }
        Ok(idx)
    }

    /// Marks `uuid` as undergoing PCI removal: blocks UVM client `register_gpu` / `device_create`
    /// for the outgoing binding and clears its BAR0/fault-ring pointers so no outgoing BAR0
    /// mapping can be published into unmap, while preserving `gpu_id` and `live_probe` so
    /// quiescence purge still resolves it. A subsequent kernel PCI rebind via `add_probed_gpu` /
    /// `register_live_gv100_gpu` / `register_live_legacy_gpu` is explicitly permitted: it reuses
    /// the UUID slot, clears `removing`, and advances `bind_epoch` (any prior `gpu_id`'s
    /// `GpfifoVaPool` retains its owning `uuid` + `gpu_id` and is reclaimed once that retired
    /// `gpu_id` confirms quiescence).
    pub fn mark_gpu_removing(&mut self, uuid: &[u8; 16]) {
        if let Some(idx) = self.find_gpu_index(uuid) {
            if let Some(slot) = self.gpu_at_mut(idx) {
                slot.removing = true;
                slot.desc.bar0_vaddr = 0;
                slot.desc.fault_ring_cpu = 0;
                slot.desc.fault_ring_size = 0;
                slot.desc.pci_dev_cookie = 0;
            }
        }
    }

    /// Returns the non-zero monotonic bind epoch for `uuid` if it is NOT removing (and, when
    /// `bar0_vaddr != 0`, its live `desc.bar0_vaddr` matches `bar0_vaddr`); returns `0` otherwise.
    pub fn gpu_bar0_epoch(&self, uuid: &[u8; 16], bar0_vaddr: u64) -> u64 {
        let Some(idx) = self.find_gpu_index(uuid) else {
            return 0;
        };
        let Some(slot) = self.gpu_at(idx) else {
            return 0;
        };
        if slot.removing {
            return 0;
        }
        if bar0_vaddr != 0 && slot.desc.bar0_vaddr as u64 != bar0_vaddr {
            return 0;
        }
        slot.bind_epoch
    }

    fn find_gpu_index(&self, uuid: &[u8; 16]) -> Option<usize> {
        for (idx, slot) in self.gpus.iter().enumerate() {
            if slot.present && &slot.desc.uuid == uuid {
                return Some(idx);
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
        let gpu = self.gpu_at_mut(idx).ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?;
        if gpu.removing {
            return Err(NV_ERR_GPU_UUID_NOT_FOUND);
        }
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
            if let Some(gpu) = self.gpu_at_mut(idx) {
                gpu.refcount = gpu.refcount.saturating_sub(1);
            }
        }
    }

    pub fn gpu_refcount(&self, uuid: &[u8; 16]) -> u32 {
        self.find_gpu_index(uuid)
            .and_then(|i| self.gpu_at(i))
            .map_or(0, |g| g.refcount)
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
        if self.gpu_at(gpu_index).is_none_or(|g| g.removing) {
            return Err(NV_ERR_GPU_UUID_NOT_FOUND);
        }
        let handle = self.alloc_handle();
        for slot in &mut self.devices {
            if slot.is_none() {
                *slot = Some(DeviceSlot {
                    handle,
                    session_handle: session,
                    gpu_index,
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

    fn device_registered_gpu(&self, device: u64) -> Result<&RegisteredGpu, NvStatus> {
        for d in self.devices.iter().flatten() {
            if d.handle == device {
                return self.gpu_at(d.gpu_index).ok_or(NV_ERR_GPU_UUID_NOT_FOUND);
            }
        }
        Err(NV_ERR_INVALID_OBJECT_HANDLE)
    }

    fn device_gpu(&self, device: u64) -> Result<&UvmGpuDescriptor, NvStatus> {
        self.device_registered_gpu(device).map(|g| &g.desc)
    }

    /// `nvUvmInterfaceGetGpuInfo` (`nv_uvm_interface.c:655-672`).
    pub fn get_gpu_info(
        &self,
        uuid: &[u8; 16],
        client_info: UvmGpuClientInfo,
    ) -> Result<UvmGpuInfo, NvStatus> {
        let idx = self.find_gpu_index(uuid).ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?;
        let g = &self.gpu_at(idx).ok_or(NV_ERR_GPU_UUID_NOT_FOUND)?.desc;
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
    pub fn get_ecc_info(&self, device: u64) -> Result<UvmGpuEccInfo, NvStatus> {
        let g = self.device_gpu(device)?;
        if g.bar0_vaddr != 0 && g.ecc_enabled {
            return Ok(UvmGpuEccInfo {
                ecc_mask: 0x0200_3000,
                ecc_offset: 0x100,
                ecc_read_location: g.bar0_vaddr as *mut u8,
                ecc_error_notifier: ptr::addr_of!(ECC_ERROR_ZERO).cast_mut(),
                b_ecc_enabled: 1,
            });
        }
        Ok(UvmGpuEccInfo {
            ecc_mask: 0,
            ecc_offset: 0,
            ecc_read_location: ptr::null_mut(),
            ecc_error_notifier: ptr::null_mut(),
            b_ecc_enabled: u8::from(g.ecc_enabled),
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
        let reg = self.device_registered_gpu(device)?;
        let bind_epoch = reg.bind_epoch;
        let g = reg.desc;
        let (hw_gpu_id, hw_bar0_vaddr) = match self.device_hw_ids(device) {
            Some((gid, bar0)) => (Some(gid), bar0),
            None => (None, 0),
        };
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
                    hw_gpu_id,
                    bind_epoch,
                    hw_bar0_vaddr,
                    va_base,
                    va_size,
                    ats_enabled: enable_ats,
                    page_dir_phys: None,
                    page_dir_entries: 0,
                    page_dir_vidmem: false,
                    page_dir_pasid: 0,
                    hw_pde3: 0,
                    hw_pde3_vidmem: false,
                    hw_pde0: 0,
                    last_vram_pde3: 0,
                    engine_owned_root: 0,
                    user_client: 0,
                    user_va_space: 0,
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
        let mut found = false;
        for slot in self.address_spaces.iter_mut() {
            if slot.is_some_and(|s| s.handle == va_space) {
                *slot = None;
                found = true;
                break;
            }
        }
        if !found {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        // Cascade-destroy TSGs and channels belonging to this VA space. Preserve any
        // `teardown_failed` channels detached (`tsg_handle = 0`) so they stay excluded from
        // future runlists and get purged/retired once GPU quiescence is confirmed.
        for tsg_idx in 0..self.tsgs.len() {
            if let Some(t) = self.tsgs[tsg_idx] {
                if t.va_space_handle == va_space {
                    for ch_idx in 0..self.channels.len() {
                        if let Some(c) = self.channels[ch_idx] {
                            if c.tsg_handle == t.handle {
                                if c.hw_inst_phys == 0 && !c.teardown_failed {
                                    if c.hw_gpfifo_va != 0 && c.hw_gpfifo_bytes != 0 {
                                        let freed = self.free_internal_gpu_va(
                                            c.hw_gpu_id,
                                            c.hw_gpfifo_va,
                                            c.hw_gpfifo_bytes,
                                        );
                                        debug_assert!(freed);
                                    }
                                    self.channels[ch_idx] = None;
                                } else if c.teardown_failed {
                                    if let Some(slot) = self.channels[ch_idx].as_mut() {
                                        slot.tsg_handle = 0;
                                    }
                                }
                            }
                        }
                    }
                    self.detach_failed_channels_for_tsg_idx(tsg_idx);
                    self.tsgs[tsg_idx] = None;
                }
            }
        }
        NvStatus::OK
    }

    /// Validates `set_page_directory` arguments and handle lookup without mutating registry state.
    pub fn validate_set_page_directory(
        &self,
        va_space: u64,
        phys_address: u64,
        num_entries: u32,
    ) -> NvStatus {
        if phys_address == 0 || num_entries == 0 || (phys_address & 0xfff) != 0 {
            return NvStatus::INVALID_ARGUMENT;
        }
        if self
            .address_spaces
            .iter()
            .flatten()
            .any(|slot| slot.handle == va_space)
        {
            NvStatus::OK
        } else {
            NV_ERR_INVALID_OBJECT_HANDLE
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
        let gpu_id = vas_slot.hw_gpu_id.or_else(|| {
            self.devices
                .iter()
                .flatten()
                .find(|d| d.handle == vas_slot.device_handle)
                .and_then(|d| self.gpu_at(d.gpu_index))
                .map(|g| g.desc.gpu_id)
        });
        let handle = self.alloc_handle();
        for idx in 0..self.tsgs.len() {
            if self.tsgs[idx].is_some() {
                continue;
            }
            let hw_tsg_id = (32 + idx) as u16;
            let reserved_by_failed_ch = gpu_id.is_some_and(|gid| {
                self.failed_tsg_reserved(gid, hw_tsg_id)
                    || self.channels.iter().flatten().any(|c| {
                        c.teardown_failed && c.hw_gpu_id == gid && c.hw_tsg_id == hw_tsg_id
                    })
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
        let mut found_idx = None;
        for (idx, slot) in self.tsgs.iter_mut().enumerate() {
            if slot.is_some_and(|t| t.handle == tsg) {
                *slot = None;
                found_idx = Some(idx);
                break;
            }
        }
        let Some(tsg_idx) = found_idx else {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        };
        for ch_idx in 0..self.channels.len() {
            if let Some(c) = self.channels[ch_idx] {
                if c.tsg_handle == tsg {
                    if c.hw_inst_phys == 0 && !c.teardown_failed {
                        if c.hw_gpfifo_va != 0 && c.hw_gpfifo_bytes != 0 {
                            let freed = self.free_internal_gpu_va(
                                c.hw_gpu_id,
                                c.hw_gpfifo_va,
                                c.hw_gpfifo_bytes,
                            );
                            debug_assert!(freed);
                        }
                        self.channels[ch_idx] = None;
                    } else if c.teardown_failed {
                        if let Some(slot) = self.channels[ch_idx].as_mut() {
                            slot.tsg_handle = 0;
                        }
                    }
                }
            }
        }
        self.detach_failed_channels_for_tsg_idx(tsg_idx);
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
        let Some(tsg_slot) = self
            .tsgs
            .iter()
            .flatten()
            .find(|t| t.handle == tsg)
            .copied()
        else {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        };
        let Some(vas_slot) = self
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == tsg_slot.va_space_handle)
            .copied()
        else {
            return Err(NV_ERR_INVALID_OBJECT_HANDLE);
        };
        let gpu = self.device_registered_gpu(vas_slot.device_handle)?;
        if gpu.removing || vas_slot.bind_epoch != gpu.bind_epoch {
            return Err(NV_ERR_GPU_UUID_NOT_FOUND);
        }
        let gpu_id = self.tsg_gpu_id(tsg);
        let handle = self.alloc_handle();
        for idx in 0..self.channels.len() {
            if self.channels[idx].is_some() {
                continue;
            }
            let hw_chid = (64 + idx) as u16;
            if gpu_id.is_some_and(|gid| self.failed_chid_reserved(gid, hw_chid)) {
                continue;
            }
            self.channels[idx] = Some(ChannelSlot {
                handle,
                tsg_handle: tsg,
                num_gp_fifo_entries: params.num_gp_fifo_entries,
                hw_gpu_id: 0,
                has_hw_gpu_uuid: false,
                hw_gpu_uuid: [0; 16],
                hw_runlist: 0,
                hw_tsg_id: 0,
                hw_chid: 0,
                hw_inst_phys: 0,
                hw_userd_phys: 0,
                hw_gpfifo_va: 0,
                hw_gpfifo_bytes: 0,
                hw_gpfifo_pde3: 0,
                hw_gpfifo_pde0: 0,
                teardown_failed: false,
            });
            return Ok(handle);
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
    }

    /// `nvUvmInterfaceChannelDestroy` (`nv_uvm_interface.c:611-617`).
    /// Returns a channel's GPFIFO VA range to the reusable free-extent list ONLY when
    /// `!teardown_failed`; channels whose hardware teardown was not confirmed keep their
    /// GPFIFO VA reserved in `unconfirmed_gpfifo_vas` until GPU quiescence purges it.
    /// Records or frees the range BEFORE releasing the channel slot so no range can be
    /// dropped silently.
    pub fn channel_destroy(&mut self, channel: u64) -> NvStatus {
        for idx in 0..self.channels.len() {
            if let Some(c) = self.channels[idx] {
                if c.handle == channel {
                    if c.hw_gpfifo_va != 0 && c.hw_gpfifo_bytes != 0 {
                        if !c.teardown_failed {
                            let freed = self.free_internal_gpu_va(
                                c.hw_gpu_id,
                                c.hw_gpfifo_va,
                                c.hw_gpfifo_bytes,
                            );
                            debug_assert!(freed);
                        } else if !self.retain_unconfirmed_gpfifo_va(
                            c.hw_gpu_id,
                            c.hw_gpfifo_va,
                            c.hw_gpfifo_bytes,
                        ) {
                            return NV_ERR_INSUFFICIENT_RESOURCES;
                        }
                    }
                    self.channels[idx] = None;
                    return NvStatus::OK;
                }
            }
        }
        let mut found: Option<(usize, usize, u32, u64, u64, bool)> = None;
        'outer: for (p_idx, pool) in self.failed_channels.iter().enumerate() {
            if !pool.in_use || pool.count == 0 {
                continue;
            }
            for (e_idx, &e) in pool.entries.iter().enumerate() {
                if e.in_use() && e.handle == channel {
                    found = Some((
                        p_idx,
                        e_idx,
                        pool.gpu_id,
                        e.hw_gpfifo_va(),
                        u64::from(e.hw_gpfifo_bytes),
                        e.teardown_failed(),
                    ));
                    break 'outer;
                }
            }
        }
        if let Some((p_idx, e_idx, gpu_id, va, bytes, teardown_failed)) = found {
            if va != 0 && bytes != 0 {
                if !teardown_failed {
                    let freed = self.free_internal_gpu_va(gpu_id, va, bytes);
                    debug_assert!(freed);
                } else if !self.retain_unconfirmed_gpfifo_va(gpu_id, va, bytes) {
                    return NV_ERR_INSUFFICIENT_RESOURCES;
                }
            }
            let pool = &mut self.failed_channels[p_idx];
            pool.entries[e_idx].clear();
            pool.count = pool.count.saturating_sub(1);
            pool.release_if_empty();
            return NvStatus::OK;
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
        let gpu_va = self
            .next_gpu_va
            .checked_add(align - 1)
            .ok_or(NV_ERR_INSUFFICIENT_RESOURCES)?
            & !(align - 1);
        let aligned_len = length
            .checked_add(0xfff)
            .ok_or(NV_ERR_INSUFFICIENT_RESOURCES)?
            & !0xfff;
        let next = gpu_va
            .checked_add(aligned_len)
            .ok_or(NV_ERR_INSUFFICIENT_RESOURCES)?;
        if next > ORDINARY_GPU_VA_LIMIT {
            return Err(NV_ERR_INSUFFICIENT_RESOURCES);
        }
        let phys_handle = if alloc_info.h_phys_handle != 0 {
            alloc_info.h_phys_handle
        } else {
            self.alloc_handle() as u32
        };
        for slot in self.allocs.iter_mut() {
            if slot.is_none() {
                *slot = Some(MemoryAllocSlot {
                    va_space_handle: va_space,
                    gpu_va,
                    length,
                    is_vidmem,
                    phys_handle,
                    hw_mapped: false,
                    free_pending: false,
                    hw_mapped_gpu_id: 0,
                    has_hw_mapped_uuid: false,
                    hw_mapped_uuid: [0; 16],
                    hw_mapped_pde3: 0,
                    hw_mapped_pde0: 0,
                    hw_mapped_pages: 0,
                });
                self.next_gpu_va = next;
                alloc_info.h_phys_handle = phys_handle;
                if alloc_info.b_contiguous_phys_alloc != 0 {
                    alloc_info.gpu_phys_offset = gpu_va & 0xffff_ffff;
                }
                return Ok(gpu_va);
            }
        }
        Err(NV_ERR_INSUFFICIENT_RESOURCES)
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

    /// Records live hardware page-table mapping metadata for a sysmem allocation so
    /// `nv_rs_uvm_iface_memory_free` can unmap PTEs and confirm flushes before releasing host pages.
    pub fn set_alloc_hw_mapped(
        &mut self,
        va_space: u64,
        gpu_va: u64,
        gpu_id: u32,
        pde3: u64,
        pde0: u64,
        pages: u64,
    ) {
        let gpu_uuid = self
            .gpu_uuid_by_id(gpu_id)
            .or_else(|| self.vas_gpu_uuid(va_space));
        for slot in self.allocs.iter_mut().flatten() {
            if slot.va_space_handle == va_space && slot.gpu_va == gpu_va {
                slot.hw_mapped = true;
                slot.hw_mapped_gpu_id = gpu_id;
                if let Some(u) = gpu_uuid {
                    slot.has_hw_mapped_uuid = true;
                    slot.hw_mapped_uuid = u;
                } else {
                    slot.has_hw_mapped_uuid = false;
                    slot.hw_mapped_uuid = [0; 16];
                }
                slot.hw_mapped_pde3 = pde3;
                slot.hw_mapped_pde0 = pde0;
                slot.hw_mapped_pages = pages;
                return;
            }
        }
    }

    /// Returns `(gpu_id, pde3, pde0, pages)` if `(va_space, gpu_va)` was hardware-mapped via
    /// `uvm_hw_map_pages`.
    pub fn alloc_hw_mapping(&self, va_space: u64, gpu_va: u64) -> Option<(u32, u64, u64, u64)> {
        self.allocs.iter().flatten().find_map(|a| {
            if a.va_space_handle == va_space && a.gpu_va == gpu_va && a.hw_mapped {
                Some((
                    a.hw_mapped_gpu_id,
                    a.hw_mapped_pde3,
                    a.hw_mapped_pde0,
                    a.hw_mapped_pages,
                ))
            } else {
                None
            }
        })
    }

    /// Marks `(va_space, gpu_va)` as having a pending hardware unmap after `memory_free` could
    /// not confirm PTE unmap/TLB flush on a non-quiesced GPU, keeping the slot for retry or
    /// reclamation on confirmed GPU quiescence via [`Self::purge_quiesced_hw_allocs`].
    pub fn mark_alloc_free_pending(&mut self, va_space: u64, gpu_va: u64) {
        for slot in self.allocs.iter_mut().flatten() {
            if slot.va_space_handle == va_space && slot.gpu_va == gpu_va {
                slot.free_pending = true;
                return;
            }
        }
    }

    /// Purges all `free_pending` hardware-mapped allocation records belonging to `gpu_id` once
    /// GPU quiescence is confirmed, preventing retained unconfirmed frees from exhausting
    /// `MAX_UVM_ALLOCS` while leaving live allocations (`!free_pending`) intact.
    pub fn purge_quiesced_hw_allocs(&mut self, gpu_id: u32) -> usize {
        let mut purged = 0usize;
        for slot in self.allocs.iter_mut() {
            if slot.is_some_and(|a| a.hw_mapped && a.free_pending && a.hw_mapped_gpu_id == gpu_id) {
                *slot = None;
                purged += 1;
            }
        }
        purged
    }

    /// `nvUvmInterfaceMemoryFree` (`nv_uvm_interface.c:497-506`).
    pub fn memory_free(&mut self, va_space: u64, gpu_va: u64) -> NvStatus {
        for slot in self.allocs.iter_mut() {
            if slot.is_some_and(|a| a.va_space_handle == va_space && a.gpu_va == gpu_va) {
                *slot = None;
                return NvStatus::OK;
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
        for gpu in self.gpus.iter_mut().filter(|g| g.present) {
            if gpu.pma_next_phys < base {
                gpu.pma_next_phys = base;
            }
        }
    }

    /// Sets the PMA physical VRAM allocation cursor base for one specific GPU (by UUID),
    /// allowing 16 GiB and 32 GiB GPUs to keep PMA allocations within their own VRAM.
    pub fn set_gpu_pma_base(&mut self, uuid: &[u8; 16], base: u64) {
        if let Some(idx) = self.find_gpu_index(uuid) {
            if let Some(gpu) = self.gpu_at_mut(idx) {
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

    /// Returns the 16-byte GPU UUID for the current hardware binding of `gpu_id`, excluding
    /// unprobed synthetic descriptors (`!live_probe && gpu_id == 0`) so they never shadow a live
    /// GPU ID `0`, preferring an active (non-removing) registration and highest monotonic
    /// `bind_epoch` when a PCI location is reused, while leaving removed entries addressable by
    /// UUID via [`Self::gpu_id_by_uuid`].
    pub fn gpu_uuid_by_id(&self, gpu_id: u32) -> Option<[u8; 16]> {
        self.gpus
            .iter()
            .filter(|g| {
                g.present && (g.desc.live_probe || g.desc.gpu_id != 0) && g.desc.gpu_id == gpu_id
            })
            .max_by_key(|g| (!g.removing, g.bind_epoch))
            .map(|g| g.desc.uuid)
    }

    /// Returns the `gpu_id` for a probed GPU UUID (even after `unregister_gpu`).
    pub fn gpu_id_by_uuid(&self, uuid: &[u8; 16]) -> Option<u32> {
        self.find_gpu_index(uuid)
            .and_then(|i| self.gpu_at(i))
            .filter(|g| g.desc.live_probe || g.desc.gpu_id != 0)
            .map(|g| g.desc.gpu_id)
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
                !a.free_pending && a.va_space_handle == src_va_space && a.gpu_va == src_address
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
            .find(|a| !a.free_pending && a.va_space_handle == va_space && a.gpu_va == gpu_va)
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

    /// Resolves a provisional retained channel handle against RM's channel/context lookup:
    /// - `Found`: keeps the retained handle and returns the resolved hardware metadata.
    /// - `Missing`: preserves legacy missing-lookup behavior (keeps handle, returns `Ok(None)`).
    /// - `ContextCloneError(st)`: releases the provisional handle and propagates `Err(st)`.
    pub fn finish_retain_channel_lookup(
        &mut self,
        retained_channel: u64,
        lookup: RetainedChannelLookup,
    ) -> Result<Option<(u32, u32, u32, u64, u64, u64)>, NvStatus> {
        match lookup {
            RetainedChannelLookup::Found {
                runlist_id,
                group_id,
                chid,
                inst_addr,
                ctx_vram,
                ctx_size,
            } => Ok(Some((
                runlist_id, group_id, chid, inst_addr, ctx_vram, ctx_size,
            ))),
            RetainedChannelLookup::Missing(_) => Ok(None),
            RetainedChannelLookup::ContextCloneError(st) => {
                let _ = self.release_channel(retained_channel);
                Err(st)
            }
        }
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

    /// Returns `(gpu_id, bar0_vaddr)` for a live-probed (or explicitly non-zero-id) device,
    /// returning `None` for unprobed synthetic descriptors (`!live_probe && gpu_id == 0`) while
    /// preserving live GPU ID `0`.
    pub fn device_hw_ids(&self, device: u64) -> Option<(u32, usize)> {
        let g = self.device_gpu(device).ok()?;
        if !g.live_probe && g.gpu_id == 0 {
            return None;
        }
        Some((g.gpu_id, g.bar0_vaddr))
    }

    /// Associates a live page directory `(pde3, pde0)` allocated by `LiveEngine` with a UVM VA space.
    pub fn set_vas_hw_pdb(&mut self, va_space: u64, pde3: u64, pde0: u64) {
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == va_space {
                slot.hw_pde3 = pde3;
                slot.hw_pde3_vidmem = pde3 != 0;
                slot.hw_pde0 = pde0;
                slot.last_vram_pde3 = pde3;
                slot.engine_owned_root = pde3;
                return;
            }
        }
    }

    /// Returns the most recent VRAM `PDE3` root installed on `va_space` (`0` if unset or
    /// detached), preserved across `VRAM -> sysmem` transitions so a later `sysmem -> VRAM`
    /// switch can still copy RM's `PDE3[0]` subtree.
    pub fn vas_last_vram_pde3(&self, va_space: u64) -> u64 {
        self.address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)
            .map_or(0, |s| s.last_vram_pde3)
    }

    /// Returns the engine-owned initial VRAM `PDE3` root created for `va_space` (`0` for
    /// external/non-HW VA spaces), preserved across `UNSET` so a subsequent `SET` to a fresh
    /// VRAM root can still copy the engine's `PDE3[0]` mapping branch.
    pub fn vas_engine_owned_root(&self, va_space: u64) -> u64 {
        self.address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)
            .map_or(0, |s| s.engine_owned_root)
    }

    /// Returns the authoritative 16-byte GPU UUID for a live UVM VA space handle.
    pub fn vas_gpu_uuid(&self, va_space: u64) -> Option<[u8; 16]> {
        let vas = self
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)?;
        self.device_uuid(vas.device_handle)
    }

    /// Returns the authoritative 16-byte GPU UUID for a live UVM TSG handle.
    pub fn tsg_gpu_uuid(&self, tsg: u64) -> Option<[u8; 16]> {
        let t = self.tsgs.iter().flatten().find(|t| t.handle == tsg)?;
        self.vas_gpu_uuid(t.va_space_handle)
    }

    /// Clears `last_vram_pde3` when `unset_page_directory` detaches the VA space.
    pub fn clear_vas_last_vram_pde3(&mut self, va_space: u64) {
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == va_space {
                slot.last_vram_pde3 = 0;
                return;
            }
        }
    }

    /// Returns `true` if any surviving UVM VA space on `gpu_id` still references VRAM `root`,
    /// checking both the local UVM registry and `rm_root(user_client, user_va_space)` for
    /// external VA spaces whose shared RM `space_id` may have committed `root` via an alias.
    pub fn any_vas_uses_root_with<F>(&self, gpu_id: u32, root: u64, mut rm_root: F) -> bool
    where
        F: FnMut(u32, u32) -> u64,
    {
        if root == 0 {
            return false;
        }
        for vas in self.address_spaces.iter().flatten() {
            let Some(gid) = vas.hw_gpu_id else {
                continue;
            };
            if gid != gpu_id {
                continue;
            }
            if (vas.hw_pde3_vidmem && vas.hw_pde3 == root)
                || (vas.page_dir_vidmem && vas.page_dir_phys == Some(root))
                || vas.last_vram_pde3 == root
                || vas.engine_owned_root == root
            {
                return true;
            }
            if vas.user_client != 0
                && vas.user_va_space != 0
                && rm_root(vas.user_client, vas.user_va_space) == root
            {
                return true;
            }
        }
        false
    }

    /// Returns `true` if any surviving UVM VA space on `gpu_id` still references VRAM `root`.
    pub fn any_vas_uses_root(&self, gpu_id: u32, root: u64) -> bool {
        self.any_vas_uses_root_with(gpu_id, root, |_, _| 0)
    }

    /// Returns `true` when `va_space`'s installed hardware root (`hw_pde3`) resides in VRAM.
    pub fn vas_hw_root_is_vidmem(&self, va_space: u64) -> bool {
        self.address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)
            .is_some_and(|s| s.hw_pde3 != 0 && s.hw_pde3_vidmem)
    }

    /// Returns all VRAM roots owned or referenced by `va_space`, always consulting
    /// `rm_root(user_client, user_va_space)` for external handles even when this UVM handle
    /// also has a local `committed_root` (an alias may have replaced the shared RM root).
    pub fn vas_roots_for_cleanup_with<F>(
        &self,
        va_space: u64,
        mut rm_root: F,
    ) -> Option<VasCleanupRoots>
    where
        F: FnMut(u32, u32) -> u64,
    {
        let vas = self
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)?;
        let gpu_id = vas.hw_gpu_id?;
        let committed_root = if vas.page_dir_vidmem {
            vas.page_dir_phys.unwrap_or(0)
        } else {
            0
        };
        let resolved_rm_root = if vas.user_client != 0 && vas.user_va_space != 0 {
            rm_root(vas.user_client, vas.user_va_space)
        } else {
            0
        };
        let hw_root = if vas.hw_pde3_vidmem { vas.hw_pde3 } else { 0 };
        Some(VasCleanupRoots {
            gpu_id,
            hw_root,
            committed_root,
            rm_root: resolved_rm_root,
            last_vram_pde3: vas.last_vram_pde3,
            engine_owned_root: vas.engine_owned_root,
        })
    }

    /// Returns all VRAM roots owned or referenced by `va_space` without RM lookup.
    pub fn vas_roots_for_cleanup(&self, va_space: u64) -> Option<VasCleanupRoots> {
        self.vas_roots_for_cleanup_with(va_space, |_, _| 0)
    }

    /// Collects cleanup roots for all VA spaces owned by `device`, prior to cascade removal,
    /// always consulting `rm_root` for external handles. Each entry retains the GPU binding ID
    /// active when that VA space was created.
    pub fn collect_device_vas_roots_with<F>(
        &self,
        device: u64,
        out: &mut [VasCleanupRoots],
        mut rm_root: F,
    ) -> usize
    where
        F: FnMut(u32, u32) -> u64,
    {
        let mut n = 0usize;
        for vas in self.address_spaces.iter().flatten() {
            if vas.device_handle == device && n < out.len() {
                let Some(gpu_id) = vas.hw_gpu_id else {
                    continue;
                };
                let committed_root = if vas.page_dir_vidmem {
                    vas.page_dir_phys.unwrap_or(0)
                } else {
                    0
                };
                let resolved_rm_root = if vas.user_client != 0 && vas.user_va_space != 0 {
                    rm_root(vas.user_client, vas.user_va_space)
                } else {
                    0
                };
                let hw_root = if vas.hw_pde3_vidmem { vas.hw_pde3 } else { 0 };
                out[n] = VasCleanupRoots {
                    gpu_id,
                    hw_root,
                    committed_root,
                    rm_root: resolved_rm_root,
                    last_vram_pde3: vas.last_vram_pde3,
                    engine_owned_root: vas.engine_owned_root,
                };
                n += 1;
            }
        }
        n
    }

    /// Collects cleanup roots for all VA spaces owned by `device`, prior to cascade removal.
    pub fn collect_device_vas_roots(&self, device: u64, out: &mut [VasCleanupRoots]) -> usize {
        self.collect_device_vas_roots_with(device, out, |_, _| 0)
    }

    /// Collects cleanup roots for all VA spaces across all devices in `session`, prior to
    /// cascade removal, consulting `rm_root` for external handles.
    pub fn collect_session_vas_roots_with<F>(
        &self,
        session: u64,
        out: &mut [VasCleanupRoots],
        mut rm_root: F,
    ) -> usize
    where
        F: FnMut(u32, u32) -> u64,
    {
        let mut n = 0usize;
        for d in self.devices.iter().flatten() {
            if d.session_handle == session && n < out.len() {
                n += self.collect_device_vas_roots_with(d.handle, &mut out[n..], &mut rm_root);
            }
        }
        n
    }

    /// Collects cleanup roots for all VA spaces across all devices in `session`.
    pub fn collect_session_vas_roots(&self, session: u64, out: &mut [VasCleanupRoots]) -> usize {
        self.collect_session_vas_roots_with(session, out, |_, _| 0)
    }

    /// Returns `(gpu_id, bar0_vaddr, hw_pde3, hw_pde0)` for a UVM VA space.
    pub fn vas_hw_info(&self, va_space: u64) -> Option<(u32, usize, u64, u64)> {
        let vas = self
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)?;
        let gpu_id = vas.hw_gpu_id?;
        Some((gpu_id, vas.hw_bar0_vaddr, vas.hw_pde3, vas.hw_pde0))
    }

    /// Returns `(page_dir_phys, page_dir_entries, page_dir_vidmem)` committed via
    /// `set_page_directory` for a UVM VA space.
    pub fn vas_page_dir_info(&self, va_space: u64) -> Option<(Option<u64>, u32, bool)> {
        let vas = self
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == va_space)?;
        Some((vas.page_dir_phys, vas.page_dir_entries, vas.page_dir_vidmem))
    }

    /// Records that an engine-owned root `(gpu_id, root)` must be destroyed once the last
    /// surviving UVM VA space referencing it retires (owner-first teardown of a shared root).
    pub fn record_pending_engine_vas_destroy(&mut self, gpu_id: u32, root: u64) {
        if root == 0 {
            return;
        }
        for slot in self.pending_engine_vas_destroys.iter().flatten() {
            if *slot == (gpu_id, root) {
                return;
            }
        }
        for slot in self.pending_engine_vas_destroys.iter_mut() {
            if slot.is_none() {
                *slot = Some((gpu_id, root));
                return;
            }
        }
    }

    /// Returns `true` without consuming if `(gpu_id, root)` has a pending engine-owned VAS
    /// destroy obligation recorded from an earlier owner-first teardown.
    pub fn has_pending_engine_vas_destroy(&self, gpu_id: u32, root: u64) -> bool {
        root != 0
            && self
                .pending_engine_vas_destroys
                .iter()
                .flatten()
                .any(|&slot| slot == (gpu_id, root))
    }

    /// Collects all roots with pending engine-owned VAS destroy obligations on `gpu_id`
    /// (without consuming them) so callers can retry reclamation on channel retirement or
    /// GPU quiescence.
    pub fn collect_pending_engine_vas_destroys_for_gpu(
        &self,
        gpu_id: u32,
        out: &mut [u64],
    ) -> usize {
        let mut n = 0usize;
        for &(gid, root) in self.pending_engine_vas_destroys.iter().flatten() {
            if gid == gpu_id && root != 0 {
                if n >= out.len() {
                    break;
                }
                out[n] = root;
                n += 1;
            }
        }
        n
    }

    /// Consumes and returns `true` if `(gpu_id, root)` has a pending engine-owned VAS destroy
    /// obligation recorded from an earlier owner-first teardown.
    pub fn take_pending_engine_vas_destroy(&mut self, gpu_id: u32, root: u64) -> bool {
        if root == 0 {
            return false;
        }
        for slot in self.pending_engine_vas_destroys.iter_mut() {
            if *slot == Some((gpu_id, root)) {
                *slot = None;
                return true;
            }
        }
        false
    }

    #[cfg(test)]
    fn gpfifo_pool(&self, gpu_id: u32) -> Option<&GpfifoVaPool> {
        self.gpfifo_pools
            .iter()
            .find(|p| p.in_use && p.gpu_id == gpu_id)
    }

    fn gpfifo_pool_mut(&mut self, gpu_id: u32) -> Option<&mut GpfifoVaPool> {
        self.gpfifo_pools
            .iter_mut()
            .find(|p| p.in_use && p.gpu_id == gpu_id)
    }

    fn gpfifo_pool_or_alloc(&mut self, gpu_id: u32) -> Option<&mut GpfifoVaPool> {
        let uuid = self.gpu_uuid_by_id(gpu_id);
        let idx = self
            .gpfifo_pools
            .iter()
            .position(|p| p.in_use && p.gpu_id == gpu_id)
            .or_else(|| self.gpfifo_pools.iter().position(|p| !p.in_use))
            .or_else(|| self.gpfifo_pools.iter().position(GpfifoVaPool::is_empty))?;
        let pool = &mut self.gpfifo_pools[idx];
        if !pool.in_use || pool.gpu_id != gpu_id {
            pool.in_use = true;
            pool.gpu_id = gpu_id;
            pool.next_offset = 0;
            pool.active_count = 0;
            pool.unconfirmed_count = 0;
            pool.free_count = 0;
            if let Some(u) = uuid {
                pool.uuid = u;
                pool.has_uuid = true;
            } else {
                pool.uuid = [0; 16];
                pool.has_uuid = false;
            }
        } else if !pool.has_uuid {
            if let Some(u) = uuid {
                pool.uuid = u;
                pool.has_uuid = true;
            }
        }
        Some(pool)
    }

    /// Collects every `gpu_id` currently holding an in-use `GpfifoVaPool` tagged with `uuid`
    /// (including retired `gpu_id`s whose UUID slot was later rebound to a newer `gpu_id`).
    pub fn gpfifo_pool_gpu_ids_for_uuid(
        &self,
        uuid: &[u8; 16],
        out: &mut [u32; MAX_UVM_GPUS],
    ) -> usize {
        let mut n = 0usize;
        for pool in self.gpfifo_pools.iter() {
            if pool.in_use && pool.has_uuid && &pool.uuid == uuid {
                out[n] = pool.gpu_id;
                n += 1;
            }
        }
        n
    }

    /// Collects every distinct `gpu_id` tagged with `uuid` that still owns an in-use
    /// `GpfifoVaPool`, a `teardown_failed` channel, or a `free_pending` hardware allocation
    /// (including retired `gpu_id`s after a same-UUID rebind). Returns `(count, overflow)`.
    #[inline(never)]
    pub fn pending_gpu_ids_for_uuid(
        &self,
        uuid: &[u8; 16],
        out: &mut [u32; MAX_UVM_GPUS],
    ) -> (usize, bool) {
        let mut n = self.gpfifo_pool_gpu_ids_for_uuid(uuid, out);
        let mut overflow = false;
        let mut push_unique = |gid: u32| {
            if out[..n].contains(&gid) {
                return;
            }
            if n < out.len() {
                out[n] = gid;
                n += 1;
            } else {
                overflow = true;
            }
        };
        for c in self.channels.iter().flatten() {
            let matches_uuid = if c.has_hw_gpu_uuid {
                &c.hw_gpu_uuid == uuid
            } else {
                self.tsg_gpu_uuid(c.tsg_handle) == Some(*uuid)
            };
            if c.teardown_failed && matches_uuid {
                push_unique(c.hw_gpu_id);
            }
        }
        for pool in self.failed_channels.iter() {
            if !pool.in_use || pool.count == 0 {
                continue;
            }
            for e in pool.entries.iter() {
                if !e.in_use() || !e.teardown_failed() {
                    continue;
                }
                let matches_uuid = if pool.has_uuid {
                    &pool.uuid == uuid
                } else if e.tsg_slot_plus1 != 0 {
                    self.tsgs
                        .get(usize::from(e.tsg_slot_plus1 - 1))
                        .and_then(|s| *s)
                        .and_then(|t| self.vas_gpu_uuid(t.va_space_handle))
                        == Some(*uuid)
                } else {
                    false
                };
                if matches_uuid {
                    push_unique(pool.gpu_id);
                    break;
                }
            }
        }
        for a in self.allocs.iter().flatten() {
            let matches_uuid = if a.has_hw_mapped_uuid {
                &a.hw_mapped_uuid == uuid
            } else {
                self.vas_gpu_uuid(a.va_space_handle) == Some(*uuid)
            };
            if a.hw_mapped && a.free_pending && matches_uuid {
                push_unique(a.hw_mapped_gpu_id);
            }
        }
        (n, overflow)
    }

    /// Purges retired bindings and the current binding for `uuid` via `purge_gpu`, returning
    /// `true` ONLY when BOTH the current `gpu_id` AND every retired `gpu_id` (carrying an
    /// in-use GPFIFO pool, `teardown_failed` channel, or `free_pending` hardware allocation for
    /// `uuid`) confirm quiescence. Still invokes `purge_gpu` for every retired `gpu_id` and for
    /// the current `gpu_id` so already-quiesced IDs are reclaimed immediately.
    #[inline(never)]
    pub fn purge_uuid_quiesced_bindings<F: FnMut(&mut Self, u32) -> bool>(
        &mut self,
        uuid: &[u8; 16],
        mut purge_gpu: F,
    ) -> bool {
        let current_gid = self.gpu_id_by_uuid(uuid);
        let mut ids = [0u32; MAX_UVM_GPUS];
        let (n_ids, overflow) = self.pending_gpu_ids_for_uuid(uuid, &mut ids);
        let mut retired_gpus_quiesced = !overflow;
        for &old_gid in &ids[..n_ids] {
            if Some(old_gid) != current_gid && !purge_gpu(self, old_gid) {
                retired_gpus_quiesced = false;
            }
        }
        let Some(gid) = current_gid else {
            return false;
        };
        purge_gpu(self, gid) && retired_gpus_quiesced
    }

    /// Purges unconfirmed GPFIFO VA reservations (and releases emptied pool slots) for every
    /// `GpfifoVaPool` tagged with `uuid` whose owning `gpu_id` satisfies `is_quiesced(gpu_id)`.
    #[inline(never)]
    pub fn purge_retired_gpfifo_pools_for_uuid<F: FnMut(u32) -> bool>(
        &mut self,
        uuid: &[u8; 16],
        mut is_quiesced: F,
    ) -> usize {
        let mut total = 0usize;
        for pool in self.gpfifo_pools.iter_mut() {
            if pool.in_use && pool.has_uuid && &pool.uuid == uuid && is_quiesced(pool.gpu_id) {
                total += pool.purge_unconfirmed();
            }
        }
        total
    }

    fn gpfifo_range_to_offset(va: u64, bytes: u64) -> Option<(u32, u32)> {
        if va < GPFIFO_VA_BASE || bytes == 0 || (va & 0xfff) != 0 {
            return None;
        }
        let aligned_bytes = bytes.checked_add(0xfff)? & !0xfff;
        if aligned_bytes == 0 || aligned_bytes > u64::from(GPFIFO_WINDOW_BYTES) {
            return None;
        }
        let end = va.checked_add(aligned_bytes)?;
        if end > GPFIFO_VA_LIMIT {
            return None;
        }
        let off = (va - GPFIFO_VA_BASE) as u32;
        Some((off, aligned_bytes as u32))
    }

    /// Allocates an aligned internal GPU VA inside `[0x1_0200_0000, 0x1_2000_0000)` for GPFIFO
    /// on `gpu_id`, reusing coalesced extents freed after confirmed channel retirement before
    /// advancing `gpu_id`'s dedicated cursor (isolated per GPU so unconfirmed reservations on
    /// GPU A can never block GPFIFO VA allocation or channel creation on GPU B).
    ///
    /// Up-front per-GPU capacity invariants enforced before every allocation:
    /// 1. `active_count + unconfirmed_count < MAX_UNCONFIRMED_GPFIFO_VAS`, so every live
    ///    allocation on `gpu_id` always has a pre-accounted slot in `unconfirmed` if teardown
    ///    is unconfirmed (`retain_unconfirmed_gpfifo_va` cannot fail silently).
    /// 2. `free_count + active_count + unconfirmed_count + delta <= MAX_GPFIFO_FREE_EXTENTS`,
    ///    so every active and unconfirmed allocation on `gpu_id` is guaranteed to fit in
    ///    `free_extents` even if all of them retire without coalescing (`free_internal_gpu_va`
    ///    and quiescence purges cannot drop a range).
    #[inline(never)]
    pub fn alloc_internal_gpu_va(&mut self, gpu_id: u32, bytes: u64, align: u64) -> Option<u64> {
        if bytes == 0 || bytes > u64::from(GPFIFO_WINDOW_BYTES) {
            return None;
        }
        let align = align.max(0x1000);
        if !align.is_power_of_two() || align > u64::from(GPFIFO_WINDOW_BYTES) {
            return None;
        }
        let aligned_bytes = bytes.checked_add(0xfff)? & !0xfff;
        if aligned_bytes == 0 || aligned_bytes > u64::from(GPFIFO_WINDOW_BYTES) {
            return None;
        }
        let pool = self.gpfifo_pool_or_alloc(gpu_id)?;
        let va = pool.alloc(aligned_bytes as u32, align as u32);
        if va.is_none() {
            pool.release_if_empty();
        }
        va
    }

    /// Returns a retired active GPFIFO VA range `[va, va + align_up(bytes, 4K))` on `gpu_id`
    /// to `gpu_id`'s coalescing free-extent list (retracting `next_offset` when adjacent to the
    /// top of the window). Callers MUST only invoke this after the mapping is confirmed
    /// unmapped/rolled-back or GPU quiescence is confirmed.
    #[inline(never)]
    pub fn free_internal_gpu_va(&mut self, gpu_id: u32, va: u64, bytes: u64) -> bool {
        let Some((off, aligned_bytes)) = Self::gpfifo_range_to_offset(va, bytes) else {
            return false;
        };
        let Some(pool) = self.gpfifo_pool_mut(gpu_id) else {
            return false;
        };
        pool.free_active(off, aligned_bytes)
    }

    /// Records a GPFIFO VA extent whose unmap/rollback could not be confirmed on `gpu_id`,
    /// keeping it reserved in `gpu_id`'s isolated ledger until GPU quiescence confirms
    /// retirement via [`Self::purge_unconfirmed_gpfifo_vas`].
    ///
    /// Returns `true` whenever the range is recorded (guaranteed for every allocation returned by
    /// [`Self::alloc_internal_gpu_va`] because `active_count + unconfirmed_count <=
    /// MAX_UNCONFIRMED_GPFIFO_VAS` per GPU).
    #[inline(never)]
    pub fn retain_unconfirmed_gpfifo_va(&mut self, gpu_id: u32, va: u64, bytes: u64) -> bool {
        let Some((off, aligned_bytes)) = Self::gpfifo_range_to_offset(va, bytes) else {
            return false;
        };
        let Some(pool) = self.gpfifo_pool_mut(gpu_id) else {
            return false;
        };
        pool.retain_unconfirmed(off, aligned_bytes)
    }

    /// Releases every unconfirmed GPFIFO VA extent owned by `gpu_id` back into `gpu_id`'s
    /// reusable free-extent list once GPU quiescence is confirmed.
    #[inline(never)]
    pub fn purge_unconfirmed_gpfifo_vas(&mut self, gpu_id: u32) -> usize {
        let Some(pool) = self.gpfifo_pool_mut(gpu_id) else {
            return 0;
        };
        pool.purge_unconfirmed()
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
        let Some(gpu) = self.gpu_at(dev.gpu_index) else {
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
        let tsg_handle = self
            .channels
            .iter()
            .flatten()
            .find(|c| c.handle == channel)
            .map(|c| c.tsg_handle)?;
        let gpu_uuid = self
            .gpu_uuid_by_id(gpu_id)
            .or_else(|| self.tsg_gpu_uuid(tsg_handle));
        for (idx, slot) in self.channels.iter_mut().enumerate() {
            if let Some(c) = slot.as_mut() {
                if c.handle == channel {
                    let hw_chid = (64 + idx) as u16;
                    c.hw_gpu_id = gpu_id;
                    if let Some(u) = gpu_uuid {
                        c.has_hw_gpu_uuid = true;
                        c.hw_gpu_uuid = u;
                    } else {
                        c.has_hw_gpu_uuid = false;
                        c.hw_gpu_uuid = [0; 16];
                    }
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

    fn tsg_gpu_id(&self, tsg: u64) -> Option<u32> {
        let t = self.tsgs.iter().flatten().find(|t| t.handle == tsg)?;
        let vas = self
            .address_spaces
            .iter()
            .flatten()
            .find(|s| s.handle == t.va_space_handle)?;
        vas.hw_gpu_id.or_else(|| {
            self.devices
                .iter()
                .flatten()
                .find(|d| d.handle == vas.device_handle)
                .and_then(|d| self.gpu_at(d.gpu_index))
                .map(|g| g.desc.gpu_id)
        })
    }

    fn failed_tsg_reserved(&self, gpu_id: u32, hw_tsg_id: u16) -> bool {
        for pool in self.failed_channels.iter() {
            if pool.in_use && pool.gpu_id == gpu_id && pool.count > 0 {
                if pool
                    .entries
                    .iter()
                    .any(|e| e.in_use() && e.teardown_failed() && e.hw_tsg_id == hw_tsg_id)
                {
                    return true;
                }
            }
        }
        false
    }

    fn failed_chid_reserved(&self, gpu_id: u32, hw_chid: u16) -> bool {
        if hw_chid < 64 {
            return false;
        }
        let slot_idx = usize::from(hw_chid - 64);
        if slot_idx >= MAX_UVM_CHANNELS {
            return false;
        }
        for pool in self.failed_channels.iter() {
            if pool.in_use && pool.gpu_id == gpu_id && pool.count > 0 {
                let e = pool.entries[slot_idx];
                if e.in_use() && e.teardown_failed() {
                    return true;
                }
            }
        }
        false
    }

    fn detach_failed_channels_for_tsg_idx(&mut self, tsg_idx: usize) {
        let marker = (tsg_idx + 1) as u8;
        for pool in self.failed_channels.iter_mut() {
            if !pool.in_use || pool.count == 0 {
                continue;
            }
            for e in pool.entries.iter_mut() {
                if e.in_use() && e.tsg_slot_plus1 == marker {
                    e.tsg_slot_plus1 = 0;
                }
            }
        }
    }

    fn failed_channel_pool_or_alloc(
        &mut self,
        gpu_id: u32,
        uuid: Option<[u8; 16]>,
    ) -> Option<usize> {
        let idx = self
            .failed_channels
            .iter()
            .position(|p| p.in_use && p.gpu_id == gpu_id)
            .or_else(|| self.failed_channels.iter().position(|p| !p.in_use))
            .or_else(|| self.failed_channels.iter().position(|p| p.count == 0))?;
        let pool = &mut self.failed_channels[idx];
        if !pool.in_use || pool.gpu_id != gpu_id {
            pool.in_use = true;
            pool.gpu_id = gpu_id;
            pool.count = 0;
            if let Some(u) = uuid {
                pool.has_uuid = true;
                pool.uuid = u;
            } else {
                pool.has_uuid = false;
                pool.uuid = [0; 16];
            }
        } else if !pool.has_uuid {
            if let Some(u) = uuid {
                pool.has_uuid = true;
                pool.uuid = u;
            }
        }
        Some(idx)
    }

    /// Returns the deterministic `hw_chid` (`64 + slot_idx`) for a channel handle.
    pub fn channel_hw_chid(&self, channel: u64) -> Option<u16> {
        if let Some(chid) = self
            .channels
            .iter()
            .enumerate()
            .find_map(|(i, s)| s.filter(|c| c.handle == channel).map(|_| (64 + i) as u16))
        {
            return Some(chid);
        }
        for pool in self.failed_channels.iter() {
            if !pool.in_use || pool.count == 0 {
                continue;
            }
            if let Some((i, _)) = pool
                .entries
                .iter()
                .enumerate()
                .find(|(_, e)| e.in_use() && e.handle == channel)
            {
                return Some((64 + i) as u16);
            }
        }
        None
    }

    /// Returns `(hw_gpu_id, hw_runlist, hw_tsg_id, hw_chid)` for a channel handle if hardware-bound.
    pub fn channel_hw_info(&self, channel: u64) -> Option<(u32, u32, u16, u16)> {
        if let Some(info) = self.channels.iter().flatten().find_map(|c| {
            if c.handle == channel && c.hw_inst_phys != 0 {
                Some((c.hw_gpu_id, c.hw_runlist, c.hw_tsg_id, c.hw_chid))
            } else {
                None
            }
        }) {
            return Some(info);
        }
        for pool in self.failed_channels.iter() {
            if !pool.in_use || pool.count == 0 {
                continue;
            }
            if let Some((i, e)) = pool
                .entries
                .iter()
                .enumerate()
                .find(|(_, e)| e.in_use() && e.handle == channel && e.hw_inst_pfn != 0)
            {
                return Some((pool.gpu_id, e.hw_runlist(), e.hw_tsg_id, (64 + i) as u16));
            }
        }
        None
    }

    /// Returns `(hw_gpu_id, hw_inst_phys)` for a hardware-bound UVM CE channel handle.
    pub fn channel_hw_inst_phys(&self, channel: u64) -> Option<(u32, u64)> {
        if let Some(info) = self.channels.iter().flatten().find_map(|c| {
            if c.handle == channel && c.hw_inst_phys != 0 {
                Some((c.hw_gpu_id, c.hw_inst_phys))
            } else {
                None
            }
        }) {
            return Some(info);
        }
        for pool in self.failed_channels.iter() {
            if !pool.in_use || pool.count == 0 {
                continue;
            }
            if let Some(e) = pool
                .entries
                .iter()
                .find(|e| e.in_use() && e.handle == channel && e.hw_inst_pfn != 0)
            {
                return Some((pool.gpu_id, e.hw_inst_phys()));
            }
        }
        None
    }

    /// Records the hardware GPFIFO VA range and mapping page-table roots for `channel` so
    /// confirmed teardown or quiescence purge can unmap and return the VA range for reuse.
    pub fn channel_set_hw_gpfifo(
        &mut self,
        channel: u64,
        gpfifo_va: u64,
        gpfifo_bytes: u64,
        pde3: u64,
        pde0: u64,
    ) {
        for slot in self.channels.iter_mut().flatten() {
            if slot.handle == channel {
                slot.hw_gpfifo_va = gpfifo_va;
                slot.hw_gpfifo_bytes = gpfifo_bytes;
                slot.hw_gpfifo_pde3 = pde3;
                slot.hw_gpfifo_pde0 = pde0;
                return;
            }
        }
    }

    /// Returns `(hw_gpu_id, hw_gpfifo_va, hw_gpfifo_bytes, hw_gpfifo_pde3, hw_gpfifo_pde0)`
    /// for a channel whose GPFIFO VA was mapped in hardware.
    pub fn channel_hw_gpfifo(&self, channel: u64) -> Option<(u32, u64, u64, u64, u64)> {
        if let Some(info) = self.channels.iter().flatten().find_map(|c| {
            if c.handle == channel && c.hw_gpfifo_va != 0 && c.hw_gpfifo_bytes != 0 {
                Some((
                    c.hw_gpu_id,
                    c.hw_gpfifo_va,
                    c.hw_gpfifo_bytes,
                    c.hw_gpfifo_pde3,
                    c.hw_gpfifo_pde0,
                ))
            } else {
                None
            }
        }) {
            return Some(info);
        }
        for pool in self.failed_channels.iter() {
            if !pool.in_use || pool.count == 0 {
                continue;
            }
            if let Some(e) = pool
                .entries
                .iter()
                .find(|e| e.in_use() && e.handle == channel && e.hw_gpfifo_bytes != 0)
            {
                return Some((
                    pool.gpu_id,
                    e.hw_gpfifo_va(),
                    u64::from(e.hw_gpfifo_bytes),
                    e.hw_gpfifo_pde3(),
                    e.hw_gpfifo_pde0(),
                ));
            }
        }
        None
    }

    /// Returns the active VRAM `PDE3` root of `channel`'s parent VA space (`0` if detached or
    /// non-VRAM), so GPFIFO teardown flushes TLB on both the bind-time and migrated roots.
    pub fn channel_vas_cur_vram_pde3(&self, channel: u64) -> u64 {
        let vas_handle = self
            .channels
            .iter()
            .flatten()
            .find(|c| c.handle == channel)
            .and_then(|c| {
                self.tsgs
                    .iter()
                    .flatten()
                    .find(|t| t.handle == c.tsg_handle)
                    .map(|t| t.va_space_handle)
            })
            .or_else(|| {
                for pool in self.failed_channels.iter() {
                    if !pool.in_use || pool.count == 0 {
                        continue;
                    }
                    if let Some(e) = pool
                        .entries
                        .iter()
                        .find(|e| e.in_use() && e.handle == channel)
                    {
                        if e.tsg_slot_plus1 != 0 {
                            return self
                                .tsgs
                                .get(usize::from(e.tsg_slot_plus1 - 1))
                                .and_then(|s| *s)
                                .map(|t| t.va_space_handle);
                        }
                        return None;
                    }
                }
                None
            });
        let Some(vas_handle) = vas_handle else {
            return 0;
        };
        if self.vas_hw_root_is_vidmem(vas_handle) {
            self.vas_hw_info(vas_handle)
                .map_or(0, |(_, _, pde3, _)| pde3)
        } else {
            0
        }
    }

    /// Marks `channel` as having failed hardware teardown, migrating it into the owning GPU's
    /// per-GPU quarantine pool (`failed_channels`) so its uncertain `hw_chid`/`hw_tsg_id` and
    /// backing remain reserved on that GPU without exhausting channel admission on other GPUs.
    #[inline(never)]
    pub fn channel_mark_teardown_failed(&mut self, channel: u64) {
        for pool in self.failed_channels.iter_mut() {
            if !pool.in_use || pool.count == 0 {
                continue;
            }
            for e in pool.entries.iter_mut() {
                if e.in_use() && e.handle == channel {
                    e.meta |= FailedChannelEntry::FLAG_TEARDOWN_FAILED;
                    return;
                }
            }
        }
        let mut live_idx = None;
        for (idx, slot) in self.channels.iter().enumerate() {
            if slot.is_some_and(|c| c.handle == channel) {
                live_idx = Some(idx);
                break;
            }
        }
        let Some(idx) = live_idx else {
            return;
        };
        let Some(c) = self.channels[idx] else {
            return;
        };
        let gpu_id = if c.hw_inst_phys != 0 || c.hw_gpfifo_va != 0 || c.hw_chid != 0 {
            c.hw_gpu_id
        } else {
            self.tsg_gpu_id(c.tsg_handle).unwrap_or(c.hw_gpu_id)
        };
        let uuid = if c.has_hw_gpu_uuid {
            Some(c.hw_gpu_uuid)
        } else {
            self.gpu_uuid_by_id(gpu_id)
                .or_else(|| self.tsg_gpu_uuid(c.tsg_handle))
        };
        let hw_chid = if c.hw_chid != 0 {
            c.hw_chid
        } else {
            (64 + idx) as u16
        };
        let inst_fits =
            (c.hw_inst_phys & 0xfff) == 0 && (c.hw_inst_phys >> 12) <= u64::from(u32::MAX);
        let gpfifo_fits = (c.hw_gpfifo_va == 0 && c.hw_gpfifo_bytes == 0)
            || (c.hw_gpfifo_va >= GPFIFO_VA_BASE
                && c.hw_gpfifo_va < GPFIFO_VA_LIMIT
                && c.hw_gpfifo_bytes <= u64::from(GPFIFO_WINDOW_BYTES)
                && (c.hw_gpfifo_pde3 & 0xfff) == 0
                && (c.hw_gpfifo_pde3 >> 12) <= u64::from(u32::MAX)
                && (c.hw_gpfifo_pde0 & 0xfff) == 0
                && (c.hw_gpfifo_pde0 >> 12) <= u64::from(u32::MAX));
        let slot_idx = hw_chid.checked_sub(64).map(usize::from);
        let runlist_fits = c.hw_runlist <= u32::from(FailedChannelEntry::RUNLIST_MASK);
        if inst_fits && gpfifo_fits && runlist_fits {
            if let Some(e_idx) = slot_idx.filter(|&i| i < MAX_UVM_CHANNELS) {
                let tsg_slot_plus1 = if c.tsg_handle == 0 {
                    0u8
                } else {
                    self.tsgs
                        .iter()
                        .position(|s| s.is_some_and(|t| t.handle == c.tsg_handle))
                        .map_or(0u8, |i| (i + 1) as u8)
                };
                if let Some(p_idx) = self.failed_channel_pool_or_alloc(gpu_id, uuid) {
                    let pool = &mut self.failed_channels[p_idx];
                    if !pool.entries[e_idx].in_use() {
                        let e = &mut pool.entries[e_idx];
                        e.handle = c.handle;
                        e.hw_inst_pfn = (c.hw_inst_phys >> 12) as u32;
                        if c.hw_gpfifo_bytes != 0 {
                            e.hw_gpfifo_off = (c.hw_gpfifo_va - GPFIFO_VA_BASE) as u32;
                            e.hw_gpfifo_bytes = c.hw_gpfifo_bytes as u32;
                            e.hw_gpfifo_pde3_pfn = (c.hw_gpfifo_pde3 >> 12) as u32;
                            e.hw_gpfifo_pde0_pfn = (c.hw_gpfifo_pde0 >> 12) as u32;
                        } else {
                            e.hw_gpfifo_off = 0;
                            e.hw_gpfifo_bytes = 0;
                            e.hw_gpfifo_pde3_pfn = 0;
                            e.hw_gpfifo_pde0_pfn = 0;
                        }
                        e.hw_tsg_id = c.hw_tsg_id;
                        e.tsg_slot_plus1 = tsg_slot_plus1;
                        e.meta = FailedChannelEntry::FLAG_IN_USE
                            | FailedChannelEntry::FLAG_TEARDOWN_FAILED
                            | (c.hw_runlist as u8 & FailedChannelEntry::RUNLIST_MASK);
                        pool.count += 1;
                        self.channels[idx] = None;
                        return;
                    }
                }
            }
        }
        if let Some(slot) = self.channels[idx].as_mut() {
            slot.teardown_failed = true;
        }
    }

    /// Clears `teardown_failed` on `channel` once a retry confirms full hardware unbind and
    /// GPFIFO unmap, allowing [`Self::channel_destroy`] to return its GPFIFO VA for reuse.
    pub fn channel_clear_teardown_failed(&mut self, channel: u64) {
        for slot in self.channels.iter_mut() {
            if let Some(c) = slot.as_mut() {
                if c.handle == channel {
                    c.teardown_failed = false;
                    return;
                }
            }
        }
        for pool in self.failed_channels.iter_mut() {
            if !pool.in_use || pool.count == 0 {
                continue;
            }
            for e in pool.entries.iter_mut() {
                if e.in_use() && e.handle == channel {
                    e.meta &= !FailedChannelEntry::FLAG_TEARDOWN_FAILED;
                    return;
                }
            }
        }
    }

    /// Purges every `teardown_failed` channel belonging to `gpu_id` after GPU quiescence is
    /// confirmed, returning the number of `hw_inst_phys` entries written to `inst_out` and
    /// releasing each purged channel's GPFIFO VA range back into the reusable pool.
    #[inline(never)]
    pub fn purge_teardown_failed_channels(&mut self, gpu_id: u32, inst_out: &mut [u64]) -> usize {
        let mut n = 0usize;
        for idx in 0..self.channels.len() {
            if let Some(c) = self.channels[idx] {
                if c.teardown_failed && c.hw_gpu_id == gpu_id {
                    if c.hw_inst_phys != 0 {
                        if n >= inst_out.len() {
                            return n;
                        }
                        inst_out[n] = c.hw_inst_phys;
                        n += 1;
                    }
                    if c.hw_gpfifo_va != 0 && c.hw_gpfifo_bytes != 0 {
                        let freed = self.free_internal_gpu_va(
                            c.hw_gpu_id,
                            c.hw_gpfifo_va,
                            c.hw_gpfifo_bytes,
                        );
                        debug_assert!(freed);
                    }
                    self.channels[idx] = None;
                }
            }
        }
        for p_idx in 0..self.failed_channels.len() {
            if !self.failed_channels[p_idx].in_use
                || self.failed_channels[p_idx].gpu_id != gpu_id
                || self.failed_channels[p_idx].count == 0
            {
                continue;
            }
            for e_idx in 0..MAX_UVM_CHANNELS {
                let e = self.failed_channels[p_idx].entries[e_idx];
                if !e.in_use() || !e.teardown_failed() {
                    continue;
                }
                let inst_phys = e.hw_inst_phys();
                let gpfifo_va = e.hw_gpfifo_va();
                let gpfifo_bytes = u64::from(e.hw_gpfifo_bytes);
                if inst_phys != 0 {
                    if n >= inst_out.len() {
                        return n;
                    }
                    inst_out[n] = inst_phys;
                    n += 1;
                }
                if gpfifo_va != 0 && gpfifo_bytes != 0 {
                    let freed = self.free_internal_gpu_va(gpu_id, gpfifo_va, gpfifo_bytes);
                    debug_assert!(freed);
                }
                let pool = &mut self.failed_channels[p_idx];
                pool.entries[e_idx].clear();
                pool.count = pool.count.saturating_sub(1);
                pool.release_if_empty();
            }
        }
        n
    }

    /// Returns `true` if `channel` is still tracked in the registry (either live or
    /// `teardown_failed`), so the C bridge must quarantine rather than free its backing.
    pub fn channel_exists(&self, channel: u64) -> bool {
        if channel == 0 {
            return false;
        }
        if self.channels.iter().flatten().any(|c| c.handle == channel) {
            return true;
        }
        self.failed_channels.iter().any(|pool| {
            pool.in_use
                && pool.count > 0
                && pool
                    .entries
                    .iter()
                    .any(|e| e.in_use() && e.handle == channel)
        })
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

    /// Returns `true` if `gpu_id` still retains any channel whose hardware teardown failed.
    pub fn has_teardown_failed_channel_on_gpu(&self, gpu_id: u32) -> bool {
        if self
            .channels
            .iter()
            .flatten()
            .any(|c| c.teardown_failed && c.hw_gpu_id == gpu_id)
        {
            return true;
        }
        self.failed_channels.iter().any(|pool| {
            pool.in_use
                && pool.gpu_id == gpu_id
                && pool.count > 0
                && pool
                    .entries
                    .iter()
                    .any(|e| e.in_use() && e.teardown_failed())
        })
    }

    /// Returns the next channel handle belonging to `tsg` (for FFI hardware unbind before destroy),
    /// skipping channels already marked `teardown_failed` so parent teardown finishes cleanly.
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
        self.collect_runlist_channels_excluding(gpu_id, runlist, 0, out)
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
        let mut n = 0usize;
        for c in self.channels.iter().flatten() {
            if c.handle != exclude_channel
                && !c.teardown_failed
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

    /// Collects all hardware instance-block VRAM physical addresses belonging to `va_space`.
    /// Returns `(count, complete)` where `complete == false` signals that `out` was too small
    /// to capture every bound channel (caller must abort rather than performing a partial switch).
    pub fn collect_vas_channel_insts(&self, va_space: u64, out: &mut [u64]) -> (usize, bool) {
        let mut n = 0usize;
        let mut complete = true;
        for c in self.channels.iter().flatten() {
            if c.hw_inst_phys == 0 || c.teardown_failed {
                continue;
            }
            let in_vas = self
                .tsgs
                .iter()
                .flatten()
                .any(|t| t.handle == c.tsg_handle && t.va_space_handle == va_space);
            if in_vas {
                if n < out.len() {
                    out[n] = c.hw_inst_phys;
                    n += 1;
                } else {
                    complete = false;
                }
            }
        }
        (n, complete)
    }

    /// Updates `hw_pde3` and its aperture on a VA space after `nvUvmInterfaceSetPageDirectory`.
    /// Preserves `last_vram_pde3` across `VRAM -> sysmem` transitions so a subsequent
    /// `sysmem -> VRAM` switch still copies RM's `PDE3[0]` subtree.
    pub fn set_vas_hw_pde3_with_aperture(&mut self, va_space: u64, new_pde3: u64, vidmem: bool) {
        for slot in self.address_spaces.iter_mut().flatten() {
            if slot.handle == va_space {
                slot.hw_pde3 = new_pde3;
                slot.hw_pde3_vidmem = new_pde3 != 0 && vidmem;
                if new_pde3 != 0 && vidmem {
                    slot.last_vram_pde3 = new_pde3;
                }
                return;
            }
        }
    }

    /// Updates only `hw_pde3` on a VA space after `nvUvmInterfaceSetPageDirectory`.
    pub fn set_vas_hw_pde3(&mut self, va_space: u64, new_pde3: u64) {
        self.set_vas_hw_pde3_with_aperture(va_space, new_pde3, new_pde3 != 0);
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

    /// `nvUvmInterfaceGetExternalAllocPtes` (`nv_uvm_interface.c:1323-1347`).
    pub fn get_external_alloc_ptes(
        &self,
        va_space: u64,
        duped_handle: u32,
        offset: u64,
        size: u64,
    ) -> Result<u32, NvStatus> {
        if size == 0 || (offset & 0xfff) != 0 || (size & 0xfff) != 0 {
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
        let _ = self.get_external_alloc_ptes(va_space, duped_handle, offset, size)?;
        Ok(0x200_0000 + offset)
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

    /// `nvUvmInterfacePmaAllocPages` (`nv_uvm_interface.c:450-474`).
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
        let Some(gpu) = self.gpu_at_mut(gpu_idx) else {
            return NV_ERR_GPU_UUID_NOT_FOUND;
        };
        if page_size == 0 || !page_size.is_power_of_two() || out_pages.is_empty() {
            return NvStatus::INVALID_ARGUMENT;
        }
        // Preflight overflow & VRAM bounds before mutating `pma_next_phys` or `out_pages`.
        let mut cursor = gpu.pma_next_phys;
        for _ in 0..out_pages.len() {
            let Some(aligned) = cursor
                .checked_add(page_size - 1)
                .map(|v| v & !(page_size - 1))
            else {
                return NV_ERR_INSUFFICIENT_RESOURCES;
            };
            let Some(next) = aligned.checked_add(page_size) else {
                return NV_ERR_INSUFFICIENT_RESOURCES;
            };
            if gpu.desc.fb_size_bytes != 0 && next > gpu.desc.fb_size_bytes {
                return NV_ERR_INSUFFICIENT_RESOURCES;
            }
            cursor = next;
        }
        for slot in out_pages.iter_mut() {
            let aligned = (gpu.pma_next_phys + page_size - 1) & !(page_size - 1);
            *slot = aligned;
            gpu.pma_next_phys = aligned + page_size;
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
    pub fn pma_free_pages(&self, pma: u64, _pages: &[u64], page_size: u64) -> NvStatus {
        if self.device_gpu(pma).is_err() {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        if page_size == 0 || !page_size.is_power_of_two() {
            return NvStatus::INVALID_ARGUMENT;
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
    pub fn csl_encrypt(&mut self, csl_ctx: u64, input: &[u8], output: &mut [u8]) -> NvStatus {
        if input.len() != output.len() {
            return NvStatus::INVALID_ARGUMENT;
        }
        let status = self.csl_log_encryption(csl_ctx, input.len() as u32);
        if status != NvStatus::OK {
            return status;
        }
        for (o, &i) in output.iter_mut().zip(input.iter()) {
            *o = core::hint::black_box(i);
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceCslDecrypt` (`nv_uvm_interface.c:1671-1697`).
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
        for (o, &i) in output.iter_mut().zip(input.iter()) {
            *o = core::hint::black_box(i);
        }
        NvStatus::OK
    }

    /// `nvUvmInterfaceCslSign` (`nv_uvm_interface.c:1699-1711`).
    pub fn csl_sign(&self, csl_ctx: u64, _input: &[u8], auth_tag: &mut [u8; 16]) -> NvStatus {
        if !self
            .csl_contexts
            .iter()
            .flatten()
            .any(|c| c.handle == csl_ctx)
        {
            return NV_ERR_INVALID_OBJECT_HANDLE;
        }
        for b in auth_tag.iter_mut() {
            *b = core::hint::black_box(0);
        }
        NvStatus::OK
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

        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid0))
            .unwrap();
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
            NvStatus::OK
        );
        let mut dec_buf = [0u8; 4];
        assert_eq!(
            cc_reg.csl_decrypt(csl, &out_buf, &mut dec_buf),
            NvStatus::OK
        );
        assert_eq!(dec_buf, [1, 2, 3, 4]);
        let mut tag = [0xffu8; 16];
        assert_eq!(cc_reg.csl_sign(csl, &dec_buf, &mut tag), NvStatus::OK);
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

        // Overflowing internal GPU VA request returns None without mutating per-GPU pool state.
        assert!(reg.gpfifo_pool(1).is_none());
        assert_eq!(reg.alloc_internal_gpu_va(1, u64::MAX, 0x1000), None);
        assert_eq!(reg.alloc_internal_gpu_va(1, 0x1000, 0x3000), None);
        assert!(reg.gpfifo_pool(1).is_none());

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
    fn hw_pde3_aperture_and_shared_session_root_tracking() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb([0x66; 16]);
        desc.gpu_id = 7;
        desc.bar0_vaddr = 0xffff_8880_0000_0000;
        reg.add_probed_gpu(desc).unwrap();

        let (s1, _) = reg.session_create().unwrap();
        let (s2, _) = reg.session_create().unwrap();
        let d1 = reg.device_create(s1, &[0x66; 16]).unwrap();
        let d2 = reg.device_create(s2, &[0x66; 16]).unwrap();

        // Internal VA space: sysmem SET keeps non-zero hw_pde3 for later vidmem migration
        // while marking vas_hw_root_is_vidmem() == false.
        let (vas_int, _) = reg
            .address_space_create(d1, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas_int, 0x10_0000, 0x20_0000);
        assert!(reg.vas_hw_root_is_vidmem(vas_int));
        reg.set_vas_hw_pde3_with_aperture(vas_int, 0x30_0000, false);
        assert!(!reg.vas_hw_root_is_vidmem(vas_int));
        assert_eq!(
            reg.vas_hw_info(vas_int),
            Some((7, 0xffff_8880_0000_0000, 0x30_0000, 0x20_0000))
        );
        // Cleanup does not treat sysmem hw_pde3 as a VRAM global-context root, while preserving
        // `last_vram_pde3` for a subsequent `sysmem -> VRAM` transition.
        assert_eq!(reg.vas_last_vram_pde3(vas_int), 0x10_0000);
        assert_eq!(
            reg.vas_roots_for_cleanup(vas_int),
            Some(VasCleanupRoots {
                gpu_id: 7,
                hw_root: 0,
                committed_root: 0,
                rm_root: 0,
                last_vram_pde3: 0x10_0000,
                engine_owned_root: 0x10_0000,
            })
        );
        // Subsequent vidmem SET restores vidmem aperture and updates `last_vram_pde3`.
        reg.set_vas_hw_pde3_with_aperture(vas_int, 0x40_0000, true);
        assert!(reg.vas_hw_root_is_vidmem(vas_int));
        assert_eq!(reg.vas_last_vram_pde3(vas_int), 0x40_0000);

        // Two sessions duping aliased RM handles for the same space_id:
        // s1 originally commits 0x50_0000 locally, then an alias switches RM to 0x60_0000.
        // Cleanup MUST capture BOTH the local committed root (0x50_0000) and RM root (0x60_0000).
        let (vas1, _) = reg.dup_address_space(d1, 0xc1d0_0001, 0x1001).unwrap();
        let (_vas2, _) = reg.dup_address_space(d2, 0xc1d0_0002, 0x2002).unwrap();
        reg.set_page_directory(vas1, 0x50_0000, 512, true, 0)
            .unwrap();
        reg.set_vas_hw_pde3_with_aperture(vas1, 0x50_0000, true);

        let rm_lookup = |cli: u32, h: u32| -> u64 {
            if (cli == 0xc1d0_0001 && h == 0x1001) || (cli == 0xc1d0_0002 && h == 0x2002) {
                0x60_0000
            } else {
                0
            }
        };

        // Tear down s1: snapshot captures both local 0x50_0000 and aliased RM 0x60_0000;
        // surviving s2 still resolves 0x60_0000 via rm_lookup, so 0x60_0000 stays live.
        let mut s1_roots = [VasCleanupRoots::default(); 8];
        let n1 = reg.collect_session_vas_roots_with(s1, &mut s1_roots, rm_lookup);
        assert_eq!(n1, 2);
        assert_eq!(
            s1_roots[1],
            VasCleanupRoots {
                gpu_id: 7,
                hw_root: 0x50_0000,
                committed_root: 0x50_0000,
                rm_root: 0x60_0000,
                last_vram_pde3: 0x50_0000,
                engine_owned_root: 0,
            }
        );
        assert_eq!(reg.session_destroy(s1), NvStatus::OK);
        assert!(reg.any_vas_uses_root_with(7, 0x60_0000, rm_lookup));

        // Tear down s2: snapshot captures 0x60_0000 via rm_lookup, and after destroy no user remains.
        let mut s2_roots = [VasCleanupRoots::default(); 8];
        let n2 = reg.collect_session_vas_roots_with(s2, &mut s2_roots, rm_lookup);
        assert_eq!(n2, 1);
        assert_eq!(
            s2_roots[0],
            VasCleanupRoots {
                gpu_id: 7,
                hw_root: 0,
                committed_root: 0,
                rm_root: 0x60_0000,
                last_vram_pde3: 0,
                engine_owned_root: 0,
            }
        );
        assert_eq!(reg.session_destroy(s2), NvStatus::OK);
        assert!(!reg.any_vas_uses_root_with(7, 0x60_0000, rm_lookup));
    }

    #[test]
    fn collect_vas_channel_insts_reports_truncation() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb([0x77; 16]);
        desc.gpu_id = 9;
        reg.add_probed_gpu(desc).unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &[0x77; 16]).unwrap();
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
        let mut insts = [0u64; 3];
        for (i, slot) in insts.iter_mut().enumerate() {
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
            let inst_phys = 0x100_0000 + (i as u64) * 0x1000;
            reg.channel_set_hw(ch, 9, 6, 32, inst_phys, 0x200_0000);
            *slot = inst_phys;
        }
        let mut small = [0u64; 2];
        assert_eq!(reg.collect_vas_channel_insts(vas, &mut small), (2, false));
        let mut exact = [0u64; 3];
        assert_eq!(reg.collect_vas_channel_insts(vas, &mut exact), (3, true));
        assert_eq!(exact, insts);
    }

    #[test]
    fn vas_engine_owned_root_and_authoritative_gpu_uuid_survive_unset_and_clear_on_cascade() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x99u8; 16];
        let mut desc = UvmGpuDescriptor::tesla_v100_32gb(uuid);
        desc.gpu_id = 11;
        reg.add_probed_gpu(desc).unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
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

        assert_eq!(reg.vas_gpu_uuid(vas), Some(uuid));
        assert_eq!(reg.tsg_gpu_uuid(tsg), Some(uuid));

        // Simulate engine-owned PDB + committed root R1, then UNSET clears last_vram_pde3
        // while preserving engine_owned_root so a subsequent SET can still copy PDE0.
        reg.set_vas_hw_pdb(vas, 0xaa_0000, 0xbb_0000);
        assert!(reg.set_page_directory(vas, 0xcc_0000, 512, true, 0).is_ok());
        reg.clear_vas_last_vram_pde3(vas);
        assert_eq!(reg.vas_last_vram_pde3(vas), 0);
        assert_eq!(reg.vas_engine_owned_root(vas), 0xaa_0000);

        // Cascaded session teardown removes VA space and TSG UUIDs cleanly.
        assert_eq!(reg.session_destroy(s), NvStatus::OK);
        assert_eq!(reg.vas_gpu_uuid(vas), None);
        assert_eq!(reg.tsg_gpu_uuid(tsg), None);
    }

    #[test]
    fn failed_teardown_channel_is_excluded_from_runlists_and_purged_on_quiescence() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let live_zero_uuid = [0x44u8; 16];
        let mut live_zero = UvmGpuDescriptor::tesla_v100_32gb(live_zero_uuid);
        live_zero.gpu_id = 0;
        live_zero.bar0_vaddr = 0;
        live_zero.live_probe = true;
        reg.add_probed_gpu(live_zero).unwrap();
        assert_eq!(reg.gpu_id_by_uuid(&live_zero_uuid), Some(0));

        let unprobed_uuid = [0x45u8; 16];
        let unprobed = UvmGpuDescriptor::tesla_v100_32gb(unprobed_uuid);
        reg.add_probed_gpu(unprobed).unwrap();
        assert_eq!(reg.gpu_id_by_uuid(&unprobed_uuid), None);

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
        let ch_params = UvmGpuChannelAllocParams {
            num_gp_fifo_entries: 64,
            gp_fifo_loc: 1,
            gp_put_loc: 1,
        };
        let ch1 = reg.channel_allocate(tsg, ch_params).unwrap();
        let ch2 = reg.channel_allocate(tsg, ch_params).unwrap();
        reg.channel_set_hw(ch1, 0, 6, 32, 0x20_0000, 0x90_0000);
        reg.channel_set_hw(ch2, 0, 6, 32, 0x21_0000, 0x91_0000);

        // Once ch1 teardown fails, later runlist collections must never include ch1's USERD,
        // and destroying the TSG must NOT allow a newly allocated TSG on the same GPU to reuse
        // hardware TSG ID 32 while ch1 remains unconfirmed.
        assert!(reg.channel_is_live(ch1, tsg));
        assert!(reg.channel_exists(ch1));
        reg.channel_mark_teardown_failed(ch1);
        assert!(!reg.channel_is_live(ch1, tsg));
        assert!(reg.channel_exists(ch1));
        let mut rl = [(0u16, 0u16, 0u64, 0u64); 8];
        let n = reg.collect_runlist_channels(0, 6, &mut rl);
        assert_eq!(n, 1);
        assert_eq!(rl[0].2, 0x21_0000);
        assert_eq!(rl[0].3, 0x91_0000);

        assert_eq!(reg.channel_destroy(ch2), NvStatus::OK);
        assert!(!reg.channel_exists(ch2));
        assert_eq!(reg.tsg_destroy(tsg), NvStatus::OK);
        assert!(reg.channel_exists(ch1));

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

        // Quiescence purge drops ch1, returns its instance address for root retirement,
        // and frees hardware TSG ID 32 for subsequent reuse.
        let mut insts = [0u64; 8];
        let purged = reg.purge_teardown_failed_channels(0, &mut insts);
        assert_eq!(purged, 1);
        assert_eq!(insts[0], 0x20_0000);
        assert_eq!(reg.channel_hw_inst_phys(ch1), None);
        assert!(!reg.channel_exists(ch1));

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
    }

    #[test]
    fn gpu_id_zero_live_probe_tracks_and_retires_roots() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let live_uuid = [0x81u8; 16];
        let mut live_zero = UvmGpuDescriptor::tesla_v100_32gb(live_uuid);
        live_zero.gpu_id = 0;
        live_zero.live_probe = true;
        reg.add_probed_gpu(live_zero).unwrap();

        let synth_uuid = [0x82u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(synth_uuid))
            .unwrap();

        let (s, _) = reg.session_create().unwrap();
        let d_live = reg.device_create(s, &live_uuid).unwrap();
        let d_synth = reg.device_create(s, &synth_uuid).unwrap();

        assert_eq!(reg.device_hw_ids(d_live), Some((0, 0)));
        assert_eq!(reg.device_hw_ids(d_synth), None);

        let (vas_live, _) = reg
            .address_space_create(d_live, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        let (vas_synth, _) = reg
            .address_space_create(d_synth, 0x1000_0000, 0x1_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas_live, 0x11_0000, 0x12_0000);
        reg.set_vas_hw_pdb(vas_synth, 0x22_0000, 0x23_0000);

        assert!(reg.any_vas_uses_root_with(0, 0x11_0000, |_, _| 0));
        assert!(!reg.any_vas_uses_root_with(0, 0, |_, _| 0));
        // Unprobed synthetic GPU with gpu_id == 0 must NOT match live gpu_id == 0.
        assert!(!reg.any_vas_uses_root_with(0, 0x22_0000, |_, _| 0));
        assert_eq!(
            reg.vas_roots_for_cleanup_with(vas_live, |_, _| 0)
                .map(|r| (r.gpu_id, r.hw_root)),
            Some((0, 0x11_0000))
        );
        assert_eq!(reg.vas_roots_for_cleanup_with(vas_synth, |_, _| 0), None);
    }

    #[test]
    fn live_legacy_and_gv100_registration_selects_arch_channel_class() {
        use crate::gpu::legacy_hal::chip::{profile_for_chip, ChipId};

        let mut reg = UvmInterfaceRegistry::new(false, false);
        let gm107_uuid = [0x91u8; 16];
        let gm204_uuid = [0x92u8; 16];
        let gp100_uuid = [0x93u8; 16];
        let gp104_uuid = [0x94u8; 16];
        let gv100_uuid = [0x95u8; 16];

        reg.register_live_legacy_gpu(
            1,
            profile_for_chip(ChipId::Gm107),
            gm107_uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0,
            0,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        reg.register_live_legacy_gpu(
            2,
            profile_for_chip(ChipId::Gm204),
            gm204_uuid,
            4 * 1024 * 1024 * 1024,
            false,
            0,
            0,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        reg.register_live_legacy_gpu(
            3,
            profile_for_chip(ChipId::Gp100),
            gp100_uuid,
            16 * 1024 * 1024 * 1024,
            true,
            0,
            0,
            0,
            0,
            None,
            Some(LegacyGrTopology {
                gpc_count: 6,
                max_gpc_count: 6,
                tpc_count: 28,
                max_tpc_per_gpc_count: 5,
            }),
        )
        .unwrap();
        reg.register_live_legacy_gpu(
            4,
            profile_for_chip(ChipId::Gp104),
            gp104_uuid,
            8 * 1024 * 1024 * 1024,
            false,
            0,
            0,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        reg.register_live_gv100_gpu(
            5,
            gv100_uuid,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0,
            0,
            0,
            0,
            None,
        )
        .unwrap();

        let (s, _) = reg.session_create().unwrap();
        for (uuid, expected_class) in [
            (gm107_uuid, 0xa16f),
            (gm204_uuid, 0xb06f),
            (gp100_uuid, 0xc06f),
            (gp104_uuid, 0xc06f),
            (gv100_uuid, 0xc36f),
        ] {
            let d = reg.device_create(s, &uuid).unwrap();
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
            assert_eq!(reg.tsg_host_class(tsg), expected_class);
        }
    }

    #[test]
    fn gpu_removal_blocks_registration_and_rebind_advances_epoch() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0xa1u8; 16];
        reg.register_live_gv100_gpu(
            7,
            uuid,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0x1111,
            0xdead_0000,
            0,
            0,
            None,
        )
        .unwrap();
        let epoch1 = reg.gpu_bar0_epoch(&uuid, 0xdead_0000);
        assert!(epoch1 > 0);
        assert_eq!(reg.gpu_bar0_epoch(&uuid, 0xbeef_0000), 0);
        assert!(reg.register_gpu(&uuid).is_ok());

        // Start PCI removal: reject new registration & device creation and clear BAR0 epoch,
        // while keeping gpu_id_by_uuid resolvable for quiescence purge.
        reg.mark_gpu_removing(&uuid);
        assert_eq!(reg.gpu_id_by_uuid(&uuid), Some(7));
        assert_eq!(reg.gpu_bar0_epoch(&uuid, 0), 0);
        assert_eq!(reg.gpu_bar0_epoch(&uuid, 0xdead_0000), 0);
        assert_eq!(reg.register_gpu(&uuid), Err(NV_ERR_GPU_UUID_NOT_FOUND));
        let (s, _) = reg.session_create().unwrap();
        assert_eq!(reg.device_create(s, &uuid), Err(NV_ERR_GPU_UUID_NOT_FOUND));

        // Rebind on a new BAR0 mapping clears removing and strictly advances bind_epoch.
        reg.register_live_gv100_gpu(
            7,
            uuid,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0x2222,
            0xbeef_0000,
            0,
            0,
            None,
        )
        .unwrap();
        let epoch2 = reg.gpu_bar0_epoch(&uuid, 0xbeef_0000);
        assert!(epoch2 > epoch1);
        assert_eq!(reg.gpu_bar0_epoch(&uuid, 0xdead_0000), 0);
        assert!(reg.register_gpu(&uuid).is_ok());
        assert!(reg.device_create(s, &uuid).is_ok());
    }

    #[test]
    fn gpu_uuid_by_id_prefers_current_binding_on_pci_reuse_and_rebind() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid_a = [0xb1u8; 16];
        let uuid_b = [0xb2u8; 16];
        let gpu_id = 0x0000_b300;

        reg.register_live_gv100_gpu(
            gpu_id,
            uuid_a,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
        )
        .unwrap();
        assert_eq!(reg.gpu_uuid_by_id(gpu_id), Some(uuid_a));

        // Remove GPU A, then plug in GPU B (different UUID) at the exact same PCI location.
        reg.mark_gpu_removing(&uuid_a);
        assert_eq!(reg.gpu_uuid_by_id(gpu_id), Some(uuid_a));
        assert_eq!(reg.gpu_id_by_uuid(&uuid_a), Some(gpu_id));

        reg.register_live_gv100_gpu(
            gpu_id,
            uuid_b,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0x2000,
            0xbb00_0000,
            0,
            0,
            None,
        )
        .unwrap();
        assert_eq!(
            reg.gpu_uuid_by_id(gpu_id),
            Some(uuid_b),
            "active replacement GPU B must supersede removing GPU A at the same PCI location"
        );
        assert_eq!(
            reg.gpu_id_by_uuid(&uuid_a),
            Some(gpu_id),
            "removed GPU A must stay addressable by its own UUID for quiescence cleanup"
        );
        assert_eq!(reg.gpu_id_by_uuid(&uuid_b), Some(gpu_id));

        // When GPU B also enters PCI removal, gpu_uuid_by_id resolves the latest binding (B).
        reg.mark_gpu_removing(&uuid_b);
        assert_eq!(reg.gpu_uuid_by_id(gpu_id), Some(uuid_b));

        // Rebinding the same UUID (GPU B) at the same PCI location clears removing and keeps B.
        reg.register_live_gv100_gpu(
            gpu_id,
            uuid_b,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0x3000,
            0xcc00_0000,
            0,
            0,
            None,
        )
        .unwrap();
        assert_eq!(reg.gpu_uuid_by_id(gpu_id), Some(uuid_b));
        assert!(reg.gpu_bar0_epoch(&uuid_b, 0xcc00_0000) > 0);
        assert_eq!(reg.gpu_id_by_uuid(&uuid_a), Some(gpu_id));
    }

    #[test]
    fn ordinary_allocations_do_not_exhaust_or_overlap_gpfifo_va_window() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0xc1u8; 16];
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(uuid))
            .unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();

        // Allocate > 512 MiB of ordinary FB/sysmem allocations.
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
        let va1 = reg.memory_alloc_fb(vas, 0x1800_0000, &mut info).unwrap(); // 384 MiB
        let va2 = reg.memory_alloc_sys(vas, 0x1800_0000, &mut info).unwrap(); // 384 MiB (768 MiB total)
        assert!(
            va1 >= GPFIFO_VA_LIMIT && va2 >= va1 + 0x1800_0000,
            "ordinary allocations must live outside the [0x1_0000_0000, 0x1_2000_0000) GPFIFO window"
        );

        // GPFIFO VA allocation still starts cleanly at 0x1_0000_0000 and stays disjoint.
        let gp1 = reg.alloc_internal_gpu_va(7, 0x1000, 0x1000).unwrap();
        let gp2 = reg.alloc_internal_gpu_va(7, 0x2000, 0x1000).unwrap();
        assert_eq!(gp1, GPFIFO_VA_BASE);
        assert_eq!(gp2, GPFIFO_VA_BASE + 0x1000);
        assert!(gp2 + 0x2000 <= GPFIFO_VA_LIMIT);

        // Hardware GPFIFO range limit is still enforced.
        assert_eq!(reg.alloc_internal_gpu_va(7, 0x2000_0000, 0x1000), None);
    }

    #[test]
    fn set_page_directory_rejects_zero_address_in_preflight_and_commit() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0xd1u8; 16];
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
        assert_eq!(
            reg.validate_set_page_directory(vas, 0, 512),
            NvStatus::INVALID_ARGUMENT
        );
        assert_eq!(
            reg.set_page_directory(vas, 0, 512, true, 0),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        // Prior page directory remains intact after rejected zero SET.
        assert_eq!(
            reg.vas_page_dir_info(vas),
            Some((Some(0x20_0000), 512, true))
        );
    }

    #[test]
    fn legacy_chip_topology_uses_per_chip_hal_counts_and_probed_overrides() {
        use crate::gpu::legacy_hal::chip::{profile_for_chip, ChipId};

        let mut reg = UvmInterfaceRegistry::new(false, false);
        let client_info = UvmGpuClientInfo {
            h_client: 0xc1d0_0001,
            h_smc_part_ref: 0,
        };
        let (s, _) = reg.session_create().unwrap();

        // Unprobed per-chip fallback must match for_legacy_chip and reflect distinct silicon geometry.
        for (idx, (chip, exp_gpc, exp_max_gpc, exp_tpc, exp_max_tpc)) in [
            (ChipId::Gm107, 1, 1, 5, 5),
            (ChipId::Gm108, 1, 1, 3, 3),
            (ChipId::Gm200, 6, 6, 24, 4),
            (ChipId::Gm204, 4, 4, 16, 4),
            (ChipId::Gm206, 2, 2, 8, 4),
            (ChipId::Gp100, 6, 6, 30, 5),
            (ChipId::Gp102, 6, 6, 30, 5),
            (ChipId::Gp104, 4, 4, 20, 5),
            (ChipId::Gp106, 2, 2, 10, 5),
            (ChipId::Gp107, 2, 2, 6, 3),
            (ChipId::Gp108, 1, 1, 3, 3),
        ]
        .into_iter()
        .enumerate()
        {
            let uuid = [0xe0u8 + idx as u8; 16];
            let profile = profile_for_chip(chip);
            let desc = UvmGpuDescriptor::for_legacy_chip(profile, uuid, 4 << 30, false);
            assert_eq!(
                (
                    desc.gpc_count,
                    desc.max_gpc_count,
                    desc.tpc_count,
                    desc.max_tpc_per_gpc_count
                ),
                (exp_gpc, exp_max_gpc, exp_tpc, exp_max_tpc),
                "for_legacy_chip mismatch for {chip:?}"
            );
            reg.register_live_legacy_gpu(
                100 + idx as u32,
                profile,
                uuid,
                4 << 30,
                false,
                0,
                0,
                0,
                0,
                None,
                None,
            )
            .unwrap();
            let info = reg.get_gpu_info(&uuid, client_info).unwrap();
            assert_eq!(
                (
                    info.gpc_count,
                    info.max_gpc_count,
                    info.tpc_count,
                    info.max_tpc_per_gpc_count
                ),
                (exp_gpc, exp_max_gpc, exp_tpc, exp_max_tpc),
                "get_gpu_info mismatch for {chip:?}"
            );
            let d = reg.device_create(s, &uuid).unwrap();
            let (_vas, vas_info) = reg
                .address_space_create(d, 0x1000_0000, 0x1_0000_0000, false)
                .unwrap();
            assert_eq!(vas_info.smc_gpc_count, exp_gpc);
        }

        // Probed floorswept topology overrides the full-die per-chip default (e.g. 28-TPC P100).
        let p100_uuid = [0xfau8; 16];
        let probed = LegacyGrTopology {
            gpc_count: 6,
            max_gpc_count: 6,
            tpc_count: 28,
            max_tpc_per_gpc_count: 5,
        };
        reg.register_live_legacy_gpu(
            200,
            profile_for_chip(ChipId::Gp100),
            p100_uuid,
            16 << 30,
            true,
            0,
            0,
            0,
            0,
            None,
            Some(probed),
        )
        .unwrap();
        let p100_info = reg.get_gpu_info(&p100_uuid, client_info).unwrap();
        assert_eq!(
            (
                p100_info.gpc_count,
                p100_info.max_gpc_count,
                p100_info.tpc_count,
                p100_info.max_tpc_per_gpc_count
            ),
            (6, 6, 28, 5)
        );
    }

    #[test]
    fn pending_engine_vas_destroy_records_and_consumes_once() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        reg.record_pending_engine_vas_destroy(7, 0xaa_0000);
        reg.record_pending_engine_vas_destroy(7, 0xaa_0000); // deduplicated
        reg.record_pending_engine_vas_destroy(8, 0xbb_0000);
        // Non-destructive peek and per-GPU collection preserve obligations until explicitly taken.
        assert!(reg.has_pending_engine_vas_destroy(7, 0xaa_0000));
        assert!(!reg.has_pending_engine_vas_destroy(7, 0xbb_0000));
        let mut roots = [0u64; 4];
        assert_eq!(
            reg.collect_pending_engine_vas_destroys_for_gpu(7, &mut roots),
            1
        );
        assert_eq!(roots[0], 0xaa_0000);
        assert!(reg.has_pending_engine_vas_destroy(7, 0xaa_0000));
        assert!(reg.take_pending_engine_vas_destroy(7, 0xaa_0000));
        assert!(!reg.has_pending_engine_vas_destroy(7, 0xaa_0000));
        assert!(!reg.take_pending_engine_vas_destroy(7, 0xaa_0000));
        assert!(reg.has_pending_engine_vas_destroy(8, 0xbb_0000));
    }

    #[test]
    fn gpfifo_va_reuses_confirmed_retired_ranges_and_reserves_unconfirmed_until_quiescence() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0xe1u8; 16];
        reg.register_live_gv100_gpu(
            9,
            uuid,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
        )
        .unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas, 0x5000_0000, 0x5001_0000);
        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let ch_params = UvmGpuChannelAllocParams {
            num_gp_fifo_entries: 1024,
            gp_fifo_loc: 0,
            gp_put_loc: 0,
        };

        // 600 create/destroy cycles of 1 MiB each = 600 MiB (> 512 MiB window) must reuse
        // freed GPFIFO ranges cleanly without exhausting the window.
        for _ in 0..600 {
            let ch = reg.channel_allocate(tsg, ch_params).unwrap();
            let va = reg
                .alloc_internal_gpu_va(9, 0x10_0000, 0x1000)
                .expect("retired GPFIFO VA must be reusable past 512 MiB cumulative");
            assert_eq!(va, GPFIFO_VA_BASE);
            reg.channel_set_hw(ch, 9, 6, 32, 0x7000_0000, 0x7001_0000);
            reg.channel_set_hw_gpfifo(ch, va, 0x10_0000, 0x5000_0000, 0x5001_0000);
            assert_eq!(reg.channel_destroy(ch), NvStatus::OK);
        }

        // Unconfirmed/teardown_failed channels keep their GPFIFO VA reserved while other
        // confirmed-retired channels reuse freed extents around them.
        let ch_a = reg.channel_allocate(tsg, ch_params).unwrap();
        let va_a = reg.alloc_internal_gpu_va(9, 0x10_0000, 0x1000).unwrap();
        reg.channel_set_hw(ch_a, 9, 6, 32, 0x7100_0000, 0x7101_0000);
        reg.channel_set_hw_gpfifo(ch_a, va_a, 0x10_0000, 0x5000_0000, 0x5001_0000);

        let ch_b = reg.channel_allocate(tsg, ch_params).unwrap();
        let va_b = reg.alloc_internal_gpu_va(9, 0x10_0000, 0x1000).unwrap();
        reg.channel_set_hw(ch_b, 9, 6, 32, 0x7200_0000, 0x7201_0000);
        reg.channel_set_hw_gpfifo(ch_b, va_b, 0x10_0000, 0x5000_0000, 0x5001_0000);
        assert_eq!(va_a, GPFIFO_VA_BASE);
        assert_eq!(va_b, GPFIFO_VA_BASE + 0x10_0000);

        // Mark ch_b teardown_failed and destroy ch_a (confirmed): ch_a's range is reusable
        // immediately while ch_b's range remains reserved.
        reg.channel_mark_teardown_failed(ch_b);
        assert_eq!(reg.channel_destroy(ch_a), NvStatus::OK);
        let va_c = reg.alloc_internal_gpu_va(9, 0x10_0000, 0x1000).unwrap();
        assert_eq!(va_c, va_a);
        let va_d = reg.alloc_internal_gpu_va(9, 0x10_0000, 0x1000).unwrap();
        assert_eq!(va_d, GPFIFO_VA_BASE + 0x20_0000);
        assert_ne!(va_d, va_b);

        // Pre-bind unconfirmed GPFIFO VA also stays reserved until GPU quiescence purge.
        let va_unconf = reg.alloc_internal_gpu_va(9, 0x10_0000, 0x1000).unwrap();
        assert!(reg.retain_unconfirmed_gpfifo_va(9, va_unconf, 0x10_0000));
        assert!(reg.free_internal_gpu_va(9, va_c, 0x10_0000));
        assert!(reg.free_internal_gpu_va(9, va_d, 0x10_0000));

        // Confirmed GPU quiescence purges ch_b and unconfirmed extents, coalescing the full window.
        let mut insts = [0u64; 4];
        assert_eq!(reg.purge_teardown_failed_channels(9, &mut insts), 1);
        assert_eq!(insts[0], 0x7200_0000);
        assert_eq!(reg.purge_unconfirmed_gpfifo_vas(9), 1);
        // Entire 512 MiB window is available again as one contiguous extent from GPFIFO_VA_BASE.
        assert_eq!(
            reg.alloc_internal_gpu_va(9, GPFIFO_VA_LIMIT - GPFIFO_VA_BASE, 0x1000),
            Some(GPFIFO_VA_BASE)
        );
    }

    #[test]
    fn repeated_unconfirmed_gpfifo_teardowns_never_drop_reservations() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x92u8; 16];
        reg.register_live_gv100_gpu(
            11,
            uuid,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0x2000,
            0x3000,
            0x4000,
            4096,
            None,
        )
        .unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas, 0x5000_0000, 0x5001_0000);
        let tsg = reg
            .tsg_allocate(
                vas,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let ch_params = UvmGpuChannelAllocParams {
            num_gp_fifo_entries: 1024,
            gp_fifo_loc: 0,
            gp_put_loc: 0,
        };

        // 256 repeated failed-teardown destroy cycles reuse channel slots and saturate
        // GPU 11's unconfirmed ledger without silently dropping a single range.
        for i in 0..MAX_UNCONFIRMED_GPFIFO_VAS {
            let ch = reg.channel_allocate(tsg, ch_params).unwrap();
            let va = reg
                .alloc_internal_gpu_va(11, 0x10_0000, 0x1000)
                .expect("unconfirmed ledger capacity must cover all 256 slots");
            reg.channel_set_hw(
                ch,
                11,
                6,
                32,
                0x7000_0000 + (i as u64) * 0x1000,
                0x7100_0000,
            );
            reg.channel_set_hw_gpfifo(ch, va, 0x10_0000, 0x5000_0000, 0x5001_0000);
            reg.channel_mark_teardown_failed(ch);
            assert_eq!(reg.channel_destroy(ch), NvStatus::OK);
        }
        let pool11 = reg.gpfifo_pool(11).expect("pool for GPU 11");
        assert_eq!(pool11.unconfirmed_count, MAX_UNCONFIRMED_GPFIFO_VAS);
        assert_eq!(pool11.active_count, 0);

        // Once unconfirmed capacity is saturated on GPU 11, new GPFIFO allocations on GPU 11
        // reject cleanly instead of allowing a 257th failed teardown to drop a range silently.
        assert_eq!(reg.alloc_internal_gpu_va(11, 0x10_0000, 0x1000), None);

        // Quiescence purges ALL 256 recorded ranges and coalesces the entire 512 MiB window.
        assert_eq!(
            reg.purge_unconfirmed_gpfifo_vas(11),
            MAX_UNCONFIRMED_GPFIFO_VAS
        );
        assert!(reg.gpfifo_pool(11).is_none());
        assert_eq!(
            reg.alloc_internal_gpu_va(11, GPFIFO_VA_LIMIT - GPFIFO_VA_BASE, 0x1000),
            Some(GPFIFO_VA_BASE)
        );
    }

    #[test]
    fn unconfirmed_gpfifo_saturation_on_one_gpu_never_blocks_other_gpu() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid_a = [0xa1u8; 16];
        let uuid_b = [0xb2u8; 16];
        reg.register_live_gv100_gpu(
            101,
            uuid_a,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0x2000,
            0x3000,
            0x4000,
            4096,
            None,
        )
        .unwrap();
        reg.register_live_gv100_gpu(
            202,
            uuid_b,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0x5000,
            0x6000,
            0x7000,
            4096,
            None,
        )
        .unwrap();
        let (s, _) = reg.session_create().unwrap();
        let dev_a = reg.device_create(s, &uuid_a).unwrap();
        let dev_b = reg.device_create(s, &uuid_b).unwrap();
        let (vas_a, _) = reg
            .address_space_create(dev_a, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
        let (vas_b, _) = reg
            .address_space_create(dev_b, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas_a, 0x5000_0000, 0x5001_0000);
        reg.set_vas_hw_pdb(vas_b, 0x6000_0000, 0x6001_0000);
        let tsg_a = reg
            .tsg_allocate(
                vas_a,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let tsg_b = reg
            .tsg_allocate(
                vas_b,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 2,
                },
            )
            .unwrap();
        let ch_params = UvmGpuChannelAllocParams {
            num_gp_fifo_entries: 1024,
            gp_fifo_loc: 0,
            gp_put_loc: 0,
        };

        // Saturate all 256 unconfirmed GPFIFO reservations on GPU A (101).
        for _ in 0..MAX_UNCONFIRMED_GPFIFO_VAS {
            let ch = reg.channel_allocate(tsg_a, ch_params).unwrap();
            let va = reg
                .alloc_internal_gpu_va(101, 0x10_0000, 0x1000)
                .expect("GPU A must admit up to 256 unconfirmed reservations");
            assert!(reg.retain_unconfirmed_gpfifo_va(101, va, 0x10_0000));
            assert_eq!(reg.channel_destroy(ch), NvStatus::OK);
        }
        assert_eq!(reg.alloc_internal_gpu_va(101, 0x10_0000, 0x1000), None);

        // GPU B (202) must still create channels, allocate GPFIFO VAs, retire them cleanly,
        // and retain its own unconfirmed GPFIFO VAs without interference from GPU A.
        let ch_b1 = reg.channel_allocate(tsg_b, ch_params).unwrap();
        let va_b1 = reg
            .alloc_internal_gpu_va(202, 0x10_0000, 0x1000)
            .expect("GPU A unconfirmed saturation must never block GPU B");
        assert_eq!(va_b1, GPFIFO_VA_BASE);
        reg.channel_set_hw(ch_b1, 202, 6, 33, 0x8000_0000, 0x8100_0000);
        reg.channel_set_hw_gpfifo(ch_b1, va_b1, 0x10_0000, 0x6000_0000, 0x6001_0000);
        assert_eq!(reg.channel_destroy(ch_b1), NvStatus::OK);
        assert!(reg.gpfifo_pool(202).is_none());

        // Retaining an unconfirmed GPFIFO VA on GPU B is also isolated from GPU A's purge.
        let va_b2 = reg.alloc_internal_gpu_va(202, 0x10_0000, 0x1000).unwrap();
        assert!(reg.retain_unconfirmed_gpfifo_va(202, va_b2, 0x10_0000));
        assert_eq!(
            reg.purge_unconfirmed_gpfifo_vas(101),
            MAX_UNCONFIRMED_GPFIFO_VAS
        );
        assert!(reg.gpfifo_pool(101).is_none());
        assert_eq!(reg.gpfifo_pool(202).unwrap().unconfirmed_count, 1);
        assert_eq!(reg.purge_unconfirmed_gpfifo_vas(202), 1);
        assert!(reg.gpfifo_pool(202).is_none());
    }

    #[test]
    fn confirmed_frees_after_alignment_fragmentation_never_drop_extents() {
        let mut reg = UvmInterfaceRegistry::new(false, false);

        // Allocate 256 contiguous 4 KiB ranges, free the 128 odd-page ranges (creating 127
        // disjoint non-0x4000-aligned free extents and retracting the top page), then allocate
        // 128 new 4 KiB ranges aligned to 0x4000 (each creating an alignment gap recorded in
        // `free_extents`) to reach 255 disjoint free extents alongside 256 live allocations.
        let mut live = [0u64; MAX_UNCONFIRMED_GPFIFO_VAS];
        for slot in live.iter_mut() {
            *slot = reg.alloc_internal_gpu_va(12, 0x1000, 0x1000).unwrap();
        }
        let mut kept = [0u64; MAX_UNCONFIRMED_GPFIFO_VAS];
        let mut kept_len = 0usize;
        for (i, va) in live.into_iter().enumerate() {
            if i % 2 == 1 {
                assert!(reg.free_internal_gpu_va(12, va, 0x1000));
            } else {
                kept[kept_len] = va;
                kept_len += 1;
            }
        }
        {
            let pool12 = reg.gpfifo_pool(12).unwrap();
            assert_eq!(pool12.free_count, 127);
            assert_eq!(pool12.active_count, 128);
        }

        for _ in 0..128 {
            let va = reg
                .alloc_internal_gpu_va(12, 0x1000, 0x4000)
                .expect("128 aligned allocations must succeed within invariant budget");
            kept[kept_len] = va;
            kept_len += 1;
        }
        assert_eq!(kept_len, MAX_UNCONFIRMED_GPFIFO_VAS);
        {
            let pool12 = reg.gpfifo_pool(12).unwrap();
            assert_eq!(pool12.active_count, MAX_UNCONFIRMED_GPFIFO_VAS);
            assert_eq!(pool12.free_count, 255);
        }
        // Further allocations are cleanly rejected while 256 active ranges are live.
        assert_eq!(reg.alloc_internal_gpu_va(12, 0x1000, 0x1000), None);

        // Split half into unconfirmed teardowns and free the other half as confirmed releases;
        // neither path may ever drop a range even at peak fragmentation.
        let mut confirmed = [0u64; 128];
        let mut confirmed_len = 0usize;
        for (i, va) in kept.into_iter().enumerate() {
            if i % 2 == 0 {
                assert!(reg.retain_unconfirmed_gpfifo_va(12, va, 0x1000));
            } else {
                confirmed[confirmed_len] = va;
                confirmed_len += 1;
            }
        }
        for &va in &confirmed[..confirmed_len] {
            assert!(
                reg.free_internal_gpu_va(12, va, 0x1000),
                "confirmed free at {va:#x} must never drop an extent"
            );
        }
        {
            let pool12 = reg.gpfifo_pool(12).unwrap();
            assert_eq!(pool12.active_count, 0);
            assert_eq!(pool12.unconfirmed_count, 128);
        }

        // Purging the 128 unconfirmed ranges coalesces EVERY range and alignment gap back to base.
        assert_eq!(reg.purge_unconfirmed_gpfifo_vas(12), 128);
        assert!(reg.gpfifo_pool(12).is_none());
        assert_eq!(
            reg.alloc_internal_gpu_va(12, GPFIFO_VA_LIMIT - GPFIFO_VA_BASE, 0x1000),
            Some(GPFIFO_VA_BASE)
        );
    }

    #[test]
    fn legacy_gr_topology_resolve_rejects_out_of_profile_maxima() {
        use crate::gpu::legacy_hal::chip::ChipId;

        let gp104_default = LegacyGrTopology::for_chip(ChipId::Gp104);
        assert_eq!(gp104_default.max_gpc_count, 4);
        assert_eq!(gp104_default.max_tpc_per_gpc_count, 5);

        // Out-of-profile max_gpc_count (5 > 4) falls back to per-chip table.
        let too_many_gpcs = LegacyGrTopology {
            gpc_count: 4,
            max_gpc_count: 5,
            tpc_count: 20,
            max_tpc_per_gpc_count: 5,
        };
        assert_eq!(
            LegacyGrTopology::resolve(ChipId::Gp104, Some(too_many_gpcs)),
            gp104_default
        );

        // Out-of-profile max_tpc_per_gpc_count (6 > 5) falls back to per-chip table.
        let too_many_tpcs = LegacyGrTopology {
            gpc_count: 4,
            max_gpc_count: 4,
            tpc_count: 20,
            max_tpc_per_gpc_count: 6,
        };
        assert_eq!(
            LegacyGrTopology::resolve(ChipId::Gp104, Some(too_many_tpcs)),
            gp104_default
        );

        // Valid floorswept GP104 (3/4 GPCs, 15 TPCs, max 5 TPC/GPC) is accepted.
        let valid_floorswept = LegacyGrTopology {
            gpc_count: 3,
            max_gpc_count: 4,
            tpc_count: 15,
            max_tpc_per_gpc_count: 5,
        };
        assert_eq!(
            LegacyGrTopology::resolve(ChipId::Gp104, Some(valid_floorswept)),
            valid_floorswept
        );
    }

    #[test]
    fn purge_quiesced_hw_allocs_reclaims_free_pending_slots_without_clobbering_live() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0xe2u8; 16];
        reg.register_live_gv100_gpu(
            11,
            uuid,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
        )
        .unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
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
        let va_live = reg.memory_alloc_sys(vas, 0x1000, &mut info).unwrap();
        reg.set_alloc_hw_mapped(vas, va_live, 11, 0x5000_0000, 0x5001_0000, 1);
        let va_pending = reg.memory_alloc_sys(vas, 0x1000, &mut info).unwrap();
        reg.set_alloc_hw_mapped(vas, va_pending, 11, 0x5000_0000, 0x5001_0000, 1);

        // Unconfirmed free marks slot free_pending: keeps hw mapping for retry, hides from
        // cpu_map/dup, and survives purges for unrelated GPUs.
        reg.mark_alloc_free_pending(vas, va_pending);
        assert!(reg.alloc_hw_mapping(vas, va_pending).is_some());
        assert_eq!(
            reg.memory_cpu_map(vas, va_pending, 0x1000),
            Err(NV_ERR_INVALID_OBJECT_HANDLE)
        );
        assert_eq!(
            reg.dup_allocation(vas, va_pending, vas, 4096),
            Err(NV_ERR_INVALID_OBJECT_HANDLE)
        );
        assert_eq!(reg.purge_quiesced_hw_allocs(12), 0);
        assert!(reg.alloc_hw_mapping(vas, va_pending).is_some());

        // Confirmed quiescence purge for GPU 11 reclaims only free_pending, keeping live intact.
        assert_eq!(reg.purge_quiesced_hw_allocs(11), 1);
        assert!(reg.alloc_hw_mapping(vas, va_pending).is_none());
        assert!(reg.alloc_hw_mapping(vas, va_live).is_some());
        assert_eq!(reg.memory_cpu_map(vas, va_live, 0x1000), Ok(va_live));
    }

    #[test]
    fn gpu_uuid_by_id_excludes_synthetic_descriptors_from_live_gpu_zero() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let live_uuid = [0xf1u8; 16];
        let synth_uuid = [0xf2u8; 16];
        reg.register_live_gv100_gpu(
            0,
            live_uuid,
            0x1db5 << 16,
            32 * 1024 * 1024 * 1024,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
        )
        .unwrap();
        reg.add_probed_gpu(UvmGpuDescriptor::tesla_v100_32gb(synth_uuid))
            .unwrap();
        assert_eq!(reg.gpu_id_by_uuid(&live_uuid), Some(0));
        assert_eq!(reg.gpu_id_by_uuid(&synth_uuid), None);
        assert_eq!(reg.gpu_uuid_by_id(0), Some(live_uuid));
    }

    #[test]
    fn same_uuid_rebind_reclaims_retired_gpu_id_gpfifo_pool() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x66u8; 16];
        let gm107 = crate::gpu::legacy_hal::chip::profile_for_chip(
            crate::gpu::legacy_hal::chip::ChipId::Gm107,
        );
        reg.register_live_legacy_gpu(
            10,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();

        // Reserve and retain an unconfirmed GPFIFO VA on the outgoing gpu_id=10.
        let va10 = reg.alloc_internal_gpu_va(10, 0x1000, 0x1000).unwrap();
        assert!(reg.retain_unconfirmed_gpfifo_va(10, va10, 0x1000));
        assert_eq!(reg.gpfifo_pool(10).unwrap().unconfirmed_count, 1);

        // Fill all remaining MAX_UVM_GPUS - 1 GPFIFO pool slots with other GPUs' live work.
        for offset in 1..MAX_UVM_GPUS {
            let other_id = 100 + offset as u32;
            let va = reg.alloc_internal_gpu_va(other_id, 0x1000, 0x1000).unwrap();
            assert!(reg.retain_unconfirmed_gpfifo_va(other_id, va, 0x1000));
        }

        // GPU enters removal, then rebinds under the same UUID with a new gpu_id=20 before
        // the old binding (gpu_id=10) finishes quiescing.
        reg.mark_gpu_removing(&uuid);
        reg.register_live_legacy_gpu(
            20,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x2000,
            0xbb00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        assert_eq!(reg.gpu_id_by_uuid(&uuid), Some(20));

        // While old gpu_id=10 is still unquiesced, its pool stays protected and the full table
        // cannot hand out a slot to gpu_id=20 yet.
        assert_eq!(reg.alloc_internal_gpu_va(20, 0x1000, 0x1000), None);
        let mut pool_ids = [0u32; MAX_UVM_GPUS];
        let n_ids = reg.gpfifo_pool_gpu_ids_for_uuid(&uuid, &mut pool_ids);
        assert_eq!(&pool_ids[..n_ids], &[10]);

        // Once old gpu_id=10 confirms quiescence (while rebound gpu_id=20 is NOT quiesced),
        // purging retired pools for `uuid` reclaims gpu_id=10's pool slot without touching
        // unrelated GPUs, allowing gpu_id=20 to allocate cleanly.
        assert_eq!(
            reg.purge_retired_gpfifo_pools_for_uuid(&uuid, |gid| gid == 10),
            1
        );
        assert!(reg.gpfifo_pool(10).is_none());
        let va20 = reg.alloc_internal_gpu_va(20, 0x1000, 0x1000).unwrap();
        assert_eq!(va20, GPFIFO_VA_BASE);
        assert!(reg.free_internal_gpu_va(20, va20, 0x1000));
        assert!(reg.gpfifo_pool(20).is_none());
    }

    #[test]
    fn purge_uuid_quiesced_bindings_requires_every_retired_gpu_id_quiesced() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x77u8; 16];
        let gm107 = crate::gpu::legacy_hal::chip::profile_for_chip(
            crate::gpu::legacy_hal::chip::ChipId::Gm107,
        );
        reg.register_live_legacy_gpu(
            10,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        let va10 = reg.alloc_internal_gpu_va(10, 0x1000, 0x1000).unwrap();
        assert!(reg.retain_unconfirmed_gpfifo_va(10, va10, 0x1000));

        // Rebind same UUID to gpu_id=20 while retired gpu_id=10 still has an unconfirmed GPFIFO VA.
        reg.mark_gpu_removing(&uuid);
        reg.register_live_legacy_gpu(
            20,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x2000,
            0xbb00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        let va20 = reg.alloc_internal_gpu_va(20, 0x1000, 0x1000).unwrap();
        assert!(reg.retain_unconfirmed_gpfifo_va(20, va20, 0x1000));

        // When current gpu_id=20 is quiesced but retired gpu_id=10 is NOT quiesced:
        // - gpu_id=20 IS still purged;
        // - gpu_id=10 remains protected;
        // - aggregate result MUST be `false` so UUID-tagged bridge backing is not freed early.
        let mut visited = [0u32; 4];
        let mut n_visited = 0usize;
        let all_ok = reg.purge_uuid_quiesced_bindings(&uuid, |iface, gid| {
            visited[n_visited] = gid;
            n_visited += 1;
            if gid == 20 {
                let _ = iface.purge_unconfirmed_gpfifo_vas(gid);
                true
            } else {
                false
            }
        });
        assert!(!all_ok);
        assert_eq!(&visited[..n_visited], &[10, 20]);
        assert!(reg.gpfifo_pool(20).is_none());
        assert!(reg.gpfifo_pool(10).is_some());

        // Once retired gpu_id=10 also confirms quiescence, aggregate result becomes `true`.
        n_visited = 0;
        let all_ok = reg.purge_uuid_quiesced_bindings(&uuid, |iface, gid| {
            visited[n_visited] = gid;
            n_visited += 1;
            let _ = iface.purge_unconfirmed_gpfifo_vas(gid);
            true
        });
        assert!(all_ok);
        assert_eq!(&visited[..n_visited], &[10, 20]);
        assert!(reg.gpfifo_pool(10).is_none());
    }

    #[test]
    fn teardown_failed_channel_without_gpfifo_blocks_uuid_purge_after_tsg_destroy() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x88u8; 16];
        let gm107 = crate::gpu::legacy_hal::chip::profile_for_chip(
            crate::gpu::legacy_hal::chip::ChipId::Gm107,
        );
        reg.register_live_legacy_gpu(
            10,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x10_0000_0000, false)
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
                    num_gp_fifo_entries: 16,
                    gp_fifo_loc: 0,
                    gp_put_loc: 0,
                },
            )
            .unwrap();
        // Bind hardware channel WITHOUT allocating any GPFIFO VA extent.
        assert!(reg
            .channel_set_hw(ch, 10, 0, 32, 0x3000_0000, 0x3001_0000)
            .is_some());
        assert!(reg.gpfifo_pool(10).is_none());
        reg.channel_mark_teardown_failed(ch);

        // Destroying the TSG removes the TSG slot and zeroes c.tsg_handle.
        assert_eq!(reg.tsg_destroy(tsg), NvStatus::OK);
        assert_eq!(reg.tsg_gpu_uuid(tsg), None);

        // Rebind same UUID to gpu_id=20 while old gpu_id=10 is still unquiesced.
        reg.mark_gpu_removing(&uuid);
        reg.register_live_legacy_gpu(
            20,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x2000,
            0xbb00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();

        let mut visited = [0u32; 4];
        let mut n_visited = 0usize;
        let all_ok = reg.purge_uuid_quiesced_bindings(&uuid, |_iface, gid| {
            visited[n_visited] = gid;
            n_visited += 1;
            gid == 20
        });
        assert!(!all_ok);
        assert_eq!(&visited[..n_visited], &[10, 20]);

        // Once old gpu_id=10 confirms quiescence and purges its failed channel, purge succeeds.
        n_visited = 0;
        let all_ok = reg.purge_uuid_quiesced_bindings(&uuid, |iface, gid| {
            visited[n_visited] = gid;
            n_visited += 1;
            let mut insts = [0u64; 4];
            let _ = iface.purge_teardown_failed_channels(gid, &mut insts);
            true
        });
        assert!(all_ok);
        assert_eq!(&visited[..n_visited], &[10, 20]);
        assert!(!reg.has_teardown_failed_channel_on_gpu(10));
    }

    #[test]
    fn free_pending_alloc_blocks_uuid_purge_after_va_space_destroy() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x99u8; 16];
        let gm107 = crate::gpu::legacy_hal::chip::profile_for_chip(
            crate::gpu::legacy_hal::chip::ChipId::Gm107,
        );
        reg.register_live_legacy_gpu(
            10,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        let (s, _) = reg.session_create().unwrap();
        let d = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(d, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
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
        let va_pending = reg.memory_alloc_sys(vas, 0x1000, &mut info).unwrap();
        reg.set_alloc_hw_mapped(vas, va_pending, 10, 0x5000_0000, 0x5001_0000, 1);
        reg.mark_alloc_free_pending(vas, va_pending);

        // Destroying the VA space removes its record while leaving the free_pending alloc intact.
        assert_eq!(reg.address_space_destroy(vas), NvStatus::OK);
        assert_eq!(reg.vas_gpu_uuid(vas), None);

        // Rebind same UUID to gpu_id=20 while old gpu_id=10 is still unquiesced.
        reg.mark_gpu_removing(&uuid);
        reg.register_live_legacy_gpu(
            20,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x2000,
            0xbb00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();

        let mut visited = [0u32; 4];
        let mut n_visited = 0usize;
        let all_ok = reg.purge_uuid_quiesced_bindings(&uuid, |_iface, gid| {
            visited[n_visited] = gid;
            n_visited += 1;
            gid == 20
        });
        assert!(!all_ok);
        assert_eq!(&visited[..n_visited], &[10, 20]);

        // Once old gpu_id=10 confirms quiescence and purges its free_pending alloc, purge succeeds.
        n_visited = 0;
        let all_ok = reg.purge_uuid_quiesced_bindings(&uuid, |iface, gid| {
            visited[n_visited] = gid;
            n_visited += 1;
            let _ = iface.purge_quiesced_hw_allocs(gid);
            true
        });
        assert!(all_ok);
        assert_eq!(&visited[..n_visited], &[10, 20]);
        assert!(reg.alloc_hw_mapping(vas, va_pending).is_none());
    }

    #[test]
    fn failed_channels_on_one_gpu_do_not_exhaust_channel_admission_on_another() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid_a = [0xa1u8; 16];
        let uuid_b = [0xb2u8; 16];
        let gm107 = crate::gpu::legacy_hal::chip::profile_for_chip(
            crate::gpu::legacy_hal::chip::ChipId::Gm107,
        );
        reg.register_live_legacy_gpu(
            10,
            gm107,
            uuid_a,
            2 * 1024 * 1024 * 1024,
            false,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        reg.register_live_legacy_gpu(
            20,
            gm107,
            uuid_b,
            2 * 1024 * 1024 * 1024,
            false,
            0x2000,
            0xbb00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();

        let (s, _) = reg.session_create().unwrap();
        let dev_a = reg.device_create(s, &uuid_a).unwrap();
        let dev_b = reg.device_create(s, &uuid_b).unwrap();
        let (vas_a, _) = reg
            .address_space_create(dev_a, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
        let (vas_b, _) = reg
            .address_space_create(dev_b, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
        let tsg_a = reg
            .tsg_allocate(
                vas_a,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let tsg_b = reg
            .tsg_allocate(
                vas_b,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let ch_params = UvmGpuChannelAllocParams {
            num_gp_fifo_entries: 64,
            gp_fifo_loc: 1,
            gp_put_loc: 1,
        };

        // Saturate all 256 channel slots on GPU A and fail teardown on every one of them.
        let mut failed_a = [0u64; MAX_UVM_CHANNELS];
        for (i, slot) in failed_a.iter_mut().enumerate() {
            let ch = reg.channel_allocate(tsg_a, ch_params).unwrap();
            let chid = reg
                .channel_set_hw(
                    ch,
                    10,
                    6,
                    32,
                    0x4000_0000 + (i as u64) * 0x1000,
                    0x4100_0000,
                )
                .unwrap();
            assert_eq!(chid, (64 + i) as u16);
            reg.channel_mark_teardown_failed(ch);
            *slot = ch;
        }
        // Destroy TSG A: all 256 failed channels stay detached and reserved on GPU A.
        assert_eq!(reg.tsg_destroy(tsg_a), NvStatus::OK);
        assert!(reg.has_teardown_failed_channel_on_gpu(10));
        assert!(!reg.has_teardown_failed_channel_on_gpu(20));
        assert!(reg.channel_exists(failed_a[0]));
        assert!(reg.channel_exists(failed_a[MAX_UVM_CHANNELS - 1]));

        // GPU A cannot allocate new channels while all 256 of its hw_chids remain uncertain.
        let tsg_a2 = reg
            .tsg_allocate(
                vas_a,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        assert_eq!(
            reg.channel_allocate(tsg_a2, ch_params),
            Err(NV_ERR_INSUFFICIENT_RESOURCES)
        );

        // GPU B is completely isolated and can allocate all 256 live channels cleanly.
        let mut live_b = [0u64; MAX_UVM_CHANNELS];
        for (i, slot) in live_b.iter_mut().enumerate() {
            let ch = reg.channel_allocate(tsg_b, ch_params).unwrap();
            let chid = reg
                .channel_set_hw(
                    ch,
                    20,
                    6,
                    33,
                    0x5000_0000 + (i as u64) * 0x1000,
                    0x5100_0000,
                )
                .unwrap();
            assert_eq!(chid, (64 + i) as u16);
            *slot = ch;
        }
        // Free one channel on GPU B and confirm GPU A STILL cannot steal its uncertain hw_chid.
        assert_eq!(reg.channel_destroy(live_b[0]), NvStatus::OK);
        assert_eq!(
            reg.channel_allocate(tsg_a2, ch_params),
            Err(NV_ERR_INSUFFICIENT_RESOURCES)
        );

        // Quiescence purge on GPU A reclaims all 256 failed channels and allows GPU A to allocate.
        let mut insts = [0u64; MAX_UVM_CHANNELS];
        assert_eq!(
            reg.purge_teardown_failed_channels(10, &mut insts),
            MAX_UVM_CHANNELS
        );
        assert!(!reg.has_teardown_failed_channel_on_gpu(10));
        assert!(!reg.channel_exists(failed_a[0]));
        let ch_a_recovered = reg.channel_allocate(tsg_a2, ch_params).unwrap();
        assert_eq!(reg.channel_hw_chid(ch_a_recovered), Some(64));
    }

    #[test]
    fn va_space_cleanup_roots_stay_pinned_to_creation_binding_across_rebind() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x77u8; 16];
        let gm107 = crate::gpu::legacy_hal::chip::profile_for_chip(
            crate::gpu::legacy_hal::chip::ChipId::Gm107,
        );
        reg.register_live_legacy_gpu(
            10,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();

        let (s, _) = reg.session_create().unwrap();
        let dev = reg.device_create(s, &uuid).unwrap();
        let (vas1, _) = reg
            .address_space_create(dev, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas1, 0x1110_0000, 0x1111_0000);

        // Unbind and rebind the exact same UUID under a new gpu_id = 20.
        reg.mark_gpu_removing(&uuid);
        reg.register_live_legacy_gpu(
            20,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x2000,
            0xbb00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();

        // Create a second VA space on the same device handle after rebind: records gpu_id = 20.
        let (vas2, _) = reg
            .address_space_create(dev, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas2, 0x2220_0000, 0x2221_0000);

        // Root-use checks attribute vas1's root to binding 10 and vas2's root to binding 20.
        assert!(reg.any_vas_uses_root(10, 0x1110_0000));
        assert!(!reg.any_vas_uses_root(20, 0x1110_0000));
        assert!(reg.any_vas_uses_root(20, 0x2220_0000));
        assert!(!reg.any_vas_uses_root(10, 0x2220_0000));

        // Single-VAS cleanup collector preserves each VA space's creation-time gpu_id.
        let r1 = reg.vas_roots_for_cleanup(vas1).unwrap();
        assert_eq!(r1.gpu_id, 10);
        assert_eq!(r1.hw_root, 0x1110_0000);
        let r2 = reg.vas_roots_for_cleanup(vas2).unwrap();
        assert_eq!(r2.gpu_id, 20);
        assert_eq!(r2.hw_root, 0x2220_0000);

        // Device and session cleanup collectors both preserve per-VAS gpu_id attribution.
        let empty_root = VasCleanupRoots {
            gpu_id: 0,
            hw_root: 0,
            committed_root: 0,
            rm_root: 0,
            last_vram_pde3: 0,
            engine_owned_root: 0,
        };
        let mut dev_roots = [empty_root; 4];
        assert_eq!(reg.collect_device_vas_roots(dev, &mut dev_roots), 2);
        assert_eq!(dev_roots[0].gpu_id, 10);
        assert_eq!(dev_roots[0].hw_root, 0x1110_0000);
        assert_eq!(dev_roots[1].gpu_id, 20);
        assert_eq!(dev_roots[1].hw_root, 0x2220_0000);

        let mut sess_roots = [empty_root; 4];
        assert_eq!(reg.collect_session_vas_roots(s, &mut sess_roots), 2);
        assert_eq!(sess_roots[0].gpu_id, 10);
        assert_eq!(sess_roots[1].gpu_id, 20);

        // Even after another rebind to gpu_id = 30, vas1 and vas2 retain their creation bindings.
        reg.mark_gpu_removing(&uuid);
        reg.register_live_legacy_gpu(
            30,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x3000,
            0xcc00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        assert_eq!(reg.vas_roots_for_cleanup(vas1).unwrap().gpu_id, 10);
        assert_eq!(reg.vas_roots_for_cleanup(vas2).unwrap().gpu_id, 20);
        assert_eq!(reg.collect_device_vas_roots(dev, &mut dev_roots), 2);
        assert_eq!(dev_roots[0].gpu_id, 10);
        assert_eq!(dev_roots[1].gpu_id, 20);
    }

    #[test]
    fn channel_allocate_rejects_removing_and_pre_rebind_tsgs_while_preserving_cleanup_identity() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x99u8; 16];
        let gm107 = crate::gpu::legacy_hal::chip::profile_for_chip(
            crate::gpu::legacy_hal::chip::ChipId::Gm107,
        );
        reg.register_live_legacy_gpu(
            10,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();

        let (s, _) = reg.session_create().unwrap();
        let dev = reg.device_create(s, &uuid).unwrap();
        let (vas1, _) = reg
            .address_space_create(dev, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas1, 0x1110_0000, 0x1111_0000);
        let tsg1 = reg
            .tsg_allocate(
                vas1,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let ch_params = UvmGpuChannelAllocParams {
            num_gp_fifo_entries: 128,
            gp_fifo_loc: 0,
            gp_put_loc: 0,
        };
        // Live binding before removal admits channel allocation.
        let ch0 = reg.channel_allocate(tsg1, ch_params).unwrap();
        assert_eq!(reg.channel_destroy(ch0), NvStatus::OK);

        // 1. Entering removal rejects channel_allocate on tsg1 (same error as device_create).
        reg.mark_gpu_removing(&uuid);
        assert_eq!(
            reg.channel_allocate(tsg1, ch_params),
            Err(NV_ERR_GPU_UUID_NOT_FOUND)
        );

        // 2. Rebinding the same UUID with the SAME numeric gpu_id (10 -> 10) and a new BAR0
        //    mapping advances bind_epoch: pre-rebind vas1/tsg1 MUST remain rejected (proving
        //    admission checks bind_epoch rather than gpu_id), while a post-rebind VAS+TSG succeeds.
        reg.register_live_legacy_gpu(
            10,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x1800,
            0xab00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            reg.channel_allocate(tsg1, ch_params),
            Err(NV_ERR_GPU_UUID_NOT_FOUND)
        );
        let tsg1_same_id_late = reg
            .tsg_allocate(
                vas1,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        assert_eq!(
            reg.channel_allocate(tsg1_same_id_late, ch_params),
            Err(NV_ERR_GPU_UUID_NOT_FOUND)
        );
        let (vas_same_id, _) = reg
            .address_space_create(dev, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas_same_id, 0x1880_0000, 0x1881_0000);
        let tsg_same_id = reg
            .tsg_allocate(
                vas_same_id,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let ch_same_id = reg.channel_allocate(tsg_same_id, ch_params).unwrap();
        assert_eq!(reg.channel_destroy(ch_same_id), NvStatus::OK);

        // 3. Rebinding the same UUID to a different numeric gpu_id (10 -> 20) advances
        //    bind_epoch again: all earlier TSGs remain rejected, post-rebind vas2/tsg2
        //    succeeds, and vas1 retains its creation-time gpu_id for cleanup attribution.
        reg.mark_gpu_removing(&uuid);
        reg.register_live_legacy_gpu(
            20,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x2000,
            0xbb00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            reg.channel_allocate(tsg1, ch_params),
            Err(NV_ERR_GPU_UUID_NOT_FOUND)
        );
        assert_eq!(
            reg.channel_allocate(tsg_same_id, ch_params),
            Err(NV_ERR_GPU_UUID_NOT_FOUND)
        );
        // Even a fresh TSG on stale pre-rebind vas1 must be rejected by channel_allocate.
        let tsg1_late = reg
            .tsg_allocate(
                vas1,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        assert_eq!(
            reg.channel_allocate(tsg1_late, ch_params),
            Err(NV_ERR_GPU_UUID_NOT_FOUND)
        );

        // Post-rebind VAS + TSG succeeds on the current bind epoch.
        let (vas2, _) = reg
            .address_space_create(dev, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();
        reg.set_vas_hw_pdb(vas2, 0x2220_0000, 0x2221_0000);
        let tsg2 = reg
            .tsg_allocate(
                vas2,
                UvmGpuTsgAllocParams {
                    engine_type: 1,
                    engine_index: 0,
                },
            )
            .unwrap();
        let ch2 = reg.channel_allocate(tsg2, ch_params).unwrap();
        assert_eq!(reg.channel_destroy(ch2), NvStatus::OK);

        // Pre-rebind vas1 still reports creation-time gpu_id=10 for cleanup collectors.
        assert_eq!(reg.vas_roots_for_cleanup(vas1).unwrap().gpu_id, 10);
        assert_eq!(reg.vas_roots_for_cleanup(vas2).unwrap().gpu_id, 20);
        assert!(reg.any_vas_uses_root(10, 0x1110_0000));
        assert!(!reg.any_vas_uses_root(20, 0x1110_0000));
    }

    #[test]
    fn finish_retain_channel_lookup_propagates_clone_errors_and_releases_handle() {
        let mut reg = UvmInterfaceRegistry::new(false, false);
        let uuid = [0x44u8; 16];
        let gm107 = crate::gpu::legacy_hal::chip::profile_for_chip(
            crate::gpu::legacy_hal::chip::ChipId::Gm107,
        );
        reg.register_live_legacy_gpu(
            1,
            gm107,
            uuid,
            2 * 1024 * 1024 * 1024,
            false,
            0x1000,
            0xaa00_0000,
            0,
            0,
            None,
            None,
        )
        .unwrap();
        let (s, _) = reg.session_create().unwrap();
        let dev = reg.device_create(s, &uuid).unwrap();
        let (vas, _) = reg
            .address_space_create(dev, 0x1000_0000, 0x10_0000_0000, false)
            .unwrap();

        // Context-clone failures (INVALID_STATE from PRAMIN error, NO_MEMORY, or 0x65 timeout)
        // must release the provisional retained handle and return the error status.
        for err in [
            crate::rmapi::status::INVALID_STATE,
            crate::rmapi::status::NO_MEMORY,
            NvStatus(0x65),
        ] {
            let h = reg.retain_channel(vas, 0xc1, 0x10).unwrap();
            assert_eq!(
                reg.finish_retain_channel_lookup(h, RetainedChannelLookup::ContextCloneError(err)),
                Err(err)
            );
            assert!(reg.retained_channel_info(h).is_none());
            assert_eq!(reg.release_channel(h), NV_ERR_INVALID_OBJECT_HANDLE);
        }

        // Missing RM lookup preserves existing behavior: keeps handle retained and returns None.
        for missing in [
            crate::rmapi::status::INVALID_CHANNEL,
            crate::rmapi::status::INVALID_STATE,
        ] {
            let h = reg.retain_channel(vas, 0xc1, 0x11).unwrap();
            assert_eq!(
                reg.finish_retain_channel_lookup(h, RetainedChannelLookup::Missing(missing)),
                Ok(None)
            );
            assert_eq!(reg.retained_channel_info(h), Some((vas, 0xc1, 0x11)));
            assert_eq!(reg.release_channel(h), NvStatus::OK);
        }

        // Successful lookup keeps handle retained and returns exact hardware channel metadata.
        let h = reg.retain_channel(vas, 0xc1, 0x12).unwrap();
        assert_eq!(
            reg.finish_retain_channel_lookup(
                h,
                RetainedChannelLookup::Found {
                    runlist_id: 0,
                    group_id: 3,
                    chid: 7,
                    inst_addr: 0x1234_0000,
                    ctx_vram: 0x5678_0000,
                    ctx_size: 0x2_0000,
                }
            ),
            Ok(Some((0, 3, 7, 0x1234_0000, 0x5678_0000, 0x2_0000)))
        );
        assert_eq!(reg.retained_channel_info(h), Some((vas, 0xc1, 0x12)));
        assert_eq!(reg.release_channel(h), NvStatus::OK);
    }
}
