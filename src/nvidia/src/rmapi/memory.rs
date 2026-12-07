//! Memory objects of the RM API: `NV01_MEMORY_LOCAL_USER` (0x40, video memory),
//! `NV01_MEMORY_SYSTEM` (0x3e), `NV50_MEMORY_VIRTUAL` (0x50a0) and
//! `NV01_MEMORY_SYSTEM_OS_DESCRIPTOR` (0x71), with the CPU-mapping escapes.
//!
//! CPU-side state only. Every rule was observed by executing the original (580.178.04) on a
//! GV100 object that carries the original's own framebuffer heap and physical memory
//! allocator (`tools/check_rmapi_memory_binary.py`, record
//! `target/rmapi/original-rmapi-memory.txt`, replayed without a mask by
//! `rmapi::memory_tests`); the structure follows the matching public source
//! (`video_mem.c`, `system_mem.c`, `virtual_mem.c`, `standard_mem.c`, `mem_mgr_gm107.c`,
//! `phys_mem_allocator`, `eheap_old.c`, `osapi.c`), distilled in
//! `analysis/closed-driver-580/rmapi-memory-constructor-spec.md`.
//!
//! | original | here |
//! |---|---|
//! | `stdmemValidateParams` | [`validate`] |
//! | `memmgrDeterminePageSize` (`_nv043861rm`) for a client request | [`page_size`] |
//! | `memmgrAllocDetermineAlignment_GM107` (`_nv043790rm`) | [`alignment`] |
//! | `vidmemConstruct` `_nv060578rm` -> `pmaAllocatePages` `_nv051433rm` | [`video`], [`first_fit`] |
//! | `sysmemConstruct` `_nv058782rm` | [`system`] |
//! | `virtmemConstruct` `_nv060585rm` -> `gvaspaceAlloc` -> `eheapAlloc` | [`virtual_memory`], [`heap_fit`] |
//! | `RmAllocOsDescriptor` (escape 0x27, class 0x71) | [`os_descriptor`] |
//! | `memMap`, `rm_create_mmap_context` `_nv054155rm` | [`map_rules`], [`Mapping`] |
//!
//! Where the original reaches the operating system or the GPU, this module stops at
//! [`OsMemory`]. What is not established is answered NOT_SUPPORTED and listed in the
//! implementation notes (section 10): explicitly non-contiguous video memory and the
//! non-contiguous fallback, CPU mappings of video memory (BAR1), requests with compression
//! or depth attributes.
use crate::rmapi::slab::{DefaultAlloc, DynVec, HandleIndex, RmAlloc, Slab};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const CLASS_VIDEO: u32 = 0x40;
pub const CLASS_LOCAL_PRIVILEGED: u32 = 0x3f;
/// The only BAR0 window a non-admin `NV01_MEMORY_LOCAL_PRIVILEGED` client may map:
/// the 64 KiB register-compatibility area the stock GL driver reads during
/// `eglCreateContext`. The object itself still reports the full BAR0 limit.
pub const LOCAL_PRIVILEGED_COMPAT_BYTES: u64 = 0x1_0000;
pub const CLASS_SYSTEM: u32 = 0x3e;
pub const CLASS_VIRTUAL: u32 = 0x50a0;
pub const CLASS_OS_DESCRIPTOR: u32 = 0x71;
/// 0xc361 `VOLTA_USERMODE_A` (`_nv059710rm`): a 64 KiB write-only BAR0 doorbell region.
///
/// The base is a property of the GPU, not of the class: `0x81_0000` when the GPU is not
/// GSP-RM, `0xbb_0000` (`NV_VIRTUAL_FUNCTION` + 0x30000) when it is (Turing-Blackwell).
/// `0xc361`, `0xc461`, `0xc561` and `0xc661` all take the same base on a given part, so
/// the class id does not select the window; `gpu.rs`'s `memory::CLASS_USERMODE` arm
/// registers it and is the authority over this comment.
///
/// The in-window address, access width and value semantics are not documented here.
pub const CLASS_USERMODE: u32 = 0xc361;
/// 0xc461 `TURING_USERMODE_A` / 0xc661 `HOPPER_USERMODE_A`: BAR0+0xbb0000 (64 KiB).
pub const CLASS_TURING_USERMODE: u32 = 0xc461;
pub const CLASS_HOPPER_USERMODE: u32 = 0xc661;
/// 0x90e6 `GF100_SUBDEVICE_MASTER`: BAR0+0 (4 KiB read-only PMC page; `_nv029257rm`).
pub const CLASS_SUBDEVICE_MASTER: u32 = 0x90e6;
/// 0xde `RM_USER_SHARED_DATA`: shared-data sysmem page (`gpushareddataConstruct_IMPL`).
pub const CLASS_USER_SHARED_DATA: u32 = 0xde;
/// `NV_MEMORY_ALLOCATION_PARAMS`.
pub const PARAMS: usize = 128;
/// `NV_OS_DESC_MEMORY_ALLOCATION_PARAMS`.
pub const OS_DESCRIPTOR_PARAMS: usize = 40;
/// 0xd01 `NV0000_CTRL_CMD_CLIENT_GET_ADDR_SPACE_TYPE` (12 bytes: handle, flags, type).
pub const CMD_ADDR_SPACE_TYPE: u32 = 0xd01;
/// 0x90e60101 `NV90E6_CTRL_CMD_MASTER_GET_ERROR_INTR_OFFSET_MASK` (16 bytes; `_nv029304rm`).
pub const CMD_MASTER_ERROR_INTR: u32 = 0x90e6_0101;
pub const CMD_P2P_REGISTER_VIDMEM: u32 = 0x503c_0104;
pub const CMD_P2P_UNREGISTER_VIDMEM: u32 = 0x503c_0105;
/// 0x410110 `NV0041_CTRL_CMD_GET_SURFACE_INFO` (16 bytes + nested list; `_nv043653rm`).
pub const CMD_MEM_SURFACE_INFO: u32 = 0x0041_0110;
/// 0x410118 `NV0041_CTRL_CMD_GET_MEM_PAGE_SIZE` (8 bytes; `_nv043651rm`).
pub const CMD_MEM_PAGE_SIZE: u32 = 0x0041_0118;
pub const ADDR_SPACE_SYSMEM: u32 = 1;
pub const ADDR_SPACE_FBMEM: u32 = 2;
pub const ADDR_SPACE_REGMEM: u32 = 3;

pub const FLAG_GROWS_DOWN: u32 = 0x4;
pub const FLAG_HOST_PAGE: u32 = 0x8;
pub const FLAG_FIXED: u32 = 0x10;
pub const FLAG_ALIGNMENT_HINT: u32 = 0x80;
pub const FLAG_ALIGNMENT_FORCE: u32 = 0x100;
pub const FLAG_LAZY: u32 = 0x400;
pub const FLAG_REVERSE: u32 = 0x800;
pub const FLAG_MAP_NOT_REQUIRED: u32 = 0x8000;
pub const FLAG_USE_BEGIN_END: u32 = 0x2_0000;
pub const FLAG_TURBO_CIPHER: u32 = 0x4_0000;
pub const FLAG_VIRTUAL: u32 = 0x8_0000;
pub const FLAG_EXTERNALLY_MANAGED: u32 = 0x40_0000;
pub const FLAG_PROTECTED: u32 = 0x100_0000;
pub const FLAG_MAXIMIZE: u32 = 0x200_0000;
pub const FLAG_SPARSE: u32 = 0x400_0000;
pub const FLAG_KERNEL_PRIVILEGED: u32 = 0x800_0000;
pub const FLAG_PREFER_SYSMEM_PTES: u32 = 0x2000_0000;
pub const FLAG_WPR1: u32 = 0x4000_0000;
pub const FLAG_WPR2: u32 = 0x8000_0000;
/// Flags only a virtual allocation may carry (`NVOS32_ALLOC_FLAGS_VIRTUAL_ONLY` without the
/// two bits the prologue has already dealt with).
const VIRTUAL_ONLY: u32 =
    FLAG_LAZY | FLAG_EXTERNALLY_MANAGED | FLAG_SPARSE | FLAG_PREFER_SYSMEM_PTES;

pub const PAGE_4K: u64 = 0x1000;
pub const PAGE_64K: u64 = 0x1_0000;
pub const PAGE_2M: u64 = 0x20_0000;
const GIB4: u64 = 1 << 32;
/// Frame size of the physical memory allocator.
pub const FRAME: u64 = PAGE_64K;

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn quad(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn put(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn put_quad(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

/// The fields of `NV_MEMORY_ALLOCATION_PARAMS` the constructors read or write. The other
/// fields (width, height, pitch, ctagOffset, tag, numaNode) stay as sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    pub owner: u32,
    pub kind: u32,
    pub flags: u32,
    pub attr: u32,
    pub attr2: u32,
    pub format: u32,
    pub compression: u32,
    pub zcull: u32,
    pub range_lo: u64,
    pub range_hi: u64,
    pub size: u64,
    pub alignment: u64,
    pub offset: u64,
    pub limit: u64,
    pub address: u64,
    pub space: u32,
    pub internal: u32,
}

impl Params {
    pub fn read(block: &[u8]) -> Self {
        Self {
            owner: word(block, 0),
            kind: word(block, 4),
            flags: word(block, 8),
            attr: word(block, 24),
            attr2: word(block, 28),
            format: word(block, 32),
            compression: word(block, 36),
            zcull: word(block, 40),
            range_lo: quad(block, 48),
            range_hi: quad(block, 56),
            size: quad(block, 64),
            alignment: quad(block, 72),
            offset: quad(block, 80),
            limit: quad(block, 88),
            address: quad(block, 96),
            space: word(block, 108),
            internal: word(block, 112),
        }
    }
    pub fn write(&self, block: &mut [u8]) {
        put(block, 8, self.flags);
        put(block, 24, self.attr);
        put(block, 28, self.attr2);
        put(block, 32, self.format);
        put(block, 36, self.compression);
        put(block, 40, self.zcull);
        put_quad(block, 48, self.range_lo);
        put_quad(block, 56, self.range_hi);
        put_quad(block, 64, self.size);
        put_quad(block, 72, self.alignment);
        put_quad(block, 80, self.offset);
        put_quad(block, 88, self.limit);
        put_quad(block, 96, self.address);
    }
    fn page_attr(&self) -> u32 {
        self.attr >> 23 & 3
    }
    fn location(&self) -> u32 {
        self.attr >> 25 & 3
    }
    fn physicality(&self) -> u32 {
        self.attr >> 27 & 3
    }
    pub fn coherency(&self) -> u32 {
        self.attr >> 29
    }
    fn set_physicality(&mut self, value: u32) {
        self.attr = self.attr & !(3 << 27) | value << 27;
    }
    fn set_location(&mut self, value: u32) {
        self.attr = self.attr & !(3 << 25) | value << 25;
    }
}

/// `stdmemValidateParams` for a caller below kernel privilege. The edits it makes before a
/// failing check stay in the block the caller gets back.
pub fn validate(params: &mut Params) -> Result<(), NvStatus> {
    if params.internal != 0 || params.size == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    params.flags = (params.flags | FLAG_MAP_NOT_REQUIRED) & !FLAG_MAXIMIZE;
    params.address = 0;
    if params.owner == 0
        || params.owner == u32::MAX
        || (0xdeaf_0000..=0xdeaf_0003).contains(&params.owner)
    {
        return Err(status::INVALID_OWNER);
    }
    // Page offlining off (attr2 bit 19) is for kernel callers.
    if params.attr2 & 0x8_0000 != 0 {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    // VIDEO, CURSOR and PRIMARY surfaces are isochronous.
    if matches!(params.kind, 3 | 5 | 8) {
        params.attr2 |= 0x4_0000;
    }
    if params.flags & FLAG_USE_BEGIN_END == 0 && (params.range_lo != 0 || params.range_hi != 0) {
        return Err(status::INVALID_ARGUMENT);
    }
    if params.flags & FLAG_TURBO_CIPHER != 0 && params.location() == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    // Sub-heap allocations (attr2 bit 27).
    if params.attr2 & 0x800_0000 != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    if params.flags & FLAG_SPARSE != 0 && params.flags & FLAG_VIRTUAL != 0 {
        params.flags &= !FLAG_LAZY;
    }
    Ok(())
}

/// Where the memory of a request lives, as `memmgrAllocResources` classifies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Framebuffer,
    System,
    Virtual,
}

/// `memmgrDeterminePageSize` for an RM API client on a GV100 (2 MiB pages supported, big
/// page 64 KiB), with its write-back into the attributes. 0 means no usable page size.
pub fn page_size(space: Space, size: u64, format: u32, attr: &mut u32, attr2: &mut u32) -> u64 {
    let _ = format;
    let page = match *attr >> 23 & 3 {
        1 => PAGE_4K,
        2 => PAGE_64K,
        3 => match *attr2 >> 20 & 3 {
            0 | 1 => PAGE_2M,
            _ => return 0,
        },
        _ => match space {
            Space::System => PAGE_4K,
            _ if size >= PAGE_2M => PAGE_2M,
            _ => PAGE_64K,
        },
    };
    let field = match page {
        PAGE_4K => 1,
        PAGE_64K => 2,
        _ => 3,
    };
    *attr = *attr & !(3 << 23) | field << 23;
    if page == PAGE_2M {
        *attr2 = *attr2 & !(3 << 20) | 1 << 20;
    }
    page
}

/// `memmgrAllocDetermineAlignment_GM107`: rounds `size` up to the page of the attributes
/// and returns the alignment of the request (`requested` is 0x1000 unless the request has
/// one of the two alignment flags). Compression is not modelled (COMPR is NONE here).
pub fn alignment(size: &mut u64, requested: u64, flags: u32, attr: u32) -> Result<u64, NvStatus> {
    let page = match attr >> 23 & 3 {
        1 => PAGE_4K,
        2 => PAGE_64K,
        3 => PAGE_2M,
        _ => return Err(status::INVALID_ARGUMENT),
    };
    // A request with compression (COMPR, attr 13:12) is aligned to the compression page
    // (64 KiB) at least.
    let page = if attr >> 12 & 3 != 0 {
        page.max(PAGE_64K)
    } else {
        page
    };
    let rounded = |size: u64| size.wrapping_add(page - 1) & !(page - 1);
    let usable = requested != 0
        && ((requested > page - 1 && requested.is_multiple_of(page))
            || (requested <= page && page % requested == 0));
    if usable {
        *size = rounded(*size);
        return Ok(requested.max(page));
    }
    if requested != 0 && flags & FLAG_ALIGNMENT_FORCE != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    *size = rounded(*size);
    Ok(page)
}

fn requested_alignment(params: &Params) -> u64 {
    if params.flags & (FLAG_ALIGNMENT_HINT | FLAG_ALIGNMENT_FORCE) != 0 {
        params.alignment
    } else {
        PAGE_4K
    }
}

/// The attribute work of `memmgrAllocResources` and `memmgrAllocHal_GM107` for a request
/// without compression: type range, LOCATION and page-size write-back, alignment, the
/// GPU-cacheable default and the ZBC preference. Returns (page size, alignment).
fn resources_for_arch(
    params: &mut Params,
    space: Space,
    turing_plus: bool,
    backing_is_system: bool,
) -> Result<(u64, u64), NvStatus> {
    // On pre-Turing (GV100), a depth surface (type 1) needs a valid depth bit-width
    // (`NVOS32_ATTR_DEPTH` in 1..=6, rejecting UNKNOWN=0 and invalid encoding 7; Z24S8 is 4).
    // On Turing+ (`memmgrChooseKindZ_TU102`), depth (1) and stencil (16) select a Turing Z/S PTE
    // kind from `NVOS32_ATTR_{DEPTH,Z_TYPE,ZS_PACKING}`.
    if params.kind > 17 || (!turing_plus && params.kind == 1 && !matches!(params.attr & 0x7, 1..=6))
    {
        return Err(status::INVALID_ARGUMENT);
    }
    match space {
        Space::Virtual => params.set_location(3),
        // PCI and ANY become PCI, or VIDMEM for what is allocated as framebuffer memory;
        // the third value (2) stays as sent.
        Space::System if matches!(params.location(), 1 | 3) => params.set_location(1),
        Space::Framebuffer if matches!(params.location(), 1 | 3) => params.set_location(0),
        _ => {}
    }
    let page = page_size(
        space,
        params.size,
        params.format,
        &mut params.attr,
        &mut params.attr2,
    );
    if page == 0 {
        return Err(status::INVALID_STATE);
    }
    let mut size = params.size;
    let align = alignment(
        &mut size,
        requested_alignment(params),
        params.flags,
        params.attr,
    )?;
    // A size that wraps when it is rounded up to the page.
    if size == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    params.size = size;
    // memmgrAllocHal_GM107. ZCULL (attr 11:10) REQUIRED and SHARED are refused.
    if params.attr >> 10 & 1 != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    if params.attr2 >> 2 & 3 == 0 {
        let cacheable = if space == Space::System { 2 } else { 1 };
        params.attr2 |= cacheable << 2;
    }
    // System memory (including FLAG_PROTECTED sysmem normalized via Space::Framebuffer)
    // cannot be compressed: REQUIRED (1) is refused.
    let compr_req = (params.attr >> 12) & 3;
    if (space == Space::System || backing_is_system) && compr_req == 1 {
        return Err(status::NOT_SUPPORTED);
    }
    // Turing+ (`memmgrAllocHal_GM107` + `memmgrChooseKind_TU102` + `kmemsysAllocComprResources_KERNEL`):
    // 1:1 physical-address CBC compression is backed by GSP-RM for non-4 KiB FB/Virtual surfaces.
    let effective_compr =
        if turing_plus && !backing_is_system && space != Space::System && compr_req != 0 {
            if page == PAGE_4K {
                if compr_req == 1 {
                    return Err(status::NOT_SUPPORTED);
                }
                0
            } else {
                compr_req
            }
        } else {
            0
        };
    // GV100 uses PITCH (0) or GENERIC_16BX2 (0xfe) with BLOCK_LINEAR (attr bit 17).
    // Turing+ (`memmgrChooseKind_TU102` / `memmgrChooseKindZ_TU102` / `memmgrChooseKindCompressZ_TU102`)
    // selects uncompressed or compressible Z/S kinds for DEPTH (1) / STENCIL (16) and
    // GENERIC_MEMORY (0x06) / GENERIC_MEMORY_COMPRESSIBLE (0x08) / DISABLE_PLC (0x09) otherwise.
    params.format = if turing_plus && matches!(params.kind, 1 | 16) {
        let depth = params.attr & 7;
        if params.kind == 1 && depth == 0 {
            return Err(status::INVALID_ARGUMENT);
        }
        let zformat = (params.attr >> 18) & 1;
        let zspacking = (params.attr >> 19) & 7;
        if effective_compr != 0 {
            if zspacking == 0 && depth == 1 {
                0x0a // NV_MMU_PTE_KIND_S8_COMPRESSIBLE_DISABLE_PLC
            } else if zformat == 0 {
                match zspacking {
                    7 => 0x0b,     // NV_MMU_PTE_KIND_Z16_COMPRESSIBLE_DISABLE_PLC
                    1 | 4 => 0x0c, // NV_MMU_PTE_KIND_S8Z24_COMPRESSIBLE_DISABLE_PLC
                    0 | 3 => 0x0e, // NV_MMU_PTE_KIND_Z24S8_COMPRESSIBLE_DISABLE_PLC
                    _ => return Err(status::INVALID_ARGUMENT),
                }
            } else {
                match zspacking {
                    2 => 0x09, // NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC (Z32F)
                    5 => 0x0d, // NV_MMU_PTE_KIND_ZF32_X24S8_COMPRESSIBLE_DISABLE_PLC
                    _ => return Err(status::INVALID_ARGUMENT),
                }
            }
        } else if zspacking == 0 && depth == 1 {
            0x02 // NV_MMU_PTE_KIND_S8
        } else if zformat == 0 {
            match zspacking {
                7 => 0x01,     // NV_MMU_PTE_KIND_Z16
                1 | 4 => 0x03, // NV_MMU_PTE_KIND_S8Z24
                0 | 3 => 0x05, // NV_MMU_PTE_KIND_Z24S8
                _ => return Err(status::INVALID_ARGUMENT),
            }
        } else {
            match zspacking {
                2 => 0x06, // NV_MMU_PTE_KIND_GENERIC_MEMORY (Z32F)
                5 => 0x04, // NV_MMU_PTE_KIND_ZF32_X24S8
                _ => return Err(status::INVALID_ARGUMENT),
            }
        }
    } else if turing_plus && space != Space::System && !backing_is_system {
        match effective_compr {
            0 => 0x06, // NV_MMU_PTE_KIND_GENERIC_MEMORY
            3 => 0x09, // NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC
            _ => 0x08, // NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE
        }
    } else if params.attr & 0x2_0000 != 0 {
        0xfe
    } else {
        0
    };
    if effective_compr != 0 && space == Space::Framebuffer {
        // kmemsysAllocComprResources_KERNEL: granted compression returns COMPR_REQUIRED (1).
        params.attr = (params.attr & !(3 << 12)) | (1 << 12);
    } else if effective_compr == 1 && space == Space::Virtual {
        // Virtual allocations reserve VA space without physical backing or CBC comptags;
        // actual compression at map time is conditional on the mapped backing
        // (`virtual_mem.c:1264-1299`), so report COMPR_ANY (2) instead of COMPR_REQUIRED (1).
        params.attr = (params.attr & !(3 << 12)) | (2 << 12);
    } else if effective_compr == 0 {
        params.attr &= !(3 << 12);
    }
    // ZBC (`memmgrAllocHal_GM107`): compressible framebuffer surfaces prefer ZBC (2),
    // all other surfaces prefer no ZBC (1), unless ZBC_SKIP_ZBCREFCOUNT (attr2 bit 17) is set.
    if params.attr2 & 0x2_0000 == 0 {
        let zbc = if space == Space::Framebuffer && is_turing_compressible_kind(params.format as u8)
        {
            2 // NVOS32_ATTR2_ZBC_PREFER_ZBC
        } else {
            1 // NVOS32_ATTR2_ZBC_PREFER_NO_ZBC
        };
        params.attr2 = (params.attr2 & !3) | zbc;
    }
    params.zcull = 0;
    let align = if params.flags & FLAG_HOST_PAGE != 0 && space == Space::Framebuffer {
        align.max(PAGE_4K)
    } else {
        align
    };
    params.alignment = align;
    Ok((page, align))
}

/// One allocated range of an address heap, inclusive.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub base: u64,
    pub last: u64,
}

/// In-place O(N log N) heapsort of `Extent`s by `base` (zero recursion, zero extra stack,
/// zero `memcpy`/`memmove`).
fn sort_extents_by_base(extents: &mut [Extent]) {
    let n = extents.len();
    if n < 2 {
        return;
    }
    let sift_down = |a: &mut [Extent], mut root: usize, end: usize| loop {
        let left = root * 2 + 1;
        if left >= end {
            break;
        }
        let mut largest = root;
        if a[left].base > a[largest].base {
            largest = left;
        }
        let right = left + 1;
        if right < end && a[right].base > a[largest].base {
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
        sift_down(extents, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        extents.swap(0, end);
        sift_down(extents, 0, end);
    }
}

/// In-place O(N) merge of adjacent, overlapping, or duplicate sorted `Extent`s.
/// Guarantees the returned prefix is strictly disjoint and monotonically ordered by both
/// `base` and `last`, which is required by descending (`FLAG_REVERSE`) walks in `free_blocks_sorted`.
fn merge_sorted_extents(extents: &mut [Extent]) -> usize {
    if extents.is_empty() {
        return 0;
    }
    let mut write = 0usize;
    for read in 1..extents.len() {
        let next = extents[read];
        if next.base <= extents[write].last.saturating_add(1) {
            if next.last > extents[write].last {
                extents[write].last = next.last;
            }
        } else {
            write += 1;
            extents[write] = next;
        }
    }
    write + 1
}

/// Maximum overlapping/duped video extents tracked individually before falling back to
/// exact cache rebuild on removal (typical Wayland desktop holds ~3–12 swapchain aliases).
const MAX_VIDEO_ALIASES: usize = 256;

/// Number of per-`(client, space)` virtual address-space extent caches (avoids thrashing
/// between concurrent clients such as a game and the Wayland compositor).
const VIRT_CACHE_SLOTS: usize = 4;

fn push_video_alias<A: RmAlloc>(
    aliases: &mut DynVec<Extent, A>,
    len: &mut usize,
    overflow: &mut bool,
    ext: Extent,
) {
    if *overflow {
        return;
    }
    if *len >= MAX_VIDEO_ALIASES {
        *overflow = true;
        return;
    }
    if *len == aliases.len() && !aliases.try_push(ext) {
        *overflow = true;
        return;
    }
    aliases.as_mut_slice()[*len] = ext;
    *len += 1;
}

#[inline(always)]
fn dma_base_key(base: u64) -> u32 {
    (base as u32) ^ ((base >> 32) as u32)
}

struct VirtCacheSlot<A: RmAlloc = DefaultAlloc> {
    client: u32,
    space: u32,
    valid: bool,
    aliased: bool,
    len: usize,
    tick: u64,
    extents: DynVec<Extent, A>,
}

impl<A: RmAlloc> VirtCacheSlot<A> {
    const fn new() -> Self {
        Self {
            client: 0,
            space: 0,
            valid: false,
            aliased: false,
            len: 0,
            tick: 0,
            extents: DynVec::new(),
        }
    }
}

/// Inserts `ext` into the sorted, maximally-merged `cache[..*len]`.
/// Sets `*aliased = true` if `ext` overlaps any existing occupied extent.
/// Sets `*valid = false` on allocation failure so the next query rebuilds cleanly.
fn video_cache_insert_extent<A: RmAlloc>(
    cache: &mut DynVec<Extent, A>,
    len: &mut usize,
    valid: &mut bool,
    aliased: &mut bool,
    ext: Extent,
) {
    if !*valid {
        return;
    }
    let cur_len = *len;
    let pos = cache.as_slice()[..cur_len]
        .partition_point(|e| e.last.checked_add(1).is_some_and(|next| next < ext.base));
    let mut new_base = ext.base;
    let mut new_last = ext.last;
    let mut end = pos;
    {
        let slice = cache.as_slice();
        while end < cur_len && slice[end].base <= new_last.saturating_add(1) {
            if slice[end].base <= ext.last && slice[end].last >= ext.base {
                *aliased = true;
            }
            if slice[end].base < new_base {
                new_base = slice[end].base;
            }
            if slice[end].last > new_last {
                new_last = slice[end].last;
            }
            end += 1;
        }
    }
    let merged = Extent {
        base: new_base,
        last: new_last,
    };
    if end == pos {
        if cur_len == cache.len() && !cache.try_push(merged) {
            *valid = false;
            return;
        }
        let s = cache.as_mut_slice();
        let mut i = cur_len;
        while i > pos {
            s[i] = core::hint::black_box(s[i - 1]);
            i -= 1;
        }
        s[pos] = merged;
        *len = cur_len + 1;
    } else if end == pos + 1 {
        cache.as_mut_slice()[pos] = merged;
    } else {
        let s = cache.as_mut_slice();
        s[pos] = merged;
        let shift = end - (pos + 1);
        let new_len = cur_len - shift;
        let mut i = pos + 1;
        while i < new_len {
            s[i] = core::hint::black_box(s[i + shift]);
            i += 1;
        }
        *len = new_len;
    }
}

/// Removes non-aliased `ext` from the sorted, maximally-merged `cache[..*len]`.
/// Invalidates `*valid = false` if aliased, not contained, or allocation fails during split.
fn video_cache_remove_extent<A: RmAlloc>(
    cache: &mut DynVec<Extent, A>,
    len: &mut usize,
    valid: &mut bool,
    aliased: bool,
    ext: Extent,
) {
    if !*valid {
        return;
    }
    if aliased {
        *valid = false;
        return;
    }
    let cur_len = *len;
    let pos = cache.as_slice()[..cur_len].partition_point(|e| e.last < ext.base);
    if pos >= cur_len {
        *valid = false;
        return;
    }
    let cur = cache.as_slice()[pos];
    if cur.base > ext.base || cur.last < ext.last {
        *valid = false;
        return;
    }
    if cur.base == ext.base && cur.last == ext.last {
        let s = cache.as_mut_slice();
        let new_len = cur_len - 1;
        let mut i = pos;
        while i < new_len {
            s[i] = core::hint::black_box(s[i + 1]);
            i += 1;
        }
        *len = new_len;
    } else if cur.base == ext.base {
        cache.as_mut_slice()[pos].base = ext.last + 1;
    } else if cur.last == ext.last {
        cache.as_mut_slice()[pos].last = ext.base - 1;
    } else {
        let left = Extent {
            base: cur.base,
            last: ext.base - 1,
        };
        let right = Extent {
            base: ext.last + 1,
            last: cur.last,
        };
        if cur_len == cache.len() && !cache.try_push(right) {
            *valid = false;
            return;
        }
        let s = cache.as_mut_slice();
        let mut i = cur_len;
        while i > pos + 1 {
            s[i] = core::hint::black_box(s[i - 1]);
            i -= 1;
        }
        s[pos] = left;
        s[pos + 1] = right;
        *len = cur_len + 1;
    }
}

/// Counts whole `page`-aligned bytes inside the inclusive interval `[low, high]` without overflow.
fn whole_aligned_bytes(low: u64, high: u64, page: u64) -> u64 {
    if page == 0 {
        return 0;
    }
    let Some(start) = low.div_ceil(page).checked_mul(page) else {
        return 0;
    };
    if high < start {
        return 0;
    }
    let span = high - start;
    let pages = span / page + u64::from(span % page == page - 1);
    pages.saturating_mul(page)
}

/// One physical segment of a non-contiguous video allocation (`scatter_id != 0`), linked
/// in logical allocation order inside [`Table::scatter_segments`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScatterSegment {
    pub logical_offset: u64,
    pub extent: Extent,
    /// 1-based slot index of the next segment in logical order, or `0` for the last segment.
    pub next: u32,
}

fn free_scatter_chain<A: RmAlloc>(scatters: &mut Slab<ScatterSegment, 0, A>, mut scatter_id: u32) {
    let mut guard = scatters.len();
    while scatter_id != 0 && guard > 0 {
        guard -= 1;
        let idx = (scatter_id - 1) as usize;
        scatter_id = scatters
            .as_mut_slice()
            .get_mut(idx)
            .and_then(Option::take)
            .map_or(0, |seg| seg.next);
    }
}

/// In-place O(N log N) heapsort of `u32` IDs (zero recursion, zero extra stack,
/// zero `memcpy`/`memmove`).
fn sort_u32(ids: &mut [u32]) {
    let n = ids.len();
    if n < 2 {
        return;
    }
    let sift_down = |a: &mut [u32], mut root: usize, end: usize| loop {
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
        sift_down(ids, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        ids.swap(0, end);
        sift_down(ids, 0, end);
    }
}

fn collect_backing_extent_or_scatter<A: RmAlloc>(
    backing: Backing,
    extents: &mut DynVec<Extent, A>,
    scatter_ids: &mut DynVec<u32, A>,
) -> Result<(), NvStatus> {
    if let Backing::Video {
        offset,
        bytes,
        scatter_id,
        ..
    } = backing
    {
        if bytes == 0 {
            return Ok(());
        }
        if scatter_id == 0 {
            let ext = Extent {
                base: offset,
                last: offset.saturating_add(bytes - 1),
            };
            if !extents.try_push(ext) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        } else if !scatter_ids.try_push(scatter_id) {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
    }
    Ok(())
}

fn push_scatter_chain_extents<A: RmAlloc>(
    scatters: &Slab<ScatterSegment, 0, A>,
    scatter_id: u32,
    out: &mut DynVec<Extent, A>,
) -> Result<(), NvStatus> {
    let mut id = scatter_id;
    let mut guard = scatters.len();
    while id != 0 && guard > 0 {
        guard -= 1;
        let Some(seg) = scatters
            .as_slice()
            .get((id - 1) as usize)
            .and_then(|s| s.as_ref())
        else {
            break;
        };
        if !out.try_push(seg.extent) {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        id = seg.next;
    }
    Ok(())
}

fn visit_video_range_in_slab<A: RmAlloc>(
    scatters: &Slab<ScatterSegment, 0, A>,
    object: &Object,
    start_off: u64,
    length: u64,
    mut visit: impl FnMut(u64, u64, u64) -> Result<(), NvStatus>,
) -> Result<(), NvStatus> {
    if length == 0 {
        return Ok(());
    }
    let Backing::Video {
        offset,
        bytes,
        scatter_id,
        ..
    } = object.backing
    else {
        return Err(status::INVALID_ARGUMENT);
    };
    let req_end = start_off.checked_add(length).ok_or(status::INVALID_BASE)?;
    if req_end > bytes {
        return Err(status::INVALID_BASE);
    }
    if scatter_id == 0 {
        let phys = offset.checked_add(start_off).ok_or(status::INVALID_BASE)?;
        return visit(0, phys, length);
    }
    let mut cur_off = start_off;
    let mut id = scatter_id;
    let mut guard = scatters.len();
    while id != 0 && cur_off < req_end && guard > 0 {
        guard -= 1;
        let Some(seg) = scatters
            .as_slice()
            .get((id - 1) as usize)
            .and_then(|s| s.as_ref())
        else {
            return Err(status::INVALID_STATE);
        };
        let seg_len = seg
            .extent
            .last
            .checked_sub(seg.extent.base)
            .and_then(|d| d.checked_add(1))
            .ok_or(status::INVALID_STATE)?;
        let seg_end = seg
            .logical_offset
            .checked_add(seg_len)
            .ok_or(status::INVALID_STATE)?;
        if cur_off >= seg.logical_offset && cur_off < seg_end {
            let within = cur_off - seg.logical_offset;
            let phys = seg
                .extent
                .base
                .checked_add(within)
                .ok_or(status::INVALID_STATE)?;
            let chunk = (seg_end - cur_off).min(req_end - cur_off);
            visit(cur_off - start_off, phys, chunk)?;
            cur_off += chunk;
        }
        id = seg.next;
    }
    if cur_off != req_end {
        return Err(status::INVALID_BASE);
    }
    Ok(())
}

/// Computes whole `frame_page`-aligned bytes available in `[low, high]`, plus the lowest
/// `frame_page`-aligned start address, without overflowing near `u64::MAX`.
fn aligned_free_span(low: u64, high: u64, frame_page: u64) -> Option<(u64, u64)> {
    let start = low.div_ceil(frame_page).checked_mul(frame_page)?;
    if high < start {
        return None;
    }
    let span_minus_one = high - start;
    let whole_pages =
        (span_minus_one / frame_page) + u64::from(span_minus_one % frame_page == frame_page - 1);
    if whole_pages == 0 {
        return None;
    }
    let avail = whole_pages.checked_mul(frame_page)?;
    Some((start, avail))
}

/// O(N) free-block walk over a pre-sorted (by `base`, non-overlapping) slice of `Extent`s.
fn free_blocks_sorted<R>(
    first: u64,
    last: u64,
    sorted: &[Extent],
    descending: bool,
    mut visit: impl FnMut(u64, u64) -> Option<R>,
) -> Option<R> {
    if !descending {
        let mut cursor = first;
        for &extent in sorted {
            if extent.last < cursor || extent.base > last {
                continue;
            }
            if extent.base > cursor {
                if let Some(result) = visit(cursor, extent.base - 1) {
                    return Some(result);
                }
            }
            if extent.last >= last {
                return None;
            }
            cursor = extent.last + 1;
        }
        return if cursor <= last {
            visit(cursor, last)
        } else {
            None
        };
    }
    let has_overlap = sorted.windows(2).any(|w| w[1].base <= w[0].last);
    if has_overlap {
        let mut cursor = last;
        loop {
            let mut max_last: Option<u64> = None;
            for &extent in sorted {
                if extent.base <= cursor && extent.last >= first {
                    let clamped = extent.last.min(cursor);
                    max_last = Some(match max_last {
                        Some(cur) => cur.max(clamped),
                        None => clamped,
                    });
                }
            }
            let Some(occ_end) = max_last else {
                return visit(first, cursor);
            };
            if occ_end < cursor {
                if let Some(result) = visit(occ_end + 1, cursor) {
                    return Some(result);
                }
            }
            // Collapse across all extents covering `occ_end` (and any chained overlaps).
            let mut block_base = occ_end;
            loop {
                let mut next_base = block_base;
                for &extent in sorted {
                    if extent.base <= block_base && extent.last >= block_base {
                        next_base = next_base.min(extent.base);
                    }
                }
                if next_base == block_base {
                    break;
                }
                block_base = next_base;
            }
            if block_base <= first {
                return None;
            }
            cursor = block_base - 1;
        }
    }
    let mut cursor = last;
    for &extent in sorted.iter().rev() {
        if extent.base > cursor || extent.last < first {
            continue;
        }
        if extent.last < cursor {
            if let Some(result) = visit(extent.last + 1, cursor) {
                return Some(result);
            }
        }
        if extent.base <= first {
            return None;
        }
        cursor = extent.base - 1;
    }
    if cursor >= first {
        visit(first, cursor)
    } else {
        None
    }
}

/// The free blocks of `[first, last]` once `used` is taken out, in ascending order, handed
/// to `visit` until it returns `Some`. `used` need not be sorted; it must not overlap.
fn free_blocks<R>(
    first: u64,
    last: u64,
    used: &dyn Fn(usize) -> Option<Extent>,
    descending: bool,
    mut visit: impl FnMut(u64, u64) -> Option<R>,
) -> Option<R> {
    // Ascending: walk from `first`, each time finding the lowest extent at or above the
    // cursor. Descending: the mirror image from `last`.
    if !descending {
        let mut cursor = first;
        loop {
            let mut next: Option<Extent> = None;
            let mut index = 0;
            while let Some(extent) = used(index) {
                index += 1;
                if extent.last >= cursor
                    && extent.base <= last
                    && next.is_none_or(|best| extent.base < best.base)
                {
                    next = Some(extent);
                }
            }
            match next {
                None => {
                    return if cursor <= last {
                        visit(cursor, last)
                    } else {
                        None
                    };
                }
                Some(extent) => {
                    if extent.base > cursor {
                        if let Some(result) = visit(cursor, extent.base - 1) {
                            return Some(result);
                        }
                    }
                    if extent.last >= last {
                        return None;
                    }
                    cursor = extent.last + 1;
                }
            }
        }
    }
    let mut cursor = last;
    loop {
        let mut next: Option<Extent> = None;
        let mut index = 0;
        while let Some(extent) = used(index) {
            index += 1;
            if extent.base <= cursor
                && extent.last >= first
                && next.is_none_or(|best| extent.last > best.last)
            {
                next = Some(extent);
            }
        }
        match next {
            None => {
                return if cursor >= first {
                    visit(first, cursor)
                } else {
                    None
                };
            }
            Some(extent) => {
                if extent.last < cursor {
                    if let Some(result) = visit(extent.last + 1, cursor) {
                        return Some(result);
                    }
                }
                if extent.base <= first {
                    return None;
                }
                cursor = extent.base - 1;
            }
        }
    }
}

/// `pmaRegmapScanContiguous`: the lowest address in `[first, last]`, a multiple of `align`,
/// at which `size` bytes are free.
pub fn first_fit(
    first: u64,
    last: u64,
    size: u64,
    align: u64,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Option<u64> {
    if size == 0 || align == 0 {
        return None;
    }
    free_blocks(first, last, used, false, |low, high| {
        let start = low.checked_add(align - 1)? / align * align;
        let end = start.checked_add(size - 1)?;
        (end <= high).then_some(start)
    })
}

/// The scan with `PMA_ALLOCATE_REVERSE_ALLOC` (request flag FORCE_REVERSE_ALLOC): the
/// highest such address.
pub fn last_fit(
    first: u64,
    last: u64,
    size: u64,
    align: u64,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Option<u64> {
    if size == 0 || align == 0 {
        return None;
    }
    free_blocks(first, last, used, true, |low, high| {
        let start = (high - low).checked_sub(size - 1)?.checked_add(low)? / align * align;
        (start >= low).then_some(start)
    })
}

/// Bytes of whole `page`-aligned pages that are free in `[first, last]`.
fn free_pages(first: u64, last: u64, page: u64, used: &dyn Fn(usize) -> Option<Extent>) -> u64 {
    if page == 0 {
        return 0;
    }
    let mut total = 0u64;
    free_blocks(first, last, used, false, |low, high| -> Option<()> {
        total = total.saturating_add(whole_aligned_bytes(low, high, page));
        None
    });
    total
}

/// `eheapAlloc` as `gvaspaceAlloc` calls it: inside `[range_lo, range_hi]`, the lowest
/// fitting address of the ascending free blocks, or with `down` the highest fitting
/// address of the descending ones.
pub fn heap_fit(
    heap: Extent,
    range: Extent,
    size: u64,
    align: u64,
    down: bool,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Option<u64> {
    if size == 0 || align == 0 {
        return None;
    }
    free_blocks(heap.base, heap.last, used, down, |low, high| {
        if high < range.base || low > range.last {
            return None;
        }
        let (block_lo, block_hi) = (low.max(range.base), high.min(range.last));
        let start = if down {
            block_hi.checked_sub(size - 1)? / align * align
        } else {
            block_lo.checked_add(align - 1)? / align * align
        };
        let end = start.checked_add(size - 1)?;
        (start >= low && end <= high && start >= range.base && end <= range.last).then_some(start)
    })
}

/// The region of the framebuffer the physical memory allocator manages: the original's
/// first framebuffer region below the internal heap (`memmgrPmaRegisterRegions`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoRegion {
    pub base: u64,
    pub last: u64,
}

/// What a video memory request was granted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Video {
    pub offset: u64,
    pub size: u64,
    pub page: u64,
    pub pte_kind: u8,
    /// `0` when physically contiguous at `offset..offset + size`; otherwise 1-based head
    /// slot index into [`Table::scatter_segments`].
    pub scatter_id: u32,
}

/// `vidmemConstruct` for a client on a GV100 with the allocator initialized. `used` lists
/// the ranges the allocator has handed out. On success the block holds the reply.
pub fn video(
    block: &mut [u8],
    region: &VideoRegion,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Result<Video, NvStatus> {
    let mut params = Params::read(block);
    let result = video_request::<DefaultAlloc>(&mut params, region, None, Some(used), None, false);
    if result.is_ok() {
        params.write(block);
    }
    result
}

/// Fast O(N) variant of [`video`] when the caller already has a sorted slice of used extents.
pub fn video_sorted(
    block: &mut [u8],
    region: &VideoRegion,
    sorted_used: &[Extent],
) -> Result<Video, NvStatus> {
    video_sorted_for_arch(block, region, sorted_used, false)
}

/// Architecture-aware [`video_sorted`] (`turing_plus = true` selects `NV_MMU_PTE_KIND_GENERIC_MEMORY`
/// `0x06` instead of Volta's `0x00`/`0xfe`).
pub fn video_sorted_for_arch(
    block: &mut [u8],
    region: &VideoRegion,
    sorted_used: &[Extent],
    turing_plus: bool,
) -> Result<Video, NvStatus> {
    let mut params = Params::read(block);
    let result = video_request::<DefaultAlloc>(
        &mut params,
        region,
        Some(sorted_used),
        None,
        None,
        turing_plus,
    );
    if result.is_ok() {
        params.write(block);
    }
    result
}

fn video_request<A: RmAlloc>(
    params: &mut Params,
    region: &VideoRegion,
    sorted_used: Option<&[Extent]>,
    used: Option<&dyn Fn(usize) -> Option<Extent>>,
    mut scatters: Option<&mut Slab<ScatterSegment, 0, A>>,
    turing_plus: bool,
) -> Result<Video, NvStatus> {
    validate(params)?;
    if params.location() != 0 || params.flags & FLAG_VIRTUAL != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    // Protected memory needs the confidential-computing feature (attr2 26:25).
    if params.attr2 >> 25 & 3 == 1 {
        return Err(status::INVALID_ARGUMENT);
    }
    let fixed = params.flags & FLAG_FIXED != 0;
    // Outside the allocator: the scan-out carve-out, the two protected regions and a fixed
    // address the allocator does not manage. With scrub-on-free enabled the original
    // refuses those.
    let managed = !fixed
        || (params.offset >= region.base
            && params
                .offset
                .checked_add(params.size - 1)
                .is_some_and(|end| end <= region.last));
    if params.attr2 & 0x400 != 0 || params.flags & (FLAG_WPR1 | FLAG_WPR2) != 0 || !managed {
        return Err(status::INVALID_STATE);
    }
    // _vidmemPmaAllocate: DEFAULT(0), CONTIGUOUS(2), ALLOW_NONCONTIGUOUS(3) try contiguous
    // first; NONCONTIGUOUS(1) goes directly to discontiguous allocation.
    let req_physicality = params.physicality();
    let (mut attr, mut attr2) = (params.attr, params.attr2);
    let page = page_size(
        Space::Framebuffer,
        params.size,
        params.format,
        &mut attr,
        &mut attr2,
    );
    if page == 0 {
        return Err(status::INVALID_STATE);
    }
    let frame_page = page.max(FRAME);
    let mut size = params.size;
    let size_align = alignment(&mut size, requested_alignment(params), params.flags, attr)?;
    let (mut first, mut last) = (region.base, region.last);
    let mut bytes = size;
    if fixed {
        let step = size_align.max(frame_page);
        let begin = params.offset / step * step;
        let end = begin
            .checked_add(size)
            .and_then(|end| end.checked_add(step - 1))
            .ok_or(status::NO_MEMORY)?
            / step
            * step
            - 1;
        (first, last, bytes) = (begin, end, end - begin + 1);
    }
    if params.flags & FLAG_USE_BEGIN_END != 0 {
        let begin = params
            .range_lo
            .checked_add(frame_page - 1)
            .ok_or(status::INVALID_ARGUMENT)?
            / frame_page
            * frame_page;
        let end = (params.range_hi / frame_page * frame_page).saturating_sub(1);
        // The allocator wants both ends of a range on page boundaries.
        if begin > end || !(end + 1).is_multiple_of(frame_page) {
            return Err(status::INVALID_ARGUMENT);
        }
        (first, last) = (begin, end);
    }
    // PROTECTED asks for the allocator's protected region, which a GV100 does not have.
    if params.flags & FLAG_PROTECTED != 0 {
        return Err(status::NO_MEMORY);
    }
    let align = size_align.max(frame_page);
    // pmaAllocatePages takes powers of two only.
    if !align.is_power_of_two() {
        return Err(status::INVALID_ARGUMENT);
    }
    let pages = bytes.div_ceil(frame_page);
    // A size that wraps when it is rounded up to the page asks for nothing the allocator
    // can give.
    if pages == 0 || pages > u64::from(u32::MAX) {
        return Err(status::NO_MEMORY);
    }
    let bytes = pages * frame_page;
    let (first, last) = (first.max(region.base), last.min(region.last));
    let reverse = params.flags & FLAG_REVERSE != 0;
    let want_contig = req_physicality != 1;
    let placed = if !want_contig || first > last {
        None
    } else if let Some(sorted) = sorted_used {
        free_blocks_sorted(first, last, sorted, reverse, |low, high| {
            if reverse {
                let start = (high - low).checked_sub(bytes - 1)?.checked_add(low)? / align * align;
                (start >= low).then_some(start)
            } else {
                let start = low.checked_add(align - 1)? / align * align;
                let end = start.checked_add(bytes - 1)?;
                (end <= high).then_some(start)
            }
        })
    } else if let Some(used_fn) = used {
        if reverse {
            last_fit(first, last, bytes, align, used_fn)
        } else {
            first_fit(first, last, bytes, align, used_fn)
        }
    } else {
        None
    };

    let (offset, scatter_id, granted_physicality) = if let Some(offset) = placed {
        (offset, 0u32, 2u32)
    } else {
        // Contiguous failed or caller explicitly requested NONCONTIGUOUS(1).
        if want_contig && req_physicality != 3 {
            return Err(status::NO_MEMORY);
        }
        // pmaAllocatePages (5.1 step 5): discontiguous allocation rejects alignment > pageSize.
        if align > frame_page {
            return Err(status::INVALID_ARGUMENT);
        }
        // Prefer a single contiguous span for NONCONTIGUOUS(1) when one fits (matching
        // PMA's contiguous fast-path and allowing 1:1 BAR1 `RM_MAP_MEMORY` without dynamic
        // scatter remapping). Fall back to multi-segment scatter only if fragmented.
        let single_span = if !want_contig && first <= last {
            if let Some(sorted) = sorted_used {
                free_blocks_sorted(first, last, sorted, reverse, |low, high| {
                    let (start_min, span) = aligned_free_span(low, high, frame_page)?;
                    if span < bytes {
                        return None;
                    }
                    Some(if reverse {
                        start_min + (span - bytes)
                    } else {
                        start_min
                    })
                })
            } else if let Some(used_fn) = used {
                if reverse {
                    last_fit(first, last, bytes, frame_page, used_fn)
                } else {
                    first_fit(first, last, bytes, frame_page, used_fn)
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(offset) = single_span {
            (offset, 0u32, 1u32)
        } else {
            let avail = if first > last {
                0
            } else if let Some(sorted) = sorted_used {
                let mut total = 0u64;
                free_blocks_sorted(first, last, sorted, false, |low, high| -> Option<()> {
                    if let Some((_, span)) = aligned_free_span(low, high, frame_page) {
                        total = total.saturating_add(span);
                    }
                    None
                });
                total
            } else if let Some(used_fn) = used {
                free_pages(first, last, frame_page, used_fn)
            } else {
                0
            };
            if avail < bytes {
                return Err(status::NO_MEMORY);
            }
            let (Some(sorted), Some(scatters_ref)) = (sorted_used, scatters.as_deref_mut()) else {
                return Err(status::NOT_SUPPORTED);
            };
            let mut remaining = bytes;
            let mut logical_off = 0u64;
            let mut first_base = 0u64;
            let mut head_id = 0u32;
            let mut tail_idx: Option<usize> = None;
            let mut next_slot_hint = 0usize;
            let mut alloc_err: Option<NvStatus> = None;
            free_blocks_sorted(first, last, sorted, reverse, |low, high| -> Option<()> {
                let (start_min, span) = aligned_free_span(low, high, frame_page)?;
                let take = span.min(remaining);
                let seg_base = if reverse {
                    start_min + (span - take)
                } else {
                    start_min
                };
                let seg_ext = Extent {
                    base: seg_base,
                    last: seg_base + (take - 1),
                };
                if logical_off == 0 {
                    first_base = seg_base;
                    if take == remaining {
                        // Single contiguous segment satisfies NONCONTIGUOUS(1): no scatter chain needed.
                        remaining = 0;
                        return Some(());
                    }
                }
                let Some(slot_idx) = scatters_ref.alloc_slot_from(next_slot_hint) else {
                    alloc_err = Some(status::INSUFFICIENT_RESOURCES);
                    return Some(());
                };
                next_slot_hint = slot_idx + 1;
                let Some(slot_id) = u32::try_from(slot_idx + 1).ok() else {
                    alloc_err = Some(status::INSUFFICIENT_RESOURCES);
                    return Some(());
                };
                scatters_ref[slot_idx] = Some(ScatterSegment {
                    logical_offset: logical_off,
                    extent: seg_ext,
                    next: 0,
                });
                if let Some(prev) = tail_idx {
                    if let Some(prev_seg) = scatters_ref[prev].as_mut() {
                        prev_seg.next = slot_id;
                    }
                } else {
                    head_id = slot_id;
                }
                tail_idx = Some(slot_idx);
                logical_off += take;
                remaining -= take;
                (remaining == 0).then_some(())
            });
            if let Some(err) = alloc_err {
                free_scatter_chain(scatters_ref, head_id);
                return Err(err);
            }
            if remaining != 0 {
                free_scatter_chain(scatters_ref, head_id);
                return Err(status::NO_MEMORY);
            }
            (first_base, head_id, 1u32)
        }
    };

    params.set_physicality(granted_physicality);
    // memmgrAllocResources and vidmemAllocResources; release scatter segments on any failure.
    let finalize = (|| -> Result<u64, NvStatus> {
        let (page, _) = resources_for_arch(params, Space::Framebuffer, turing_plus, false)?;
        if params.flags & VIRTUAL_ONLY != 0 || params.attr2 & 0x40 != 0 || params.space != 0 {
            return Err(status::INVALID_ARGUMENT);
        }
        // Localized memory (attr2 30:29) does not exist on a GV100.
        if params.attr2 >> 29 & 3 != 0 {
            return Err(status::INVALID_ARGUMENT);
        }
        if fixed {
            // The part of a fixed offset below the alignment comes off the size. This is
            // NvU64 arithmetic in the original: when that part exceeds the page-rounded size
            // (an alignment hint larger than the page) it wraps rather than trapping.
            params.size = params.size.wrapping_sub(params.offset % params.alignment);
        }
        // SMMU_ON_GPU ENABLE (attr2 9:8) is refused at the very end.
        if params.attr2 >> 8 & 3 == 2 {
            return Err(status::NOT_SUPPORTED);
        }
        Ok(page)
    })();
    let page = match finalize {
        Ok(page) => page,
        Err(err) => {
            if scatter_id != 0 {
                if let Some(scatters_ref) = scatters {
                    free_scatter_chain(scatters_ref, scatter_id);
                }
            }
            return Err(err);
        }
    };
    params.offset = offset;
    params.limit = params.size.wrapping_sub(1);
    Ok(Video {
        offset,
        size: bytes,
        page,
        pte_kind: params.format as u8,
        scatter_id,
    })
}

/// What a system memory request asks of the operating system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct System {
    pub size: u64,
    /// Granule the pages are allocated in: 4 KiB, or 64 KiB or 2 MiB when the request
    /// names a big or huge page size.
    pub page: u64,
    pub contiguous: bool,
    /// `NV_MEMORY_*` cache type of the pages: 0 cached, 1 uncached, 2 write-combined.
    pub cache: u32,
    /// The GPU may cache the pages (attr2 GPU_CACHEABLE YES): releasing them flushes.
    pub gpu_cacheable: bool,
    /// A notifier (type 13): the object gets a kernel mapping when it is made.
    pub kernel_mapping: bool,
    /// NUMA node the pages must come from (attr2 bit 7 with the request's node), else -1.
    pub node: i32,
    /// What the original answers after it has allocated the pages, which it then gives
    /// back: a display surface without a display engine, or SMMU mapping on the GPU.
    pub refused: Option<NvStatus>,
}

/// The attribute words a memory-class constructor derives from the request flags
/// (`_nv015907rm` calls `_nv000741rm` with the `NV_MEMORY_ALLOCATION_PARAMS` of the
/// request): LOCATION from the class (`NV01_MEMORY_SYSTEM` is system, everything else is
/// framebuffer), physicality from LOCATION_HINT (flags 4:7; 0 means contiguous; REA
/// of `_nv000741rm` in the stock 580.196.07 object reads `shr 4; and 0xf`), and
/// coherency from CACHE_TYPE (flags 12:15). `attr` (+0x18) and `attr2` (+0x1c) are
/// replaced, and the request flags (+0x08) are rewritten as the constructor does.
///
/// User clients reach this through `NV_ESC_RM_ALLOC_MEMORY`, whose handler already builds
/// the attribute words; a memory class allocated through `NV_ESC_RM_ALLOC` carries the
/// block untouched, so the constructor rule has to run before the class sees it.
pub fn derive_attrs(block: &mut [u8], class: u32, flags: u32) -> Result<(), NvStatus> {
    let location = if class == CLASS_SYSTEM { 1u32 << 25 } else { 0 };
    let physicality = if (flags >> 4) & 0xf == 0 {
        2u32 << 27
    } else {
        1u32 << 27
    };
    let coherency = match (flags >> 12) & 0xf {
        0 => 0u32,
        1 => 1u32 << 29,
        2 => 2u32 << 29,
        3 => 3u32 << 29,
        4 => 4u32 << 29,
        5 => 5u32 << 29,
        _ => return Err(status::INVALID_FLAGS),
    };
    put(block, 24, location | physicality | coherency);
    let mut attr2 = if (flags & 0x4_0000) == 0 { 8u32 } else { 4u32 };
    if (flags & 0x10_0000) != 0 {
        attr2 |= 0x1_0000;
    }
    if (flags & 0x20_0000) != 0 {
        attr2 |= 0x40_0000;
    }
    if (flags & 0x40_0000) != 0 {
        attr2 |= 0x80_0000;
    }
    if (flags & 0x800_0000) != 0 {
        attr2 |= 0x8000_0000;
    }
    match (flags >> 25) & 3 {
        1 => attr2 |= 0x200_0000,
        2 => attr2 |= 0x400_0000,
        _ => {}
    }
    put(block, 28, attr2);
    put(
        block,
        8,
        if (flags & 0x8_0000) != 0 {
            0x200_0000
        } else {
            0
        },
    );
    Ok(())
}

/// `sysmemConstruct` up to the page allocation. On success the block holds the reply.
pub fn system(block: &mut [u8]) -> Result<System, NvStatus> {
    system_for_arch(block, false)
}

pub fn system_for_arch(block: &mut [u8], turing_plus: bool) -> Result<System, NvStatus> {
    let mut params = Params::read(block);
    validate(&mut params)?;
    if params.location() == 0 || params.flags & FLAG_VIRTUAL != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    let contiguous = params.physicality() == 2;
    // A PROTECTED request is classified as framebuffer memory for its attributes (page
    // size, cacheability, LOCATION), although its pages still come from the system.
    let space = if params.flags & FLAG_PROTECTED != 0 {
        Space::Framebuffer
    } else {
        Space::System
    };
    let (page, _) = resources_for_arch(&mut params, space, turing_plus, true)?;
    if params.flags & (VIRTUAL_ONLY | FLAG_FIXED) != 0
        || params.attr2 & 0x40 != 0
        || params.space != 0
    {
        return Err(status::INVALID_ARGUMENT);
    }
    params.set_physicality(if contiguous { 2 } else { 1 });
    params.offset = 0;
    params.limit = params.size - 1;
    // memSetSysmemCacheAttrib: NV_MEMORY_CACHED is 0, UNCACHED 1, WRITECOMBINED 2.
    let cache = match params.coherency() {
        0 => 1,
        2 => 2,
        _ => 0,
    };
    let request = System {
        size: params.size,
        page,
        contiguous,
        cache,
        gpu_cacheable: params.attr2 >> 2 & 3 == 1,
        kernel_mapping: params.kind == 13,
        node: if params.attr2 & 0x80 != 0 {
            word(block, 120) as i32
        } else {
            -1
        },
        refused: if params.attr2 & 0x1_0000 != 0 {
            Some(status::INVALID_STATE)
        } else if params.attr2 >> 8 & 3 == 2 {
            Some(status::NOT_SUPPORTED)
        } else {
            None
        },
    };
    params.write(block);
    Ok(request)
}

/// An address space a virtual memory request allocates in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heap {
    pub start: u64,
    pub limit: u64,
    pub externally_owned: bool,
}

/// `virtmemConstruct` for a caller below kernel privilege in the address space `heap`,
/// whose reservations `used` lists. On success the block holds the reply and the range is
/// returned; on failure the block holds what the original had already rewritten.
pub fn virtual_memory(
    block: &mut [u8],
    heap: &Heap,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Result<Option<Extent>, NvStatus> {
    let mut params = Params::read(block);
    let result = virtual_request(&mut params, heap, None, Some(used), None, false);
    if result.is_ok() {
        params.write(block);
    }
    result
}

/// Fast O(N) variant of [`virtual_memory`] when the caller already has a sorted slice of used extents.
pub fn virtual_memory_sorted(
    block: &mut [u8],
    heap: &Heap,
    sorted_used: &[Extent],
) -> Result<Option<Extent>, NvStatus> {
    virtual_memory_sorted_for_arch(block, heap, sorted_used, None, false)
}

/// Architecture- and SplitVAS-aware [`virtual_memory_sorted`].
pub fn virtual_memory_sorted_for_arch(
    block: &mut [u8],
    heap: &Heap,
    sorted_used: &[Extent],
    server_reserved: Option<Extent>,
    turing_plus: bool,
) -> Result<Option<Extent>, NvStatus> {
    let mut params = Params::read(block);
    let result = virtual_request(
        &mut params,
        heap,
        Some(sorted_used),
        None,
        server_reserved,
        turing_plus,
    );
    if result.is_ok() {
        params.write(block);
    }
    result
}

/// The checks of `virtmemConstruct` in front of the address-space lookup.
pub fn virtual_prologue(block: &[u8]) -> Result<(), NvStatus> {
    let mut params = Params::read(block);
    validate(&mut params)?;
    if params.flags & FLAG_VIRTUAL == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    Ok(())
}

/// Whether a (validated) request has page-table memory reserved for its range when it is
/// allocated: it is neither lazy nor externally managed. The original reserves it after
/// the range has been taken from the address heap (`gvaspaceAlloc`), and when the
/// reservation fails it answers INSUFFICIENT_RESOURCES and leaves the range allocated.
pub fn virtual_reserves(block: &[u8]) -> bool {
    let mut params = Params::read(block);
    let _ = validate(&mut params);
    params.flags & (FLAG_LAZY | FLAG_EXTERNALLY_MANAGED) == 0
}

fn virtual_request(
    params: &mut Params,
    heap: &Heap,
    sorted_used: Option<&[Extent]>,
    used: Option<&dyn Fn(usize) -> Option<Extent>>,
    server_reserved: Option<Extent>,
    turing_plus: bool,
) -> Result<Option<Extent>, NvStatus> {
    validate(params)?;
    if params.flags & FLAG_VIRTUAL == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    let default_page = params.page_attr() == 0;
    let request_page = params.page_attr();
    let (page, align) = resources_for_arch(params, Space::Virtual, turing_plus, false)?;
    if params.flags & FLAG_KERNEL_PRIVILEGED != 0 {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    let fixed = params.flags & FLAG_FIXED != 0;
    let mut offset = params.offset;
    let mut size = params.size;
    if fixed {
        // The part of the offset below the alignment comes off the size.
        let pad = offset % align;
        offset -= pad;
        size = size.wrapping_sub(pad);
        if let Some(srv) = server_reserved {
            if size != 0 && offset <= srv.last && offset.saturating_add(size - 1) >= srv.base {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
    }
    // gvaspaceApplyDefaultAlignment: the largest page the range may be mapped with.
    let largest = match request_page {
        1 => PAGE_4K,
        2 => PAGE_64K,
        3 => PAGE_2M,
        _ if page == PAGE_2M => PAGE_2M,
        _ => PAGE_64K,
    };
    let size = size.wrapping_add(largest - 1) & !(largest - 1);
    let align = if params.flags & FLAG_ALIGNMENT_FORCE == 0 {
        align.max(largest).max(PAGE_64K)
    } else {
        align
    };
    // vaspaceFillAllocParams.
    if fixed {
        params.range_lo = offset;
        params.range_hi = offset.wrapping_add(size).wrapping_sub(1);
    } else if params.flags & FLAG_USE_BEGIN_END == 0 {
        params.range_lo = heap.start;
        params.range_hi = heap.limit;
    }
    if params.attr2 & 0x40 != 0 {
        params.range_hi = params.range_hi.min(GIB4 - 1);
    } else if !fixed
        && params.flags & FLAG_USE_BEGIN_END == 0
        && (params.range_hi - params.range_lo)
            .wrapping_add(1)
            .wrapping_sub(size)
            > GIB4
    {
        params.range_lo = params.range_lo.max(GIB4);
    }
    // A range smaller than the request: `vaspaceFillAllocParams` fails, and the original
    // drops that failure. The object is made without a range; the reply shows the
    // attributes and the alignment, and offset 0.
    if params
        .range_hi
        .wrapping_sub(params.range_lo)
        .wrapping_add(1)
        < size
    {
        params.alignment = align;
        if default_page {
            params.attr &= !(3 << 23);
        }
        params.set_physicality(2);
        params.offset = 0;
        params.limit = params.size - 1;
        return Ok(None);
    }
    let range = Extent {
        base: params.range_lo.max(heap.start),
        last: params.range_hi.min(heap.limit),
    };
    let placed = if heap.externally_owned
        || params.range_hi < params.range_lo
        || range.last < range.base
        || size > range.last - range.base + 1
    {
        None
    } else if let Some(sorted) = sorted_used {
        let down = params.flags & FLAG_GROWS_DOWN != 0;
        if size == 0 || align == 0 {
            None
        } else {
            let fit_interval = |low: u64, high: u64| -> Option<u64> {
                if high < range.base || low > range.last {
                    return None;
                }
                let (block_lo, block_hi) = (low.max(range.base), high.min(range.last));
                let start = if down {
                    block_hi.checked_sub(size - 1)? / align * align
                } else {
                    block_lo.checked_add(align - 1)? / align * align
                };
                let end = start.checked_add(size - 1)?;
                (start >= low && end <= high && start >= range.base && end <= range.last)
                    .then_some(start)
            };
            free_blocks_sorted(heap.start, heap.limit, sorted, down, |low, high| {
                let Some(srv) = server_reserved else {
                    return fit_interval(low, high);
                };
                if high < srv.base || low > srv.last {
                    return fit_interval(low, high);
                }
                if down {
                    if srv.last < high {
                        if let Some(addr) = fit_interval(srv.last + 1, high) {
                            return Some(addr);
                        }
                    }
                    if low < srv.base {
                        return fit_interval(low, srv.base - 1);
                    }
                    None
                } else {
                    if low < srv.base {
                        if let Some(addr) = fit_interval(low, srv.base - 1) {
                            return Some(addr);
                        }
                    }
                    if srv.last < high {
                        return fit_interval(srv.last + 1, high);
                    }
                    None
                }
            })
        }
    } else if let Some(used_fn) = used {
        heap_fit(
            Extent {
                base: heap.start,
                last: heap.limit,
            },
            range,
            size,
            align,
            params.flags & FLAG_GROWS_DOWN != 0,
            used_fn,
        )
    } else {
        None
    };
    let Some(address) = placed else {
        return Err(status::INSUFFICIENT_RESOURCES);
    };
    params.alignment = align;
    if default_page {
        params.attr &= !(3 << 23);
    }
    params.set_physicality(2);
    params.offset = address;
    params.size = size;
    params.limit = size - 1;
    Ok(Some(Extent {
        base: address,
        last: address + (size - 1),
    }))
}

/// What `NV_ESC_RM_ALLOC_MEMORY` with class 0x71 asks: the user range to pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OsDescriptor {
    pub address: u64,
    pub pages: u64,
    /// `os_lock_user_pages` flag: the pages are pinned for writing.
    pub writable: bool,
    pub gpu_cacheable: bool,
    /// MEMORY_PROTECTION UNPROTECTED (flags 26:25 = 2).
    pub unprotected: bool,
    /// The NVOS02 flags pass the checks that follow the pinning for user pages (cached and
    /// non-contiguous); otherwise the request ends INVALID_FLAGS after it.
    pub pages_accepted: bool,
    /// A zero limit: INVALID_PARAM_STRUCT after the pinning.
    pub empty: bool,
}

/// `RmAllocOsDescriptor` and `RmCreateOsDescriptor`: the checks in front of the page
/// pinning, from the NVOS02 flags, the user address and the limit.
pub fn os_descriptor(flags: u32, address: u64, limit: u64) -> Result<OsDescriptor, NvStatus> {
    let (physicality, location, coherency) =
        (flags >> 4 & 0xf, flags >> 8 & 0xf, flags >> 12 & 0xf);
    if location != 0 || flags >> 30 != 1 {
        return Err(status::INVALID_FLAGS);
    }
    if !matches!(coherency, 0 | 1 | 5) {
        return Err(status::INVALID_FLAGS);
    }
    if address & (PAGE_4K - 1) != 0 {
        return Err(status::NOT_SUPPORTED);
    }
    if limit == u64::MAX {
        return Err(status::INVALID_LIMIT);
    }
    Ok(OsDescriptor {
        address,
        pages: 1 + limit / PAGE_4K,
        writable: flags & 0x20_0000 == 0,
        gpu_cacheable: flags & 0x4_0000 != 0,
        unprotected: flags >> 25 & 3 == 2,
        pages_accepted: coherency != 0 && physicality != 0,
        empty: limit == 0,
    })
}

/// A page allocation, a pinned user range or a kernel mapping the operating system made.
pub type OsToken = u64;

/// `nv_usermap_access_params_t` and the other arguments of
/// `nv_add_mapping_context_to_file` for a system memory mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappingContext {
    /// The descriptor of the file the mapping will be made through.
    pub descriptor: i32,
    /// `NV_PROTECT_*` (3 read and write).
    pub protection: u32,
    pub pages: OsToken,
    /// First page of the allocation the mapping covers.
    pub page_index: u64,
    /// The address `NV_ESC_RM_MAP_MEMORY` returned.
    pub address: u64,
    pub size: u64,
    /// The request's offset, rounded down to a page.
    pub offset: u64,
    /// The pages covered: base address and length.
    pub area_base: u64,
    pub area_size: u64,
    /// `NVOS33_FLAGS_CACHING_TYPE` of the request after the dispatcher (6 default).
    pub caching: u32,
}

/// The operating-system side of memory objects: the functions of the open kernel interface
/// layer the original calls on these paths, plus the two hardware operations of this slice.
pub trait OsMemory {
    /// `nv_alloc_pages` of `count` 4 KiB pages in granules of `page` bytes (zeroed,
    /// encrypted as the host is; `node` is a NUMA node or -1).
    fn alloc_pages(
        &mut self,
        gpu: u32,
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        node: i32,
    ) -> Result<OsToken, NvStatus>;
    /// `nv_free_pages`.
    fn free_pages(&mut self, gpu: u32, pages: OsToken, count: u64, contiguous: bool, cache: u32);
    /// Retains one RM-object reference on a driver-owned shared `OsToken` (e.g. RUSD buffer).
    fn retain_shared_pages(&mut self, _pages: OsToken) -> NvStatus {
        status::NOT_SUPPORTED
    }
    /// Drops one RM-object reference on a driver-owned shared `OsToken` without marking the
    /// underlying driver allocation as freed.
    fn release_shared_pages(&mut self, _pages: OsToken) {}
    /// `nv_alloc_kernel_mapping` of `size` bytes from the start of the allocation.
    fn kernel_map(&mut self, gpu: u32, pages: OsToken, size: u64) -> Result<(), NvStatus>;
    /// The address of the kernel mapping [`Self::kernel_map`] made. A provider that does
    /// not track one answers NOT_SUPPORTED (the default).
    fn kernel_address(&mut self, _pages: OsToken) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// `nv_free_kernel_mapping`.
    fn kernel_unmap(&mut self, gpu: u32, pages: OsToken);
    /// `nv_alloc_user_mapping`: the address `NV_ESC_RM_MAP_MEMORY` returns (in the open
    /// layer the physical address of the page plus the offset).
    fn user_map(
        &mut self,
        pages: OsToken,
        page_index: u64,
        page_offset: u32,
        size: u64,
        protection: u32,
    ) -> Result<u64, NvStatus>;
    /// `nv_free_user_mapping`.
    fn user_unmap(&mut self, pages: OsToken, address: u64);
    /// `os_match_mmap_offset`: the page of the allocation at this address.
    fn match_offset(&mut self, pages: OsToken, address: u64) -> Option<u64>;
    /// `nv_add_mapping_context_to_file` on the control node's state.
    fn add_context(&mut self, context: &MappingContext) -> NvStatus;
    /// `os_lock_user_pages`.
    fn lock_user_pages(
        &mut self,
        address: u64,
        count: u64,
        writable: bool,
    ) -> Result<OsToken, NvStatus>;
    /// `os_unlock_user_pages`.
    fn unlock_user_pages(&mut self, lock: OsToken, count: u64, writable: bool);
    /// `os_lookup_user_io_memory`, asked when the pinning answers INVALID_ADDRESS.
    fn lookup_user_io(&mut self, address: u64, count: u64) -> NvStatus;
    /// `nv_register_user_pages` for a pinned range; `unprotected` asks for memory that
    /// is not encrypted (NVOS02 MEMORY_PROTECTION UNPROTECTED).
    fn register_user_pages(
        &mut self,
        gpu: u32,
        lock: OsToken,
        count: u64,
        unprotected: bool,
    ) -> Result<OsToken, NvStatus>;
    /// `nv_unregister_user_pages`.
    fn unregister_user_pages(&mut self, gpu: u32, pages: OsToken, count: u64);
    /// Page-table memory for the range `[base, base + size)` of an address space, for a
    /// reservation that is neither lazy nor externally managed (`mmuWalkReserveEntries`,
    /// from the memory manager's page-level pools, which are framebuffer memory).
    fn reserve_page_tables(&mut self, gpu: u32, base: u64, size: u64) -> NvStatus;
    /// Hardware: the three cache operations the original issues when GPU-cacheable system
    /// memory is released (BAR0 0x70000, 0x70010 and 0x70004 each written 1 and polled).
    fn flush_gpu_cache(&mut self, gpu: u32);
    /// Resolves a POSIX file descriptor in the calling process to the `owner` token of the
    /// `/dev/nvidiactl` file it refers to, or `None` if invalid or not a control node file.
    fn ctl_fd_owner(&self, _fd: i32) -> Option<u64> {
        None
    }
    /// Hardware: a CPU mapping of video memory through BAR1 (`kbusMapFbAperture`); the
    /// address `NV_ESC_RM_MAP_MEMORY` returns.
    fn map_video(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        descriptor: i32,
    ) -> Result<u64, NvStatus>;
    /// Hardware: a CPU mapping of discontiguous (`scatter_id != 0`) video memory segments
    /// through BAR1 into a single contiguous user VMA.
    fn map_video_scatter(
        &mut self,
        _gpu: u32,
        _extents: &[Extent],
        _descriptor: i32,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Hardware: the end of such a mapping.
    fn map_pascal_userd(
        &mut self,
        _gpu: u32,
        _address: u64,
        _length: u64,
        _descriptor: i32,
        _owner: u64,
        _block: u32,
    ) -> Result<(u64, u64), NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unmap_pascal_userd(&mut self, _cookie: u64) {}
    fn unmap_video(&mut self, gpu: u32, address: u64);
    /// Hardware: a *kernel* CPU mapping of video memory through BAR1, for a kernel client
    /// with no device-node file (`nvidia-modeset`). The address is a kernel virtual
    /// address, unlike [`Self::map_video`], which returns the BAR1 physical address for a
    /// user `mmap`. A provider without one answers NOT_SUPPORTED (the default).
    fn kernel_map_video(&mut self, _gpu: u32, _offset: u64, _length: u64) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Hardware: the end of a kernel BAR1 mapping made by [`Self::kernel_map_video`].
    fn kernel_unmap_video(&mut self, _gpu: u32, _address: u64) {}
    /// Hardware: a CPU mapping of a BAR0 register window (`0xc361` usermode doorbell or
    /// `0x90e6` PMC page); returns the physical address (`BAR0 + offset`) and attaches an
    /// IO mapping context to `descriptor` (the device-node file).
    fn map_register(
        &mut self,
        _gpu: u32,
        _offset: u64,
        _length: u64,
        _write_only: bool,
        _descriptor: i32,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Hardware: a CPU mapping of the doorbell page in BAR1 (Hopper and later), byte `offset` into it. There its write
    /// stays behind the client's earlier writes to BAR1 (USERD, pushbuffer), which a write to BAR0 can overtake inside
    /// the GPU. An error: there is none, use the BAR0 one.
    fn map_doorbell(
        &mut self,
        _gpu: u32,
        _offset: u64,
        _length: u64,
        _descriptor: i32,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Hardware: the end of a BAR0 register-window mapping.
    fn unmap_register(&mut self, _gpu: u32, _address: u64) {}
    /// Stores `bytes` at byte `offset` of a page allocation through its kernel mapping
    /// (`memdescGetKernelMapping`, else `memmgrMemBeginTransfer`/`EndTransfer`): how the
    /// channel code writes a notification record into a client's notifier (0xc36f0108,
    /// `kchannelUpdateNotifierMem_IMPL`). A provider without that access answers
    /// NOT_SUPPORTED, which is the default.
    fn kernel_write(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
        _bytes: &[u8],
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }
    /// Reads `bytes.len()` bytes from byte `offset` of a page allocation through its kernel
    /// mapping (`memdescGetKernelMapping`), or answers `NOT_SUPPORTED` if unavailable.
    fn kernel_read(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
        _bytes: &mut [u8],
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }
    /// Reads a kernel-space `NVOS10_EVENT_KERNEL_CALLBACK_EX` (`{ func, arg }`) pair
    /// for class `0x7e` (`NV01_EVENT_KERNEL_CALLBACK_EX`) when invoked by a kernel caller.
    fn read_kernel_callback_ex(&self, _addr: u64) -> Option<(u64, u64)> {
        None
    }
    /// Notifies the OS/kernel layer that a kernel callback event registration (`0x78`/`0x7e`)
    /// is being destroyed so queued callbacks for `(client, handle)` can be neutralized/drained.
    fn cancel_kernel_event(&mut self, _gpu: u32, _client: u32, _handle: u32) {}
    /// Kernel-mode `NvRmMapMemory` (`NVOS33`, `caller.is_kernel()`) for system memory:
    /// maps the allocation into kernel virtual address space and returns `va + offset`.
    fn kernel_map_va(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
        _length: u64,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Kernel-mode `NvRmMapMemory` (`NVOS33`, `flags & 0x4000` `MEM_SPACE_USER`): return raw BAR1 CPU physical address.
    fn kernel_video_phys(
        &mut self,
        _gpu: u32,
        _offset: u64,
        _length: u64,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Reads an 8-byte little-endian value from a system-memory allocation at `offset`.
    fn kernel_read_u64(&self, _pages: OsToken, _offset: u64) -> Option<u64> {
        None
    }
    /// Kernel-mode `NvRmMapMemory` (`NVOS33`) for BAR0 registers: `ioremap` and return kernel VA.
    fn kernel_map_register(
        &mut self,
        _gpu: u32,
        _offset: u64,
        _length: u64,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Kernel-mode `NvRmUnmapMemory` (`NVOS34`) for IO mappings (`ioremap`/`ioremap_wc`).
    fn kernel_unmap_io(&mut self, _address: u64) {}
    /// Resolves (and lazily DMA-maps for `gpu`) the 4 KiB-aligned GPU-visible address of
    /// `page_index` inside a system-memory allocation (`nv_rs_rmapi_os_page_dma`).
    fn page_dma(&mut self, _gpu: u32, _pages: OsToken, _page_index: u64) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Signals an OS/RM notification handle associated with a deferred semaphore waiter.
    fn signal_event(&mut self, _notif_handle: u64) {}
    /// Posts a dataless OS event to the `nv_rs_rmapi_file*` token from `OsEvent::file`.
    fn post_os_event_file(&mut self, _file: u64) {}
}

/// No operating-system side: page allocation and pinning are unavailable.
pub struct NoOs;
impl OsMemory for NoOs {
    fn alloc_pages(
        &mut self,
        _: u32,
        _: u64,
        _: u64,
        _: bool,
        _: u32,
        _: i32,
    ) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
    fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
    fn user_map(&mut self, _: OsToken, _: u64, _: u32, _: u64, _: u32) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn user_unmap(&mut self, _: OsToken, _: u64) {}
    fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
        None
    }
    fn add_context(&mut self, _: &MappingContext) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
    fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn register_user_pages(
        &mut self,
        _: u32,
        _: OsToken,
        _: u64,
        _: bool,
    ) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
    fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn flush_gpu_cache(&mut self, _: u32) {}
    fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unmap_video(&mut self, _: u32, _: u64) {}
}

/// What a memory object holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    /// Frames of the physical memory allocator.
    Video {
        offset: u64,
        bytes: u64,
        page: u64,
        pte_kind: u8,
        /// `0` when physically contiguous at `offset..offset + bytes`; otherwise 1-based
        /// head slot index into [`Table::scatter_segments`].
        scatter_id: u32,
    },
    /// A BAR0 register window (`0xc361` VOLTA_USERMODE_A or `0x90e6` GF100_SUBDEVICE_MASTER).
    Register {
        offset: u64,
        bytes: u64,
        write_only: bool,
        /// The client asked for the doorbell in BAR1 (`NV_HOPPER_USERMODE_A_PARAMS.bBar1Mapping`).
        bar1: bool,
        /// `NV01_MEMORY_LOCAL_PRIVILEGED` (`0x3f`): non-admin clients may only map
        /// the 64 KiB register-compatibility window.
        compat_window: bool,
    },
    /// Pages of the operating system.
    System {
        pages: OsToken,
        contiguous: bool,
        cache: u32,
        gpu_cacheable: bool,
        kernel_mapped: bool,
        shared: bool,
    },
    /// A range of an address space (the 0x90f1 object `space`); no range when the
    /// original made the object without one. `pte_kind` records the virtual surface's
    /// PTE kind (`memmgrChooseKind_TU102` / `NVOS32_ATTR_FORMAT`) for `NVOS46_FLAGS` bit 3.
    /// `sparse` records `NVOS32_ALLOC_FLAGS_SPARSE` (`0x0400_0000`) so unmapped PDEs/PTEs
    /// in the range use MMU v2 `VOL=1, VALID=0` (`0x8`) instead of faulting.
    Virtual {
        space: u32,
        range: Option<Extent>,
        pte_kind: u8,
        page_size: u64,
        sparse: bool,
        permanently_frozen: bool,
        /// Cached hardware root `(space_pdb, space_id)` captured at allocation / PDB commit /
        /// freeze / VA-space teardown so freeing a frozen sparse reservation after its VA space
        /// is destroyed still retains the exact `(gpu, space_pdb, space_id)` key.
        root_pdb: Option<u64>,
        root_space_id: u64,
    },
    /// A sparse virtual range whose hardware retirement could not be confirmed while `dma_maps`
    /// could not allocate a retry record; quarantined by GPU + hardware-root identity
    /// `(space_pdb, space_id)` so no client sharing that root can reuse the VA range.
    QuarantinedVirtual {
        space_pdb: u64,
        space_id: u64,
        range: Extent,
        permanently_frozen: bool,
    },
    /// Pinned user pages.
    UserPages {
        lock: OsToken,
        pages: OsToken,
        writable: bool,
    },
}

/// Returns `true` if a quarantined range keyed by `(obj_gpu, obj_pdb, obj_sid)` applies to a
/// target allocation on `(gpu, space_pdb, space_id)`.
///
/// On a shared native default root (`space_pdb == 0`), all clients on the same GPU share one
/// hardware page directory regardless of their per-Device software `space_id`. For distinct
/// explicit/SplitVAS roots (`space_pdb != 0`), matching requires the same root (and matching
/// nonzero `space_id` when both are known so recycled root addresses stay isolated).
pub fn hw_space_matches(
    obj_gpu: u32,
    obj_pdb: u64,
    obj_sid: u64,
    gpu: u32,
    space_pdb: u64,
    space_id: u64,
) -> bool {
    if obj_gpu != gpu {
        return false;
    }
    if obj_sid != 0 && space_id != 0 && obj_sid == space_id {
        return true;
    }
    if obj_pdb != space_pdb {
        return false;
    }
    if space_pdb != 0 && space_id != 0 && obj_sid != 0 {
        obj_sid == space_id
    } else {
        true
    }
}

/// One memory object (the resource server holds its handle).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Object {
    pub client: u32,
    pub handle: u32,
    pub gpu: u32,
    /// Bytes of the object (`Memory::Length`).
    pub size: u64,
    pub backing: Backing,
    /// The ThirdPartyP2P object the video memory is registered with (0x503c0104).
    pub p2p: u32,
    /// True when created via `NV_ESC_RM_DUP_OBJECT`; freeing does not release backing storage.
    pub duped: bool,
}

/// How a video memory object counts in `NV2080_CTRL_GPU_PID_INFO_VIDEO_MEMORY_USAGE_DATA`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoShare {
    /// The only object on its memory: `memPrivate`.
    Private,
    /// Shared, and this object allocated it (`isMemDescOwner`): `memSharedOwned`.
    Owned,
    /// Shared, and this object is a duplicate: `memSharedDuped`.
    Duped,
}

/// One CPU mapping `NV_ESC_RM_MAP_MEMORY` made (the resource server's `RsCpuMapping`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub client: u32,
    pub memory: u32,
    /// The address the request returned; `NV_ESC_RM_UNMAP_MEMORY` names the mapping by it.
    pub address: u64,
    pub video: bool,
    /// True when created by a kernel caller (e.g. `kernel_map_register` / `kernel_map_va`).
    pub kernel: bool,
    /// True for kernel `NVOS33_FLAGS_MEM_SPACE_USER` (`0x4000`) mappings that returned a raw
    /// BAR1 physical address without calling `ioremap_wc`.
    pub phys_only: bool,
    /// True when the mapping is a kernel `ioremap` of a video/register aperture with no
    /// object-table entry to look up at unmap (channel USERD through `kernel_map_video`).
    pub kernel_io: bool,
    /// GPU file's unique USERD VMA key; zero for other mappings.
    pub userd_cookie: u64,
}

/// Compact physical-only subset of [`Backing`] stored inside [`DmaBackingRef`] and
/// [`super::gpu::DmaMapRecord::phys_backing`] so DMA records stay well below LLVM's `memcpy`
/// threshold and keep kernel stack frames bounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysBacking {
    Video {
        offset: u64,
        bytes: u64,
        page: u64,
        pte_kind: u8,
        scatter_id: u32,
    },
    System {
        pages: OsToken,
        contiguous: bool,
        cache: u32,
        gpu_cacheable: bool,
        kernel_mapped: bool,
        shared: bool,
    },
    UserPages {
        lock: OsToken,
        pages: OsToken,
        writable: bool,
    },
}

impl PhysBacking {
    pub fn from_backing(backing: Backing) -> Option<Self> {
        match backing {
            Backing::Video {
                offset,
                bytes,
                page,
                pte_kind,
                scatter_id,
            } => Some(Self::Video {
                offset,
                bytes,
                page,
                pte_kind,
                scatter_id,
            }),
            Backing::System {
                pages,
                contiguous,
                cache,
                gpu_cacheable,
                kernel_mapped,
                shared,
            } => Some(Self::System {
                pages,
                contiguous,
                cache,
                gpu_cacheable,
                kernel_mapped,
                shared,
            }),
            Backing::UserPages {
                lock,
                pages,
                writable,
            } => Some(Self::UserPages {
                lock,
                pages,
                writable,
            }),
            Backing::Register { .. }
            | Backing::Virtual { .. }
            | Backing::QuarantinedVirtual { .. } => None,
        }
    }

    pub fn into_backing(self) -> Backing {
        match self {
            Self::Video {
                offset,
                bytes,
                page,
                pte_kind,
                scatter_id,
            } => Backing::Video {
                offset,
                bytes,
                page,
                pte_kind,
                scatter_id,
            },
            Self::System {
                pages,
                contiguous,
                cache,
                gpu_cacheable,
                kernel_mapped,
                shared,
            } => Backing::System {
                pages,
                contiguous,
                cache,
                gpu_cacheable,
                kernel_mapped,
                shared,
            },
            Self::UserPages {
                lock,
                pages,
                writable,
            } => Backing::UserPages {
                lock,
                pages,
                writable,
            },
        }
    }
}

/// Minimal backing reference retained by a live hardware-mapped [`DmaMapping`] so the
/// underlying VRAM/system/user-page storage stays alive and tracked even when mapped through
/// a `ContextDma` alias whose target memory handle is freed before the DMA mapping is removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaBackingRef {
    pub gpu: u32,
    pub size: u64,
    pub backing: PhysBacking,
}

impl DmaBackingRef {
    pub fn from_object(obj: &Object) -> Option<Self> {
        PhysBacking::from_backing(obj.backing).map(|backing| Self {
            gpu: obj.gpu,
            size: obj.size,
            backing,
        })
    }

    pub fn to_object(self) -> Object {
        Object {
            client: 0,
            handle: 0,
            gpu: self.gpu,
            size: self.size,
            backing: self.backing.into_backing(),
            p2p: 0,
            duped: false,
        }
    }
}

/// Computes the validated page-aligned DMA byte span for `NV_ESC_RM_MAP_MEMORY_DMA`,
/// shared by `Node::map_memory_dma` and split-RM (`gsp_route::map_dma_ga10x_no_flush`) so
/// installed hardware PTE spans and recorded `DmaMapping::mapped_size` teardown spans match.
pub fn validate_dma_map_aligned_len(
    mem_size: u64,
    eff_offset: u64,
    req_len: u64,
    dma_range: Option<Extent>,
    reply_va: Option<u64>,
) -> Result<u64, NvStatus> {
    if eff_offset > mem_size {
        return Err(status::INVALID_ARGUMENT);
    }
    let page_off = eff_offset & 0xfff;
    let aligned_off = eff_offset & !0xfff;
    let avail = mem_size - eff_offset;
    let map_len = if let Some(range) = dma_range {
        let va = reply_va.unwrap_or(0);
        if va < range.base || va > range.last {
            return Err(status::INVALID_ARGUMENT);
        }
        let range_avail = range.last.saturating_sub(va).saturating_add(1);
        if req_len != 0 {
            let requested = req_len.min(avail);
            if requested > range_avail {
                return Err(status::INVALID_ARGUMENT);
            }
            requested
        } else {
            avail.min(range_avail)
        }
    } else if req_len != 0 {
        req_len.min(avail)
    } else {
        avail
    };
    let aligned_len = page_off
        .saturating_add(map_len)
        .div_ceil(0x1000)
        .saturating_mul(0x1000)
        .min(mem_size.saturating_sub(aligned_off));
    if let Some(range) = dma_range {
        let va_base = reply_va.unwrap_or(0) & !0xfff;
        let range_aligned_avail = range.last.saturating_sub(va_base).saturating_add(1);
        if aligned_len > range_aligned_avail {
            return Err(status::INVALID_ARGUMENT);
        }
    }
    Ok(aligned_len)
}

/// Effective hardware page-table root identity for a DMA mapping record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaRoot {
    /// Pre-GSP / shared hardware page directory (`0` for the GPU's single `rm_default_pdb`,
    /// or a non-zero externally owned PDB physical address).
    SharedPdb(u64),
    /// Split-RM explicit kernel-managed `0x90f1` VA space root, keyed by `space_id`.
    ExplicitSpace(u64),
    /// Split-RM implicit default VA space root, keyed by the Device's shared monotonic
    /// `default_space_id` (`hClientShare`-aliased Devices resolve to the same ID while
    /// independent Devices get distinct IDs).
    DeviceDefaultSpace(u64),
    /// Fallback split-RM per-device implicit default VA space root when no `default_space_id`
    /// was recorded, keyed by `(client, device)`.
    DeviceDefault { client: u32, device: u32 },
}

/// One dynamic GPU VA mapping created by `NV_ESC_RM_MAP_MEMORY_DMA` (`0x57`) on an
/// un-ranged virtual memory handle (e.g. `0x70` `NV01_MEMORY_VIRTUAL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaMapping {
    pub client: u32,
    /// Originating `0x0080` Device handle from `NV_ESC_RM_MAP_MEMORY_DMA` (resolved from
    /// any `0x2080` Subdevice handle), used by split-RM implicit teardown to target only
    /// that device's default VAS root when `space == 0` or `space` has no VAS root.
    pub device: u32,
    pub space: u32,
    /// Backing GPU ID whose hardware page directory (`root`) holds this mapping.
    pub gpu: u32,
    /// PCI attachment incarnation of `gpu` when this mapping was created (`0` if unspecified).
    pub gpu_incarnation: u64,
    /// Effective hardware root identity (shared `rm_default_pdb` on pre-GSP GPUs, explicit
    /// `0x90f1` `space_id`, or per-device default VAS root on split-RM GPUs).
    pub root: DmaRoot,
    pub dma: u32,
    pub memory: u32,
    pub base: u64,
    pub last: u64,
    /// Actual installed DMA byte span (may be smaller than `last - base + 1` when clamped
    /// to a ranged virtual object or padded for VA reservation alignment).
    pub mapped_size: u64,
    /// True when this dynamic DMA mapping owns/reserves VA space directly (e.g. un-ranged `0x70`
    /// `NV01_MEMORY_VIRTUAL`); false for sub-mappings inside an already-ranged `Backing::Virtual`.
    pub reserves_va: bool,
    /// True when GPU TLB rollback for this range was unconfirmed (`0x65`); the VA range stays
    /// quarantined and cannot be replaced, unmapped, or reused until GPU teardown/quiesce.
    pub quarantined: bool,
    /// True when an unconfirmed prior PCI incarnation retired without DMA-drain or disconnect
    /// proof; this quarantined entry stays permanently reserved even after a later replacement
    /// incarnation at the same `gpu` slot confirms quiescence.
    pub permanently_frozen: bool,
    /// Resolved backing storage referenced by live hardware PTEs (`mapped_size > 0`).
    /// Keeps the backing alive across `ContextDma` alias handle frees and preserves it for
    /// replacement/unmap/quarantine without re-resolving potentially freed or reused handles.
    pub backing: Option<DmaBackingRef>,
}

pub const OBJECTS: usize = 2560;
pub const MAPPINGS: usize = 3072;

/// Owning UVM range for a backing pin committed by `map_external` (`uvm_live_mapping: true`)
/// or by a failed `unmap_external` TLB invalidation / kept page tree (`uvm_live_mapping: false`),
/// allowing a subsequent confirmed unmap or VA-space teardown to release ONLY its own pin
/// without disturbing pins owned by other ranges sharing the same backing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UvmPinRange {
    pub gpu_va_space: u64,
    pub base: u64,
    pub length: u64,
}

/// Slot in `Table::dma_quarantine_pins`: either pre-reserved before PTE writes so
/// unconfirmed rollback can retain backings without allocating on failure, or actively pinned
/// against `quarantine_gpu` (which may differ from `obj.gpu` for sysmem or peer VRAM).
/// Keeps `uvm_live_mapping` alongside `permanently_frozen` so `QuarantinePinSlot` payload stays
/// <= 128 bytes (zero compiler-emitted `memcpy` in kernel builds).
#[derive(Clone, Copy)]
enum QuarantinePinSlot {
    Reserved,
    Pinned {
        quarantine_gpu: u32,
        /// Owning GPU attachment incarnation (`0` when not bound to a specific attachment).
        incarnation: u64,
        obj: Object,
        permanently_frozen: bool,
        uvm_live_mapping: bool,
        uvm_range: Option<UvmPinRange>,
    },
}

/// Pre-allocated pin slots reserved before programming DMA PTEs so an unconfirmed rollback
/// (`0x65`) can pin both attempted and replaced backings infallibly.
#[derive(Clone, Copy, Debug)]
pub struct DmaPinReservation {
    slots: [Option<usize>; 2],
    count: usize,
}

/// Per-`objects`-slot fallback quarantine metadata pre-allocated during [`Table::insert`] so
/// a kept UVM page tree can pin an existing live RM memory object infallibly even when
/// `dma_quarantine_pins` cannot grow under OOM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InlineQuarantinePin {
    active: bool,
    /// True when this `(0, 0)` orphan slot is also retained for a live channel's sysmem USERD,
    /// so GPU quiescence must not free OS pages while the channel lives, and channel exit must
    /// not free OS pages while `active` is still set.
    userd_orphan: bool,
    quarantine_gpu: u32,
    incarnation: u64,
    /// PCI attachment incarnation of `objects[slot].gpu` captured at `Table::insert` time
    /// (`0` if unspecified), kept out-of-band here so `Object` / `QuarantinePinSlot` never grow.
    object_incarnation: u64,
    permanently_frozen: bool,
}

impl InlineQuarantinePin {
    const EMPTY: Self = Self {
        active: false,
        userd_orphan: false,
        quarantine_gpu: 0,
        incarnation: 0,
        object_incarnation: 0,
        permanently_frozen: false,
    };
}

/// The memory objects and CPU mappings of a node.
pub struct Table<A: RmAlloc = DefaultAlloc> {
    pub objects: Slab<Object, 0, A>,
    /// O(1) chained hash index over `objects` keyed by `(client, handle)`.
    obj_index: HandleIndex<A>,
    /// Per-`objects`-slot count of live `dma_mappings` referencing that object (as `dma` or
    /// `memory`), allowing `remove()` to skip scanning `dma_mappings` when zero.
    dma_refs: DynVec<u32, A>,
    dma_refs_disabled: bool,
    /// Per-`objects`-slot fallback quarantine pin pre-allocated on `insert()` so a kept page
    /// tree can retain an existing object's backing with zero allocation under OOM.
    inline_quarantine: DynVec<InlineQuarantinePin, A>,
    pub mappings: Slab<Mapping, 0, A>,
    pub dma_mappings: Slab<DmaMapping, 0, A>,
    /// O(1) chained hash index over `dma_mappings` keyed by `(client, dma_base_key(base))`.
    dma_index: HandleIndex<A>,
    pub last_unmap_dma_size: u64,
    /// Backings currently pinned by in-flight FD export slots (prevents premature release
    /// when the exporting handle is freed before the peer imports the FD).
    export_pins: Slab<(u32, Backing), 0, A>,
    /// Backings pinned by quarantined DMA mappings whose GPU TLB rollback was unconfirmed
    /// (`0x65`); keeps OS pages, user locks, and VRAM ranges alive until GPU quiescence/teardown.
    dma_quarantine_pins: Slab<QuarantinePinSlot, 0, A>,
    /// Physical segment chains for non-contiguous video allocations (`scatter_id != 0`).
    scatter_segments: Slab<ScatterSegment, 0, A>,
    scratch: DynVec<Extent, A>,
    scatter_id_scratch: DynVec<u32, A>,
    /// Cached sorted, disjoint, maximally-merged occupied video extents for `video_cache_gpu`.
    /// When `video_cache_valid` is true, `video_cache[..video_cache_len]` matches the exact
    /// output of `collect_video_extents + sort_extents_by_base + merge_sorted_extents`.
    video_cache_gpu: u32,
    video_cache_valid: bool,
    video_cache_len: usize,
    video_cache: DynVec<Extent, A>,
    /// Duplicate/overlapping video extents (e.g. Wayland DMA-BUF swapchain dupes/pins) kept
    /// separately so freeing unrelated allocations or dupes never triggers a full cache rebuild.
    video_aliases: DynVec<Extent, A>,
    video_aliases_len: usize,
    video_aliases_overflow: bool,
    /// 4-slot LRU cache of sorted, disjoint, maximally-merged occupied virtual extents per
    /// `(client, space)` covering `Backing::Virtual` + `reserves_va` `dma_mappings`.
    virt_caches: [VirtCacheSlot<A>; VIRT_CACHE_SLOTS],
    virt_cache_tick: u64,
    /// Current bound PCI attachment incarnation per `gpu_id` (`0` = unspecified/offline tests),
    /// automatically stamped onto newly created virtual objects, DMA mappings, and RM quarantine
    /// pins so retiring an old incarnation never freezes a replacement GPU's records.
    gpu_incarnations: DynVec<(u32, u64), A>,
}

impl<A: RmAlloc> Default for Table<A> {
    fn default() -> Self {
        Self::new()
    }
}

/// Canonical identity check for whether two memory objects share the same underlying
/// OS pages, pinned user range, or GPU VRAM extent.
pub fn backing_shares_resource(gpu_a: u32, a: Backing, gpu_b: u32, b: Backing) -> bool {
    match (a, b) {
        (Backing::System { pages: pa, .. }, Backing::System { pages: pb, .. }) => {
            pa != 0 && pa == pb
        }
        (Backing::UserPages { lock: la, .. }, Backing::UserPages { lock: lb, .. }) => {
            la != 0 && la == lb
        }
        (
            Backing::Video {
                offset: oa,
                bytes: ba,
                scatter_id: sa,
                ..
            },
            Backing::Video {
                offset: ob,
                bytes: bb,
                scatter_id: sb,
                ..
            },
        ) => gpu_a == gpu_b && ba != 0 && oa == ob && ba == bb && sa == sb,
        _ => false,
    }
}

impl<A: RmAlloc> Table<A> {
    pub const fn new() -> Self {
        Self {
            objects: Slab::new(),
            obj_index: HandleIndex::new(),
            dma_refs: DynVec::new(),
            dma_refs_disabled: false,
            inline_quarantine: DynVec::new(),
            mappings: Slab::new(),
            dma_mappings: Slab::new(),
            dma_index: HandleIndex::new(),
            last_unmap_dma_size: 0,
            export_pins: Slab::new(),
            dma_quarantine_pins: Slab::new(),
            scatter_segments: Slab::new(),
            scratch: DynVec::new(),
            scatter_id_scratch: DynVec::new(),
            video_cache_gpu: 0,
            video_cache_valid: false,
            video_cache_len: 0,
            video_cache: DynVec::new(),
            video_aliases: DynVec::new(),
            video_aliases_len: 0,
            video_aliases_overflow: false,
            virt_caches: [
                VirtCacheSlot::new(),
                VirtCacheSlot::new(),
                VirtCacheSlot::new(),
                VirtCacheSlot::new(),
            ],
            virt_cache_tick: 0,
            gpu_incarnations: DynVec::new(),
        }
    }

    /// Pre-reserves space for `gpu_id`'s incarnation entry so [`Self::set_gpu_incarnation`]
    /// cannot fail after a bind is admitted.
    pub fn reserve_gpu_incarnation(&mut self, gpu_id: u32) -> bool {
        if self
            .gpu_incarnations
            .iter()
            .any(|&(id, inc)| inc == 0 || id == gpu_id)
        {
            return true;
        }
        self.gpu_incarnations
            .try_reserve(self.gpu_incarnations.len().saturating_add(1))
    }

    /// Records the active PCI attachment incarnation for `gpu_id`, growing storage if needed.
    /// Returns `false` only on allocation failure.
    pub fn set_gpu_incarnation_checked(&mut self, gpu_id: u32, incarnation: u64) -> bool {
        if let Some(slot) = self
            .gpu_incarnations
            .iter_mut()
            .find(|(id, inc)| *inc != 0 && *id == gpu_id)
        {
            slot.1 = incarnation;
            return true;
        }
        if incarnation == 0 {
            return true;
        }
        if let Some(slot) = self.gpu_incarnations.iter_mut().find(|(_, inc)| *inc == 0) {
            *slot = (gpu_id, incarnation);
            return true;
        }
        self.gpu_incarnations.try_push((gpu_id, incarnation))
    }

    /// Records the active PCI attachment incarnation for `gpu_id`.
    pub fn set_gpu_incarnation(&mut self, gpu_id: u32, incarnation: u64) {
        let _ = self.set_gpu_incarnation_checked(gpu_id, incarnation);
    }

    /// Clears the active incarnation for `gpu_id` only if it still matches `incarnation`.
    pub fn clear_gpu_incarnation_if(&mut self, gpu_id: u32, incarnation: u64) {
        if incarnation == 0 {
            return;
        }
        for slot in self.gpu_incarnations.iter_mut() {
            if slot.0 == gpu_id && slot.1 == incarnation {
                *slot = (0, 0);
            }
        }
    }

    /// Returns the active PCI attachment incarnation for `gpu_id` (`0` if unspecified).
    pub fn current_gpu_incarnation(&self, gpu_id: u32) -> u64 {
        self.gpu_incarnations
            .iter()
            .find(|&&(id, inc)| inc != 0 && id == gpu_id)
            .map_or(0, |&(_, inc)| inc)
    }

    /// Returns the incarnation captured when `objects[slot]` was inserted (`0` if unspecified).
    pub fn object_incarnation_at(&self, slot: usize) -> u64 {
        self.inline_quarantine
            .as_slice()
            .get(slot)
            .map_or(0, |p| p.object_incarnation)
    }

    /// Returns the incarnation captured when `(client, handle)` was inserted (`0` if unspecified).
    pub fn object_incarnation(&self, client: u32, handle: u32) -> u64 {
        self.obj_slot(client, handle)
            .map_or(0, |slot| self.object_incarnation_at(slot))
    }

    /// Releases the scatter segment chain owned by `scatter_id` (no-op if `0`).
    pub fn free_scatter_id(&mut self, scatter_id: u32) {
        if scatter_id != 0 {
            free_scatter_chain(&mut self.scatter_segments, scatter_id);
        }
    }

    /// Releases the scatter segment chain of a video backing when its last reference drops.
    pub fn release_video_scatter(&mut self, backing: Backing) {
        if let Backing::Video { scatter_id, .. } = backing {
            self.free_scatter_id(scatter_id);
        }
    }

    /// Number of currently live scatter segment slots (for leak checks in tests).
    #[cfg(test)]
    pub fn scatter_segment_count(&self) -> usize {
        self.scatter_segments.iter().flatten().count()
    }

    /// Resolves `byte_off` within a `Backing::Video` object to `(phys_addr, seg_avail)`,
    /// where `seg_avail` is the remaining contiguous bytes from `phys_addr` in that segment.
    pub fn video_phys_at(&self, object: &Object, byte_off: u64) -> Option<(u64, u64)> {
        let Backing::Video {
            offset,
            bytes,
            scatter_id,
            ..
        } = object.backing
        else {
            return None;
        };
        let rem = bytes.checked_sub(byte_off)?;
        if rem == 0 {
            return None;
        }
        if scatter_id == 0 {
            return Some((offset.checked_add(byte_off)?, rem));
        }
        let mut id = scatter_id;
        let mut guard = self.scatter_segments.len();
        while id != 0 && guard > 0 {
            guard -= 1;
            let seg = self
                .scatter_segments
                .as_slice()
                .get((id - 1) as usize)
                .and_then(|s| s.as_ref())?;
            let seg_len = seg
                .extent
                .last
                .checked_sub(seg.extent.base)?
                .checked_add(1)?;
            if byte_off >= seg.logical_offset {
                let within = byte_off - seg.logical_offset;
                if within < seg_len {
                    let phys = seg.extent.base.checked_add(within)?;
                    let avail = (seg_len - within).min(rem);
                    return Some((phys, avail));
                }
            }
            id = seg.next;
        }
        None
    }

    /// Visits every physical sub-range of `object` overlapping `[start_off, start_off + length)`
    /// in a single O(S) pass over the scatter chain, passing `(delta_from_start, phys_addr, chunk_len)`.
    pub fn visit_video_range(
        &self,
        object: &Object,
        start_off: u64,
        length: u64,
        visit: impl FnMut(u64, u64, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        visit_video_range_in_slab(&self.scatter_segments, object, start_off, length, visit)
    }

    /// Collects every physical sub-range of `object` overlapping `[start_off, start_off + length)`
    /// into `self.scratch` as inclusive physical `Extent`s and returns the slice.
    pub fn collect_video_range_extents(
        &mut self,
        object: &Object,
        start_off: u64,
        length: u64,
    ) -> Result<&[Extent], NvStatus> {
        self.scratch.clear();
        let scratch = &mut self.scratch;
        visit_video_range_in_slab(
            &self.scatter_segments,
            object,
            start_off,
            length,
            |_delta, phys, chunk| {
                let last = phys
                    .checked_add(chunk.checked_sub(1).ok_or(status::INVALID_ARGUMENT)?)
                    .ok_or(status::INVALID_BASE)?;
                if !scratch.try_push(Extent { base: phys, last }) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
                Ok(())
            },
        )?;
        Ok(self.scratch.as_slice())
    }

    /// Visits every physical extent of a video allocation in logical order.
    pub fn visit_video_extents(
        &self,
        offset: u64,
        bytes: u64,
        scatter_id: u32,
        mut visit: impl FnMut(Extent) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        if bytes == 0 {
            return Ok(());
        }
        if scatter_id == 0 {
            return visit(Extent {
                base: offset,
                last: offset.saturating_add(bytes - 1),
            });
        }
        let mut id = scatter_id;
        let mut guard = self.scatter_segments.len();
        while id != 0 && guard > 0 {
            guard -= 1;
            let Some(seg) = self
                .scatter_segments
                .as_slice()
                .get((id - 1) as usize)
                .and_then(|s| s.as_ref())
            else {
                return Err(status::INVALID_STATE);
            };
            visit(seg.extent)?;
            id = seg.next;
        }
        Ok(())
    }

    /// Pins a backing referenced by an FD export slot so freeing the source handle does not
    /// release OS pages / VRAM / user-page locks before a peer imports it.
    pub fn pin_export(&mut self, gpu: u32, backing: Backing) -> bool {
        let Some(idx) = self.export_pins.alloc_slot() else {
            return false;
        };
        self.export_pins[idx] = Some((gpu, backing));
        self.video_cache_on_add(gpu, backing);
        true
    }

    /// Reserves capacity for at least `extra` additional export pins before mutating PTEs.
    pub fn reserve_export_pins(&mut self, extra: usize) -> bool {
        self.export_pins.reserve_extra(extra)
    }

    /// Releases one export-slot pin for `(gpu, backing)`.
    pub fn unpin_export(&mut self, gpu: u32, backing: Backing) {
        if let Some(slot) = self
            .export_pins
            .iter_mut()
            .find(|s| s.is_some_and(|(g, b)| backing_shares_resource(g, b, gpu, backing)))
        {
            if let Some((pin_gpu, pin_backing)) = slot.take() {
                self.video_cache_on_remove(pin_gpu, pin_backing);
            }
        }
    }

    #[cfg(test)]
    pub fn export_pin_count(&self) -> usize {
        self.export_pins.iter().flatten().count()
    }

    fn video_cache_add_extent(&mut self, ext: Extent) {
        if !self.video_cache_valid {
            return;
        }
        let cur_len = self.video_cache_len;
        let pos = self.video_cache.as_slice()[..cur_len]
            .partition_point(|e| e.last.checked_add(1).is_some_and(|next| next < ext.base));
        if pos < cur_len {
            let cur = self.video_cache.as_slice()[pos];
            if cur.base <= ext.base && cur.last >= ext.last {
                push_video_alias(
                    &mut self.video_aliases,
                    &mut self.video_aliases_len,
                    &mut self.video_aliases_overflow,
                    ext,
                );
                return;
            }
        }
        let mut overlapped = false;
        video_cache_insert_extent(
            &mut self.video_cache,
            &mut self.video_cache_len,
            &mut self.video_cache_valid,
            &mut overlapped,
            ext,
        );
        if overlapped {
            self.video_aliases_overflow = true;
        }
    }

    fn video_cache_remove_one(&mut self, ext: Extent) {
        if !self.video_cache_valid {
            return;
        }
        let alen = self.video_aliases_len;
        for i in 0..alen {
            let a = self.video_aliases.as_slice()[i];
            if a.base == ext.base && a.last == ext.last {
                self.video_aliases.as_mut_slice()[i] = self.video_aliases.as_slice()[alen - 1];
                self.video_aliases_len = alen - 1;
                return;
            }
        }
        if self.video_aliases_overflow {
            self.video_cache_valid = false;
            return;
        }
        for i in 0..alen {
            let a = self.video_aliases.as_slice()[i];
            if a.base <= ext.last && a.last >= ext.base {
                self.video_cache_valid = false;
                return;
            }
        }
        video_cache_remove_extent(
            &mut self.video_cache,
            &mut self.video_cache_len,
            &mut self.video_cache_valid,
            false,
            ext,
        );
    }

    fn video_cache_on_add(&mut self, gpu: u32, backing: Backing) {
        if !self.video_cache_valid || self.video_cache_gpu != gpu {
            return;
        }
        let Backing::Video {
            offset,
            bytes,
            scatter_id,
            ..
        } = backing
        else {
            return;
        };
        if bytes == 0 {
            return;
        }
        if scatter_id == 0 {
            self.video_cache_add_extent(Extent {
                base: offset,
                last: offset.saturating_add(bytes - 1),
            });
            return;
        }
        let mut id = scatter_id;
        let mut guard = self.scatter_segments.len();
        while id != 0 && guard > 0 && self.video_cache_valid {
            guard -= 1;
            let Some(seg) = self
                .scatter_segments
                .as_slice()
                .get((id - 1) as usize)
                .and_then(|s| s.as_ref())
            else {
                self.video_cache_valid = false;
                return;
            };
            let ext = seg.extent;
            id = seg.next;
            self.video_cache_add_extent(ext);
        }
    }

    fn video_cache_on_remove(&mut self, gpu: u32, backing: Backing) {
        if !self.video_cache_valid || self.video_cache_gpu != gpu {
            return;
        }
        let Backing::Video {
            offset,
            bytes,
            scatter_id,
            ..
        } = backing
        else {
            return;
        };
        if bytes == 0 {
            return;
        }
        if scatter_id == 0 {
            self.video_cache_remove_one(Extent {
                base: offset,
                last: offset.saturating_add(bytes - 1),
            });
            return;
        }
        if self.video_aliases_overflow {
            self.video_cache_valid = false;
            return;
        }
        let mut id = scatter_id;
        let mut guard = self.scatter_segments.len();
        while id != 0 && guard > 0 && self.video_cache_valid {
            guard -= 1;
            let Some(seg) = self
                .scatter_segments
                .as_slice()
                .get((id - 1) as usize)
                .and_then(|s| s.as_ref())
            else {
                self.video_cache_valid = false;
                return;
            };
            let ext = seg.extent;
            id = seg.next;
            self.video_cache_remove_one(ext);
        }
    }

    /// Collects all occupied video extents on `gpu` into `self.scratch`, walking each distinct
    /// `scatter_id` chain at most once across both `self.objects` and `self.export_pins`.
    /// Returns `Ok(true)` if any `scatter_id` was referenced more than once (aliased scatter).
    fn collect_video_extents(&mut self, gpu: u32) -> Result<bool, NvStatus> {
        self.scratch.clear();
        self.scatter_id_scratch.clear();
        for object in self.objects.iter().flatten() {
            if object.gpu == gpu {
                collect_backing_extent_or_scatter(
                    object.backing,
                    &mut self.scratch,
                    &mut self.scatter_id_scratch,
                )?;
            }
        }
        for &(pin_gpu, pin_backing) in self.export_pins.iter().flatten() {
            if pin_gpu == gpu {
                collect_backing_extent_or_scatter(
                    pin_backing,
                    &mut self.scratch,
                    &mut self.scatter_id_scratch,
                )?;
            }
        }
        for slot in self.dma_quarantine_pins.iter().flatten() {
            if let QuarantinePinSlot::Pinned { obj, .. } = *slot {
                if obj.gpu == gpu {
                    collect_backing_extent_or_scatter(
                        obj.backing,
                        &mut self.scratch,
                        &mut self.scatter_id_scratch,
                    )?;
                }
            }
        }
        for m in self.dma_mappings.iter().flatten() {
            if let Some(b) = m.backing {
                if b.gpu == gpu {
                    collect_backing_extent_or_scatter(
                        b.backing.into_backing(),
                        &mut self.scratch,
                        &mut self.scatter_id_scratch,
                    )?;
                }
            }
        }
        sort_u32(self.scatter_id_scratch.as_mut_slice());
        let mut prev_id = 0u32;
        let mut shared_scatter = false;
        for &id in self.scatter_id_scratch.as_slice() {
            if id != prev_id {
                prev_id = id;
                push_scatter_chain_extents(&self.scatter_segments, id, &mut self.scratch)?;
            } else {
                shared_scatter = true;
            }
        }
        Ok(shared_scatter)
    }

    /// Ensures `self.video_cache[..self.video_cache_len]` holds the exact sorted, disjoint,
    /// maximally-merged occupied video extents for `gpu`.
    fn ensure_video_cache(&mut self, gpu: u32) -> Result<(), NvStatus> {
        if self.video_cache_valid && self.video_cache_gpu == gpu {
            return Ok(());
        }
        let shared_scatter = self.collect_video_extents(gpu)?;
        sort_extents_by_base(self.scratch.as_mut_slice());
        self.video_aliases_len = 0;
        self.video_aliases_overflow = shared_scatter;
        let mut max_last = 0u64;
        for (i, &ext) in self.scratch.as_slice().iter().enumerate() {
            if i > 0 && ext.base <= max_last {
                if ext.last <= max_last {
                    push_video_alias(
                        &mut self.video_aliases,
                        &mut self.video_aliases_len,
                        &mut self.video_aliases_overflow,
                        ext,
                    );
                } else {
                    self.video_aliases_overflow = true;
                }
            }
            if i == 0 || ext.last > max_last {
                max_last = ext.last;
            }
        }
        let merged_len = merge_sorted_extents(self.scratch.as_mut_slice());
        while self.video_cache.len() < merged_len {
            if !self.video_cache.try_push(Extent { base: 0, last: 0 }) {
                self.video_cache_valid = false;
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        let src = self.scratch.as_slice();
        let dst = self.video_cache.as_mut_slice();
        for i in 0..merged_len {
            dst[i] = core::hint::black_box(src[i]);
        }
        self.video_cache_len = merged_len;
        self.video_cache_gpu = gpu;
        self.video_cache_valid = true;
        Ok(())
    }
    /// Allocates a video-memory extent (or scatter chain for non-contiguous requests) using
    /// the cached sorted merged occupied extents for `gpu`.
    pub fn video_alloc(
        &mut self,
        gpu: u32,
        block: &mut [u8],
        region: &VideoRegion,
    ) -> Result<Video, NvStatus> {
        self.video_alloc_for_arch(gpu, block, region, false)
    }
    /// Architecture-aware [`Self::video_alloc`].
    pub fn video_alloc_for_arch(
        &mut self,
        gpu: u32,
        block: &mut [u8],
        region: &VideoRegion,
        turing_plus: bool,
    ) -> Result<Video, NvStatus> {
        self.ensure_video_cache(gpu)?;
        let mut params = Params::read(block);
        let result = video_request(
            &mut params,
            region,
            Some(&self.video_cache.as_slice()[..self.video_cache_len]),
            None,
            Some(&mut self.scatter_segments),
            turing_plus,
        );
        if result.is_ok() {
            params.write(block);
        }
        result
    }
    /// Allocates a virtual-memory extent in O(N log N) using `self.scratch`.
    pub fn virtual_alloc(
        &mut self,
        client: u32,
        space: u32,
        block: &mut [u8],
        heap: &Heap,
    ) -> Result<Option<Extent>, NvStatus> {
        self.virtual_alloc_reserved(client, space, block, heap, None)
    }
    fn virt_cache_on_add(&mut self, client: u32, space: u32, ext: Extent) {
        for slot in &mut self.virt_caches {
            if slot.valid && slot.client == client && slot.space == space {
                video_cache_insert_extent(
                    &mut slot.extents,
                    &mut slot.len,
                    &mut slot.valid,
                    &mut slot.aliased,
                    ext,
                );
                return;
            }
        }
    }

    fn virt_cache_on_remove(&mut self, client: u32, space: u32, ext: Extent) {
        for slot in &mut self.virt_caches {
            if slot.valid && slot.client == client && slot.space == space {
                video_cache_remove_extent(
                    &mut slot.extents,
                    &mut slot.len,
                    &mut slot.valid,
                    slot.aliased,
                    ext,
                );
                return;
            }
        }
    }

    /// Ensures one of `self.virt_caches` holds the exact sorted, disjoint, maximally-merged
    /// occupied virtual extents for `(client, space)` and returns its slot index.
    fn ensure_virt_cache(&mut self, client: u32, space: u32) -> Result<usize, NvStatus> {
        self.virt_cache_tick = self.virt_cache_tick.wrapping_add(1);
        let tick = self.virt_cache_tick;
        for (i, slot) in self.virt_caches.iter_mut().enumerate() {
            if slot.valid && slot.client == client && slot.space == space {
                slot.tick = tick;
                return Ok(i);
            }
        }
        let mut victim = 0usize;
        let mut best_tick = u64::MAX;
        for (i, slot) in self.virt_caches.iter().enumerate() {
            if !slot.valid {
                victim = i;
                break;
            }
            if slot.tick < best_tick {
                best_tick = slot.tick;
                victim = i;
            }
        }
        self.scratch.clear();
        for object in self.objects.iter().flatten() {
            if let Backing::Virtual {
                space: owner,
                range: Some(ext),
                ..
            } = object.backing
            {
                if object.client == client && owner == space && !self.scratch.try_push(ext) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
        }
        for mapping in self.dma_mappings.iter().flatten() {
            if mapping.reserves_va && mapping.client == client && mapping.space == space {
                let ext = Extent {
                    base: mapping.base,
                    last: mapping.last,
                };
                if !self.scratch.try_push(ext) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        let mut aliased = false;
        let mut max_last = 0u64;
        for (i, &ext) in self.scratch.as_slice().iter().enumerate() {
            if i > 0 && ext.base <= max_last {
                aliased = true;
            }
            if i == 0 || ext.last > max_last {
                max_last = ext.last;
            }
        }
        let merged_len = merge_sorted_extents(self.scratch.as_mut_slice());
        let slot = &mut self.virt_caches[victim];
        while slot.extents.len() < merged_len {
            if !slot.extents.try_push(Extent { base: 0, last: 0 }) {
                slot.valid = false;
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        let src = self.scratch.as_slice();
        let dst = slot.extents.as_mut_slice();
        for i in 0..merged_len {
            dst[i] = core::hint::black_box(src[i]);
        }
        slot.len = merged_len;
        slot.client = client;
        slot.space = space;
        slot.valid = true;
        slot.aliased = aliased;
        slot.tick = tick;
        Ok(victim)
    }

    fn bump_dma_ref(&mut self, client: u32, handle: u32, delta: i32) {
        if self.dma_refs_disabled || handle == 0 {
            return;
        }
        let Some(slot) = self.obj_slot(client, handle) else {
            return;
        };
        while self.dma_refs.len() <= slot {
            if !self.dma_refs.try_push(0) {
                self.dma_refs_disabled = true;
                return;
            }
        }
        if delta > 0 {
            self.dma_refs[slot] = self.dma_refs[slot].saturating_add(1);
        } else {
            self.dma_refs[slot] = self.dma_refs[slot].saturating_sub(1);
        }
    }

    fn insert_dma_mapping(&mut self, mut m: DmaMapping) -> Option<usize> {
        if m.gpu_incarnation == 0 {
            m.gpu_incarnation = self.current_gpu_incarnation(m.gpu);
        }
        let slot = self.dma_mappings.insert(m)?;
        self.dma_index.insert(m.client, dma_base_key(m.base), slot);
        self.bump_dma_ref(m.client, m.dma, 1);
        if m.memory != m.dma {
            self.bump_dma_ref(m.client, m.memory, 1);
        }
        if let Some(b) = m.backing {
            self.video_cache_on_add(b.gpu, b.backing.into_backing());
        }
        if m.reserves_va {
            self.virt_cache_on_add(
                m.client,
                m.space,
                Extent {
                    base: m.base,
                    last: m.last,
                },
            );
        }
        Some(slot)
    }

    fn remove_dma_mapping_at(&mut self, slot: usize) -> Option<DmaMapping> {
        let m = self.dma_mappings.clear_slot(slot)?;
        self.dma_index.remove(m.client, dma_base_key(m.base), slot);
        self.bump_dma_ref(m.client, m.dma, -1);
        if m.memory != m.dma {
            self.bump_dma_ref(m.client, m.memory, -1);
        }
        if let Some(b) = m.backing {
            self.video_cache_on_remove(b.gpu, b.backing.into_backing());
        }
        if m.reserves_va {
            self.virt_cache_on_remove(
                m.client,
                m.space,
                Extent {
                    base: m.base,
                    last: m.last,
                },
            );
        }
        Some(m)
    }

    /// Allocates a virtual-memory extent using the cached merged extents for `(client, space)`
    /// while excluding an optional reserved range (such as GSP-RM's split-VAS server-managed
    /// `[0x1_0000_0000, 0x1_2000_0000)`).
    pub fn virtual_alloc_reserved(
        &mut self,
        client: u32,
        space: u32,
        block: &mut [u8],
        heap: &Heap,
        reserved: Option<Extent>,
    ) -> Result<Option<Extent>, NvStatus> {
        let ci = self.ensure_virt_cache(client, space)?;
        let clen = self.virt_caches[ci].len;
        let Some(res) = reserved else {
            return virtual_memory_sorted(
                block,
                heap,
                &self.virt_caches[ci].extents.as_slice()[..clen],
            );
        };
        self.scratch.clear();
        for i in 0..clen {
            let ext = core::hint::black_box(self.virt_caches[ci].extents.as_slice()[i]);
            if !self.scratch.try_push(ext) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        let mut slen = clen;
        let mut svalid = true;
        let mut saliased = false;
        video_cache_insert_extent(
            &mut self.scratch,
            &mut slen,
            &mut svalid,
            &mut saliased,
            res,
        );
        if !svalid {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        virtual_memory_sorted(block, heap, &self.scratch.as_slice()[..slen])
    }
    /// Architecture- and SplitVAS-aware [`Self::virtual_alloc_reserved`].
    pub fn virtual_alloc_reserved_for_arch(
        &mut self,
        client: u32,
        space: u32,
        block: &mut [u8],
        heap: &Heap,
        reserved: Option<Extent>,
        turing_plus: bool,
    ) -> Result<Option<Extent>, NvStatus> {
        self.virtual_alloc_reserved_matching(
            block,
            heap,
            reserved,
            None,
            turing_plus,
            |obj_client, _, owner| obj_client == client && owner == space,
        )
    }

    /// Variant of [`Self::virtual_alloc_reserved_for_arch`] that matches existing
    /// virtual allocations using `same_space(obj_client, gpu_id, space_handle)` so
    /// duplicated VA-space handles across clients and equivalent default-space handles
    /// share a single reservation ledger.
    pub fn clear_scratch(&mut self) {
        self.scratch.clear();
    }

    pub fn push_scratch(&mut self, ext: Extent) -> bool {
        self.scratch.try_push(ext)
    }

    pub fn virtual_alloc_reserved_matching(
        &mut self,
        block: &mut [u8],
        heap: &Heap,
        reserved: Option<Extent>,
        extra_reserved: Option<Extent>,
        turing_plus: bool,
        same_space: impl Fn(u32, u32, u32) -> bool,
    ) -> Result<Option<Extent>, NvStatus> {
        self.virtual_alloc_reserved_matching_with_pending(
            block,
            heap,
            reserved,
            extra_reserved,
            turing_plus,
            None,
            |client, _handle, gpu, space| same_space(client, gpu, space),
            |_| true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn virtual_alloc_reserved_matching_with_pending(
        &mut self,
        block: &mut [u8],
        heap: &Heap,
        reserved: Option<Extent>,
        extra_reserved: Option<Extent>,
        turing_plus: bool,
        hw_space: Option<(u32, u64, u64)>,
        same_space: impl Fn(u32, u32, u32, u32) -> bool,
        push_pending: impl FnMut(&mut dyn FnMut(Extent) -> bool) -> bool,
    ) -> Result<Option<Extent>, NvStatus> {
        self.virtual_alloc_reserved_matching_scoped(
            block,
            heap,
            reserved,
            extra_reserved,
            turing_plus,
            None,
            hw_space,
            same_space,
            push_pending,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn virtual_alloc_reserved_matching_scoped(
        &mut self,
        block: &mut [u8],
        heap: &Heap,
        reserved: Option<Extent>,
        extra_reserved: Option<Extent>,
        turing_plus: bool,
        quarantine_scope: Option<(u32, DmaRoot)>,
        hw_space: Option<(u32, u64, u64)>,
        same_space: impl Fn(u32, u32, u32, u32) -> bool,
        mut push_pending: impl FnMut(&mut dyn FnMut(Extent) -> bool) -> bool,
    ) -> Result<Option<Extent>, NvStatus> {
        self.scratch.clear();
        if let Some(res) = reserved {
            if !self.scratch.try_push(res) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        if let Some(extra) = extra_reserved {
            if !self.scratch.try_push(extra) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        let scratch = &mut self.scratch;
        if !push_pending(&mut |ext| scratch.try_push(ext)) {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        for object in self.objects.iter().flatten() {
            let ext = match object.backing {
                Backing::Virtual {
                    space: owner,
                    range: Some(ext),
                    ..
                } if same_space(object.client, object.handle, object.gpu, owner) => Some(ext),
                Backing::QuarantinedVirtual {
                    space_pdb,
                    space_id,
                    range: ext,
                    ..
                } if hw_space.is_some_and(|(gpu, t_pdb, t_sid)| {
                    hw_space_matches(object.gpu, space_pdb, space_id, gpu, t_pdb, t_sid)
                }) =>
                {
                    Some(ext)
                }
                _ => None,
            };
            if let Some(ext) = ext {
                if !self.scratch.try_push(ext) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
        }
        for mapping in self.dma_mappings.iter().flatten() {
            let dma_gpu = self.find(mapping.client, mapping.dma).map_or(0, |o| o.gpu);
            let blocks_va = if mapping.quarantined {
                quarantine_scope
                    .is_some_and(|(gpu, root)| mapping.gpu == gpu && mapping.root == root)
                    || hw_space.is_some_and(|(gpu, pdb, _)| {
                        mapping.gpu == gpu && mapping.root == DmaRoot::SharedPdb(pdb)
                    })
            } else {
                mapping.reserves_va
                    && same_space(mapping.client, mapping.dma, dma_gpu, mapping.space)
            };
            if blocks_va {
                let ext = Extent {
                    base: mapping.base,
                    last: mapping.last,
                };
                if !self.scratch.try_push(ext) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        let merged_len = merge_sorted_extents(self.scratch.as_mut_slice());
        virtual_memory_sorted_for_arch(
            block,
            heap,
            &self.scratch.as_slice()[..merged_len],
            reserved,
            turing_plus,
        )
    }
    /// Allocates a guaranteed non-overlapping GPU VA range for `NV_ESC_RM_MAP_MEMORY_DMA`
    /// (`0x57`) on an un-ranged virtual memory handle (e.g. `0x70` `NV01_MEMORY_VIRTUAL`),
    /// above GSP-RM's `[0x1_0000_0000, 0x1_2000_0000)` reserved range, checking reservations
    /// across all handles sharing the same space via `same_space` and any quarantined or
    /// live hardware mappings sharing `(gpu, root)`.
    /// Returns `(base, slot)` on success.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn alloc_dma_va_in_space_root(
        &mut self,
        client: u32,
        device: u32,
        space: u32,
        gpu: u32,
        root: DmaRoot,
        dma: u32,
        memory: u32,
        size: u64,
        mapped_size: u64,
        backing: Option<DmaBackingRef>,
        mut same_space: impl FnMut(u32, u32, u32) -> bool,
    ) -> Option<(u64, usize)> {
        self.alloc_dma_va_in_space_root_with_extra(
            client,
            device,
            space,
            gpu,
            root,
            dma,
            memory,
            size,
            mapped_size,
            backing,
            None,
            true,
            |c, _h, _g, s| same_space(c, device, s),
            |_| true,
        )
    }

    /// Like [`Self::alloc_dma_va_in_space_with_extra`], recording the caller's exact canonical
    /// `(device, gpu, root)` so dynamic and fixed-VA maps in split-RM explicit or device-default
    /// spaces share one ledger identity.
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_dma_va_in_space_for_root_with_extra(
        &mut self,
        client: u32,
        device: u32,
        space: u32,
        gpu: u32,
        root: DmaRoot,
        dma: u32,
        memory: u32,
        size: u64,
        mapped_size: u64,
        hw_space: Option<(u32, u64, u64)>,
        same_space: impl FnMut(u32, u32, u32, u32) -> bool,
        push_extra: impl FnMut(&mut dyn FnMut(Extent) -> bool) -> bool,
    ) -> Option<(u64, usize)> {
        self.alloc_dma_va_in_space_root_with_extra(
            client,
            device,
            space,
            gpu,
            root,
            dma,
            memory,
            size,
            mapped_size,
            None,
            hw_space,
            false,
            same_space,
            push_extra,
        )
    }

    /// Like [`Self::alloc_dma_va_in_space`], additionally excluding extra occupied extents pushed
    /// by `push_extra` (such as live cross-client mappings sharing the same `(gpu, space_pdb)`
    /// root and pending-cleanup DMA ranges whose hardware unmaps have not yet completed) as well
    /// as quarantined orphan virtual ranges matching `hw_space`.
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_dma_va_in_space_with_extra(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        size: u64,
        mapped_size: u64,
        hw_space: Option<(u32, u64, u64)>,
        same_space: impl FnMut(u32, u32, u32, u32) -> bool,
        push_extra: impl FnMut(&mut dyn FnMut(Extent) -> bool) -> bool,
    ) -> Option<(u64, usize)> {
        let (gpu, root) = match hw_space {
            Some((g, pdb, _)) => (g, DmaRoot::SharedPdb(pdb)),
            None => (0, DmaRoot::SharedPdb(0)),
        };
        self.alloc_dma_va_in_space_root_with_extra(
            client,
            0,
            space,
            gpu,
            root,
            dma,
            memory,
            size,
            mapped_size,
            None,
            hw_space,
            false,
            same_space,
            push_extra,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn alloc_dma_va_in_space_root_with_extra(
        &mut self,
        client: u32,
        device: u32,
        space: u32,
        gpu: u32,
        root: DmaRoot,
        dma: u32,
        memory: u32,
        size: u64,
        mapped_size: u64,
        backing: Option<DmaBackingRef>,
        hw_space: Option<(u32, u64, u64)>,
        check_root_overlap: bool,
        mut same_space: impl FnMut(u32, u32, u32, u32) -> bool,
        mut push_extra: impl FnMut(&mut dyn FnMut(Extent) -> bool) -> bool,
    ) -> Option<(u64, usize)> {
        const DYN_VA_BASE: u64 = 0x1_2000_0000;
        const DYN_VA_LIMIT: u64 = 0x0000_7fff_ffff_ffff;
        let align: u64 = if size >= 0x20_0000 {
            0x20_0000
        } else {
            0x1_0000
        };
        let span = size.max(0x1000).checked_add(align - 1)? & !(align - 1);
        self.scratch.clear();
        for object in self.objects.iter().flatten() {
            let ext = match object.backing {
                Backing::Virtual {
                    space: owner,
                    range: Some(ext),
                    ..
                } if same_space(object.client, object.handle, object.gpu, owner) => Some(ext),
                Backing::QuarantinedVirtual {
                    space_pdb,
                    space_id,
                    range: ext,
                    ..
                } if hw_space.is_some_and(|(h_gpu, t_pdb, t_sid)| {
                    hw_space_matches(object.gpu, space_pdb, space_id, h_gpu, t_pdb, t_sid)
                }) =>
                {
                    Some(ext)
                }
                _ => None,
            };
            if let Some(ext) = ext {
                if !self.scratch.try_push(ext) {
                    return None;
                }
            }
        }
        for mapping in self.dma_mappings.iter().flatten() {
            let dma_gpu = self.find(mapping.client, mapping.dma).map_or(0, |o| o.gpu);
            let block_last = if mapping.quarantined {
                let matches_q = (mapping.gpu == gpu && mapping.root == root)
                    || hw_space.is_some_and(|(h_gpu, pdb, _)| {
                        mapping.gpu == h_gpu && mapping.root == DmaRoot::SharedPdb(pdb)
                    });
                matches_q.then_some(mapping.last)
            } else if mapping.reserves_va
                && same_space(mapping.client, mapping.dma, dma_gpu, mapping.space)
            {
                let mut end = mapping.last;
                if check_root_overlap
                    && mapping.mapped_size > 0
                    && mapping.gpu == gpu
                    && mapping.root == root
                {
                    end = end.max(
                        mapping
                            .base
                            .saturating_add(mapping.mapped_size)
                            .saturating_sub(1),
                    );
                }
                Some(end)
            } else if check_root_overlap
                && mapping.mapped_size > 0
                && mapping.gpu == gpu
                && mapping.root == root
            {
                Some(
                    mapping
                        .base
                        .saturating_add(mapping.mapped_size)
                        .saturating_sub(1),
                )
            } else {
                None
            };
            if let Some(last) = block_last {
                let ext = Extent {
                    base: mapping.base,
                    last,
                };
                if !self.scratch.try_push(ext) {
                    return None;
                }
            }
        }
        {
            let scratch = &mut self.scratch;
            if !push_extra(&mut |ext| scratch.try_push(ext)) {
                return None;
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        let merged_len = merge_sorted_extents(self.scratch.as_mut_slice());
        let base = free_blocks_sorted(
            DYN_VA_BASE,
            DYN_VA_LIMIT,
            &self.scratch.as_slice()[..merged_len],
            false,
            |gap_lo, gap_hi| {
                let cand = gap_lo.checked_add(align - 1)? & !(align - 1);
                let end = cand.checked_add(span - 1)?;
                if end <= gap_hi {
                    Some(cand)
                } else {
                    None
                }
            },
        )?;
        let last = base + span - 1;
        let slot = self.insert_dma_mapping(DmaMapping {
            client,
            device,
            space,
            gpu,
            gpu_incarnation: 0,
            root,
            dma,
            memory,
            base,
            last,
            mapped_size,
            reserves_va: true,
            quarantined: false,
            permanently_frozen: false,
            backing: if mapped_size > 0 { backing } else { None },
        })?;
        Some((base, slot))
    }
    /// Compatibility wrapper keyed on `DmaRoot::SharedPdb(pdb)`.
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_dma_va_in_space(
        &mut self,
        client: u32,
        space: u32,
        gpu: u32,
        pdb: u64,
        dma: u32,
        memory: u32,
        size: u64,
        mapped_size: u64,
        backing: Option<DmaBackingRef>,
        mut same_space: impl FnMut(u32, u32) -> bool,
    ) -> Option<(u64, usize)> {
        self.alloc_dma_va_in_space_root(
            client,
            0,
            space,
            gpu,
            DmaRoot::SharedPdb(pdb),
            dma,
            memory,
            size,
            mapped_size,
            backing,
            |c, _, s| same_space(c, s),
        )
    }
    /// Allocates a guaranteed non-overlapping GPU VA range for `(client, space)` alone.
    pub fn alloc_dma_va(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        size: u64,
    ) -> Option<u64> {
        self.alloc_dma_va_in_space(
            client,
            space,
            0,
            0,
            dma,
            memory,
            size,
            size.max(0x1000),
            None,
            |c, s| c == client && s == space,
        )
        .map(|(base, _)| base)
    }
    /// Returns `true` if any quarantined DMA VA range on hardware root `(gpu, root)` overlaps
    /// `[base, base + span)`.
    pub fn has_quarantined_dma_va_in_root(
        &self,
        gpu: u32,
        root: DmaRoot,
        base: u64,
        size: u64,
    ) -> bool {
        let span = size.max(0x1000);
        let Some(last) = base.checked_add(span - 1) else {
            return true;
        };
        self.dma_mappings.iter().flatten().any(|m| {
            m.quarantined && m.gpu == gpu && m.root == root && m.base <= last && base <= m.last
        })
    }
    /// Returns `true` if any quarantined DMA VA range on hardware root `(gpu, SharedPdb(pdb))`
    /// overlaps `[base, base + span)`.
    pub fn has_quarantined_dma_va(&self, gpu: u32, pdb: u64, base: u64, size: u64) -> bool {
        self.has_quarantined_dma_va_in_root(gpu, DmaRoot::SharedPdb(pdb), base, size)
    }
    /// Pre-reserves `count` (up to 2) slots in `dma_quarantine_pins` BEFORE programming PTEs
    /// so an unconfirmed rollback can retain attempted and replaced backings without allocating
    /// on failure. Returns `None` (without leaking any partial slots) if capacity cannot grow.
    pub fn reserve_dma_quarantine_pins(&mut self, count: usize) -> Option<DmaPinReservation> {
        let wanted = count.min(2);
        let mut res = DmaPinReservation {
            slots: [None; 2],
            count: 0,
        };
        for i in 0..wanted {
            let Some(idx) = self.dma_quarantine_pins.alloc_slot() else {
                self.release_dma_pin_reservation(res);
                return None;
            };
            self.dma_quarantine_pins[idx] = Some(QuarantinePinSlot::Reserved);
            res.slots[i] = Some(idx);
            res.count += 1;
        }
        Some(res)
    }
    /// Releases any unconsumed slots in `res` back to `dma_quarantine_pins`.
    pub fn release_dma_pin_reservation(&mut self, res: DmaPinReservation) {
        for idx in res.slots.into_iter().flatten() {
            if matches!(
                self.dma_quarantine_pins.get(idx),
                Some(QuarantinePinSlot::Reserved)
            ) {
                let _ = self.dma_quarantine_pins.clear_slot(idx);
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn pin_dma_quarantine_into(
        &mut self,
        quarantine_gpu: u32,
        incarnation: u64,
        obj: Object,
        permanently_frozen: bool,
        uvm_live_mapping: bool,
        uvm_range: Option<UvmPinRange>,
        res: &mut DmaPinReservation,
    ) {
        if !matches!(
            obj.backing,
            Backing::Video { .. } | Backing::System { .. } | Backing::UserPages { .. }
        ) {
            return;
        }
        if let Some(existing_slot) = self.dma_quarantine_pins.iter_mut().flatten().find(|slot| {
            matches!(
                **slot,
                QuarantinePinSlot::Pinned {
                    quarantine_gpu: existing_qgpu,
                    incarnation: existing_inc,
                    obj: existing,
                    uvm_range: existing_range,
                    ..
                } if existing_qgpu == quarantine_gpu
                    && existing_inc == incarnation
                    && existing_range == uvm_range
                    && existing.gpu == obj.gpu
                    && backing_shares_resource(existing.gpu, existing.backing, obj.gpu, obj.backing)
            )
        }) {
            if let QuarantinePinSlot::Pinned {
                permanently_frozen: pf,
                uvm_live_mapping: live,
                ..
            } = existing_slot
            {
                if permanently_frozen {
                    *pf = true;
                }
                if !uvm_live_mapping {
                    *live = false;
                }
            }
            return;
        }
        let slot_idx = res
            .slots
            .iter_mut()
            .find_map(Option::take)
            .or_else(|| self.dma_quarantine_pins.alloc_slot());
        let Some(idx) = slot_idx else {
            return;
        };
        self.dma_quarantine_pins[idx] = Some(QuarantinePinSlot::Pinned {
            quarantine_gpu,
            incarnation,
            obj: Object {
                client: 0,
                handle: 0,
                ..obj
            },
            permanently_frozen,
            uvm_live_mapping,
            uvm_range,
        });
        self.video_cache_on_add(obj.gpu, obj.backing);
    }
    /// Pins `obj`'s backing into a pre-reserved quarantine slot bound to `(quarantine_gpu,
    /// incarnation)` (and marked `permanently_frozen` when that incarnation is already frozen).
    pub fn pin_object_for_gpu_quarantine_incarnation(
        &mut self,
        quarantine_gpu: u32,
        incarnation: u64,
        permanently_frozen: bool,
        obj: Object,
        mut pin_res: DmaPinReservation,
    ) {
        self.pin_dma_quarantine_into(
            quarantine_gpu,
            incarnation,
            obj,
            permanently_frozen,
            false,
            None,
            &mut pin_res,
        );
        self.release_dma_pin_reservation(pin_res);
    }
    /// Pins `obj`'s backing into a pre-reserved quarantine slot until `quarantine_gpu`
    /// confirms quiescence/teardown (e.g. after an unconfirmed UVM external map rollback).
    pub fn pin_object_for_gpu_quarantine(
        &mut self,
        quarantine_gpu: u32,
        obj: Object,
        pin_res: DmaPinReservation,
    ) {
        let inc = self.current_gpu_incarnation(quarantine_gpu);
        self.pin_object_for_gpu_quarantine_incarnation(quarantine_gpu, inc, false, obj, pin_res);
    }
    /// Pins `(client, handle)`'s backing against `(quarantine_gpu, incarnation)` infallibly
    /// without requiring a pre-reserved [`DmaPinReservation`]: reuses an existing matching pin
    /// or allocates a `dma_quarantine_pins` slot when available, and falls back to arming the
    /// object's pre-allocated inline quarantine slot in-place (zero allocation) under OOM so
    /// a kept UVM page tree can never point to unreferenced RM memory.
    #[inline(never)]
    pub fn pin_object_for_gpu_quarantine_infallible(
        &mut self,
        client: u32,
        handle: u32,
        quarantine_gpu: u32,
        incarnation: u64,
        permanently_frozen: bool,
    ) -> bool {
        let Some(slot) = self.obj_slot(client, handle) else {
            return false;
        };
        let Some(obj) = self.objects[slot] else {
            return false;
        };
        if !matches!(
            obj.backing,
            Backing::Video { .. } | Backing::System { .. } | Backing::UserPages { .. }
        ) {
            return false;
        }
        if let Some(existing_slot) = self.dma_quarantine_pins.iter_mut().flatten().find(|s| {
            matches!(
                **s,
                QuarantinePinSlot::Pinned {
                    quarantine_gpu: existing_qgpu,
                    incarnation: existing_inc,
                    obj: existing,
                    uvm_range: None,
                    ..
                } if existing_qgpu == quarantine_gpu
                    && existing_inc == incarnation
                    && existing.gpu == obj.gpu
                    && backing_shares_resource(existing.gpu, existing.backing, obj.gpu, obj.backing)
            )
        }) {
            if permanently_frozen {
                if let QuarantinePinSlot::Pinned {
                    permanently_frozen: pf,
                    ..
                } = existing_slot
                {
                    *pf = true;
                }
            }
            return true;
        }
        if let Some(idx) = self.dma_quarantine_pins.alloc_slot() {
            self.dma_quarantine_pins[idx] = Some(QuarantinePinSlot::Pinned {
                quarantine_gpu,
                incarnation,
                obj: Object {
                    client: 0,
                    handle: 0,
                    ..obj
                },
                permanently_frozen,
                uvm_live_mapping: false,
                uvm_range: None,
            });
            self.video_cache_on_add(obj.gpu, obj.backing);
            return true;
        }
        if slot < self.inline_quarantine.len() {
            let pin = &mut self.inline_quarantine[slot];
            if !pin.active {
                let userd_orphan = pin.userd_orphan;
                let object_incarnation = pin.object_incarnation;
                *pin = InlineQuarantinePin {
                    active: true,
                    userd_orphan,
                    quarantine_gpu,
                    incarnation,
                    object_incarnation,
                    permanently_frozen,
                };
            } else if pin.quarantine_gpu == quarantine_gpu && pin.incarnation == incarnation {
                pin.permanently_frozen |= permanently_frozen;
            } else {
                // Two distinct `(gpu, incarnation)` pairs both hit OOM on the same object:
                // freeze so neither GPU's quiescence can drop the other's pin prematurely.
                pin.permanently_frozen = true;
            }
            return true;
        }
        false
    }
    /// Pins `obj`'s backing into a pre-reserved independent reference (`uvm_live_mapping: true`)
    /// owned by a live UVM external mapping on `(quarantine_gpu, incarnation)`.
    pub fn pin_object_for_uvm_live_mapping_incarnation(
        &mut self,
        quarantine_gpu: u32,
        incarnation: u64,
        permanently_frozen: bool,
        range: UvmPinRange,
        obj: Object,
        mut pin_res: DmaPinReservation,
    ) {
        self.pin_dma_quarantine_into(
            quarantine_gpu,
            incarnation,
            obj,
            permanently_frozen,
            true,
            Some(range),
            &mut pin_res,
        );
        self.release_dma_pin_reservation(pin_res);
    }
    /// Pins `obj`'s backing into a pre-reserved quarantine slot owned by a specific unconfirmed
    /// UVM `unmap_external` range on `(quarantine_gpu, incarnation)` so confirming that range
    /// later releases ONLY its own pin without dropping pins owned by other ranges or
    /// incarnations sharing the same backing.
    pub fn pin_object_for_uvm_range_quarantine_incarnation(
        &mut self,
        quarantine_gpu: u32,
        incarnation: u64,
        permanently_frozen: bool,
        range: UvmPinRange,
        obj: Object,
        mut pin_res: DmaPinReservation,
    ) {
        self.pin_dma_quarantine_into(
            quarantine_gpu,
            incarnation,
            obj,
            permanently_frozen,
            false,
            Some(range),
            &mut pin_res,
        );
        self.release_dma_pin_reservation(pin_res);
    }
    /// Pins `obj`'s backing into a pre-reserved quarantine slot owned by a specific unconfirmed
    /// UVM `unmap_external` range so confirming that range later releases ONLY its own pin
    /// without dropping pins owned by other ranges sharing the same backing.
    pub fn pin_object_for_uvm_range_quarantine(
        &mut self,
        quarantine_gpu: u32,
        range: UvmPinRange,
        obj: Object,
        pin_res: DmaPinReservation,
    ) {
        self.pin_object_for_uvm_range_quarantine_incarnation(
            quarantine_gpu,
            0,
            false,
            range,
            obj,
            pin_res,
        );
    }
    /// Subtracts a confirmed unmap `[base, base + length)` from all non-frozen UVM range-owned
    /// quarantine pins on `(quarantine_gpu, incarnation, gpu_va_space)`:
    /// - Full cover releases the pin immediately (and frees backing if unreferenced).
    /// - Prefix or suffix overlap trims the remaining unconfirmed sub-range in-place (zero alloc).
    /// - Interior overlap splits into left and right unconfirmed sub-ranges (accounting for the
    ///   sibling VRAM reference in the extent cache, or failing closed on OOM by leaving the
    ///   original pin and cache entry unchanged).
    pub fn release_uvm_quarantine_pins_for_range_incarnation(
        &mut self,
        quarantine_gpu: u32,
        incarnation: u64,
        gpu_va_space: u64,
        base: u64,
        length: u64,
        os: &mut dyn OsMemory,
    ) {
        if length == 0 {
            return;
        }
        let end = base.saturating_add(length);
        let len = self.dma_quarantine_pins.len();
        for i in 0..len {
            let Some(QuarantinePinSlot::Pinned {
                quarantine_gpu: qgpu,
                incarnation: pin_inc,
                obj,
                permanently_frozen,
                uvm_live_mapping,
                uvm_range: Some(r),
            }) = self.dma_quarantine_pins[i]
            else {
                continue;
            };
            if qgpu != quarantine_gpu
                || permanently_frozen
                || r.gpu_va_space != gpu_va_space
                || (incarnation != 0 && pin_inc != 0 && pin_inc != incarnation)
            {
                continue;
            }
            let r_base = r.base;
            let r_end = r_base.saturating_add(r.length);
            if r.length == 0 || end <= r_base || base >= r_end {
                continue;
            }
            if base <= r_base && r_end <= end {
                // Confirmed unmap covers the entire remaining pinned range: release immediately.
                if let Some(QuarantinePinSlot::Pinned { obj, .. }) =
                    self.dma_quarantine_pins.clear_slot(i)
                {
                    self.video_cache_on_remove(obj.gpu, obj.backing);
                    if !self.has_backing_ref(obj.gpu, obj.backing) {
                        release(&obj, os);
                        if matches!(obj.backing, Backing::Video { scatter_id, .. } if scatter_id != 0)
                        {
                            self.release_video_scatter(obj.backing);
                        }
                    }
                }
            } else if base <= r_base && end < r_end {
                // Prefix trim: only `[end, r_end)` still awaits confirmed unmap.
                self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                    quarantine_gpu: qgpu,
                    incarnation: pin_inc,
                    obj,
                    permanently_frozen: false,
                    uvm_live_mapping,
                    uvm_range: Some(UvmPinRange {
                        gpu_va_space,
                        base: end,
                        length: r_end - end,
                    }),
                });
            } else if base > r_base && r_end <= end {
                // Suffix trim: only `[r_base, base)` still awaits confirmed unmap.
                self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                    quarantine_gpu: qgpu,
                    incarnation: pin_inc,
                    obj,
                    permanently_frozen: false,
                    uvm_live_mapping,
                    uvm_range: Some(UvmPinRange {
                        gpu_va_space,
                        base: r_base,
                        length: base - r_base,
                    }),
                });
            } else if base > r_base && end < r_end {
                // Interior split: allocate a sibling pin for `[end, r_end)` before trimming
                // slot `i` to `[r_base, base)`. Account for the sibling's VRAM reference in the
                // extent cache so freeing one half cannot mark the still-pinned backing free;
                // fail closed on OOM by leaving `[r_base, r_end)` and its cache entry unchanged.
                if let Some(new_slot) = self.dma_quarantine_pins.alloc_slot() {
                    self.dma_quarantine_pins[new_slot] = Some(QuarantinePinSlot::Pinned {
                        quarantine_gpu: qgpu,
                        incarnation: pin_inc,
                        obj,
                        permanently_frozen: false,
                        uvm_live_mapping,
                        uvm_range: Some(UvmPinRange {
                            gpu_va_space,
                            base: end,
                            length: r_end - end,
                        }),
                    });
                    self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                        quarantine_gpu: qgpu,
                        incarnation: pin_inc,
                        obj,
                        permanently_frozen: false,
                        uvm_live_mapping,
                        uvm_range: Some(UvmPinRange {
                            gpu_va_space,
                            base: r_base,
                            length: base - r_base,
                        }),
                    });
                    self.video_cache_on_add(obj.gpu, obj.backing);
                }
            }
        }
    }
    /// Subtracts a confirmed unmap `[base, base + length)` from all non-frozen UVM range-owned
    /// quarantine pins on `(quarantine_gpu, gpu_va_space)` regardless of incarnation.
    pub fn release_uvm_quarantine_pins_for_range(
        &mut self,
        quarantine_gpu: u32,
        gpu_va_space: u64,
        base: u64,
        length: u64,
        os: &mut dyn OsMemory,
    ) {
        self.release_uvm_quarantine_pins_for_range_incarnation(
            quarantine_gpu,
            0,
            gpu_va_space,
            base,
            length,
            os,
        );
    }
    /// Returns `true` when existing `dma_quarantine_pins` entries for `(quarantine_gpu,
    /// incarnation, gpu_va_space)` completely cover `[base, end)` without gaps.
    fn uvm_range_covered(
        &self,
        quarantine_gpu: u32,
        incarnation: u64,
        gpu_va_space: u64,
        base: u64,
        end: u64,
    ) -> bool {
        if base >= end {
            return true;
        }
        let mut covered_until = base;
        loop {
            let mut next_covered = covered_until;
            for slot in self.dma_quarantine_pins.iter().flatten() {
                let QuarantinePinSlot::Pinned {
                    quarantine_gpu: qgpu,
                    incarnation: pin_inc,
                    uvm_range: Some(r),
                    ..
                } = *slot
                else {
                    continue;
                };
                if qgpu != quarantine_gpu
                    || r.gpu_va_space != gpu_va_space
                    || (incarnation != 0 && pin_inc != 0 && pin_inc != incarnation)
                    || r.length == 0
                {
                    continue;
                }
                let r_end = r.base.saturating_add(r.length);
                if r.base <= covered_until && r_end > next_covered {
                    next_covered = r_end;
                }
            }
            if next_covered >= end {
                return true;
            }
            if next_covered == covered_until {
                return false;
            }
            covered_until = next_covered;
        }
    }
    /// Flips overlapping `uvm_live_mapping: true` pins on `(quarantine_gpu, incarnation,
    /// gpu_va_space)` covering `[base, base + length)` to `uvm_live_mapping: false` without
    /// inserting any new fallback pin (used when the incarnation is already confirmed quiesced).
    pub fn demote_uvm_live_pins_for_range(
        &mut self,
        quarantine_gpu: u32,
        incarnation: u64,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) {
        if length == 0 {
            return;
        }
        let end = base.saturating_add(length);
        for slot in self.dma_quarantine_pins.iter_mut() {
            let Some(QuarantinePinSlot::Pinned {
                quarantine_gpu: qgpu,
                incarnation: pin_inc,
                uvm_live_mapping,
                uvm_range: Some(r),
                ..
            }) = slot.as_mut()
            else {
                continue;
            };
            if *qgpu != quarantine_gpu
                || r.gpu_va_space != gpu_va_space
                || (incarnation != 0 && *pin_inc != 0 && *pin_inc != incarnation)
                || r.length == 0
            {
                continue;
            }
            let r_end = r.base.saturating_add(r.length);
            if end > r.base && base < r_end {
                *uvm_live_mapping = false;
            }
        }
    }
    /// Quarantines `[range.base, range.base + range.length)` on `(quarantine_gpu, incarnation,
    /// range.gpu_va_space)` after a failed `unmap_external` TLB invalidation:
    /// - Converts overlapping `uvm_live_mapping: true` pins into `uvm_live_mapping: false`
    ///   quarantine pins (splitting off surviving non-overlapping tails as `uvm_live_mapping:
    ///   true`, or failing closed on OOM by converting the whole overlapping pin to
    ///   `uvm_live_mapping: false`).
    /// - Propagates `permanently_frozen` onto overlapping already-quarantined pins.
    /// - If existing pins do not cover the range and `fallback_obj` is present, commits a new
    ///   `uvm_live_mapping: false` quarantine pin using `pin_res`.
    #[inline(never)]
    pub fn quarantine_uvm_live_range_or_pin(
        &mut self,
        quarantine_gpu: u32,
        incarnation: u64,
        permanently_frozen: bool,
        range: UvmPinRange,
        fallback_obj: Option<Object>,
        mut pin_res: DmaPinReservation,
    ) {
        if range.length == 0 {
            self.release_dma_pin_reservation(pin_res);
            return;
        }
        let gpu_va_space = range.gpu_va_space;
        let base = range.base;
        let end = base.saturating_add(range.length);
        let orig_len = self.dma_quarantine_pins.len();
        for i in 0..orig_len {
            let Some(QuarantinePinSlot::Pinned {
                quarantine_gpu: qgpu,
                incarnation: pin_inc,
                obj,
                permanently_frozen: pin_frozen,
                uvm_live_mapping,
                uvm_range: Some(r),
            }) = self.dma_quarantine_pins[i]
            else {
                continue;
            };
            if qgpu != quarantine_gpu
                || r.gpu_va_space != gpu_va_space
                || (incarnation != 0 && pin_inc != 0 && pin_inc != incarnation)
                || r.length == 0
            {
                continue;
            }
            let r_base = r.base;
            let r_end = r_base.saturating_add(r.length);
            if end <= r_base || base >= r_end {
                continue;
            }
            let merged_frozen = pin_frozen || permanently_frozen;
            if !uvm_live_mapping {
                if permanently_frozen && !pin_frozen {
                    self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                        quarantine_gpu: qgpu,
                        incarnation: pin_inc,
                        obj,
                        permanently_frozen: true,
                        uvm_live_mapping: false,
                        uvm_range: Some(r),
                    });
                }
                continue;
            }
            if base <= r_base && r_end <= end {
                // Exact/subset cover: flip in-place (zero allocation).
                self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                    quarantine_gpu: qgpu,
                    incarnation: pin_inc,
                    obj,
                    permanently_frozen: merged_frozen,
                    uvm_live_mapping: false,
                    uvm_range: Some(r),
                });
            } else if base <= r_base && end < r_end {
                // Prefix overlap: quarantine `[r_base, end)`, keep `[end, r_end)` live.
                let new_slot = pin_res
                    .slots
                    .iter_mut()
                    .find_map(Option::take)
                    .or_else(|| self.dma_quarantine_pins.alloc_slot());
                if let Some(tail_slot) = new_slot {
                    self.dma_quarantine_pins[tail_slot] = Some(QuarantinePinSlot::Pinned {
                        quarantine_gpu: qgpu,
                        incarnation: pin_inc,
                        obj,
                        permanently_frozen: pin_frozen,
                        uvm_live_mapping: true,
                        uvm_range: Some(UvmPinRange {
                            gpu_va_space,
                            base: end,
                            length: r_end - end,
                        }),
                    });
                    self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                        quarantine_gpu: qgpu,
                        incarnation: pin_inc,
                        obj,
                        permanently_frozen: merged_frozen,
                        uvm_live_mapping: false,
                        uvm_range: Some(UvmPinRange {
                            gpu_va_space,
                            base: r_base,
                            length: end - r_base,
                        }),
                    });
                    self.video_cache_on_add(obj.gpu, obj.backing);
                } else {
                    // Fail closed on OOM: keep the whole overlapping slot live so valid surviving
                    // tail PTEs remain pinned across GPU quiescence until confirmed unmap or
                    // tree retirement.
                    self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                        quarantine_gpu: qgpu,
                        incarnation: pin_inc,
                        obj,
                        permanently_frozen: merged_frozen,
                        uvm_live_mapping: true,
                        uvm_range: Some(r),
                    });
                }
            } else if base > r_base && r_end <= end {
                // Suffix overlap: keep `[r_base, base)` live, quarantine `[base, r_end)`.
                let new_slot = pin_res
                    .slots
                    .iter_mut()
                    .find_map(Option::take)
                    .or_else(|| self.dma_quarantine_pins.alloc_slot());
                if let Some(head_slot) = new_slot {
                    self.dma_quarantine_pins[head_slot] = Some(QuarantinePinSlot::Pinned {
                        quarantine_gpu: qgpu,
                        incarnation: pin_inc,
                        obj,
                        permanently_frozen: pin_frozen,
                        uvm_live_mapping: true,
                        uvm_range: Some(UvmPinRange {
                            gpu_va_space,
                            base: r_base,
                            length: base - r_base,
                        }),
                    });
                    self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                        quarantine_gpu: qgpu,
                        incarnation: pin_inc,
                        obj,
                        permanently_frozen: merged_frozen,
                        uvm_live_mapping: false,
                        uvm_range: Some(UvmPinRange {
                            gpu_va_space,
                            base,
                            length: r_end - base,
                        }),
                    });
                    self.video_cache_on_add(obj.gpu, obj.backing);
                } else {
                    self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                        quarantine_gpu: qgpu,
                        incarnation: pin_inc,
                        obj,
                        permanently_frozen: merged_frozen,
                        uvm_live_mapping: true,
                        uvm_range: Some(r),
                    });
                }
            } else if base > r_base && end < r_end {
                // Interior overlap: keep `[r_base, base)` and `[end, r_end)` live, quarantine
                // `[base, end)`. Write the left-tail pin BEFORE requesting the right slot so
                // `alloc_slot()` cannot return the same free index twice when only one slot
                // remains and slab growth fails.
                let left_slot = pin_res
                    .slots
                    .iter_mut()
                    .find_map(Option::take)
                    .or_else(|| self.dma_quarantine_pins.alloc_slot());
                if let Some(l_slot) = left_slot {
                    self.dma_quarantine_pins[l_slot] = Some(QuarantinePinSlot::Pinned {
                        quarantine_gpu: qgpu,
                        incarnation: pin_inc,
                        obj,
                        permanently_frozen: pin_frozen,
                        uvm_live_mapping: true,
                        uvm_range: Some(UvmPinRange {
                            gpu_va_space,
                            base: r_base,
                            length: base - r_base,
                        }),
                    });
                    let right_slot = pin_res
                        .slots
                        .iter_mut()
                        .find_map(Option::take)
                        .or_else(|| self.dma_quarantine_pins.alloc_slot());
                    if let Some(r_slot) = right_slot {
                        self.dma_quarantine_pins[r_slot] = Some(QuarantinePinSlot::Pinned {
                            quarantine_gpu: qgpu,
                            incarnation: pin_inc,
                            obj,
                            permanently_frozen: pin_frozen,
                            uvm_live_mapping: true,
                            uvm_range: Some(UvmPinRange {
                                gpu_va_space,
                                base: end,
                                length: r_end - end,
                            }),
                        });
                        self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                            quarantine_gpu: qgpu,
                            incarnation: pin_inc,
                            obj,
                            permanently_frozen: merged_frozen,
                            uvm_live_mapping: false,
                            uvm_range: Some(UvmPinRange {
                                gpu_va_space,
                                base,
                                length: end - base,
                            }),
                        });
                        self.video_cache_on_add(obj.gpu, obj.backing);
                        self.video_cache_on_add(obj.gpu, obj.backing);
                    } else {
                        let _ = self.dma_quarantine_pins.clear_slot(l_slot);
                        // Keep the original pin live when interior split runs out of memory so
                        // valid left/right tail PTEs stay backed across GPU quiescence until
                        // confirmed unmap or tree retirement.
                        self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                            quarantine_gpu: qgpu,
                            incarnation: pin_inc,
                            obj,
                            permanently_frozen: merged_frozen,
                            uvm_live_mapping: true,
                            uvm_range: Some(r),
                        });
                    }
                } else {
                    self.dma_quarantine_pins[i] = Some(QuarantinePinSlot::Pinned {
                        quarantine_gpu: qgpu,
                        incarnation: pin_inc,
                        obj,
                        permanently_frozen: merged_frozen,
                        uvm_live_mapping: true,
                        uvm_range: Some(r),
                    });
                }
            }
        }
        if !self.uvm_range_covered(quarantine_gpu, incarnation, gpu_va_space, base, end) {
            if let Some(obj) = fallback_obj {
                self.pin_object_for_uvm_range_quarantine_incarnation(
                    quarantine_gpu,
                    incarnation,
                    permanently_frozen,
                    range,
                    obj,
                    pin_res,
                );
                return;
            }
        }
        self.release_dma_pin_reservation(pin_res);
    }
    /// Promotes independent UVM external-mapping pins covering `[base, base + length)` on
    /// `(quarantine_gpu, incarnation, gpu_va_space)` to `uvm_live_mapping: false` quarantine pins
    /// when keeping a GPU VA space whole, returning `true` if covered (even after the RM handle
    /// `(client, handle)` was already freed) or falling back to
    /// [`Self::pin_object_for_gpu_quarantine_infallible`].
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub fn promote_uvm_external_range_for_kept_va_space(
        &mut self,
        quarantine_gpu: u32,
        incarnation: u64,
        permanently_frozen: bool,
        gpu_va_space: u64,
        base: u64,
        length: u64,
        client: u32,
        handle: u32,
    ) -> bool {
        if length == 0 {
            return true;
        }
        let end = base.saturating_add(length);
        for slot in self.dma_quarantine_pins.iter_mut() {
            let Some(QuarantinePinSlot::Pinned {
                quarantine_gpu: qgpu,
                incarnation: pin_inc,
                permanently_frozen: pf,
                uvm_live_mapping,
                uvm_range: Some(r),
                ..
            }) = slot.as_mut()
            else {
                continue;
            };
            if *qgpu != quarantine_gpu
                || r.gpu_va_space != gpu_va_space
                || (incarnation != 0 && *pin_inc != 0 && *pin_inc != incarnation)
                || r.length == 0
            {
                continue;
            }
            let r_end = r.base.saturating_add(r.length);
            if end > r.base && base < r_end {
                *uvm_live_mapping = false;
                if permanently_frozen {
                    *pf = true;
                }
            }
        }
        if self.uvm_range_covered(quarantine_gpu, incarnation, gpu_va_space, base, end) {
            return true;
        }
        if client != 0 && handle != 0 {
            return self.pin_object_for_gpu_quarantine_infallible(
                client,
                handle,
                quarantine_gpu,
                incarnation,
                permanently_frozen,
            );
        }
        false
    }
    /// Releases all non-frozen `dma_quarantine_pins` entries owned by `(quarantine_gpu,
    /// incarnation, gpu_va_space)` (both `live_mapping: true` and `live_mapping: false`) once
    /// that page tree is destroyed/retired, freeing backing only if unreferenced.
    #[inline(never)]
    pub fn release_uvm_pins_for_va_space(
        &mut self,
        quarantine_gpu: u32,
        incarnation: u64,
        gpu_va_space: u64,
        os: &mut dyn OsMemory,
    ) {
        if gpu_va_space == 0 {
            return;
        }
        for i in 0..self.dma_quarantine_pins.len() {
            if matches!(
                self.dma_quarantine_pins[i],
                Some(QuarantinePinSlot::Pinned {
                    quarantine_gpu: qgpu,
                    incarnation: pin_inc,
                    permanently_frozen: false,
                    uvm_range: Some(r),
                    ..
                }) if qgpu == quarantine_gpu
                    && r.gpu_va_space == gpu_va_space
                    && (incarnation == 0 || pin_inc == 0 || pin_inc == incarnation)
            ) {
                if let Some(QuarantinePinSlot::Pinned { obj, .. }) =
                    self.dma_quarantine_pins.clear_slot(i)
                {
                    self.video_cache_on_remove(obj.gpu, obj.backing);
                    if !self.has_backing_ref(obj.gpu, obj.backing) {
                        release(&obj, os);
                        if matches!(obj.backing, Backing::Video { scatter_id, .. } if scatter_id != 0)
                        {
                            self.release_video_scatter(obj.backing);
                        }
                    }
                }
            }
        }
    }
    /// Releases `b`'s OS pages / user locks / scatter chain when no remaining live object,
    /// live hardware-mapped `DmaMapping`, export pin, or quarantine pin still references it.
    pub fn release_if_unreferenced(&mut self, b: DmaBackingRef, os: &mut dyn OsMemory) {
        let backing = b.backing.into_backing();
        if !self.has_backing_ref(b.gpu, backing) {
            let obj = b.to_object();
            release(&obj, os);
            if matches!(backing, Backing::Video { scatter_id, .. } if scatter_id != 0) {
                self.release_video_scatter(backing);
            }
        }
    }
    /// Quarantines a DMA VA reservation installed at `slot` after an unconfirmed TLB rollback
    /// (`0x65`), extending the reserved span to `full_span`, detaching client handle references
    /// so handle frees cannot drop the reservation, and infallibly pinning every backing
    /// (`attempted` and `previous`) into the pre-reserved slots until GPU quiescence/teardown.
    #[inline(never)]
    pub fn quarantine_dma_va(
        &mut self,
        slot: usize,
        full_span: u64,
        attempted: Option<Object>,
        previous: Option<Object>,
        mut pin_res: DmaPinReservation,
    ) {
        let Some(mut m) = self.remove_dma_mapping_at(slot) else {
            self.release_dma_pin_reservation(pin_res);
            return;
        };
        let qgpu = m.gpu;
        let qinc = if m.gpu_incarnation != 0 {
            m.gpu_incarnation
        } else {
            self.current_gpu_incarnation(qgpu)
        };
        let frozen = m.permanently_frozen;
        let cur_span = m.last.saturating_sub(m.base).saturating_add(1);
        let span = full_span.max(cur_span).max(0x1000);
        if let Some(last) = m.base.checked_add(span - 1) {
            m.last = last;
        }
        m.mapped_size = m.mapped_size.max(span);
        m.dma = 0;
        m.memory = 0;
        m.reserves_va = true;
        m.quarantined = true;
        m.backing = None;
        let _ = self.insert_dma_mapping(m);
        if let Some(obj) = attempted {
            self.pin_dma_quarantine_into(qgpu, qinc, obj, frozen, false, None, &mut pin_res);
        }
        if let Some(prev_obj) = previous {
            self.pin_dma_quarantine_into(qgpu, qinc, prev_obj, frozen, false, None, &mut pin_res);
        }
        self.release_dma_pin_reservation(pin_res);
    }
    /// Returns `true` when any unfrozen quarantined DMA VA reservation, quarantine backing pin,
    /// or `QuarantinedVirtual` sparse reservation remains held for `gpu` (permanently frozen
    /// entries are already pinned independently).
    pub fn has_quarantined_dma_for_gpu(&self, gpu: u32) -> bool {
        self.dma_mappings
            .iter()
            .flatten()
            .any(|m| m.quarantined && !m.permanently_frozen && m.gpu == gpu)
            || self.dma_quarantine_pins.iter().flatten().any(|slot| {
                matches!(
                    slot,
                    QuarantinePinSlot::Pinned {
                        quarantine_gpu,
                        permanently_frozen,
                        uvm_live_mapping,
                        ..
                    } if *quarantine_gpu == gpu
                        && !*permanently_frozen
                        && !*uvm_live_mapping
                )
            })
            || self
                .inline_quarantine
                .iter()
                .any(|pin| pin.active && !pin.permanently_frozen && pin.quarantine_gpu == gpu)
            || self.objects.iter().flatten().any(|o| {
                o.gpu == gpu
                    && matches!(
                        o.backing,
                        Backing::QuarantinedVirtual {
                            permanently_frozen: false,
                            ..
                        }
                    )
            })
    }
    /// Permanently freezes all live `FLAG_SPARSE` `Backing::Virtual` objects and
    /// `Backing::QuarantinedVirtual` orphans on `gpu` so later teardown skips
    /// `unmap_range_for_space` against replacement hardware and preserves their VA ranges.
    pub fn freeze_sparse_virtual_for_gpu(&mut self, gpu: u32) -> bool {
        self.freeze_sparse_virtual_for_gpu_matching(gpu, |_| true)
    }

    pub fn freeze_sparse_virtual_for_gpu_matching<F: FnMut(u64) -> bool>(
        &mut self,
        gpu: u32,
        mut matches_inc: F,
    ) -> bool {
        let mut any_frozen = false;
        let len = self.objects.len();
        for idx in 0..len {
            let obj_inc = self.object_incarnation_at(idx);
            if !matches_inc(obj_inc) {
                continue;
            }
            if let Some(obj) = self.objects[idx].as_mut() {
                if obj.gpu != gpu {
                    continue;
                }
                match &mut obj.backing {
                    Backing::Virtual {
                        sparse: true,
                        permanently_frozen,
                        ..
                    }
                    | Backing::QuarantinedVirtual {
                        permanently_frozen, ..
                    } => {
                        *permanently_frozen = true;
                        any_frozen = true;
                    }
                    _ => {}
                }
            }
        }
        any_frozen
    }
    /// Permanently freezes all currently quarantined DMA VA reservations, backing pins, and
    /// sparse virtual reservations for `gpu` so later quiescence notifications (e.g. from a
    /// replacement incarnation at the same slot) cannot release them while still allowing the
    /// replacement's own new entries to clean up normally. Returns `true` iff any entry for
    /// `gpu` is frozen (newly or previously).
    pub fn freeze_quarantined_dma_for_gpu(&mut self, gpu: u32) -> bool {
        self.freeze_quarantined_dma_for_gpu_matching(gpu, |_| true)
    }

    /// Incarnation-scoped variant of [`Self::freeze_quarantined_dma_for_gpu`]: freezes ONLY
    /// records on `gpu` whose captured incarnation satisfies `matches_inc`, leaving records
    /// created by a distinct replacement incarnation untouched.
    pub fn freeze_quarantined_dma_for_gpu_matching<F: FnMut(u64) -> bool>(
        &mut self,
        gpu: u32,
        mut matches_inc: F,
    ) -> bool {
        let mut any_frozen = self.freeze_sparse_virtual_for_gpu_matching(gpu, &mut matches_inc);
        for slot in self.dma_mappings.iter_mut() {
            if let Some(m) = slot.as_mut() {
                if m.gpu == gpu && matches_inc(m.gpu_incarnation) {
                    m.permanently_frozen = true;
                    any_frozen = true;
                }
            }
        }
        for slot in self.dma_quarantine_pins.iter_mut() {
            if let Some(QuarantinePinSlot::Pinned {
                quarantine_gpu,
                incarnation,
                permanently_frozen,
                ..
            }) = slot.as_mut()
            {
                if *quarantine_gpu == gpu && matches_inc(*incarnation) {
                    *permanently_frozen = true;
                    any_frozen = true;
                }
            }
        }
        for pin in self.inline_quarantine.iter_mut() {
            if pin.active && pin.quarantine_gpu == gpu && matches_inc(pin.incarnation) {
                pin.permanently_frozen = true;
                any_frozen = true;
            }
        }
        any_frozen
    }
    /// Releases all non-frozen quarantined DMA VA reservations, orphan `QuarantinedVirtual`
    /// reservations, and matching-incarnation backing pins for `gpu` once the GPU attachment has
    /// confirmed deactivation/quiescence, freeing any OS pages, user locks, or scatter chains that
    /// no remaining live memory object, frozen pin, non-matching incarnation pin, or export pin
    /// still references.
    #[inline(never)]
    pub fn release_dma_quarantine_for_gpu_matching<F: FnMut(u64) -> bool>(
        &mut self,
        gpu: u32,
        os: &mut dyn OsMemory,
        mut incarnation_matches: F,
    ) {
        for i in 0..self.dma_mappings.len() {
            if self.dma_mappings[i].is_some_and(|m| {
                m.quarantined
                    && !m.permanently_frozen
                    && m.gpu == gpu
                    && incarnation_matches(m.gpu_incarnation)
            }) {
                if let Some(m) = self.remove_dma_mapping_at(i) {
                    if let Some(b) = m.backing {
                        self.release_if_unreferenced(b, os);
                    }
                }
            }
        }
        for i in 0..self.objects.len() {
            let obj_inc = self.object_incarnation_at(i);
            if self.objects[i].is_some_and(|o| {
                o.client == 0
                    && o.handle == 0
                    && o.gpu == gpu
                    && incarnation_matches(obj_inc)
                    && matches!(
                        o.backing,
                        Backing::QuarantinedVirtual {
                            permanently_frozen: false,
                            ..
                        }
                    )
            }) {
                // Unlink exact slot `i` from `obj_index` before recycling the slab slot so
                // multiple `(0, 0)` sparse orphans remain properly linked and slot reuse cannot
                // create a bucket self-loop.
                self.obj_index.remove(0, 0, i);
                self.objects.clear_slot(i);
            }
        }
        for i in 0..self.dma_quarantine_pins.len() {
            if matches!(
                self.dma_quarantine_pins[i],
                Some(QuarantinePinSlot::Pinned {
                    quarantine_gpu,
                    incarnation,
                    permanently_frozen,
                    uvm_live_mapping,
                    ..
                }) if quarantine_gpu == gpu
                    && !permanently_frozen
                    && !uvm_live_mapping
                    && (incarnation == 0 || incarnation_matches(incarnation))
            ) {
                if let Some(QuarantinePinSlot::Pinned { obj, .. }) =
                    self.dma_quarantine_pins.clear_slot(i)
                {
                    self.video_cache_on_remove(obj.gpu, obj.backing);
                    if !self.has_backing_ref(obj.gpu, obj.backing) {
                        release(&obj, os);
                        if matches!(obj.backing, Backing::Video { scatter_id, .. } if scatter_id != 0)
                        {
                            self.release_video_scatter(obj.backing);
                        }
                    }
                }
            }
        }
        let inline_len = self.inline_quarantine.len().min(self.objects.len());
        for i in 0..inline_len {
            let pin = self.inline_quarantine[i];
            if pin.active
                && pin.quarantine_gpu == gpu
                && !pin.permanently_frozen
                && (pin.incarnation == 0 || incarnation_matches(pin.incarnation))
            {
                let keep_userd = pin.userd_orphan;
                let clear_orphan =
                    !keep_userd && self.objects[i].is_some_and(|o| o.client == 0 && o.handle == 0);
                let captured_inc = pin.object_incarnation;
                self.inline_quarantine[i] = InlineQuarantinePin {
                    userd_orphan: keep_userd,
                    object_incarnation: if clear_orphan || self.objects[i].is_none() {
                        0
                    } else {
                        captured_inc
                    },
                    ..InlineQuarantinePin::EMPTY
                };
                if clear_orphan {
                    if let Some(obj) = self.objects.clear_slot(i) {
                        self.video_cache_on_remove(obj.gpu, obj.backing);
                        if !self.has_backing_ref(obj.gpu, obj.backing) {
                            release(&obj, os);
                            if matches!(obj.backing, Backing::Video { scatter_id, .. } if scatter_id != 0)
                            {
                                self.release_video_scatter(obj.backing);
                            }
                        }
                    }
                }
            }
        }
    }
    /// Releases all non-frozen quarantined DMA VA reservations, backing pins, and orphan
    /// `QuarantinedVirtual` reservations for `gpu` once the GPU has been deactivated/quiesced,
    /// freeing any OS pages, user locks, or scatter chains that no remaining live memory object,
    /// frozen pin, or export pin references.
    pub fn release_dma_quarantine_for_gpu(&mut self, gpu: u32, os: &mut dyn OsMemory) {
        self.release_dma_quarantine_for_gpu_matching(gpu, os, |_| true);
    }
    /// Returns `true` when `(client, space, gpu, root, dma, memory, va)` matches a live
    /// `permanently_frozen` entry in `dma_mappings` (used by the native `Node::unmap_memory_dma`
    /// fallback path).
    #[allow(clippy::too_many_arguments)]
    pub fn has_frozen_dma_va_in_root(
        &self,
        client: u32,
        space: u32,
        gpu: Option<u32>,
        root: Option<DmaRoot>,
        dma: u32,
        memory: u32,
        va: u64,
    ) -> bool {
        self.dma_mappings.iter().flatten().any(|m| {
            !m.quarantined
                && m.permanently_frozen
                && m.client == client
                && m.space == space
                && gpu.is_none_or(|g| m.gpu == g)
                && root.is_none_or(|r| m.root == r)
                && m.dma == dma
                && (memory == 0 || m.memory == memory)
                && m.base == va
        })
    }
    /// Returns `true` when `(client, space, dma, memory, va)` matches a live `permanently_frozen`
    /// entry in `dma_mappings` (used by the native `Node::unmap_memory_dma` fallback path).
    pub fn has_frozen_dma_va(
        &self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        va: u64,
    ) -> bool {
        self.has_frozen_dma_va_in_root(client, space, None, None, dma, memory, va)
    }
    /// Returns `true` when any live DMA mapping on `(gpu, root)` other than a same-client,
    /// same-space, same-root, same-base record overlaps `[base, base + mapped_size)`.
    pub fn has_conflicting_dma_overlap_in_root(
        &self,
        client: u32,
        space: u32,
        gpu: u32,
        root: DmaRoot,
        base: u64,
        mapped_size: u64,
    ) -> bool {
        if mapped_size == 0 {
            return false;
        }
        let Some(map_last) = base.checked_add(mapped_size - 1) else {
            return true;
        };
        self.dma_mappings.iter().flatten().any(|m| {
            !m.quarantined
                && m.gpu == gpu
                && m.root == root
                && !(m.base == base && m.client == client && m.space == space)
                && m.mapped_size > 0
                && m.base
                    .checked_add(m.mapped_size - 1)
                    .is_some_and(|m_last| m.base <= map_last && base <= m_last)
        })
    }
    /// Returns `true` when any live DMA mapping on `(gpu, SharedPdb(pdb))` other than a
    /// same-client, same-space, same-base record overlaps `[base, base + mapped_size)`.
    pub fn has_conflicting_dma_overlap(
        &self,
        client: u32,
        space: u32,
        gpu: u32,
        pdb: u64,
        base: u64,
        mapped_size: u64,
    ) -> bool {
        self.has_conflicting_dma_overlap_in_root(
            client,
            space,
            gpu,
            DmaRoot::SharedPdb(pdb),
            base,
            mapped_size,
        )
    }

    /// Transactionally records an explicit `in_va != 0` DMA mapping keyed by its effective
    /// hardware root `(gpu, root)` so `take_dma_va_in_root` knows its exact span, returning
    /// `(new_slot, previous_mapping)` so the caller can roll back cleanly if hardware mapping
    /// fails. Preserves independent records for the same VA in different roots while keeping
    /// same-root replacement and rejecting overlaps with quarantined or conflicting same-root
    /// live mappings.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn record_dma_va_transactional_in_root(
        &mut self,
        client: u32,
        device: u32,
        space: u32,
        gpu: u32,
        root: DmaRoot,
        dma: u32,
        memory: u32,
        base: u64,
        size: u64,
        mapped_size: u64,
        reserves_va: bool,
        backing: Option<DmaBackingRef>,
    ) -> Option<(usize, Option<DmaMapping>)> {
        let span = size.max(0x1000);
        let last = base.checked_add(span - 1)?;
        // Reject a zero-length physical DMA mapping or replacement before removing any
        // previous live mapping; keep `mapped_size == 0` valid only for genuinely software-only
        // records (`backing.is_none()` and not replacing a live hardware-mapped entry).
        if mapped_size == 0 && backing.is_some() {
            return None;
        }
        if mapped_size > 0
            && (self.has_quarantined_dma_va_in_root(gpu, root, base, mapped_size)
                || self.has_conflicting_dma_overlap_in_root(
                    client,
                    space,
                    gpu,
                    root,
                    base,
                    mapped_size,
                ))
        {
            return None;
        }
        let key = dma_base_key(base);
        if mapped_size == 0 {
            let replaces_hw = self.dma_mappings.iter().flatten().any(|m| {
                !m.quarantined
                    && m.client == client
                    && m.space == space
                    && m.gpu == gpu
                    && m.root == root
                    && m.base == base
                    && m.mapped_size > 0
            });
            if replaces_hw {
                return None;
            }
        }
        let mut prev = None;
        loop {
            let existing = if self.dma_index.is_active() {
                self.dma_index.find(client, key, |s| {
                    self.dma_mappings[s].is_some_and(|m| {
                        !m.quarantined
                            && m.client == client
                            && m.space == space
                            && m.gpu == gpu
                            && m.root == root
                            && m.base == base
                    })
                })
            } else {
                self.dma_mappings.iter().position(|slot| {
                    slot.is_some_and(|m| {
                        !m.quarantined
                            && m.client == client
                            && m.space == space
                            && m.gpu == gpu
                            && m.root == root
                            && m.base == base
                    })
                })
            };
            match existing {
                Some(slot) => {
                    let removed = self.remove_dma_mapping_at(slot);
                    if prev.is_none() {
                        prev = removed;
                    }
                }
                None => break,
            }
        }
        let new_mapping = DmaMapping {
            client,
            device,
            space,
            gpu,
            gpu_incarnation: 0,
            root,
            dma,
            memory,
            base,
            last,
            mapped_size,
            reserves_va,
            quarantined: false,
            permanently_frozen: false,
            backing: if mapped_size > 0 { backing } else { None },
        };
        match self.insert_dma_mapping(new_mapping) {
            Some(slot) => Some((slot, prev)),
            None => {
                if let Some(old) = prev {
                    let _ = self.insert_dma_mapping(old);
                }
                None
            }
        }
    }
    /// Compatibility wrapper keyed on `DmaRoot::SharedPdb(pdb)`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_dma_va_transactional_shared_pdb(
        &mut self,
        client: u32,
        space: u32,
        gpu: u32,
        pdb: u64,
        dma: u32,
        memory: u32,
        base: u64,
        size: u64,
        mapped_size: u64,
        reserves_va: bool,
        backing: Option<DmaBackingRef>,
    ) -> Option<(usize, Option<DmaMapping>)> {
        self.record_dma_va_transactional_in_root(
            client,
            0,
            space,
            gpu,
            DmaRoot::SharedPdb(pdb),
            dma,
            memory,
            base,
            size,
            mapped_size,
            reserves_va,
            backing,
        )
    }
    /// Records an explicit fixed-VA mapping keyed by `(client, space, gpu, root, base)` without
    /// performing cross-root overlap rejection so `Node::map_memory_dma` can retry overlapping
    /// `pending_cleanup` entries and run `reserve_dma_map` with exact status ordering while still
    /// allowing independent SplitVAS roots / GPUs to coexist at the same fixed VA.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn record_dma_va_transactional_for_root(
        &mut self,
        client: u32,
        device: u32,
        space: u32,
        gpu: u32,
        root: DmaRoot,
        dma: u32,
        memory: u32,
        base: u64,
        size: u64,
        mapped_size: u64,
        reserves_va: bool,
    ) -> Option<(usize, Option<DmaMapping>)> {
        let span = size.max(0x1000);
        let last = base.checked_add(span - 1)?;
        let key = dma_base_key(base);
        let mut prev = None;
        loop {
            let existing = if self.dma_index.is_active() {
                self.dma_index.find(client, key, |s| {
                    self.dma_mappings[s].is_some_and(|m| {
                        !m.quarantined
                            && m.client == client
                            && m.space == space
                            && m.gpu == gpu
                            && m.root == root
                            && m.base == base
                    })
                })
            } else {
                self.dma_mappings.iter().position(|slot| {
                    slot.is_some_and(|m| {
                        !m.quarantined
                            && m.client == client
                            && m.space == space
                            && m.gpu == gpu
                            && m.root == root
                            && m.base == base
                    })
                })
            };
            match existing {
                Some(slot) => {
                    let removed = self.remove_dma_mapping_at(slot);
                    if prev.is_none() {
                        prev = removed;
                    }
                }
                None => break,
            }
        }
        let new_mapping = DmaMapping {
            client,
            device,
            space,
            gpu,
            gpu_incarnation: 0,
            root,
            dma,
            memory,
            base,
            last,
            mapped_size,
            reserves_va,
            quarantined: false,
            permanently_frozen: false,
            backing: None,
        };
        match self.insert_dma_mapping(new_mapping) {
            Some(slot) => Some((slot, prev)),
            None => {
                if let Some(old) = prev {
                    let _ = self.insert_dma_mapping(old);
                }
                None
            }
        }
    }
    /// Transactionally records an explicit `in_va != 0` DMA mapping in `dma_mappings`,
    /// replacing any non-quarantined entry with the same `(client, space, base)`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_dma_va_transactional(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        base: u64,
        size: u64,
        mapped_size: u64,
        reserves_va: bool,
    ) -> Option<(usize, Option<DmaMapping>)> {
        self.record_dma_va_transactional_for_root(
            client,
            0,
            space,
            0,
            DmaRoot::SharedPdb(0),
            dma,
            memory,
            base,
            size,
            mapped_size,
            reserves_va,
        )
    }
    /// Rolls back a DMA mapping installed at `slot`, restoring `prev` if it replaced one.
    pub fn rollback_dma_va(&mut self, slot: usize, prev: Option<DmaMapping>) {
        let _ = self.remove_dma_mapping_at(slot);
        if let Some(old) = prev {
            let _ = self.insert_dma_mapping(old);
        }
    }

    /// Non-removing lookup returning the recorded memory handle for an active (non-quarantined)
    /// DMA mapping at `(client, space, base)`.
    #[cfg(test)]
    pub fn recorded_dma_memory_at(&self, client: u32, space: u32, base: u64) -> Option<u32> {
        self.dma_mappings.iter().flatten().find_map(|m| {
            (!m.quarantined && m.client == client && m.space == space && m.base == base)
                .then_some(m.memory)
        })
    }
    /// Records an explicit `in_va != 0` DMA mapping so `take_dma_va` knows its exact span.
    /// Pass `reserves_va = true` only for un-ranged virtual handles (`0x70`); ranged `0x50a0`
    /// handles already reserve their VA range via `Backing::Virtual`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_dma_va(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        base: u64,
        size: u64,
        reserves_va: bool,
    ) -> bool {
        self.record_dma_va_transactional(
            client,
            space,
            dma,
            memory,
            base,
            size,
            size.max(0x1000),
            reserves_va,
        )
        .is_some()
    }
    /// Returns `true` if any live hardware-mapped (`mapped_size > 0`) or quarantined DMA
    /// record on `(gpu, root)` overlaps `[base, base + size)`.
    pub fn has_hw_dma_overlap_in_root(
        &self,
        client: u32,
        space: u32,
        gpu: u32,
        root: DmaRoot,
        base: u64,
        size: u64,
    ) -> bool {
        let span = size.max(0x1000).div_ceil(0x1000).saturating_mul(0x1000);
        let last = base.saturating_add(span.saturating_sub(1));
        self.dma_mappings.iter().flatten().any(|m| {
            m.gpu == gpu
                && m.root == root
                && (m.quarantined
                    || (m.mapped_size > 0
                        && ((m.client == client && m.space == space)
                            || matches!(
                                root,
                                DmaRoot::DeviceDefaultSpace(_) | DmaRoot::ExplicitSpace(_)
                            ))))
                && m.base <= last
                && base <= m.last
        })
    }
    /// Validates an `NV_ESC_RM_UNMAP_MEMORY_DMA` request without mutating the ledger,
    /// returning `Ok(Some((slot, mapping, unmap_len, full_remove)))` when a live mapping
    /// matches so the caller can clear/invalidate hardware PTEs BEFORE committing removal.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn plan_dma_unmap_in_root(
        &mut self,
        client: u32,
        space: u32,
        root: Option<DmaRoot>,
        dma: u32,
        memory: u32,
        va: u64,
        req_size: u64,
    ) -> Result<Option<(usize, DmaMapping, u64, bool)>, NvStatus> {
        self.last_unmap_dma_size = 0;
        let key = dma_base_key(va);
        let matches_root = |m: &DmaMapping| root.is_none_or(|r| m.root == r);
        let slot = if self.dma_index.is_active() {
            self.dma_index.find(client, key, |s| {
                self.dma_mappings[s].is_some_and(|m| {
                    !m.quarantined
                        && m.client == client
                        && m.space == space
                        && matches_root(&m)
                        && m.dma == dma
                        && m.memory == memory
                        && m.base == va
                })
            })
        } else {
            self.dma_mappings.iter().position(|slot| {
                slot.is_some_and(|m| {
                    !m.quarantined
                        && m.client == client
                        && m.space == space
                        && matches_root(&m)
                        && m.dma == dma
                        && m.memory == memory
                        && m.base == va
                })
            })
        };
        let Some(slot) = slot else {
            let interior = self.dma_mappings.iter().flatten().any(|m| {
                !m.quarantined
                    && m.client == client
                    && m.space == space
                    && matches_root(m)
                    && m.dma == dma
                    && m.memory == memory
                    && m.base < va
                    && va <= m.last
            });
            if interior {
                return Err(status::NOT_SUPPORTED);
            }
            return Ok(None);
        };
        let Some(current) = self.dma_mappings[slot] else {
            return Ok(None);
        };
        let mapped_size = current.mapped_size;
        let aligned_req = if req_size == 0 {
            0
        } else {
            req_size.div_ceil(0x1000).saturating_mul(0x1000)
        };
        if aligned_req == 0 || aligned_req >= mapped_size {
            return Ok(Some((slot, current, mapped_size, true)));
        }
        let Some(new_base) = current.base.checked_add(aligned_req) else {
            return Err(status::INVALID_ARGUMENT);
        };
        if new_base > current.last {
            return Err(status::INVALID_ARGUMENT);
        }
        Ok(Some((slot, current, aligned_req, false)))
    }

    /// Removes or partially shrinks a DMA mapping on `NV_ESC_RM_UNMAP_MEMORY_DMA` (`0x58`),
    /// requiring `(client, space, gpu, root, dma, memory, base)` to match and recording the exact
    /// unmapped span in `last_unmap_dma_size` for `post_unmap_memory_dma`.
    /// `req_size == 0` unmaps the whole mapping; an interior partial unmap is rejected with
    /// `status::NOT_SUPPORTED` before modifying the mapping record.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn take_dma_va_in_root(
        &mut self,
        client: u32,
        space: u32,
        gpu: Option<u32>,
        root: Option<DmaRoot>,
        dma: u32,
        memory: u32,
        va: u64,
        req_size: u64,
    ) -> Result<Option<u64>, NvStatus> {
        self.last_unmap_dma_size = 0;
        let key = dma_base_key(va);
        let matches_scope =
            |m: &DmaMapping| gpu.is_none_or(|g| m.gpu == g) && root.is_none_or(|r| m.root == r);
        let slot = if self.dma_index.is_active() {
            self.dma_index.find(client, key, |s| {
                self.dma_mappings[s].is_some_and(|m| {
                    !m.quarantined
                        && m.client == client
                        && m.space == space
                        && matches_scope(&m)
                        && m.dma == dma
                        && m.memory == memory
                        && m.base == va
                })
            })
        } else {
            self.dma_mappings.iter().position(|slot| {
                slot.is_some_and(|m| {
                    !m.quarantined
                        && m.client == client
                        && m.space == space
                        && matches_scope(&m)
                        && m.dma == dma
                        && m.memory == memory
                        && m.base == va
                })
            })
        };
        let Some(slot) = slot else {
            let interior = self.dma_mappings.iter().flatten().any(|m| {
                !m.quarantined
                    && m.client == client
                    && m.space == space
                    && matches_scope(m)
                    && m.dma == dma
                    && m.memory == memory
                    && m.base < va
                    && va <= m.last
            });
            if interior {
                return Err(status::NOT_SUPPORTED);
            }
            return Ok(None);
        };
        let Some(current) = self.dma_mappings[slot] else {
            return Ok(None);
        };
        let mapped_size = current.mapped_size;
        let aligned_req = if req_size == 0 {
            0
        } else {
            req_size.div_ceil(0x1000).saturating_mul(0x1000)
        };
        if aligned_req == 0 || aligned_req >= mapped_size {
            let Some(removed) = self.remove_dma_mapping_at(slot) else {
                return Ok(None);
            };
            // Remove any additional non-quarantined VA record for the same mapping on full unmap
            // so no stale entry can survive an earlier remap or alias.
            loop {
                let extra = if self.dma_index.is_active() {
                    self.dma_index.find(client, key, |s| {
                        self.dma_mappings[s].is_some_and(|m| {
                            !m.quarantined
                                && m.client == client
                                && m.space == space
                                && matches_scope(&m)
                                && m.dma == dma
                                && m.memory == memory
                                && m.base == va
                        })
                    })
                } else {
                    self.dma_mappings.iter().position(|slot| {
                        slot.is_some_and(|m| {
                            !m.quarantined
                                && m.client == client
                                && m.space == space
                                && matches_scope(&m)
                                && m.dma == dma
                                && m.memory == memory
                                && m.base == va
                        })
                    })
                };
                match extra {
                    Some(extra_slot) => {
                        let _ = self.remove_dma_mapping_at(extra_slot);
                    }
                    None => break,
                }
            }
            self.last_unmap_dma_size = removed.mapped_size;
            return Ok(Some(removed.mapped_size));
        }
        // Prefix partial unmap: keep the remaining `[new_base ..= last]` VA range reserved
        // and publish only the requested unmap span.
        let Some(new_base) = current.base.checked_add(aligned_req) else {
            return Err(status::INVALID_ARGUMENT);
        };
        if new_base > current.last {
            return Err(status::INVALID_ARGUMENT);
        }
        let Some(removed) = self.remove_dma_mapping_at(slot) else {
            return Ok(None);
        };
        let mut remaining = removed;
        remaining.base = new_base;
        remaining.mapped_size = mapped_size - aligned_req;
        if self.insert_dma_mapping(remaining).is_none() {
            let _ = self.insert_dma_mapping(removed);
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        self.last_unmap_dma_size = aligned_req;
        Ok(Some(aligned_req))
    }
    /// Compatibility wrapper for callers without a split-RM root filter.
    pub fn take_dma_va(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        va: u64,
        req_size: u64,
    ) -> Result<Option<u64>, NvStatus> {
        self.take_dma_va_in_root(client, space, None, None, dma, memory, va, req_size)
    }
    fn is_inline_quarantined_orphan(&self, slot: usize, object: Object) -> bool {
        object.client == 0
            && object.handle == 0
            && self
                .inline_quarantine
                .get(slot)
                .is_some_and(|pin| pin.active || pin.userd_orphan)
    }
    fn obj_slot(&self, client: u32, handle: u32) -> Option<usize> {
        if self.obj_index.is_active() {
            return self.obj_index.find(client, handle, |slot| {
                self.objects[slot].is_some_and(|object| {
                    object.client == client
                        && object.handle == handle
                        && !self.is_inline_quarantined_orphan(slot, object)
                })
            });
        }
        self.objects.iter().enumerate().position(|(slot, entry)| {
            entry.is_some_and(|object| {
                object.client == client
                    && object.handle == handle
                    && !self.is_inline_quarantined_orphan(slot, object)
            })
        })
    }
    pub fn find(&self, client: u32, handle: u32) -> Option<Object> {
        let slot = self.obj_slot(client, handle)?;
        self.objects[slot]
    }
    pub fn client_has_gpu(&self, client: u32, gpu_id: u32) -> bool {
        if client == 0 || gpu_id == 0 {
            return false;
        }
        self.objects
            .iter()
            .flatten()
            .any(|object| object.client == client && object.gpu == gpu_id)
    }
    pub fn find_mut(&mut self, client: u32, handle: u32) -> Option<&mut Object> {
        let slot = self.obj_slot(client, handle)?;
        self.objects[slot].as_mut()
    }
    pub fn insert(&mut self, object: Object) -> Result<(), NvStatus> {
        self.insert_with_incarnation(object, 0)
    }
    pub fn insert_with_incarnation(
        &mut self,
        object: Object,
        incarnation: u64,
    ) -> Result<(), NvStatus> {
        let slot = self
            .objects
            .insert(object)
            .ok_or(status::INSUFFICIENT_RESOURCES)?;
        while self.inline_quarantine.len() <= slot {
            if !self.inline_quarantine.try_push(InlineQuarantinePin::EMPTY) {
                let _ = self.objects.clear_slot(slot);
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        let obj_inc = if incarnation != 0 {
            incarnation
        } else {
            self.current_gpu_incarnation(object.gpu)
        };
        self.inline_quarantine[slot] = InlineQuarantinePin {
            object_incarnation: obj_inc,
            ..InlineQuarantinePin::EMPTY
        };
        self.obj_index.insert(object.client, object.handle, slot);
        if !self.dma_refs_disabled {
            while self.dma_refs.len() <= slot {
                if !self.dma_refs.try_push(0) {
                    self.dma_refs_disabled = true;
                    break;
                }
            }
            if !self.dma_refs_disabled {
                self.dma_refs[slot] = 0;
            }
        }
        self.video_cache_on_add(object.gpu, object.backing);
        if let Backing::Virtual {
            space,
            range: Some(ext),
            ..
        } = object.backing
        {
            self.virt_cache_on_add(object.client, space, ext);
        }
        Ok(())
    }
    pub fn has_room(&self) -> bool {
        self.objects.has_room()
    }
    pub fn remove(&mut self, client: u32, handle: u32) -> Option<Object> {
        self.remove_preserving_system_userd(client, handle, |_| false)
    }
    /// Removes `(client, handle)` from the object table, converting the slot in-place into a
    /// zero-allocation `(0, 0)` orphan when it holds an inline quarantine pin under OOM and/or
    /// when `has_sysmem_userd(pages)` reports a live channel still referencing its system-memory
    /// USERD pages (and no separate system orphan for `pages` already exists).
    pub fn remove_preserving_system_userd(
        &mut self,
        client: u32,
        handle: u32,
        has_sysmem_userd: impl FnOnce(OsToken) -> bool,
    ) -> Option<Object> {
        let obj_slot = self.obj_slot(client, handle);
        let need_dma_scan = self.dma_refs_disabled
            || obj_slot.is_none_or(|s| s >= self.dma_refs.len() || self.dma_refs[s] > 0);
        if need_dma_scan {
            for i in 0..self.dma_mappings.len() {
                if self.dma_mappings[i].is_some_and(|m| {
                    !m.quarantined && m.client == client && (m.dma == handle || m.memory == handle)
                }) {
                    let _ = self.remove_dma_mapping_at(i);
                }
            }
        }
        let slot = obj_slot?;
        let removed = self.objects[slot]?;
        let keep_userd_orphan = match removed.backing {
            Backing::System { pages, .. } => {
                pages != 0 && has_sysmem_userd(pages) && !self.has_system_orphan(pages)
            }
            _ => false,
        };
        let inline_pin = self
            .inline_quarantine
            .get(slot)
            .copied()
            .unwrap_or(InlineQuarantinePin::EMPTY);
        self.obj_index.remove(client, handle, slot);
        if !self.dma_refs_disabled && slot < self.dma_refs.len() {
            self.dma_refs[slot] = 0;
        }
        if inline_pin.active {
            // Promote to `dma_quarantine_pins` if memory is available; otherwise keep the
            // backing in-place as a `(0, 0)` inline-quarantined orphan (zero allocation) so
            // `has_backing_ref()` and `video_cache` remain intact until GPU quiescence.
            if let Some(pin_idx) = self.dma_quarantine_pins.alloc_slot() {
                self.dma_quarantine_pins[pin_idx] = Some(QuarantinePinSlot::Pinned {
                    quarantine_gpu: inline_pin.quarantine_gpu,
                    incarnation: inline_pin.incarnation,
                    obj: Object {
                        client: 0,
                        handle: 0,
                        ..removed
                    },
                    permanently_frozen: inline_pin.permanently_frozen,
                    uvm_live_mapping: false,
                    uvm_range: None,
                });
                if keep_userd_orphan {
                    self.objects[slot] = Some(Object {
                        client: 0,
                        handle: 0,
                        ..removed
                    });
                    if slot < self.inline_quarantine.len() {
                        self.inline_quarantine[slot] = InlineQuarantinePin {
                            userd_orphan: true,
                            ..InlineQuarantinePin::EMPTY
                        };
                    }
                } else {
                    let _ = self.objects.clear_slot(slot);
                    if slot < self.inline_quarantine.len() {
                        self.inline_quarantine[slot] = InlineQuarantinePin::EMPTY;
                    }
                }
            } else {
                self.objects[slot] = Some(Object {
                    client: 0,
                    handle: 0,
                    ..removed
                });
                if keep_userd_orphan && slot < self.inline_quarantine.len() {
                    self.inline_quarantine[slot].userd_orphan = true;
                }
            }
            return Some(removed);
        }
        if keep_userd_orphan {
            self.objects[slot] = Some(Object {
                client: 0,
                handle: 0,
                ..removed
            });
            if slot < self.inline_quarantine.len() {
                self.inline_quarantine[slot] = InlineQuarantinePin {
                    userd_orphan: true,
                    ..InlineQuarantinePin::EMPTY
                };
            }
            return Some(removed);
        }
        let _ = self.objects.clear_slot(slot);
        self.video_cache_on_remove(removed.gpu, removed.backing);
        if let Backing::Virtual {
            space,
            range: Some(ext),
            ..
        } = removed.backing
        {
            self.virt_cache_on_remove(removed.client, space, ext);
        }
        Some(removed)
    }
    /// Returns `true` if any remaining live memory handle, FD export slot, or DMA quarantine pin
    /// still references the same OS system-page token, pinned user range or GPU VRAM region,
    /// preventing UAF when an original handle is freed before its alias, export, or unconfirmed
    /// GPU translation is retired.
    pub fn has_backing_ref(&self, gpu: u32, backing: Backing) -> bool {
        self.objects
            .iter()
            .flatten()
            .any(|obj| backing_shares_resource(obj.gpu, obj.backing, gpu, backing))
            || self
                .export_pins
                .iter()
                .flatten()
                .any(|&(g, b)| backing_shares_resource(g, b, gpu, backing))
            || self.dma_quarantine_pins.iter().flatten().any(|slot| {
                matches!(
                    *slot,
                    QuarantinePinSlot::Pinned { obj, .. }
                        if backing_shares_resource(obj.gpu, obj.backing, gpu, backing)
                )
            })
            || self.dma_mappings.iter().flatten().any(|m| {
                m.backing.is_some_and(|b| {
                    backing_shares_resource(b.gpu, b.backing.into_backing(), gpu, backing)
                })
            })
    }
    /// Returns `Some((other.client, other.handle))` for another live (non-orphan) memory handle
    /// besides `(client, handle)` holding a `FLAG_SPARSE` `Backing::Virtual` reservation on `gpu`
    /// with exact range `ext` whose `(other.client, other.handle, other_space, other.duped)`
    /// satisfies `same_space`.
    pub fn has_other_sparse_virtual(
        &self,
        client: u32,
        handle: u32,
        gpu: u32,
        ext: Extent,
        mut same_space: impl FnMut(u32, u32, u32, bool) -> bool,
    ) -> Option<(u32, u32)> {
        self.objects.iter().flatten().find_map(|obj| {
            (obj.handle != 0
                && (obj.client != client || obj.handle != handle)
                && obj.gpu == gpu
                && matches!(
                    obj.backing,
                    Backing::Virtual {
                        space,
                        range: Some(other_ext),
                        sparse: true,
                        ..
                    } if other_ext == ext && same_space(obj.client, obj.handle, space, obj.duped)
                ))
            .then_some((obj.client, obj.handle))
        })
    }
    /// Forgets the ranges of the address space `space` that no object holds (a space
    /// that is being destroyed).
    pub fn drop_orphans(&mut self, client: u32, space: u32) {
        let mut dropped = false;
        for i in 0..self.objects.len() {
            if let Some(object) = self.objects[i] {
                if object.client == client
                    && object.handle == 0
                    && matches!(object.backing, Backing::Virtual { space: owner, .. } if owner == space)
                {
                    let _ = self.objects.clear_slot(i);
                    self.obj_index.remove(object.client, object.handle, i);
                    dropped = true;
                }
            }
        }
        if dropped {
            for slot in &mut self.virt_caches {
                if slot.valid && slot.client == client && slot.space == space {
                    slot.valid = false;
                }
            }
        }
    }
    /// Forgets the video memory range at `offset` that no object holds any more (the
    /// frames a channel kept for its USERD after their object was freed).
    pub fn drop_video_orphan(&mut self, gpu: u32, offset: u64) {
        let mut released = None;
        for i in 0..self.objects.len() {
            if self.inline_quarantine.get(i).is_some_and(|pin| pin.active) {
                continue;
            }
            if let Some(object) = self.objects[i] {
                if object.gpu == gpu && object.handle == 0 {
                    if let Backing::Video {
                        offset: base,
                        scatter_id,
                        ..
                    } = object.backing
                    {
                        if base == offset {
                            let _ = self.objects.clear_slot(i);
                            self.obj_index.remove(object.client, object.handle, i);
                            self.video_cache_on_remove(object.gpu, object.backing);
                            if scatter_id != 0 {
                                released = Some(object.backing);
                            }
                        }
                    }
                }
            }
        }
        // A dma-buf export may still pin the chain; its unpin releases it then.
        if let Some(backing) = released {
            if !self.has_backing_ref(gpu, backing) {
                self.release_video_scatter(backing);
            }
        }
    }
    /// Returns whether an orphaned (`handle == 0`) system-memory allocation for `pages` is
    /// still retained in the table.
    pub fn has_system_orphan(&self, pages: OsToken) -> bool {
        if pages == 0 {
            return false;
        }
        self.objects.iter().enumerate().any(|(slot, entry)| {
            self.inline_quarantine
                .get(slot)
                .is_none_or(|pin| pin.userd_orphan || !pin.active)
                && entry.is_some_and(|object| {
                    object.handle == 0
                        && matches!(object.backing, Backing::System { pages: p, .. } if p == pages)
                })
        })
    }
    /// Removes and returns the orphaned (`handle == 0`) system-memory allocation for `pages`
    /// so the caller can release its OS pages once the last channel exits. When the same slot
    /// also carries an active inline quarantine pin under OOM, clears only `userd_orphan` and
    /// returns `None` so GPU quiescence releases the backing later.
    pub fn take_system_orphan(&mut self, pages: OsToken) -> Option<Object> {
        if pages == 0 {
            return None;
        }
        let slot = self.objects.iter().enumerate().position(|(slot, entry)| {
            self.inline_quarantine
                .get(slot)
                .is_none_or(|pin| pin.userd_orphan || !pin.active)
                && entry.is_some_and(|object| {
                    object.handle == 0
                        && matches!(object.backing, Backing::System { pages: p, .. } if p == pages)
                })
        })?;
        if slot < self.inline_quarantine.len() {
            self.inline_quarantine[slot].userd_orphan = false;
            if self.inline_quarantine[slot].active {
                return None;
            }
        }
        let obj = self.objects.clear_slot(slot)?;
        self.obj_index.remove(obj.client, obj.handle, slot);
        Some(obj)
    }
    /// Total distinct bytes of video memory currently allocated on `gpu` using the cached
    /// sorted merged occupied extents (duped or IPC-aliased handles are counted once).
    pub fn video_allocated_bytes(&mut self, gpu: u32) -> Result<u64, NvStatus> {
        self.ensure_video_cache(gpu)?;
        let mut total = 0u64;
        for &ext in &self.video_cache.as_slice()[..self.video_cache_len] {
            total = total.saturating_add(ext.last.saturating_sub(ext.base).saturating_add(1));
        }
        Ok(total)
    }
    /// Returns `(allocated_bytes, largest_free_bytes)` within `region` on `gpu` using the
    /// cached sorted merged occupied extents (duped or IPC-aliased handles, scatter segments,
    /// and export pins are counted once).
    pub fn video_heap_stats(&mut self, gpu: u32, region: Extent) -> Result<(u64, u64), NvStatus> {
        self.video_heap_stats_with_base(gpu, region)
            .map(|(used, largest_free, _)| (used, largest_free))
    }
    /// Returns `(allocated_bytes, largest_free_bytes, largest_free_base)` within `region`
    /// on `gpu` using the cached sorted merged occupied extents. When the heap is empty,
    /// `largest_free_base == region.base`.
    pub fn video_heap_stats_with_base(
        &mut self,
        gpu: u32,
        region: Extent,
    ) -> Result<(u64, u64, u64), NvStatus> {
        if region.base > region.last {
            return Ok((0, 0, region.base));
        }
        self.ensure_video_cache(gpu)?;
        let mut cursor = region.base;
        let mut used = 0u64;
        let mut largest_free = 0u64;
        let mut largest_free_base = region.base;
        let mut exhausted = false;
        for &ext in &self.video_cache.as_slice()[..self.video_cache_len] {
            if ext.last < cursor {
                continue;
            }
            if ext.base > region.last {
                break;
            }
            if ext.base > cursor {
                let gap = ext.base - cursor;
                if gap > largest_free {
                    largest_free = gap;
                    largest_free_base = cursor;
                }
                cursor = ext.base;
            }
            let end = ext.last.min(region.last);
            used = used.saturating_add(end.saturating_sub(cursor).saturating_add(1));
            if end == region.last {
                exhausted = true;
                break;
            }
            cursor = end + 1;
        }
        if !exhausted && cursor <= region.last {
            let gap = region.last.saturating_sub(cursor).saturating_add(1);
            if gap > largest_free {
                largest_free = gap;
                largest_free_base = cursor;
            }
        }
        Ok((used, largest_free, largest_free_base))
    }
    /// Calls `each(client, bytes, share)` for every video memory object on `gpu`: what
    /// `_gpuCollectMemInfo` adds up for `NV2080_CTRL_CMD_GPU_GET_PID_INFO`. `bytes` is the
    /// object's length (`Memory::Length`). An object is shared when another object holds the
    /// same memory (`pMemDesc->DupCount != 1`); found in O(N log N) using `self.scratch`.
    pub fn video_usage(
        &mut self,
        gpu: u32,
        mut each: impl FnMut(u32, u64, VideoShare),
    ) -> Result<(), NvStatus> {
        self.scratch.clear();
        for (slot, entry) in self.objects.iter().enumerate() {
            let Some(object) = entry else {
                continue;
            };
            if self.is_inline_quarantined_orphan(slot, *object) {
                continue;
            }
            if let Backing::Video { offset, bytes, .. } = object.backing {
                if object.gpu == gpu && bytes != 0 {
                    let ext = Extent {
                        base: offset,
                        last: offset.saturating_add(bytes - 1),
                    };
                    if !self.scratch.try_push(ext) {
                        return Err(status::INSUFFICIENT_RESOURCES);
                    }
                }
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        let sorted = self.scratch.as_slice();
        for (slot, entry) in self.objects.iter().enumerate() {
            let Some(object) = entry else {
                continue;
            };
            if self.is_inline_quarantined_orphan(slot, *object) {
                continue;
            }
            let Backing::Video { offset, bytes, .. } = object.backing else {
                continue;
            };
            if object.gpu != gpu || bytes == 0 {
                continue;
            }
            let last = offset.saturating_add(bytes - 1);
            let first = sorted.partition_point(|e| e.base < offset);
            let holders = sorted[first..]
                .iter()
                .take_while(|e| e.base == offset)
                .filter(|e| e.last == last)
                .take(2)
                .count();
            let share = if holders <= 1 {
                VideoShare::Private
            } else if object.duped {
                VideoShare::Duped
            } else {
                VideoShare::Owned
            };
            each(object.client, object.size, share);
        }
        Ok(())
    }
    /// The `index`-th physical range the allocator of `gpu` has handed out (expanding
    /// non-contiguous scatter allocations into their constituent physical extents).
    pub fn video_extent(&self, gpu: u32, mut index: usize) -> Option<Extent> {
        for object in self.objects.iter().flatten() {
            if object.gpu != gpu {
                continue;
            }
            let Backing::Video {
                offset,
                bytes,
                scatter_id,
                ..
            } = object.backing
            else {
                continue;
            };
            if bytes == 0 {
                continue;
            }
            if scatter_id == 0 {
                if index == 0 {
                    return Some(Extent {
                        base: offset,
                        last: offset + (bytes - 1),
                    });
                }
                index -= 1;
            } else {
                let mut id = scatter_id;
                let mut guard = self.scatter_segments.len();
                while id != 0 && guard > 0 {
                    guard -= 1;
                    let seg = self
                        .scatter_segments
                        .as_slice()
                        .get((id - 1) as usize)
                        .and_then(|s| s.as_ref())?;
                    if index == 0 {
                        return Some(seg.extent);
                    }
                    index -= 1;
                    id = seg.next;
                }
            }
        }
        None
    }
    /// The `index`-th reservation in the address space `space` of `client`.
    pub fn virtual_extent(&self, client: u32, space: u32, index: usize) -> Option<Extent> {
        self.objects
            .iter()
            .flatten()
            .filter_map(|object| match object.backing {
                Backing::Virtual {
                    space: owner,
                    range,
                    ..
                } if object.client == client && owner == space => range,
                _ => None,
            })
            .nth(index)
    }
    /// A virtual memory object that lives in the address space `space`: the one with the
    /// highest handle (the original destroys them in that order when the space goes;
    /// observed with generated handles).
    pub fn in_space(&self, client: u32, space: u32) -> Option<u32> {
        self.objects
            .iter()
            .flatten()
            .filter(|object| {
                object.client == client
                    && object.handle != 0
                    && matches!(object.backing, Backing::Virtual { space: owner, .. } if owner == space)
            })
            .map(|object| object.handle)
            .max()
    }
    pub fn add_mapping(&mut self, mapping: Mapping) -> Result<(), NvStatus> {
        self.mappings
            .insert(mapping)
            .ok_or(status::INSUFFICIENT_RESOURCES)?;
        Ok(())
    }
    pub fn mapping_room(&self) -> bool {
        self.mappings.has_room()
    }
    /// Removes the first mapping of the object at this address.
    pub fn take_mapping(&mut self, client: u32, memory: u32, address: u64) -> Option<Mapping> {
        self.mappings
            .iter_mut()
            .find(|slot| {
                slot.is_some_and(|mapping| {
                    mapping.client == client
                        && mapping.memory == memory
                        && mapping.address == address
                })
            })
            .and_then(Option::take)
    }
    pub fn mapping_mut(&mut self, client: u32, memory: u32, address: u64) -> Option<&mut Mapping> {
        self.mappings.iter_mut().flatten().find(|mapping| {
            mapping.client == client && mapping.memory == memory && mapping.address == address
        })
    }
    /// Removes the mappings of an object that is going away, handing each to `ended`.
    pub fn drop_mappings(&mut self, client: u32, memory: u32, mut ended: impl FnMut(&Mapping)) {
        for slot in self.mappings.iter_mut() {
            if let Some(mapping) = slot {
                if mapping.client == client && mapping.memory == memory {
                    ended(mapping);
                    *slot = None;
                }
            }
        }
    }
}

/// Releases what an object holds, in the order the original calls the operating system.
pub fn release(object: &Object, os: &mut dyn OsMemory) {
    match object.backing {
        Backing::Video { .. }
        | Backing::Virtual { .. }
        | Backing::QuarantinedVirtual { .. }
        | Backing::Register { .. } => {}
        Backing::System {
            pages,
            contiguous,
            cache,
            gpu_cacheable,
            kernel_mapped,
            shared,
        } => {
            if kernel_mapped {
                os.kernel_unmap(object.gpu, pages);
            }
            if gpu_cacheable {
                os.flush_gpu_cache(object.gpu);
            }
            if shared {
                os.release_shared_pages(pages);
            } else {
                os.free_pages(object.gpu, pages, object.size / PAGE_4K, contiguous, cache);
            }
        }
        Backing::UserPages {
            lock,
            pages,
            writable,
        } => {
            os.unregister_user_pages(object.gpu, pages, object.size / PAGE_4K);
            os.unlock_user_pages(lock, object.size / PAGE_4K, writable);
        }
    }
}

/// What `NV_ESC_RM_MAP_MEMORY` checks of its flags (NVOS33) for a caller below kernel
/// privilege, and the flags it returns before the mapping kind is added. The dispatcher
/// has already forced the caching type to the default (6). Rules were observed one flag
/// bit at a time; combinations of refused bits are not established.
pub fn map_flags(flags: u32) -> Result<u32, NvStatus> {
    let flags = flags & 0xfc7f_ffff | 0x300_0000;
    // PERSISTENT (4), the kernel memory space (14) and OS_DESCRIPTOR (22) are not for
    // user callers; access 3 does not exist.
    if flags & 3 == 3 || flags & (0x10 | 0x4000 | 0x40_0000) != 0 {
        return Err(status::INVALID_FLAGS);
    }
    // SKIP_SIZE_CHECK (8).
    if flags & 0x100 != 0 {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    Ok(flags)
}

/// Flag check for kernel-privileged `NV_ESC_RM_MAP_MEMORY` callers (`nvidia-modeset.ko` /
/// `nvidia-drm.ko`): allows `MEM_SPACE_USER` (`0x4000`, physical BAR1 address for
/// `NVKMS_KAPI_MAPPING_TYPE_USER`) and `SKIP_SIZE_CHECK` (`0x100`).
pub fn map_flags_kernel(flags: u32) -> Result<u32, NvStatus> {
    let flags = flags & 0xfc7f_ffff | 0x300_0000;
    if flags & 3 == 3 || flags & (0x10 | 0x40_0000) != 0 {
        return Err(status::INVALID_FLAGS);
    }
    Ok(flags)
}

/// The flags of a request the dispatcher has normalized, as a failing request returns them.
pub fn map_flags_sent(flags: u32) -> u32 {
    flags & 0xfc7f_ffff | 0x300_0000
}

/// Offset and length of a mapping against the object: an offset at or past the end is
/// INVALID_BASE, an empty range or one past the end INVALID_LIMIT.
pub fn map_range(size: u64, offset: u64, length: u64) -> Result<(), NvStatus> {
    if offset >= size {
        return Err(status::INVALID_BASE);
    }
    if length == 0 || length > size - offset {
        return Err(status::INVALID_LIMIT);
    }
    Ok(())
}

/// `NV_PROTECT_*` of the user mapping from the access field of the flags.
pub fn map_protection(flags: u32) -> u32 {
    match flags & 3 {
        1 => 1,
        2 => 2,
        _ => 3,
    }
}

/// Returns the effective page size selected for a virtual memory allocation request
/// (`gvaspaceApplyDefaultAlignment`), preserving explicit 4K/64K/2M requests and
/// default-page selections whose reply clears `NVOS32_ATTR_PAGE_SIZE`.
pub fn virtual_selected_page_size(block: &[u8], turing_plus: bool) -> u64 {
    if block.len() < PARAMS {
        return PAGE_64K;
    }
    let mut params = Params::read(block);
    let request_page = params.page_attr();
    match request_page {
        1 => PAGE_4K,
        2 => PAGE_64K,
        3 => PAGE_2M,
        _ => match resources_for_arch(&mut params, Space::Virtual, turing_plus, false) {
            Ok((PAGE_2M, _)) => PAGE_2M,
            _ => PAGE_64K,
        },
    }
}

/// Returns whether `kind` is a Turing+ compressible PTE kind (`0x08..=0x0e`).
pub const fn is_turing_compressible_kind(kind: u8) -> bool {
    matches!(kind, 0x08..=0x0e)
}

/// Returns the Turing+ uncompressed equivalent for a compressible PTE kind
/// (`memmgrGetUncompressedKind_TU102`).
pub const fn turing_uncompressed_kind(kind: u8) -> u8 {
    match kind {
        0x08 | 0x09 => 0x06,
        0x0a => 0x02,
        0x0b => 0x01,
        0x0c => 0x03,
        0x0d => 0x04,
        0x0e => 0x05,
        other => other,
    }
}

/// Resolves the effective PTE kind for `NVOS46` (`MAP_MEMORY_DMA` / `NV00FE` `MAP`)
/// matching `virtmemMapTo_IMPL` (`virtual_mem.c:1218-1302`), normalizing legacy Volta
/// kinds (`0xfe` -> `0x06`, `0xca` -> `0x0f`) on Turing+ to match `ga10x_kind` and
/// downgrading compressible kinds when the physical backing is uncompressed or sysmem.
pub fn resolve_mapping_pte_kind(
    turing_plus: bool,
    dma_flags: u32,
    kind_override: u32,
    is_sysmem: bool,
    backing_kind: u8,
    virt_kind: u8,
) -> Result<u8, NvStatus> {
    let page_kind_override = (dma_flags & 0x8_0000) != 0;
    let page_kind_virtual = (dma_flags & 0x08) != 0;
    if page_kind_override && page_kind_virtual {
        return Err(status::INVALID_ARGUMENT);
    }
    let raw_kind = if page_kind_override {
        if turing_plus {
            match kind_override {
                0x00..=0x06 | 0x08..=0x0f => kind_override as u8,
                // Translate legacy Volta explicit overrides identically to `ga10x_kind`.
                0xfe => 0x06,
                0xca => 0x0f,
                _ => return Err(status::INVALID_ARGUMENT),
            }
        } else {
            u8::try_from(kind_override).map_err(|_| status::INVALID_ARGUMENT)?
        }
    } else if page_kind_virtual {
        if turing_plus {
            match virt_kind {
                0 | 0xfe => 0x06,
                0xca => 0x0f,
                k => k,
            }
        } else {
            virt_kind
        }
    } else if turing_plus {
        if is_sysmem {
            0x06
        } else {
            match backing_kind {
                0 | 0xfe => 0x06,
                0xca => 0x0f,
                k => k,
            }
        }
    } else if is_sysmem {
        0x00
    } else {
        backing_kind
    };
    let pte_kind = if turing_plus {
        // `virtual_mem.c:1264-1299`: downgrade compressible kinds to uncompressed when the
        // target is sysmem (no sysmem compression) or when the physical backing itself was
        // allocated uncompressed (`!memmgrIsKindCompressible(backing_kind)`). Otherwise keep
        // the compressible PTE kind so Turing+ 1:1 CBC compression stays active.
        if is_turing_compressible_kind(raw_kind)
            && (is_sysmem || !is_turing_compressible_kind(backing_kind))
        {
            turing_uncompressed_kind(raw_kind)
        } else {
            raw_kind
        }
    } else {
        raw_kind
    };
    Ok(pte_kind)
}

/// Resolves `(pte_kind, read_only, volatile)` for `NVOS46` (`MAP_MEMORY_DMA` / `NV00FE` `MAP`)
/// matching `virtmemMapTo_IMPL` (`virtual_mem.c:1218-1302`) and `dmaUpdateVASpace`
/// (`virt_mem_allocator_gm107.c:1323-1342`).
pub fn resolve_mapping_pte_attrs(
    turing_plus: bool,
    dma_flags: u32,
    kind_override: u32,
    is_sysmem: bool,
    default_gpu_cacheable: bool,
    backing_kind: u8,
    virt_kind: u8,
) -> Result<(u8, bool, bool), NvStatus> {
    let pte_kind = resolve_mapping_pte_kind(
        turing_plus,
        dma_flags,
        kind_override,
        is_sysmem,
        backing_kind,
        virt_kind,
    )?;
    let read_only = match dma_flags & 0x3 {
        // `dmaUpdateVASpace_GF100`: `NVOS46_FLAGS_ACCESS_WRITE_ONLY` (2) sets the
        // read-disable bit only when the MMU format defines it; MMU v2 has no
        // read-disable bit, so write-only succeeds without setting `read_only`.
        0 | 2 => false, // NVOS46_FLAGS_ACCESS_READ_WRITE / WRITE_ONLY
        1 => true,      // NVOS46_FLAGS_ACCESS_READ_ONLY
        _ => return Err(status::INVALID_ARGUMENT),
    };
    let volatile = match (dma_flags >> 17) & 3 {
        0 => !default_gpu_cacheable,
        1 => false,
        2 => true,
        _ => return Err(status::INVALID_ARGUMENT),
    };
    Ok((pte_kind, read_only, volatile))
}

/// The mapping kind field (16:15) of a system memory mapping: REFLECTED alone is refused;
/// the result is DIRECT.
pub fn map_direct(flags: u32) -> Result<u32, NvStatus> {
    if flags >> 15 & 3 == 2 {
        return Err(status::NOT_SUPPORTED);
    }
    Ok(flags & !(3 << 15) | 1 << 15)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;

    fn none(_: usize) -> Option<Extent> {
        None
    }

    #[test]
    fn user_pages_backing_refs_share_the_lock_token() {
        let shared = Backing::UserPages {
            lock: 0x1234,
            pages: 0x5678,
            writable: true,
        };
        let object = |handle| Object {
            client: 1,
            handle,
            gpu: 2,
            size: PAGE_4K,
            backing: shared,
            p2p: 0,
            duped: false,
        };
        let mut table: Table = Table::new();
        table.insert(object(10)).unwrap();
        table.insert(object(11)).unwrap();

        let removed = table.remove(1, 10).unwrap();
        assert!(table.has_backing_ref(removed.gpu, removed.backing));
        assert!(!table.has_backing_ref(
            removed.gpu,
            Backing::UserPages {
                lock: 0x9abc,
                pages: 0x5678,
                writable: true,
            }
        ));
        assert!(!table.has_backing_ref(
            removed.gpu,
            Backing::System {
                pages: 0x1234,
                contiguous: false,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: false,
                shared: false,
            }
        ));
    }

    #[test]
    fn video_allocated_bytes_counts_aliased_ranges_once() {
        let backing_a = Backing::Video {
            offset: 0x1000_0000,
            bytes: 0x0400_0000,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };
        let backing_b = Backing::Video {
            offset: 0x2000_0000,
            bytes: 0x0100_0000,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };
        let mut table: Table = Table::new();
        table
            .insert(Object {
                client: 1,
                handle: 10,
                gpu: 7,
                size: 0x0400_0000,
                backing: backing_a,
                p2p: 0,
                duped: false,
            })
            .unwrap();
        // Duped/IPC alias pointing at the same physical range on the same GPU.
        table
            .insert(Object {
                client: 2,
                handle: 20,
                gpu: 7,
                size: 0x0400_0000,
                backing: backing_a,
                p2p: 0,
                duped: true,
            })
            .unwrap();
        // Distinct range on the same GPU, plus a range on another GPU.
        table
            .insert(Object {
                client: 1,
                handle: 11,
                gpu: 7,
                size: 0x0100_0000,
                backing: backing_b,
                p2p: 0,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 3,
                handle: 30,
                gpu: 8,
                size: 0x0400_0000,
                backing: backing_a,
                p2p: 0,
                duped: false,
            })
            .unwrap();

        assert_eq!(table.video_allocated_bytes(7), Ok(0x0500_0000));
        assert_eq!(table.video_allocated_bytes(8), Ok(0x0400_0000));

        // Out-of-order range below existing bases and an overlapping sub-range alias.
        table
            .insert(Object {
                client: 1,
                handle: 12,
                gpu: 7,
                size: 0x0080_0000,
                backing: Backing::Video {
                    offset: 0x0800_0000,
                    bytes: 0x0080_0000,
                    page: PAGE_4K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 2,
                handle: 21,
                gpu: 7,
                size: 0x0100_0000,
                backing: Backing::Video {
                    offset: 0x1100_0000,
                    bytes: 0x0100_0000,
                    page: PAGE_4K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: true,
            })
            .unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x0580_0000));

        // Freeing the original while the alias remains still counts backing_a once.
        table.remove(1, 10).unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x0580_0000));

        // Freeing the alias drops backing_a; sub-range alias (0x0100_0000) + backing_b + 0x0080_0000 remain.
        table.remove(2, 20).unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x0280_0000));

        table.remove(2, 21).unwrap();
        table.remove(1, 12).unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x0100_0000));

        table.remove(1, 11).unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0));
    }

    #[test]
    fn video_heap_stats_reports_largest_contiguous_gap() {
        // 768 MiB heap: [0x1000_0000, 0x3fff_ffff]
        let region = Extent {
            base: 0x1000_0000,
            last: 0x3fff_ffff,
        };
        let mut table: Table = Table::new();
        assert_eq!(table.video_heap_stats(7, region), Ok((0, 0x3000_0000)));

        // Allocate the middle 256 MiB (+ an alias) -> 512 MiB free total, but largest gap is 256 MiB.
        let mid = Backing::Video {
            offset: 0x2000_0000,
            bytes: 0x1000_0000,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 7,
                size: 0x1000_0000,
                backing: mid,
                p2p: 0,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 2,
                handle: 2,
                gpu: 7,
                size: 0x1000_0000,
                backing: mid,
                p2p: 0,
                duped: true,
            })
            .unwrap();
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x1000_0000, 0x1000_0000))
        );

        // Allocate 64 MiB at the start -> gaps are 192 MiB and 256 MiB; largest stays 256 MiB.
        table
            .insert(Object {
                client: 1,
                handle: 3,
                gpu: 7,
                size: 0x0400_0000,
                backing: Backing::Video {
                    offset: 0x1000_0000,
                    bytes: 0x0400_0000,
                    page: PAGE_4K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x1400_0000, 0x1000_0000))
        );

        // Fill the trailing 256 MiB -> only the 192 MiB gap remains.
        table
            .insert(Object {
                client: 1,
                handle: 4,
                gpu: 7,
                size: 0x1000_0000,
                backing: Backing::Video {
                    offset: 0x3000_0000,
                    bytes: 0x1000_0000,
                    page: PAGE_4K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x2400_0000, 0x0c00_0000))
        );
    }

    #[test]
    fn workload_video_request() {
        // The first video memory request of the captured CUDA run.
        let mut block = [0u8; PARAMS];
        put(&mut block, 0, 0xc1d0_0001);
        put(&mut block, 8, 0x1_c101);
        put(&mut block, 24, 0x1800_0000);
        put_quad(&mut block, 64, 0x28_0000);
        put_quad(&mut block, 72, 0x20_0000);
        let region = VideoRegion {
            base: 0,
            last: 0x7_eef5_ffff,
        };
        let held = |index: usize| {
            (index == 0).then_some(Extent {
                base: 0,
                last: 0x3f_ffff,
            })
        };
        let granted = video(&mut block, &region, &held).unwrap();
        assert_eq!(
            (granted.offset, granted.size, granted.page),
            (0x40_0000, 0x40_0000, PAGE_2M)
        );
        let reply = Params::read(&block);
        assert_eq!((reply.attr, reply.attr2), (0x1180_0000, 0x10_0005));
        assert_eq!(
            (reply.size, reply.alignment, reply.offset, reply.limit),
            (0x40_0000, 0x20_0000, 0x40_0000, 0x3f_ffff)
        );
    }

    #[test]
    fn fixed_video_offset_below_alignment_larger_than_size_does_not_trap() {
        // A fixed 4 KiB request with a 2 MiB alignment hint at an offset 128 KiB into a
        // 2 MiB block: the part of the offset below the alignment (128 KiB) is larger than
        // the page-rounded size (64 KiB). The original's NvU64 arithmetic wraps; it must
        // not be an overflow trap (a kernel oops in the module build).
        let mut block = [0u8; PARAMS];
        put(&mut block, 0, 0xc1d0_0001);
        put(&mut block, 8, FLAG_FIXED | FLAG_ALIGNMENT_HINT);
        put_quad(&mut block, 64, 0x1000);
        put_quad(&mut block, 72, 0x20_0000);
        put_quad(&mut block, 80, 0x42_0000);
        let region = VideoRegion {
            base: 0,
            last: 0x7_eef5_ffff,
        };
        let granted = video(&mut block, &region, &none).unwrap();
        assert_eq!(granted.offset, 0x40_0000);
        let reply = Params::read(&block);
        assert_eq!(reply.alignment, 0x20_0000);
        assert_eq!(reply.size, 0x1_0000u64.wrapping_sub(0x2_0000));
        assert_eq!(reply.limit, reply.size.wrapping_sub(1));
    }

    #[test]
    fn first_fit_skips_holes_that_are_too_small() {
        let used = [
            Extent {
                base: 0x20_0000,
                last: 0x20_ffff,
            },
            Extent {
                base: 0,
                last: 0xffff,
            },
        ];
        let list = |index: usize| used.get(index).copied();
        assert_eq!(
            first_fit(0, 0xff_ffff, 0x1_0000, 0x1_0000, &list),
            Some(0x1_0000)
        );
        assert_eq!(
            first_fit(0, 0xff_ffff, 0x20_0000, 0x20_0000, &list),
            Some(0x40_0000)
        );
        assert_eq!(first_fit(0, 0xff_ffff, 0x100_0000, 0x1_0000, &list), None);
        assert_eq!(
            first_fit(0, 0xff_ffff, 0x100_0000, 0x1_0000, &none),
            Some(0)
        );
    }

    #[test]
    fn heap_grows_down_from_the_top() {
        let heap = Extent {
            base: 0x500_0000,
            last: (1 << 49) - 1,
        };
        let range = Extent {
            base: GIB4,
            last: (1 << 49) - 1,
        };
        assert_eq!(
            heap_fit(heap, range, 0x100_0000, 0x20_0000, true, &none),
            Some(0x1_ffff_ff00_0000)
        );
        assert_eq!(
            heap_fit(heap, range, 0x100_0000, 0x20_0000, false, &none),
            Some(GIB4)
        );
    }

    #[test]
    fn os_descriptor_flags() {
        assert!(os_descriptor(0x4000_1010, 0x7f00_0020_0000, 0x1f_ffff).is_ok());
        assert_eq!(
            os_descriptor(0x1010, 0x7f00_0020_0000, 0x1f_ffff),
            Err(status::INVALID_FLAGS)
        );
        assert_eq!(
            os_descriptor(0x4000_1010, 0x7f00_0020_0001, 0x1f_ffff),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(
            os_descriptor(0x4000_1010, 0x7f00_0020_0000, u64::MAX),
            Err(status::INVALID_LIMIT)
        );
    }

    #[test]
    fn video_allocated_bytes_and_heap_stats_dedup_aliases_and_find_largest_gap() {
        let region = Extent {
            base: 0x1000_0000,
            last: 0x3fff_ffff,
        };
        let mut table: Table = Table::new();
        assert_eq!(table.video_heap_stats(7, region), Ok((0, 0x3000_0000)));

        let mid = Backing::Video {
            offset: 0x2000_0000,
            bytes: 0x1000_0000,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 7,
                size: 0x1000_0000,
                backing: mid,
                p2p: 0,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 2,
                handle: 2,
                gpu: 7,
                size: 0x1000_0000,
                backing: mid,
                p2p: 0,
                duped: true,
            })
            .unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x1000_0000));
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x1000_0000, 0x1000_0000))
        );
        table
            .insert(Object {
                client: 1,
                handle: 3,
                gpu: 7,
                size: 0x0400_0000,
                backing: Backing::Video {
                    offset: 0x1000_0000,
                    bytes: 0x0400_0000,
                    page: PAGE_4K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x1400_0000));
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x1400_0000, 0x1000_0000))
        );
    }

    fn make_video_block(size: u64, physicality: u32, flags: u32, align: u64) -> [u8; PARAMS] {
        let mut block = [0u8; PARAMS];
        put(&mut block, 0, 0xc1d0_0001);
        put(&mut block, 8, flags);
        put(&mut block, 24, physicality << 27);
        put_quad(&mut block, 64, size);
        put_quad(&mut block, 72, align);
        block
    }

    #[test]
    fn allow_noncontiguous_fallback_spans_holes_and_cleans_up() {
        // 16 MiB VRAM region split by a 4 MiB blocker at [4 MiB, 8 MiB):
        // Hole 0: [0, 4 MiB) (4 MiB), Hole 1: [8 MiB, 16 MiB) (8 MiB).
        let region = VideoRegion {
            base: 0,
            last: 0x00ff_ffff,
        };
        let mut table: Table = Table::new();
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 7,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0040_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_2M,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();

        // Contiguous-only 10 MiB fails with NO_MEMORY.
        let mut contig_blk = make_video_block(0x00a0_0000, 2, 0, 0);
        assert_eq!(
            table.video_alloc(7, &mut contig_blk, &region),
            Err(status::NO_MEMORY)
        );
        assert_eq!(table.scatter_segment_count(), 0);

        // ALLOW_NONCONTIGUOUS with alignment > frame_page (4 MiB > 2 MiB) fails with INVALID_ARGUMENT.
        let mut bad_align = make_video_block(0x00a0_0000, 3, FLAG_ALIGNMENT_FORCE, 0x0040_0000);
        assert_eq!(
            table.video_alloc(7, &mut bad_align, &region),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(table.scatter_segment_count(), 0);

        // ALLOW_NONCONTIGUOUS 10 MiB succeeds across Hole 0 (4 MiB) + Hole 1 (6 MiB).
        let mut scatter_blk = make_video_block(0x00a0_0000, 3, 0, 0);
        let granted = table.video_alloc(7, &mut scatter_blk, &region).unwrap();
        assert_eq!(granted.offset, 0);
        assert_eq!(granted.size, 0x00a0_0000);
        assert_eq!(granted.page, PAGE_2M);
        assert_ne!(granted.scatter_id, 0);
        assert_eq!(table.scatter_segment_count(), 2);

        let reply = Params::read(&scatter_blk);
        assert_eq!(reply.physicality(), 1); // NONCONTIGUOUS
        assert_eq!(reply.offset, 0);
        assert_eq!(reply.limit, 0x00a0_0000 - 1);

        let scatter_obj = Object {
            client: 1,
            handle: 2,
            gpu: 7,
            size: granted.size,
            backing: Backing::Video {
                offset: granted.offset,
                bytes: granted.size,
                page: granted.page,
                pte_kind: granted.pte_kind,
                scatter_id: granted.scatter_id,
            },
            p2p: 0,
            duped: false,
        };
        table.insert(scatter_obj).unwrap();

        // Physical lookup across both segments:
        assert_eq!(table.video_phys_at(&scatter_obj, 0), Some((0, 0x0040_0000)));
        assert_eq!(
            table.video_phys_at(&scatter_obj, 0x0020_0000),
            Some((0x0020_0000, 0x0020_0000))
        );
        assert_eq!(
            table.video_phys_at(&scatter_obj, 0x0040_0000),
            Some((0x0080_0000, 0x0060_0000))
        );
        assert_eq!(
            table.video_phys_at(&scatter_obj, 0x0080_0000),
            Some((0x00c0_0000, 0x0020_0000))
        );
        assert_eq!(table.video_phys_at(&scatter_obj, 0x00a0_0000), None);

        // Single-pass visit_video_range across both segments (partial sub-range straddling boundary):
        let mut visited = [(0u64, 0u64, 0u64); 4];
        let mut count = 0usize;
        table
            .visit_video_range(&scatter_obj, 0x0020_0000, 0x0060_0000, |d, p, l| {
                visited[count] = (d, p, l);
                count += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(count, 2);
        assert_eq!(
            &visited[..count],
            &[
                (0, 0x0020_0000, 0x0020_0000),
                (0x0020_0000, 0x0080_0000, 0x0040_0000),
            ]
        );
        // collect_video_range_extents produces the exact physical Extent slice for scatter BAR1 mmap.
        let collected = table
            .collect_video_range_extents(&scatter_obj, 0x0020_0000, 0x0060_0000)
            .unwrap();
        assert_eq!(
            collected,
            &[
                Extent {
                    base: 0x0020_0000,
                    last: 0x003f_ffff,
                },
                Extent {
                    base: 0x0080_0000,
                    last: 0x00bf_ffff,
                },
            ]
        );

        // Heap stats & allocated bytes reflect all 14 MiB used, 2 MiB remaining at [14 MiB, 16 MiB).
        assert_eq!(table.video_allocated_bytes(7), Ok(0x00e0_0000));
        assert_eq!(
            table.video_heap_stats(
                7,
                Extent {
                    base: region.base,
                    last: region.last
                }
            ),
            Ok((0x00e0_0000, 0x0020_0000))
        );

        // Next 2 MiB allocation lands at 0x00e0_0000 without overlapping any scatter segment.
        let mut tail_blk = make_video_block(0x0020_0000, 3, 0, 0);
        let tail = table.video_alloc(7, &mut tail_blk, &region).unwrap();
        assert_eq!(tail.offset, 0x00e0_0000);
        assert_eq!(tail.scatter_id, 0);
        assert_eq!(Params::read(&tail_blk).physicality(), 2); // CONTIGUOUS

        // Duped alias keeps scatter alive until both original and alias are removed.
        let mut dup_obj = scatter_obj;
        dup_obj.client = 2;
        dup_obj.handle = 99;
        dup_obj.duped = true;
        table.insert(dup_obj).unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x00e0_0000));

        let removed_orig = table.remove(1, 2).unwrap();
        assert!(table.has_backing_ref(removed_orig.gpu, removed_orig.backing));
        assert_eq!(table.scatter_segment_count(), 2);

        let removed_dup = table.remove(2, 99).unwrap();
        assert!(!table.has_backing_ref(removed_dup.gpu, removed_dup.backing));
        table.release_video_scatter(removed_dup.backing);
        assert_eq!(table.scatter_segment_count(), 0);
        assert_eq!(table.video_allocated_bytes(7), Ok(0x0040_0000));
    }

    #[test]
    fn explicit_noncontiguous_and_reverse_and_post_alloc_failure_cleanup() {
        let region = VideoRegion {
            base: 0,
            last: 0x00bf_ffff, // 12 MiB
        };
        let mut table: Table = Table::new();
        // Blocker in the middle [4 MiB, 8 MiB).
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 3,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0040_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_2M,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();

        // Explicit NONCONTIGUOUS(1) that fits in a single hole: succeeds with scatter_id=0 and physicality=1.
        let mut single_nc = make_video_block(0x0020_0000, 1, 0, 0);
        let g1 = table.video_alloc(3, &mut single_nc, &region).unwrap();
        assert_eq!(g1.offset, 0);
        assert_eq!(g1.scatter_id, 0);
        assert_eq!(Params::read(&single_nc).physicality(), 1);
        assert_eq!(table.scatter_segment_count(), 0);

        // Reverse non-contiguous 6 MiB takes [8 MiB, 12 MiB) first, then [2 MiB, 4 MiB).
        let mut rev_blk = make_video_block(0x0060_0000, 3, FLAG_REVERSE, 0);
        let g2 = table.video_alloc(3, &mut rev_blk, &region).unwrap();
        assert_eq!(g2.offset, 0x0080_0000);
        assert_ne!(g2.scatter_id, 0);
        assert_eq!(table.scatter_segment_count(), 2);
        let rev_obj = Object {
            client: 1,
            handle: 2,
            gpu: 3,
            size: g2.size,
            backing: Backing::Video {
                offset: g2.offset,
                bytes: g2.size,
                page: g2.page,
                pte_kind: g2.pte_kind,
                scatter_id: g2.scatter_id,
            },
            p2p: 0,
            duped: false,
        };
        assert_eq!(
            table.video_phys_at(&rev_obj, 0),
            Some((0x0080_0000, 0x0040_0000))
        );
        assert_eq!(
            table.video_phys_at(&rev_obj, 0x0040_0000),
            Some((0x0020_0000, 0x0020_0000))
        );
        table.free_scatter_id(g2.scatter_id);
        assert_eq!(table.scatter_segment_count(), 0);

        // Post-placement failure (e.g. VIRTUAL_ONLY flag LAZY) must release scatter slots.
        let mut fail_blk = make_video_block(0x0060_0000, 3, FLAG_LAZY, 0);
        assert_eq!(
            table.video_alloc(3, &mut fail_blk, &region),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(table.scatter_segment_count(), 0);

        // Fixed NONCONTIGUOUS request with DEFAULT (64 KiB) pages: 64 KiB - 8 KiB does not underflow.
        let mut fixed_default = make_video_block(0x1000, 1, FLAG_FIXED | FLAG_ALIGNMENT_HINT, 0);
        put_quad(&mut fixed_default, 72, 0x1_0000);
        put_quad(&mut fixed_default, 80, 0x2000);
        let g_default = table
            .video_alloc(3, &mut fixed_default, &region)
            .expect("fixed default-page alignment adjustment must succeed");
        assert_eq!(g_default.scatter_id, 0);
        assert_eq!(table.scatter_segment_count(), 0);
        let reply_default = Params::read(&fixed_default);
        assert_eq!(reply_default.size, 0x1_0000u64 - 0x2000);
        assert_eq!(reply_default.limit, reply_default.size - 1);

        // Explicit 4 KiB page fixed NONCONTIGUOUS request where (offset % alignment) > size
        // (0x2000 > 0x1000): must wrap in NvU64 arithmetic (matching the original driver)
        // without trapping or leaking scatter slots.
        let mut fixed_underflow = make_video_block(0x1000, 1, FLAG_FIXED | FLAG_ALIGNMENT_HINT, 0);
        put(&mut fixed_underflow, 24, (1 << 27) | (1 << 23)); // NONCONTIGUOUS | PAGE_SIZE=4K
        put_quad(&mut fixed_underflow, 72, 0x1_0000);
        put_quad(&mut fixed_underflow, 80, 0x2000);
        let g_fixed = table
            .video_alloc(3, &mut fixed_underflow, &region)
            .expect("fixed 4K wrapping alignment adjustment must not trap");
        assert_eq!(g_fixed.page, PAGE_4K);
        assert_eq!(g_fixed.scatter_id, 0);
        assert_eq!(table.scatter_segment_count(), 0);
        let reply = Params::read(&fixed_underflow);
        assert_eq!(reply.size, 0x1000u64.wrapping_sub(0x2000));
        assert_eq!(reply.limit, reply.size.wrapping_sub(1));
    }

    #[test]
    fn scatter_chains_are_deduplicated_across_aliases_and_export_pins() {
        let region = VideoRegion {
            base: 0,
            last: 0x00ff_ffff, // 16 MiB
        };
        let mut table: Table = Table::new();
        // Blocker at [4 MiB, 8 MiB) splits VRAM into [0, 4 MiB) and [8 MiB, 16 MiB).
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 5,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0040_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_2M,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();

        // Allocate a 10 MiB scattered object across both holes (2 segments).
        let mut blk = make_video_block(0x00a0_0000, 3, 0, 0);
        let granted = table.video_alloc(5, &mut blk, &region).unwrap();
        assert_ne!(granted.scatter_id, 0);
        let backing = Backing::Video {
            offset: granted.offset,
            bytes: granted.size,
            page: granted.page,
            pte_kind: granted.pte_kind,
            scatter_id: granted.scatter_id,
        };
        let obj = Object {
            client: 1,
            handle: 2,
            gpu: 5,
            size: granted.size,
            backing,
            p2p: 0,
            duped: false,
        };
        table.insert(obj).unwrap();
        // Add a duped handle and two export pins referencing the exact same scatter_id.
        table
            .insert(Object {
                client: 2,
                handle: 3,
                duped: true,
                ..obj
            })
            .unwrap();
        assert!(table.pin_export(5, backing));
        assert!(table.pin_export(5, backing));

        // Each distinct scatter chain must only be walked once (1 contiguous blocker + 2 scatter segments = 3).
        table.collect_video_extents(5).unwrap();
        assert_eq!(table.scratch.as_slice().len(), 3);
        assert_eq!(table.video_allocated_bytes(5), Ok(0x00e0_0000));
        assert_eq!(
            table.video_heap_stats(
                5,
                Extent {
                    base: region.base,
                    last: region.last
                }
            ),
            Ok((0x00e0_0000, 0x0020_0000))
        );

        // Drop both live objects so the scatter chain is held ONLY by export pins.
        assert!(table.remove(1, 2).is_some());
        assert!(table.remove(2, 3).is_some());
        assert!(table.has_backing_ref(5, backing));
        table.collect_video_extents(5).unwrap();
        assert_eq!(table.scratch.as_slice().len(), 3);
        assert_eq!(table.video_allocated_bytes(5), Ok(0x00e0_0000));

        // Next 2 MiB allocation must still avoid the export-pinned scatter extents and land at 14 MiB.
        let mut tail_blk = make_video_block(0x0020_0000, 3, 0, 0);
        let tail = table.video_alloc(5, &mut tail_blk, &region).unwrap();
        assert_eq!(tail.offset, 0x00e0_0000);

        // Unpin both export pins and release the scatter chain.
        table.unpin_export(5, backing);
        assert!(table.has_backing_ref(5, backing));
        table.unpin_export(5, backing);
        assert!(!table.has_backing_ref(5, backing));
        table.release_video_scatter(backing);
        assert_eq!(table.scatter_segment_count(), 0);
        assert_eq!(table.video_allocated_bytes(5), Ok(0x0040_0000));
    }

    #[test]
    fn video_orphan_drop_keeps_an_export_pinned_scatter_chain() {
        let region = VideoRegion {
            base: 0,
            last: 0x00ff_ffff,
        };
        let mut table: Table = Table::new();
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 5,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0040_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_2M,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();
        let mut blk = make_video_block(0x00a0_0000, 3, 0, 0);
        let granted = table.video_alloc(5, &mut blk, &region).unwrap();
        assert_ne!(granted.scatter_id, 0);
        let backing = Backing::Video {
            offset: granted.offset,
            bytes: granted.size,
            page: granted.page,
            pte_kind: granted.pte_kind,
            scatter_id: granted.scatter_id,
        };
        table
            .insert(Object {
                client: 1,
                handle: 0,
                gpu: 5,
                size: granted.size,
                backing,
                p2p: 0,
                duped: false,
            })
            .unwrap();
        assert!(table.pin_export(5, backing));

        table.drop_video_orphan(5, granted.offset);
        assert!(table.has_backing_ref(5, backing));
        assert_eq!(table.scatter_segment_count(), 2);
        assert_eq!(table.video_allocated_bytes(5), Ok(0x00e0_0000));

        table.unpin_export(5, backing);
        assert!(!table.has_backing_ref(5, backing));
        table.release_video_scatter(backing);
        assert_eq!(table.scatter_segment_count(), 0);
        assert_eq!(table.video_allocated_bytes(5), Ok(0x0040_0000));
    }

    #[test]
    fn virtual_alloc_reserved_skips_gsp_split_vas_range() {
        let mut table: Table = Table::new();
        let heap = Heap {
            start: 0x0500_0000,
            limit: (1u64 << 49) - 1,
            externally_owned: false,
        };
        let reserved = Extent {
            base: 0x1_0000_0000,
            last: 0x1_1fff_ffff,
        };
        let mut block = [0u8; PARAMS];
        // Request 1 MiB inside [0x1_0000_0000, 0x1_4000_0000]: must be placed
        // past GSP-RM's split-VAS window [0x1_0000_0000, 0x1_1fff_ffff].
        put(&mut block, 0, 1); // owner
        put(&mut block, 8, FLAG_VIRTUAL | FLAG_USE_BEGIN_END);
        put_quad(&mut block, 48, 0x1_0000_0000); // range_lo
        put_quad(&mut block, 56, 0x1_4000_0000); // range_hi
        put_quad(&mut block, 64, 0x0010_0000); // size = 1 MiB
        put_quad(&mut block, 72, 0x0001_0000); // align = 64 KiB
        let ext = table
            .virtual_alloc_reserved(1, 0, &mut block, &heap, Some(reserved))
            .unwrap()
            .expect("allocation should succeed past reserved window");
        assert!(
            ext.base > reserved.last,
            "got base {:#x}, expected > {:#x}",
            ext.base,
            reserved.last
        );
    }

    #[test]
    fn reverse_video_alloc_merges_overlapping_extents_and_guards_zero_inputs() {
        assert_eq!(first_fit(0, 0xffff, 0, 0x1000, &none), None);
        assert_eq!(first_fit(0, 0xffff, 0x1000, 0, &none), None);
        assert_eq!(last_fit(0, 0xffff, 0, 0x1000, &none), None);
        assert_eq!(last_fit(0, 0xffff, 0x1000, 0, &none), None);
        assert_eq!(whole_aligned_bytes(u64::MAX - 0x10, u64::MAX, PAGE_64K), 0);

        let mut table: Table = Table::new();
        // Two overlapping extents where the second has a larger `base` but smaller `last`:
        // without merging, a FLAG_REVERSE scan would hand out space inside the first extent.
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 7,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0010_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_64K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 2,
                handle: 2,
                gpu: 7,
                size: 0x0010_0000,
                backing: Backing::Video {
                    offset: 0x0020_0000,
                    bytes: 0x0010_0000,
                    page: PAGE_64K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: true,
            })
            .unwrap();

        let mut block = [0u8; PARAMS];
        put(&mut block, 0, 0xc1d0_0001);
        put(&mut block, 8, FLAG_REVERSE);
        put(&mut block, 24, 0x1100_0000); // VIDMEM + 64K + contiguous
        put_quad(&mut block, 64, 0x0010_0000);
        let region = VideoRegion {
            base: 0,
            last: 0x004f_ffff,
        };
        let granted = table.video_alloc(7, &mut block, &region).unwrap();
        // Must land at 0, below the merged extent [0x10_0000, 0x4f_ffff]; without merging,
        // the descending walk would hand out 0x0040_0000 inside the first extent.
        assert_eq!(granted.offset, 0);
    }

    #[test]
    fn video_usage_tells_private_owned_and_duplicated_objects_apart() {
        let video = |offset: u64, bytes: u64| Backing::Video {
            offset,
            bytes,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };
        let object = |client: u32, handle: u32, gpu: u32, backing: Backing, duped: bool| Object {
            client,
            handle,
            gpu,
            size: match backing {
                Backing::Video { bytes, .. } => bytes,
                _ => 0x1000,
            },
            backing,
            p2p: 0,
            duped,
        };
        let mut table: Table = Table::new();
        let shared = video(0x2000_0000, 0x0100_0000);
        for o in [
            // client 1: one object of its own, and the owner of a shared one
            object(1, 1, 7, video(0x1000_0000, 0x0400_0000), false),
            object(1, 2, 7, shared, false),
            // client 2: a duplicate of it, and an object that starts at the same offset but is shorter
            object(2, 3, 7, shared, true),
            object(2, 4, 7, video(0x2000_0000, 0x0010_0000), false),
            // another GPU, and memory that is not video memory: not reported
            object(3, 5, 8, video(0x1000_0000, 0x0400_0000), false),
            object(
                1,
                6,
                7,
                Backing::Virtual {
                    space: 9,
                    range: None,
                    pte_kind: 0,
                    page_size: PAGE_4K,
                    sparse: false,
                    permanently_frozen: false,
                    root_pdb: None,
                    root_space_id: 0,
                },
                false,
            ),
        ] {
            table.insert(o).unwrap();
        }
        let mut seen = std::vec::Vec::new();
        table
            .video_usage(7, |client, bytes, share| seen.push((client, bytes, share)))
            .unwrap();
        seen.sort_by_key(|&(client, bytes, _)| (client, bytes));
        assert_eq!(
            seen,
            [
                (1, 0x0100_0000, VideoShare::Owned),
                (1, 0x0400_0000, VideoShare::Private),
                (2, 0x0010_0000, VideoShare::Private),
                (2, 0x0100_0000, VideoShare::Duped),
            ]
        );
        // the owner frees its handle: the duplicate is then the only holder
        table.remove(1, 2).unwrap();
        let mut seen = std::vec::Vec::new();
        table
            .video_usage(7, |client, bytes, share| seen.push((client, bytes, share)))
            .unwrap();
        assert!(seen.contains(&(2, 0x0100_0000, VideoShare::Private)));
    }

    #[test]
    fn nonfixed_virtual_memory_excludes_server_reserved_and_rejects_oversized_kind_override() {
        let heap = Heap {
            start: 0x1_0000_0000,
            limit: 0x1_3fff_ffff,
            externally_owned: false,
        };
        let srv = Extent {
            base: 0x1_0000_0000,
            last: 0x1_1fff_ffff,
        };
        let mut block = [0u8; PARAMS];
        put(&mut block, 0, 0xc1d0_0001);
        put(&mut block, 8, FLAG_VIRTUAL);
        put(&mut block, 24, 2 << 23);
        put_quad(&mut block, 64, 0x0010_0000);
        // Even with an empty `sorted_used`, nonfixed placement must skip `server_reserved`.
        let ext = virtual_memory_sorted_for_arch(&mut block, &heap, &[], Some(srv), true)
            .unwrap()
            .unwrap();
        assert!(ext.base > srv.last);

        // Fixed placement overlapping `server_reserved` must fail with INSUFFICIENT_RESOURCES.
        let mut fixed_block = [0u8; PARAMS];
        put(&mut fixed_block, 0, 0xc1d0_0001);
        put(&mut fixed_block, 8, FLAG_VIRTUAL | FLAG_FIXED);
        put(&mut fixed_block, 24, 2 << 23);
        put_quad(&mut fixed_block, 80, srv.base);
        put_quad(&mut fixed_block, 64, 0x0010_0000);
        assert_eq!(virtual_selected_page_size(&fixed_block, true), PAGE_64K);
        assert_eq!(
            virtual_memory_sorted_for_arch(&mut fixed_block, &heap, &[], Some(srv), true),
            Err(status::INSUFFICIENT_RESOURCES)
        );

        // Reverse contiguous search over nested overlapping extents ([4, 12) + [6, 8) MiB
        // in 16 MiB) must not allocate inside [10, 16) MiB.
        let region16 = VideoRegion {
            base: 0,
            last: 0x00ff_ffff,
        };
        let nested = [
            Extent {
                base: 0x0040_0000,
                last: 0x00bf_ffff,
            },
            Extent {
                base: 0x0060_0000,
                last: 0x007f_ffff,
            },
        ];
        let mut rev_req = make_video_block(0x0060_0000, 1, FLAG_REVERSE, 0);
        assert_eq!(
            video_sorted(&mut rev_req, &region16, &nested),
            Err(status::NOT_SUPPORTED)
        );

        // Non-Turing path must reject `kind_override > 0xff` instead of truncating.
        assert_eq!(
            resolve_mapping_pte_attrs(false, 0x8_0000, 0x106, false, true, 0, 0),
            Err(status::INVALID_ARGUMENT)
        );

        // Turing+ compression: compressible VRAM backing preserves compressible PTE kinds,
        // while uncompressed VRAM or sysmem backings downgrade to uncompressed kinds.
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0, 0, false, true, 0x08, 0),
            Ok((0x08, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0, 0, false, true, 0x0c, 0),
            Ok((0x0c, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x08, 0, false, true, 0x06, 0x08),
            Ok((0x06, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x8_0000, 0x0c, false, true, 0x06, 0),
            Ok((0x03, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x8_0000, 0x08, true, false, 0x08, 0),
            Ok((0x06, false, true))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x08, 0, false, true, 0x08, 0x0c),
            Ok((0x0c, false, false))
        );
        // Write-only (`flags & 3 == 2`) succeeds without setting read_only, matching 580.178.04
        // `dmaUpdateVASpace_GF100`, while invalid access (3) is rejected.
        assert_eq!(
            resolve_mapping_pte_attrs(true, 2, 0, false, true, 0x06, 0),
            Ok((0x06, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 3, 0, false, true, 0x06, 0),
            Err(status::INVALID_ARGUMENT)
        );
        // Legacy Volta explicit kind overrides (`0xfe` -> `0x06`, `0xca` -> `0x0f`) translate
        // consistently with `ga10x_kind`, while unknown Turing+ overrides remain rejected.
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x8_0000, 0xfe, false, true, 0x06, 0),
            Ok((0x06, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x8_0000, 0xca, false, true, 0x06, 0),
            Ok((0x0f, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x8_0000, 0xff, false, true, 0x06, 0),
            Err(status::INVALID_ARGUMENT)
        );

        // Turing+ Virtual allocation with COMPR_REQUIRED (1) downgrades the returned attr
        // field to COMPR_ANY (2) because compression is conditional on the mapped backing,
        // while keeping the compressible virtual PTE kind (0x08).
        let mut virt_req = make_video_block(PAGE_64K, 1, FLAG_VIRTUAL, 0);
        let mut virt_params = Params::read(&virt_req);
        virt_params.attr = (2 << 23) | (1 << 12); // PAGE_64K + COMPR_REQUIRED (1)
        let _ = resources_for_arch(&mut virt_params, Space::Virtual, true, false).unwrap();
        assert_eq!((virt_params.attr >> 12) & 3, 2);
        assert_eq!(virt_params.format, 0x08);
        virt_params.write(&mut virt_req);
    }

    #[test]
    fn explicit_noncontiguous_prefers_single_contiguous_span_before_scattering() {
        let region = VideoRegion {
            base: 0,
            last: 0x03ff_ffff, // 64 MiB
        };
        let mut table: Table = Table::new();
        // Blocker at [4 MiB, 8 MiB) leaves a small 4 MiB hole at [0, 4 MiB) and a
        // large 56 MiB contiguous free region at [8 MiB, 64 MiB).
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 3,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0040_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_2M,
                    pte_kind: 0x06,
                    scatter_id: 0,
                },
                p2p: 0,
                duped: false,
            })
            .unwrap();
        // A 20 MiB explicit NONCONTIGUOUS(1) request must prefer the contiguous 56 MiB span
        // at 8 MiB (scatter_id = 0) instead of splitting across [0, 4 MiB) + [8 MiB, 24 MiB).
        let mut req = make_video_block(0x0140_0000, 1, 0, 0);
        let granted = table.video_alloc(3, &mut req, &region).unwrap();
        assert_eq!(granted.offset, 0x0080_0000);
        assert_eq!(granted.scatter_id, 0);
        assert_eq!(Params::read(&req).physicality(), 1);
        assert_eq!(table.scatter_segment_count(), 0);
    }

    #[test]
    fn video_cache_matches_exact_rebuild_across_mutations() {
        let mut table: Table = Table::new();
        let make_vid = |client: u32, handle: u32, gpu: u32, offset: u64, bytes: u64| Object {
            client,
            handle,
            gpu,
            size: bytes,
            duped: false,
            p2p: 0,
            backing: Backing::Video {
                offset,
                bytes,
                page: PAGE_64K,
                pte_kind: 0,
                scatter_id: 0,
            },
        };
        let check = |table: &mut Table, gpu: u32| {
            table.ensure_video_cache(gpu).unwrap();
            let cached = table.video_cache.as_slice()[..table.video_cache_len].to_vec();
            let _ = table.collect_video_extents(gpu).unwrap();
            sort_extents_by_base(table.scratch.as_mut_slice());
            let merged_len = merge_sorted_extents(table.scratch.as_mut_slice());
            let expected = table.scratch.as_slice()[..merged_len].to_vec();
            assert_eq!(cached, expected);
            let region = Extent {
                base: 0,
                last: 0x0fff_ffff,
            };
            let stats = table.video_heap_stats(gpu, region).unwrap();
            let used: u64 = expected.iter().map(|e| e.last - e.base + 1).sum();
            assert_eq!(stats.0, used);
            assert_eq!(table.video_allocated_bytes(gpu).unwrap(), used);
        };

        // Prime cache on gpu 0, then insert adjacent & gapped ranges.
        check(&mut table, 0);
        table
            .insert(make_vid(1, 1, 0, 0x10_0000, 0x1_0000))
            .unwrap();
        table
            .insert(make_vid(1, 2, 0, 0x11_0000, 0x1_0000))
            .unwrap();
        table
            .insert(make_vid(1, 3, 0, 0x12_0000, 0x1_0000))
            .unwrap();
        // Should coalesce into 1 merged extent.
        assert_eq!(table.video_cache_len, 1);
        check(&mut table, 0);

        // Middle removal splits into 2 extents.
        table.remove(1, 2).unwrap();
        assert_eq!(table.video_cache_len, 2);
        check(&mut table, 0);

        // Re-inserting bridges both back into 1 extent.
        table
            .insert(make_vid(1, 2, 0, 0x11_0000, 0x1_0000))
            .unwrap();
        assert_eq!(table.video_cache_len, 1);
        check(&mut table, 0);

        // Head shrink, tail shrink, and full delete.
        table.remove(1, 1).unwrap();
        check(&mut table, 0);
        table.remove(1, 3).unwrap();
        check(&mut table, 0);
        table.remove(1, 2).unwrap();
        assert_eq!(table.video_cache_len, 0);
        check(&mut table, 0);

        // Duped / aliased handles + export pin + unpin + remove: stays valid without rebuild!
        let b = Backing::Video {
            offset: 0x20_0000,
            bytes: 0x2_0000,
            page: PAGE_64K,
            pte_kind: 0,
            scatter_id: 0,
        };
        table
            .insert(make_vid(1, 10, 0, 0x20_0000, 0x2_0000))
            .unwrap();
        table
            .insert(make_vid(2, 11, 0, 0x20_0000, 0x2_0000))
            .unwrap();
        assert_eq!(table.video_aliases_len, 1);
        assert!(table.pin_export(0, b));
        assert_eq!(table.video_aliases_len, 2);
        // Unrelated allocation + free while aliases exist must NOT invalidate video_cache.
        table
            .insert(make_vid(1, 12, 0, 0x40_0000, 0x1_0000))
            .unwrap();
        table.remove(1, 12).unwrap();
        assert!(table.video_cache_valid);
        check(&mut table, 0);
        // Freeing original before dup/pin pops alias without rebuilding.
        table.remove(1, 10).unwrap();
        assert!(table.video_cache_valid);
        assert_eq!(table.video_aliases_len, 1);
        check(&mut table, 0);
        table.unpin_export(0, b);
        assert!(table.video_cache_valid);
        assert_eq!(table.video_aliases_len, 0);
        check(&mut table, 0);
        table.remove(2, 11).unwrap();
        assert!(table.video_cache_valid);
        assert_eq!(table.video_cache_len, 0);
        check(&mut table, 0);

        // Multi-GPU switching rebuilds cleanly.
        table
            .insert(make_vid(1, 20, 1, 0x30_0000, 0x4_0000))
            .unwrap();
        check(&mut table, 1);
        check(&mut table, 0);
    }

    #[test]
    fn virt_cache_matches_exact_rebuild_across_virtual_and_dma_ops() {
        let mut table: Table = Table::new();
        let make_virt = |client: u32, handle: u32, space: u32, base: u64, size: u64| Object {
            client,
            handle,
            gpu: 0,
            size,
            duped: false,
            p2p: 0,
            backing: Backing::Virtual {
                space,
                range: Some(Extent {
                    base,
                    last: base + size - 1,
                }),
                pte_kind: 0,
                page_size: PAGE_4K,
                sparse: false,
                permanently_frozen: false,
                root_pdb: Some(0),
                root_space_id: 0,
            },
        };
        let check = |table: &mut Table, client: u32, space: u32| {
            let ci = table.ensure_virt_cache(client, space).unwrap();
            let cached =
                table.virt_caches[ci].extents.as_slice()[..table.virt_caches[ci].len].to_vec();
            table.scratch.clear();
            for obj in table.objects.iter().flatten() {
                if let Backing::Virtual {
                    space: owner,
                    range: Some(ext),
                    ..
                } = obj.backing
                {
                    if obj.client == client && owner == space {
                        assert!(table.scratch.try_push(ext));
                    }
                }
            }
            for m in table.dma_mappings.iter().flatten() {
                if m.reserves_va && m.client == client && m.space == space {
                    assert!(table.scratch.try_push(Extent {
                        base: m.base,
                        last: m.last,
                    }));
                }
            }
            sort_extents_by_base(table.scratch.as_mut_slice());
            let merged_len = merge_sorted_extents(table.scratch.as_mut_slice());
            let expected = table.scratch.as_slice()[..merged_len].to_vec();
            assert_eq!(cached, expected);
        };

        check(&mut table, 1, 0x10);
        table
            .insert(make_virt(1, 1, 0x10, 0x1_2000_0000, 0x1_0000))
            .unwrap();
        table
            .insert(make_virt(1, 2, 0x10, 0x1_2001_0000, 0x1_0000))
            .unwrap();
        let ci = table.ensure_virt_cache(1, 0x10).unwrap();
        assert_eq!(table.virt_caches[ci].len, 1);
        // Non-reserving ranged 0x50a0 mapping must NOT alias or invalidate virt_cache.
        table.record_dma_va(1, 0x10, 1, 0x90, 0x1_2000_0000, 0x1_0000, false);
        assert!(!table.virt_caches[ci].aliased);
        check(&mut table, 1, 0x10);

        let va = table.alloc_dma_va(1, 0x10, 0x70, 0x99, 0x1_0000).unwrap();
        assert_eq!(va, 0x1_2002_0000);
        assert_eq!(table.virt_caches[ci].len, 1);
        check(&mut table, 1, 0x10);

        table.record_dma_va(1, 0x10, 0x70, 0x9a, 0x2_0000_0000, 0x2_0000, true);
        check(&mut table, 1, 0x10);

        assert_eq!(
            table.take_dma_va(1, 0x10, 0x70, 0x99, va, 0),
            Ok(Some(0x1_0000))
        );
        check(&mut table, 1, 0x10);

        table.remove(1, 1).unwrap();
        assert!(table.virt_caches[ci].valid);
        check(&mut table, 1, 0x10);

        // Concurrent second client uses its own slot without evicting client 1.
        table
            .insert(make_virt(2, 1, 0x20, 0x1_4000_0000, 0x2_0000))
            .unwrap();
        let ci2 = table.ensure_virt_cache(2, 0x20).unwrap();
        assert_ne!(ci, ci2);
        assert!(table.virt_caches[ci].valid);
        check(&mut table, 2, 0x20);

        // Orphan drop invalidates cleanly.
        table
            .insert(make_virt(1, 0, 0x10, 0x3_0000_0000, 0x1_0000))
            .unwrap();
        check(&mut table, 1, 0x10);
        table.drop_orphans(1, 0x10);
        check(&mut table, 1, 0x10);
    }

    std::thread_local! {
        static OOM_ACTIVE: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    }
    struct OomAlloc;
    struct OomSlots<T>(std::vec::Vec<Option<T>>);
    struct OomVec<T>(std::vec::Vec<T>);

    impl<T> crate::rmapi::slab::SlotStorage<T> for OomSlots<T> {
        const EMPTY: Self = Self(std::vec::Vec::new());
        fn as_slice(&self) -> &[Option<T>] {
            self.0.as_slice()
        }
        fn as_mut_slice(&mut self) -> &mut [Option<T>] {
            self.0.as_mut_slice()
        }
        fn push_none(&mut self) -> Option<usize> {
            if OOM_ACTIVE.with(core::cell::Cell::get) {
                return None;
            }
            let idx = self.0.len();
            self.0.push(None);
            Some(idx)
        }
    }
    impl<T> crate::rmapi::slab::VecStorage<T> for OomVec<T> {
        const EMPTY: Self = Self(std::vec::Vec::new());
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
            if OOM_ACTIVE.with(core::cell::Cell::get) {
                return false;
            }
            self.0
                .try_reserve(min_cap.saturating_sub(self.0.len()))
                .is_ok()
        }
        fn try_push(&mut self, value: T) -> bool {
            if self.0.len() == self.0.capacity() && OOM_ACTIVE.with(core::cell::Cell::get) {
                return false;
            }
            self.0.push(value);
            true
        }
    }
    impl RmAlloc for OomAlloc {
        type Slots<T> = OomSlots<T>;
        type Vec<T> = OomVec<T>;
    }
    struct TrackOs {
        freed_tokens: std::vec::Vec<OsToken>,
    }
    impl OsMemory for TrackOs {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn free_pages(&mut self, _: u32, pages: OsToken, _: u64, _: bool, _: u32) {
            self.freed_tokens.push(pages);
        }
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            _: OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn user_unmap(&mut self, _: OsToken, _: u64) {}
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            None
        }
        fn add_context(&mut self, _: &MappingContext) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
    }

    #[test]
    fn infallible_quarantine_pin_holds_backing_under_oom_until_quiescence() {
        let mut table: Table<OomAlloc> = Table::new();
        let gpu_id = 0x100;
        let sys_backing = Backing::System {
            pages: 0xbeef_1000,
            contiguous: true,
            cache: 0,
            gpu_cacheable: false,
            kernel_mapped: false,
            shared: false,
        };
        let vid_backing = Backing::Video {
            offset: 0x20_0000,
            bytes: 0x10_0000,
            page: PAGE_64K,
            pte_kind: 0,
            scatter_id: 0,
        };
        let frozen_backing = Backing::System {
            pages: 0xbeef_2000,
            contiguous: true,
            cache: 0,
            gpu_cacheable: false,
            kernel_mapped: false,
            shared: false,
        };
        table
            .insert(Object {
                client: 1,
                handle: 0x10,
                gpu: gpu_id,
                size: PAGE_4K,
                backing: sys_backing,
                p2p: 0,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 1,
                handle: 0x20,
                gpu: gpu_id,
                size: 0x10_0000,
                backing: vid_backing,
                p2p: 0,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 1,
                handle: 0x30,
                gpu: gpu_id,
                size: PAGE_4K,
                backing: frozen_backing,
                p2p: 0,
                duped: false,
            })
            .unwrap();

        // Warm the video cache before injecting OOM.
        assert_eq!(table.video_allocated_bytes(gpu_id).unwrap(), 0x10_0000);

        // Simulate OOM: `reserve_dma_quarantine_pins(1)` fails, yet infallible pinning succeeds
        // using the pre-allocated inline quarantine slots on `objects`.
        OOM_ACTIVE.with(|f| f.set(true));
        assert!(table.reserve_dma_quarantine_pins(1).is_none());
        assert!(table.pin_object_for_gpu_quarantine_infallible(1, 0x10, gpu_id, 7, false));
        assert!(table.pin_object_for_gpu_quarantine_infallible(1, 0x20, gpu_id, 7, false));
        assert!(table.pin_object_for_gpu_quarantine_infallible(1, 0x30, gpu_id, 7, true));

        // Client frees all three handles while still under OOM: inline orphans MUST retain
        // backing references (`has_backing_ref() == true`) and hide the freed handles from lookup.
        let r_sys = table.remove(1, 0x10).unwrap();
        let r_vid = table.remove(1, 0x20).unwrap();
        let r_frz = table.remove(1, 0x30).unwrap();
        assert!(table.find(1, 0x10).is_none());
        assert!(table.find(1, 0x20).is_none());
        assert!(table.find(1, 0x30).is_none());
        assert!(table.has_backing_ref(r_sys.gpu, r_sys.backing));
        assert!(table.has_backing_ref(r_vid.gpu, r_vid.backing));
        assert!(table.has_backing_ref(r_frz.gpu, r_frz.backing));
        assert!(table.has_quarantined_dma_for_gpu(gpu_id));
        assert!(!table.has_system_orphan(0xbeef_1000));
        assert!(table.take_system_orphan(0xbeef_1000).is_none());
        table.drop_video_orphan(gpu_id, 0x20_0000);
        assert!(table.has_backing_ref(r_vid.gpu, r_vid.backing));
        assert_eq!(table.video_allocated_bytes(gpu_id).unwrap(), 0x10_0000);

        // Quiescence for a different incarnation must NOT drop incarnation 7's inline pins.
        let mut os = TrackOs {
            freed_tokens: std::vec::Vec::new(),
        };
        table.release_dma_quarantine_for_gpu_matching(gpu_id, &mut os, |inc| inc == 8);
        assert!(table.has_backing_ref(r_sys.gpu, r_sys.backing));
        assert!(table.has_backing_ref(r_vid.gpu, r_vid.backing));
        assert!(os.freed_tokens.is_empty());

        // Quiescence for incarnation 7 releases unfrozen inline pins (and frees sysmem pages +
        // VRAM cache entry) while keeping the permanently frozen pin intact.
        table.release_dma_quarantine_for_gpu_matching(gpu_id, &mut os, |inc| inc == 7);
        assert!(!table.has_backing_ref(r_sys.gpu, r_sys.backing));
        assert!(!table.has_backing_ref(r_vid.gpu, r_vid.backing));
        assert!(table.has_backing_ref(r_frz.gpu, r_frz.backing));
        assert!(!table.has_quarantined_dma_for_gpu(gpu_id));
        assert_eq!(os.freed_tokens, std::vec![0xbeef_1000]);
        assert_eq!(table.video_allocated_bytes(gpu_id).unwrap(), 0);
        OOM_ACTIVE.with(|f| f.set(false));
    }

    #[test]
    fn inline_quarantine_and_sysmem_userd_orphan_coexist_infallibly_under_oom_in_both_orders() {
        let make_sys = |handle: u32, gpu: u32, pages: OsToken| Object {
            client: 1,
            handle,
            gpu,
            size: PAGE_4K,
            backing: Backing::System {
                pages,
                contiguous: true,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: false,
                shared: false,
            },
            p2p: 0,
            duped: false,
        };

        // Order 1: GPU B quiesces FIRST -> OS pages MUST stay allocated for the live channel
        // USERD until `take_system_orphan` runs when the channel exits.
        let gpu_a = 0x100u32;
        let gpu_b = 0x200u32;
        let pages1 = 0xface_1000u64;
        OOM_ACTIVE.with(|f| f.set(false));
        let mut table1: Table<OomAlloc> = Table::new();
        table1.insert(make_sys(0x10, gpu_a, pages1)).unwrap();

        OOM_ACTIVE.with(|f| f.set(true));
        assert!(table1.reserve_dma_quarantine_pins(1).is_none());
        assert!(table1.pin_object_for_gpu_quarantine_infallible(1, 0x10, gpu_b, 9, false));
        let removed1 = table1
            .remove_preserving_system_userd(1, 0x10, |p| p == pages1)
            .unwrap();
        assert!(table1.find(1, 0x10).is_none());
        assert!(table1.has_backing_ref(removed1.gpu, removed1.backing));
        assert!(table1.has_system_orphan(pages1));
        assert!(table1.has_quarantined_dma_for_gpu(gpu_b));

        let mut os1 = TrackOs {
            freed_tokens: std::vec::Vec::new(),
        };
        table1.release_dma_quarantine_for_gpu_matching(gpu_b, &mut os1, |inc| inc == 9);
        assert!(os1.freed_tokens.is_empty());
        assert!(table1.has_system_orphan(pages1));
        assert!(table1.has_backing_ref(removed1.gpu, removed1.backing));
        assert!(!table1.has_quarantined_dma_for_gpu(gpu_b));

        let orphan1 = table1
            .take_system_orphan(pages1)
            .expect("live channel exit must take USERD orphan after GPU B quiesced");
        assert!(!table1.has_system_orphan(pages1));
        assert!(!table1.has_backing_ref(orphan1.gpu, orphan1.backing));
        release(&orphan1, &mut os1);
        assert_eq!(os1.freed_tokens, std::vec![pages1]);

        // Order 2: live channel exits FIRST (`take_system_orphan` returns `None`, keeping pages
        // alive for GPU B's inline quarantine pin), then GPU B quiesces and frees the OS pages.
        let pages2 = 0xface_2000u64;
        OOM_ACTIVE.with(|f| f.set(false));
        let mut table2: Table<OomAlloc> = Table::new();
        table2.insert(make_sys(0x20, gpu_a, pages2)).unwrap();

        OOM_ACTIVE.with(|f| f.set(true));
        assert!(table2.reserve_dma_quarantine_pins(1).is_none());
        assert!(table2.pin_object_for_gpu_quarantine_infallible(1, 0x20, gpu_b, 11, false));
        let removed2 = table2
            .remove_preserving_system_userd(1, 0x20, |p| p == pages2)
            .unwrap();
        assert!(table2.has_system_orphan(pages2));
        assert!(table2.has_backing_ref(removed2.gpu, removed2.backing));

        let mut os2 = TrackOs {
            freed_tokens: std::vec::Vec::new(),
        };
        assert!(
            table2.take_system_orphan(pages2).is_none(),
            "channel exit must not free OS pages while GPU B inline quarantine pin is active"
        );
        assert!(!table2.has_system_orphan(pages2));
        assert!(table2.has_backing_ref(removed2.gpu, removed2.backing));
        assert!(table2.has_quarantined_dma_for_gpu(gpu_b));
        assert!(os2.freed_tokens.is_empty());

        table2.release_dma_quarantine_for_gpu_matching(gpu_b, &mut os2, |inc| inc == 11);
        assert!(!table2.has_backing_ref(removed2.gpu, removed2.backing));
        assert!(!table2.has_quarantined_dma_for_gpu(gpu_b));
        assert_eq!(os2.freed_tokens, std::vec![pages2]);
        OOM_ACTIVE.with(|f| f.set(false));
    }

    #[test]
    fn uvm_live_mapping_pin_survives_rm_free_and_gpu_suspend_until_kept_tree_destroy() {
        let mut table: Table = Table::new();
        let gpu_id = 0x300u32;
        let inc = 5u64;
        let vas = 0x5000_0001u64;
        let pages = 0xdeaf_1000u64;
        let obj = Object {
            client: 1,
            handle: 0x40,
            gpu: gpu_id,
            size: 0x2000,
            backing: Backing::System {
                pages,
                contiguous: true,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: false,
                shared: false,
            },
            p2p: 0,
            duped: false,
        };
        table.insert(obj).unwrap();

        // Establish independent live UVM external-mapping pin (`uvm_live_mapping: true`).
        let res = table.reserve_dma_quarantine_pins(1).unwrap();
        table.pin_object_for_uvm_live_mapping_incarnation(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: vas,
                base: 0x1000_0000,
                length: 0x2000,
            },
            obj,
            res,
        );

        // (a) Live UVM pin survives RM handle removal AND GPU runtime suspend/quiescence while
        // the UVM VA space remains open (and does NOT count as quarantined DMA).
        let removed = table.remove(1, 0x40).unwrap();
        assert!(table.find(1, 0x40).is_none());
        assert!(table.has_backing_ref(removed.gpu, removed.backing));
        assert!(!table.has_quarantined_dma_for_gpu(gpu_id));

        let mut os = TrackOs {
            freed_tokens: std::vec::Vec::new(),
        };
        table.release_dma_quarantine_for_gpu_matching(gpu_id, &mut os, |p| p == inc);
        assert!(os.freed_tokens.is_empty());
        assert!(table.has_backing_ref(removed.gpu, removed.backing));

        // (b) `promote_uvm_external_range_for_kept_va_space` succeeds AFTER RM handle removal,
        // flipping `live_mapping` to `false`, and returns `false` when neither independent pin
        // nor live RM handle exists.
        assert!(table.promote_uvm_external_range_for_kept_va_space(
            gpu_id,
            inc,
            false,
            vas,
            0x1000_0000,
            0x2000,
            1,
            0x40,
        ));
        assert!(table.has_quarantined_dma_for_gpu(gpu_id));
        assert!(!table.promote_uvm_external_range_for_kept_va_space(
            gpu_id,
            inc,
            false,
            vas,
            0x9000_0000,
            0x1000,
            1,
            0x40,
        ));

        // (c) Destroying the kept page tree releases its VA-space pins and frees the backing.
        table.release_uvm_pins_for_va_space(gpu_id, inc, vas, &mut os);
        assert!(!table.has_backing_ref(removed.gpu, removed.backing));
        assert!(!table.has_quarantined_dma_for_gpu(gpu_id));
        assert_eq!(os.freed_tokens, std::vec![pages]);
    }

    #[test]
    fn retiring_second_tree_with_distinct_pin_key_preserves_kept_tree_pins() {
        let mut table: Table = Table::new();
        let gpu_id = 0x300u32;
        let inc = 42u64;
        // Exercise the production monotonic pin-key allocator (`alloc_tree_pin_key`) when two
        // `SysmemPageTree` lifetimes reuse the same RM `(client, handle)` VA-space token after
        // the first tree becomes `TreeHold::Kept` (including wraparound skipping `0`).
        let wrap_counter = core::sync::atomic::AtomicU64::new(u64::MAX);
        assert_eq!(
            crate::uvm::va_space::alloc_tree_pin_key(&wrap_counter),
            u64::MAX
        );
        assert_eq!(crate::uvm::va_space::alloc_tree_pin_key(&wrap_counter), 1);

        let key_counter = core::sync::atomic::AtomicU64::new(1);
        let kept_tree_key = crate::uvm::va_space::alloc_tree_pin_key(&key_counter);
        let second_tree_key = crate::uvm::va_space::alloc_tree_pin_key(&key_counter);
        assert_ne!(kept_tree_key, 0);
        assert_ne!(second_tree_key, 0);
        assert_ne!(kept_tree_key, second_tree_key);

        let kept_pages: OsToken = 0xdead_1111;
        let second_unmap_pages: OsToken = 0xdead_2222;
        let second_live_pages: OsToken = 0xdead_3333;
        let mk_obj = |handle: u32, pages: OsToken| Object {
            client: 1,
            handle,
            gpu: gpu_id,
            size: 0x2000,
            backing: Backing::System {
                pages,
                contiguous: true,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: false,
                shared: false,
            },
            p2p: 0,
            duped: false,
        };
        let kept_obj = mk_obj(0x41, kept_pages);
        let second_unmap_obj = mk_obj(0x42, second_unmap_pages);
        let second_live_obj = mk_obj(0x43, second_live_pages);
        table.insert(kept_obj).unwrap();
        table.insert(second_unmap_obj).unwrap();
        table.insert(second_live_obj).unwrap();

        // Kept tree maps `[0x1000_0000, +0x2000)` and is promoted for `TreeHold::Kept`.
        let res1 = table.reserve_dma_quarantine_pins(1).unwrap();
        table.pin_object_for_uvm_live_mapping_incarnation(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: kept_tree_key,
                base: 0x1000_0000,
                length: 0x2000,
            },
            kept_obj,
            res1,
        );
        // Second tree (same RM VA-space handle, distinct `pin_key`) maps TWO distinct ranges:
        // one at the identical VA `0x1000_0000` (which will be range-unmapped) and a second live
        // range at `0x2000_0000` (which will be released only by tree retirement).
        let res2 = table.reserve_dma_quarantine_pins(1).unwrap();
        table.pin_object_for_uvm_live_mapping_incarnation(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: second_tree_key,
                base: 0x1000_0000,
                length: 0x2000,
            },
            second_unmap_obj,
            res2,
        );
        let res3 = table.reserve_dma_quarantine_pins(1).unwrap();
        table.pin_object_for_uvm_live_mapping_incarnation(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: second_tree_key,
                base: 0x2000_0000,
                length: 0x2000,
            },
            second_live_obj,
            res3,
        );
        assert!(table.promote_uvm_external_range_for_kept_va_space(
            gpu_id,
            inc,
            false,
            kept_tree_key,
            0x1000_0000,
            0x2000,
            1,
            0x41,
        ));
        let _ = table.remove(1, 0x41);
        let _ = table.remove(1, 0x42);
        let _ = table.remove(1, 0x43);

        // 1. Confirmed range unmap on the second tree IMMEDIATELY frees `second_unmap_pages`
        //    without waiting for tree retirement, while preserving BOTH `second_live_pages` and
        //    the kept tree's `kept_pages` at the identical VA `0x1000_0000`.
        let mut os = TrackOs {
            freed_tokens: std::vec::Vec::new(),
        };
        table.release_uvm_quarantine_pins_for_range_incarnation(
            gpu_id,
            inc,
            second_tree_key,
            0x1000_0000,
            0x2000,
            &mut os,
        );
        assert_eq!(os.freed_tokens, std::vec![second_unmap_pages]);
        assert!(table.has_backing_ref(second_live_obj.gpu, second_live_obj.backing));
        assert!(table.has_backing_ref(kept_obj.gpu, kept_obj.backing));
        assert!(table.has_quarantined_dma_for_gpu(gpu_id));

        // 2. Retiring the second tree releases its remaining live pin (`second_live_pages`)
        //    while STILL preserving the kept tree's promoted pin (`kept_pages`).
        table.release_uvm_pins_for_va_space(gpu_id, inc, second_tree_key, &mut os);
        assert_eq!(
            os.freed_tokens,
            std::vec![second_unmap_pages, second_live_pages]
        );
        assert!(!table.has_backing_ref(second_live_obj.gpu, second_live_obj.backing));
        assert!(table.has_backing_ref(kept_obj.gpu, kept_obj.backing));
        assert!(table.has_quarantined_dma_for_gpu(gpu_id));

        // 3. Only retiring the kept tree itself releases `kept_pages`.
        table.release_uvm_pins_for_va_space(gpu_id, inc, kept_tree_key, &mut os);
        assert_eq!(
            os.freed_tokens,
            std::vec![second_unmap_pages, second_live_pages, kept_pages]
        );
        assert!(!table.has_backing_ref(kept_obj.gpu, kept_obj.backing));
        assert!(!table.has_quarantined_dma_for_gpu(gpu_id));
    }

    #[test]
    fn interior_split_oom_keeps_live_tails_pinned_across_quiescence() {
        let gpu_id = 5u32;
        let inc = 17u64;
        let tree_key = 0x5500_0001u64;
        let pages = 0x7777_1000u64;
        let obj = Object {
            client: 1,
            handle: 0x51,
            gpu: gpu_id,
            size: 0x3000,
            backing: Backing::System {
                pages,
                contiguous: true,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: false,
                shared: false,
            },
            p2p: 0,
            duped: false,
        };

        OOM_ACTIVE.with(|f| f.set(false));
        let mut table: Table<OomAlloc> = Table::new();
        table.insert(obj).unwrap();

        // Pin `[0x1000_0000, 0x1000_3000)` as a live UVM mapping and drop the RM handle so the
        // live mapping pin is the sole owner of `pages`.
        let res = table.reserve_dma_quarantine_pins(1).unwrap();
        table.pin_object_for_uvm_live_mapping_incarnation(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: tree_key,
                base: 0x1000_0000,
                length: 0x3000,
            },
            obj,
            res,
        );
        let _ = table.remove(1, 0x51);

        // Pre-reserve ONLY 1 slot for the interior unmap `[0x1000_1000, 0x1000_2000)` and trigger
        // OOM so allocating the second tail slot fails.
        let unmap_res = table.reserve_dma_quarantine_pins(1).unwrap();
        OOM_ACTIVE.with(|f| f.set(true));
        table.quarantine_uvm_live_range_or_pin(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: tree_key,
                base: 0x1000_1000,
                length: 0x1000,
            },
            None,
            unmap_res,
        );
        OOM_ACTIVE.with(|f| f.set(false));

        // GPU quiescence MUST NOT drop the original pin because its left/right tail PTEs remain
        // live and valid; only retiring the VA space (or confirmed unmap) may release `pages`.
        let mut os = TrackOs {
            freed_tokens: std::vec::Vec::new(),
        };
        table.release_dma_quarantine_for_gpu_matching(gpu_id, &mut os, |i| i == inc);
        assert!(
            os.freed_tokens.is_empty(),
            "interior split OOM must keep live tails pinned across GPU quiescence: {:?}",
            os.freed_tokens
        );
        assert!(table.has_backing_ref(obj.gpu, obj.backing));

        // Retiring the VA space releases the surviving live pin and frees `pages`.
        table.release_uvm_pins_for_va_space(gpu_id, inc, tree_key, &mut os);
        assert_eq!(os.freed_tokens, std::vec![pages]);
        assert!(!table.has_backing_ref(obj.gpu, obj.backing));
        assert!(!table.has_quarantined_dma_for_gpu(gpu_id));
    }

    #[test]
    fn uvm_interior_split_with_single_free_slot_does_not_overwrite_left_tail() {
        use crate::rmapi::slab::{RmAlloc, SlotStorage};
        use core::cell::Cell;

        std::thread_local! {
            static BUDGET_SLOTS: Cell<Option<usize>> = const { Cell::new(None) };
        }
        struct LimitedSlots<T>(std::vec::Vec<Option<T>>);
        impl<T> SlotStorage<T> for LimitedSlots<T> {
            const EMPTY: Self = Self(std::vec::Vec::new());
            fn as_slice(&self) -> &[Option<T>] {
                &self.0
            }
            fn as_mut_slice(&mut self) -> &mut [Option<T>] {
                &mut self.0
            }
            fn push_none(&mut self) -> Option<usize> {
                let allow = BUDGET_SLOTS.with(|b| match b.get() {
                    None => true,
                    Some(0) => false,
                    Some(n) => {
                        b.set(Some(n - 1));
                        true
                    }
                });
                if !allow {
                    return None;
                }
                let idx = self.0.len();
                self.0.push(None);
                Some(idx)
            }
        }
        struct LimitedAlloc;
        impl RmAlloc for LimitedAlloc {
            type Slots<T> = LimitedSlots<T>;
            type Vec<T> = std::vec::Vec<T>;
        }

        BUDGET_SLOTS.with(|b| b.set(None));
        let mut table: Table<LimitedAlloc> = Table::new();
        let gpu_id = 0x42u32;
        let inc = 5u64;
        let tree_key = 0x5555_0000u64;
        let pages = 0xCAFE_0001u64;
        let obj = Object {
            client: 1,
            handle: 0x61,
            gpu: gpu_id,
            size: 0x3000,
            backing: Backing::System {
                pages,
                contiguous: false,
                cache: 0,
                gpu_cacheable: false,
                shared: false,
                kernel_mapped: false,
            },
            p2p: 0,
            duped: false,
        };
        table.insert(obj).unwrap();
        let res = table.reserve_dma_quarantine_pins(1).unwrap();
        table.pin_object_for_uvm_live_mapping_incarnation(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: tree_key,
                base: 0x2000_0000,
                length: 0x3000,
            },
            obj,
            res,
        );
        let _ = table.remove(1, 0x61);

        // Sub-case A (right-tail allocation failure):
        // Create 1 reusable free slot in `dma_quarantine_pins` (no pre-reserved slot in
        // `pin_res`), then deny slab growth (`BUDGET_SLOTS = Some(0)`) BEFORE the split.
        // The left tail consumes that single free slot; the right tail then gets `None` and
        // fails closed, clearing the left tail and keeping the original pin LIVE.
        // (With the old double-`alloc_slot()` bug, both tails received the same free slot,
        // overwriting the left tail and erroneously flipping the original slot to quarantined.)
        let dummy_res = table.reserve_dma_quarantine_pins(1).unwrap();
        table.release_dma_pin_reservation(dummy_res);
        BUDGET_SLOTS.with(|b| b.set(Some(0)));
        table.quarantine_uvm_live_range_or_pin(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: tree_key,
                base: 0x2000_1000,
                length: 0x1000,
            },
            None,
            DmaPinReservation {
                slots: [None; 2],
                count: 0,
            },
        );
        BUDGET_SLOTS.with(|b| b.set(None));

        let mut os = TrackOs {
            freed_tokens: std::vec::Vec::new(),
        };
        assert!(
            !table.has_quarantined_dma_for_gpu(gpu_id),
            "right-tail allocation failure must keep the original pin live rather than quarantining it"
        );
        // Original pin stays live across GPU quiescence, keeping `pages` reachable until the VA
        // space retires.
        table.release_dma_quarantine_for_gpu_matching(gpu_id, &mut os, |i| i == inc);
        assert!(os.freed_tokens.is_empty());
        assert!(table.has_backing_ref(gpu_id, obj.backing));
        table.release_uvm_pins_for_va_space(gpu_id, inc, tree_key, &mut os);
        assert_eq!(os.freed_tokens, std::vec![pages]);
        assert!(!table.has_backing_ref(gpu_id, obj.backing));

        // Sub-case B (split succeeds with 2 slots available):
        // Verify both tails exist independently — unmapping and quiescing the middle + right tail
        // first must NOT free `pages2` while the left tail remains live.
        let pages2 = 0xCAFE_0002u64;
        let obj2 = Object {
            client: 1,
            handle: 0x62,
            gpu: gpu_id,
            size: 0x3000,
            backing: Backing::System {
                pages: pages2,
                contiguous: false,
                cache: 0,
                gpu_cacheable: false,
                shared: false,
                kernel_mapped: false,
            },
            p2p: 0,
            duped: false,
        };
        table.insert(obj2).unwrap();
        let res2 = table.reserve_dma_quarantine_pins(1).unwrap();
        table.pin_object_for_uvm_live_mapping_incarnation(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: tree_key,
                base: 0x3000_0000,
                length: 0x3000,
            },
            obj2,
            res2,
        );
        let _ = table.remove(1, 0x62);

        let split_res = table.reserve_dma_quarantine_pins(2).unwrap();
        table.quarantine_uvm_live_range_or_pin(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: tree_key,
                base: 0x3000_1000,
                length: 0x1000,
            },
            None,
            split_res,
        );
        assert!(
            table.has_quarantined_dma_for_gpu(gpu_id),
            "successful interior split must quarantine the middle range"
        );

        // Complete the right tail's unmap first (and quiesce middle + right tail).
        table.quarantine_uvm_live_range_or_pin(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: tree_key,
                base: 0x3000_2000,
                length: 0x1000,
            },
            None,
            DmaPinReservation {
                slots: [None; 2],
                count: 0,
            },
        );
        os.freed_tokens.clear();
        table.release_dma_quarantine_for_gpu_matching(gpu_id, &mut os, |i| i == inc);
        assert!(
            os.freed_tokens.is_empty(),
            "left tail must still hold backing after middle and right tail unmaps complete"
        );
        assert!(table.has_backing_ref(gpu_id, obj2.backing));

        // Now complete the left tail's unmap and confirm `pages2` frees cleanly.
        table.quarantine_uvm_live_range_or_pin(
            gpu_id,
            inc,
            false,
            UvmPinRange {
                gpu_va_space: tree_key,
                base: 0x3000_0000,
                length: 0x1000,
            },
            None,
            DmaPinReservation {
                slots: [None; 2],
                count: 0,
            },
        );
        table.release_dma_quarantine_for_gpu_matching(gpu_id, &mut os, |i| i == inc);
        assert_eq!(os.freed_tokens, std::vec![pages2]);
        assert!(!table.has_backing_ref(gpu_id, obj2.backing));
    }
}
