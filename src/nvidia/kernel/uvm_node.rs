//! Kernel FFI for `/dev/nvidia-rs-uvm` (`kernel-open/nvidia/uvm_node.c`),
//! wrapping `nv_rs_core::uvm::va_space::KernelFile` and a 5-level GV100 sysmem
//! GPU page-table walker (`SysmemPageTree`).
use crate::kernel_vec::KernelVec;
use crate::rmapi_node;
use core::ffi::{c_char, c_void};
use core::{mem, ptr, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::uvm::gpu_ops::Unavailable;
use nv_rs_core::uvm::ioctl::{self, MappingAttributes};
use nv_rs_core::uvm::replayable_faults::{CoalescedFault, FaultMapResult, FaultPageMapper};
use nv_rs_core::uvm::status;
use nv_rs_core::uvm::va_space::{
    alloc_tree_pin_key as core_alloc_tree_pin_key, map_external_host_pages, Backend,
    ChannelBindOutcome, ChannelInfo, ChannelMapOutcome, ChannelResource, ChannelStop,
    ChannelUnmapOutcome, Environment, ExternalUnmapFailure, GpuProperties, KernelFile, Protection,
    RmUserObject, SemaphorePoolMapOutcome, SemaphorePoolRetention, TreeHold, Vma, FILE_CHANNELS,
    FILE_RANGES,
};
use nv_rs_core::gpu::legacy_hal::mmu_v1;
use nv_rs_core::uvm::{mmu_v1 as uvm_mmu_v1, mmu_v2, mmu_v3};

unsafe extern "C" {
    fn nv_rs_uvm_dev_get(gpu_id: u32) -> *mut c_void;
    fn nv_rs_uvm_dev_put(dev_ptr: *mut c_void);
    fn nv_rs_uvm_alloc_pt_bytes_for_dev(
        dev_ptr: *mut c_void,
        bytes: usize,
        dma_out: *mut u64,
        cpu_out: *mut *mut c_void,
    ) -> i32;
    fn nv_rs_uvm_free_pt_bytes_for_dev(
        dev_ptr: *mut c_void,
        cpu_ptr: *mut c_void,
        dma_addr: u64,
        bytes: usize,
    );
    fn nv_rs_uvm_alloc_pt_page(phys_out: *mut u64, cpu_out: *mut *mut c_void) -> i32;
    fn nv_rs_uvm_free_pt_page(cpu_ptr: *mut c_void);
    fn nv_rs_uvm_cpu_to_dma(gpu_id: u32, cpu_ptr: *mut c_void) -> u64;
    fn nv_rs_uvm_fault_poll_start();
    fn nv_rs_uvm_schedule_deferred_drain();
    fn nv_rs_uvm_write64(cpu_ptr: *mut c_void, offset: u32, val: u64);
    fn nv_rs_uvm_write64_in(cpu_ptr: *mut c_void, limit: usize, offset: u32, val: u64);
    fn nv_rs_uvm_write32(cpu_ptr: *mut c_void, offset: u32, val: u32);
    fn nv_rs_uvm_insert_page(vma: *mut c_void, addr: u64, cpu_ptr: *mut c_void) -> i32;
    fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_uvm_kvfree(ptr: *mut c_void);
    fn nv_rs_rmapi_os_page_dma_batch(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        count: u64,
        dmas_out: *mut u64,
    ) -> u32;
}

const MAX_RANGES: usize = FILE_RANGES;
const MAX_CHANNELS: usize = FILE_CHANNELS;
const MAX_MANAGED_BYTES: u64 = 256 * 1024 * 1024;
const PAGE_4K: u64 = mmu_v2::PAGE_4K;
const PAGE_2M: u64 = mmu_v2::PAGE_2M;

#[derive(Clone, Copy, PartialEq, Eq)]
enum HugeMapResult {
    Mapped,
    HasSubtable,
    NoMemory,
}

pub type UvmFile = KernelFile<MAX_RANGES, MAX_CHANNELS>;

static EMPTY: UvmFile = UvmFile::new();

const EINVAL: i32 = -22;
const ENOSYS: i32 = -38;
const EOPNOTSUPP: i32 = -95;

#[derive(Clone, Copy)]
struct PtPage {
    phys: u64,
    cpu: *mut c_void,
    bytes: usize,
    /// For a directory (levels 0-3): the index in `pages` of the table under each of its
    /// [`SysmemPageTree::child_slots`] slots, 0 for none (index 0 is the root, never a child).
    /// Stock's `uvm_page_directory_t::entries[]` (580.178.04 uvm_mmu.h:166-169), allocated
    /// zeroed with the directory as `allocate_directory` does (uvm_mmu.c:513-535). Null for a
    /// page table (level 4): stock keeps no `entries[]` at the PTE depth either (:528-529).
    children: *mut u32,
    level: u8,
}

/// Frees a directory's child array ([`PtPage::children`]); null is a no-op.
fn free_children(children: *mut u32) {
    if !children.is_null() {
        unsafe { nv_rs_uvm_kvfree(children.cast()) };
    }
}

/// Dynamically scaled GPU sysmem page-table tree:
/// - Maxwell MMU v1 (`v1_big_shift` = 16 or 17): 2-level PDE -> 4K Small PT (40-bit VA).
/// - Pascal/Volta MMU v2 (`v1_big_shift == 0 && !v3`): 5-level PDE3 -> PDE2 -> PDE1 -> PDE0 -> 4K PTE.
/// - Blackwell MMU v3 (`v3`): PDE4 root -> PDE3 -> PDE2 -> PDE1 -> PDE0 -> 4K PTE.
struct SysmemPageTree {
    active: bool,
    v3: bool,
    /// Maxwell MMU v1 big-page shift (`16` = 64 KiB, `17` = 128 KiB), or `0` for MMU v2/v3.
    v1_big_shift: u8,
    globals_mapped: bool,
    /// `true` when a channel bound to this VA space failed TLB flush AND could not be
    /// confirmed stopped/evicted in RM, so channel resource PTEs must stay mapped until teardown.
    keep_channel_mappings: bool,
    /// What unconfirmed channel stops made of it: from `hold_gpu_va_space` on, the file's semaphore pools stay
    /// allocated; once kept (`keep_gpu_va_space`) it has token 0, is never destroyed before module unload, and gets or
    /// loses no file-wide mapping (`TreeHold`).
    hold: TreeHold,
    token: u64,
    /// Monotonically unique non-zero key allocated per `SysmemPageTree` lifetime in
    /// [`Self::init`] and preserved across [`mark_tree_kept`] (which zeros `token`) so
    /// `UvmPinRange` pins belong strictly to this tree instance and retiring a later tree
    /// registered with the same RM `(client, handle)` token never releases a kept tree's pins.
    pin_key: u64,
    owner: usize,
    gpu_id: u32,
    /// PCI incarnation token captured when this page tree was bound to `gpu_id`, so a
    /// replacement GPU's TLB flush never confirms deferred frees owned by a frozen incarnation.
    gpu_incarnation: u64,
    /// True when `gpu_id` is a resolved RM GPU ID (including `gpu_id == 0`); false only for
    /// software-only fallback trees without a known GPU ID.
    has_gpu_id: bool,
    /// True when a deferred TLB flush for new/updated mappings is pending on this tree.
    pending_tlb_flush: bool,
    /// Unconfirmed external-unmap `(base, length)` ranges tracked separately from `hold`
    /// (unconfirmed channel stops), so confirming the last retry clears the external-unmap hold
    /// without disturbing any independent channel-stop hold.
    pending_external_unmaps: KernelVec<(u64, u64)>,
    /// Set only if pushing a pending external-unmap range hit OOM.
    external_unmap_overflow: bool,
    dev: *mut c_void,
    root_phys: u64,
    /// Every table of the tree, the root first. A table stays until [`Self::destroy`], so a
    /// directory's child index ([`PtPage::children`]) never goes stale.
    pages: KernelVec<PtPage>,
}

impl SysmemPageTree {
    const fn new() -> Self {
        Self {
            active: false,
            v3: false,
            v1_big_shift: 0,
            globals_mapped: false,
            keep_channel_mappings: false,
            hold: TreeHold::Normal,
            token: 0,
            pin_key: 0,
            owner: 0,
            gpu_id: 0,
            gpu_incarnation: 0,
            has_gpu_id: false,
            pending_tlb_flush: false,
            pending_external_unmaps: KernelVec::new(),
            external_unmap_overflow: false,
            dev: ptr::null_mut(),
            root_phys: 0,
            pages: KernelVec::new(),
        }
    }

    fn keeps_memory(&self) -> bool {
        self.hold.keeps_memory()
            || self.pending_external_unmaps.iter().any(|e| e.1 != 0)
            || self.external_unmap_overflow
    }

    /// Pre-reserves space for one pending external-unmap range BEFORE clearing PTEs so
    /// tracking a failed TLB invalidation (or splitting an interior retry) cannot fail with
    /// OOM after PTEs have already been cleared.
    fn reserve_pending_external_unmap_slot(&mut self) -> bool {
        if self.pending_external_unmaps.iter().any(|e| e.1 == 0) {
            return true;
        }
        self.pending_external_unmaps.reserve_one()
    }

    fn record_pending_external_unmap(&mut self, base: u64, length: u64) {
        if length == 0 {
            return;
        }
        let end = base.saturating_add(length);
        if self
            .pending_external_unmaps
            .iter()
            .any(|&(b, l)| l != 0 && b <= base && b.saturating_add(l) >= end)
        {
            return;
        }
        if let Some(empty) = self
            .pending_external_unmaps
            .iter_mut()
            .find(|e| e.1 == 0)
        {
            *empty = (base, length);
            return;
        }
        if self.pending_external_unmaps.push((base, length)).is_none() {
            self.external_unmap_overflow = true;
        }
    }

    /// Subtracts `[base, base + length)` from every overlapping pending external-unmap range
    /// (splitting interior subranges into left/right tails) so partial retries clear the hold
    /// once all subranges confirm, without disturbing any independent `self.hold`.
    fn clear_pending_external_unmap(&mut self, base: u64, length: u64) {
        if length == 0 {
            return;
        }
        let end = base.saturating_add(length);
        let len = self.pending_external_unmaps.len();
        for i in 0..len {
            let (s0, s_len) = self.pending_external_unmaps.as_slice()[i];
            if s_len == 0 {
                continue;
            }
            let s1 = s0.saturating_add(s_len);
            if s1 <= base || s0 >= end {
                continue;
            }
            if s0 >= base && s1 <= end {
                self.pending_external_unmaps.as_mut_slice()[i] = (0, 0);
            } else if s0 < base && s1 > end {
                let left = (s0, base - s0);
                let right = (end, s1 - end);
                if let Some(empty) = self
                    .pending_external_unmaps
                    .iter_mut()
                    .find(|e| e.1 == 0)
                {
                    *empty = right;
                    self.pending_external_unmaps.as_mut_slice()[i] = left;
                } else if self.pending_external_unmaps.push(right).is_some() {
                    self.pending_external_unmaps.as_mut_slice()[i] = left;
                }
            } else if s0 < base {
                self.pending_external_unmaps.as_mut_slice()[i] = (s0, base - s0);
            } else {
                self.pending_external_unmaps.as_mut_slice()[i] = (end, s1 - end);
            }
        }
        let any_remaining = self.pending_external_unmaps.iter().any(|e| e.1 != 0);
        if !any_remaining {
            self.pending_external_unmaps.clear_and_free();
        }
    }

    fn table_bytes(&self, level: u8) -> usize {
        if self.v1_big_shift != 0 {
            let pde_shift = usize::from(self.v1_big_shift) + 10;
            if level == 0 {
                (1usize << (40 - pde_shift)) * 8
            } else {
                (1usize << (pde_shift - 12)) * 8
            }
        } else {
            PAGE_4K as usize
        }
    }

    /// A zeroed table at `level`, and for a directory its zeroed child array, allocated
    /// before the table enters `pages`; on any failure both go again.
    fn alloc_page(&mut self, level: u8) -> Option<usize> {
        // the index of every table fits its parent's u32 child slot
        if self.pages.len() >= u32::MAX as usize {
            return None;
        }
        let slots = self.child_slots(level);
        let bytes = self.table_bytes(level);
        let children = if slots == 0 {
            ptr::null_mut()
        } else {
            let children =
                unsafe { nv_rs_uvm_kvzalloc(slots * mem::size_of::<u32>()) }.cast::<u32>();
            if children.is_null() {
                return None;
            }
            children
        };
        let mut phys = 0u64;
        let mut cpu: *mut c_void = ptr::null_mut();
        if unsafe { nv_rs_uvm_alloc_pt_bytes_for_dev(self.dev, bytes, &mut phys, &mut cpu) } != 0 {
            free_children(children);
            return None;
        }
        let Some(idx) = self.pages.push(PtPage {
            phys,
            cpu,
            bytes,
            children,
            level,
        }) else {
            unsafe { nv_rs_uvm_free_pt_bytes_for_dev(self.dev, cpu, phys, bytes) };
            free_children(children);
            return None;
        };
        Some(idx)
    }

    fn init(&mut self, token: u64, gpu_id: Option<u32>) -> bool {
        if self.active && self.token == token {
            return true;
        }
        let raw_gpu_id = gpu_id.unwrap_or(0);
        let Ok(v1_shift) = v1_big_page_shift(raw_gpu_id) else {
            // Maxwell GPU without an active live engine: refuse to commit a non-v1 root.
            return false;
        };
        self.dev = unsafe { nv_rs_uvm_dev_get(raw_gpu_id) };
        self.v3 = v3_tables(raw_gpu_id);
        self.v1_big_shift = v1_shift;
        if let Some(root) = self.alloc_page(0) {
            self.token = token;
            self.pin_key = alloc_tree_pin_key();
            self.owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
            self.gpu_id = raw_gpu_id;
            self.gpu_incarnation = if gpu_id.is_some() {
                unsafe { rmapi_node::current_gpu_incarnation(raw_gpu_id) }
            } else {
                0
            };
            self.has_gpu_id = gpu_id.is_some();
            self.pending_tlb_flush = false;
            self.root_phys = self.pages.as_slice()[root].phys;
            self.active = true;
            true
        } else {
            if !self.dev.is_null() {
                unsafe { nv_rs_uvm_dev_put(self.dev) };
                self.dev = ptr::null_mut();
            }
            self.v1_big_shift = 0;
            false
        }
    }

    /// The PDE3 page for `va`: the root in version 2, and in version 3 the child of the PDE4 root that VA bit 56 picks.
    fn pde3(&self, va: u64) -> Option<usize> {
        if self.v3 {
            self.find_child(0, mmu_v3::va_indices_4k(va).0)
        } else {
            Some(0)
        }
    }

    /// [`Self::pde3`], made if it is not there yet.
    fn pde3_or_alloc(&mut self, va: u64) -> Option<usize> {
        if self.v3 {
            self.find_or_alloc_child(0, mmu_v3::va_indices_4k(va).0, 0)
        } else {
            Some(0)
        }
    }

    /// [`mmu_v2::dir_child_slots`], with the 512 entries a version 3 PDE3 has, or the
    /// 40-bit root PDE slot count for Maxwell MMU v1.
    fn child_slots(&self, level: u8) -> usize {
        if self.v1_big_shift != 0 {
            if level == 0 {
                1usize << (40 - (usize::from(self.v1_big_shift) + 10))
            } else {
                0
            }
        } else if self.v3 && level == 0 {
            512
        } else {
            mmu_v2::dir_child_slots(level)
        }
    }

    /// `(pde3, pde2, pde1, pde0, pte4k)`: PDE3 has 4 entries in version 2 and 512 in version 3.
    fn indices(&self, va: u64) -> (u16, u16, u16, u16, u16) {
        let (_, i3, i2, i1, i0, ip) = mmu_v3::va_indices_4k(va);
        (if self.v3 { i3 } else { i3 & 3 }, i2, i1, i0, ip)
    }

    fn pde(&self, phys: u64) -> u64 {
        if self.v3 {
            mmu_v3::make_single_pde(Some((phys, false)), false)
        } else {
            mmu_v2::make_single_pde(phys, false)
        }
    }

    fn destroy(&mut self) {
        let dev = self.dev;
        for page in self.pages.iter() {
            if !page.cpu.is_null() {
                unsafe { nv_rs_uvm_free_pt_bytes_for_dev(dev, page.cpu, page.phys, page.bytes) };
            }
            free_children(page.children);
        }
        self.pages.clear_and_free();
        if !dev.is_null() {
            unsafe { nv_rs_uvm_dev_put(dev) };
            self.dev = ptr::null_mut();
        }
        self.token = 0;
        self.pin_key = 0;
        self.gpu_id = 0;
        self.gpu_incarnation = 0;
        self.has_gpu_id = false;
        self.pending_tlb_flush = false;
        self.pending_external_unmaps.clear_and_free();
        self.external_unmap_overflow = false;
        self.root_phys = 0;
        self.v1_big_shift = 0;
        self.active = false;
        self.globals_mapped = false;
        self.keep_channel_mappings = false;
        self.hold = TreeHold::Normal;
    }

    /// The child-index array of directory `dir`; empty for a page table or an index past the
    /// tree.
    fn children(&self, dir: usize) -> &[u32] {
        match self.pages.as_slice().get(dir) {
            // `alloc_page` gave a directory `child_slots(level)` zeroed entries, kept until
            // `destroy`
            Some(page) if !page.children.is_null() => unsafe {
                slice::from_raw_parts(page.children, self.child_slots(page.level))
            },
            _ => &[],
        }
    }

    /// [`Self::children`], writable.
    fn children_mut(&mut self, dir: usize) -> &mut [u32] {
        match self.pages.as_slice().get(dir) {
            // as in `children`; `&mut self` keeps any other view of the array out
            Some(page) if !page.children.is_null() => unsafe {
                slice::from_raw_parts_mut(page.children, self.child_slots(page.level))
            },
            _ => &mut [],
        }
    }

    /// The table under `slot` of directory `parent`: one read of its child array, as stock's
    /// walk reads `dir->entries[index]` (580.178.04 try_get_ptes, uvm_mmu.c:1444).
    fn find_child(&self, parent: usize, slot: u16) -> Option<usize> {
        mmu_v2::dir_child(self.children(parent), slot, self.pages.len())
    }

    fn find_or_alloc_child(&mut self, parent: usize, slot: u16, level: u8) -> Option<usize> {
        if let Some(i) = self.find_child(parent, slot) {
            return Some(i);
        }
        // no table for a slot the directory does not have
        if usize::from(slot) >= self.children(parent).len() {
            return None;
        }
        let child = self.alloc_page(level)?;
        // the array is the parent's own allocation, which the push of the child into `pages`
        // did not move; `alloc_page` keeps every index below u32::MAX and the root is 0, so
        // this records it (uvm_mmu.c:1465). Were it refused, the table would stay unlinked in
        // `pages` until `destroy`.
        if !mmu_v2::set_dir_child(self.children_mut(parent), slot, child) {
            return None;
        }
        let slice = self.pages.as_slice();
        let child_phys = slice[child].phys;
        let parent_cpu = slice[parent].cpu;
        if level == 4 {
            // PDE0 entries are 16 bytes: low 8 B has IS_PDE (bit 0 = 0 for PDE),
            // upper 8 B points to the 4K PTE table. Clear low 8 B in case a 2M PTE
            // previously lived in this slot.
            let pde = self.pde(child_phys); // the small half is laid out as a single PDE
            let slot_off = u32::from(slot) * 16;
            unsafe {
                nv_rs_uvm_write64(parent_cpu, slot_off, 0);
                nv_rs_uvm_write64(parent_cpu, slot_off + 8, pde);
            }
        } else {
            let pde = self.pde(child_phys);
            unsafe { nv_rs_uvm_write64(parent_cpu, u32::from(slot) * 8, pde) };
        }
        Some(child)
    }

    /// Writes a 2 MiB huge-page PTE directly into PDE0 (depth 3, 16-byte slot:
    /// low 64 bits = PTE with VALID=1/IS_PDE=0, high 64 bits = 0), matching
    /// `uvm_pascal_mmu.c` `page_table_depth_pascal(UVM_PAGE_SIZE_2M) == 3`.
    fn write_pte_2m(&mut self, va: u64, pte: u64) -> HugeMapResult {
        if !self.active {
            return HugeMapResult::NoMemory;
        }
        if self.v1_big_shift != 0 {
            // Maxwell MMU v1 has no 2 MiB huge pages; fall back to 4 KiB small-PT entries.
            return HugeMapResult::HasSubtable;
        }
        let (i3, i2, i1, i0, _) = self.indices(va);
        let Some(p3) = self.pde3_or_alloc(va) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p2) = self.find_or_alloc_child(p3, i3, 1) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p1) = self.find_or_alloc_child(p2, i2, 2) else {
            return HugeMapResult::NoMemory;
        };
        let Some(p0) = self.find_or_alloc_child(p1, i1, 3) else {
            return HugeMapResult::NoMemory;
        };
        if self.find_child(p0, i0).is_some() {
            return HugeMapResult::HasSubtable;
        }
        let slot_off = u32::from(i0) * 16;
        let p0_cpu = self.pages.as_slice()[p0].cpu;
        #[cfg(not(nv_rs_edu_guest))]
        let pte = crate::gsp_route::ga10x_kind(self.gpu_id, pte);
        unsafe {
            nv_rs_uvm_write64(p0_cpu, slot_off, pte);
            nv_rs_uvm_write64(p0_cpu, slot_off + 8, 0);
        }
        HugeMapResult::Mapped
    }

    fn write_pte_4k(&mut self, va: u64, pte: u64) -> bool {
        if !self.active {
            return false;
        }
        let (i3, i2, i1, i0, ip) = self.indices(va);
        let Some(p3) = self.pde3_or_alloc(va) else {
            return false;
        };
        let Some(p2) = self.find_or_alloc_child(p3, i3, 1) else {
            return false;
        };
        let Some(p1) = self.find_or_alloc_child(p2, i2, 2) else {
            return false;
        };
        let Some(p0) = self.find_or_alloc_child(p1, i1, 3) else {
            return false;
        };
        let Some(pt) = self.find_or_alloc_child(p0, i0, 4) else {
            return false;
        };
        let pt_cpu = self.pages.as_slice()[pt].cpu;
        #[cfg(not(nv_rs_edu_guest))]
        let pte = crate::gsp_route::ga10x_kind(self.gpu_id, pte);
        unsafe { nv_rs_uvm_write64(pt_cpu, u32::from(ip) * 8, pte) };
        true
    }

    fn find_or_alloc_v1_small_pt(&mut self, pde_idx: u16) -> Option<usize> {
        if let Some(i) = self.find_child(0, pde_idx) {
            return Some(i);
        }
        if usize::from(pde_idx) >= self.children(0).len() {
            return None;
        }
        let child = self.alloc_page(4)?;
        if !mmu_v2::set_dir_child(self.children_mut(0), pde_idx, child) {
            return None;
        }
        let slice = self.pages.as_slice();
        let child_phys = slice[child].phys;
        let root_cpu = slice[0].cpu;
        let root_bytes = slice[0].bytes;
        let pde = mmu_v1::encode_pde_multi(mmu_v1::PdeMultiParams {
            aperture_big: mmu_v1::PdeAperture::Invalid,
            size: mmu_v1::PdeSize::Full,
            addr_big: 0,
            vol_big: false,
            aperture_small: mmu_v1::PdeAperture::SysMemCoh,
            vol_small: true,
            addr_small: child_phys,
        });
        unsafe { nv_rs_uvm_write64_in(root_cpu, root_bytes, u32::from(pde_idx) * 8, pde) };
        Some(child)
    }

    fn write_pte_4k_v1(&mut self, va: u64, pte: u64) -> bool {
        if !self.active || self.v1_big_shift == 0 {
            return false;
        }
        let Ok(walk) = mmu_v1::walk_va(va, self.v1_big_shift) else {
            return false;
        };
        let Some(pt) = self.find_or_alloc_v1_small_pt(walk.pde_index as u16) else {
            return false;
        };
        let page = &self.pages.as_slice()[pt];
        unsafe { nv_rs_uvm_write64_in(page.cpu, page.bytes, walk.small_pte_index * 8, pte) };
        true
    }

    fn encode_pte_4k_kind(
        &self,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> u64 {
        if self.v1_big_shift != 0 {
            return mmu_v1::encode_pte(mmu_v1::PteParams {
                valid: true,
                privilege: false,
                read_only: prot == Protection::ReadOnly,
                encrypted: false,
                phys_addr: phys,
                peer_id: 0,
                volatile: !cached,
                aperture: if is_video {
                    mmu_v1::PteAperture::VideoMemory
                } else {
                    mmu_v1::PteAperture::SysMemCoh
                },
                lock: false,
                kind: kind as u8,
                comptagline: 0,
                read_disable: false,
                write_disable: prot == Protection::ReadOnly,
            });
        }
        let pte = mmu_v2::make_pte_4k_kind(phys, is_video, prot, cached, kind);
        #[cfg(not(nv_rs_edu_guest))]
        let pte = crate::gsp_route::ga10x_kind(self.gpu_id, pte);
        pte
    }

    fn read_pte_4k_raw(&self, va: u64) -> Option<u64> {
        if !self.active {
            return None;
        }
        if self.v1_big_shift != 0 {
            let walk = mmu_v1::walk_va(va, self.v1_big_shift).ok()?;
            let pt = self.find_child(0, walk.pde_index as u16)?;
            let page = &self.pages.as_slice()[pt];
            let byte_off = (walk.small_pte_index as usize).checked_mul(8)?;
            if page.cpu.is_null() || byte_off.checked_add(8)? > page.bytes {
                return None;
            }
            return Some(unsafe { ptr::read_volatile(page.cpu.cast::<u8>().add(byte_off).cast::<u64>()) });
        }
        let (i3, i2, i1, i0, ip) = self.indices(va);
        let p2 = self.pde3(va).and_then(|p3| self.find_child(p3, i3))?;
        let p1 = self.find_child(p2, i2)?;
        let p0 = self.find_child(p1, i1)?;
        let pt = self.find_child(p0, i0)?;
        let page = &self.pages.as_slice()[pt];
        let byte_off = usize::from(ip) * 8;
        if page.cpu.is_null() || byte_off + 8 > page.bytes {
            return None;
        }
        Some(unsafe { ptr::read_volatile(page.cpu.cast::<u8>().add(byte_off).cast::<u64>()) })
    }

    fn has_matching_2m_pte(&self, va: u64, phys: u64) -> bool {
        if !self.active || self.v1_big_shift != 0 {
            return false;
        }
        if (va & (PAGE_2M - 1)) != (phys & (PAGE_2M - 1)) {
            return false;
        }
        let (i3, i2, i1, i0, _) = self.indices(va);
        let Some(p2) = self.pde3(va).and_then(|p3| self.find_child(p3, i3)) else {
            return false;
        };
        let Some(p1) = self.find_child(p2, i2) else {
            return false;
        };
        let Some(p0) = self.find_child(p1, i1) else {
            return false;
        };
        if self.find_child(p0, i0).is_some() {
            return false;
        }
        let page = &self.pages.as_slice()[p0];
        let byte_off = usize::from(i0) * 16;
        if page.cpu.is_null() || byte_off + 8 > page.bytes {
            return false;
        }
        let low = unsafe { ptr::read_volatile(page.cpu.cast::<u8>().add(byte_off).cast::<u64>()) };
        let expected = mmu_v2::make_pte_4k_kind(
            phys & !(PAGE_2M - 1),
            false,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
        );
        #[cfg(not(nv_rs_edu_guest))]
        let expected = crate::gsp_route::ga10x_kind(self.gpu_id, expected);
        low == expected
    }

    fn restore_pte_4k_raw(&self, va: u64, raw_pte: u64) {
        if !self.active {
            return;
        }
        if self.v1_big_shift != 0 {
            if let Ok(walk) = mmu_v1::walk_va(va, self.v1_big_shift) {
                if let Some(pt) = self.find_child(0, walk.pde_index as u16) {
                    let page = &self.pages.as_slice()[pt];
                    unsafe {
                        nv_rs_uvm_write64_in(page.cpu, page.bytes, walk.small_pte_index * 8, raw_pte)
                    };
                }
            }
            return;
        }
        let (i3, i2, i1, i0, ip) = self.indices(va);
        if let Some(p2) = self.pde3(va).and_then(|p3| self.find_child(p3, i3)) {
            if let Some(p1) = self.find_child(p2, i2) {
                if let Some(p0) = self.find_child(p1, i1) {
                    if let Some(pt) = self.find_child(p0, i0) {
                        let pt_cpu = self.pages.as_slice()[pt].cpu;
                        unsafe { nv_rs_uvm_write64(pt_cpu, u32::from(ip) * 8, raw_pte) };
                    }
                }
            }
        }
    }

    fn map_page_4k_kind(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> bool {
        if self.v1_big_shift != 0 {
            let pte = mmu_v1::encode_pte(mmu_v1::PteParams {
                valid: true,
                privilege: false,
                read_only: prot == Protection::ReadOnly,
                encrypted: false,
                phys_addr: phys,
                peer_id: 0,
                volatile: !cached,
                aperture: if is_video {
                    mmu_v1::PteAperture::VideoMemory
                } else {
                    mmu_v1::PteAperture::SysMemCoh
                },
                lock: false,
                kind: kind as u8,
                comptagline: 0,
                read_disable: false,
                write_disable: prot == Protection::ReadOnly,
            });
            return self.write_pte_4k_v1(va, pte);
        }
        self.write_pte_4k(
            va,
            mmu_v2::make_pte_4k_kind(phys, is_video, prot, cached, kind),
        )
    }

    fn map_page_4k(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
    ) -> bool {
        self.map_page_4k_kind(va, phys, is_video, prot, cached, mmu_v2::PTE_KIND_PITCH)
    }

    fn map_sked_reflected_4k(&mut self, va: u64) -> bool {
        if self.v1_big_shift != 0 {
            return self.write_pte_4k_v1(va, uvm_mmu_v1::make_sked_reflected_pte());
        }
        self.write_pte_4k(va, mmu_v2::make_sked_reflected_pte())
    }

    fn unmap_page_4k(&self, va: u64) {
        if !self.active {
            return;
        }
        if self.v1_big_shift != 0 {
            if let Ok(walk) = mmu_v1::walk_va(va, self.v1_big_shift) {
                if let Some(pt) = self.find_child(0, walk.pde_index as u16) {
                    let page = &self.pages.as_slice()[pt];
                    unsafe {
                        nv_rs_uvm_write64_in(page.cpu, page.bytes, walk.small_pte_index * 8, 0)
                    };
                }
            }
            return;
        }
        let (i3, i2, i1, i0, ip) = self.indices(va);
        if let Some(p2) = self.pde3(va).and_then(|p3| self.find_child(p3, i3)) {
            if let Some(p1) = self.find_child(p2, i2) {
                if let Some(p0) = self.find_child(p1, i1) {
                    if let Some(pt) = self.find_child(p0, i0) {
                        let pt_cpu = self.pages.as_slice()[pt].cpu;
                        unsafe { nv_rs_uvm_write64(pt_cpu, u32::from(ip) * 8, 0) };
                    }
                }
            }
        }
    }

    fn unmap_range(&self, base: u64, length: u64) {
        if !self.active {
            return;
        }
        if self.v1_big_shift != 0 {
            let mut cur = 0u64;
            while cur < length {
                self.unmap_page_4k(base + cur);
                cur += PAGE_4K;
            }
            return;
        }
        let slice = self.pages.as_slice();
        let mut cur = 0u64;
        while cur < length {
            let va = base + cur;
            if (va & (PAGE_2M - 1)) == 0 && (length - cur) >= PAGE_2M {
                let (i3, i2, i1, i0, _) = self.indices(va);
                if let Some(p2) = self.pde3(va).and_then(|p3| self.find_child(p3, i3)) {
                    if let Some(p1) = self.find_child(p2, i2) {
                        if let Some(p0) = self.find_child(p1, i1) {
                            if let Some(pt) = self.find_child(p0, i0) {
                                let pt_cpu = slice[pt].cpu;
                                for ip in 0..512u32 {
                                    unsafe { nv_rs_uvm_write64(pt_cpu, ip * 8, 0) };
                                }
                            } else {
                                let slot_off = u32::from(i0) * 16;
                                let p0_cpu = slice[p0].cpu;
                                unsafe {
                                    nv_rs_uvm_write64(p0_cpu, slot_off, 0);
                                    nv_rs_uvm_write64(p0_cpu, slot_off + 8, 0);
                                }
                            }
                        }
                    }
                }
                cur += PAGE_2M;
            } else {
                self.unmap_page_4k(va);
                cur += PAGE_4K;
            }
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn v3_tables(gpu_id: u32) -> bool {
    crate::gsp_route::mmu_v3(gpu_id)
}
#[cfg(nv_rs_edu_guest)]
fn v3_tables(_gpu_id: u32) -> bool {
    false
}

#[cfg(not(nv_rs_edu_guest))]
fn v1_big_page_shift(gpu_id: u32) -> Result<u8, ()> {
    rmapi_node::maxwell_mmu_v1_layout(gpu_id)
}
#[cfg(nv_rs_edu_guest)]
fn v1_big_page_shift(_gpu_id: u32) -> Result<u8, ()> {
    Ok(0)
}

static mut PAGE_TREES: KernelVec<SysmemPageTree> = KernelVec::new();
static NEXT_TREE_PIN_KEY: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(1);
static HAS_KEPT_TREES: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

fn alloc_tree_pin_key() -> u64 {
    core_alloc_tree_pin_key(&NEXT_TREE_PIN_KEY)
}

/// Lock-free hint checked by `rmapi_node` when a GPU confirms quiescence so the UVM deferred
/// drain worker is only woken when at least one `TreeHold::Kept` page tree exists.
pub(crate) fn has_kept_trees() -> bool {
    HAS_KEPT_TREES.load(core::sync::atomic::Ordering::Acquire)
}

/// Owner of a kept page tree or semaphore pool once its file is gone (`nv_rs_uvm_file_release`): no file has this
/// address, so nothing a later file does finds or reuses them.
const KEPT_OWNER: usize = usize::MAX;

fn mark_tree_kept(tree: &mut SysmemPageTree) {
    tree.token = 0;
    tree.hold = TreeHold::Kept;
    HAS_KEPT_TREES.store(true, core::sync::atomic::Ordering::Release);
    if tree.has_gpu_id
        && tree.gpu_incarnation != 0
        && unsafe {
            rmapi_node::is_gpu_confirmed_quiesced_locked(tree.gpu_id, tree.gpu_incarnation)
        }
    {
        unsafe { nv_rs_uvm_schedule_deferred_drain() };
    }
}

/// A tree that a mapping made for every GPU VA space of `owner` at once goes into, and its rollback comes out of: not a
/// kept one, which the GPU may still walk as it was kept (`TreeHold::takes_new_mappings`).
fn takes_owner_mappings(tree: &SysmemPageTree, owner: usize) -> bool {
    tree.active && tree.owner == owner && tree.hold.takes_new_mappings()
}

fn find_tree_mut(token: u64) -> Option<&'static mut SysmemPageTree> {
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    trees.iter_mut().find(|t| t.active && t.token == token)
}

fn find_tree(token: u64) -> Option<&'static SysmemPageTree> {
    let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
    trees.iter().find(|t| t.active && t.token == token)
}

#[inline(never)]
unsafe fn flush_tree_tlb(tree: &SysmemPageTree) -> bool {
    if tree.has_gpu_id {
        unsafe {
            rmapi_node::flush_gpu_tlb_for_incarnation(
                tree.gpu_id,
                tree.gpu_incarnation,
                tree.root_phys,
            )
        }
    } else {
        unsafe { rmapi_node::flush_all_gpu_tlbs(tree.root_phys) }
    }
}

#[inline(never)]
unsafe fn flush_tree_tlb_trylock(tree: &SysmemPageTree) -> bool {
    if tree.has_gpu_id {
        unsafe {
            rmapi_node::flush_gpu_tlb_for_incarnation_trylock(
                tree.gpu_id,
                tree.gpu_incarnation,
                tree.root_phys,
            )
        }
    } else {
        unsafe { rmapi_node::flush_all_gpu_tlbs_trylock(tree.root_phys) }
    }
}

/// UVM peer mapping into a GA10x pair's BAR1 window: system-memory-aperture PTEs to the owner's BAR1 bus address,
/// uncached, without atomics (PCIe), pitch kind; 2 MiB PTEs where the VA, the bus address and the length allow (as
/// nvdriver's own video-memory path and NVIDIA's UVM for external memory), 4 KiB at the edges. With 4 KiB tables for
/// 20 GiB of peer memory the V100's stores into it ran at a quarter of the speed.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn map_peer_bar1(
    tree: &mut SysmemPageTree,
    base: u64,
    bus: u64,
    length: u64,
    attributes: &MappingAttributes,
) -> (NvStatus, bool) {
    let (p, _) =
        mmu_v2::decode_external_attrs(attributes.mapping_type, attributes.caching_type, false);
    let p = if matches!(p, Protection::ReadWriteAtomic) {
        Protection::ReadWrite
    } else {
        p
    };
    let mut cur = 0u64;
    while cur < length {
        if (base + cur) & (PAGE_2M - 1) == 0
            && (bus + cur) & (PAGE_2M - 1) == 0
            && length - cur >= PAGE_2M
        {
            // Peer BAR1 is PCIe MMIO: use SYSTEM_NON_COHERENT_MEMORY (aperture=3) so SM reads
            // do not issue coherent snoops that stall/return 0xFFFFFFFF (#522).
            let pte = mmu_v2::make_pte_sys_non_coherent_4k_kind(
                bus + cur,
                p,
                false,
                mmu_v2::PTE_KIND_PITCH,
            );
            match tree.write_pte_2m(base + cur, pte) {
                HugeMapResult::Mapped => {
                    cur += PAGE_2M;
                    continue;
                }
                HugeMapResult::NoMemory => {
                    let rollback_ok = if cur > 0 {
                        tree.unmap_range(base, cur);
                        unsafe { flush_tree_tlb(tree) }
                    } else {
                        true
                    };
                    return (status::NO_MEMORY, rollback_ok);
                }
                HugeMapResult::HasSubtable => {}
            }
        }
        let mapped = if tree.v1_big_shift != 0 {
            let pte = mmu_v1::encode_pte(mmu_v1::PteParams {
                valid: true,
                privilege: false,
                read_only: p == Protection::ReadOnly,
                encrypted: false,
                phys_addr: bus + cur,
                peer_id: 0,
                volatile: true,
                aperture: mmu_v1::PteAperture::SysMemNcoh,
                lock: false,
                kind: mmu_v1::NV_MMU_PTE_KIND_PITCH,
                comptagline: 0,
                read_disable: false,
                write_disable: p == Protection::ReadOnly,
            });
            tree.write_pte_4k_v1(base + cur, pte)
        } else {
            let pte = mmu_v2::make_pte_sys_non_coherent_4k_kind(
                bus + cur,
                p,
                false,
                mmu_v2::PTE_KIND_PITCH,
            );
            tree.write_pte_4k(base + cur, pte)
        };
        if !mapped {
            let rollback_ok = if cur > 0 {
                tree.unmap_range(base, cur);
                unsafe { flush_tree_tlb(tree) }
            } else {
                true
            };
            return (status::NO_MEMORY, rollback_ok);
        }
        cur += PAGE_4K;
    }
    if !unsafe { flush_tree_tlb(tree) } {
        tree.unmap_range(base, length);
        let rollback_ok = unsafe { flush_tree_tlb(tree) };
        return (NvStatus(0x65), rollback_ok);
    }
    (status::OK, true)
}

/// Maps all 4 KiB pages of the 3 global GR circular buffers into `tree`.
/// On OOM, unmaps every page mapped during this attempt and returns `false` so
/// the caller can fail the bind while leaving `tree.globals_mapped = false` for retry.
#[inline(never)]
fn map_global_ctx_buffers(tree: &mut SysmemPageTree, globals: &[(u64, u64, u64); 3]) -> bool {
    for (buf_idx, &(va, phys, size)) in globals.iter().enumerate() {
        if va != 0 && phys != 0 && size != 0 {
            let pages = size / PAGE_4K;
            for i in 0..pages {
                if !tree.map_page_4k(
                    va + i * PAGE_4K,
                    phys + i * PAGE_4K,
                    true,
                    Protection::ReadWriteAtomic,
                    true,
                ) {
                    for j in 0..i {
                        tree.unmap_page_4k(va + j * PAGE_4K);
                    }
                    for &(prev_va, prev_phys, prev_size) in &globals[..buf_idx] {
                        if prev_va != 0 && prev_phys != 0 && prev_size != 0 {
                            for j in 0..(prev_size / PAGE_4K) {
                                tree.unmap_page_4k(prev_va + j * PAGE_4K);
                            }
                        }
                    }
                    return false;
                }
            }
        }
    }
    true
}

fn alloc_tree(token: u64, gpu_id: Option<u32>) -> Result<&'static mut SysmemPageTree, NvStatus> {
    let raw_gpu_id = gpu_id.unwrap_or(0);
    let has_gpu_id = gpu_id.is_some();
    let req_v1_shift = v1_big_page_shift(raw_gpu_id).map_err(|()| status::INVALID_STATE)?;
    let current_owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    if let Some(pos) = trees.iter().position(|t| t.active && t.token == token) {
        let existing = &mut trees.as_mut_slice()[pos];
        if existing.has_gpu_id != has_gpu_id
            || existing.gpu_id != raw_gpu_id
            || existing.v1_big_shift != req_v1_shift
            || (existing.owner != 0 && current_owner != 0 && existing.owner != current_owner)
        {
            return Err(status::INVALID_ARGUMENT);
        }
        return Ok(existing);
    }
    let pos = if let Some(pos) = trees.iter().position(|t| !t.active) {
        pos
    } else {
        trees.push(SysmemPageTree::new()).ok_or(status::NO_MEMORY)?
    };
    let slice = trees.as_mut_slice();
    if slice[pos].init(token, gpu_id) {
        Ok(&mut slice[pos])
    } else {
        Err(status::NO_MEMORY)
    }
}

#[derive(Clone, Copy)]
struct SemPool {
    active: bool,
    retained: bool,
    owner: usize,
    base: u64,
    length: u64,
    /// Bitmask of `PAGE_TREES` indices (< 64) that have mapped this pool (or failed rollback
    /// unmap) and have not yet confirmed unmap/retirement, so detached kept trees that never
    /// mapped a later pool never retain its backing.
    mapped_tree_mask: u64,
    /// Set ONLY if pushing an exact `tree_idx >= 64` entry into `overflow_mapped` hit OOM.
    mapped_tree_overflow_oom: bool,
    /// Bitmask of `PAGE_TREES` indices (< 64) still owing unmap/invalidation or retirement
    /// confirmation before this pool's backing pages may be freed.
    pending_tree_mask: u64,
    /// Set ONLY if pushing an exact `tree_idx >= 64` entry into `overflow_pending` hit OOM.
    pending_tree_overflow_oom: bool,
}

impl SemPool {
    const fn empty() -> Self {
        Self {
            active: false,
            retained: false,
            owner: 0,
            base: 0,
            length: 0,
            mapped_tree_mask: 0,
            mapped_tree_overflow_oom: false,
            pending_tree_mask: 0,
            pending_tree_overflow_oom: false,
        }
    }
}

/// Exact `(pool_idx, tree_idx)` pending record for `PAGE_TREES` indices `>= 64` so high tree
/// indices never alias one another when looking up or confirming retained semaphore pools.
#[derive(Clone, Copy)]
struct SemPoolPendingTree {
    pool: u32,
    tree_idx: u32,
}

impl SemPoolPendingTree {
    const EMPTY: Self = Self {
        pool: u32::MAX,
        tree_idx: 0,
    };
}

#[derive(Clone, Copy)]
struct SemPage {
    cpu: *mut c_void,
    pool: u32,
    index: u32,
}

impl SemPage {
    const fn empty() -> Self {
        Self {
            cpu: ptr::null_mut(),
            pool: u32::MAX,
            index: 0,
        }
    }
}

struct SemaphorePoolTable {
    pools: KernelVec<SemPool>,
    pages: KernelVec<SemPage>,
    overflow_mapped: KernelVec<SemPoolPendingTree>,
    overflow_pending: KernelVec<SemPoolPendingTree>,
}

impl SemaphorePoolTable {
    const fn new() -> Self {
        Self {
            pools: KernelVec::new(),
            pages: KernelVec::new(),
            overflow_mapped: KernelVec::new(),
            overflow_pending: KernelVec::new(),
        }
    }

    fn find_live_pool(&self, owner: usize, base: u64) -> Option<usize> {
        self.pools
            .iter()
            .position(|p| p.active && !p.retained && p.owner == owner && p.base == base)
    }

    fn has_mapped_tree(&self, pool_idx: usize, tree_idx: usize) -> bool {
        let pool = &self.pools.as_slice()[pool_idx];
        if tree_idx < 64 {
            (pool.mapped_tree_mask & (1u64 << tree_idx)) != 0
        } else if pool.mapped_tree_overflow_oom {
            true
        } else {
            let pid = pool_idx as u32;
            let tid = tree_idx as u32;
            self.overflow_mapped
                .iter()
                .any(|e| e.pool == pid && e.tree_idx == tid)
        }
    }

    fn record_mapped_tree(&mut self, pool_idx: usize, tree_idx: usize) {
        if tree_idx < 64 {
            self.pools.as_mut_slice()[pool_idx].mapped_tree_mask |= 1u64 << tree_idx;
            return;
        }
        let pid = pool_idx as u32;
        let tid = tree_idx as u32;
        if self
            .overflow_mapped
            .iter()
            .any(|e| e.pool == pid && e.tree_idx == tid)
        {
            return;
        }
        if let Some(empty_slot) = self
            .overflow_mapped
            .iter_mut()
            .find(|e| e.pool == u32::MAX)
        {
            *empty_slot = SemPoolPendingTree {
                pool: pid,
                tree_idx: tid,
            };
            return;
        }
        if self
            .overflow_mapped
            .push(SemPoolPendingTree {
                pool: pid,
                tree_idx: tid,
            })
            .is_none()
        {
            self.pools.as_mut_slice()[pool_idx].mapped_tree_overflow_oom = true;
        }
    }

    fn has_exact_pending_tree(&self, pool_idx: usize, tree_idx: usize) -> bool {
        let pool = &self.pools.as_slice()[pool_idx];
        if tree_idx < 64 {
            (pool.pending_tree_mask & (1u64 << tree_idx)) != 0
        } else {
            let pid = pool_idx as u32;
            let tid = tree_idx as u32;
            self.overflow_pending
                .iter()
                .any(|e| e.pool == pid && e.tree_idx == tid)
        }
    }

    fn has_any_pending(&self, pool_idx: usize) -> bool {
        let pool = &self.pools.as_slice()[pool_idx];
        if pool.pending_tree_mask != 0 || pool.pending_tree_overflow_oom {
            return true;
        }
        let pid = pool_idx as u32;
        self.overflow_pending.iter().any(|e| e.pool == pid)
    }

    /// Finds the pool to unmap on `tree_idx`:
    /// 1. Exact retained pool matching `(owner, base)` with `has_exact_pending_tree(idx, tree_idx)`
    ///    (never aliasing distinct high tree indices `>= 64`).
    /// 2. Live pool at `(owner, base)`.
    /// 3. OOM-only fallback for `tree_idx >= 64` when no live pool exists and
    ///    `pending_tree_overflow_oom` was set.
    fn find_unmap_pool(&self, owner: usize, base: u64, tree_idx: usize) -> Option<usize> {
        if let Some(idx) = self.pools.iter().enumerate().position(|(idx, p)| {
            p.active
                && p.retained
                && p.owner == owner
                && p.base == base
                && self.has_exact_pending_tree(idx, tree_idx)
        }) {
            return Some(idx);
        }
        if let Some(idx) = self.find_live_pool(owner, base) {
            return Some(idx);
        }
        if tree_idx >= 64 {
            return self.pools.iter().position(|p| {
                p.active
                    && p.retained
                    && p.owner == owner
                    && p.base == base
                    && p.pending_tree_overflow_oom
            });
        }
        None
    }

    fn alloc(&mut self, owner: usize, base: u64, length: u64) -> NvStatus {
        let count = (length / PAGE_4K) as usize;
        if count == 0 || count > u32::MAX as usize {
            return status::INVALID_ARGUMENT;
        }
        let pool_idx = if let Some(idx) = self.pools.iter().position(|p| !p.active) {
            idx
        } else {
            let Some(idx) = self.pools.push(SemPool::empty()) else {
                return status::NO_MEMORY;
            };
            idx
        };
        let pool_id = pool_idx as u32;
        let mut search = 0usize;
        for allocated in 0..count {
            let mut _phys = 0u64;
            let mut cpu: *mut c_void = ptr::null_mut();
            if unsafe { nv_rs_uvm_alloc_pt_page(&mut _phys, &mut cpu) } != 0 {
                self.free_pool_pages(pool_id);
                return status::NO_MEMORY;
            }
            let entry = SemPage {
                cpu,
                pool: pool_id,
                index: allocated as u32,
            };
            let existing_len = self.pages.len();
            let mut placed = false;
            if search < existing_len {
                let slice = self.pages.as_mut_slice();
                while search < existing_len {
                    if slice[search].pool == u32::MAX {
                        slice[search] = entry;
                        search += 1;
                        placed = true;
                        break;
                    }
                    search += 1;
                }
            }
            if !placed {
                if self.pages.push(entry).is_none() {
                    unsafe { nv_rs_uvm_free_pt_page(cpu) };
                    self.free_pool_pages(pool_id);
                    return status::NO_MEMORY;
                }
                search = self.pages.len();
            }
        }
        self.pools.as_mut_slice()[pool_idx] = SemPool {
            active: true,
            retained: false,
            owner,
            base,
            length,
            mapped_tree_mask: 0,
            mapped_tree_overflow_oom: false,
            pending_tree_mask: 0,
            pending_tree_overflow_oom: false,
        };
        status::OK
    }

    fn free_pool_pages(&mut self, pool_idx: u32) {
        for slot in self.pages.iter_mut() {
            if slot.pool == pool_idx {
                if !slot.cpu.is_null() {
                    unsafe { nv_rs_uvm_free_pt_page(slot.cpu) };
                }
                *slot = SemPage::empty();
            }
        }
    }

    fn clear_overflow_for_pool(&mut self, pool_idx: usize) {
        let pid = pool_idx as u32;
        for slot in self.overflow_mapped.iter_mut() {
            if slot.pool == pid {
                *slot = SemPoolPendingTree::EMPTY;
            }
        }
        for slot in self.overflow_pending.iter_mut() {
            if slot.pool == pid {
                *slot = SemPoolPendingTree::EMPTY;
            }
        }
    }

    fn free_slot(&mut self, pool_idx: usize) {
        self.free_pool_pages(pool_idx as u32);
        self.clear_overflow_for_pool(pool_idx);
        self.pools.as_mut_slice()[pool_idx] = SemPool::empty();
    }

    fn record_pending_tree(&mut self, pool_idx: usize, tree_idx: usize) {
        if tree_idx < 64 {
            self.pools.as_mut_slice()[pool_idx].pending_tree_mask |= 1u64 << tree_idx;
            return;
        }
        let pid = pool_idx as u32;
        let tid = tree_idx as u32;
        if self
            .overflow_pending
            .iter()
            .any(|e| e.pool == pid && e.tree_idx == tid)
        {
            return;
        }
        if let Some(empty_slot) = self
            .overflow_pending
            .iter_mut()
            .find(|e| e.pool == u32::MAX)
        {
            *empty_slot = SemPoolPendingTree {
                pool: pid,
                tree_idx: tid,
            };
            return;
        }
        if self
            .overflow_pending
            .push(SemPoolPendingTree {
                pool: pid,
                tree_idx: tid,
            })
            .is_none()
        {
            self.pools.as_mut_slice()[pool_idx].pending_tree_overflow_oom = true;
        }
    }

    fn record_pending_tree_for_live_owner_pools(&mut self, owner: usize, tree_idx: usize) {
        for pool_idx in 0..self.pools.len() {
            let is_live_owner = {
                let pool = &self.pools.as_slice()[pool_idx];
                pool.active && !pool.retained && pool.owner == owner
            };
            if is_live_owner
                && (self.has_mapped_tree(pool_idx, tree_idx)
                    || self.has_exact_pending_tree(pool_idx, tree_idx)
                    || (tree_idx >= 64 && self.pools.as_slice()[pool_idx].pending_tree_overflow_oom))
            {
                self.record_pending_tree(pool_idx, tree_idx);
            }
        }
    }

    /// Clears `tree_idx` from `pool_idx`'s pending and mapped sets without freeing the pool yet.
    fn clear_pending_tree(
        &mut self,
        pool_idx: usize,
        tree_idx: usize,
        any_other_owner_tree_ge_64: bool,
    ) {
        if tree_idx < 64 {
            let pool = &mut self.pools.as_mut_slice()[pool_idx];
            pool.pending_tree_mask &= !(1u64 << tree_idx);
            pool.mapped_tree_mask &= !(1u64 << tree_idx);
        } else {
            let pid = pool_idx as u32;
            let tid = tree_idx as u32;
            for slot in self.overflow_pending.iter_mut() {
                if slot.pool == pid && slot.tree_idx == tid {
                    *slot = SemPoolPendingTree::EMPTY;
                }
            }
            for slot in self.overflow_mapped.iter_mut() {
                if slot.pool == pid && slot.tree_idx == tid {
                    *slot = SemPoolPendingTree::EMPTY;
                }
            }
            if !any_other_owner_tree_ge_64 {
                let pool = &mut self.pools.as_mut_slice()[pool_idx];
                pool.pending_tree_overflow_oom = false;
                pool.mapped_tree_overflow_oom = false;
            }
        }
    }

    /// Records confirmed `semaphore_pool_unmap_user` + TLB invalidation on `tree_idx`, freeing
    /// a retained pool as soon as no pending tree remains.
    fn confirm_unmap_on_tree(
        &mut self,
        pool_idx: usize,
        tree_idx: usize,
        any_other_owner_tree_ge_64: bool,
    ) {
        self.clear_pending_tree(pool_idx, tree_idx, any_other_owner_tree_ge_64);
        let retained = self.pools.as_slice()[pool_idx].retained;
        if retained && !self.has_any_pending(pool_idx) {
            self.free_slot(pool_idx);
        }
    }

    /// Clears `tree_idx` from every pool once that tree is destroyed/retired, freeing any
    /// retained pool whose last pending tree just retired.
    fn confirm_tree_retired(&mut self, tree_idx: usize, any_active_ge_64: bool) {
        if tree_idx >= 64 {
            let tid = tree_idx as u32;
            for slot in self.overflow_pending.iter_mut() {
                if slot.pool != u32::MAX && slot.tree_idx == tid {
                    *slot = SemPoolPendingTree::EMPTY;
                }
            }
            for slot in self.overflow_mapped.iter_mut() {
                if slot.pool != u32::MAX && slot.tree_idx == tid {
                    *slot = SemPoolPendingTree::EMPTY;
                }
            }
        }
        for pool_idx in 0..self.pools.len() {
            if !self.pools.as_slice()[pool_idx].active {
                continue;
            }
            if tree_idx < 64 {
                let pool = &mut self.pools.as_mut_slice()[pool_idx];
                pool.pending_tree_mask &= !(1u64 << tree_idx);
                pool.mapped_tree_mask &= !(1u64 << tree_idx);
            }
            if !any_active_ge_64 {
                let pool = &mut self.pools.as_mut_slice()[pool_idx];
                pool.pending_tree_overflow_oom = false;
                pool.mapped_tree_overflow_oom = false;
            }
            let retained = self.pools.as_slice()[pool_idx].retained;
            if retained && !self.has_any_pending(pool_idx) {
                self.free_slot(pool_idx);
            }
        }
    }

    /// Finalizes any remaining pools owned by a closing `UvmFile`: frees pools with no remaining
    /// pending/kept trees, and rebinds surviving retained pools to `KEPT_OWNER` while keeping
    /// their exact pending kept-tree indices so GPU quiescence reclaims them automatically.
    fn finish_owner_release(&mut self, owner: usize) {
        for pool_idx in 0..self.pools.len() {
            let matches = {
                let pool = &self.pools.as_slice()[pool_idx];
                pool.active && pool.owner == owner
            };
            if !matches {
                continue;
            }
            if !self.has_any_pending(pool_idx) {
                self.free_slot(pool_idx);
            } else {
                let pool = &mut self.pools.as_mut_slice()[pool_idx];
                pool.retained = true;
                pool.owner = KEPT_OWNER;
            }
        }
    }

    fn destroy_all(&mut self) {
        for slot in self.pages.iter() {
            if !slot.cpu.is_null() {
                unsafe { nv_rs_uvm_free_pt_page(slot.cpu) };
            }
        }
        self.pages.clear_and_free();
        self.overflow_mapped.clear_and_free();
        self.overflow_pending.clear_and_free();
        self.pools.clear_and_free();
    }
}

static mut SEM_POOLS: SemaphorePoolTable = SemaphorePoolTable::new();
static mut CURRENT_MMAP_VMA: *mut c_void = ptr::null_mut();
static mut CURRENT_UVM_FILE: usize = 0;

fn valid(file: *mut UvmFile) -> bool {
    !file.is_null() && (file as usize).is_multiple_of(mem::align_of::<UvmFile>())
}

/// Per-ioctl output shared with the C logging adapter. Stage is a static C string.
#[repr(C)]
#[derive(Default)]
pub struct ExternalMapDiagnostic {
    stage: *const c_char,
    gpu_minor: i32,
    mapped_bytes: u64,
}

/// Kernel UVM backend bridging `va_space::KernelFile` to the 5-level GV100 sysmem page tree
/// and the RM API node.
#[derive(Default)]
struct KernelUvmBackend {
    diagnostic: ExternalMapDiagnostic,
    tlb_invalidate_failed: bool,
}

impl Backend for KernelUvmBackend {
    fn retain_gpu(
        &mut self,
        uuid: &[u8; 16],
        rm: &RmUserObject,
    ) -> Result<Result<GpuProperties, NvStatus>, Unavailable> {
        if rm.control_fd >= 0 && rm.client != 0 && rm.object != 0 {
            let st =
                unsafe { rmapi_node::uvm_may_use_rm_object(rm.control_fd, rm.client, rm.object) };
            if st != status::OK {
                return Ok(Err(st));
            }
        }
        let Some((minor, _)) = (unsafe { rmapi_node::lookup_gpu_by_uuid(uuid) }) else {
            return Ok(Err(NvStatus(0x12))); // NV_ERR_GPU_UUID_NOT_FOUND
        };
        let arch = unsafe { rmapi_node::gpu_arch_of_minor(minor) };
        Ok(Ok(GpuProperties::for_arch(minor, *uuid, arch)))
    }

    fn release_gpu(&mut self, _gpu: u8) -> Result<(), Unavailable> {
        Ok(())
    }

    fn create_gpu_va_space(
        &mut self,
        gpu: u8,
        rm: &RmUserObject,
    ) -> Result<Result<u64, NvStatus>, Unavailable> {
        let st = unsafe { rmapi_node::uvm_may_use_rm_object(rm.control_fd, rm.client, rm.object) };
        if st != status::OK {
            return Ok(Err(st));
        }
        let token = (u64::from(rm.client) << 32) | u64::from(rm.object);
        let gpu_id = unsafe { rmapi_node::gpu_id_of_minor(gpu) };
        if let Err(st) = alloc_tree(token, gpu_id) {
            return Ok(Err(st));
        }
        Ok(Ok(token))
    }

    fn set_page_directory(&mut self, gpu_va_space: u64) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if tree.root_phys == 0 {
            return Ok(status::INVALID_STATE);
        }
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        let entries = if tree.v1_big_shift == 16 {
            16_384
        } else if tree.v1_big_shift == 17 {
            8_192
        } else {
            512
        };
        Ok(unsafe {
            rmapi_node::set_vaspace_page_directory_full(
                client,
                handle,
                Some(tree.root_phys),
                entries,
                true,
            )
        })
    }

    fn destroy_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        let st = unsafe { rmapi_node::set_vaspace_page_directory(client, handle, None) };
        // When UNSET fails on any build (not only GA10x), GPU channels or deferred
        // `vma_closed` drains may still rely on this tree to flush pending translations
        // before freeing host backing pages — keep the tree (leak, never UAF/reuse).
        if st != status::OK {
            let mut kept = false;
            if let Some(tree) = find_tree_mut(gpu_va_space) {
                mark_tree_kept(tree);
                kept = true;
            }
            if kept {
                let _ = reclaim_kept_trees_locked();
            }
            return Ok(());
        }
        let mut kept = false;
        let mut destroyed_info: Option<(usize, u32, u64, u64, bool)> = None;
        {
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            if let Some(pos) = trees
                .iter()
                .position(|t| t.active && t.token == gpu_va_space)
            {
                let tree = &mut trees.as_mut_slice()[pos];
                if !unsafe { flush_tree_tlb(tree) } {
                    mark_tree_kept(tree);
                    kept = true;
                } else {
                    let (gpu_id, gpu_inc, pin_key) =
                        (tree.gpu_id, tree.gpu_incarnation, tree.pin_key);
                    tree.destroy();
                    let any_active_ge_64 = trees.as_slice().iter().skip(64).any(|t| t.active);
                    destroyed_info = Some((pos, gpu_id, gpu_inc, pin_key, any_active_ge_64));
                }
            }
        }
        if let Some((pos, gpu_id, gpu_inc, pin_key, any_active_ge_64)) = destroyed_info {
            unsafe { rmapi_node::release_uvm_pins_for_va_space(gpu_id, gpu_inc, pin_key) };
            clear_destroyed_tree_bit(pos, any_active_ge_64);
        } else if kept {
            let _ = reclaim_kept_trees_locked();
        }
        Ok(())
    }

    fn try_retire_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<bool, Unavailable> {
        let (pos, gpu_id, gpu_inc, pin_key, any_active_ge_64) = {
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            let Some(pos) = trees
                .iter()
                .position(|t| t.active && t.token == gpu_va_space)
            else {
                return Ok(true);
            };
            if trees.as_slice()[pos].keeps_memory() {
                return Ok(false);
            }
            let client = (gpu_va_space >> 32) as u32;
            let handle = gpu_va_space as u32;
            if unsafe { rmapi_node::set_vaspace_page_directory(client, handle, None) } != status::OK
            {
                return Ok(false);
            }
            let tree = &mut trees.as_mut_slice()[pos];
            if !unsafe { flush_tree_tlb(tree) } {
                return Ok(false);
            }
            let (gpu_id, gpu_inc, pin_key) = (tree.gpu_id, tree.gpu_incarnation, tree.pin_key);
            tree.destroy();
            let any_active_ge_64 = trees.as_slice().iter().skip(64).any(|t| t.active);
            (pos, gpu_id, gpu_inc, pin_key, any_active_ge_64)
        };
        unsafe { rmapi_node::release_uvm_pins_for_va_space(gpu_id, gpu_inc, pin_key) };
        clear_destroyed_tree_bit(pos, any_active_ge_64);
        Ok(true)
    }

    fn hold_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        // A channel in it was not confirmed stopped and may still reach what this tree maps: from now on the file's
        // semaphore pools stay allocated (`semaphore_pool_free`, `nv_rs_uvm_file_release`).
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            if tree.hold == TreeHold::Normal {
                tree.hold = TreeHold::Unstopped;
            }
        }
        Ok(())
    }

    fn keep_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        // A channel in it was not confirmed stopped, so the GPU may still walk this tree and reach what it maps: no
        // UNSET, unmap or free, as for a failed UNSET above. Token 0 (no RM client handle is 0) keeps any later
        // lookup or `alloc_tree` from finding it again; `Kept` keeps the file's semaphore pools and every file-wide
        // mapping out of it.
        let mut kept = false;
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            mark_tree_kept(tree);
            kept = true;
        }
        if kept {
            let _ = reclaim_kept_trees_locked();
        }
        Ok(())
    }

    fn pin_external_for_kept_va_space(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
        memory_client: u32,
        memory_object: u32,
    ) -> Result<(), Unavailable> {
        let Some(tree) = find_tree(gpu_va_space) else {
            return Err(Unavailable("missing-external-pin"));
        };
        let pinned = unsafe {
            rmapi_node::commit_uvm_external_pin_for_kept_va_space(
                tree.gpu_id,
                tree.gpu_incarnation,
                tree.pin_key,
                base,
                length,
                memory_client,
                memory_object,
            )
        };
        if !pinned {
            return Err(Unavailable("missing-external-pin"));
        }
        Ok(())
    }

    fn external_map_table_full(&mut self, gpu: u8) {
        self.diagnostic = ExternalMapDiagnostic {
            stage: c"map-table".as_ptr(),
            gpu_minor: i32::from(gpu),
            mapped_bytes: 0,
        };
    }

    fn map_external(
        &mut self,
        gpu_va_space: u64,
        memory: &RmUserObject,
        base: u64,
        length: u64,
        offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<NvStatus, Unavailable> {
        let st = unsafe {
            rmapi_node::uvm_may_use_rm_object(memory.control_fd, memory.client, memory.object)
        };
        if st != status::OK {
            return Ok(st);
        }
        let Some((is_video, mem_gpu_id, token_or_vram, size, obj_pte_kind)) =
            (unsafe { rmapi_node::lookup_memory(memory.client, memory.object) })
        else {
            return Ok(status::INVALID_ARGUMENT);
        };
        if offset.checked_add(length).is_none_or(|end| end > size) {
            return Ok(status::INVALID_ARGUMENT);
        }
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        let is_peer_vram = is_video && tree.has_gpu_id && mem_gpu_id != tree.gpu_id;
        let pte_is_video = is_video && !is_peer_vram;
        let (mut prot, mut cached) = mmu_v2::decode_external_attrs(
            attributes.mapping_type,
            attributes.caching_type,
            pte_is_video,
        );
        if is_peer_vram {
            // Peer VRAM (`NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY`): uncached in local L2 (`VOL=1`).
            // Preserve `ReadWriteAtomic` (`ATOMIC_DISABLE=0`) over NVLink 2.0 peers (`uvm_volta_mmu.c:178-251`),
            // and downgrade to `ReadWrite` (`ATOMIC_DISABLE=1`) only for PCIe P2P peers.
            cached = false;
            let has_nvlink = unsafe {
                rmapi_node::nvlink_link_count(tree.gpu_id, mem_gpu_id) > 0
                    && rmapi_node::nvlink_link_count(mem_gpu_id, tree.gpu_id) > 0
            };
            prot = mmu_v2::peer_protection(prot, has_nvlink);
        }
        let kind = if is_peer_vram {
            mmu_v2::PTE_KIND_PITCH
        } else if attributes.format_type == 1 {
            mmu_v2::PTE_KIND_GENERIC_16BX2
        } else {
            u64::from(obj_pte_kind)
        };
        if is_video {
            if (base & (PAGE_4K - 1)) != 0
                || (offset & (PAGE_4K - 1)) != 0
                || (length & (PAGE_4K - 1)) != 0
            {
                return Ok(status::INVALID_ARGUMENT);
            }
            let mut peer_id: Option<u8> = None;
            // Preflight all segments before writing any PTE: reject unaligned segments and
            // resolve non-BAR1 peer-ID eligibility up front so a failing later segment cannot
            // leave an earlier BAR1/P2P prefix mapped on this GPU.
            let preflight = unsafe {
                rmapi_node::visit_video_range(
                    memory.client,
                    memory.object,
                    offset,
                    length,
                    |cur, seg_phys, seg_len| {
                        if (cur & (PAGE_4K - 1)) != 0
                            || (seg_phys & (PAGE_4K - 1)) != 0
                            || (seg_len & (PAGE_4K - 1)) != 0
                        {
                            return Err(status::INVALID_ARGUMENT);
                        }
                        if is_peer_vram {
                            #[cfg(not(nv_rs_edu_guest))]
                            if crate::gsp_route::ga10x_peer_bar1(
                                tree.gpu_id,
                                mem_gpu_id,
                                seg_phys,
                                seg_len,
                            )
                            .is_some()
                            {
                                return Ok(());
                            }
                            if peer_id.is_none() {
                                let Some(pid) =
                                    rmapi_node::ensure_p2p_peer_id(tree.gpu_id, mem_gpu_id)
                                else {
                                    return Err(status::INVALID_STATE);
                                };
                                peer_id = Some(pid);
                            }
                        }
                        Ok(())
                    },
                )
            };
            if let Err(st) = preflight {
                return Ok(st);
            }
            let Some(pin_res) = (unsafe { rmapi_node::reserve_uvm_quarantine_pin() }) else {
                return Ok(status::NO_MEMORY);
            };
            let mut wrote_non_bar1 = false;
            let mut mapped_bytes = 0u64;
            let mut peer_bar1_rollback_unconfirmed = false;
            let map_res = unsafe {
                rmapi_node::visit_video_range(
                    memory.client,
                    memory.object,
                    offset,
                    length,
                    |cur, seg_phys, seg_len| {
                        // a peer pair with a GA10x GPU: the owner's video memory through its BAR1 window,
                        // system-memory PTEs (uncached, no atomics, pitch): a PCIe write to the peer's BAR; no mailbox
                        #[cfg(not(nv_rs_edu_guest))]
                        if is_peer_vram {
                            if let Some(bus) = crate::gsp_route::ga10x_peer_bar1(
                                tree.gpu_id,
                                mem_gpu_id,
                                seg_phys,
                                seg_len,
                            ) {
                                let (st, rollback_ok) =
                                    map_peer_bar1(tree, base + cur, bus, seg_len, attributes);
                                return if st == status::OK {
                                    mapped_bytes = mapped_bytes.saturating_add(seg_len);
                                    Ok(())
                                } else {
                                    if !rollback_ok {
                                        peer_bar1_rollback_unconfirmed = true;
                                    }
                                    Err(st)
                                };
                            }
                        }
                        let pid = if is_peer_vram {
                            peer_id.ok_or(status::INVALID_STATE)?
                        } else {
                            0
                        };
                        wrote_non_bar1 = true;
                        let mut seg_off = 0u64;
                        while seg_off < seg_len {
                            let va = base + cur + seg_off;
                            let phys = seg_phys + seg_off;
                            if (va & (PAGE_2M - 1)) == 0
                                && (phys & (PAGE_2M - 1)) == 0
                                && (seg_len - seg_off) >= PAGE_2M
                            {
                                let pte = if is_peer_vram {
                                    mmu_v2::make_pte_peer_4k_kind(phys, pid, prot, cached, kind)
                                } else {
                                    mmu_v2::make_pte_4k_kind(phys, true, prot, cached, kind)
                                };
                                match tree.write_pte_2m(va, pte) {
                                    HugeMapResult::Mapped => {
                                        seg_off += PAGE_2M;
                                        mapped_bytes = mapped_bytes.saturating_add(PAGE_2M);
                                        continue;
                                    }
                                    HugeMapResult::NoMemory => return Err(status::NO_MEMORY),
                                    HugeMapResult::HasSubtable => {}
                                }
                            }
                            let mapped = if is_peer_vram {
                                if tree.v1_big_shift != 0 {
                                    let pte = mmu_v1::encode_pte(mmu_v1::PteParams {
                                        valid: true,
                                        privilege: false,
                                        read_only: prot == Protection::ReadOnly,
                                        encrypted: false,
                                        phys_addr: phys,
                                        peer_id: pid,
                                        volatile: !cached,
                                        aperture: mmu_v1::PteAperture::Peer,
                                        lock: false,
                                        kind: kind as u8,
                                        comptagline: 0,
                                        read_disable: false,
                                        write_disable: prot == Protection::ReadOnly,
                                    });
                                    tree.write_pte_4k_v1(va, pte)
                                } else {
                                    let pte =
                                        mmu_v2::make_pte_peer_4k_kind(phys, pid, prot, cached, kind);
                                    tree.write_pte_4k(va, pte)
                                }
                            } else {
                                tree.map_page_4k_kind(va, phys, true, prot, cached, kind)
                            };
                            if !mapped {
                                return Err(status::NO_MEMORY);
                            }
                            seg_off += PAGE_4K;
                            mapped_bytes = mapped_bytes.saturating_add(PAGE_4K);
                        }
                        Ok(())
                    },
                )
            };
            if let Err(st) = map_res {
                let rollback_ok = if mapped_bytes > 0 {
                    tree.unmap_range(base, mapped_bytes);
                    let flushed = unsafe { flush_tree_tlb(tree) };
                    flushed && !peer_bar1_rollback_unconfirmed
                } else {
                    !peer_bar1_rollback_unconfirmed
                };
                if rollback_ok {
                    unsafe { rmapi_node::release_uvm_quarantine_pin(pin_res) };
                    return Ok(st);
                }
                unsafe {
                    rmapi_node::commit_uvm_quarantine_pin(
                        pin_res,
                        tree.gpu_id,
                        tree.gpu_incarnation,
                        memory.client,
                        memory.object,
                    );
                }
                if tree.hold == TreeHold::Normal {
                    tree.hold = TreeHold::Unstopped;
                }
                return Ok(NvStatus(0x65));
            }
            if wrote_non_bar1
                && !unsafe { flush_tree_tlb(tree) }
            {
                tree.unmap_range(base, length);
                if unsafe { flush_tree_tlb(tree) } {
                    unsafe { rmapi_node::release_uvm_quarantine_pin(pin_res) };
                } else {
                    unsafe {
                        rmapi_node::commit_uvm_quarantine_pin(
                            pin_res,
                            tree.gpu_id,
                            tree.gpu_incarnation,
                            memory.client,
                            memory.object,
                        );
                    }
                    if tree.hold == TreeHold::Normal {
                        tree.hold = TreeHold::Unstopped;
                    }
                }
                return Ok(NvStatus(0x65));
            }
            unsafe {
                rmapi_node::commit_uvm_live_mapping_pin(
                    pin_res,
                    tree.gpu_id,
                    tree.gpu_incarnation,
                    tree.pin_key,
                    base,
                    length,
                    memory.client,
                    memory.object,
                );
            }
            return Ok(status::OK);
        }
        if (base & (PAGE_4K - 1)) != 0
            || (offset & (PAGE_4K - 1)) != 0
            || (length & (PAGE_4K - 1)) != 0
        {
            return Ok(status::INVALID_ARGUMENT);
        }
        let Some(pin_res) = (unsafe { rmapi_node::reserve_uvm_quarantine_pin() }) else {
            return Ok(status::NO_MEMORY);
        };
        let start_page = offset / PAGE_4K;
        let gpu_id = tree.gpu_id;
        let result = map_external_host_pages(
            length,
            |start, out| unsafe {
                nv_rs_rmapi_os_page_dma_batch(
                    gpu_id,
                    token_or_vram,
                    start_page + start,
                    out.len() as u64,
                    out.as_mut_ptr(),
                ) == 0
            },
            |bytes, dma| tree.map_page_4k_kind(base + bytes, dma, false, prot, cached, kind),
        );
        if let Err(failure) = result {
            self.diagnostic = ExternalMapDiagnostic {
                stage: failure.stage.as_ptr(),
                gpu_minor: unsafe { rmapi_node::lookup_gpu_by_uuid(&attributes.gpu_uuid) }
                    .map_or(-1, |(minor, _)| i32::from(minor)),
                mapped_bytes: failure.mapped_bytes,
            };
            if failure.mapped_bytes > 0 {
                tree.unmap_range(base, failure.mapped_bytes);
                if !unsafe { flush_tree_tlb(tree) } {
                    unsafe {
                        rmapi_node::commit_uvm_quarantine_pin(
                            pin_res,
                            tree.gpu_id,
                            tree.gpu_incarnation,
                            memory.client,
                            memory.object,
                        );
                    }
                    if tree.hold == TreeHold::Normal {
                        tree.hold = TreeHold::Unstopped;
                    }
                    return Ok(NvStatus(0x65));
                }
            }
            unsafe { rmapi_node::release_uvm_quarantine_pin(pin_res) };
            return Ok(failure.status);
        }
        if !unsafe { flush_tree_tlb(tree) } {
            tree.unmap_range(base, length);
            if unsafe { flush_tree_tlb(tree) } {
                unsafe { rmapi_node::release_uvm_quarantine_pin(pin_res) };
            } else {
                unsafe {
                    rmapi_node::commit_uvm_quarantine_pin(
                        pin_res,
                        tree.gpu_id,
                        tree.gpu_incarnation,
                        memory.client,
                        memory.object,
                    );
                }
                if tree.hold == TreeHold::Normal {
                    tree.hold = TreeHold::Unstopped;
                }
            }
            return Ok(NvStatus(0x65));
        }
        unsafe {
            rmapi_node::commit_uvm_live_mapping_pin(
                pin_res,
                tree.gpu_id,
                tree.gpu_incarnation,
                tree.pin_key,
                base,
                length,
                memory.client,
                memory.object,
            );
        }
        Ok(status::OK)
    }

    fn unmap_external(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
        memory_client: u32,
        memory_object: u32,
    ) -> Result<(), ExternalUnmapFailure> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            // Pre-reserve a quarantine pin BEFORE clearing PTEs so a failed TLB invalidate
            // can always keep the RM memory object pinned until invalidation or GPU stop is
            // confirmed (exact same pattern as `map_external`).
            let pin_res = if memory_client != 0 && memory_object != 0 {
                let Some(res) = (unsafe { rmapi_node::reserve_uvm_quarantine_pin() }) else {
                    return Err(ExternalUnmapFailure {
                        error: Unavailable("quarantine-pin-nomem"),
                        ptes_cleared: false,
                    });
                };
                Some(res)
            } else {
                None
            };
            // Pre-reserve a tracking slot BEFORE clearing PTEs so recording an unconfirmed
            // TLB invalidation (or splitting an interior partial retry) cannot OOM after PTEs
            // are already cleared.
            if !tree.reserve_pending_external_unmap_slot() {
                if let Some(res) = pin_res {
                    unsafe { rmapi_node::release_uvm_quarantine_pin(res) };
                }
                return Err(ExternalUnmapFailure {
                    error: Unavailable("external-unmap-track-nomem"),
                    ptes_cleared: false,
                });
            }
            tree.unmap_range(base, length);
            if !unsafe { flush_tree_tlb(tree) } {
                if let Some(res) = pin_res {
                    unsafe {
                        rmapi_node::commit_uvm_quarantine_pin_for_range(
                            res,
                            tree.gpu_id,
                            tree.gpu_incarnation,
                            tree.pin_key,
                            base,
                            length,
                            memory_client,
                            memory_object,
                        );
                    }
                }
                tree.record_pending_external_unmap(base, length);
                self.tlb_invalidate_failed = true;
                return Err(ExternalUnmapFailure {
                    error: Unavailable("tlb-invalidate-failed"),
                    ptes_cleared: true,
                });
            }
            if let Some(res) = pin_res {
                unsafe { rmapi_node::release_uvm_quarantine_pin(res) };
            }
            // Confirming this range's unmap + TLB invalidation releases ONLY quarantine pins
            // previously committed for this exact `(gpu_id, gpu_incarnation, tree.pin_key, base,
            // length)` range, without disturbing pins held by sibling ranges sharing the same
            // backing or kept trees that previously used the same RM token. Also clear this
            // range's external-unmap hold so once all pending external invalidations confirm,
            // normal semaphore-pool teardown and zombie cleanup resume without disturbing any
            // independent channel-stop hold (`tree.hold`).
            tree.clear_pending_external_unmap(base, length);
            unsafe {
                rmapi_node::release_uvm_quarantine_pins_for_range(
                    tree.gpu_id,
                    tree.gpu_incarnation,
                    tree.pin_key,
                    base,
                    length,
                );
            }
        }
        Ok(())
    }

    fn retain_channel(
        &mut self,
        _gpu_va_space: u64,
        _channel: &RmUserObject,
    ) -> Result<Result<ChannelInfo, NvStatus>, Unavailable> {
        Err(Unavailable("use retain_channel_into"))
    }

    fn retain_channel_into(
        &mut self,
        gpu_va_space: u64,
        channel: &RmUserObject,
        out: &mut ChannelInfo,
    ) -> Result<NvStatus, Unavailable> {
        let st = unsafe {
            rmapi_node::uvm_may_use_rm_object(channel.control_fd, channel.client, channel.object)
        };
        if st != status::OK {
            return Ok(st);
        }
        let tree_gpu_id = find_tree(gpu_va_space)
            .filter(|tree| tree.has_gpu_id)
            .map(|tree| tree.gpu_id);
        let vas_client = (gpu_va_space >> 32) as u32;
        let vas_handle = gpu_va_space as u32;
        // a GA10x channel lives in GSP-RM; its context buffers come from the kernel side (ga10x_objects.rs)
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(st) = crate::gsp_route::ga10x_retain_into(
            gpu_va_space,
            tree_gpu_id,
            channel.client,
            channel.object,
            out,
        ) {
            return Ok(st);
        }
        // Reject registering a native channel whose RM GPU or RM VA space differs from the
        // selected GPU VA space before any channel resources are mapped or bound.
        if let Some(expected_gpu_id) = tree_gpu_id {
            match unsafe { rmapi_node::channel_gpu_id(channel.client, channel.object) } {
                Ok(ch_gpu_id) if ch_gpu_id != expected_gpu_id => {
                    return Ok(status::INVALID_DEVICE);
                }
                Ok(_) => {}
                Err(st) => return Ok(st),
            }
        }
        match unsafe {
            rmapi_node::channel_matches_gpu_va_space(
                channel.client,
                channel.object,
                vas_client,
                vas_handle,
            )
        } {
            Ok(true) => {}
            Ok(false) => return Ok(status::INVALID_CHANNEL),
            Err(st) => return Ok(st),
        }
        let (runlist_id, group_id, _chid, _inst_addr, ctx_vram, ctx_size) =
            match unsafe { rmapi_node::lookup_channel(channel.client, channel.object) } {
                Ok(found) => found,
                Err(st) => return Ok(st),
            };
        // channel_alloc already wrote the exact GV100 PDB words (0x200..0x20c, 0x298, 0x2a0..)
        // via channel_image::PdbWords using the PageDir committed in set_page_directory.
        out.token = (u64::from(channel.client) << 32) | u64::from(channel.object);
        out.runlist_id = runlist_id;
        out.tsg = Some(group_id);
        if runlist_id == 0 && ctx_vram != 0 && ctx_size != 0 {
            out.resources[0] = ChannelResource {
                id: 0,
                descriptor: ctx_vram,
                alignment: PAGE_4K,
                size: ctx_size,
                page_size: PAGE_4K,
            };
            out.resource_count = 1;
        } else {
            out.resource_count = 0;
        }
        Ok(status::OK)
    }

    #[inline(never)]
    fn map_channel_resource(
        &mut self,
        gpu_va_space: u64,
        resource: &ChannelResource,
        va: u64,
    ) -> Result<ChannelMapOutcome, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(ChannelMapOutcome::Mapped);
        };
        if resource.descriptor == 0 || resource.size == 0 {
            return Ok(ChannelMapOutcome::Mapped);
        }
        // bit 63 of a GA10x resource address marks system memory (the FECS event buffer)
        let (descriptor, video) = (
            resource.descriptor & !(1u64 << 63),
            resource.descriptor >> 63 == 0,
        );
        let pages = resource.size.div_ceil(PAGE_4K);
        for i in 0..pages {
            if !tree.map_page_4k(
                va + i * PAGE_4K,
                descriptor + i * PAGE_4K,
                video,
                Protection::ReadWriteAtomic,
                true,
            ) {
                if i > 0 {
                    for j in 0..i {
                        tree.unmap_page_4k(va + j * PAGE_4K);
                    }
                    if !unsafe { flush_tree_tlb(tree) } {
                        if tree.hold == TreeHold::Normal {
                            tree.hold = TreeHold::Unstopped;
                        }
                        return Ok(ChannelMapOutcome::FailedRollbackUnconfirmed(NvStatus(0x65)));
                    }
                }
                return Ok(ChannelMapOutcome::FailedRolledBack(status::NO_MEMORY));
            }
        }
        if !unsafe { flush_tree_tlb(tree) } {
            for j in 0..pages {
                tree.unmap_page_4k(va + j * PAGE_4K);
            }
            if !unsafe { flush_tree_tlb(tree) } {
                if tree.hold == TreeHold::Normal {
                    tree.hold = TreeHold::Unstopped;
                }
                return Ok(ChannelMapOutcome::FailedRollbackUnconfirmed(NvStatus(0x65)));
            }
            return Ok(ChannelMapOutcome::FailedRolledBack(NvStatus(0x65)));
        }
        Ok(ChannelMapOutcome::Mapped)
    }

    fn unmap_channel_resource(
        &mut self,
        gpu_va_space: u64,
        va: u64,
        size: u64,
    ) -> Result<ChannelUnmapOutcome, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(ChannelUnmapOutcome::Cleared);
        };
        if !tree.hold.takes_new_mappings() || tree.keep_channel_mappings {
            return Ok(ChannelUnmapOutcome::RetainedMapped);
        }
        for i in 0..size.div_ceil(PAGE_4K) {
            tree.unmap_page_4k(va + i * PAGE_4K);
        }
        if !unsafe { flush_tree_tlb(tree) } {
            if tree.hold == TreeHold::Normal {
                tree.hold = TreeHold::Unstopped;
            }
            return Ok(ChannelUnmapOutcome::UnconfirmedClear);
        }
        Ok(ChannelUnmapOutcome::Cleared)
    }

    fn gpu_va_space_keeps_channel_mappings(&self, gpu_va_space: u64) -> bool {
        find_tree(gpu_va_space).is_some_and(|tree| tree.keep_channel_mappings)
    }

    fn bind_channel(
        &mut self,
        gpu_va_space: u64,
        channel: u64,
        resources: &[(u32, u64)],
    ) -> Result<ChannelBindOutcome, Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        // GA10x: GSP-RM binds the buffers at UVM's VAs (PROMOTE_CTX); the mappings are in place
        #[cfg(not(nv_rs_edu_guest))]
        if let Some((st, published)) = crate::gsp_route::ga10x_bind(client, handle, resources) {
            if st == 0 {
                return Ok(ChannelBindOutcome::Bound);
            }
            if published {
                // PROMOTE_CTX was already published to GSP-RM before the reply failed/timed out:
                // confirm the channel is stopped before allowing rollback to unmap resources.
                let stop = unsafe { rmapi_node::stop_channel_context(client, handle, true) };
                if stop == ChannelStop::Unconfirmed {
                    if let Some(tree) = find_tree_mut(gpu_va_space) {
                        if tree.hold == TreeHold::Normal {
                            tree.hold = TreeHold::Unstopped;
                        }
                        tree.keep_channel_mappings = true;
                    }
                    return Ok(ChannelBindOutcome::FailedUnstopped(NvStatus(st)));
                }
            }
            return Ok(ChannelBindOutcome::FailedStopped(NvStatus(st)));
        }
        let gpu_id = match unsafe { rmapi_node::channel_gpu_id(client, handle) } {
            Ok(id) => id,
            Err(st) => return Ok(ChannelBindOutcome::FailedStopped(st)),
        };
        let vas_client = (gpu_va_space >> 32) as u32;
        let vas_handle = gpu_va_space as u32;
        match unsafe {
            rmapi_node::channel_matches_gpu_va_space(client, handle, vas_client, vas_handle)
        } {
            Ok(true) => {}
            Ok(false) => return Ok(ChannelBindOutcome::FailedStopped(status::INVALID_CHANNEL)),
            Err(st) => return Ok(ChannelBindOutcome::FailedStopped(st)),
        }
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            if tree.has_gpu_id && tree.gpu_id != gpu_id {
                return Ok(ChannelBindOutcome::FailedStopped(status::INVALID_DEVICE));
            }
            // Map the 3 global GR circular buffers (BUNDLE_CB, PAGEPOOL, ATTRIBUTE_CB)
            // referenced by the saved golden context image once per V2 VA space, before
            // promoting the channel context so OOM leaves channel state untouched and
            // fails the current bind while preserving retry on a later bind.
            if !resources.is_empty() && !tree.globals_mapped {
                let globals = unsafe { rmapi_node::global_ctx_buffers_phys(gpu_id) };
                if !map_global_ctx_buffers(tree, &globals) {
                    if !unsafe { flush_tree_tlb(tree) } {
                        if tree.hold == TreeHold::Normal {
                            tree.hold = TreeHold::Unstopped;
                        }
                        return Ok(ChannelBindOutcome::FailedStopped(NvStatus(0x65)));
                    }
                    return Ok(ChannelBindOutcome::FailedStopped(status::NO_MEMORY));
                }
                tree.globals_mapped = true;
            }
        } else {
            return Ok(ChannelBindOutcome::FailedStopped(status::INVALID_STATE));
        }
        let (st, _gpu_id) = unsafe { rmapi_node::bind_channel_context(client, handle, resources) };
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let flushed = unsafe { flush_tree_tlb(tree) };
            if st == status::OK && !flushed {
                // Stop and evict the newly bound RM channel context BEFORE returning `0x65`
                // so `register_channel` rollback never unmaps resources still referenced by
                // a live channel. Report `FailedUnstopped` ONLY if THIS channel's stop could
                // not be confirmed.
                let stop = unsafe { rmapi_node::stop_channel_context(client, handle, true) };
                if tree.hold == TreeHold::Normal {
                    tree.hold = TreeHold::Unstopped;
                }
                if stop == ChannelStop::Unconfirmed {
                    tree.keep_channel_mappings = true;
                    return Ok(ChannelBindOutcome::FailedUnstopped(NvStatus(0x65)));
                }
                return Ok(ChannelBindOutcome::FailedStopped(NvStatus(0x65)));
            }
        }
        if st == status::OK {
            // If an already-scheduled native channel was previously disabled by
            // `stop_channel_context` during a failed flush rollback, re-enable it now
            // that bind and TLB invalidation have succeeded.
            let reenable_st = unsafe { rmapi_node::reenable_channel_if_needed(client, handle) };
            if reenable_st != status::OK {
                let stop = unsafe { rmapi_node::stop_channel_context(client, handle, true) };
                if let Some(tree) = find_tree_mut(gpu_va_space) {
                    if tree.hold == TreeHold::Normal {
                        tree.hold = TreeHold::Unstopped;
                    }
                    if stop == ChannelStop::Unconfirmed {
                        tree.keep_channel_mappings = true;
                        return Ok(ChannelBindOutcome::FailedUnstopped(reenable_st));
                    }
                } else if stop == ChannelStop::Unconfirmed {
                    return Ok(ChannelBindOutcome::FailedUnstopped(reenable_st));
                }
                return Ok(ChannelBindOutcome::FailedStopped(reenable_st));
            }
            return Ok(ChannelBindOutcome::Bound);
        }
        Ok(ChannelBindOutcome::FailedStopped(st))
    }

    fn stop_channel(&mut self, channel: u64, immediate: bool) -> Result<ChannelStop, Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        Ok(unsafe { rmapi_node::stop_channel_context(client, handle, immediate) })
    }

    fn release_channel(&mut self, _channel: u64) -> Result<(), Unavailable> {
        Ok(())
    }

    #[inline(never)]
    fn semaphore_pool_alloc(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        Ok(table.alloc(owner, base, length))
    }

    fn semaphore_pool_map_kernel(&mut self, _base: u64, _gpu: u8) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }

    #[inline(never)]
    fn semaphore_pool_map_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
        protection: Protection,
        cached: bool,
    ) -> Result<SemaphorePoolMapOutcome, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        let Some(pool_idx) = table.find_live_pool(owner, base) else {
            return Ok(SemaphorePoolMapOutcome::FailedRollbackConfirmed(
                status::INVALID_ADDRESS,
            ));
        };
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let Some(tree_idx) = trees
            .iter()
            .position(|t| t.active && t.token == gpu_va_space)
        else {
            return Ok(SemaphorePoolMapOutcome::FailedRollbackConfirmed(
                status::INVALID_STATE,
            ));
        };
        let tree = &mut trees.as_mut_slice()[tree_idx];
        let pool_len = table.pools.as_slice()[pool_idx].length;
        let mut mapped_any = false;
        let mut map_err = status::OK;
        for slot in table.pages.iter() {
            if slot.pool == pool_idx as u32 {
                let va = base + u64::from(slot.index) * PAGE_4K;
                let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, slot.cpu) };
                if dma == 0 || !tree.map_page_4k(va, dma, false, protection, cached) {
                    map_err = status::NO_MEMORY;
                    break;
                }
                mapped_any = true;
            }
        }
        if map_err != status::OK {
            if mapped_any {
                tree.unmap_range(base, pool_len);
                if !unsafe { flush_tree_tlb(tree) } {
                    table.record_mapped_tree(pool_idx, tree_idx);
                    table.record_pending_tree(pool_idx, tree_idx);
                    return Ok(SemaphorePoolMapOutcome::FailedRollbackUnconfirmed(NvStatus(
                        0x65,
                    )));
                }
            }
            return Ok(SemaphorePoolMapOutcome::FailedRollbackConfirmed(map_err));
        }
        if !unsafe { flush_tree_tlb(tree) } {
            tree.unmap_range(base, pool_len);
            if !unsafe { flush_tree_tlb(tree) } {
                table.record_mapped_tree(pool_idx, tree_idx);
                table.record_pending_tree(pool_idx, tree_idx);
                return Ok(SemaphorePoolMapOutcome::FailedRollbackUnconfirmed(NvStatus(
                    0x65,
                )));
            }
            return Ok(SemaphorePoolMapOutcome::FailedRollbackConfirmed(NvStatus(
                0x65,
            )));
        }
        table.record_mapped_tree(pool_idx, tree_idx);
        Ok(SemaphorePoolMapOutcome::Mapped)
    }

    fn semaphore_pool_unmap_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
    ) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let Some(tree_idx) = trees
            .iter()
            .position(|t| t.active && t.token == gpu_va_space)
        else {
            return Ok(());
        };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        let Some(pool_idx) = table.find_unmap_pool(owner, base, tree_idx) else {
            return Ok(());
        };
        if trees.as_slice()[tree_idx].keeps_memory() {
            if table.has_mapped_tree(pool_idx, tree_idx)
                || table.has_exact_pending_tree(pool_idx, tree_idx)
                || (tree_idx >= 64 && table.pools.as_slice()[pool_idx].pending_tree_overflow_oom)
            {
                table.record_pending_tree(pool_idx, tree_idx);
            }
            return Err(Unavailable("va-space-held"));
        }
        let length = table.pools.as_slice()[pool_idx].length;
        let flushed = {
            let tree = &mut trees.as_mut_slice()[tree_idx];
            for i in 0..(length / PAGE_4K) {
                tree.unmap_page_4k(base + i * PAGE_4K);
            }
            unsafe { flush_tree_tlb(tree) }
        };
        if !flushed {
            table.record_pending_tree(pool_idx, tree_idx);
            self.tlb_invalidate_failed = true;
            return Err(Unavailable("tlb-invalidate-failed"));
        }
        let any_other_owner_tree_ge_64 = trees
            .as_slice()
            .iter()
            .enumerate()
            .skip(64)
            .any(|(i, t)| i != tree_idx && t.active && t.owner == owner);
        table.confirm_unmap_on_tree(pool_idx, tree_idx, any_other_owner_tree_ge_64);
        Ok(())
    }

    fn semaphore_pool_map_cpu(&mut self, base: u64) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let vma = unsafe { *ptr::addr_of!(CURRENT_MMAP_VMA) };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let Some(pool_idx) = table.find_live_pool(owner, base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        for slot in table.pages.iter() {
            if slot.pool == pool_idx as u32 {
                let va = base + u64::from(slot.index) * PAGE_4K;
                if unsafe { nv_rs_uvm_insert_page(vma, va, slot.cpu) } != 0 {
                    return Ok(status::NO_MEMORY);
                }
            }
        }
        Ok(status::OK)
    }

    fn semaphore_pool_free(&mut self, base: u64) -> Result<bool, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        let Some(pool_idx) = table.find_live_pool(owner, base) else {
            return Ok(false);
        };
        let length = table.pools.as_slice()[pool_idx].length;
        // Account for EVERY active page tree of `owner` before releasing semaphore backing:
        // - Held/kept trees (`hold_gpu_va_space`, `keep_gpu_va_space`) are never unmapped while
        //   active; record them as pending so backing stays alive until they retire.
        // - Non-held trees that map this pool (or already owe invalidation) are unmapped and
        //   TLB-flushed now; only confirmed invalidation clears their dependency, while any
        //   unconfirmed flush records the tree as pending so retiring a held sibling tree can
        //   never free backing still reachable through an un-invalidated non-held tree.
        for idx in 0..trees.len() {
            let (is_owner, keeps_memory) = {
                let tree = &trees.as_slice()[idx];
                (tree.active && tree.owner == owner, tree.keeps_memory())
            };
            if !is_owner {
                continue;
            }
            let was_mapped = table.has_mapped_tree(pool_idx, idx);
            let was_pending = table.has_exact_pending_tree(pool_idx, idx)
                || (idx >= 64 && table.pools.as_slice()[pool_idx].pending_tree_overflow_oom);
            if keeps_memory {
                // Only retain this pool for a held/kept tree if that tree actually mapped it
                // (or had an unconfirmed map rollback); pools created after a tree detached
                // (`TreeHold::Kept`) were never mapped into it and must not accumulate backing.
                if was_mapped || was_pending {
                    table.record_pending_tree(pool_idx, idx);
                }
                continue;
            }
            let mut had_mapped = was_mapped;
            let flushed = {
                let tree = &mut trees.as_mut_slice()[idx];
                for i in 0..(length / PAGE_4K) {
                    let va = base + i * PAGE_4K;
                    if tree.read_pte_4k_raw(va).is_some_and(|pte| pte != 0) {
                        had_mapped = true;
                    }
                    tree.unmap_page_4k(va);
                }
                if had_mapped || was_pending {
                    unsafe { flush_tree_tlb(tree) }
                } else {
                    true
                }
            };
            if had_mapped || was_pending {
                if flushed {
                    let any_other_owner_tree_ge_64 = trees
                        .as_slice()
                        .iter()
                        .enumerate()
                        .skip(64)
                        .any(|(i, t)| i != idx && t.active && t.owner == owner);
                    table.clear_pending_tree(pool_idx, idx, any_other_owner_tree_ge_64);
                } else {
                    table.record_pending_tree(pool_idx, idx);
                }
            }
        }
        if !table.has_any_pending(pool_idx) {
            table.free_slot(pool_idx);
            return Ok(false);
        }
        table.pools.as_mut_slice()[pool_idx].retained = true;
        let overflow_oom = table.pools.as_slice()[pool_idx].pending_tree_overflow_oom;
        let retained_on_attached = trees.as_slice().iter().enumerate().any(|(idx, tree)| {
            tree.active
                && tree.owner == owner
                && tree.token != 0
                && (table.has_exact_pending_tree(pool_idx, idx) || (idx >= 64 && overflow_oom))
        });
        Ok(retained_on_attached)
    }

    fn is_gpu_va_space_held(&self, gpu_va_space: u64) -> bool {
        find_tree(gpu_va_space).is_some_and(SysmemPageTree::keeps_memory)
    }

    fn semaphore_pool_retention_on_va_space(
        &self,
        base: u64,
        gpu_va_space: u64,
    ) -> SemaphorePoolRetention {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
        let Some(tree_idx) = trees
            .iter()
            .position(|t| t.active && t.token == gpu_va_space)
        else {
            return SemaphorePoolRetention::None;
        };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let is_pending = table.pools.iter().enumerate().any(|(pool_idx, p)| {
            p.active
                && p.retained
                && p.owner == owner
                && p.base == base
                && (table.has_exact_pending_tree(pool_idx, tree_idx)
                    || (tree_idx >= 64 && p.pending_tree_overflow_oom))
        });
        if !is_pending {
            return SemaphorePoolRetention::None;
        }
        if trees.as_slice()[tree_idx].keeps_memory() {
            SemaphorePoolRetention::Held
        } else {
            SemaphorePoolRetention::PendingUnmap
        }
    }

    fn semaphore_pool_retain(
        &mut self,
        base: u64,
        pending_trees: &[u64],
    ) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        let Some(pool_idx) = table.find_live_pool(owner, base) else {
            return Ok(());
        };
        for &token in pending_trees {
            if let Some(idx) = trees.iter().position(|t| t.active && t.token == token) {
                table.record_pending_tree(pool_idx, idx);
            }
        }
        if !table.has_any_pending(pool_idx) {
            table.free_slot(pool_idx);
        } else {
            table.pools.as_mut_slice()[pool_idx].retained = true;
        }
        Ok(())
    }

    fn map_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        let pages = length / PAGE_4K;
        for i in 0..pages {
            if !tree.map_sked_reflected_4k(base + i * PAGE_4K) {
                if i > 0 {
                    for j in 0..i {
                        tree.unmap_page_4k(base + j * PAGE_4K);
                    }
                    if !unsafe { flush_tree_tlb(tree) } {
                        if tree.hold == TreeHold::Normal {
                            tree.hold = TreeHold::Unstopped;
                        }
                        return Ok(NvStatus(0x65));
                    }
                }
                return Ok(status::NO_MEMORY);
            }
        }
        if !unsafe { flush_tree_tlb(tree) } {
            for j in 0..pages {
                tree.unmap_page_4k(base + j * PAGE_4K);
            }
            if !unsafe { flush_tree_tlb(tree) }
                && tree.hold == TreeHold::Normal
            {
                tree.hold = TreeHold::Unstopped;
            }
            return Ok(NvStatus(0x65));
        }
        Ok(status::OK)
    }

    fn unmap_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            for i in 0..(length / PAGE_4K) {
                tree.unmap_page_4k(base + i * PAGE_4K);
            }
            if !unsafe { flush_tree_tlb(tree) } {
                if tree.hold == TreeHold::Normal {
                    tree.hold = TreeHold::Unstopped;
                }
                self.tlb_invalidate_failed = true;
                return Err(Unavailable("tlb-invalidate-failed"));
            }
        }
        Ok(())
    }

    #[inline(never)]
    fn managed_map_cpu_gpu(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        if length == 0 || !length.is_multiple_of(PAGE_4K) || length > MAX_MANAGED_BYTES {
            return Ok(status::NO_MEMORY);
        }
        let Some(last_va) = base.checked_add(length - PAGE_4K) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let vma = unsafe { *ptr::addr_of!(CURRENT_MMAP_VMA) };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        // Decide GPU VA representability BEFORE allocating or inserting any CPU pages:
        // managed ranges use a 1:1 CPU/GPU VA, so reject any span above Maxwell MMU v1's
        // 40-bit VA limit with `INVALID_ADDRESS` while the VMA is still completely untouched.
        for tree in trees.iter() {
            if takes_owner_mappings(tree, owner)
                && tree.v1_big_shift != 0
                && (mmu_v1::walk_va(base, tree.v1_big_shift).is_err()
                    || mmu_v1::walk_va(last_va, tree.v1_big_shift).is_err())
            {
                return Ok(status::INVALID_ADDRESS);
            }
        }
        let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        let slot_idx = if let Some(idx) = table.iter().position(|e| !e.active && !e.pending_free) {
            idx
        } else {
            let Some(idx) = table.push(ManagedRange::empty()) else {
                return Ok(status::NO_MEMORY);
            };
            idx
        };
        let pages = (length / PAGE_4K) as usize;
        let ptr_array = unsafe {
            nv_rs_uvm_kvzalloc(pages.saturating_mul(mem::size_of::<*mut c_void>()))
                .cast::<*mut c_void>()
        };
        if ptr_array.is_null() {
            return Ok(status::NO_MEMORY);
        }
        let mut allocated = 0usize;
        let mut failed = false;
        let mut mapped_eager_any = false;
        let mut has_on_demand_tree = false;
        // Choose eager vs on-demand managed mapping per participating tree so Maxwell
        // (`v1_big_shift != 0`) and any GPU without its own enabled replayable fault buffer
        // always install GPU PTEs eagerly even when another GPU in the system supports faults.
        let tree_eager = |tree: &SysmemPageTree| -> bool {
            takes_owner_mappings(tree, owner)
                && (tree.v1_big_shift != 0
                    || !tree.has_gpu_id
                    || !unsafe {
                        rmapi_node::is_replayable_fault_buffer_enabled_for_gpu(tree.gpu_id)
                    })
        };
        for tree in trees.iter() {
            if takes_owner_mappings(tree, owner) && !tree_eager(tree) {
                has_on_demand_tree = true;
                break;
            }
        }
        // Phase 1: allocate all backing host pages and program GPU PTEs BEFORE inserting
        // any page into the CPU VMA so any allocation or GPU-mapping failure leaves zero
        // CPU PTEs in the VMA.
        for i in 0..pages {
            let mut phys = 0u64;
            let mut cpu: *mut c_void = ptr::null_mut();
            if unsafe { nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu) } != 0 {
                failed = true;
                break;
            }
            unsafe { ptr::write(ptr_array.add(i), cpu) };
            allocated = i + 1;
            let va = base + (i as u64) * PAGE_4K;
            for tree in trees.iter_mut() {
                if tree_eager(tree) {
                    mapped_eager_any = true;
                    let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
                    if dma == 0
                        || !tree.map_page_4k(va, dma, false, Protection::ReadWriteAtomic, false)
                    {
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                break;
            }
        }
        // Phase 2: insert pages into the CPU VMA. Returning an error from `.mmap` causes
        // Linux's `mmap_region` error path to unmap any partial `vm_insert_page` entries
        // and drop the VMA's page references; we unmap GPU PTEs and defer host-page frees
        // until GPU TLB invalidation confirms.
        if !failed {
            for i in 0..pages {
                let va = base + (i as u64) * PAGE_4K;
                let cpu = unsafe { ptr::read(ptr_array.add(i)) };
                if unsafe { nv_rs_uvm_insert_page(vma, va, cpu) } != 0 {
                    failed = true;
                    break;
                }
            }
        }
        if failed {
            let mut pending_mask = 0u64;
            let mut pending_overflow = false;
            if mapped_eager_any && allocated > 0 {
                for i in 0..allocated {
                    for tree in trees.iter() {
                        if tree_eager(tree) {
                            tree.unmap_page_4k(base + (i as u64) * PAGE_4K);
                        }
                    }
                }
                for (idx, tree) in trees.iter().enumerate() {
                    if tree_eager(tree) && !unsafe { flush_tree_tlb_trylock(tree) } {
                        if idx < 64 {
                            pending_mask |= 1u64 << idx;
                        } else {
                            pending_overflow = true;
                        }
                    }
                }
            }
            if pending_mask == 0 && !pending_overflow {
                free_managed_backing_pages(allocated, ptr_array);
            } else {
                // Keep allocated pages alive in `table[slot_idx]` until GPU TLB invalidation
                // confirms on the specific trees that mapped this owner's range.
                TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
                table.as_mut_slice()[slot_idx] = ManagedRange {
                    active: false,
                    pending_free: true,
                    owner: 0,
                    base: 0,
                    pages: allocated as u32,
                    cpu_pages: ptr_array,
                    pending_tree_mask: pending_mask,
                    pending_tree_overflow: pending_overflow,
                };
                unsafe { nv_rs_uvm_schedule_deferred_drain() };
            }
            return Ok(status::NO_MEMORY);
        }
        if mapped_eager_any {
            let mut need_deferred = false;
            for tree in trees.iter_mut() {
                if tree_eager(tree) && !unsafe { flush_tree_tlb_trylock(tree) } {
                    tree.pending_tlb_flush = true;
                    need_deferred = true;
                }
            }
            if need_deferred {
                TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
                unsafe { nv_rs_uvm_schedule_deferred_drain() };
            }
        }
        table.as_mut_slice()[slot_idx] = ManagedRange {
            active: true,
            pending_free: false,
            owner,
            base,
            pages: pages as u32,
            cpu_pages: ptr_array,
            pending_tree_mask: 0,
            pending_tree_overflow: false,
        };
        if has_on_demand_tree {
            unsafe { nv_rs_uvm_fault_poll_start() };
        }
        Ok(status::OK)
    }

    fn managed_unmap(&mut self, base: u64) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        if let Some(slot) = table
            .iter_mut()
            .find(|e| e.active && e.owner == owner && e.base == base)
        {
            free_managed_range_slot(slot, false);
        }
        Ok(())
    }

    fn semaphore_pool_release(&mut self, addr: u64, payload: u32) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let Some(pool_idx) = table.pools.iter().position(|p| {
            p.active
                && !p.retained
                && p.owner == owner
                && addr >= p.base
                && addr + 4 <= p.base + p.length
        }) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let rel = addr - table.pools.as_slice()[pool_idx].base;
        let page_idx = (rel / PAGE_4K) as u32;
        let page_off = (rel % PAGE_4K) as u32;
        for slot in table.pages.iter() {
            if slot.pool == pool_idx as u32 && slot.index == page_idx && !slot.cpu.is_null() {
                unsafe { nv_rs_uvm_write32(slot.cpu, page_off, payload) };
                return Ok(status::OK);
            }
        }
        Ok(status::INVALID_ADDRESS)
    }

    #[inline(never)]
    fn managed_prefetch_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        if length == 0 {
            return Ok(status::OK);
        }
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let tree_owner = tree.owner;
        if !length.is_multiple_of(PAGE_4K) {
            return Ok(status::INVALID_ADDRESS);
        }
        let pages = length / PAGE_4K;
        // Preflight range lookup, MMU v1 VA bounds, and DMA translation before writing any PTE
        // so an invalid tail page never leaves a partial prefix mapped.
        for i in 0..pages {
            let Some(va) = i.checked_mul(PAGE_4K).and_then(|d| base.checked_add(d)) else {
                return Ok(status::INVALID_ADDRESS);
            };
            if tree.v1_big_shift != 0 && mmu_v1::walk_va(va, tree.v1_big_shift).is_err() {
                return Ok(status::INVALID_ADDRESS);
            }
            let Some(range) = table.iter().find(|r| {
                r.active
                    && (tree_owner == 0 || r.owner == tree_owner)
                    && va >= r.base
                    && va < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
            }) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let page_idx = ((va - range.base) / PAGE_4K) as usize;
            if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
                return Ok(status::INVALID_ADDRESS);
            }
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            if cpu.is_null() {
                return Ok(status::INVALID_ADDRESS);
            }
            let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if phys == 0 {
                return Ok(status::INVALID_ADDRESS);
            }
        }
        // Track every PTE modified by this prefetch so rollback leaves unchanged mappings
        // intact, restores prior valid PTEs that prefetch overwrote, and clears only entries
        // that were previously unmapped.
        let mut changed: KernelVec<(u64, u64)> = KernelVec::new();
        let rollback_changed = |tree: &mut SysmemPageTree, entries: &[(u64, u64)]| -> bool {
            if entries.is_empty() {
                return true;
            }
            for &(rva, prior) in entries.iter().rev() {
                if prior == 0 {
                    tree.unmap_page_4k(rva);
                } else {
                    tree.restore_pte_4k_raw(rva, prior);
                }
            }
            unsafe { flush_tree_tlb(tree) }
        };
        for i in 0..pages {
            let va = base + i * PAGE_4K;
            let Some(range) = table.iter().find(|r| {
                r.active
                    && (tree_owner == 0 || r.owner == tree_owner)
                    && va >= r.base
                    && va < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
            }) else {
                let rollback_ok = rollback_changed(tree, changed.as_slice());
                changed.clear_and_free();
                if !rollback_ok {
                    if tree.hold == TreeHold::Normal {
                        tree.hold = TreeHold::Unstopped;
                    }
                    return Ok(NvStatus(0x65));
                }
                return Ok(status::INVALID_ADDRESS);
            };
            let page_idx = ((va - range.base) / PAGE_4K) as usize;
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if tree.has_matching_2m_pte(va, phys) {
                continue;
            }
            let desired = tree.encode_pte_4k_kind(
                phys,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_PITCH,
            );
            let prior = tree.read_pte_4k_raw(va).unwrap_or(0);
            if prior == desired {
                continue;
            }
            if changed.push((va, prior)).is_none() {
                let rollback_ok = rollback_changed(tree, changed.as_slice());
                changed.clear_and_free();
                if !rollback_ok {
                    if tree.hold == TreeHold::Normal {
                        tree.hold = TreeHold::Unstopped;
                    }
                    return Ok(NvStatus(0x65));
                }
                return Ok(status::NO_MEMORY);
            }
            if !tree.map_page_4k(va, phys, false, Protection::ReadWriteAtomic, false) {
                // Exclude the failed page itself (never written) from rollback.
                let written_count = changed.len().saturating_sub(1);
                let rollback_ok = rollback_changed(tree, &changed.as_slice()[..written_count]);
                changed.clear_and_free();
                if !rollback_ok {
                    if tree.hold == TreeHold::Normal {
                        tree.hold = TreeHold::Unstopped;
                    }
                    return Ok(NvStatus(0x65));
                }
                return Ok(status::NO_MEMORY);
            }
        }
        if !unsafe { flush_tree_tlb(tree) } {
            let rollback_ok = rollback_changed(tree, changed.as_slice());
            changed.clear_and_free();
            if !rollback_ok && tree.hold == TreeHold::Normal {
                tree.hold = TreeHold::Unstopped;
            }
            return Ok(NvStatus(0x65));
        }
        changed.clear_and_free();
        Ok(status::OK)
    }

    #[inline(never)]
    fn managed_unmap_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        if length == 0 {
            return Ok(());
        }
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            tree.unmap_range(base, length);
            if !unsafe { flush_tree_tlb(tree) } {
                if tree.hold == TreeHold::Normal {
                    tree.hold = TreeHold::Unstopped;
                }
                self.tlb_invalidate_failed = true;
                return Err(Unavailable("tlb-invalidate-failed"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct ManagedRange {
    active: bool,
    pending_free: bool,
    owner: usize,
    base: u64,
    pages: u32,
    cpu_pages: *mut *mut c_void,
    /// Bitmask of `PAGE_TREES` indices (< 64) whose TLB invalidation must succeed before
    /// this `pending_free` slot's host pages may be returned to Linux.
    pending_tree_mask: u64,
    /// True when at least one failing tree had index >= 64 when this slot was deferred.
    pending_tree_overflow: bool,
}

impl ManagedRange {
    const fn empty() -> Self {
        Self {
            active: false,
            pending_free: false,
            owner: 0,
            base: 0,
            pages: 0,
            cpu_pages: ptr::null_mut(),
            pending_tree_mask: 0,
            pending_tree_overflow: false,
        }
    }
}

static mut MANAGED_RANGES: KernelVec<ManagedRange> = KernelVec::new();
static TLB_FLUSH_PENDING: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Clears bit `tree_idx` (and overflow if no active tree with index >= 64 remains) from all
/// `pending_free` managed-range slots AND all retained semaphore pools once tree `tree_idx`
/// has confirmed retirement and been destroyed, freeing any retained semaphore pool whose last
/// pending tree just retired and preventing slot-index reuse by an unrelated GPU from blocking
/// earlier deferred frees.
#[inline(never)]
fn clear_destroyed_tree_bit(tree_idx: usize, any_active_ge_64: bool) {
    let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    for slot in ranges.iter_mut() {
        if slot.pending_free {
            if tree_idx < 64 {
                slot.pending_tree_mask &= !(1u64 << tree_idx);
            }
            if !any_active_ge_64 {
                slot.pending_tree_overflow = false;
            }
        }
    }
    let pools = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
    pools.confirm_tree_retired(tree_idx, any_active_ge_64);
}

fn free_managed_backing_pages(pages: usize, ptr_array: *mut *mut c_void) {
    if !ptr_array.is_null() {
        for i in 0..pages {
            let cpu = unsafe { ptr::read(ptr_array.add(i)) };
            if !cpu.is_null() {
                unsafe { nv_rs_uvm_free_pt_page(cpu) };
            }
        }
        unsafe { nv_rs_uvm_kvfree(ptr_array.cast()) };
    }
}

/// Reclaims any `TreeHold::Kept` page trees whose GPU incarnation has since confirmed full
/// hardware quiescence (releasing their page-table pages, UVM external backing pins, retained
/// semaphore pools, and pending managed-range frees blocked solely on them).
/// Caller holds `nv_rs_rmapi_node_lock` followed by `nv_rs_uvm_lock`.
#[inline(never)]
fn reclaim_kept_trees_locked() -> bool {
    if !HAS_KEPT_TREES.load(core::sync::atomic::Ordering::Acquire) {
        return false;
    }
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    let mut any_kept = false;
    let mut reclaimed_any = false;
    for idx in 0..trees.len() {
        let reclaim_info = {
            let tree = &trees.as_slice()[idx];
            if tree.active && tree.hold == TreeHold::Kept {
                Some((
                    tree.has_gpu_id,
                    tree.gpu_id,
                    tree.gpu_incarnation,
                    tree.pin_key,
                ))
            } else {
                None
            }
        };
        let Some((has_gpu_id, gpu_id, gpu_incarnation, pin_key)) = reclaim_info else {
            continue;
        };
        let quiesced = has_gpu_id
            && gpu_incarnation != 0
            && unsafe { rmapi_node::is_gpu_confirmed_quiesced_locked(gpu_id, gpu_incarnation) };
        if quiesced {
            trees.as_mut_slice()[idx].destroy();
            unsafe {
                rmapi_node::release_uvm_pins_for_va_space(gpu_id, gpu_incarnation, pin_key);
            }
            let any_active_ge_64 = trees.as_slice().iter().skip(64).any(|t| t.active);
            clear_destroyed_tree_bit(idx, any_active_ge_64);
            reclaimed_any = true;
        } else {
            any_kept = true;
        }
    }
    HAS_KEPT_TREES.store(any_kept, core::sync::atomic::Ordering::Release);
    reclaimed_any
}

#[inline(never)]
fn drain_deferred_tlb_and_frees(rmapi_lock_held: bool) -> bool {
    if rmapi_lock_held {
        let _ = reclaim_kept_trees_locked();
    }
    let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    let mut needed_mask = 0u64;
    let mut any_overflow = false;
    let mut has_pending_free = false;
    for slot in ranges.iter() {
        if slot.pending_free {
            has_pending_free = true;
            needed_mask |= slot.pending_tree_mask;
            any_overflow |= slot.pending_tree_overflow;
        }
    }
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    let any_tree_pending = trees.iter().any(|t| t.active && t.pending_tlb_flush);
    let need_flush = TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire)
        || has_pending_free
        || any_tree_pending;
    if !need_flush {
        return false;
    }
    let mut flushed_mask = 0u64;
    let mut overflow_failed = false;
    let mut any_tree_still_pending = false;
    for (idx, tree) in trees.iter_mut().enumerate() {
        if !tree.active {
            if idx < 64 {
                flushed_mask |= 1u64 << idx;
            }
            continue;
        }
        let needed_for_slot =
            (idx < 64 && (needed_mask & (1u64 << idx)) != 0) || (idx >= 64 && any_overflow);
        if !tree.pending_tlb_flush && !needed_for_slot {
            continue;
        }
        let ok = if rmapi_lock_held {
            unsafe { flush_tree_tlb(tree) }
        } else {
            unsafe { flush_tree_tlb_trylock(tree) }
        };
        if ok {
            tree.pending_tlb_flush = false;
            if idx < 64 {
                flushed_mask |= 1u64 << idx;
            }
        } else {
            if idx >= 64 && any_overflow {
                overflow_failed = true;
            }
            any_tree_still_pending = true;
        }
    }
    // Any bit beyond `trees.len()` has no active tree left and is already retired.
    if trees.len() < 64 {
        flushed_mask |= !((1u64 << trees.len()) - 1);
    }
    let mut any_slot_still_pending = false;
    for slot in ranges.iter_mut() {
        if slot.pending_free {
            slot.pending_tree_mask &= !flushed_mask;
            if !overflow_failed {
                slot.pending_tree_overflow = false;
            }
            if slot.pending_tree_mask == 0 && !slot.pending_tree_overflow {
                free_managed_backing_pages(slot.pages as usize, slot.cpu_pages);
                *slot = ManagedRange::empty();
            } else {
                any_slot_still_pending = true;
            }
        }
    }
    let still_pending = any_tree_still_pending || any_slot_still_pending;
    TLB_FLUSH_PENDING.store(still_pending, core::sync::atomic::Ordering::Release);
    still_pending
}

fn free_managed_range_slot(slot: &mut ManagedRange, rmapi_lock_held: bool) {
    if !slot.active {
        return;
    }
    let owner = slot.owner;
    let pages = slot.pages as usize;
    let ptr_array = slot.cpu_pages;
    let base = slot.base;
    let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
    let total_len = (pages as u64).saturating_mul(PAGE_4K);
    // 1. Unmap both 4 KiB and 2 MiB THP PDE0 entries before flushing TLB.
    for tree in trees.iter() {
        if tree.active && tree.owner == owner {
            tree.unmap_range(base, total_len);
        }
    }
    // 2. Flush GPU TLBs before returning backing host pages to Linux, recording the exact
    //    failing tree indices so one unhealthy GPU never blocks unrelated healthy GPUs.
    let mut pending_mask = 0u64;
    let mut pending_overflow = false;
    for (idx, tree) in trees.iter().enumerate() {
        if tree.active && tree.owner == owner {
            let ok = if rmapi_lock_held {
                unsafe { flush_tree_tlb(tree) }
            } else {
                unsafe { flush_tree_tlb_trylock(tree) }
            };
            if !ok {
                if idx < 64 {
                    pending_mask |= 1u64 << idx;
                } else {
                    pending_overflow = true;
                }
            }
        }
    }
    // 3. Free backing host pages only after GPU TLB invalidation has completed on every
    //    tree that mapped this slot's owner.
    if (pending_mask == 0 && !pending_overflow) || ptr_array.is_null() {
        free_managed_backing_pages(pages, ptr_array);
        *slot = ManagedRange::empty();
    } else {
        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
        slot.active = false;
        slot.pending_free = true;
        slot.owner = 0;
        slot.base = 0;
        slot.pending_tree_mask = pending_mask;
        slot.pending_tree_overflow = pending_overflow;
        unsafe { nv_rs_uvm_schedule_deferred_drain() };
    }
}

fn free_managed_ranges_for_owner(owner: usize, rmapi_lock_held: bool) {
    let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    for slot in table.iter_mut() {
        if slot.active && slot.owner == owner {
            free_managed_range_slot(slot, rmapi_lock_held);
        }
    }
}

/// On-demand `FaultPageMapper` bridging GV100 replayable MMU faults to `MANAGED_RANGES`
/// and active `PAGE_TREES`.
struct ManagedFaultMapper {
    faulting_gpu_id: u32,
}

impl FaultPageMapper for ManagedFaultMapper {
    fn set_faulting_gpu(&mut self, gpu_id: u32) {
        self.faulting_gpu_id = gpu_id;
    }

    fn map_fault_page(&mut self, fault: &CoalescedFault) -> FaultMapResult {
        let va = fault.page_va;
        let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let trees_ro = unsafe { &*ptr::addr_of!(PAGE_TREES) };
        let Some(range) = table.iter().find(|r| {
            r.active
                && va >= r.base
                && va < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
                && trees_ro.iter().any(|t| {
                    t.active
                        && (self.faulting_gpu_id == 0 || t.gpu_id == self.faulting_gpu_id)
                        && (r.owner == 0 || t.owner == 0 || t.owner == r.owner)
                })
        }) else {
            return FaultMapResult::Cancel;
        };
        let page_idx = ((va - range.base) / PAGE_4K) as usize;
        if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
            return FaultMapResult::Cancel;
        }
        let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
        if cpu.is_null() {
            return FaultMapResult::Cancel;
        }
        let aligned_va_opt =
            nv_rs_core::uvm::replayable_faults::coalesce_2m_pmd_base(va, range.base, range.pages);

        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let mut mapped_any = false;
        let mut mapped_faulting = false;
        let mut target_pdb = 0u64;
        let mut active_trees = 0u32;
        for tree in trees.iter_mut() {
            if !tree.active {
                continue;
            }
            if self.faulting_gpu_id != 0 && tree.gpu_id != self.faulting_gpu_id {
                continue;
            }
            if range.owner != 0 && tree.owner != 0 && tree.owner != range.owner {
                continue;
            }
            {
                active_trees += 1;
                let is_faulting = self.faulting_gpu_id != 0 && tree.gpu_id == self.faulting_gpu_id;
                // Finding A (integrated / unified-memory THP preservation): if the
                // faulting VA lies inside a 2 MiB-aligned sub-range whose 512 backing
                // pages are DMA-contiguous and 2 MiB-aligned on this GPU, install a single
                // 2 MiB PDE0 entry instead of splitting into 512 x 4 KiB PTEs.
                if let Some(aligned_va) = aligned_va_opt {
                    let base_idx = ((aligned_va - range.base) / PAGE_4K) as usize;
                    let base_cpu = unsafe { ptr::read(range.cpu_pages.add(base_idx)) };
                    if !base_cpu.is_null() {
                        let base_dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, base_cpu) };
                        if base_dma != 0 && (base_dma & (PAGE_2M - 1)) == 0 {
                            let mut contiguous = true;
                            for i in 1..512usize {
                                let c = unsafe { ptr::read(range.cpu_pages.add(base_idx + i)) };
                                if c.is_null()
                                    || unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, c) }
                                        != base_dma + (i as u64) * PAGE_4K
                                {
                                    contiguous = false;
                                    break;
                                }
                            }
                            if contiguous {
                                let pte = mmu_v2::make_pte_4k_kind(
                                    base_dma,
                                    false,
                                    Protection::ReadWriteAtomic,
                                    false,
                                    mmu_v2::PTE_KIND_PITCH,
                                );
                                if tree.write_pte_2m(aligned_va, pte) == HugeMapResult::Mapped {
                                    mapped_any = true;
                                    if is_faulting {
                                        mapped_faulting = true;
                                    }
                                    target_pdb = tree.root_phys;
                                    continue;
                                }
                            }
                        }
                    }
                }
                let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
                if dma != 0 && tree.map_page_4k(va, dma, false, Protection::ReadWriteAtomic, false)
                {
                    mapped_any = true;
                    if is_faulting {
                        mapped_faulting = true;
                    }
                    target_pdb = tree.root_phys;
                }
            }
        }
        let ok = if self.faulting_gpu_id != 0 {
            mapped_faulting
        } else {
            mapped_any
        };
        if !ok {
            return FaultMapResult::Cancel;
        }
        let pdb_phys = if active_trees == 1 { target_pdb } else { 0 };
        FaultMapResult::Mapped { pdb_phys }
    }
}

/// Services pending GV100 replayable MMU faults under `nv_rs_uvm_lock`.
/// Returns the raw fault packet count serviced in this pass.
///
/// # Safety
/// Caller holds `nv_rs_uvm_lock`; `pages_mapped_out` and `replays_out` are optional writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_service_replayable_faults(
    pages_mapped_out: *mut u32,
    replays_out: *mut u32,
    cancelled_gpu_id_out: *mut u32,
    cancelled_inst_ptr_out: *mut u64,
    cancelled_va_out: *mut u64,
) -> u32 {
    unsafe {
        if !cancelled_gpu_id_out.is_null() {
            ptr::write(cancelled_gpu_id_out, 0);
        }
        if !cancelled_inst_ptr_out.is_null() {
            ptr::write(cancelled_inst_ptr_out, 0);
        }
        if !cancelled_va_out.is_null() {
            ptr::write(cancelled_va_out, 0);
        }
        let mut mapper = ManagedFaultMapper { faulting_gpu_id: 0 };
        if let Some((summary, cancelled_gpu_id)) =
            rmapi_node::service_replayable_faults(&mut mapper)
        {
            if !pages_mapped_out.is_null() {
                ptr::write(pages_mapped_out, summary.pages_mapped);
            }
            if !replays_out.is_null() {
                ptr::write(
                    replays_out,
                    u32::from(
                        summary.replay_issued
                            != nv_rs_core::uvm::replayable_faults::ReplayType::None,
                    ),
                );
            }
            if let Some(fatal) = summary.first_cancelled {
                if !cancelled_gpu_id_out.is_null() {
                    ptr::write(cancelled_gpu_id_out, cancelled_gpu_id);
                }
                if !cancelled_inst_ptr_out.is_null() {
                    ptr::write(cancelled_inst_ptr_out, fatal.inst_ptr);
                }
                if !cancelled_va_out.is_null() {
                    ptr::write(cancelled_va_out, fatal.page_va);
                }
            }
            summary.raw_fetched
        } else {
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_file_size() -> usize {
    mem::size_of::<UvmFile>()
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_file_align() -> usize {
    mem::align_of::<UvmFile>()
}

/// # Safety
/// `file` is exclusive writable storage of `nv_rs_uvm_file_size()` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_init(file: *mut UvmFile) -> i32 {
    unsafe {
        if !valid(file) {
            return EINVAL;
        }
        let src = ptr::addr_of!(EMPTY).cast::<mem::MaybeUninit<u8>>();
        let dst = file.cast::<mem::MaybeUninit<u8>>();
        for i in 0..mem::size_of::<UvmFile>() {
            ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
        }
        0
    }
}

/// Returns 0 and writes `size` for a known UVM ioctl, 1 for `UVM_DEINITIALIZE` (no copy),
/// or `-ENOSYS` for an unknown command.
///
/// # Safety
/// `size` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_route_size(command: u32, size: *mut usize) -> i32 {
    unsafe {
        if size.is_null() {
            return EINVAL;
        }
        if command == ioctl::UVM_DEINITIALIZE {
            ptr::write(size, 0);
            return 1;
        }
        match ioctl::route_active(command) {
            Some(route) => {
                ptr::write(size, route.size);
                0
            }
            None => ENOSYS,
        }
    }
}

/// # Safety
/// `file` was initialized; `block` holds `length` bytes; `mm_other` is either null or
/// another initialized `UvmFile` distinct from `file`. `diagnostic` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_ioctl(
    file: *mut UvmFile,
    command: u32,
    block: *mut u8,
    length: usize,
    mm_same: bool,
    mm_other: *mut UvmFile,
    diagnostic: *mut ExternalMapDiagnostic,
) -> i32 {
    unsafe {
        if !valid(file) || (block.is_null() && length != 0) {
            return EINVAL;
        }
        drain_deferred_tlb_and_frees(true);
        let slice = if length == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(block, length)
        };
        let other = if !mm_other.is_null() && valid(mm_other) && mm_other != file {
            Some(&mut *mm_other)
        } else {
            None
        };
        let mut backend = KernelUvmBackend::default();
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let rc = match (&mut *file).ioctl(
            &Environment::PROPRIETARY_BUILD,
            &mut backend,
            command,
            slice,
            mm_same,
            other,
        ) {
            Ok(rc) => rc,
            Err(_) if backend.tlb_invalidate_failed => -110, // ETIMEDOUT
            Err(_) => EOPNOTSUPP,
        };
        ptr::write(diagnostic, backend.diagnostic);
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        rc
    }
}

/// nvidia_rs dma-buf export by GPU virtual address: the RM memory object of `[va, va + len)` in this UVM file's
/// VA space. 0 and the outputs written, or -ENOENT when no external mapping covers the range.
///
/// # Safety
/// `file` was initialized; the outputs are writable; the caller holds the UVM lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_external_object(
    file: *mut UvmFile,
    va: u64,
    len: u64,
    client: *mut u32,
    object: *mut u32,
    offset: *mut u64,
) -> i32 {
    unsafe {
        if !valid(file) || client.is_null() || object.is_null() || offset.is_null() {
            return EINVAL;
        }
        match (&*file).external_object(va, len) {
            Some((c, o, off)) => {
                ptr::write(client, c);
                ptr::write(object, o);
                ptr::write(offset, off);
                0
            }
            None => -2, // ENOENT
        }
    }
}

/// # Safety
/// `offset` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_route_status_offset(command: u32, offset: *mut usize) -> i32 {
    unsafe {
        if offset.is_null() {
            return EINVAL;
        }
        match ioctl::route_active(command) {
            Some(route) => {
                ptr::write(offset, route.status);
                0
            }
            None => ENOSYS,
        }
    }
}

/// # Safety
/// `file` was initialized; `vma` is the kernel `struct vm_area_struct *`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_mmap(
    file: *mut UvmFile,
    vma: *mut c_void,
    start: u64,
    end: u64,
    offset: u64,
    shared_rw: bool,
    same_mm: bool,
) -> i32 {
    unsafe {
        if !valid(file) || vma.is_null() {
            return EINVAL;
        }
        *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = vma;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let mut backend = KernelUvmBackend::default();
        let desc = Vma {
            start,
            end,
            offset,
            shared_rw,
            same_mm,
        };
        let rc = match (&mut *file).mmap(&Environment::PROPRIETARY_BUILD, &mut backend, &desc) {
            Ok(rc) => rc,
            Err(_) => EOPNOTSUPP,
        };
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = ptr::null_mut();
        rc
    }
}

/// # Safety
/// `file` was initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_vma_closed(file: *mut UvmFile, start: u64) {
    unsafe {
        if !valid(file) {
            return;
        }
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let mut backend = KernelUvmBackend::default();
        (&mut *file).vma_closed(&mut backend, start);
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
    }
}

/// # Safety
/// `file` was initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_release(file: *mut UvmFile) {
    unsafe {
        if !valid(file) {
            return;
        }
        let owner = file as usize;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = owner;
        let mut backend = KernelUvmBackend::default();
        let _ = (&mut *file).release(&mut backend);
        // Unmap managed ranges first: managed pages go only once unmapped and TLB-flushed
        // from every tree of the file, a kept one included.
        free_managed_ranges_for_owner(owner, true);
        // Tear down any remaining page trees of `owner` BEFORE finalizing semaphore pools so
        // an early error never frees semaphore backing unless every remaining tree is confirmed
        // unset and TLB-flushed, and any surviving kept trees stay keyed by exact index on
        // retained pools so later GPU quiescence reclaims them automatically.
        {
            let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
            for idx in 0..trees.len() {
                let is_owner = {
                    let tree = &trees.as_slice()[idx];
                    tree.active && tree.owner == owner
                };
                if !is_owner {
                    continue;
                }
                let keeps = trees.as_slice()[idx].keeps_memory();
                let destroyed_info = if keeps {
                    let tree = &mut trees.as_mut_slice()[idx];
                    mark_tree_kept(tree);
                    tree.owner = KEPT_OWNER;
                    None
                } else {
                    let token = trees.as_slice()[idx].token;
                    let client = (token >> 32) as u32;
                    let handle = token as u32;
                    let unset_ok =
                        rmapi_node::set_vaspace_page_directory(client, handle, None) == status::OK;
                    let tree = &mut trees.as_mut_slice()[idx];
                    if unset_ok && flush_tree_tlb(tree) {
                        let info = (tree.gpu_id, tree.gpu_incarnation, tree.pin_key);
                        tree.destroy();
                        Some(info)
                    } else {
                        mark_tree_kept(tree);
                        tree.owner = KEPT_OWNER;
                        None
                    }
                };
                if let Some((gpu_id, gpu_inc, pin_key)) = destroyed_info {
                    rmapi_node::release_uvm_pins_for_va_space(gpu_id, gpu_inc, pin_key);
                    let any_active_ge_64 = trees.as_slice().iter().skip(64).any(|t| t.active);
                    clear_destroyed_tree_bit(idx, any_active_ge_64);
                } else {
                    (&mut *ptr::addr_of_mut!(SEM_POOLS))
                        .record_pending_tree_for_live_owner_pools(owner, idx);
                }
            }
        }
        (&mut *ptr::addr_of_mut!(SEM_POOLS)).finish_owner_release(owner);
        drain_deferred_tlb_and_frees(true);
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
    }
}

/// Synchronously reclaims any `TreeHold::Kept` page trees whose GPU incarnation has confirmed
/// quiescence (called from `rmapi_node` before releasing `nv_rs_rmapi_node_lock` so a same-
/// attachment runtime restart cannot clear quiescence proof before reclaim runs).
///
/// # Safety
/// Caller holds `nv_rs_rmapi_node_lock` followed by `nv_rs_uvm_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_reclaim_kept_trees_locked() {
    if reclaim_kept_trees_locked() && TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire)
    {
        unsafe { nv_rs_uvm_schedule_deferred_drain() };
    }
}

/// Drains any pending GPU TLB flushes and deferred managed-range page frees
/// scheduled when `vma_closed` contended on `nv_rs_rmapi_lock`.
/// Returns `true` if `TLB_FLUSH_PENDING` remains set after a failed flush so
/// the C worker can schedule a bounded delayed retry.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_node_lock` followed by `nv_rs_uvm_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_drain_deferred_frees() -> bool {
    drain_deferred_tlb_and_frees(true)
}

/// Releases all dynamically allocated UVM kernel slabs on module unload.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_node_lock` followed by `nv_rs_uvm_lock` after
/// deregistering `/dev/nvidia-rs-uvm` and stopping fault polling.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_node_cleanup() {
    unsafe {
        let ranges = &mut *ptr::addr_of_mut!(MANAGED_RANGES);
        for slot in ranges.iter_mut() {
            free_managed_range_slot(slot, true);
        }
        drain_deferred_tlb_and_frees(true);
        ranges.clear_and_free();

        (&mut *ptr::addr_of_mut!(SEM_POOLS)).destroy_all();

        let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
        for tree in trees.iter_mut() {
            if tree.active {
                tree.destroy();
            } else {
                for page in tree.pages.iter() {
                    free_children(page.children);
                }
                tree.pages.clear_and_free();
            }
        }
        trees.clear_and_free();
        HAS_KEPT_TREES.store(false, core::sync::atomic::Ordering::Release);
    }
}
