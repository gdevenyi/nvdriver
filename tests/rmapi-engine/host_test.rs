//! Host test harness that compiles and runs the `#[cfg(test)]` suite in
//! `src/nvidia/kernel/rmapi_engine.rs` plus hardware-mocked rollback/teardown tests.
#![allow(dead_code)]

pub mod irq {
    use core::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct IrqCallbacks {
        pub mask: unsafe extern "C" fn(*mut c_void) -> i32,
        pub unmask: unsafe extern "C" fn(*mut c_void) -> i32,
        pub top: unsafe extern "C" fn(*mut c_void, u32) -> u32,
        pub thread: unsafe extern "C" fn(*mut c_void, u32),
    }

    pub const NONE: u32 = 0;
    pub const WAKE_THREAD: u32 = 2;
}

pub mod ga10x_events {
    use crate::irq::IrqCallbacks;
    use core::ffi::c_void;

    pub(crate) unsafe fn gv100_alone(_owner: *mut c_void, _pci: *mut c_void, _gpu: u32) -> i32 {
        -22
    }

    pub(crate) unsafe fn gv100_chain(
        _owner: *mut c_void,
        _pci: *mut c_void,
        _gpu: u32,
        _inner: &'static IrqCallbacks,
        _inner_ctx: *mut c_void,
    ) -> i32 {
        0
    }
}

pub mod rmapi_node {
    pub(crate) fn signal_hbm_instability(
        _gpu_id: u32,
        _reason: nv_rs_core::gpu::hbm_clock::HbmBackoffReason,
    ) {
    }
}

pub mod gsp_route {
    use nv_rs_abi::NvStatus;
    use nv_rs_core::rmapi::status;

    pub(crate) fn zero_video(_gpu: u32, _phys: u64, _bytes: u64) -> Option<bool> {
        None
    }

    pub(crate) fn take_pre_unmapped_dma(
        _gpu: u32,
        _root: u64,
        _space_id: u64,
        _va: u64,
        _size: u64,
    ) -> bool {
        false
    }

    pub(crate) fn ga10x_unmap_default_root(
        _gpu: u32,
        _va: u64,
        _size: u64,
        _restore_sparse: bool,
    ) -> Option<NvStatus> {
        Some(status::OK)
    }

    pub(crate) fn ga10x_gpu(_gpu: u32) -> bool {
        false
    }

    pub(crate) fn ga10x_unmap_root(
        _gpu: u32,
        _root: u64,
        _space_id: u64,
        _va: u64,
        _size: u64,
        _restore_sparse: bool,
    ) -> Option<NvStatus> {
        None
    }

    pub(crate) fn ga10x_has_vas_root(_gpu: u32, _root: u64) -> bool {
        false
    }

    pub(crate) fn ga10x_space_active(_gpu: u32, _root: u64, _space_id: u64) -> bool {
        false
    }
}

#[path = "../../src/nvidia/kernel/kernel_vec.rs"]
mod kernel_vec;

#[path = "../../src/nvidia/kernel/rmapi_engine.rs"]
mod rmapi_engine;

#[cfg(test)]
mod mock_hw_tests {
    use crate::rmapi_engine::{
        ChannelTrack, EngineArchMode, LiveEngine, SetPageDirOutcome, UvmMapOutcome,
    };
    use core::ffi::c_void;
    use nv_rs_abi::NvStatus;
    use nv_rs_core::gpu::legacy_hal::chip::ChipId;
    use nv_rs_core::rmapi::channel::{Engine, RunlistOwner};
    use nv_rs_core::rmapi::status;
    use nv_rs_core::uvm::mmu_v2;

    unsafe extern "C" {
        fn nv_rs_test_mock_reset();
        fn nv_rs_test_mock_set_fail_bus_flush(fail: i32);
        fn nv_rs_test_mock_set_mmu_ctrl(val: u32);
        fn nv_rs_test_mock_fail_vram_read(vram_addr: u64, skip_hits: u32, fail_count: u32);
        fn nv_rs_test_mock_fail_vram_write(vram_addr: u64, skip_hits: u32, fail_count: u32);
        fn nv_rs_test_mock_fail_vram_write2(vram_addr: u64, skip_hits: u32, fail_count: u32);
        fn nv_rs_test_mock_clear_write_log();
        fn nv_rs_test_mock_write_log_len() -> u32;
        fn nv_rs_test_mock_write_log_get(idx: u32) -> u64;
        fn nv_rs_test_mock_clear_read_log();
        fn nv_rs_test_mock_read_log_len() -> u32;
        fn nv_rs_test_mock_read_log_overflowed() -> bool;
        fn nv_rs_test_mock_read_log_get(idx: u32) -> u64;
        fn nv_rs_test_mock_vram_read32(phys: u64) -> u32;
        fn nv_rs_test_mock_vram_read64(phys: u64) -> u64;
        fn nv_rs_test_mock_vram_write32(phys: u64, val: u32);
        fn nv_rs_test_mock_vram_write64(phys: u64, val: u64);
    }

    fn make_active_v2_engine() -> LiveEngine {
        let mut eng = LiveEngine::new();
        eng.active = true;
        eng.gpu_id = 1;
        eng.pci = 0x1000usize as *mut c_void;
        // Top-down internal VRAM allocator (`vram_cursor` down to `vram_floor`).
        eng.vram_floor = 0x10_0000;
        eng.vram_cursor = 0x38_0000;
        // Use small 4 KiB-aligned global buffers so the mock 4 MiB VRAM suffices.
        eng.bundle_cb_phys = 0x2_0000;
        eng.pagepool_phys = 0x4_0000;
        eng.attrib_cb_phys = 0x8_0000;
        eng.attrib_cb_size = 0x2000;
        eng
    }

    fn read_v2_pte(pde3: u64, va: u64) -> u64 {
        let (i3, i2, i1, i0, ip) = mmu_v2::va_indices_4k(va);
        unsafe {
            let e3 = nv_rs_test_mock_vram_read64(pde3 + u64::from(i3) * 8);
            if (e3 & 0x6) == 0 {
                return 0;
            }
            let pde2 = ((e3 >> 8) & 0x01ff_ffff) << 12;
            let e2 = nv_rs_test_mock_vram_read64(pde2 + u64::from(i2) * 8);
            if (e2 & 0x6) == 0 {
                return 0;
            }
            let pde1 = ((e2 >> 8) & 0x01ff_ffff) << 12;
            let e1 = nv_rs_test_mock_vram_read64(pde1 + u64::from(i1) * 8);
            if (e1 & 0x6) == 0 {
                return 0;
            }
            let pde0 = ((e1 >> 8) & 0x01ff_ffff) << 12;
            let e0 = nv_rs_test_mock_vram_read64(pde0 + u64::from(i0) * 16 + 8);
            if (e0 & 0x6) == 0 {
                return 0;
            }
            let pt = ((e0 >> 8) & 0x01ff_ffff) << 12;
            nv_rs_test_mock_vram_read64(pt + u64::from(ip) * 8)
        }
    }

    #[test]
    fn v2_shared_pde3_rollback_preserves_old_root_global_mappings() {
        unsafe { nv_rs_test_mock_reset() };
        let mut eng = make_active_v2_engine();
        let old_root = 0x1_0000u64;
        let new_root = 0x1_1000u64;

        // Map global GR buffers into old_root.
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(old_root), UvmMapOutcome::Ok);
        assert!(eng.has_mapped_global_root(old_root));
        let bundle_pte_before = read_v2_pte(old_root, 0x1_0000_6000);
        let pagepool_pte_before = read_v2_pte(old_root, 0x1_0020_0000);
        let attrib_pte_before = read_v2_pte(old_root, 0x1_0100_0000);
        assert_ne!(bundle_pte_before & 1, 0);
        assert_ne!(pagepool_pte_before & 1, 0);
        assert_ne!(attrib_pte_before & 1, 0);

        // Switch page directory to new_root, copying old_root's confirmed PDE3[0] into new_root.
        // Committing a copy from a confirmed source MUST immediately record new_root as sharing
        // that confirmed branch.
        let inst = 0x1_2000u64;
        assert_eq!(
            eng.uvm_set_page_directory(old_root, true, old_root, false, new_root, true, &[inst]),
            SetPageDirOutcome::Ok
        );
        assert!(eng.has_mapped_global_root(new_root));

        // Bind maps globals onto new_root (which shares PDE3[0] with old_root), then rolls back.
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(new_root), UvmMapOutcome::Ok);
        assert!(eng.has_mapped_global_root(new_root));
        assert!(eng.uvm_unmap_global_ctx_in_pde3(new_root));
        assert!(!eng.has_mapped_global_root(new_root));
        assert!(eng.has_mapped_global_root(old_root));

        // Rolling back new_root MUST leave old_root's global-buffer PTEs completely intact.
        assert_eq!(read_v2_pte(old_root, 0x1_0000_6000), bundle_pte_before);
        assert_eq!(read_v2_pte(old_root, 0x1_0020_0000), pagepool_pte_before);
        assert_eq!(read_v2_pte(old_root, 0x1_0100_0000), attrib_pte_before);

        // Unmapping old_root (now the last live root referencing the shared PDE0) clears leaves.
        assert!(eng.uvm_unmap_global_ctx_in_pde3(old_root));
        assert!(!eng.has_mapped_global_root(old_root));
        assert_eq!(read_v2_pte(old_root, 0x1_0000_6000), 0);
        assert_eq!(read_v2_pte(old_root, 0x1_0020_0000), 0);
        assert_eq!(read_v2_pte(old_root, 0x1_0100_0000), 0);
    }

    #[test]
    fn page_directory_rollback_attempts_every_saved_instance_word() {
        unsafe { nv_rs_test_mock_reset() };
        let mut eng = make_active_v2_engine();
        let old_root = 0x1_0000u64;
        let new_root = 0x1_1000u64;
        let inst = 0x1_2000u64;

        // Pre-populate original instance-block PDB + subcontext-0 PDB words.
        unsafe {
            nv_rs_test_mock_vram_write32(inst + 0x200, 0xaaaa_0c00);
            nv_rs_test_mock_vram_write32(inst + 0x204, 0x0000_0011);
            nv_rs_test_mock_vram_write32(inst + 0x2a0, 0xbbbb_0c00);
            nv_rs_test_mock_vram_write32(inst + 0x2a4, 0x0000_0022);
            // Succeed on the forward writes to inst+0x200..0x2a4, then fail the bus flush so
            // rollback runs, and fail ONLY the rollback write to inst+0x200 (the 2nd write hit).
            nv_rs_test_mock_set_fail_bus_flush(1);
            nv_rs_test_mock_fail_vram_write(inst + 0x200, 1, 1);
            nv_rs_test_mock_clear_write_log();
        }

        let outcome = eng.uvm_set_page_directory(old_root, true, 0, false, new_root, true, &[inst]);
        assert_eq!(outcome, SetPageDirOutcome::FailedUnconfirmed);

        // Even though inst+0x200 restore failed, rollback MUST still restore 0x204, 0x2a0, 0x2a4.
        unsafe {
            assert_eq!(nv_rs_test_mock_vram_read32(inst + 0x204), 0x0000_0011);
            assert_eq!(nv_rs_test_mock_vram_read32(inst + 0x2a0), 0xbbbb_0c00);
            assert_eq!(nv_rs_test_mock_vram_read32(inst + 0x2a4), 0x0000_0022);
            let n = nv_rs_test_mock_write_log_len();
            let mut saw_200 = 0u32;
            let mut saw_204 = 0u32;
            let mut saw_2a0 = 0u32;
            let mut saw_2a4 = 0u32;
            for i in 0..n {
                match nv_rs_test_mock_write_log_get(i) {
                    x if x == inst + 0x200 => saw_200 += 1,
                    x if x == inst + 0x204 => saw_204 += 1,
                    x if x == inst + 0x2a0 => saw_2a0 += 1,
                    x if x == inst + 0x2a4 => saw_2a4 += 1,
                    _ => {}
                }
            }
            assert_eq!(saw_200, 2);
            assert_eq!(saw_204, 2);
            assert_eq!(saw_2a0, 2);
            assert_eq!(saw_2a4, 2);
        }
    }

    #[test]
    fn bulk_teardown_retains_tracked_channels_when_ccsr_bus_flush_fails() {
        unsafe { nv_rs_test_mock_reset() };
        let pci = 0x1000usize as *mut c_void;
        let mut eng = make_active_v2_engine();
        eng.pci = pci;
        eng.owner_pci_token = pci as usize;
        assert!(eng
            .tracked_channels
            .push(ChannelTrack {
                ch: 64,
                runlist: Some(0),
            })
            .is_some());
        assert!(eng
            .tracked_channels
            .push(ChannelTrack {
                ch: 65,
                runlist: Some(0),
            })
            .is_some());
        // Runlist 0 is already drained (`used_runlists = 0`), so step 4 writes CCSR=0 for both
        // channels, then checks `flush_bus_ok()`. Fail the bus flush: both channels must remain
        // tracked and `deactivate()` must report `false` (retryable).
        unsafe { nv_rs_test_mock_set_fail_bus_flush(1) };
        assert!(!eng.deactivate());
        assert!(eng.teardown_incomplete);
        assert_eq!(eng.tracked_channels.len(), 2);

        // Once the bus flush recovers, retry with `pci` reattached succeeds and drops both records.
        unsafe { nv_rs_test_mock_set_fail_bus_flush(0) };
        eng.pci = pci;
        assert!(eng.deactivate());
        assert!(!eng.teardown_incomplete);
        assert_eq!(eng.tracked_channels.len(), 0);
    }

    #[test]
    fn v2_chained_page_directory_switch_refreshes_shared_key_and_preserves_globals() {
        unsafe { nv_rs_test_mock_reset() };
        let mut eng = make_active_v2_engine();
        let root_a = 0x1_0000u64;
        let root_b = 0x1_1000u64;
        let root_c = 0x1_2000u64;
        let inst = 0x1_3000u64;

        // Independently map root_a and root_b so root_b initially caches its own PDE0 key.
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_a), UvmMapOutcome::Ok);
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_b), UvmMapOutcome::Ok);
        let pte_a_bundle = read_v2_pte(root_a, 0x1_0000_6000);
        let pte_a_pagepool = read_v2_pte(root_a, 0x1_0020_0000);
        let pte_a_attrib = read_v2_pte(root_a, 0x1_0100_0000);
        assert_ne!(pte_a_bundle & 1, 0);

        // Switch root_a -> root_b: copies root_a's PDE3[0] into root_b and refreshes root_b's
        // cached shared_pde_key to root_a's PDE0.
        assert_eq!(
            eng.uvm_set_page_directory(root_a, true, root_a, false, root_b, true, &[inst]),
            SetPageDirOutcome::Ok
        );
        // Retiring root_a MUST preserve root_b's shared global PTEs.
        assert!(eng.uvm_unmap_global_ctx_in_pde3(root_a));
        assert!(!eng.has_mapped_global_root(root_a));
        assert_eq!(read_v2_pte(root_b, 0x1_0000_6000), pte_a_bundle);
        assert_eq!(read_v2_pte(root_b, 0x1_0020_0000), pte_a_pagepool);
        assert_eq!(read_v2_pte(root_b, 0x1_0100_0000), pte_a_attrib);

        // Chain root_b -> root_c (sharing the same PDE0), then map root_c: must recognize the
        // refreshed shared key on root_b and reuse without clobbering root_b.
        assert_eq!(
            eng.uvm_set_page_directory(root_b, true, root_b, false, root_c, true, &[inst]),
            SetPageDirOutcome::Ok
        );
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_c), UvmMapOutcome::Ok);
        assert!(eng.uvm_unmap_global_ctx_in_pde3(root_c));
        assert_eq!(read_v2_pte(root_b, 0x1_0000_6000), pte_a_bundle);
        assert_eq!(read_v2_pte(root_b, 0x1_0020_0000), pte_a_pagepool);
        assert_eq!(read_v2_pte(root_b, 0x1_0100_0000), pte_a_attrib);

        // Now verify conservative rollback when another live root has an unknown key (0):
        // mark confirmed root_d with an unknown key (0), copy root_d -> root_b while failing
        // root_b's post-commit refresh read so root_b inherits key=0, forget root_d, then let
        // an untracked root_e sharing root_b's PDE3[0] fail mid-map during map(root_e).
        let root_d = 0x1_4000u64;
        let root_e = 0x1_5000u64;
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_d), UvmMapOutcome::Ok);
        let pte_d_bundle = read_v2_pte(root_d, 0x1_0000_6000);
        for slot in eng.mapped_global_roots.iter_mut() {
            if slot.root == root_d {
                slot.shared_pde_key = 0;
            }
        }
        // Fail the refresh PRAMIN read on root_b+0 (skip the initial pre-save read in
        // uvm_set_page_directory, fail the post-commit read_global_shared_pde_key read).
        unsafe { nv_rs_test_mock_fail_vram_read(root_b, 1, 1) };
        assert_eq!(
            eng.uvm_set_page_directory(root_d, true, root_d, false, root_b, true, &[inst]),
            SetPageDirOutcome::Ok
        );
        unsafe { nv_rs_test_mock_fail_vram_read(u64::MAX, 0, 0) };
        eng.forget_mapped_global_root(root_d);
        // Share root_b's PDE3[0] into an untracked root_e, then force a PTE write failure on the
        // 2nd page of BUNDLE_CB during uvm_map_global_ctx_in_pde3(root_e) -> rollback_v2_globals
        // MUST stay conservative because live root_b has key=0 and leave root_b's PTEs intact!
        unsafe {
            let e3 = nv_rs_test_mock_vram_read64(root_b);
            nv_rs_test_mock_vram_write64(root_e, e3);
        }
        let (i3, i2, i1, i0, ip) = mmu_v2::va_indices_4k(0x1_0000_7000);
        let pte_addr = unsafe {
            let e3 = nv_rs_test_mock_vram_read64(root_e + u64::from(i3) * 8);
            let pde2 = ((e3 >> 8) & 0x01ff_ffff) << 12;
            let e2 = nv_rs_test_mock_vram_read64(pde2 + u64::from(i2) * 8);
            let pde1 = ((e2 >> 8) & 0x01ff_ffff) << 12;
            let e1 = nv_rs_test_mock_vram_read64(pde1 + u64::from(i1) * 8);
            let pde0 = ((e1 >> 8) & 0x01ff_ffff) << 12;
            let e0 = nv_rs_test_mock_vram_read64(pde0 + u64::from(i0) * 16 + 8);
            let pt = ((e0 >> 8) & 0x01ff_ffff) << 12;
            pt + u64::from(ip) * 8
        };
        unsafe { nv_rs_test_mock_fail_vram_write(pte_addr, 0, 1) };
        assert_eq!(
            eng.uvm_map_global_ctx_in_pde3(root_e),
            UvmMapOutcome::FailedUnconfirmedRollback
        );
        unsafe { nv_rs_test_mock_fail_vram_write(u64::MAX, 0, 0) };
        assert_eq!(read_v2_pte(root_b, 0x1_0000_6000), pte_d_bundle);
    }

    fn prewire_v2_unpopulated_root(root: u64, pde2: u64, pde1: u64, pde0: u64) {
        let (i3, i2, i1, _, _) = mmu_v2::va_indices_4k(0x1_0000_6000);
        unsafe {
            nv_rs_test_mock_vram_write64(root + u64::from(i3) * 8, mmu_v2::make_single_pde(pde2, true));
            nv_rs_test_mock_vram_write64(pde2 + u64::from(i2) * 8, mmu_v2::make_single_pde(pde1, true));
            nv_rs_test_mock_vram_write64(pde1 + u64::from(i1) * 8, mmu_v2::make_single_pde(pde0, true));
        }
    }

    #[test]
    fn v2_copied_untracked_dest_retains_shared_ptes_after_source_forgotten() {
        unsafe { nv_rs_test_mock_reset() };
        let mut eng = make_active_v2_engine();
        let root_a = 0x1_0000u64;
        let root_b = 0x1_1000u64;
        let root_c = 0x1_2000u64;
        let inst = 0x1_3000u64;

        // Map confirmed globals onto root_a.
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_a), UvmMapOutcome::Ok);
        let pte_bundle = read_v2_pte(root_a, 0x1_0000_6000);
        let pte_pagepool = read_v2_pte(root_a, 0x1_0020_0000);
        let pte_attrib = read_v2_pte(root_a, 0x1_0100_0000);
        assert_ne!(pte_bundle & 1, 0);
        assert_ne!(pte_pagepool & 1, 0);
        assert_ne!(pte_attrib & 1, 0);

        // Copy confirmed root_a -> previously UNTRACKED root_b, then forget root_a.
        assert!(!eng.has_mapped_global_root(root_b));
        assert_eq!(
            eng.uvm_set_page_directory(root_a, true, root_a, false, root_b, true, &[inst]),
            SetPageDirOutcome::Ok
        );
        assert!(eng.has_mapped_global_root(root_b));
        eng.forget_mapped_global_root(root_a);
        assert!(!eng.has_mapped_global_root(root_a));

        // Another root_c sharing the same PDE3[0] enters rollback_v2_globals and unmap:
        // root_b's recorded sharing MUST prevent clearing root_b's global-buffer PTEs.
        unsafe {
            let e3 = nv_rs_test_mock_vram_read64(root_b);
            nv_rs_test_mock_vram_write64(root_c, e3);
        }
        assert_eq!(
            eng.test_rollback_v2_globals(root_c, 1, 0x1_0000_6000, 1),
            UvmMapOutcome::FailedRolledBack
        );
        assert_eq!(read_v2_pte(root_b, 0x1_0000_6000), pte_bundle);
        assert_eq!(read_v2_pte(root_b, 0x1_0020_0000), pte_pagepool);
        assert_eq!(read_v2_pte(root_b, 0x1_0100_0000), pte_attrib);

        assert!(eng.uvm_unmap_global_ctx_in_pde3(root_c));
        assert_eq!(read_v2_pte(root_b, 0x1_0000_6000), pte_bundle);
        assert_eq!(read_v2_pte(root_b, 0x1_0020_0000), pte_pagepool);
        assert_eq!(read_v2_pte(root_b, 0x1_0100_0000), pte_attrib);
    }

    #[test]
    fn v2_set_page_dir_from_unpopulated_fresh_root_never_skips_leaf_ptes() {
        unsafe { nv_rs_test_mock_reset() };
        let mut eng = make_active_v2_engine();
        let root_old = 0x1_0000u64;
        let root_fresh = 0x1_1000u64;
        let root_fresh_untracked = 0x1_2000u64;
        let root_untracked_dst = 0x1_3000u64;
        let inst = 0x1_4000u64;

        // 1. Copy unpopulated prewired root_fresh -> previously cached root_old:
        //    root_old MUST keep valid global-buffer leaf PTEs (reinstalled before switch),
        //    and a subsequent bind on root_fresh MUST end with all 3 leaf PTEs valid.
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_old), UvmMapOutcome::Ok);
        prewire_v2_unpopulated_root(root_fresh, 0x20_0000, 0x20_1000, 0x20_2000);
        assert_eq!(read_v2_pte(root_fresh, 0x1_0000_6000), 0);
        assert_eq!(read_v2_pte(root_fresh, 0x1_0020_0000), 0);
        assert_eq!(read_v2_pte(root_fresh, 0x1_0100_0000), 0);

        assert_eq!(
            eng.uvm_set_page_directory(root_fresh, true, root_fresh, false, root_old, true, &[inst]),
            SetPageDirOutcome::Ok
        );
        assert_ne!(read_v2_pte(root_old, 0x1_0000_6000) & 1, 0);
        assert_ne!(read_v2_pte(root_old, 0x1_0020_0000) & 1, 0);
        assert_ne!(read_v2_pte(root_old, 0x1_0100_0000) & 1, 0);

        // Even if root_old is unmapped before root_fresh binds, root_fresh MUST write all 3 leaves.
        assert!(eng.uvm_unmap_global_ctx_in_pde3(root_old));
        assert_eq!(read_v2_pte(root_fresh, 0x1_0000_6000), 0);
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_fresh), UvmMapOutcome::Ok);
        assert_ne!(read_v2_pte(root_fresh, 0x1_0000_6000) & 1, 0);
        assert_ne!(read_v2_pte(root_fresh, 0x1_0020_0000) & 1, 0);
        assert_ne!(read_v2_pte(root_fresh, 0x1_0100_0000) & 1, 0);

        // 2. If switching unpopulated root_fresh2 -> cached root_old fails on instance write,
        //    both root_old's prior mappings and root_fresh2's clean unmapped state roll back.
        let root_old2 = 0x1_5000u64;
        let root_fresh2 = 0x1_6000u64;
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_old2), UvmMapOutcome::Ok);
        let old2_bundle = read_v2_pte(root_old2, 0x1_0000_6000);
        prewire_v2_unpopulated_root(root_fresh2, 0x20_4000, 0x20_5000, 0x20_6000);
        unsafe { nv_rs_test_mock_fail_vram_write(inst + 0x200, 0, 1) };
        assert_eq!(
            eng.uvm_set_page_directory(
                root_fresh2,
                true,
                root_fresh2,
                false,
                root_old2,
                true,
                &[inst]
            ),
            SetPageDirOutcome::FailedRolledBack
        );
        unsafe { nv_rs_test_mock_fail_vram_write(u64::MAX, 0, 0) };
        assert_eq!(read_v2_pte(root_old2, 0x1_0000_6000), old2_bundle);
        assert!(!eng.has_mapped_global_root(root_fresh2));
        assert_eq!(read_v2_pte(root_fresh2, 0x1_0000_6000), 0);
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_fresh2), UvmMapOutcome::Ok);
        assert_ne!(read_v2_pte(root_fresh2, 0x1_0000_6000) & 1, 0);
        assert_ne!(read_v2_pte(root_fresh2, 0x1_0020_0000) & 1, 0);
        assert_ne!(read_v2_pte(root_fresh2, 0x1_0100_0000) & 1, 0);

        // 3. Copy unpopulated prewired root_fresh_untracked -> untracked root_untracked_dst:
        //    NEITHER may be marked confirmed, so binding root_fresh_untracked writes all 3 leaves.
        prewire_v2_unpopulated_root(root_fresh_untracked, 0x20_8000, 0x20_9000, 0x20_a000);
        assert_eq!(
            eng.uvm_set_page_directory(
                root_fresh_untracked,
                true,
                root_fresh_untracked,
                false,
                root_untracked_dst,
                true,
                &[inst]
            ),
            SetPageDirOutcome::Ok
        );
        assert!(!eng.has_mapped_global_root(root_untracked_dst));
        assert!(!eng.has_mapped_global_root(root_fresh_untracked));
        assert_eq!(read_v2_pte(root_fresh_untracked, 0x1_0000_6000), 0);
        assert_eq!(
            eng.uvm_map_global_ctx_in_pde3(root_fresh_untracked),
            UvmMapOutcome::Ok
        );
        assert_ne!(read_v2_pte(root_fresh_untracked, 0x1_0000_6000) & 1, 0);
        assert_ne!(read_v2_pte(root_fresh_untracked, 0x1_0020_0000) & 1, 0);
        assert_ne!(read_v2_pte(root_fresh_untracked, 0x1_0100_0000) & 1, 0);
    }

    struct EmptyRunlist;
    impl RunlistOwner for EmptyRunlist {
        fn submit_runlist(&self, _engine: &mut dyn Engine, _gpu: u32, _runlist: u32) -> NvStatus {
            status::OK
        }
    }

    #[test]
    fn maxwell_context_clone_rejects_failed_header_write_and_bus_flush_without_publishing() {
        unsafe { nv_rs_test_mock_reset() };
        let mut eng = make_active_v2_engine();
        eng.arch_mode = EngineArchMode::Maxwell(ChipId::Gm107);
        eng.gr_ctx_vram = 0x20_0000;
        eng.gr_ctx_sizes[0].size = 0x1000;
        unsafe {
            nv_rs_test_mock_vram_write32(eng.gr_ctx_vram + 0x10, 0xdead_beef);
            nv_rs_test_mock_vram_write32(eng.gr_ctx_vram + 0x1c, 0x5555_aaaa);
        }

        // 1. Fresh-slot path: fail the header reset write to MAIN+0x1c (skip the copy write).
        let dst1 = eng.vram_cursor - 0x1000;
        unsafe { nv_rs_test_mock_fail_vram_write(dst1 + 0x1c, 1, 1) };
        assert_eq!(
            eng.gr_context_buffer_for_group(10, &EmptyRunlist),
            Err(status::INVALID_STATE)
        );
        assert!(eng.tsg_gr_ctxs.iter().all(|s| !s.active || s.group_id != 10));
        assert_eq!(eng.vram_cursor, dst1);
        unsafe { nv_rs_test_mock_fail_vram_write(u64::MAX, 0, 0) };

        // 2. Retry path (reuses dst1): fail the checked bus flush after header writes without
        //    advancing vram_cursor.
        unsafe { nv_rs_test_mock_set_fail_bus_flush(1) };
        assert_eq!(
            eng.gr_context_buffer_for_group(11, &EmptyRunlist),
            Err(status::INVALID_STATE)
        );
        assert!(eng.tsg_gr_ctxs.iter().all(|s| !s.active || s.group_id != 11));
        assert_eq!(eng.vram_cursor, dst1);
        unsafe { nv_rs_test_mock_set_fail_bus_flush(0) };

        // 3. Succeeds once writes + flush succeed, reusing dst1 without leaking VRAM.
        let (vram12, sz12) = eng
            .gr_context_buffer_for_group(12, &EmptyRunlist)
            .expect("fresh Maxwell clone should succeed");
        assert_eq!((vram12, sz12), (dst1, 0x1000));
        assert_eq!(eng.vram_cursor, dst1);
        unsafe {
            assert_eq!(nv_rs_test_mock_vram_read32(vram12 + 0x10), 0);
            assert_eq!(nv_rs_test_mock_vram_read32(vram12 + 0x1c), 1);
        }

        // 4. Reused-slot path: deactivate slot 12 (retaining vram12), then fail MAIN+0x1c header
        //    write and bus flush in turn; neither may publish the new TSG group.
        eng.tsg_gr_ctxs.as_mut_slice()[0].active = false;
        unsafe { nv_rs_test_mock_fail_vram_write(vram12 + 0x1c, 1, 1) };
        assert_eq!(
            eng.gr_context_buffer_for_group(13, &EmptyRunlist),
            Err(status::INVALID_STATE)
        );
        assert!(!eng.tsg_gr_ctxs.as_slice()[0].active);
        unsafe { nv_rs_test_mock_fail_vram_write(u64::MAX, 0, 0) };

        unsafe { nv_rs_test_mock_set_fail_bus_flush(1) };
        assert_eq!(
            eng.gr_context_buffer_for_group(14, &EmptyRunlist),
            Err(status::INVALID_STATE)
        );
        assert!(!eng.tsg_gr_ctxs.as_slice()[0].active);
        unsafe { nv_rs_test_mock_set_fail_bus_flush(0) };

        // 5. Reused-slot path succeeds when healthy, reusing vram12 with MAIN+0x1c == 1.
        let (vram15, sz15) = eng
            .gr_context_buffer_for_group(15, &EmptyRunlist)
            .expect("reused Maxwell clone should succeed");
        assert_eq!((vram15, sz15), (vram12, 0x1000));
        assert!(eng.tsg_gr_ctxs.as_slice()[0].active);
        assert_eq!(eng.tsg_gr_ctxs.as_slice()[0].group_id, 15);
        unsafe {
            assert_eq!(nv_rs_test_mock_vram_read32(vram15 + 0x1c), 1);
        }
    }

    #[test]
    fn fresh_gr_ctx_pramin_copy_failure_keeps_vram_reusable_without_advancing_cursor() {
        unsafe { nv_rs_test_mock_reset() };
        let mut eng = make_active_v2_engine();
        eng.gr_ctx_vram = 0x20_0000;
        eng.gr_ctx_sizes[0].size = 0x1000;
        unsafe {
            nv_rs_test_mock_vram_write32(eng.gr_ctx_vram + 0x40, 0x1234_5678);
        }

        let expected_phys = eng.vram_cursor - 0x1000;
        // Inject a checked PRAMIN source read failure during clone_gr_ctx_pramin.
        unsafe { nv_rs_test_mock_fail_vram_read(eng.gr_ctx_vram, 0, 1) };
        assert_eq!(
            eng.gr_context_buffer_for_group(20, &EmptyRunlist),
            Err(status::INVALID_STATE)
        );
        assert_eq!(eng.vram_cursor, expected_phys);
        assert_eq!(eng.tsg_gr_ctxs.len(), 1);
        assert!(!eng.tsg_gr_ctxs.as_slice()[0].active);
        assert_eq!(eng.tsg_gr_ctxs.as_slice()[0].vram, expected_phys);
        unsafe { nv_rs_test_mock_fail_vram_read(u64::MAX, 0, 0) };

        // Retry after the transient error clears MUST reuse the exact same main_phys
        // without advancing vram_cursor.
        let (phys, sz) = eng
            .gr_context_buffer_for_group(21, &EmptyRunlist)
            .expect("retry after transient PRAMIN read failure should reuse slot");
        assert_eq!((phys, sz), (expected_phys, 0x1000));
        assert_eq!(eng.vram_cursor, expected_phys);
        assert_eq!(eng.tsg_gr_ctxs.len(), 1);
        assert!(eng.tsg_gr_ctxs.as_slice()[0].active);
        assert_eq!(eng.tsg_gr_ctxs.as_slice()[0].group_id, 21);
        unsafe {
            assert_eq!(nv_rs_test_mock_vram_read32(phys + 0x40), 0x1234_5678);
        }
    }

    #[test]
    fn v2_set_page_dir_rejects_live_gpfifo_overlap_without_overwriting_ptes() {
        unsafe { nv_rs_test_mock_reset() };
        let mut eng = make_active_v2_engine();
        let root_dst = 0x10_0000;
        let root_src = 0x10_1000;
        let inst = 0x12_0000;

        // Establish confirmed globals on root_dst first.
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_dst), UvmMapOutcome::Ok);
        assert!(eng.has_mapped_global_root(root_dst));

        // Prewire unconfirmed root_src with a live 4K translation at 0x1_0000_6000
        // (the start of BUNDLE_CB, e.g. a colliding GPFIFO ring).
        let src_pde2 = 0x20_0000;
        let src_pde1 = 0x20_1000;
        let src_pde0 = 0x20_2000;
        let src_pt4k = 0x20_3000;
        prewire_v2_unpopulated_root(root_src, src_pde2, src_pde1, src_pde0);
        let live_pte: u64 = 0x1 | (0x33_4400u64 >> 12 << 8);
        unsafe {
            let e0_small = 0x2u64 | ((src_pt4k >> 12) << 8);
            nv_rs_test_mock_vram_write32(src_pde0 + 8, e0_small as u32);
            nv_rs_test_mock_vram_write32(src_pde0 + 12, (e0_small >> 32) as u32);
            // VA 0x1_0000_6000 -> ip = 6
            nv_rs_test_mock_vram_write32(src_pt4k + 6 * 8, live_pte as u32);
            nv_rs_test_mock_vram_write32(src_pt4k + 6 * 8 + 4, (live_pte >> 32) as u32);
        }

        // Switching root_src -> root_dst MUST fail cleanly BEFORE writing any source PTEs.
        assert_eq!(
            eng.uvm_set_page_directory(root_src, true, root_src, false, root_dst, true, &[inst]),
            SetPageDirOutcome::FailedRolledBack
        );
        assert_eq!(read_v2_pte(root_src, 0x1_0000_6000), live_pte);
        assert!(!eng.has_mapped_global_root(root_src));
        assert!(eng.has_mapped_global_root(root_dst));
    }

    #[test]
    fn v2_set_page_dir_rollback_preserves_source_globals_when_dst_pde_restore_fails() {
        unsafe { nv_rs_test_mock_reset() };
        let mut eng = make_active_v2_engine();
        let root_dst = 0x10_0000;
        let root_src = 0x10_1000;
        let inst = 0x12_0000;

        // 1. Confirmed destination root_dst + unpopulated prewired source root_src.
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_dst), UvmMapOutcome::Ok);
        prewire_v2_unpopulated_root(root_src, 0x20_4000, 0x20_5000, 0x20_6000);

        // Fail instance write (inst + 0x200) to trigger SET rollback, AND fail restoring
        // root_dst's PDE3[0] during rollback (skip the initial copy write at count=1).
        unsafe {
            nv_rs_test_mock_fail_vram_write(inst + 0x200, 0, 1);
        }
        // First check normal rollback when destination PDE restore succeeds: source globals are
        // cleaned up cleanly.
        assert_eq!(
            eng.uvm_set_page_directory(root_src, true, root_src, false, root_dst, true, &[inst]),
            SetPageDirOutcome::FailedRolledBack
        );
        assert_eq!(read_v2_pte(root_src, 0x1_0000_6000), 0);
        assert!(!eng.has_mapped_global_root(root_src));
        unsafe { nv_rs_test_mock_fail_vram_write(u64::MAX, 0, 0) };

        // 2. Instance-write error triggers rollback AFTER full src -> dst PDE copy, and restoring
        //    root_dst's low PDE word fails, leaving root_dst still walking root_src's branch.
        unsafe {
            nv_rs_test_mock_fail_vram_write(inst + 0x200, 0, 1);
            // Skip write #0 (copy src_lo -> root_dst + 0), fail write #1 (rollback restore).
            nv_rs_test_mock_fail_vram_write2(root_dst, 1, 1);
        }
        assert_eq!(
            eng.uvm_set_page_directory(root_src, true, root_src, false, root_dst, true, &[inst]),
            SetPageDirOutcome::FailedUnconfirmed
        );
        unsafe {
            nv_rs_test_mock_fail_vram_write(u64::MAX, 0, 0);
            nv_rs_test_mock_fail_vram_write2(u64::MAX, 0, 0);
        }
        // root_dst STILL resolves root_src's branch, and root_src's global leaf PTEs MUST
        // remain valid and tracked so live channels on root_dst keep valid global mappings.
        let src_bundle = read_v2_pte(root_src, 0x1_0000_6000);
        let src_pagepool = read_v2_pte(root_src, 0x1_0020_0000);
        let src_attrib = read_v2_pte(root_src, 0x1_0100_0000);
        assert_ne!(src_bundle & 1, 0);
        assert_ne!(src_pagepool & 1, 0);
        assert_ne!(src_attrib & 1, 0);
        assert_eq!(read_v2_pte(root_dst, 0x1_0000_6000), src_bundle);
        assert_eq!(read_v2_pte(root_dst, 0x1_0020_0000), src_pagepool);
        assert_eq!(read_v2_pte(root_dst, 0x1_0100_0000), src_attrib);
        assert!(eng.has_mapped_global_root(root_src));
    }

    #[test]
    fn v2_set_page_dir_accepts_driver_owned_global_ptes_after_forget_or_partial_rollback() {
        unsafe { nv_rs_test_mock_reset() };
        let mut eng = make_active_v2_engine();
        let root_src = 0x10_0000;
        let root_dst1 = 0x10_1000;
        let root_dst2 = 0x10_2000;
        let inst = 0x12_0000;

        // 1. Confirmed dst1 + unpopulated prewired src: SET populates src, updates dst1,
        //    and forgets src from mapped_global_roots while leaving valid driver-owned leaves.
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_dst1), UvmMapOutcome::Ok);
        prewire_v2_unpopulated_root(root_src, 0x20_0000, 0x20_1000, 0x20_2000);
        assert_eq!(
            eng.uvm_set_page_directory(root_src, true, root_src, false, root_dst1, true, &[inst]),
            SetPageDirOutcome::Ok
        );
        assert!(!eng.has_mapped_global_root(root_src));
        assert_ne!(read_v2_pte(root_src, 0x1_0000_6000) & 1, 0);

        // 2. Forget-only retirement of dst1 leaves driver-owned leaves in root_src without any
        //    mapped_global_roots entry referencing root_src's PDE0.
        eng.forget_mapped_global_root(root_dst1);

        // 3. A subsequent legal SET from root_src to an independent confirmed root_dst2 MUST
        //    accept the driver's own global PTEs in root_src and succeed cleanly.
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_dst2), UvmMapOutcome::Ok);
        assert_eq!(
            eng.uvm_set_page_directory(root_src, true, root_src, false, root_dst2, true, &[inst]),
            SetPageDirOutcome::Ok
        );
        assert!(eng.has_mapped_global_root(root_dst2));
        assert_eq!(
            read_v2_pte(root_dst2, 0x1_0000_6000),
            read_v2_pte(root_src, 0x1_0000_6000)
        );
    }

    #[test]
    fn maxwell_quarter_small_pt_bounds_rejected_before_oob_read() {
        use nv_rs_core::gpu::legacy_hal::mmu_v1;
        unsafe { nv_rs_test_mock_reset() };
        let mut eng = make_active_v2_engine();
        eng.arch_mode = EngineArchMode::Maxwell(ChipId::Gm107);
        // Set NV_PFB_PRI_MMU_CTRL bit 0 for 64 KiB big-page mode (big_shift = 16),
        // bits 23:16 nonzero for wait_pascal_mmu, and bit 15 clear (not busy).
        unsafe { nv_rs_test_mock_set_mmu_ctrl(0x00ff_0001) };
        let root_dst = 0x10_0000;
        let root_src = 0x10_4000;
        let inst = 0x12_0000;

        // Establish confirmed globals on root_dst first.
        assert_eq!(eng.uvm_map_global_ctx_in_pde3(root_dst), UvmMapOutcome::Ok);

        // Populate root_src's PDE for 0x1_0000_0000 (index 64 in 64 KiB mode) with a Quarter
        // small page table (4,096 entries -> max index 4,095), which cannot cover ATTRIBUTE_CB
        // at 0x1_0100_0000 (small_pte_index == 4,096).
        let walk = mmu_v1::walk_va(0x1_0000_6000, 16).unwrap();
        let raw_pde = mmu_v1::encode_pde_multi(mmu_v1::PdeMultiParams {
            size: mmu_v1::PdeSize::Quarter,
            aperture_small: mmu_v1::PdeAperture::VideoMemory,
            addr_small: 0x18_0000,
            vol_small: false,
            aperture_big: mmu_v1::PdeAperture::Invalid,
            addr_big: 0,
            vol_big: false,
        });
        unsafe {
            nv_rs_test_mock_vram_write64(root_src + u64::from(walk.pde_index) * 8, raw_pde);
        }

        // Preflight MUST reject the undersized Quarter table before any OOB read or write.
        let pde_phys = root_src + u64::from(walk.pde_index) * 8;
        let oob_small_pte_phys = 0x18_0000u64 + 4096 * 8;
        unsafe {
            nv_rs_test_mock_clear_read_log();
            nv_rs_test_mock_clear_write_log();
        }
        assert_eq!(
            eng.uvm_set_page_directory(root_src, true, root_src, false, root_dst, true, &[inst]),
            SetPageDirOutcome::FailedRolledBack
        );
        unsafe {
            assert!(!nv_rs_test_mock_read_log_overflowed());
            assert_eq!(
                nv_rs_test_mock_write_log_len(),
                0,
                "preflight must reject undersized Quarter small PT before writing VRAM"
            );
            let n_reads = nv_rs_test_mock_read_log_len();
            assert!(n_reads > 0, "expected preflight to inspect root_src PDE");
            let mut saw_pde_read = false;
            for i in 0..n_reads {
                let addr = nv_rs_test_mock_read_log_get(i);
                if addr == pde_phys || addr == pde_phys + 4 {
                    saw_pde_read = true;
                }
                assert!(
                    !(addr >= oob_small_pte_phys && addr < oob_small_pte_phys + 8),
                    "preflight read OOB Quarter small-PT entry 4096 at {addr:#x}"
                );
            }
            assert!(
                saw_pde_read,
                "expected read log to contain root_src PDE at {pde_phys:#x}"
            );
        }
    }
}
