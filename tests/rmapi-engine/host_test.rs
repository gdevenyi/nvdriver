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
    use crate::rmapi_engine::{ChannelTrack, LiveEngine, SetPageDirOutcome, UvmMapOutcome};
    use core::ffi::c_void;
    use nv_rs_core::uvm::mmu_v2;

    unsafe extern "C" {
        fn nv_rs_test_mock_reset();
        fn nv_rs_test_mock_set_fail_bus_flush(fail: i32);
        fn nv_rs_test_mock_fail_vram_write(vram_addr: u64, skip_hits: u32, fail_count: u32);
        fn nv_rs_test_mock_clear_write_log();
        fn nv_rs_test_mock_write_log_len() -> u32;
        fn nv_rs_test_mock_write_log_get(idx: u32) -> u64;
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

        // Switch page directory to new_root, copying old_root's PDE3[0] into new_root.
        let inst = 0x1_2000u64;
        assert_eq!(
            eng.uvm_set_page_directory(old_root, true, old_root, false, new_root, true, &[inst]),
            SetPageDirOutcome::Ok
        );
        assert!(!eng.has_mapped_global_root(new_root));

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
}
