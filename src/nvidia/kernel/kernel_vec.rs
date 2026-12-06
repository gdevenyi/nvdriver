//! Reusable `no_std` growable kernel slab (`KernelVec<T>`) backed by
//! `nv_rs_uvm_kvzalloc` / `nv_rs_uvm_kvfree`.
//!
//! Growth and insertion copy bytes using byte-wise volatile reads/writes on
//! `MaybeUninit<u8>` so LLVM never emits `memcpy`/`memset`/`memmove` GOT
//! relocations or SIMD vector instructions in `nvidia_rs.ko`.
use core::ffi::c_void;
use core::mem::{self, MaybeUninit};
use core::{ptr, slice};

unsafe extern "C" {
    fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_uvm_kvfree(ptr: *mut c_void);
}

const INITIAL_CAP: usize = 8;

/// Growable kernel-heap array with zero static BSS footprint.
pub struct KernelVec<T> {
    ptr: *mut T,
    len: usize,
    cap: usize,
}

impl<T> KernelVec<T> {
    pub const fn new() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[allow(dead_code)]
    pub fn cap(&self) -> usize {
        self.cap
    }

    #[inline]
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.ptr.is_null() || self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` points to `self.cap >= self.len` initialized elements
            // allocated via `nv_rs_uvm_kvzalloc`.
            unsafe { slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.ptr.is_null() || self.len == 0 {
            &mut []
        } else {
            // SAFETY: exclusive `&mut self`; `self.ptr` holds `self.len` initialized elements.
            unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn iter(&self) -> slice::Iter<'_, T> {
        self.as_slice().iter()
    }

    #[inline]
    pub fn iter_mut(&mut self) -> slice::IterMut<'_, T> {
        self.as_mut_slice().iter_mut()
    }

    /// Grows the backing buffer until `self.cap >= required`, doubling capacity each step
    /// (starting from `INITIAL_CAP`) and copying existing elements byte-wise.
    /// Returns `false` if allocation fails, `size_of::<T>() == 0`, or size arithmetic overflows.
    #[inline(never)]
    fn grow_to(&mut self, required: usize) -> bool {
        if self.cap >= required {
            return true;
        }
        let elem_size = mem::size_of::<T>();
        if elem_size == 0 {
            return false;
        }
        let mut new_cap = if self.cap == 0 { INITIAL_CAP } else { self.cap };
        while new_cap < required {
            new_cap = match new_cap.checked_mul(2) {
                Some(c) => c,
                None => required,
            };
        }
        let Some(new_bytes) = new_cap.checked_mul(elem_size) else {
            return false;
        };
        // SAFETY: `nv_rs_uvm_kvzalloc` returns zeroed `kvzalloc` memory or NULL on OOM.
        let new_raw = unsafe { nv_rs_uvm_kvzalloc(new_bytes) };
        if new_raw.is_null() {
            return false;
        }
        if !self.ptr.is_null() && self.len > 0 {
            let old_bytes = self.len * elem_size;
            let src = self.ptr.cast::<MaybeUninit<u8>>();
            let dst = new_raw.cast::<MaybeUninit<u8>>();
            // Byte-wise volatile copy prevents LLVM from emitting `memcpy` GOT relocations
            // or SIMD instructions while preserving any struct padding bytes.
            for i in 0..old_bytes {
                // SAFETY: `src` has `old_bytes` valid bytes and `dst` has `new_bytes >= old_bytes`
                // writable bytes; allocations are disjoint.
                unsafe {
                    ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
                }
            }
        }
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `nv_rs_uvm_kvzalloc`.
            unsafe { nv_rs_uvm_kvfree(self.ptr.cast()) };
        }
        self.ptr = new_raw.cast::<T>();
        self.cap = new_cap;
        true
    }

    /// Ensures capacity for at least one additional element, doubling capacity on growth.
    /// Returns `false` if allocation fails or overflows.
    #[inline(never)]
    pub fn reserve_one(&mut self) -> bool {
        let Some(required) = self.len.checked_add(1) else {
            return false;
        };
        self.grow_to(required)
    }

    /// Ensures capacity for at least `additional` more elements beyond `self.len`.
    /// Returns `false` if allocation fails or overflows.
    #[inline(never)]
    #[allow(dead_code)]
    pub fn reserve(&mut self, additional: usize) -> bool {
        let Some(required) = self.len.checked_add(additional) else {
            return false;
        };
        self.grow_to(required)
    }

    /// Appends `value` to the end of the slab, growing if needed, and returns its index.
    #[inline(never)]
    pub fn push(&mut self, value: T) -> Option<usize> {
        if !self.reserve_one() {
            return None;
        }
        let idx = self.len;
        let elem_size = mem::size_of::<T>();
        let src = ptr::addr_of!(value).cast::<MaybeUninit<u8>>();
        // SAFETY: `idx < self.cap` and `self.ptr` is valid for `self.cap` elements.
        let dst = unsafe { self.ptr.add(idx) }.cast::<MaybeUninit<u8>>();
        for i in 0..elem_size {
            // SAFETY: copying `elem_size` bytes from live local `value` into disjoint slot.
            unsafe {
                ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
            }
        }
        mem::forget(value);
        self.len += 1;
        Some(idx)
    }

    /// Retains only elements satisfying `keep`, dropping rejected values in place and
    /// compacting surviving elements via byte-wise volatile copies so LLVM never emits
    /// `memcpy`/`memmove` GOT relocations.
    #[inline(never)]
    pub fn retain<F: FnMut(&T) -> bool>(&mut self, mut keep: F) {
        if self.ptr.is_null() || self.len == 0 {
            return;
        }
        let elem_size = mem::size_of::<T>();
        let orig_len = self.len;
        // Clear `len` while compacting so an unwind inside `keep` or `Drop` cannot
        // observe duplicate or already-dropped slots.
        self.len = 0;
        let mut write = 0usize;
        for read in 0..orig_len {
            // SAFETY: `read < orig_len <= self.cap` and slot `read` is initialized.
            let elem_ptr = unsafe { self.ptr.add(read) };
            let keep_elem = unsafe { keep(&*elem_ptr) };
            if keep_elem {
                if write != read {
                    let src = elem_ptr.cast::<MaybeUninit<u8>>();
                    let dst = unsafe { self.ptr.add(write) }.cast::<MaybeUninit<u8>>();
                    for i in 0..elem_size {
                        // SAFETY: `write < read`, so slots are disjoint within `self.ptr`,
                        // and slot `write` was already moved out or dropped.
                        unsafe {
                            ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
                        }
                    }
                }
                write += 1;
            } else {
                // SAFETY: slot `read` is initialized and rejected; drop it once in place
                // before it is overwritten or left beyond the compacted length.
                unsafe { ptr::drop_in_place(elem_ptr) };
            }
        }
        self.len = write;
    }

    /// Truncates the slab length to `new_len` for `Copy` elements without freeing backing storage.
    #[inline]
    pub fn truncate(&mut self, new_len: usize)
    where
        T: Copy,
    {
        if new_len < self.len {
            self.len = new_len;
        }
    }

    /// Resets the logical length to 0 while keeping the allocated backing buffer and capacity.
    /// Caller is responsible for releasing any resources owned by elements first.
    #[inline]
    #[allow(dead_code)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Frees the backing kernel allocation and resets length/capacity to 0.
    /// Caller is responsible for releasing any resources owned by elements first.
    pub fn clear_and_free(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `nv_rs_uvm_kvzalloc`.
            unsafe { nv_rs_uvm_kvfree(self.ptr.cast()) };
        }
        self.ptr = ptr::null_mut();
        self.len = 0;
        self.cap = 0;
    }

    /// Resets `len` to 0 while keeping the allocated buffer for reuse.
    #[inline]
    pub fn clear_len(&mut self) {
        self.len = 0;
    }

    /// Ensures capacity for at least `min_cap` elements without modifying `len`.
    #[inline(never)]
    pub fn reserve_total(&mut self, min_cap: usize) -> bool {
        if self.cap >= min_cap {
            return true;
        }
        let elem_size = mem::size_of::<T>();
        if elem_size == 0 {
            return false;
        }
        let mut new_cap = if self.cap == 0 { INITIAL_CAP } else { self.cap };
        while new_cap < min_cap {
            new_cap = match new_cap.checked_mul(2) {
                Some(c) => c,
                None => min_cap,
            };
            if new_cap == min_cap {
                break;
            }
        }
        let Some(new_bytes) = new_cap.checked_mul(elem_size) else {
            return false;
        };
        let new_raw = unsafe { nv_rs_uvm_kvzalloc(new_bytes) };
        if new_raw.is_null() {
            return false;
        }
        if !self.ptr.is_null() && self.len > 0 {
            let old_bytes = self.len * elem_size;
            let src = self.ptr.cast::<MaybeUninit<u8>>();
            let dst = new_raw.cast::<MaybeUninit<u8>>();
            for i in 0..old_bytes {
                unsafe {
                    ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
                }
            }
        }
        if !self.ptr.is_null() {
            unsafe { nv_rs_uvm_kvfree(self.ptr.cast()) };
        }
        self.ptr = new_raw.cast::<T>();
        self.cap = new_cap;
        true
    }
}

impl<T: Copy> KernelVec<T> {
    /// Pops and returns the last element, if non-empty.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        Some(unsafe { ptr::read_volatile(self.ptr.add(self.len)) })
    }
}

/// Scope-guarded [`KernelVec`] that frees its kernel allocation when dropped.
pub struct AutoKernelVec<T>(pub KernelVec<T>);

impl<T> AutoKernelVec<T> {
    pub const fn new() -> Self {
        Self(KernelVec::new())
    }
}

impl<T> Drop for AutoKernelVec<T> {
    fn drop(&mut self) {
        self.0.clear_and_free();
    }
}

impl KernelVec<usize> {
    /// Allocates a zero-initialized slab of `count` `usize` elements (for which the all-zero
    /// bit pattern is always valid). Returns `None` on zero length, overflow, or OOM.
    #[inline(never)]
    pub fn new_zeroed(count: usize) -> Option<Self> {
        if count == 0 {
            return None;
        }
        let bytes = count.checked_mul(mem::size_of::<usize>())?;
        // SAFETY: `nv_rs_uvm_kvzalloc` returns zeroed memory or NULL on OOM, and `0usize` is valid.
        let raw = unsafe { nv_rs_uvm_kvzalloc(bytes) };
        if raw.is_null() {
            return None;
        }
        Some(Self {
            ptr: raw.cast::<usize>(),
            len: count,
            cap: count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    const HDR: usize = mem::size_of::<usize>() * 2;

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void {
        if size == 0 {
            return ptr::null_mut();
        }
        let Some(total) = size.checked_add(HDR) else {
            return ptr::null_mut();
        };
        let Ok(layout) = Layout::from_size_align(total, 16) else {
            return ptr::null_mut();
        };
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            return ptr::null_mut();
        }
        unsafe {
            *(raw.cast::<usize>()) = total;
            raw.add(HDR).cast::<c_void>()
        }
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_uvm_kvfree(p: *mut c_void) {
        if p.is_null() {
            return;
        }
        unsafe {
            let base = p.cast::<u8>().sub(HDR);
            let total = *(base.cast::<usize>());
            let layout = Layout::from_size_align_unchecked(total, 16);
            dealloc(base, layout);
        }
    }

    #[test]
    fn reserve_grows_when_spare_capacity_is_smaller_than_additional() {
        let mut v: KernelVec<(u64, u64)> = KernelVec::new();
        assert!(v.reserve(1));
        assert_eq!(v.len(), 0);
        assert_eq!(v.cap(), INITIAL_CAP);

        // Regression for PRRT_kwDOV-kH5s7AV85H: `0 < cap - len < additional` (`len=0, cap=8, add=9`)
        // previously looped forever because `reserve_one` returned early when `len < cap`.
        assert!(v.reserve(INITIAL_CAP + 1));
        assert!(v.cap() >= INITIAL_CAP + 1);
        assert_eq!(v.len(), 0);

        for i in 0..(INITIAL_CAP as u64 + 2) {
            assert_eq!(v.push((i + 1, i + 100)), Some(i as usize));
        }
        assert_eq!(v.len(), INITIAL_CAP + 2);
        let cap_before_clear = v.cap();
        assert!(v.reserve(cap_before_clear));
        assert!(v.cap() >= v.len() + cap_before_clear);
        for (i, &(a, b)) in v.as_slice().iter().enumerate() {
            assert_eq!((a, b), (i as u64 + 1, i as u64 + 100));
        }

        // `clear` keeps reserved capacity; overflow returns `false`.
        let cap_kept = v.cap();
        v.clear();
        assert_eq!(v.len(), 0);
        assert_eq!(v.cap(), cap_kept);
        assert!(!v.reserve(usize::MAX));

        v.clear_and_free();
        assert_eq!(v.len(), 0);
        assert_eq!(v.cap(), 0);
    }
}
