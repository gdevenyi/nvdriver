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

    /// Ensures capacity for at least one additional element, doubling capacity on growth.
    /// Returns `false` if allocation fails or overflows.
    #[inline(never)]
    pub fn reserve_one(&mut self) -> bool {
        if self.len < self.cap {
            return true;
        }
        let elem_size = mem::size_of::<T>();
        if elem_size == 0 {
            return false;
        }
        let new_cap = if self.cap == 0 {
            INITIAL_CAP
        } else {
            match self.cap.checked_mul(2) {
                Some(c) => c,
                None => return false,
            }
        };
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

    /// Retains only elements satisfying `keep`, compacting in place via byte-wise
    /// volatile copies so LLVM never emits `memcpy`/`memmove` GOT relocations.
    #[inline(never)]
    pub fn retain<F: FnMut(&T) -> bool>(&mut self, mut keep: F) {
        if self.ptr.is_null() || self.len == 0 {
            return;
        }
        let elem_size = mem::size_of::<T>();
        let mut write = 0usize;
        for read in 0..self.len {
            // SAFETY: `read < self.len <= self.cap` and `self.ptr` holds initialized elements.
            let keep_elem = unsafe { keep(&*self.ptr.add(read)) };
            if keep_elem {
                if write != read {
                    let src = unsafe { self.ptr.add(read) }.cast::<MaybeUninit<u8>>();
                    let dst = unsafe { self.ptr.add(write) }.cast::<MaybeUninit<u8>>();
                    for i in 0..elem_size {
                        // SAFETY: `write < read`, so slots are disjoint within `self.ptr`.
                        unsafe {
                            ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
                        }
                    }
                }
                write += 1;
            }
        }
        self.len = write;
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
