//! Process-wide Rust heap allocation and peak live-byte counter (`#232`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct CountingAlloc;

static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static PEAK_LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn record_add(bytes: usize) {
    ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
    let prev = LIVE_BYTES.fetch_add(bytes, Ordering::Relaxed);
    let now = prev.saturating_add(bytes);
    let mut peak = PEAK_LIVE_BYTES.load(Ordering::Relaxed);
    while now > peak {
        match PEAK_LIVE_BYTES.compare_exchange_weak(peak, now, Ordering::Relaxed, Ordering::Relaxed)
        {
            Ok(_) => break,
            Err(observed) => peak = observed,
        }
    }
}

fn record_sub(bytes: usize) {
    let mut cur = LIVE_BYTES.load(Ordering::Relaxed);
    loop {
        let next = cur.saturating_sub(bytes);
        match LIVE_BYTES.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(observed) => cur = observed,
        }
    }
}

// SAFETY: delegates directly to `std::alloc::System`, updating atomic counters only after
// successful allocations and before/after reallocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` validity is guaranteed by the caller of `GlobalAlloc::alloc`.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record_add(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` validity is guaranteed by the caller of `GlobalAlloc::alloc_zeroed`.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record_add(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record_sub(layout.size());
        // SAFETY: `ptr` and `layout` come from a prior allocation on `System`.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `ptr`, `layout`, and `new_size` satisfy `GlobalAlloc::realloc` preconditions.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            if new_size >= layout.size() {
                record_add(new_size - layout.size());
            } else {
                ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                record_sub(layout.size() - new_size);
            }
        }
        new_ptr
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocSnapshot {
    pub alloc_calls: usize,
    pub live_bytes: usize,
    pub peak_live_bytes: usize,
}

pub fn snapshot() -> AllocSnapshot {
    AllocSnapshot {
        alloc_calls: ALLOC_CALLS.load(Ordering::Relaxed),
        live_bytes: LIVE_BYTES.load(Ordering::Relaxed),
        peak_live_bytes: PEAK_LIVE_BYTES.load(Ordering::Relaxed),
    }
}

/// Resets the high-water mark to current `live_bytes` before measuring a window's peak footprint.
pub fn reset_window() -> AllocSnapshot {
    let live = LIVE_BYTES.load(Ordering::Relaxed);
    PEAK_LIVE_BYTES.store(live, Ordering::Relaxed);
    AllocSnapshot {
        alloc_calls: ALLOC_CALLS.load(Ordering::Relaxed),
        live_bytes: live,
        peak_live_bytes: live,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_alloc_calls_and_peak_window_delta() {
        let base = reset_window();
        let buf = std::hint::black_box(vec![0_u8; 1 << 20]);
        let mid = snapshot();
        assert!(mid.alloc_calls > base.alloc_calls);
        assert!(mid.peak_live_bytes >= base.live_bytes + (512 << 10));
        drop(buf);
        let end = snapshot();
        assert!(end.peak_live_bytes >= mid.peak_live_bytes);
    }
}
