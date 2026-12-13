//! Process-wide Rust heap allocation and peak live-byte counter (`#232`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

pub struct CountingAlloc;

struct CounterState {
    alloc_calls: AtomicUsize,
    alloc_bytes: AtomicUsize,
    live_bytes: AtomicUsize,
    peak_live_bytes: AtomicUsize,
}

impl CounterState {
    const fn new() -> Self {
        Self {
            alloc_calls: AtomicUsize::new(0),
            alloc_bytes: AtomicUsize::new(0),
            live_bytes: AtomicUsize::new(0),
            peak_live_bytes: AtomicUsize::new(0),
        }
    }

    fn adjust_live_add(&self, bytes: usize) {
        let prev = self.live_bytes.fetch_add(bytes, Ordering::Relaxed);
        let now = prev.saturating_add(bytes);
        let mut peak = self.peak_live_bytes.load(Ordering::Relaxed);
        while now > peak {
            match self.peak_live_bytes.compare_exchange_weak(
                peak,
                now,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => peak = observed,
            }
        }
    }

    fn record_alloc(&self, bytes: usize) {
        self.alloc_calls.fetch_add(1, Ordering::Relaxed);
        self.alloc_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.adjust_live_add(bytes);
    }

    fn record_dealloc(&self, bytes: usize) {
        let mut cur = self.live_bytes.load(Ordering::Relaxed);
        loop {
            let next = cur.saturating_sub(bytes);
            match self.live_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(observed) => cur = observed,
            }
        }
    }

    fn record_realloc(&self, old_size: usize, new_size: usize) {
        self.alloc_calls.fetch_add(1, Ordering::Relaxed);
        self.alloc_bytes.fetch_add(new_size, Ordering::Relaxed);
        if new_size >= old_size {
            self.adjust_live_add(new_size - old_size);
        } else {
            self.record_dealloc(old_size - new_size);
        }
    }

    fn snapshot(&self) -> AllocSnapshot {
        AllocSnapshot {
            alloc_calls: self.alloc_calls.load(Ordering::Relaxed),
            alloc_bytes: self.alloc_bytes.load(Ordering::Relaxed),
            live_bytes: self.live_bytes.load(Ordering::Relaxed),
            peak_live_bytes: self.peak_live_bytes.load(Ordering::Relaxed),
        }
    }

    fn reset_window(&self) -> AllocSnapshot {
        let live = self.live_bytes.load(Ordering::Relaxed);
        self.peak_live_bytes.store(live, Ordering::Relaxed);
        AllocSnapshot {
            alloc_calls: self.alloc_calls.load(Ordering::Relaxed),
            alloc_bytes: self.alloc_bytes.load(Ordering::Relaxed),
            live_bytes: live,
            peak_live_bytes: live,
        }
    }
}

static GLOBAL_STATE: CounterState = CounterState::new();

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// SAFETY: delegates directly to `std::alloc::System`, updating atomic counters only after
// successful allocations and before/after reallocations.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` validity is guaranteed by the caller of `GlobalAlloc::alloc`.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            GLOBAL_STATE.record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: `layout` validity is guaranteed by the caller of `GlobalAlloc::alloc_zeroed`.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            GLOBAL_STATE.record_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        GLOBAL_STATE.record_dealloc(layout.size());
        // SAFETY: `ptr` and `layout` come from a prior allocation on `System`.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `ptr`, `layout`, and `new_size` satisfy `GlobalAlloc::realloc` preconditions.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            GLOBAL_STATE.record_realloc(layout.size(), new_size);
        }
        new_ptr
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocSnapshot {
    pub alloc_calls: usize,
    pub alloc_bytes: usize,
    pub live_bytes: usize,
    pub peak_live_bytes: usize,
}

pub fn snapshot() -> AllocSnapshot {
    GLOBAL_STATE.snapshot()
}

/// Resets the high-water mark to current `live_bytes` before measuring a window's peak footprint.
pub fn reset_window() -> AllocSnapshot {
    GLOBAL_STATE.reset_window()
}

/// Peaks on either side of `CpuEngine::serial()` relative to the window start.
/// Retained bytes are the live-byte increase during the constructor alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuEnginePeak {
    pub constructor_peak_bytes: usize,
    pub constructor_retained_bytes: usize,
    pub after_constructor_peak_bytes: usize,
    pub before_plan_ready_peak_bytes: usize,
    pub fftw_install_retained_bytes: usize,
}

/// One gate window's peak accounting, split at the empty `CpuEngine` its plan is handed.
///
/// A window that builds no engine keeps raw peak live bytes exactly as before the split.
pub struct PeakWindow {
    base_live_bytes: usize,
    engine: Option<CpuEnginePeak>,
}

impl PeakWindow {
    /// Opens a window and restarts the high-water mark at the current live bytes.
    pub fn start() -> Self {
        let base = reset_window();
        Self {
            base_live_bytes: base.live_bytes,
            engine: None,
        }
    }

    /// Captures the empty engine before the plan allocates shapes or buffers.
    #[cfg(measured_tenferro)]
    fn capture_engine(&mut self) -> tenferro_cpu::CpuEngine {
        let before = snapshot();
        let engine = tenferro_cpu::CpuEngine::serial();
        let now = snapshot();
        self.engine = Some(CpuEnginePeak {
            constructor_peak_bytes: now.peak_live_bytes.saturating_sub(self.base_live_bytes),
            constructor_retained_bytes: now.live_bytes.saturating_sub(before.live_bytes),
            after_constructor_peak_bytes: 0,
            before_plan_ready_peak_bytes: 0,
            fftw_install_retained_bytes: 0,
        });
        reset_window();
        engine
    }

    #[cfg(measured_tenferro)]
    pub fn record_fftw_install(&mut self, before: AllocSnapshot) {
        let engine = self.engine.as_mut().expect("FFTW needs a measured engine");
        engine.fftw_install_retained_bytes = snapshot()
            .live_bytes
            .checked_sub(before.live_bytes)
            .expect("FFTW install released preexisting allocations");
    }

    #[cfg(measured_tenferro)]
    pub fn record_plan_ready(&mut self) {
        let engine = self.engine.as_mut().expect("plan needs a measured engine");
        engine.before_plan_ready_peak_bytes = snapshot()
            .peak_live_bytes
            .saturating_sub(self.base_live_bytes);
    }

    /// Closes the window: raw peak live bytes keep their pre-split meaning, and the engine
    /// split is `None` unless this window constructed one.
    pub fn finish(&self, at: AllocSnapshot) -> (usize, Option<CpuEnginePeak>) {
        let after = at.peak_live_bytes.saturating_sub(self.base_live_bytes);
        match self.engine {
            Some(engine) => {
                let engine = CpuEnginePeak {
                    after_constructor_peak_bytes: after,
                    ..engine
                };
                (engine.constructor_peak_bytes.max(after), Some(engine))
            }
            None => (after, None),
        }
    }
}

/// Wraps `CpuEngine::serial()` alone: the engine a unified plan is handed allocates a fixed
/// footprint, and every byte the plan, the provider, or the run adds on top stays counted.
#[cfg(measured_tenferro)]
pub fn capture_empty_cpu_engine(window: Option<&mut PeakWindow>) -> tenferro_cpu::CpuEngine {
    match window {
        Some(window) => window.capture_engine(),
        None => tenferro_cpu::CpuEngine::serial(),
    }
}

#[cfg(measured_tenferro)]
pub fn serial_engine(
    use_fftw: bool,
    mut window: Option<&mut PeakWindow>,
) -> Result<tenferro_cpu::CpuEngine, pencil_fft::MpiFftError> {
    let mut engine = capture_empty_cpu_engine(window.as_deref_mut());
    if use_fftw {
        let before = window.as_ref().map(|_| snapshot());
        pencil_fft::Fftw::load(
            pencil_fft::FftwPlanning::Estimate,
            std::num::NonZeroUsize::MIN,
        )?
        .install(&mut engine);
        if let Some((window, before)) = window.zip(before) {
            window.record_fftw_install(before);
        }
    }
    Ok(engine)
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
        assert!(mid.alloc_bytes >= base.alloc_bytes + (1 << 20));
        assert!(mid.peak_live_bytes >= base.live_bytes + (512 << 10));
        drop(buf);
        let end = snapshot();
        assert!(end.alloc_bytes >= mid.alloc_bytes);
        assert!(end.peak_live_bytes >= mid.peak_live_bytes);
    }

    #[test]
    fn realloc_records_full_requested_new_size_on_grow_and_shrink() {
        let state = CounterState::new();
        state.record_alloc(1024);
        let s0 = state.snapshot();
        assert_eq!(s0.alloc_calls, 1);
        assert_eq!(s0.alloc_bytes, 1024);
        assert_eq!(s0.live_bytes, 1024);

        state.record_realloc(1024, 1088);
        let s1 = state.snapshot();
        assert_eq!(s1.alloc_calls - s0.alloc_calls, 1);
        assert_eq!(s1.alloc_bytes - s0.alloc_bytes, 1088);
        assert_eq!(s1.live_bytes, 1088);
        assert_eq!(s1.peak_live_bytes, 1088);

        state.record_realloc(1088, 960);
        let s2 = state.snapshot();
        assert_eq!(s2.alloc_calls - s1.alloc_calls, 1);
        assert_eq!(s2.alloc_bytes - s1.alloc_bytes, 960);
        assert_eq!(s2.live_bytes, 960);
        assert_eq!(s2.peak_live_bytes, 1088);

        state.record_dealloc(960);
        assert_eq!(state.snapshot().live_bytes, 0);
    }
}
