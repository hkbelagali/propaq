//! Optional allocation and callback counts. Counter builds are timed separately.

#[derive(Clone, Default)]
pub(crate) struct Snapshot {
    pub(crate) callbacks: [u64; 24],
    pub(crate) allocations: [u64; 6],
}

impl Snapshot {
    pub(crate) fn add(&mut self, other: Self) {
        for (left, right) in self.callbacks.iter_mut().zip(other.callbacks) {
            *left += right;
        }
        for (left, right) in self.allocations.iter_mut().zip(other.allocations) {
            *left += right;
        }
    }
}

#[cfg(not(feature = "telemetry"))]
pub(crate) fn start() {}

#[cfg(not(feature = "telemetry"))]
pub(crate) fn stop() -> Snapshot {
    Snapshot::default()
}

#[cfg(feature = "telemetry")]
mod enabled {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
        static COUNTS: [Cell<u64>; 6] = std::array::from_fn(|_| Cell::new(0));
    }

    fn record(index: usize, amount: usize) {
        if ACTIVE.try_with(Cell::get).unwrap_or(false) {
            let _ = COUNTS.try_with(|counts| {
                counts[index].set(counts[index].get().saturating_add(amount as u64));
            });
        }
    }

    struct CountingAllocator;

    // SAFETY: Each operation forwards the original pointer, layout, and size
    // to System. Counters neither allocate nor access the allocated memory.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: The caller supplies the GlobalAlloc layout contract.
            let result = unsafe { System.alloc(layout) };
            if !result.is_null() {
                record(0, 1);
                record(3, layout.size());
            }
            result
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            // SAFETY: The caller supplies the GlobalAlloc layout contract.
            let result = unsafe { System.alloc_zeroed(layout) };
            if !result.is_null() {
                record(0, 1);
                record(3, layout.size());
            }
            result
        }

        unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
            record(2, 1);
            record(5, layout.size());
            // SAFETY: The caller supplies the original allocation and layout.
            unsafe { System.dealloc(pointer, layout) };
        }

        unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            // SAFETY: The caller supplies a live allocation and a valid size.
            let result = unsafe { System.realloc(pointer, layout, size) };
            if !result.is_null() {
                record(1, 1);
                record(4, size);
                record(5, layout.size());
            }
            result
        }
    }

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;

    pub(crate) fn start() {
        propaq_core::profiling::reset_callback_counts();
        COUNTS.with(|counts| counts.iter().for_each(|value| value.set(0)));
        ACTIVE.with(|value| value.set(true));
    }

    pub(crate) fn stop() -> super::Snapshot {
        ACTIVE.with(|value| value.set(false));
        super::Snapshot {
            callbacks: propaq_core::profiling::callback_counts(),
            allocations: COUNTS.with(|counts| std::array::from_fn(|index| counts[index].get())),
        }
    }
}

#[cfg(feature = "telemetry")]
pub(crate) use enabled::{start, stop};
