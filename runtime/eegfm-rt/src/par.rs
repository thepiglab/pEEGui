//! A minimal parallel-for: `par_for(n, f)` runs f(0..n) on the calling thread and the pool's threads, each task
//! exactly once, and returns when all are done. Tasks write disjoint outputs, so results do not depend on how tasks
//! are spread over threads (bit-identical to one thread).
//!
//! * wasm32 with `atomics` (the `mt` build): a pool of Web Workers / Node worker_threads sharing the module's memory.
//!   Workers run [`worker_main`] (never returns): they spin briefly, then sleep in `memory.atomic.wait32` until a
//!   job is published. The calling thread only spins (never waits), so it may be a page's main thread.
//!   Job state is one 64-bit word: generation (24 bits) | task count (20 bits) | next task (20 bits); a task is
//!   claimed by compare-and-swap on that word, so a worker that wakes late can never claim a task of a newer job.
//! * native: `set_threads(n)` makes `par_for` use scoped std threads (spawned per job; for tests and benchmarks).
//! * other wasm builds: everything runs on the calling thread.

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
mod imp {
    use core::arch::wasm32::{memory_atomic_notify, memory_atomic_wait32};
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

    static STATE: AtomicU64 = AtomicU64::new(0);
    static FUTEX: AtomicU32 = AtomicU32::new(0);
    static DONE: AtomicU32 = AtomicU32::new(0);
    static TASK: AtomicUsize = AtomicUsize::new(0);
    static WORKERS: AtomicUsize = AtomicUsize::new(0);
    static BUSY: AtomicU32 = AtomicU32::new(0);
    static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

    thread_local! {
        static IN_POOL: Cell<bool> = const { Cell::new(false) };
    }

    const IDX_BITS: u32 = 20;
    const IDX_MASK: u64 = (1 << IDX_BITS) - 1;
    const GEN_MASK: u64 = (1 << 24) - 1;

    #[inline]
    fn gen(v: u64) -> u64 {
        v >> (2 * IDX_BITS)
    }

    type Task<'a> = &'a (dyn Fn(usize) + Sync);

    fn run_tasks(g: u64) {
        loop {
            let v = STATE.load(Acquire);
            let (n, i) = ((v >> IDX_BITS) & IDX_MASK, v & IDX_MASK);
            if gen(v) != g || i >= n {
                return;
            }
            if STATE.compare_exchange_weak(v, v + 1, AcqRel, Relaxed).is_ok() {
                // the job is not finished while this task is unclaimed, so TASK still holds this job's closure
                let f = unsafe { *(TASK.load(Acquire) as *const Task) };
                f(i as usize);
                DONE.fetch_add(1, Release);
            }
        }
    }

    pub fn threads() -> usize {
        (WORKERS.load(Acquire) + 1).min(LIMIT.load(Acquire))
    }

    /// Use at most n threads (the caller included) from now on; pool threads beyond that sleep through jobs.
    pub fn set_threads(n: usize) {
        LIMIT.store(n.max(1), Release);
    }

    pub fn par_for(n: usize, f: &(dyn Fn(usize) + Sync)) {
        let nested = IN_POOL.with(|c| c.get());
        if n <= 1 || nested || threads() <= 1 || n as u64 > IDX_MASK
            || BUSY.compare_exchange(0, 1, Acquire, Relaxed).is_err()
        {
            for i in 0..n {
                f(i);
            }
            return;
        }
        let task: Task = f;
        TASK.store(&task as *const Task as usize, Release);
        DONE.store(0, Release);
        let g = (gen(STATE.load(Acquire)) + 1) & GEN_MASK;
        STATE.store((g << (2 * IDX_BITS)) | ((n as u64) << IDX_BITS), Release);
        FUTEX.store(g as u32, Release);
        unsafe {
            memory_atomic_notify(FUTEX.as_ptr() as *mut i32, u32::MAX);
        }
        IN_POOL.with(|c| c.set(true));
        run_tasks(g);
        IN_POOL.with(|c| c.set(false));
        while DONE.load(Acquire) < n as u32 {
            core::hint::spin_loop();
        }
        BUSY.store(0, Release);
    }

    /// Body of a pool thread (called by the worker script after it instantiated the module on the shared memory).
    pub fn worker_main() -> ! {
        IN_POOL.with(|c| c.set(true));
        let mut seen = gen(STATE.load(Acquire));
        // thread number (the caller is 0); threads beyond the limit skip jobs
        let me = WORKERS.fetch_add(1, AcqRel) + 1;
        loop {
            let mut spins = 0u32;
            loop {
                let g = gen(STATE.load(Acquire));
                if g != seen {
                    seen = g;
                    if me < LIMIT.load(Acquire) {
                        run_tasks(g);
                    }
                    spins = 0;
                    continue;
                }
                spins += 1;
                if spins > 1 << 15 {
                    break;
                }
                core::hint::spin_loop();
            }
            // sleep until FUTEX moves past `seen` (returns at once if it already has)
            unsafe {
                memory_atomic_wait32(FUTEX.as_ptr() as *mut i32, seen as u32 as i32, -1);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod imp {
    use std::sync::atomic::{AtomicUsize, Ordering::*};

    static THREADS: AtomicUsize = AtomicUsize::new(1);

    pub fn set_threads(n: usize) {
        THREADS.store(n.max(1), Release);
    }

    pub fn threads() -> usize {
        THREADS.load(Acquire)
    }

    pub fn par_for(n: usize, f: &(dyn Fn(usize) + Sync)) {
        let t = threads().min(n);
        if t <= 1 {
            for i in 0..n {
                f(i);
            }
            return;
        }
        let next = AtomicUsize::new(0);
        let run = || loop {
            let i = next.fetch_add(1, AcqRel);
            if i >= n {
                break;
            }
            f(i);
        };
        std::thread::scope(|s| {
            for _ in 1..t {
                s.spawn(run);
            }
            run();
        });
    }
}

#[cfg(all(target_arch = "wasm32", not(target_feature = "atomics")))]
mod imp {
    pub fn threads() -> usize {
        1
    }
    pub fn par_for(n: usize, f: &(dyn Fn(usize) + Sync)) {
        for i in 0..n {
            f(i);
        }
    }
}

pub use imp::*;

/// A raw pointer that may be shared by tasks writing disjoint parts of one buffer.
#[derive(Clone, Copy)]
pub struct SyncPtr(pub *mut f32, pub usize);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

impl SyncPtr {
    pub fn ptr(&self) -> *mut f32 {
        self.0
    }
    pub fn len(&self) -> usize {
        self.1
    }
    pub fn is_empty(&self) -> bool {
        self.1 == 0
    }
    pub fn new(s: &mut [f32]) -> SyncPtr {
        SyncPtr(s.as_mut_ptr(), s.len())
    }
    /// The sub-slice [a, b). Safety: tasks must use disjoint ranges while the buffer is borrowed by `new`.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, a: usize, b: usize) -> &mut [f32] {
        assert!(a <= b && b <= self.1);
        std::slice::from_raw_parts_mut(self.0.add(a), b - a)
    }
}
