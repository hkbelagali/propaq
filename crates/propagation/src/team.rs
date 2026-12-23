//! Fork and join team that exists for the length of a run.

use std::any::Any;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use propaq_core::error::Result;

/// Iterations of a wait loop that keep the processor.
const SPINS: u32 = 1 << 12;
/// Iterations of a wait loop before the thread sleeps between checks.
const YIELDS: u32 = SPINS + (1 << 11);
const SLEEP: Duration = Duration::from_micros(50);

/// Repeats a check with an increasing delay until it is true.
fn wait_until(mut ready: impl FnMut() -> bool) {
    let mut step = 0;
    while !ready() {
        if step < SPINS {
            std::hint::spin_loop();
        } else if step < YIELDS {
            std::thread::yield_now();
        } else {
            std::thread::sleep(SLEEP);
            continue;
        }
        step += 1;
    }
}

/// Work of one phase. The argument is the seat of the thread.
struct Job<'a> {
    work: &'a (dyn Fn(usize) + Sync),
}

/// State of one thread. Each seat has its own cache lines.
#[repr(align(128))]
#[derive(Default)]
struct Seat {
    /// True while the thread can use the job.
    busy: AtomicBool,
    /// Next task of the block of tasks that belongs to this seat.
    next: AtomicUsize,
    /// Nanoseconds in tasks since the last call of [`Team::take_busy`].
    busy_time: AtomicU64,
    /// Tasks from the blocks of other seats.
    taken: AtomicUsize,
}

/// One task. The result is `None` until the task is complete.
struct Task<I, T> {
    item: Option<I>,
    result: Option<Result<T>>,
}

/// Threads that share the tasks of each phase.
///
/// The leader is the thread that calls [`Team::run`]. The other threads of the
/// Rayon pool help when they are free. The leader does not wait for a thread
/// that did not start a task, so an occupied pool delays a run but does not
/// block it.
pub(crate) struct Team {
    seats: Box<[Seat]>,
    leader: usize,
    /// Record the busy time and the taken tasks.
    measures: bool,
    /// The number of the phase. It is odd while a job is open.
    phase: AtomicUsize,
    /// The job of the open phase.
    job: AtomicPtr<Job<'static>>,
    finished: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

/// Lets the helpers leave when the leader returns or panics.
struct Finish<'a>(&'a Team);

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        self.0.finished.store(true, Ordering::Release);
    }
}

/// Closes a phase and waits for the helpers that use its job.
struct Close<'a>(&'a Team);

impl Drop for Close<'_> {
    fn drop(&mut self) {
        // The sequentially consistent operations here and in `Team::help` have
        // one total order. A helper that sets `busy` too late for the loop
        // below thus sees the closed phase and does not read the job.
        self.0.phase.fetch_add(1, Ordering::SeqCst);
        for seat in &self.0.seats {
            wait_until(|| !seat.busy.load(Ordering::SeqCst));
        }
    }
}

impl Team {
    fn new(measures: bool) -> Self {
        let threads = rayon::current_num_threads().max(1);
        Self {
            seats: (0..threads).map(|_| Seat::default()).collect(),
            leader: rayon::current_thread_index().unwrap_or(0),
            measures,
            phase: AtomicUsize::new(0),
            job: AtomicPtr::new(ptr::null_mut()),
            finished: AtomicBool::new(false),
            panic: Mutex::new(None),
        }
    }

    /// Calls `lead` with a team of the threads in the current Rayon pool.
    ///
    /// If `measures` is true, the team records the load of each thread.
    pub(crate) fn run<T>(measures: bool, lead: impl FnOnce(&Self) -> T) -> T {
        let team = Self::new(measures);
        rayon::in_place_scope(|scope| {
            let _finish = Finish(&team);
            if team.seats.len() > 1 {
                let team = &team;
                scope.spawn_broadcast(move |_, context| team.help(context.index()));
            }
            lead(&team)
        })
    }

    /// Does the tasks of each phase until the leader finishes.
    fn help(&self, index: usize) {
        if index == self.leader {
            return;
        }
        let seat = &self.seats[index];
        let mut last = 0;
        loop {
            let mut phase = last;
            wait_until(|| {
                phase = self.phase.load(Ordering::SeqCst);
                (phase != last && phase % 2 == 1) || self.finished.load(Ordering::Acquire)
            });
            if phase == last || phase.is_multiple_of(2) {
                return;
            }
            last = phase;
            seat.busy.store(true, Ordering::SeqCst);
            if self.phase.load(Ordering::SeqCst) == phase {
                // SAFETY: The leader stored a pointer to a job on its stack
                // before it opened this phase. The phase was open after this
                // thread set `busy`. `Close` thus waits until `busy` is false
                // before the leader releases the job.
                let job = unsafe { &*self.job.load(Ordering::Acquire) };
                if let Err(payload) = catch_unwind(AssertUnwindSafe(|| (job.work)(index))) {
                    *self.panic.lock().unwrap_or_else(PoisonError::into_inner) = Some(payload);
                }
            }
            seat.busy.store(false, Ordering::SeqCst);
        }
    }

    /// Returns the seconds that each seat was in tasks since the last call.
    pub(crate) fn take_busy(&self) -> Vec<f64> {
        let seconds = |seat: &Seat| seat.busy_time.swap(0, Ordering::Relaxed) as f64 * 1e-9;
        self.seats.iter().map(seconds).collect()
    }

    /// Returns the number of tasks that did not run on their own seat.
    pub(crate) fn taken(&self) -> usize {
        let taken = |seat: &Seat| seat.taken.load(Ordering::Relaxed);
        self.seats.iter().map(taken).sum()
    }

    /// Runs `work` on the leader and on each helper that is free.
    fn fork(&self, work: &(dyn Fn(usize) + Sync)) {
        let job = Job { work };
        self.job
            .store(ptr::from_ref(&job).cast_mut().cast(), Ordering::Release);
        self.phase.fetch_add(1, Ordering::SeqCst);
        let close = Close(self);
        work(self.leader);
        drop(close);
        let payload = self
            .panic
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(payload) = payload {
            resume_unwind(payload);
        }
    }

    /// Calls `task(index, item)` for each item and returns the results in
    /// order. Only the leader can call this function, and not from a task.
    ///
    /// Each seat has a block of consecutive items. A thread does the items of
    /// its own block first, and then items of other blocks.
    ///
    /// # Errors
    ///
    /// Returns the error with the lowest index. All tasks run in any case.
    pub(crate) fn each<I: Send, T: Send>(
        &self,
        items: impl Iterator<Item = I>,
        task: impl Fn(usize, I) -> Result<T> + Sync,
    ) -> Result<Vec<T>> {
        let new = |item| Task {
            item: Some(item),
            result: None,
        };
        let slots: Vec<Mutex<Task<I, T>>> = items.map(|item| Mutex::new(new(item))).collect();
        let start = |seat: usize| seat * slots.len() / self.seats.len();
        for (index, seat) in self.seats.iter().enumerate() {
            seat.next.store(start(index), Ordering::Relaxed);
        }
        let work = |own: usize| {
            let (mut busy_time, mut taken) = (Duration::ZERO, 0);
            for offset in 0..self.seats.len() {
                let owner = (own + offset) % self.seats.len();
                let (next, end) = (&self.seats[owner].next, start(owner + 1));
                while next.load(Ordering::Relaxed) < end {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= end {
                        break;
                    }
                    // Each index is taken once, so the lock is free.
                    let mut slot = slots[index].lock().unwrap_or_else(PoisonError::into_inner);
                    if let Some(item) = slot.item.take() {
                        let begin = self.measures.then(Instant::now);
                        slot.result = Some(task(index, item));
                        busy_time += begin.map_or(Duration::ZERO, |begin| begin.elapsed());
                        taken += usize::from(offset > 0);
                    }
                }
            }
            if self.measures {
                let seat = &self.seats[own];
                // A run of 500 years has less than 2^64 nanoseconds.
                let nanoseconds = busy_time.as_nanos() as u64;
                seat.busy_time.fetch_add(nanoseconds, Ordering::Relaxed);
                seat.taken.fetch_add(taken, Ordering::Relaxed);
            }
        };
        if slots.len() <= 1 || self.seats.len() == 1 {
            work(self.leader);
        } else {
            self.fork(&work);
        }
        slots
            .into_iter()
            .filter_map(|slot| {
                slot.into_inner()
                    .unwrap_or_else(PoisonError::into_inner)
                    .result
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use propaq_core::error::Error;

    fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().unwrap().install(work)
    }

    #[test]
    fn each_item_is_used_once_in_every_phase() {
        for threads in [1, 2, 3, 8] {
            let mut values = vec![0usize; 37];
            in_pool(threads, || {
                Team::run(false, |team| {
                    for phase in 0..2000 {
                        let count = 1 + phase % values.len();
                        let indices = team
                            .each(values[..count].iter_mut(), |index, value| {
                                *value += index;
                                Ok(index)
                            })
                            .unwrap();
                        assert!(indices.into_iter().eq(0..count));
                    }
                });
            });
            for (index, value) in values.iter().enumerate() {
                let phases = (0..2000).filter(|phase| phase % 37 >= index).count();
                assert_eq!(*value, index * phases);
            }
        }
    }

    #[test]
    fn the_team_measures_the_time_in_tasks() {
        let (busy, taken) = in_pool(4, || {
            Team::run(true, |team| {
                // The tasks of one seat are slow, so other threads take some.
                team.each(0..16, |_, item| {
                    let delay = if item < 4 { 20 } else { 1 };
                    std::thread::sleep(Duration::from_millis(delay));
                    Ok(())
                })
                .unwrap();
                let busy = team.take_busy();
                assert_eq!(team.take_busy(), [0.0; 4]);
                (busy, team.taken())
            })
        });
        let total: f64 = busy.iter().sum();
        assert!((0.092..1.0).contains(&total), "{total}");
        assert!((1..16).contains(&taken), "{taken}");
    }

    #[test]
    fn the_first_error_is_returned() {
        let result = in_pool(4, || {
            Team::run(false, |team| {
                team.each(0..20, |_, item| {
                    if item % 7 == 6 {
                        return Err(Error::Value(format!("item {item}")));
                    }
                    Ok(item)
                })
            })
        });
        assert!(result.unwrap_err().to_string().contains("item 6"));
    }

    #[test]
    fn a_panic_in_a_task_reaches_the_caller() {
        for bad in [0, 63] {
            let result = catch_unwind(|| {
                in_pool(4, || {
                    Team::run(false, |team| {
                        team.each(0..64, |_, item| {
                            assert_ne!(item, bad);
                            Ok(())
                        })
                        .unwrap();
                    });
                });
            });
            assert!(result.is_err());
        }
    }

    #[test]
    fn teams_in_an_occupied_pool_finish() {
        use rayon::prelude::*;
        let sums: Vec<usize> = in_pool(3, || {
            (0..12usize)
                .into_par_iter()
                .map(|_| {
                    Team::run(false, |team| {
                        (0..100)
                            .map(|_| team.each(0..10, |_, i| Ok(i)).unwrap().len())
                            .sum()
                    })
                })
                .collect()
        });
        assert_eq!(sums, [1000; 12]);
    }
}
