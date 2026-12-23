//! Fixed CPUs for the worker threads of a pool.

use rayon::ThreadPoolBuilder;

/// Gives each worker of the pool a CPU of its own.
///
/// Worker `i` runs on CPU `i` of the CPUs that the operating system permits
/// for the calling thread. If there are more workers than CPUs, the count
/// starts again at the first CPU. If the system refuses a request, the worker
/// runs without a fixed CPU.
#[cfg(target_os = "linux")]
pub(crate) fn pin_workers(builder: ThreadPoolBuilder) -> ThreadPoolBuilder {
    let masks = one_cpu_masks();
    if masks.is_empty() {
        return builder;
    }
    builder.start_handler(move |worker| {
        let mask = &masks[worker % masks.len()];
        // SAFETY: `mask` is a valid CPU set and the size is the size of its
        // type. Process id zero selects the calling thread.
        unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), mask) };
    })
}

/// Leaves the builder as it is, because this system has no support.
#[cfg(not(target_os = "linux"))]
pub(crate) fn pin_workers(builder: ThreadPoolBuilder) -> ThreadPoolBuilder {
    builder
}

/// Returns one CPU set for each permitted CPU, in increasing order.
///
/// The result is empty if the system does not give the permitted CPUs.
#[cfg(target_os = "linux")]
fn one_cpu_masks() -> Vec<libc::cpu_set_t> {
    // SAFETY: a CPU set is an array of integers, so zero bytes are the empty
    // set. The call writes at most the size that it receives. The CPU numbers
    // are below `CPU_SETSIZE`, which is the number of bits of a set.
    unsafe {
        let empty: libc::cpu_set_t = std::mem::zeroed();
        let mut permitted = empty;
        if libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut permitted) != 0 {
            return Vec::new();
        }
        let mut masks = Vec::new();
        for cpu in 0..libc::CPU_SETSIZE as usize {
            if libc::CPU_ISSET(cpu, &permitted) {
                let mut mask = empty;
                libc::CPU_SET(cpu, &mut mask);
                masks.push(mask);
            }
        }
        masks
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn same(a: &libc::cpu_set_t, b: &libc::cpu_set_t) -> bool {
        // SAFETY: both arguments are valid CPU sets.
        unsafe { libc::CPU_EQUAL(a, b) }
    }

    #[test]
    fn each_worker_has_one_cpu() {
        let cpus = one_cpu_masks().len();
        let pool = pin_workers(ThreadPoolBuilder::new().num_threads(cpus + 1))
            .build()
            .unwrap();
        let own = pool.broadcast(|_| one_cpu_masks());
        assert!(own.iter().all(|masks| masks.len() == 1));
        assert!(cpus < 2 || !same(&own[0][0], &own[1][0]));
        assert!(same(&own[0][0], &own[cpus][0]));
    }
}
