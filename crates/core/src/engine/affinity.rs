//!
//! Pin partitions to particular threads on Linux machines.
//! This allows the partition to live in L3 cache for the
//! entire duration of the propagation rather than being
//! shuttled around between cores by rayon's scheduler.
//!
//! The idea to pin partitions to particular threads
//! was adopted from monoprop [1].
//!
//! [1]: https://github.com/Algorithmiq/monoprop
//!
//! Copyright and license from [1].
//!
//! Copyright 2026 Algorithmiq
//!
//! Licensed under the Apache License, Version 2.0 (the "License");
//! you may not use this file except in compliance with the License.
//! You may obtain a copy of the License at
//!
//! <http://www.apache.org/licenses/LICENSE-2.0>
//!
//! Unless required by applicable law or agreed to in writing, software
//! distributed under the License is distributed on an "AS IS" BASIS,
//! WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
//! See the License for the specific language governing permissions and
//! limitations under the License.
//!

/// Returns the CPU indices the calling thread may run on.
///
/// The list is empty when the kernel query fails. It is also empty on targets
/// other than Linux.
#[cfg(target_os = "linux")]
pub fn available_cpus() -> Vec<usize> {
    // SAFETY: `cpu_set_t` is a plain C bit array, so the all-zero pattern is a
    // valid value. `set` is a live local, and the size passed to
    // `sched_getaffinity` is the size of that same value. `CPU_ISSET` only
    // reads `set` for indices below `CPU_SETSIZE`, which bounds the range.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Vec::new();
        }
        (0..libc::CPU_SETSIZE as usize)
            .filter(|&c| libc::CPU_ISSET(c, &set))
            .collect()
    }
}

/// Pins the calling thread to `cpu`.
///
/// Returns `true` if the kernel accepted the request. Returns `false` if the
/// kernel refused it or if `cpu` is beyond the size of the kernel CPU set.
#[cfg(target_os = "linux")]
pub fn pin_current_thread(cpu: usize) -> bool {
    // `CPU_SET` writes into a bit array of `CPU_SETSIZE` bits. Reject an index
    // outside that range here, so the call below cannot index past the array.
    if cpu >= libc::CPU_SETSIZE as usize {
        return false;
    }
    // SAFETY: `cpu_set_t` is a plain C bit array, so the all-zero pattern is a
    // valid value. `cpu` is below `CPU_SETSIZE` (checked above), so `CPU_SET`
    // stays inside `set`. `sched_setaffinity` reads `set` for exactly its size.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}

/// Returns the CPU indices the calling thread may run on.
///
/// The list is empty when the kernel query fails. It is also empty on targets
/// other than Linux.
#[cfg(not(target_os = "linux"))]
pub fn available_cpus() -> Vec<usize> {
    Vec::new()
}

/// Does nothing on targets other than Linux and always returns `false`.
#[cfg(not(target_os = "linux"))]
pub fn pin_current_thread(_cpu: usize) -> bool {
    false
}

/// The CPU worker `index` should occupy, given the CPUs on offer.
///
/// Workers wrap around when they outnumber the CPUs. Returns `None` when
/// `cpus` is empty.
pub fn cpu_for_worker(index: usize, cpus: &[usize]) -> Option<usize> {
    if cpus.is_empty() {
        return None;
    }
    Some(cpus[index % cpus.len()])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn pinning_to_a_cpu_beyond_the_kernel_set_fails_without_panicking() {
        assert!(!pin_current_thread(usize::MAX));
        assert!(!pin_current_thread(libc::CPU_SETSIZE as usize));
    }

    #[test]
    fn workers_wrap_around_the_cpu_list() {
        assert_eq!(cpu_for_worker(5, &[3, 7]), Some(7));
        assert_eq!(cpu_for_worker(0, &[]), None);
    }
}
