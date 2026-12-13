//! Gate boundary controls for externally attached perf processes.

use std::io::{Read, Write};
use std::os::fd::{FromRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use num_complex::Complex64;
use propaq_core::algebra::basis::Basis;
use propaq_core::engine::distributed::PartitionedTermSum;
use propaq_core::engine::run::{GateCtx, GateHook};
use propaq_core::storage::operator_index::Pos;

use crate::telemetry::{self, Snapshot};

#[derive(Default)]
struct State {
    control: Option<UnixStream>,
    start: Option<Instant>,
    seconds: f64,
    snapshot: Snapshot,
    error: Option<String>,
}

pub(crate) struct Probe<'a> {
    pool: &'a rayon::ThreadPool,
    gate_scope: bool,
    last_gate: usize,
    state: Mutex<State>,
}

impl<'a> Probe<'a> {
    pub(crate) fn new(
        pool: &'a rayon::ThreadPool,
        gate_scope: bool,
        gates: usize,
        control_fd: Option<i32>,
    ) -> std::io::Result<Self> {
        let control = if let Some(fd) = control_fd {
            // SAFETY: dup validates the descriptor and creates separate ownership.
            let duplicate = unsafe { libc::dup(fd) };
            if duplicate < 0 {
                return Err(std::io::Error::last_os_error());
            }
            // SAFETY: A successful dup returns one new, exclusively owned fd.
            let descriptor = unsafe { OwnedFd::from_raw_fd(duplicate) };
            let stream = UnixStream::from(descriptor);
            stream.set_read_timeout(Some(Duration::from_secs(15)))?;
            stream.set_write_timeout(Some(Duration::from_secs(15)))?;
            Some(stream)
        } else {
            None
        };
        Ok(Self {
            pool,
            gate_scope,
            last_gate: gates - 1,
            state: Mutex::new(State {
                control,
                ..State::default()
            }),
        })
    }

    fn command(state: &mut State, command: &[u8]) {
        if let Some(control) = &mut state.control {
            let result = (|| {
                control.write_all(command)?;
                // Some perf versions include a trailing NUL in the reply.
                let mut first = [0];
                loop {
                    control.read_exact(&mut first)?;
                    if first[0] != 0 {
                        break;
                    }
                }
                let mut rest = [0; 3];
                control.read_exact(&mut rest)?;
                if first[0] != b'a' || &rest != b"ck\n" {
                    return Err(std::io::Error::other("unexpected perf acknowledgement"));
                }
                Ok(())
            })();
            if let Err(error) = result {
                state.error.get_or_insert_with(|| error.to_string());
            }
        }
    }

    pub(crate) fn begin(&self) {
        if rayon::current_thread_index().is_none() {
            telemetry::start();
        }
        self.pool.broadcast(|_| telemetry::start());
        let mut state = self
            .state
            .lock()
            .expect("probe state is not used by panicking callbacks");
        Self::command(&mut state, b"enable\n");
        state.start = Some(Instant::now());
    }

    pub(crate) fn end(&self) {
        let mut state = self
            .state
            .lock()
            .expect("probe state is not used by panicking callbacks");
        let Some(start) = state.start.take() else {
            return;
        };
        state.seconds = start.elapsed().as_secs_f64();
        Self::command(&mut state, b"disable\n");
        let caller = telemetry::stop();
        let outside_pool = rayon::current_thread_index().is_none();
        let mut snapshot = Snapshot::default();
        for worker in self.pool.broadcast(|_| telemetry::stop()) {
            snapshot.add(worker);
        }
        if outside_pool {
            snapshot.add(caller);
        }
        state.snapshot = snapshot;
    }

    pub(crate) fn result(&self) -> Result<(f64, Snapshot), String> {
        let state = self
            .state
            .lock()
            .expect("probe state is not used by panicking callbacks");
        if let Some(error) = &state.error {
            return Err(error.clone());
        }
        Ok((state.seconds, state.snapshot.clone()))
    }
}

impl GateHook<Complex64> for Probe<'_> {
    fn after_gate<A: Basis<W>, P: Pos, const W: usize>(
        &self,
        _operator: &mut PartitionedTermSum<Complex64, P, W>,
        context: &GateCtx,
    ) {
        if self.gate_scope {
            if context.gate_idx == 0 {
                self.begin();
            }
            if context.gate_idx == self.last_gate {
                self.end();
            }
        }
    }
}
