//! Reports and changes to the operator during a run.

use propaq_core::error::{Error, Result};

/// Operation that caused a truncation pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trigger {
    /// The limits on the observable before the first layer.
    Initial,
    /// The start of a layer, after its noise.
    Noise,
    /// A gate.
    Gate,
}

/// Values of one gate.
#[derive(Clone, Copy, Debug)]
pub struct GateRecord {
    /// Zero-based gate index in execution order.
    pub gate_idx: usize,
    /// Zero-based layer index in Heisenberg order.
    pub layer_idx: usize,
    /// Source instruction index, if the circuit has one.
    pub source_idx: Option<usize>,
    /// Live terms after the gate and its truncation.
    pub terms: usize,
    /// Wall time of the gate in seconds.
    pub seconds: f64,
}

/// Values of one truncation pass.
#[derive(Clone, Copy, Debug)]
pub struct TruncationRecord {
    /// Index of the current gate, or of the next gate for a noise pass.
    pub gate_idx: usize,
    /// Zero-based layer index in Heisenberg order.
    pub layer_idx: usize,
    /// Source instruction index of the gate, if there is one.
    pub source_idx: Option<usize>,
    /// Operation that caused the pass.
    pub trigger: Trigger,
    /// Nonzero terms before the limits.
    pub terms_before: usize,
    /// Terms after the limits.
    pub terms_after: usize,
    /// Increase of the number of terms by the operation, before the limits. It
    /// is zero if the number decreased.
    pub terms_gained: usize,
    /// Terms that the limits removed.
    pub terms_discarded: usize,
    /// Sum of the magnitudes of the removed terms.
    pub discarded_l1: f64,
    /// Largest magnitude of a removed term.
    pub discarded_max: f64,
    /// Wall time of the pass in seconds.
    pub seconds: f64,
}

/// Reader of one block of keys and coefficients.
pub type Visit<'a, C> = dyn FnMut(&[u64], &[C]) -> Result<()> + 'a;
/// Function that changes the coefficients of one block.
pub type Update<'a, C> = dyn Fn(&[u64], &mut [C]) -> Result<()> + Sync + 'a;
/// Function that writes, for each term of a block, if the term stays.
pub type Retain<'a, C> = dyn Fn(&[u64], &[C], &mut [bool]) -> Result<()> + Sync + 'a;

/// The live operator, as a [`Hook`] sees it.
///
/// A block is a set of consecutive keys in row order with one coefficient for
/// each key. The functions that take a `Sync` closure call it from many
/// threads. The block order depends only on the operator.
pub trait Operator<C> {
    /// Words in one key.
    fn words(&self) -> usize;
    /// Number of terms.
    fn len(&self) -> usize;
    /// True if there are no terms.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Reads all blocks in order on the current thread.
    ///
    /// # Errors
    ///
    /// Returns the first error of `visit`.
    fn for_each(&self, visit: &mut Visit<'_, C>) -> Result<()>;
    /// Changes the coefficients of all blocks in parallel.
    ///
    /// # Errors
    ///
    /// Returns an error of `update`.
    fn update(&mut self, update: &Update<'_, C>) -> Result<()>;
    /// Replaces all coefficients in one call.
    ///
    /// The closure gets the coefficients in block order. It must return the
    /// same number of coefficients in the same order.
    ///
    /// # Errors
    ///
    /// Returns an error of `replace`, or an error if the length differs.
    fn replace(&mut self, replace: &mut dyn FnMut(&[C]) -> Result<Vec<C>>) -> Result<()>;
    /// Removes the terms for which `keep` writes false, in parallel.
    ///
    /// # Errors
    ///
    /// Returns an error of `keep`.
    fn retain(&mut self, keep: &Retain<'_, C>) -> Result<()>;
}

/// The operator while the next gate is not complete.
pub(crate) struct Hidden {
    pub(crate) words: usize,
    pub(crate) terms: usize,
}

impl Hidden {
    fn error<T>() -> Result<T> {
        Err(Error::Runtime(
            "a hook that uses the operator after a gate must return true from reads_operator"
                .into(),
        ))
    }
}

impl<C> Operator<C> for Hidden {
    fn words(&self) -> usize {
        self.words
    }
    fn len(&self) -> usize {
        self.terms
    }
    fn for_each(&self, _visit: &mut Visit<'_, C>) -> Result<()> {
        Self::error()
    }
    fn update(&mut self, _update: &Update<'_, C>) -> Result<()> {
        Self::error()
    }
    fn replace(&mut self, _replace: &mut dyn FnMut(&[C]) -> Result<Vec<C>>) -> Result<()> {
        Self::error()
    }
    fn retain(&mut self, _keep: &Retain<'_, C>) -> Result<()> {
        Self::error()
    }
}

/// Receiver of records and of the live operator.
///
/// All functions do nothing by default. An error stops the run.
pub trait Hook<C> {
    /// True if the hook needs [`Hook::on_truncation`].
    fn wants_truncation(&self) -> bool {
        false
    }
    /// Gets the values of one truncation pass, before the gate record.
    ///
    /// # Errors
    ///
    /// Returns an error if the hook cannot use the record.
    fn on_truncation(&mut self, _record: &TruncationRecord) -> Result<()> {
        Ok(())
    }
    /// True if [`Hook::after_gate`] uses its operator.
    ///
    /// If the value is false, the engine can start the next gate before the
    /// call, which is faster. The functions of the operator then return errors,
    /// except for its size.
    fn reads_operator(&self) -> bool {
        true
    }
    /// Gets the values of one gate and the operator after the gate.
    ///
    /// If the run uses the Clifford frame, the operator holds stored keys and
    /// not physical keys. A hook that reads keys must turn the frame off in
    /// [`Caps`](crate::Caps).
    ///
    /// # Errors
    ///
    /// Returns an error if the hook cannot complete its work.
    fn after_gate(&mut self, _record: &GateRecord, _operator: &mut dyn Operator<C>) -> Result<()> {
        Ok(())
    }
    /// Gets the operator after the noise of layer `layer_idx`. The engine
    /// calls it only if the run has a noise model.
    ///
    /// # Errors
    ///
    /// Returns an error if the hook cannot complete its work.
    fn after_noise(&mut self, _layer_idx: usize, _operator: &mut dyn Operator<C>) -> Result<()> {
        Ok(())
    }
    /// Gets the final operator with physical keys.
    ///
    /// # Errors
    ///
    /// Returns an error if the hook cannot complete its work.
    fn finish(&mut self, _operator: &mut dyn Operator<C>) -> Result<()> {
        Ok(())
    }
}

/// A hook that does nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoHook;
impl<C> Hook<C> for NoHook {
    fn reads_operator(&self) -> bool {
        false
    }
}
