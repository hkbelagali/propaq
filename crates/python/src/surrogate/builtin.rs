use crate::builtin::majorana::{monomial::MajoranaCodec, MajoranaTermSum};
use crate::builtin::pauli::{string::PauliCodec, PauliTermSum};
crate::define_surrogate_propagator! { codec: PauliCodec, termsum: PauliTermSum, propagator: PauliSurrogatePropagator, model: crate::surrogate::model::PauliSurrogateModel }
crate::define_surrogate_propagator! { codec: MajoranaCodec, termsum: MajoranaTermSum, propagator: MajoranaSurrogatePropagator, model: crate::surrogate::model::MajoranaSurrogateModel }
