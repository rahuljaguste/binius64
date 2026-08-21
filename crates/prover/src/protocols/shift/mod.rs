// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

mod claims;
mod key_collection;
pub mod monster;
pub mod outer;
pub mod phase_1;
pub mod phase_2;
mod prove;
mod segment_words;
mod shift_ind;

pub use claims::{OperatorClaims, PreparedOperatorClaims};
pub use key_collection::{
	ConstraintIndex, DenseShiftEncoding, KeyCollection, KeySegment, Operation, build_key_collection,
};
// The monster multilinear decoupled from this protocol's own sumcheck, for an independent
// sumcheck (a delegated-claim batching argument) to fold. Unlike the `monster` module itself,
// this seam is meant to be depended on.
pub use monster::{MonsterMultilinear, MonsterOperatorWeights, MonsterWeights};
pub use phase_2::ShiftOutput;
pub use prove::{OperatorData, PreparedOperatorData, prove};
pub use segment_words::SegmentWords;
pub use shift_ind::{ShiftChallenge, ShiftChallengePoint, ShiftIndOutput, ShiftIndSumcheck};
