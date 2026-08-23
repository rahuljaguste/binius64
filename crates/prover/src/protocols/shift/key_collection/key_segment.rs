// Copyright 2025 Irreducible Inc.
// Copyright 2026 The Binius Developers

use std::ops::Range;

use binius_utils::serialization::{DeserializeBytes, SerializationError, SerializeBytes};
use bytes::{Buf, BufMut};

use super::{
	builder::BuilderKey,
	dense_shift_encoding::DenseShiftEncoding,
	key::{ConstraintIndex, Key},
};

/// One value-vector segment's keys, public or hidden.
/// Indexed so each word's constraints can be found without a scan.
#[derive(Debug, Clone)]
pub struct KeySegment {
	/// Every key of the segment, flattened into one vector.
	pub keys: Vec<Key>,
	/// One range per word, at that word's segment-relative index.
	/// The range names that word's keys inside the flattened keys vector.
	pub key_ranges: Vec<Range<u32>>,
	/// The constraint indices the keys reference, flattened into one vector.
	pub constraint_indices: Vec<ConstraintIndex>,
	/// The shift sequences the segment's keys name.
	pub dense_shift_enc: DenseShiftEncoding,
}

impl KeySegment {
	/// The number of words the segment covers.
	pub const fn n_words(&self) -> usize {
		self.key_ranges.len()
	}

	/// The keys for the word at the given segment-relative index.
	pub fn word_keys(&self, index: usize) -> &[Key] {
		let Range { start, end } = self.key_ranges[index];
		&self.keys[start as usize..end as usize]
	}

	/// Builds the segment's keys from the builder keys lists of its words.
	pub(super) fn build(builder_key_lists: Vec<Vec<BuilderKey>>) -> Self {
		// Every distinct shift sequence across every word, before any per-key index is assigned.
		let dense_shift_enc = DenseShiftEncoding::new(
			builder_key_lists
				.iter()
				.flatten()
				.map(|builder_key| builder_key.shift_seq),
		);

		// Word w's keys occupy a contiguous run in the flattened keys vector.
		// A running offset gives each word's run its start and end.
		let key_ranges = builder_key_lists
			.iter()
			.scan(0u32, |offset, builder_keys| {
				let start = *offset;
				*offset += builder_keys.len() as u32;
				Some(start..*offset)
			})
			.collect();

		let mut keys = Vec::new();
		let mut constraint_indices = Vec::new();

		for builder_key in builder_key_lists.into_iter().flatten() {
			let BuilderKey {
				shift_seq,
				operation,
				constraint_indices: mut builder_constraint_indices,
			} = builder_key;

			// Sort constraint indices by operand index, so a later linear scan can detect each
			// operand's boundary with no extra bookkeeping.
			builder_constraint_indices
				.sort_by_key(|constraint_index| constraint_index.operand_index);

			let start = constraint_indices.len() as u32;
			constraint_indices.extend(builder_constraint_indices);
			let end = constraint_indices.len() as u32;
			keys.push(Key {
				dense_shift_idx: dense_shift_enc.dense_idx(shift_seq),
				operation,
				range: start..end,
			});
		}

		Self {
			keys,
			key_ranges,
			constraint_indices,
			dense_shift_enc,
		}
	}
}

impl SerializeBytes for KeySegment {
	fn serialize(&self, mut write_buf: impl BufMut) -> Result<(), SerializationError> {
		self.keys.serialize(&mut write_buf)?;

		// Serialize key_ranges as pairs of start/end
		(self.key_ranges.len() as u32).serialize(&mut write_buf)?;
		for range in &self.key_ranges {
			range.start.serialize(&mut write_buf)?;
			range.end.serialize(&mut write_buf)?;
		}

		self.constraint_indices.serialize(&mut write_buf)?;
		self.dense_shift_enc.serialize(write_buf)
	}
}

impl DeserializeBytes for KeySegment {
	fn deserialize(mut read_buf: impl Buf) -> Result<Self, SerializationError> {
		let keys = Vec::<Key>::deserialize(&mut read_buf)?;

		// Deserialize key_ranges.
		//
		// The length is a declared `u32` with no backing data, so a four-byte edit can ask for
		// four billion ranges — about 32 GiB — from a payload that stays small. Each range costs
		// two more `u32`s on the wire, so a length the buffer cannot possibly supply is a
		// malformed payload; refusing it here bounds the allocation by what was actually sent.
		let len = u32::deserialize(&mut read_buf)? as usize;
		let bytes_per_range = 2 * size_of::<u32>();
		if len.saturating_mul(bytes_per_range) > read_buf.remaining() {
			return Err(SerializationError::NotEnoughBytes);
		}
		let mut key_ranges = Vec::with_capacity(len);
		for _ in 0..len {
			let start = u32::deserialize(&mut read_buf)?;
			let end = u32::deserialize(&mut read_buf)?;
			key_ranges.push(start..end);
		}

		let constraint_indices = Vec::<ConstraintIndex>::deserialize(&mut read_buf)?;
		let dense_shift_enc = DenseShiftEncoding::deserialize(&mut read_buf)?;

		Ok(KeySegment {
			keys,
			key_ranges,
			constraint_indices,
			dense_shift_enc,
		})
	}
}

#[cfg(test)]
mod dos_tests {
	use binius_utils::{DeserializeBytes, SerializeBytes};

	use super::*;

	/// A declared length the payload cannot back is refused, not allocated.
	///
	/// `key_ranges`' length is a bare `u32` with no backing data, so without a bound a four-byte
	/// edit asks for ~32 GiB. This builds exactly that: an honest segment whose declared count is
	/// replaced by `u32::MAX`, leaving the payload the same size.
	#[test]
	fn a_declared_length_the_payload_cannot_back_is_refused() {
		let segment = KeySegment::build(vec![Vec::new(), Vec::new()]);
		let mut bytes = Vec::new();
		segment.serialize(&mut bytes).unwrap();
		KeySegment::deserialize(bytes.as_slice()).expect("the honest segment round-trips");

		// Find the declared range count and inflate it. It follows the keys vector, so locate it
		// by re-serializing a segment with a known count and diffing is overkill — instead assert
		// the honest count is present and replace that exact encoding.
		let honest = u32::try_from(segment.key_ranges.len()).unwrap();
		let needle = honest.to_le_bytes();
		let at = bytes
			.windows(4)
			.position(|w| w == needle)
			.expect("the declared count is on the wire");
		bytes[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());

		// Refused rather than allocated. Without the bound this asks for 4 billion ranges.
		assert!(
			KeySegment::deserialize(bytes.as_slice()).is_err(),
			"a length the payload cannot back must be refused, not allocated"
		);
	}
}
