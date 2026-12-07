//! Compatibility with replay records serialized before byte/range lookup deferral.
use sp1_core_executor::{events::ByteLookupEvent, ByteOpcode, ExecutionRecord, Opcode};

#[cfg(not(feature = "mprotect"))]
const LEGACY: &[u8] = include_bytes!("fixtures/record-before-lookup-deferral.bin");
#[cfg(feature = "mprotect")]
const LEGACY: &[u8] = include_bytes!("fixtures/record-before-lookup-deferral-mprotect.bin");

#[test]
fn load_previous_serialized_layout() {
    // The old layout has no final bool; serde(default) alone does not handle bincode EOF.
    assert!(bincode::deserialize::<ExecutionRecord>(LEGACY).is_err());
    let record = ExecutionRecord::from_replay_bytes(LEGACY).unwrap();
    assert!(!record.byte_lookups_deferred);
    assert!(record.global_dependencies_opt);
    assert_eq!(record.cpu_event_count, 7);
    assert_eq!(record.program.instructions.len(), 1);
    assert_eq!(record.program.instructions[0].opcode, Opcode::ADD);
    assert_eq!(record.program.pc_start_abs, 0x1000);
    assert_eq!(record.public_values.proof_nonce, [1, 2, 3, 4]);
    assert_eq!(record.initial_timestamp, 1);
    assert_eq!(record.last_timestamp, 57);
    assert_eq!(record.next_pc, 0x1004);
    assert_eq!(record.byte_lookups.len(), 1);
    assert_eq!(
        record.byte_lookups[&ByteLookupEvent { opcode: ByteOpcode::Range, a: 123, b: 16, c: 0 }],
        3
    );
}

#[test]
fn preserve_current_lookup_ownership() {
    for deferred in [false, true] {
        let mut record = ExecutionRecord::from_replay_bytes(LEGACY).unwrap();
        record.byte_lookups_deferred = deferred;
        let bytes = bincode::serialize(&record).unwrap();
        let decoded = ExecutionRecord::from_replay_bytes(&bytes).unwrap();
        assert_eq!(decoded.byte_lookups_deferred, deferred);
        assert_eq!(decoded.byte_lookups, record.byte_lookups);
        assert_eq!(decoded.public_values.proof_nonce, record.public_values.proof_nonce);
    }
}

#[test]
fn reject_malformed_replay_records() {
    // Only the new final marker may be absent. Older fields must be complete.
    for end in 0..LEGACY.len() {
        assert!(ExecutionRecord::from_replay_bytes(&LEGACY[..end]).is_err(), "prefix {end}");
    }
    let mut bytes = LEGACY.to_vec();
    bytes.push(2); // Invalid bool must not be interpreted as a missing field.
    assert!(ExecutionRecord::from_replay_bytes(&bytes).is_err());
    bytes[LEGACY.len()] = 1;
    bytes.push(0); // Current records must not silently accept trailing garbage.
    assert!(ExecutionRecord::from_replay_bytes(&bytes).is_err());
}
