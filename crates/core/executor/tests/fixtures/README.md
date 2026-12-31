# Legacy replay fixtures

These small synthetic records use the current Global curve layout, with the final
`ExecutionRecord::byte_lookups_deferred` field omitted. They contain a nonempty
program, a byte-lookup entry, and nonzero record metadata. They test compatibility
with the layout before lookup deferral. They are not valid proving witnesses or
benchmark artifacts.

There are separate default and `mprotect` fixtures because that feature changes
the serialized public-values layout independently of lookup deferral. Regenerate
both when the Global curve degree changes. Replay does not migrate between curve
degrees.

To regenerate from this checkout, save the following source as
`crates/core/executor/examples/legacy_replay_fixture.rs`:

```rust
use sp1_core_executor::{events::ByteLookupEvent, ByteOpcode, ExecutionRecord, Instruction, Opcode, Program};
use std::sync::Arc;

fn main() {
    let program = Program::new(
        vec![Instruction::new(Opcode::ADD, 1, 2, 3, false, false)],
        0x1000,
        0x1000,
    );
    let mut record = ExecutionRecord::new(Arc::new(program), [1, 2, 3, 4], true);
    record.cpu_event_count = 7;
    record.initial_timestamp = 1;
    record.last_timestamp = 57;
    record.next_pc = 0x1004;
    record.byte_lookups.insert(
        ByteLookupEvent { opcode: ByteOpcode::Range, a: 123, b: 16, c: 0 },
        3,
    );
    let mut bytes = bincode::serialize(&record).unwrap();
    assert_eq!(bytes.pop(), Some(0));
    std::fs::write(std::env::args().nth(1).unwrap(), bytes).unwrap();
}
```

Run from the repository root, then remove the temporary example:

```sh
cargo run --release -p sp1-core-executor --example legacy_replay_fixture -- crates/core/executor/tests/fixtures/record-before-lookup-deferral.bin
cargo run --release -p sp1-core-executor --features mprotect --example legacy_replay_fixture -- crates/core/executor/tests/fixtures/record-before-lookup-deferral-mprotect.bin
```
