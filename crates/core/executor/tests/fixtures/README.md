# Legacy replay fixtures

These small synthetic records use the `bincode` layout from before
`ExecutionRecord::byte_lookups_deferred` existed. That layout is a current record
without its final byte. They contain a nonempty program,
a byte-lookup entry, and nonzero record metadata. They are serialization fixtures,
not valid proving witnesses or benchmark artifacts.

There are separate default and `mprotect` fixtures because that feature changes
the serialized public-values layout independently of lookup deferral.

To regenerate, save the following source as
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
    let bytes = bincode::serialize(&record).unwrap();
    std::fs::write(std::env::args().nth(1).unwrap(), &bytes[..bytes.len() - 1]).unwrap();
}
```

Run:

```sh
cargo run --release -p sp1-core-executor --example legacy_replay_fixture -- record-before-lookup-deferral.bin
cargo run --release -p sp1-core-executor --features mprotect --example legacy_replay_fixture -- record-before-lookup-deferral-mprotect.bin
```
