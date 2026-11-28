### Spec Compliance

- ❌ Issues found: **T1-I1 (Important)**. The actual archive write path does not enforce pending provenance against its individual cap before allocation (`archive/resident_archive.py:721`, `archive/resident_store.py:119`).
- ⚠️ Native Linux/Ceph, full policy CLI integration, and Task2/3 controller gates remain root-owned checks. Conservative zero historical/shared credits are an explicit activation limitation, not a defect in this task.

### Strengths

- `independent_verify.py:33` authenticates preservation authority before loading the source graph. `archive/transport.py:97` returns only after bounded IO, complete EOF and reaped child exit0; `archive/resident_archive.py:817` checks distinct writer/verifier identities and source entries.
- `control_preservation.py:146` supplies an acyclic CONTROL_ONLY pipeline with independent streaming and closed publication. `archive/resident_archive.py:357` retains the policy inventory, application, source-freshness and full receipt flow.
- `reservation.py:113` binds the complete all18 ledger, actual selected slot, release, roots, R/G and nonce. `reservation.py:133` correctly supports per-role pending checks; the defect is its integration into the writer.
- `tests/test_consumer_compatibility.py:20` constructs the real32x881 NPZ fixture, invokes the unchanged consumer/sealer, and checks 31 contact801 worlds plus one genuine no-contact. Recorded GREEN-normal.txt and GREEN-optimized.txt show16 passing tests each with no warnings.

### Issues

#### Critical

None.

#### Important

**T1-I1 — Enforce the pending role cap before archive metadata writes**

`scripts/vega_autonomous_successor005/archive/resident_archive.py:721`; `scripts/vega_autonomous_successor005/archive/resident_store.py:119`; `scripts/vega_autonomous_successor005/archive/resident_store.py:150`; `scripts/vega_autonomous_successor005/reservation.py:141`

remote_dispatch.free_reader validates only existing usage, then exposes aggregate remaining G to resident_store. resident_store._quota subtracts the pending write only from total free bytes; it has no role information. With provenance already at 92,274,688 bytes (for example retained scheduler logs/reviews), raw/archive below cap, and free=R-consumed, a one-byte metadata write is admitted. The subsequent usage check detects the overrun only after retained bytes have crossed the fixed provenance cap. This violates the required individual caps at write boundaries; HOLD afterward cannot undo the allocation without prohibited deletion.

Fix: Thread the pending role and bytes through the actual pre-write guard and check usage plus pending against both the role cap and G before os.write. Cover aggregate slot provenance, including existing evidence/log bytes, for create/stage/writer/provenance/receipt writes. Add a focused production-path regression at cap and cap-minus-one; preserve fail-closed partial evidence.

**T1-I2 — Remove independently maintained copies of the authority/source bootstrap**

`scripts/vega_autonomous_successor005/independent_verify.py:33`; `scripts/vega_autonomous_successor005/archive/resident_archive.py:104`

The new verifier repeats read_remote_packet, authenticate_package_authority, and load_verified_package verbatim from resident_archive.BOOTSTRAP. These are the complete authority-before-execution and source-closure decisions, not small incidental helpers. A focused AST comparison confirms all three copies are identical today, but there is no generation relationship or parity gate. Later fixes to roots, authority admission or source inventory can update one process boundary while leaving the other stale. The supplied task-reviewer rubric explicitly classifies verbatim logic duplication as Important.

Fix: Give the security bootstrap one maintained source, or mechanically generate the isolated entry/bootstrap copies from one canonical definition and enforce exact parity in a focused test. Preserve authority-before-source execution and bounded stdin; do not replace it with an unchecked import.

#### Minor

None.

### Checks and evidence

- Reviewed the supplied full three-commit diff `3d2acd7b4b795e29398a15c61f35bb9f4b5b80d0..0eb9d6b` in bounded sections, alongside the brief, rulings, global constraints, DESIGN, source delta and implementer report. Recovered the first tool output's truncated evidence section; no changed source file was separately reread and no broader crawl or Git command was used.
- One focused read-only `python3 -B` reproduction extracted the actual `remote_dispatch.free_reader` and `resident_store._quota` ASTs from the diff. With a valid index3 zero-credit reservation, usage={raw:0,archive:0,provenance:92274688}, free=R-consumed, and pending=1, the production guard accepted. The actual pure `check_reservation(..., pending={raw:0,archive:0,provenance:1})` rejected with `individual role cap exceeded`. No filesystem allocation or live operation was performed.
- A focused AST comparison confirmed `read_remote_packet`, `authenticate_package_authority`, and `load_verified_package` in `independent_verify.py` are identical to their definitions in `resident_archive.py:104` BOOTSTRAP. This is a new duplication introduced by the entry source, not a complaint about inherited file size.
- No passing suite was rerun. No SSH, Slurm, authority mutation, agent delegation or repository-source mutation occurred; only these requested review artifacts were written.

### Cannot verify / integration limits

- ⚠️ Native Linux/Ceph and the complete policy CLI/release/reservation/publication integration remain unverified here. The 32x881 consumer fixture exercises actual unchanged consumer/sealer bytes, but replaces policy authority/IO plumbing; the actual phase gate has a separate fixture. Root must perform the declared integration gate.
- ⚠️ Task2/3 own durable reservation publication, activation/one-writer lease, actual current-slot absence, external observation of verifier exit0, live polling/drain and shared/derived usage enforcement. Their absence is not a Task1 defect.
- ⚠️ Conservative zero historical-first/shared credit is a declared activation limitation, not a finding. The reported free quota is below zero-credit R, so activation remains HOLD until an independently reviewed admissible solution exists.
- ⚠️ No unchanged-source checks were needed. The supplied diff shows only owned new paths; the claimed unchanged dirty-work inventory and retained historical broad-test evidence were not independently rescanned.

### Assessment

**Task quality: Needs fixes.** Spec blocker: **T1-I1**. Quality blockers: **T1-I1, T1-I2**. The successful fixtures support the byte/application and process design, but cannot compensate for a production write guard that permits an irreversible cap overrun.
