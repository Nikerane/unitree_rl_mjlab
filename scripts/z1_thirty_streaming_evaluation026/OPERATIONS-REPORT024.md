# Mixed recovery evaluation024 operations report

UNISSUED preparation. Sole owned operations adapter now released to root. Original E, training operations/protocol, scientific source, vendors, bank and measurement unchanged. No SSH, sacct execution, checkpoints/models, native physics, grants or jobs. All accounting CLI tests inject pure bounded outputs.

Same finite binder → case0 canary → array1–59 → file-only closure;60cases/1920 nominal starts,CPU2/8GiB/thread2/GPUhidden/max7,7200scase/8100sbatch,no retry/resume/requeue. New bootstrap/all4batches use exact recovery E paths/namespace; no old E execution paths. Four-argument release constructor and separate grants retained. Actual mixed training jobs are authenticated from resolved lineages and never original failed jobs.

Binder authenticates full30 mixed seals and nine actual new allocationIDs, then captures bounded sacct version+9COMPLETED/0:0 rows. Stored snapshot, its digest and start/observed/issue/grant clocks are bound in durable receipt. Future/out-of-grant snapshot clocks reject before publication. Parent, isolated child and historical closure read immutable snapshot; no live sacct percase. read_binding validates E authority at authentic saved issue; new parent/child claims still validate current time. Child rechecks binding before marker; PASS closure validates binder once, then retains historical file-audit semantics after expiry.

Root-requested terminal commit fix: exact canonical+newline resolved/receipt bytes are charged prospectively against control/total caps and globalquota; external remaining/free refreshed after producer joins; final authority check precedes writes. resolved then bind-complete commit has no later fallible quota/grant check. Actual pre-fix RED proves the old order could leave durable success before a later check raised. Original physical-case lifecycle was not altered.

Capacity reserves only new E3096MiB less its materialized bytes, one1GiB floor plus2GiB spare, known external remaining1.5GiB and any explicit extra commitment. required_free supports full new training7936MiB less new trainingbytes until authenticated full30+9terminal closure. OldE/R2 occupancy never offsets fresh namespaces. Existing private/log/partial/control/overshoot accounting and own-child cleanup remain intact.

Validation: final94 tests PASS normal and -O (25protocol +69operations). Existing38 adapted operational tests plus31 focused new cases cover real temp-byte binder/shared-lineage joins, dynamic receiptjobs, actual parser command/options/output bounds, wrong jobs/completion/finalseals/grants/clock/refusal, historical snapshot tamper, child premarker verification, historicalclosure afterexpiry, newnamespace capacity/externalgrowth/deletion and all entry/batch origins. Synthetic fixtures substitute unavailable remote package/source/kernel authority; they do not constitute real producer admission, runtime qualification or actual Slurm evidence. Optimized pytest warning expected; runtime guards use exceptions.

## Exact owned source/test freeze

- `scripts/z1_thirty_streaming_evaluation025/operations.py` SHA256 `c4b16706ba4e9d5b8b83e90d58fd4ce386b463e8e646550b1bc780c7703e5f76`
- `scripts/z1_thirty_streaming_evaluation025/bootstrap.py` SHA256 `87de72f7f1fe974db2a223d3173270e028c0013c47b0f70241924d635c4414d7`
- `scripts/z1_thirty_streaming_evaluation025/__main__.py` SHA256 `e7423a900fddf27a3cb859c05a024ef9ab124691551892a4da46b176e3b4da32`
- `scripts/z1_thirty_streaming_evaluation025/capacity.py` SHA256 `20a4a7336d17b2d968f9bdaa5f91ea70aba70b5462f6057806f192415f3b4381`
- `scripts/z1_thirty_streaming_evaluation025/binder.sbatch` SHA256 `047445ab54ce86fac7e780509d729334be59055147b4d5eb0dd383cb9d9dc2db`
- `scripts/z1_thirty_streaming_evaluation025/canary.sbatch` SHA256 `535bd787b4b7a21ed1a2c32a3f91b5133ff570f0bf9d14d227f097de781dabea`
- `scripts/z1_thirty_streaming_evaluation025/evaluation.sbatch` SHA256 `5b40e99586f5e372f9f2fe8ca6882fa3d0b1b9bec5e91aba5fb1bd04b3800d05`
- `scripts/z1_thirty_streaming_evaluation025/closure.sbatch` SHA256 `7d009035a305f1543eab04e69153595a50c549b1e6756df9a2dbdbd411fa5c16`
- `tests/test_thirty_recovery_evaluation024_operations.py` SHA256 `51e605cdf7b9c3b6796b22119041b05c0dd8ee44293f6d08292dd83eebe92fe8`

## Actual snapshot RED evidence
SHA256 `c9b86f173d5fc715ddfbfd3e433e74716cd811f3fcc81586c78790d6a6c2e77c`

```text
============================= test session starts ==============================
platform darwin -- Python 3.10.20, pytest-9.0.3, pluggy-1.6.0
rootdir: /Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab
configfile: pytest.ini
plugins: typeguard-4.5.2
collected 46 items

tests/test_thirty_recovery_evaluation024_operations.py ................. [ 36%]
............................F                                            [100%]

=================================== FAILURES ===================================
_____ test_mixed_binder_tamper_holds_without_publication[expiredsnapshot] ______
tests/test_thirty_recovery_evaluation024_operations.py:711: in test_mixed_binder_tamper_holds_without_publication
    with pytest.raises(ValueError):s.op.bind_completed(s.release,s.grant,now=100,quota_free=lambda:10**20,collect=lambda *a,**k:r,scan=s.scan,writer=s.writer,terminal_reader=terminal)
E   Failed: DID NOT RAISE <class 'ValueError'>
=========================== short test summary info ============================
FAILED tests/test_thirty_recovery_evaluation024_operations.py::test_mixed_binder_tamper_holds_without_publication[expiredsnapshot]
========================= 1 failed, 45 passed in 3.60s =========================

```

## Actual terminal-commit RED evidence
SHA256 `1ceb8b3660ef27c6c0a106eb3e0d94d7426211ab4ae545818f4662a422907c43`

```text
============================= test session starts ==============================
platform darwin -- Python 3.10.20, pytest-9.0.3, pluggy-1.6.0
rootdir: /Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab
configfile: pytest.ini
plugins: typeguard-4.5.2
collected 68 items / 66 deselected / 2 selected

tests/test_thirty_recovery_evaluation024_operations.py FF                [100%]

=================================== FAILURES ===================================
__ test_binder_prospective_exact_controls_refuses_before_success_publication ___
tests/test_thirty_recovery_evaluation024_operations.py:851: in test_binder_prospective_exact_controls_refuses_before_success_publication
    assert not (s.root/'bind-complete.json').exists()
E   AssertionError: assert not True
E    +  where True = exists()
E    +    where exists = (PosixPath('/private/var/folders/rp/p16f79hj673f0nx2bz0frx0m0000gn/T/pytest-of-nikerane/pytest-242/test_binder_prospective_exact_0/fresh-E') / 'bind-complete.json').exists
E    +      where PosixPath('/private/var/folders/rp/p16f79hj673f0nx2bz0frx0m0000gn/T/pytest-of-nikerane/pytest-242/test_binder_prospective_exact_0/fresh-E') = namespace(op=<module 'z1_thirty_streaming_evaluation025.operations' from '/Users/nikerane/.codex/worktrees/a370/unitree...mixed_binder_fixture.<locals>.store at 0x1028e6a70>, read=<function mixed_binder_fixture.<locals>.read at 0x1028e6b90>).root
_ test_binder_has_no_fallible_quota_or_authority_checks_after_terminal_commit __
tests/test_thirty_recovery_evaluation024_operations.py:869: in test_binder_has_no_fallible_quota_or_authority_checks_after_terminal_commit
    receipt=op.bind_completed(s.release,s.grant,now=100,quota_free=lambda:10**20,collect=lambda *a,**k:s.resolved,scan=s.scan,writer=s.writer,terminal_reader=lambda jobs:dict(terminal_snapshot(jobs),observed_epoch=101))
scripts/z1_thirty_streaming_evaluation025/operations.py:68: in bind_completed
    check_budget(release,quota_free=quota_free,scan=scan,other_reserve=other_reserve,external_usage=external_usage,training_terminal=True)
tests/test_thirty_recovery_evaluation024_operations.py:863: in budget
    assert not state['committed'],'fallible quota check after durable success'
E   AssertionError: fallible quota check after durable success
E   assert not True
=========================== short test summary info ============================
FAILED tests/test_thirty_recovery_evaluation024_operations.py::test_binder_prospective_exact_controls_refuses_before_success_publication
FAILED tests/test_thirty_recovery_evaluation024_operations.py::test_binder_has_no_fallible_quota_or_authority_checks_after_terminal_commit
======================= 2 failed, 66 deselected in 0.96s =======================

```

## Actual final normal evidence
SHA256 `b8a33a257277341b140a753985bec3c38e9b1021a2f2b55348e8705b44a5d911`

```text
============================= test session starts ==============================
platform darwin -- Python 3.10.20, pytest-9.0.3, pluggy-1.6.0
rootdir: /Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab
configfile: pytest.ini
plugins: typeguard-4.5.2
collected 94 items

tests/test_thirty_recovery_evaluation024_protocol.py ................... [ 20%]
......                                                                   [ 26%]
tests/test_thirty_recovery_evaluation024_operations.py ................. [ 44%]
....................................................                     [100%]

============================= 94 passed in 23.41s ==============================

```

## Actual final optimized evidence
SHA256 `c407feae7221fecdc7e39d45befd4ff9252c38750851a536cd3cc3664bd741b1`

```text
============================= test session starts ==============================
platform darwin -- Python 3.10.20, pytest-9.0.3, pluggy-1.6.0
rootdir: /Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab
configfile: pytest.ini
plugins: typeguard-4.5.2
collected 94 items

tests/test_thirty_recovery_evaluation024_protocol.py ................... [ 20%]
......                                                                   [ 26%]
tests/test_thirty_recovery_evaluation024_operations.py ................. [ 44%]
....................................................                     [100%]

=============================== warnings summary ===============================
../../../../miniconda3/envs/unitree_mjlab/lib/python3.10/site-packages/_pytest/config/__init__.py:1310
  /Users/nikerane/miniconda3/envs/unitree_mjlab/lib/python3.10/site-packages/_pytest/config/__init__.py:1310: PytestConfigWarning: assertions not in test modules or plugins will be ignored because assert statements are not executed by the underlying Python interpreter (are you using python -O?)
  
    self._warn_about_missing_assertion(mode)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================== 94 passed, 1 warning in 23.00s ========================

```

Writer release: all listed operations-owned source/test files are relinquished to root for canonical freeze and actual focused model review. This report is preparation evidence and confers no execution authority.

## Received-signal repair — amended writer release

WRITER_RELEASED for root's new canonical freeze and targeted actual review. Prior94-test evidence and original maps above remain preserved. Only this package's operations.py, its operations test file and this report changed; the existing async signal fixture remains intact. Training was separately reopened by root for the same exception/latch plus two narrow timer/admission corrections, documented in its report. Protocol/science/vendor/old-E/capacity/batches are unchanged.

The root-qualified optimized replay of released c4b16706… operations and51e605cd… tests produced36 PASS/500 after the SIGTERM handler actually entered. The deterministic regression wraps only the kernel poll/control behind a REAL DefaultSelector.select: the built-in InterruptedError is swallowed by the stdlib selector, then the old supervisor sees no saved error and writes PASS. The blocked-initial-mask diagnostic was a separate scenario and was falsified as the qualified failure's cause by the actual handler trace.

supervise_case now raises SupervisorInterrupted(RuntimeError), outside the selector's InterruptedError catch, and latches the received signum before begin_cleanup. Live checks and the terminal/postwrite guard success decision reject any latched interruption, including one caught by an injected collaborator. The latch is separate from cleanup_live so bounded failure persistence is still possible. Actual tests prove an intentionally swallowed stop in the poll and a later swallowed stop after final.json cannot leave a usable PASS guard; the latter writes the existing terminal-rejected record. Existing cleanup alarm, consumed/no-retry handling and physical integration are preserved. There is no new job, controller, signal approval or physical execution.

Validation on the final mapped bytes (a370 worktree; Python3.10.20; pure fixtures only):

```text
============================= test session starts ==============================
platform darwin -- Python 3.10.20, pytest-9.0.3, pluggy-1.6.0
rootdir: /Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab
configfile: pytest.ini
plugins: typeguard-4.5.2
collected 204 items

tests/test_training_recovery024_protocol.py ............................ [ 13%]
......                                                                   [ 16%]
tests/test_training_recovery024_operations.py .......................... [ 29%]
...............................................                          [ 52%]
tests/test_thirty_recovery_evaluation024_protocol.py ................... [ 61%]
......                                                                   [ 64%]
tests/test_thirty_recovery_evaluation024_operations.py ................. [ 73%]
.......................................................                  [100%]

============================= 204 passed in 41.93s =============================
```

Optimized:

```text
============================= test session starts ==============================
platform darwin -- Python 3.10.20, pytest-9.0.3, pluggy-1.6.0
rootdir: /Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab
configfile: pytest.ini
plugins: typeguard-4.5.2
collected 204 items

tests/test_training_recovery024_protocol.py ............................ [ 13%]
......                                                                   [ 16%]
tests/test_training_recovery024_operations.py .......................... [ 29%]
...............................................                          [ 52%]
tests/test_thirty_recovery_evaluation024_protocol.py ................... [ 61%]
......                                                                   [ 64%]
tests/test_thirty_recovery_evaluation024_operations.py ................. [ 73%]
.......................................................                  [100%]

=============================== warnings summary ===============================
../../../../miniconda3/envs/unitree_mjlab/lib/python3.10/site-packages/_pytest/config/__init__.py:1310
  /Users/nikerane/miniconda3/envs/unitree_mjlab/lib/python3.10/site-packages/_pytest/config/__init__.py:1310: PytestConfigWarning: assertions not in test modules or plugins will be ignored because assert statements are not executed by the underlying Python interpreter (are you using python -O?)
  
    self._warn_about_missing_assertion(mode)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================= 204 passed, 1 warning in 41.99s ========================
```

Original asynchronous mixed signal fixture,500 local optimized replays:

```text
{"iterations": 500, "counts": {"FAILED_NO_RETRY": 500}, "pins": {"tests/test_thirty_recovery_evaluation024_operations.py": "46def89723f062875a71448c64499b12d18b6658d4e5101871a80941ef7ea764", "scripts/z1_thirty_streaming_evaluation025/operations.py": "4fc24c7efef486cb7657eb8255572c50ad9ffb063c33573e90a248a398b80727"}}
```

The original async signal fixture was retained unchanged; this is not a weakened expected result. Root's qualified Linux replay of the prior bytes had36 unexpectedPASS/500 despite actual handler entry. The real-selector deterministic regressions first failed in BOTH packages (four RED cases: normal selector catch and deliberately swallowed exception in each package), then passed with this repair. A separate received-stop callback after child exit/at terminal guard also rejects success. Full final result:204 PASS normal and -O =34 training protocol +73 training operations +25 mixed protocol +72 mixed operations. Pytest's optimized warning is retained. Production guards use explicit exceptions. No scientific imports/constructor/model/checkpoint load, native physics, jobs, grants or retries were used. Root still must run qualified500 and obtain actual focused source review before approval.

### Amended changed-file map

These replace only the corresponding current-file pins for a new root freeze; the original map above remains historical.

```json
{
  "scripts/z1_thirty_streaming_evaluation025/operations.py": "4fc24c7efef486cb7657eb8255572c50ad9ffb063c33573e90a248a398b80727",
  "tests/test_thirty_recovery_evaluation024_operations.py": "46def89723f062875a71448c64499b12d18b6658d4e5101871a80941ef7ea764"
}
```

All other operations-owned source/batch files retain their original listed pins. Actual producer/Slurm/runtime/storage qualification and real six-replacement approval remain unissued root gates.


## AMENDMENT — focused Opus mixed-E revision (root-requested reopening)

Status: UNISSUED / NEEDS_FOCUSED_REREVIEW. Original report/freeze/approval-scope history above remains preserved. Actual Fable final-source verdict was APPROVE_REVIEWED_MIXED_EVALUATION_SCOPE024 for its prior packet; Opus requested source fixes. This amendment does not imply either reviewer approved the new source. Root canonical freeze must be revised before focused Opus rereview. Training files and frozen old E remain untouched.

Confirmed source fixes: (1) selected checkpoint/live/initial references must equal full recomputed seal references including path/SHA/size; (2) mixed final schema, historical grant digest, retry=False and exact slot are joined in shared parent/child/historical validator; (3) E recovery package map/root must equal the actual pinned historical training grant package manifest, followed by the pinned training operations.verify_package with historical authority only; (4) exact serialized closure metadata is prospectively charged against new E control/total caps and freshfree>=one floor+pending before main commits it, with no postterminal resource/authority check. All60HOLD closure does not require funding the entire future physical E scope and never releases unused training commitment.

Additional focused guard: fresh record identity cannot equal original77a. All60 static descriptors are joined to the independent closed recovery constructor including family/cell/seed/std/slot/output/checkpoint/live/completion/manifest paths. Actual collector invokes existing stdlib full marker/contract record validation before publication. No new physics, model loads, source/runtime claims, grants, jobs or SSH. Advisory atomic-publication/reporting extensions remain outside this scope.

Tests now use full real-seal shape (checkpoints[label].checkpoint/live and files.initial), real temporary byte refs and self-consistent replaced checkpoint/live pair rejection. Package tests invoke the actual filesystem verify_package helper against inert temp source without executing that source. Closure tests prove exact cap/floor boundaries and all60HOLD metadata behavior. Actual RED11 failures + packageRED4 failures precede fixes. Final113 pure tests PASS normal/-O (37protocol+76operations), including prior root interrupt regressions. Expected optimized pytest warning only. Synthetic fixtures do not substitute for actual remote runtime admission.

### Prior actual review records (preserved scope)

- `.superpowers/sdd/2026-10-31-z1-training-evaluation-goal023/failure-investigation024/mixed-evaluation-panel024/final-source/fable-answer024.md` SHA256 `3cd52e375874ac689e95311b2b490189ed9a89f007921a4b97ee966d4eb70260`
- `.superpowers/sdd/2026-10-31-z1-training-evaluation-goal023/failure-investigation024/mixed-evaluation-panel024/final-source/opus-answer024.md` SHA256 `01f4513039879ac318e26e0b1a17a27a131b698b0663539b9a66a385876a33a2`

### Amendment exact source/test freeze

- `scripts/z1_thirty_streaming_evaluation025/producer.py` SHA256 `dd2d831cdfcf91bef9efef3087393984c954b407b34fb91b312f54aaa20f9658`
- `scripts/z1_thirty_streaming_evaluation025/records.py` SHA256 `7659f87d8d9efb144111203034ddd4557df9a39171439e8b725278037d7a9798`
- `scripts/z1_thirty_streaming_evaluation025/operations.py` SHA256 `4ca584f887be1b1c2fde154652498a2e8a228780a223ba11c303de4e742fd019`
- `scripts/z1_thirty_streaming_evaluation025/__main__.py` SHA256 `33150ceb179904df22cf00a4cd19d88736075497aa187c7bb880f6eadb2834cf`
- `tests/test_thirty_recovery_evaluation024_protocol.py` SHA256 `2939767a0ad487d5646f56b607dd273aa40ae60b52e0ba5c193acb421ae44dd8`
- `tests/test_thirty_recovery_evaluation024_operations.py` SHA256 `160a519d5605481bfd561e3dddbd9dc84b491ad91fd1673da873c9324c1e9b6d`

### Actual focused RED
SHA256 `b584c8a0696351012a1c3e0fb31fb7802128812e229db4baef512118148a91b3`

```text
============================= test session starts ==============================
platform darwin -- Python 3.10.20, pytest-9.0.3, pluggy-1.6.0
rootdir: /Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab
configfile: pytest.ini
plugins: typeguard-4.5.2
collected 108 items / 97 deselected / 11 selected

tests/test_thirty_recovery_evaluation024_protocol.py FFFFFFFF            [ 72%]
tests/test_thirty_recovery_evaluation024_operations.py FFF               [100%]

=================================== FAILURES ===================================
___ test_selected_reference_must_equal_recomputed_training_seal[checkpoint] ____
tests/test_thirty_recovery_evaluation024_protocol.py:133: in test_selected_reference_must_equal_recomputed_training_seal
    with pytest.raises(ValueError,match='sealed.*reference'):
E   Failed: DID NOT RAISE <class 'ValueError'>
______ test_selected_reference_must_equal_recomputed_training_seal[live] _______
tests/test_thirty_recovery_evaluation024_protocol.py:133: in test_selected_reference_must_equal_recomputed_training_seal
    with pytest.raises(ValueError,match='sealed.*reference'):
E   Failed: DID NOT RAISE <class 'ValueError'>
_____ test_selected_reference_must_equal_recomputed_training_seal[initial] _____
tests/test_thirty_recovery_evaluation024_protocol.py:133: in test_selected_reference_must_equal_recomputed_training_seal
    with pytest.raises(ValueError,match='sealed.*reference'):
E   Failed: DID NOT RAISE <class 'ValueError'>
_____ test_actual_terminal_proof_bound_to_training_issuance[schema-other] ______
tests/test_thirty_recovery_evaluation024_protocol.py:143: in test_actual_terminal_proof_bound_to_training_issuance
    with pytest.raises(ValueError,match='mixed slot final identity'):
E   Failed: DID NOT RAISE <class 'ValueError'>
_ test_actual_terminal_proof_bound_to_training_issuance[grant_sha256-0000000000000000000000000000000000000000000000000000000000000000] _
tests/test_thirty_recovery_evaluation024_protocol.py:143: in test_actual_terminal_proof_bound_to_training_issuance
    with pytest.raises(ValueError,match='mixed slot final identity'):
E   Failed: DID NOT RAISE <class 'ValueError'>
______ test_actual_terminal_proof_bound_to_training_issuance[retry-True] _______
tests/test_thirty_recovery_evaluation024_protocol.py:143: in test_actual_terminal_proof_bound_to_training_issuance
    with pytest.raises(ValueError,match='mixed slot final identity'):
E   Failed: DID NOT RAISE <class 'ValueError'>
________ test_actual_terminal_proof_bound_to_training_issuance[slot-8] _________
tests/test_thirty_recovery_evaluation024_protocol.py:143: in test_actual_terminal_proof_bound_to_training_issuance
    with pytest.raises(ValueError,match='mixed slot final identity'):
E   Failed: DID NOT RAISE <class 'ValueError'>
_____ test_all60_descriptors_join_independent_closed_recovery_constructor ______
tests/test_thirty_recovery_evaluation024_protocol.py:148: in test_all60_descriptors_join_independent_closed_recovery_constructor
    p.validate_recovery_matrix(recovery)
E   AttributeError: module 'z1_thirty_streaming_evaluation025.producer' has no attribute 'validate_recovery_matrix'
_____ test_closure_exact_pending_caps_before_metadata_write[control_bytes] _____
tests/test_thirty_recovery_evaluation024_operations.py:928: in test_closure_exact_pending_caps_before_metadata_write
    op.write_closure(release,result,quota_free=lambda:10**20)
E   AttributeError: module 'z1_thirty_streaming_evaluation025.operations' has no attribute 'write_closure'
______ test_closure_exact_pending_caps_before_metadata_write[total_bytes] ______
tests/test_thirty_recovery_evaluation024_operations.py:928: in test_closure_exact_pending_caps_before_metadata_write
    op.write_closure(release,result,quota_free=lambda:10**20)
E   AttributeError: module 'z1_thirty_streaming_evaluation025.operations' has no attribute 'write_closure'
_____ test_hold_closure_needs_only_reserved_metadata_caps_and_single_floor _____
tests/test_thirty_recovery_evaluation024_operations.py:939: in test_hold_closure_needs_only_reserved_metadata_caps_and_single_floor
    op.write_closure(release,result,quota_free=lambda:a.LIMITS['quota_floor']+pending-1)
E   AttributeError: module 'z1_thirty_streaming_evaluation025.operations' has no attribute 'write_closure'
=========================== short test summary info ============================
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_selected_reference_must_equal_recomputed_training_seal[checkpoint]
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_selected_reference_must_equal_recomputed_training_seal[live]
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_selected_reference_must_equal_recomputed_training_seal[initial]
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_actual_terminal_proof_bound_to_training_issuance[schema-other]
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_actual_terminal_proof_bound_to_training_issuance[grant_sha256-0000000000000000000000000000000000000000000000000000000000000000]
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_actual_terminal_proof_bound_to_training_issuance[retry-True]
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_actual_terminal_proof_bound_to_training_issuance[slot-8]
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_all60_descriptors_join_independent_closed_recovery_constructor
FAILED tests/test_thirty_recovery_evaluation024_operations.py::test_closure_exact_pending_caps_before_metadata_write[control_bytes]
FAILED tests/test_thirty_recovery_evaluation024_operations.py::test_closure_exact_pending_caps_before_metadata_write[total_bytes]
FAILED tests/test_thirty_recovery_evaluation024_operations.py::test_hold_closure_needs_only_reserved_metadata_caps_and_single_floor
====================== 11 failed, 97 deselected in 3.36s =======================

```

### Actual executed-package RED
SHA256 `ecdbefefcb742554fea97ce833b0a1f336852a71214b48236f982411b22f9b6a`

```text
============================= test session starts ==============================
platform darwin -- Python 3.10.20, pytest-9.0.3, pluggy-1.6.0
rootdir: /Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab
configfile: pytest.ini
plugins: typeguard-4.5.2
collected 37 items / 33 deselected / 4 selected

tests/test_thirty_recovery_evaluation024_protocol.py FFFF                [100%]

=================================== FAILURES ===================================
_______ test_historical_training_grant_joins_executed_package_map[none] ________
tests/test_thirty_recovery_evaluation024_protocol.py:179: in test_historical_training_grant_joins_executed_package_map
    assert checks==[('historical',10),('package',None)]
E   AssertionError: assert [('historical', 10)] == [('historical...ckage', None)]
E     
E     Right contains one more item: ('package', None)
E     Use -v to get more diff
_______ test_historical_training_grant_joins_executed_package_map[files] _______
tests/test_thirty_recovery_evaluation024_protocol.py:181: in test_historical_training_grant_joins_executed_package_map
    with pytest.raises(ValueError,match='package'):
E   Failed: DID NOT RAISE <class 'ValueError'>
_______ test_historical_training_grant_joins_executed_package_map[root] ________
tests/test_thirty_recovery_evaluation024_protocol.py:181: in test_historical_training_grant_joins_executed_package_map
    with pytest.raises(ValueError,match='package'):
E   Failed: DID NOT RAISE <class 'ValueError'>
_______ test_historical_training_grant_joins_executed_package_map[disk] ________
tests/test_thirty_recovery_evaluation024_protocol.py:181: in test_historical_training_grant_joins_executed_package_map
    with pytest.raises(ValueError,match='package'):
E   Failed: DID NOT RAISE <class 'ValueError'>
=========================== short test summary info ============================
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_historical_training_grant_joins_executed_package_map[none]
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_historical_training_grant_joins_executed_package_map[files]
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_historical_training_grant_joins_executed_package_map[root]
FAILED tests/test_thirty_recovery_evaluation024_protocol.py::test_historical_training_grant_joins_executed_package_map[disk]
======================= 4 failed, 33 deselected in 0.08s =======================

```

### Actual final normal
SHA256 `8a10451af83c58bba6ca779a81cb6771d98f57a055d19f35c7116a0d1b9cbd38`

```text
============================= test session starts ==============================
platform darwin -- Python 3.10.20, pytest-9.0.3, pluggy-1.6.0
rootdir: /Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab
configfile: pytest.ini
plugins: typeguard-4.5.2
collected 113 items

tests/test_thirty_recovery_evaluation024_protocol.py ................... [ 16%]
..................                                                       [ 32%]
tests/test_thirty_recovery_evaluation024_operations.py ................. [ 47%]
...........................................................              [100%]

============================= 113 passed in 26.26s =============================

```

### Actual final optimized
SHA256 `e4d979f0301cc1fdbfba85b8942be09c6b59da4ce720a91509905c33f5b3d564`

```text
============================= test session starts ==============================
platform darwin -- Python 3.10.20, pytest-9.0.3, pluggy-1.6.0
rootdir: /Users/nikerane/.codex/worktrees/a370/unitree_rl_mjlab
configfile: pytest.ini
plugins: typeguard-4.5.2
collected 113 items

tests/test_thirty_recovery_evaluation024_protocol.py ................... [ 16%]
..................                                                       [ 32%]
tests/test_thirty_recovery_evaluation024_operations.py ................. [ 47%]
...........................................................              [100%]

=============================== warnings summary ===============================
../../../../miniconda3/envs/unitree_mjlab/lib/python3.10/site-packages/_pytest/config/__init__.py:1310
  /Users/nikerane/miniconda3/envs/unitree_mjlab/lib/python3.10/site-packages/_pytest/config/__init__.py:1310: PytestConfigWarning: assertions not in test modules or plugins will be ignored because assert statements are not executed by the underlying Python interpreter (are you using python -O?)
  
    self._warn_about_missing_assertion(mode)

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================= 113 passed, 1 warning in 27.17s ========================

```

Explicit amended writer release: reopened new mixed-E source/test files relinquished to root for revised canonical freeze and focused actual rereview. No authority issued.
