"""New file-only lineage wrapper around unchanged, pinned measurement arithmetic."""
from pathlib import Path
import math
from .files import canonical, digest, need, read_json, reference, regular_path, sha_file
from . import release as a
from .capacity import ONSET_NPZ_BYTES
from .integration import verified_inputs, measurement_context
from .qualified import measurement_reader, verify_copies


def raw_inventory(root):
    root = Path(root)
    need(root.is_absolute() and root.is_dir() and not any(p.is_symlink() for p in (root,*root.parents)), 'absolute nonsymlink raw root required')
    result = {}; total = 0
    for path in sorted(root.rglob('*')):
        need(not path.is_symlink(), 'raw symlink forbidden')
        if path.is_dir():
            continue
        regular_path(path)
        ref = reference(path); result[str(path.relative_to(root))] = ref
        total += ref['size']
        need(total <= a.LIMITS['raw_bytes'], 'raw cap exceeded including all partial/log/control files')
        if path.name == 'onset-native-producers.npz':
            need(ref['size'] <= ONSET_NPZ_BYTES, 'bounded fixed-shape onset ZIP cap exceeded')
    return result,total


def validate_execution_timing(raw, intent):
    timing = raw.get('execution_timing')
    need(type(timing) is dict and set(timing) == {'started_epoch','finished_epoch'}, 'actual execution timing required')
    start,finish = timing['started_epoch'],timing['finished_epoch']
    need(all(type(value) in (int,float) and math.isfinite(value) for value in (start,finish)), 'finite execution timing required')
    need(intent['grant']['issued_epoch'] <= intent['issued_epoch'] <= start <= finish < intent['deadline_epoch']
         <= intent['grant']['expires_epoch'] and finish-start <= 7200, 'saved execution outside original valid authority/case clock')


def audit_case(intent, raw_root):
    """File evidence only; never generates a claim, runtime seal, or approval.

    The caller persists this result exclusively and records terminal accounting
    AFTER writing it. A successful canary must join this actual result and raw
    hashes to its exact consumed claim, rather than accepting worker return0.
    """
    need(str(raw_root) == intent.get('output'), 'exact actual output root required')
    producer,_ = verified_inputs(intent,historical=True)
    context = measurement_context(intent,producer)
    root = Path(raw_root)
    inventory,total = raw_inventory(root)
    raw = read_json(root/'worker-result.json')
    need(raw.get('status') == 'RAW_REVIEW_REQUIRED' and raw.get('attempts') == 32
         and raw.get('checkpoint_contract_validated_before_overlay') is True
         and raw.get('final_contract_restored') is True and raw.get('reset_frames_sampled') == 0
         and raw.get('scientific_qualification') is False and raw.get('policy_id') == intent['record']['policy_id']
         and raw.get('configuration_adaptation_counts') == {'training_factory_config':1}
         and raw.get('route_adaptation_counts') == {'balanced_route_expected_signs':1}, 'actual one-case raw result required')
    validate_execution_timing(raw,intent)
    payload_audit = read_json(root/'checkpoint-audit.json')
    need(payload_audit == dict(status='PASS_PAYLOAD_ONLY_NOT_AUTHORITY',iteration=intent['record']['checkpoint_label'],
                               common_step_counter=intent['record']['common_step_counter'],checkpoint_sha256=intent['record']['checkpoint_sha256']),
         'actual selected checkpoint payload audit differs')
    reader = measurement_reader()
    bank_path = Path(context['reset_bank']['path'])
    need(sha_file(bank_path) == a.BANK_SHA, 'bank bytes differ')
    measured = reader.audit_measurements(reader.dependencies(),context,root,read_json(bank_path))
    need(measured.get('denominators',{}).get('all_first_episodes') == 32, 'all32 measurement denominator required')
    verify_copies()
    return dict(schema='z1_thirty_evaluation_measurement_audit023',status='PASS_FILE_AUDIT_ONLY',index=intent['index'],
                attempts=32,release_sha256=digest(intent['release']),resolved_sha256=intent['resolved_ref']['sha256'],
                checkpoint_sha256=intent['record']['checkpoint_sha256'],claim_sha256=intent['claim_ref']['sha256'],
                raw_files=inventory,raw_bytes_before_audit=total,measurement=measured)
