"""Disjoint recovery E commitments, including unused training until genuine closure."""
from .files import need
from .release import LIMITS

ONSET_PAYLOAD_BYTES=32*881*(3*6*8+8+1)+7304
ONSET_NPZ_BYTES=5*1024**2
SPARE=2*1024**3
TRAINING_BYTES=7936*1024**2
EXTERNAL_CAP=1536*1024**2


def required_free(*,evaluation_used,external_used,training_used=0,training_terminal=False,outstanding_other_reserve=0):
    need(type(training_terminal)is bool,'explicit training closure predicate required')
    need(all(type(v)is int and v>=0 for v in(evaluation_used,external_used,training_used,outstanding_other_reserve)),'invalid quota quantities')
    need(evaluation_used<=LIMITS['total_bytes']and training_used<=TRAINING_BYTES,'new namespace total cap exceeded')
    training=0 if training_terminal else TRAINING_BYTES-training_used
    return LIMITS['quota_floor']+SPARE+LIMITS['total_bytes']-evaluation_used+training+max(0,EXTERNAL_CAP-external_used)+outstanding_other_reserve


def admit_whole_scope(*,actual_free,evaluation_used,outstanding_other_reserve,training_terminal,external_used=0,training_used=0):
    need(training_terminal is True,'HOLD: authenticated full30/nine new terminal allocations required')
    need(type(actual_free)is int and actual_free>=0,'actual Ceph quota free required')
    required=required_free(evaluation_used=evaluation_used,external_used=external_used,training_used=training_used,
        training_terminal=training_terminal,outstanding_other_reserve=outstanding_other_reserve)
    need(actual_free>=required,'HOLD: quota cannot cover full E scope/floor/spare/external commitments')
    return required
