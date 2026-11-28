"""Disjoint completion-only budget arithmetic; callers obtain fresh actual quota."""
from .files import need
from .release import LIMITS

# Fixed producer arrays: 3x6 float64 + int64 + bool, then counts/times.
# This is the array payload, NOT a bound for the complete ZIP file or all raw data.
ONSET_PAYLOAD_BYTES = 32*881*(3*6*8+8+1)+7304
ONSET_NPZ_BYTES = 5*1024**2  # Includes ZIP/NPY headers and deflate overhead.


def admit_whole_scope(*, actual_free, evaluation_used, outstanding_other_reserve, training_terminal):
    need(training_terminal is True, 'HOLD: all nine producers must be terminal and sealed')
    need(all(type(n) is int and n >= 0 for n in (actual_free,evaluation_used,outstanding_other_reserve)), 'invalid quota quantities')
    need(evaluation_used <= LIMITS['total_bytes'], 'evaluation total byte cap exceeded')
    required = LIMITS['quota_floor'] + LIMITS['total_bytes'] - evaluation_used + outstanding_other_reserve
    need(actual_free >= required, 'HOLD: insufficient actual quota for remaining whole sixty-case scope')
    return required
