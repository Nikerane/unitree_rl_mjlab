"""Immutable scientific identities, taken from the pinned original manifest."""
from .files import need

OLD_ROOT = '/cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-v2'
ROOT = '/cephhome/eunikhilr/campaigns/z1-training-thirty-20261031-recovery-v1'
EVALUATION_ROOT = '/cephhome/eunikhilr/campaigns/z1-thirty-evaluation-20261031-recovery-v1'
OLD_SHA = '77a3e31704964e681c775d2e5c37c9ea4c15ca8d3291f639ce8cf56a478be9b1'
RETAINED = (0,12,16,20)
REPLACEMENTS = (1,4,8,13,17,21)
B_REFERENCES = {24:0,25:1,26:4,27:5,28:8,29:9}
LABELS = (0,24,49,99,249,499)


def category(index):
    need(type(index) is int and 0 <= index < 30, 'invalid closed cell index')
    return ('retained_completed' if index in RETAINED else
            'replacement_requires_approval' if index in REPLACEMENTS else 'genuinely_unstarted')

# Exact original common-initial contract; excludes full actor std treatment and
# extended critic event inputs, preserving the matched common43 subspace.
COMMON_INITIAL_HASHES = ('actor_shared_non_std','shared_critic43','actor_normalizer',
    'critic_normalizer','collection_torch_rng','collection_python_rng',
    'collection_numpy_rng','collection_cuda_rng')
