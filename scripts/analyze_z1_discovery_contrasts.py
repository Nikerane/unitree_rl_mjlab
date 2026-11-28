"""Analysis-only isolated comparisons on independently verified discovery cells.

The frozen analyzer remains responsible for raw artifact, checkpoint, safety and
reset validation. This layer permits complete pairs within an incomplete matrix.
Historical cross-cluster baselines are deliberately outside these primary groups.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re


def isolated_contrasts(cells, identities, shared_contracts):
    result = {}
    designs = (('age', 'O-long', 'A', (31, 32)),
               ('exploration', 'A', 'N', (30, 31, 32)),
               ('ramp', 'A', 'R', (30, 31, 32)))
    identity_fields = ('physical_hashes', 'noise_hashes', 'routes',
                       'physical_records', 'torch_rng', 'cuda_rng')
    for treatment, baseline, variant, seeds in designs:
        for seed in seeds:
            for updates in (100, 250, 500, 1000):
                members = [f'{arm}-seed{seed}/{updates}' for arm in (baseline, variant)]
                unavailable = [key for key in members if cells.get(key, {}).get('status') != 'verified']
                reason = 'member unavailable'
                matched = False
                if not unavailable:
                    left, right = members
                    reset = identities.get(left, {})
                    sources = [cells[key].get('source_identity_sha256') for key in members]
                    matched = (bool(reset) and all(key in reset for key in identity_fields)
                               and all(reset[key] for key in identity_fields if key != 'cuda_rng')
                               and reset == identities.get(right)
                               and bool(shared_contracts.get(left))
                               and shared_contracts.get(left) == shared_contracts.get(right)
                               and isinstance(sources[0], str)
                               and re.fullmatch('[0-9a-f]{64}', sources[0]) is not None
                               and sources[0] == sources[1])
                    reason = 'verified equal-update pair with matching reset, shared contract and source' if matched else 'reset, contract or source mismatch'
                result[f'{treatment}/seed{seed}/{updates}'] = {
                    'members': members, 'unavailable_members': unavailable,
                    'eligible': matched, 'reason': reason,
                    'training_replicates': 1,
                    'interpretation': treatment,
                }
    return result


def build_report(campaign, analyzer_path, analyzer_sha256, expected_hashes):
    if not isinstance(expected_hashes, dict) or any(
        not isinstance(key, str) or not key or Path(key).is_absolute()
        or '..' in Path(key).parts or not isinstance(value, str)
        or re.fullmatch('[0-9a-f]{64}', value) is None
        for key, value in expected_hashes.items()
    ):
        raise ValueError('preservation inventory requires relative-path SHA-256 entries')
    analyzer_path = Path(analyzer_path)
    actual = hashlib.sha256(analyzer_path.read_bytes()).hexdigest()
    if actual != analyzer_sha256:
        raise ValueError('preserved analyzer SHA-256 differs')
    spec = importlib.util.spec_from_file_location('preserved_discovery_analyzer', analyzer_path)
    analyzer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analyzer)
    original = analyzer.cohort_comparisons

    def comparisons(cells, identities, shared_contracts):
        return {**original(cells, identities, shared_contracts),
                'isolated_contrasts': isolated_contrasts(cells, identities, shared_contracts)}

    analyzer.cohort_comparisons = comparisons
    result = analyzer.campaign_report(campaign, expected_hashes=expected_hashes)
    result['reporting_layer'] = {
        'schema_version': 'z1_isolated_discovery_contrasts_v1',
        'analyzer_sha256': actual,
        'reporting_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'historical_baseline': 'separate cross-cluster secondary evidence; excluded from primary contrasts',
        'source_binding': 'each verified cell is bound to the supplied campaign qualification identity; primary pairs require identical identities',
        'replication': 'each eligible pair is one training-seed replicate; evaluation attempts are not independent training replicates',
    }
    result['semantics']['isolated_comparisons'] = (
        'Separately labeled complete equal-update pairs may be eligible within an incomplete matrix; '
        'the inherited complete-grid restriction still applies to full-matrix comparisons.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--analyzer', type=Path, required=True)
    parser.add_argument('--analyzer-sha256', required=True)
    parser.add_argument('--expected-hashes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.expected_hashes.read_text())
    report = build_report(args.campaign, args.analyzer, args.analyzer_sha256, inventory)
    with args.output.open('x') as stream:
        json.dump(report, stream, sort_keys=True, indent=2)
        stream.write('\n')


if __name__ == '__main__':
    main()
