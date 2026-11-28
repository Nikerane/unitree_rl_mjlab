from scripts.analyze_z1_discovery_contrasts import isolated_contrasts
import pytest
from copy import deepcopy
import hashlib


def test_age_pair_can_be_eligible_without_complete_matrix():
    keys = ['O-long-seed31/100', 'A-seed31/100']
    cells = {key: {'status': 'verified', 'source_identity_sha256': 'a' * 64} for key in keys}
    identity = dict(physical_hashes=['p'], noise_hashes=['n'], routes=[-1],
                    physical_records=[{'route_sign': -1}], torch_rng='r', cuda_rng='c')
    result = isolated_contrasts(cells, {key: identity for key in keys},
                               {key: {'physics': 'unchanged'} for key in keys})
    pair = result['age/seed31/100']
    assert pair['eligible'] is True
    assert pair['members'] == keys
    assert result['age/seed32/100']['eligible'] is False
    assert result['exploration/seed30/100']['unavailable_members'] == ['A-seed30/100', 'N-seed30/100']


def test_reporting_rejects_changed_analyzer_before_executing_it(tmp_path):
    from scripts.analyze_z1_discovery_contrasts import build_report
    analyzer = tmp_path / 'analyzer.py'
    analyzer.write_text("raise RuntimeError('must never execute changed analyzer')")
    with pytest.raises(ValueError, match='analyzer SHA-256'):
        build_report(tmp_path, analyzer, '0' * 64, {})


@pytest.mark.parametrize('inventory', [None, [], {'raw.json': 'not-a-hash'}])
def test_invalid_preservation_inventory_cannot_disable_hash_checks(tmp_path, inventory):
    from scripts.analyze_z1_discovery_contrasts import build_report
    analyzer = tmp_path / 'analyzer.py'
    analyzer.write_text("raise RuntimeError('inventory must be rejected before import')")
    digest = hashlib.sha256(analyzer.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='preservation inventory'):
        build_report(tmp_path, analyzer, digest, inventory)


@pytest.mark.parametrize('drift', ['physical', 'noise', 'route', 'rng', 'contract', 'source'])
def test_verified_pair_is_ineligible_when_pairing_or_source_drifts(drift):
    keys = ['A-seed30/250', 'N-seed30/250']
    cells = {key: {'status': 'verified', 'source_identity_sha256': 'a' * 64} for key in keys}
    identity = dict(physical_hashes=['p'], noise_hashes=['n'], routes=[-1],
                    physical_records=[{'route_sign': -1}], torch_rng='r', cuda_rng='c')
    identities = {key: deepcopy(identity) for key in keys}
    contracts = {key: {'physics': 'unchanged'} for key in keys}
    if drift == 'source':
        cells[keys[1]]['source_identity_sha256'] = 'b' * 64
    elif drift == 'contract':
        contracts[keys[1]] = {'physics': 'changed'}
    else:
        field = {'physical': 'physical_hashes', 'noise': 'noise_hashes',
                 'route': 'routes', 'rng': 'cuda_rng'}[drift]
        identities[keys[1]][field] = 'changed'
    pair = isolated_contrasts(cells, identities, contracts)['exploration/seed30/250']
    assert pair['eligible'] is False
    assert pair['reason'] == 'reset, contract or source mismatch'
