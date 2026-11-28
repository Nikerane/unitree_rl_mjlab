import json
import math
import subprocess
import sys

import pytest


def test_apex_drop_cli_records_five_fresh_complete_physics_windows(tmp_path):
    output = tmp_path / 'drop.json'
    result = subprocess.run([
        sys.executable, '-B', '-m', 'scripts.z1_u22_apex_drop',
        '--device', 'cpu', '--output', str(output),
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    record = json.loads(output.read_text())
    protocol = record['protocol']
    assert protocol['device'] == 'cpu'
    assert protocol['backend'] == 'mujoco-warp'
    assert protocol['physics_dt_s'] == .002
    assert protocol['window_substeps'] == 25
    assert protocol['finalize_on_depth'] is False
    assert protocol['clearance_m'] == pytest.approx(.21838633501763205, abs=1e-12)
    assert protocol['source_sha256']['src/tasks/hammer/calibration/controlled_drop_env.py']
    assert protocol['asset_sha256']['nail_block_scene.xml']
    assert protocol['versions']['mujoco-warp'] == '3.8.1'
    trials = record['trials']
    assert [trial['trial_index'] for trial in trials] == [1, 2, 3, 4, 5]
    for trial in trials:
        geometry = trial['geometry']
        for key in ('raw_clearance_m', 'compiled_clearance_m', 'live_clearance_m'):
            assert geometry[key] == pytest.approx(.21838633501763205, abs=1e-7)
        assert geometry['mass_kg'] == pytest.approx(.2)
        assert geometry['radius_m'] == pytest.approx(.012)
        assert geometry['height_m'] == pytest.approx(.0175)
        assert trial['release']['qvel'] == [0., 0.]
        assert trial['release']['contact'] is False
        trace = trial['substeps']
        onset = trial['onset_step']
        assert [step['step'] for step in trace] == list(range(1, onset + 25))
        assert not any(step['contact'] or step['finalized'] for step in trace[:onset - 1])
        assert trace[onset - 1]['contact']
        assert all(not step['finalized'] for step in trace[:-1])
        assert trace[-1]['finalized'] and trial['reason'] == 'window'
        impulse = .002 * math.fsum(max(-step['force_xyz_n'][2], 0.) for step in trace if step['contact'])
        assert trial['J50_ns'] == pytest.approx(impulse, rel=1e-6)
        assert trial['peak_raw_depth_m'] == max(0., *(step['raw_depth_m'] for step in trace))
    assert record['mean_J50_ns'] == pytest.approx(math.fsum(t['J50_ns'] for t in trials) / 5)
