import json
import subprocess
import sys

import numpy as np
import mujoco
import pytest
from scripts.z1_u22_ik_replay import recorded_targets, solve_joint_tape


def test_recorded_clock_interpolates_and_holds_without_time_scaling():
    points=np.array([[0.,0.,0.],[1.,2.,3.],[2.,4.,6.]])
    np.testing.assert_allclose(recorded_targets(points,[0.,.005,.01,.02,.04]),
                               [[0,0,0],[.5,1,1.5],[1,2,3],[2,4,6],[2,4,6]])


def test_ik_realizes_positions_and_rejects_unreachable_commands():
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint name="x" type="slide" axis="1 0 0"/><joint name="y" type="slide" axis="0 1 0"/>
      <joint name="z" type="slide" axis="0 0 1"/><geom size=".01" mass="1"/><site name="tip"/>
      </body></worldbody></mujoco>''')
    q,errors=solve_joint_tape(model,np.zeros(3),np.arange(3),np.arange(3),0,
                            np.array([[0,0,0],[.1,.2,.3]]),np.tile([-.5,.5],(3,1)))
    np.testing.assert_allclose(q[-1],[.1,.2,.3],atol=1e-5)
    assert errors.max()<1e-5
    with pytest.raises(ValueError,match='IK'):
        solve_joint_tape(model,np.zeros(3),np.arange(3),np.arange(3),0,
                         np.array([[2.,0,0]]),np.tile([-.5,.5],(3,1)))


@pytest.mark.parametrize(('extra_args', 'physics_dt_s'), [([], .00025), (['--physics-dt-s', '.002'], .002)])
def test_trajectory_cli_runs_with_historical_and_two_millisecond_physics(tmp_path, extra_args, physics_dt_s):
    output = tmp_path / 'replay'
    result = subprocess.run([
        sys.executable, '-B', '-m', 'scripts.z1_u22_ik_replay', '--worlds', '1',
        '--controller', 'trajectory', '--output', str(output), *extra_args,
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    result = json.loads((output / 'summary.json').read_text())
    protocol = result['protocol']
    assert protocol['physics_dt_s'] == physics_dt_s
    assert protocol['controller']['pd_dt_s'] == .002
    assert protocol['control_dt_s'] == .020
    assert protocol['physics_decimation'] == (10 if physics_dt_s == .002 else 80)
    assert protocol['J50_window_substeps'] == (25 if physics_dt_s == .002 else 200)
    assert protocol['duration_s'] == .41
    assert protocol['position_action_mapping']['version'] == 'z1_mechanical_midpoint_v1'
    assert protocol['controller']['kp'] == [256., 384., 384., 256., 192., 128.]
    assert protocol['controller']['kd'] == pytest.approx([6.4] * 6)
    episode, = result['episodes']
    assert episode['J50_complete'] and episode['J50_ns'] > 0.
    assert episode['contact_time_s'] is not None
    assert .2 <= episode['end_time_s'] - episode['contact_time_s'] <= .2 + .02 + 1e-6
    assert np.all(np.asarray(episode['actuator_torque_peak_nm']) <= [30., 60., 30., 30., 30., 30.])
