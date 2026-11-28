import numpy as np
import mujoco
from scripts.z1_u22_ik_replay import reference_derivatives, inverse_dynamics_feedforward


def test_derivatives_follow_recorded_clock_and_stop_at_endpoint():
    times=np.linspace(0,1,5);q=(3*times**2-2*times**3)[:,None]
    velocity,acceleration=reference_derivatives(times,q,.5)
    np.testing.assert_allclose(velocity,[1.5],atol=1e-12)
    np.testing.assert_allclose(acceleration,[0.],atol=1e-12)
    for t in (1.,1.1):
        v,a=reference_derivatives(times,q,t)
        np.testing.assert_array_equal(v,[0.]);np.testing.assert_array_equal(a,[0.])


def test_feedforward_includes_mass_armature_and_passive_damping():
    model=mujoco.MjModel.from_xml_string('''<mujoco><option gravity="0 0 0"/><worldbody><body>
    <joint type="slide" axis="1 0 0" damping=".2" armature=".3"/><geom size=".1" mass="2"/>
    </body></worldbody></mujoco>''')
    force=inverse_dynamics_feedforward(model,np.array([0.]),np.array([.5]),np.array([0]),np.array([3.]))
    np.testing.assert_allclose(force,[7.],atol=1e-10)


def test_feedforward_matches_free_dynamics_and_ignores_applied_external_force():
    model=mujoco.MjModel.from_xml_string('''<mujoco><worldbody><body>
      <joint type="hinge" axis="0 1 0" damping=".2" armature=".1"/>
      <geom pos="1 0 0" size=".1" mass="2"/></body></worldbody></mujoco>''')
    data=mujoco.MjData(model);data.qpos[:]=.2;data.qvel[:]=.4;mujoco.mj_forward(model,data)
    mass=np.zeros((1,1));mujoco.mj_fullM(model,mass,data.qM)
    expected=mass[:,0]*.3+data.qfrc_bias-data.qfrc_passive
    data.xfrc_applied[:]=1e6;data.qfrc_applied[:]=1e6
    result=inverse_dynamics_feedforward(model,np.array([.2]),np.array([.4]),np.array([0]),np.array([.3]),scratch=data)
    np.testing.assert_allclose(result,expected,rtol=1e-12,atol=1e-12)
