"""CPU-only nail force/load-unload diagnostic; no policy or training.

Recorded forces are exogenous inputs, not closed-loop counterfactual predictions.
Every output includes raw pre/post-step position and force decomposition.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / '.superpowers/sdd/2026-11-16-z1-results-analysis/analysis'
FROZEN_XML = EVIDENCE / 'physics/evidence/safe_impact_manipulation/hammer_z1_env/assets/nail_block_scene.xml'
EXPECTED_XML_SHA256 = '47b0986d74675673a8c7e03a7b6d7012790d7cb10c1622bf699179f0046c3e00'
RAW_CASES = {'R03-s2': 0, 'R18-s2': 11, 'R09-s0': 0, 'R19-s1': 0}


def load_cases():
    cases = {}
    for name, context in RAW_CASES.items():
        path = EVIDENCE / f'safety/raw/{name}/physics-model_199.npz'
        with np.load(path, allow_pickle=False) as arrays:
            prefix = f'context_{context:02d}.'
            force = np.maximum(np.sum(arrays[prefix+'force_world'] * arrays[prefix+'axis'], axis=-1), 0)
            force = force * arrays[prefix+'contact']
        cases[name] = dict(force=force, dt=.00025, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    for force_n in (20., 60., 100.):
        # A 50 ms force pulse plus an uncensored 150 ms unload period.
        cases[f'pulse_{force_n:g}N'] = dict(force=np.r_[np.full(200, force_n), np.zeros(600)], dt=.00025)
        # Gradual approach, sustained 100 ms load, then 150 ms unload.
        cases[f'ramp_hold_{force_n:g}N'] = dict(force=np.r_[np.linspace(0, force_n, 200), np.full(400, force_n), np.zeros(600)], dt=.00025)
    return cases


def build_model(*, solref=None, solimp=None, dt=.00025, iterations=10):
    assert hashlib.sha256(FROZEN_XML.read_bytes()).hexdigest() == EXPECTED_XML_SHA256
    spec = mujoco.MjSpec.from_file(str(FROZEN_XML))
    joint = spec.joint('nail_slide')
    if solref is not None:
        joint.solref_limit = solref
    if solimp is not None:
        joint.solimp_limit = solimp
    model = spec.compile()
    model.opt.timestep = dt
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    model.opt.iterations = iterations
    model.opt.tolerance = 1e-8
    return model


def simulate(model, case):
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    n = int(round(len(case['force']) * case['dt'] / dt))
    fields = ('time_s', 'force_n', 'q_before_m', 'q_after_m', 'v_before_m_s',
              'v_after_m_s', 'accel_m_s2', 'limit_force_n', 'friction_force_n',
              'passive_force_n', 'constraint_force_n', 'force_balance_error_n',
              'limit_residual_m', 'solver_iterations')
    trace = np.zeros((n, len(fields)))
    for i in range(n):
        input_index = min(int((i * dt + 1e-12) / case['dt']), len(case['force']) - 1)
        force = float(case['force'][input_index])
        q, v = float(data.qpos[0]), float(data.qvel[0])
        data.qfrc_applied[0] = force
        mujoco.mj_step(model, data)
        jacobian = data.efc_J.reshape(data.nefc, model.nv)
        row_forces = jacobian[:, 0] * data.efc_force
        limit = data.efc_type == mujoco.mjtConstraint.mjCNSTR_LIMIT_JOINT
        friction = data.efc_type == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF
        residual = min(data.efc_pos[limit], default=0.)
        balance = (model.body_mass[2] * data.qacc[0] + data.qfrc_bias[0]
                   - data.qfrc_passive[0] - data.qfrc_constraint[0] - force)
        trace[i] = (i*dt, force, q, data.qpos[0], v, data.qvel[0], data.qacc[0],
                    row_forces[limit].sum(), row_forces[friction].sum(),
                    data.qfrc_passive[0], data.qfrc_constraint[0], balance,
                    residual, np.max(data.solver_niter))
    q = trace[:, 3]
    dx = trace[:, 3] - trace[:, 2]
    summary = dict(peak_q_m=float(q.max()), min_q_m=float(q.min()), final_q_m=float(q[-1]),
                   peak_speed_m_s=float(np.abs(trace[:, 5]).max()),
                   peak_limit_force_n=float(np.abs(trace[:, 7]).max()),
                   peak_friction_force_n=float(np.abs(trace[:, 8]).max()),
                   max_force_balance_error_n=float(np.abs(trace[:, 11]).max()),
                   applied_impulse_ns=float(trace[:, 1].sum() * dt),
                   applied_work_j=float((trace[:, 1] * dx).sum()),
                   friction_work_j=float((trace[:, 8] * dx).sum()),
                   limit_work_j=float((trace[:, 7] * dx).sum()),
                   max_solver_iterations=int(trace[:, 13].max()),
                   travel_gate=bool(q.min() >= -.0005 and q.max() <= .0325),
                   finite=bool(np.isfinite(trace).all()),
                   warning_counts=data.warning.number.tolist())
    return fields, trace, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('baseline', 'sweep'), default='baseline')
    parser.add_argument('--check-travel', action='store_true')
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    variants = {'legacy': dict()}
    if args.mode == 'sweep':
        for tau in (.002, .001, .0005):
            for impedance in (.95, .99, .999):
                variants[f'tau{tau:g}_d{impedance:g}'] = dict(solref=[tau, 1.], solimp=[impedance, impedance, .001, .5, 2.])
        variants['legacy_dt_half'] = dict(dt=.000125)
        variants['legacy_iterations100'] = dict(iterations=100)
    cases = load_cases()
    result = dict(schema='isolated_nail_stop_diagnostic_v1', mujoco_version=mujoco.__version__,
                  xml_sha256=EXPECTED_XML_SHA256,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope='isolated prescribed force response, not closed-loop replay or physical calibration',
                  travel_gate_m=[-.0005, .0325], variants={},
                  cases={name: {k: v for k, v in case.items() if k != 'force'} for name, case in cases.items()})
    for name, kwargs in variants.items():
        model = build_model(**kwargs)
        output = args.output / name
        output.mkdir()
        values = dict(solref=model.jnt_solref[0].tolist(), solimp=model.jnt_solimp[0].tolist(),
                      timestep_s=model.opt.timestep, iterations=model.opt.iterations,
                      mass_kg=float(model.body_mass[2]), friction_n=float(model.dof_frictionloss[0]),
                      damping_ns_m=float(model.dof_damping[0]), cases={})
        for case_name, case in cases.items():
            fields, trace, summary = simulate(model, case)
            with (output / f'{case_name}.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerows(trace)
            values['cases'][case_name] = summary
        result['variants'][name] = values
        print(name, 'max_q_mm', max(x['peak_q_m'] for x in values['cases'].values())*1000,
              'passes', sum(x['travel_gate'] for x in values['cases'].values()), '/', len(cases))
    (args.output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    if args.check_travel and not all(case['travel_gate'] for variant in result['variants'].values() for case in variant['cases'].values()):
        raise SystemExit('FAIL: raw nail travel exceeds predeclared [-0.5,32.5] mm engineering bound')


if __name__ == '__main__':
    main()
