import copy
import importlib.abc
import sys
import tempfile
import unittest
from pathlib import Path

class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','mujoco','mjlab','src'}:
            raise RuntimeError('forbidden runtime import: '+fullname)
_guard=Guard()
sys.meta_path.insert(0,_guard)
try:
    from scripts.z1_startup_diagnostic010.trace_contract import *
    from scripts.z1_startup_diagnostic010.observer import Recorder, attach_native_seams
finally:
    sys.meta_path.remove(_guard)

def array(shape, value=0.):
    return [array(shape[1:],value) for _ in range(shape[0])] if shape else value

def state():
    return {k:array(shape) for k,shape in STATE_CHANNELS}

def channels():
    return {k:array(shape) for k,shape in PHYSICS_CHANNELS}

def common(samples=800):
    flags={k:[False]*32 for k in ('reset','time_out','nail_driven')}
    def counters(n): return dict(physics=n,pd=(n+7)//8,policy=(n+79)//80)
    c={k:'a'*64 for k in ('reset_physical_hash','reset_noise_hash','bank_hash','starting_rng','final_rng')}
    c['reset_controller_counters']=counters(0)
    c['policy_boundaries']=[dict(sample=n,actor_input=array((32,43)),raw_action=array((32,13)),clipped_action=array((32,13)),qpos=array((32,6)),qvel=array((32,6)),counters=counters(n),flags=copy.deepcopy(flags)) for n in range(80,samples+1,80)]
    c['ending_state']=dict(sample=samples,qpos=array((32,6)),qvel=array((32,6)),counters=counters(samples),flags=flags)
    return c

def complete():
    r=Recorder(); r.reset(state())
    for i in range(800):
        if i%80==0: r.policy(array((32,43)),array((32,13)),array((32,13)))
        r.physics(channels())
    return r.finish('horizon',common())

class Contract(unittest.TestCase):
    def setUp(self):
        self.guard=Guard(); sys.meta_path.insert(0,self.guard)
    def tearDown(self):
        sys.meta_path.remove(self.guard)
    def test_full_clocks(self):
        t=complete(); validate_trace(t)
        self.assertEqual(len(t['physics']),800)
        self.assertEqual(t['reset']['sample'],0)
        self.assertIsNone(t['reset']['command'])
        for i,r in enumerate(t['physics'],1):
            self.assertEqual((r['sample'],r['time_s'],r['pd_count'],r['policy_count']),
                             (i,i*.00025,(i-1)//8+1,(i-1)//80+1))
        self.assertEqual(t['policy'][0]['sample'],0)
        self.assertEqual(t['physics'][0]['sample'],1)
    def test_missing_invalid_and_truncated(self):
        r=Recorder(); r.reset(state()); r.policy(array((32,43)),array((32,13)),array((32,13)))
        bad=channels(); del bad['applied_torque']
        with self.assertRaises(ValueError): r.physics(bad)
        bad=channels(); bad['qvel'][0][0]=float('nan')
        with self.assertRaises(ValueError): r.physics(bad)
        for _ in range(80): r.physics(channels())
        with self.assertRaises(ValueError): r.finish('horizon',common(80))
        r.pre_reset({'time_out':[True]*32,'nail_driven':[False]*32})
        c=common(80)
        for f in (c['policy_boundaries'][-1]['flags'],c['ending_state']['flags']):
            f['reset']=[True]*32; f['time_out']=[True]*32
        t=r.finish('native',c); self.assertTrue(t['censored']); self.assertEqual(len(t['physics']),80)
    def test_parity_and_strict_crossing(self):
        c=common(); validate_common_parity(c,copy.deepcopy(c))
        with self.assertRaises(ValueError): validate_common_parity({'x':1},{'x':1})
        for key in COMMON_FIELDS:
            bad=copy.deepcopy(c); del bad[key]
            with self.assertRaises(ValueError): validate_common_parity(c,bad)
        bad=copy.deepcopy(c); bad['policy_boundaries'][0]['qvel'][0][0]=1.
        with self.assertRaises(ValueError): validate_common_parity(c,bad)
        rows=[{'qvel':array((32,6),3.1415)},{'qvel':array((32,6),-3.14150001)}]
        s=strict_velocity_summary(rows)
        self.assertEqual(s['first_crossing'][0],[2]*6)
    def test_clock_mutations_and_extra_calls(self):
        t=complete()
        for key,value in (('sample',True),('pd_count',2),('policy_count',2),('site_lag',0)):
            bad=copy.deepcopy(t); bad['physics'][0][key]=value
            with self.assertRaises(ValueError): validate_trace(bad)
        r=Recorder(); r.reset(state()); r.policy(array((32,43)),array((32,13)),array((32,13)))
        with self.assertRaises(ValueError): r.policy(array((32,43)),array((32,13)),array((32,13)))
        for _ in range(80): r.physics(channels())
        with self.assertRaises(ValueError): r.physics(channels())

    def test_native_cause_and_common_joins(self):
        t=complete()
        # Nonuniform states and commands distinguish worlds/joints and clocks.
        for i,row in enumerate(t['physics'],1):
            for w in range(32):
                for j in range(6):
                    row['channels']['qpos'][w][j]=i+w*.01+j*.001
                    row['channels']['qvel'][w][j]=-i-w*.01-j*.001
        for i,b in enumerate(t['common']['policy_boundaries']):
            for key in ('qpos','qvel'):
                b[key]=copy.deepcopy(t['physics'][b['sample']-1]['channels'][key])
            for key in ('actor_input','raw_action','clipped_action'):
                b[key][i][0]=i+.125
                t['policy'][i][key]=copy.deepcopy(b[key])
        ending=t['common']['ending_state']; last=t['common']['policy_boundaries'][-1]
        for key in ('qpos','qvel'): ending[key]=copy.deepcopy(last[key])
        validate_trace(t)
        flags={'time_out':[w in (1,7) for w in range(32)],
               'nail_driven':[w in (7,20) for w in range(32)]}
        union=[a or b for a,b in zip(flags['time_out'],flags['nail_driven'])]
        t.update(reason='native',causes=copy.deepcopy(flags))
        last['flags']=dict(reset=union,**copy.deepcopy(flags))
        ending['flags']=copy.deepcopy(last['flags'])
        validate_trace(t); self.assertFalse(t['censored'])
        for mutation in ('cause','union','earlier','ending_flags','ending_qpos','ending_qvel','horizon'):
            bad=copy.deepcopy(t)
            if mutation=='cause': bad['causes']['time_out'][2]=True
            elif mutation=='union':
                bad['common']['policy_boundaries'][-1]['flags']['reset'][2]=True
                bad['common']['ending_state']['flags']['reset'][2]=True
            elif mutation=='earlier':
                f=bad['common']['policy_boundaries'][0]['flags']; f['time_out'][2]=f['reset'][2]=True
            elif mutation=='ending_flags': bad['common']['ending_state']['flags']['time_out'][2]=True; bad['common']['ending_state']['flags']['reset'][2]=True
            elif mutation.startswith('ending_q'): bad['common']['ending_state'][mutation[7:]][3][2]+=1.
            elif mutation=='horizon': bad.update(reason='horizon',causes=None)
            with self.subTest(mutation=mutation):
                with self.assertRaises(ValueError): validate_trace(bad)
            if mutation in ('union','earlier','ending_flags','ending_qpos','ending_qvel'):
                with self.subTest(standalone=mutation):
                    with self.assertRaises(ValueError): validate_common(bad['common'])

    def test_throwing_pre_reset_callback_restores_and_aborts(self):
        class O: pass
        e=O(); e.num_envs=32; e._sampled_pd500=O(); e.metrics_manager=O()
        events=[]
        e._sampled_pd500.original_step=lambda: None
        e.metrics_manager.compute_substep=lambda: None
        e._reset_idx=lambda ids: events.append('clear')
        originals=(e._sampled_pd500.original_step,e.metrics_manager.compute_substep,e._reset_idx)
        def fail(env,ids):
            events.append('latch_failure'); raise RuntimeError('abort case')
        with self.assertRaisesRegex(RuntimeError,'abort case'):
            with attach_native_seams(e,lambda env: None,lambda env: None,fail): e._reset_idx([7])
        self.assertEqual(events,['latch_failure'])
        self.assertEqual((e._sampled_pd500.original_step,e.metrics_manager.compute_substep,e._reset_idx),originals)

    def test_serialization_exclusive_cap(self):
        r=Recorder(); r.trace=complete()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'trace.json'
            with self.assertRaises(ValueError): r.write(p,1)
            self.assertFalse(p.exists())
            n=serialized_byte_bound(r.trace); r.write(p,n)
            self.assertEqual(p.stat().st_size,n)
            q=Path(d)/'second.json'; r.write(q,n)
            self.assertEqual(p.read_bytes(),q.read_bytes())
            bad=copy.deepcopy(r.trace); bad['reset']['extra']='x'
            with self.assertRaises(ValueError): serialized_byte_bound(bad)
            with self.assertRaises(FileExistsError): r.write(p,n)
    def test_adapter_order_restore_and_no_observation_getter(self):
        class O: pass
        e=O(); e.num_envs=32; e._sampled_pd500=O(); e.metrics_manager=O()
        events=[]
        e._sampled_pd500.original_step=lambda: events.append('integrate')
        e.metrics_manager.compute_substep=lambda: events.append('native_metrics')
        e._reset_idx=lambda ids: events.append('clear')
        e.get_observations=lambda: self.fail('observation getter called')
        original=e._reset_idx
        with self.assertRaises(RuntimeError):
            with attach_native_seams(e,lambda env: events.append('pd'),
                  lambda env: events.append('physics'),lambda env,ids: events.append('cause')):
                e._sampled_pd500.original_step(); e.metrics_manager.compute_substep(); e._reset_idx([0])
                raise RuntimeError('test cleanup')
        self.assertIs(e._reset_idx,original)
        self.assertEqual(events,['pd','integrate','native_metrics','physics','cause','clear'])

if __name__=='__main__': unittest.main()
