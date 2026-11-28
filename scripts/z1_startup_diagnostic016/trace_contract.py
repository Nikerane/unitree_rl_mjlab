"""Fail-closed finite startup trace schema and canonical serializer."""
import json
import math

WORLDS=32
MAX_PHYSICS=800
MAX_POLICY=10
PHYSICS_DT=.00025
JOINTS=tuple('J'+str(i) for i in range(1,7))
STATE_CHANNELS=(('qpos',(32,6)),('qvel',(32,6)))
PHYSICS_CHANNELS=STATE_CHANNELS+tuple((name,(32,6)) for name in (
    'requested_target','sampled_target','sampled_qvel','kp','kd','pd_position',
    'pd_damping','requested_torque','clipped_torque','applied_torque','torque_limits',
    'saturation','qfrc_constraint','joint_impulse'))+(
    ('head_position',(32,3)),('head_orientation',(32,4)),('nail_pose',(32,7)),
    ('reference_phase',(32,)),('height_error',(32,)),('contact',(32,)),('contact_onset',(32,)))


def need(condition,message):
    if not condition: raise ValueError(message)


def check_array(value,shape):
    if shape:
        need(type(value) in (list,tuple) and len(value)==shape[0],'array shape differs')
        for item in value: check_array(item,shape[1:])
    else:
        need(type(value) in (float,int,bool),'numeric scalar required')
        need(abs(value)<=1e100,'numeric domain exceeds serializer contract')
        need(math.isfinite(value),'finite scalar required')
        need(len(str(value))<=25,'numeric token exceeds static serializer bound')


def check_channels(value,schema):
    need(type(value) is dict and set(value)=={k for k,_ in schema},'missing or extra channels')
    for k,shape in schema: check_array(value[k],shape)


def validate_trace(t):
    need(set(t)=={'schema','reset','physics','policy','causes','reason','censored','common'},'trace fields differ')
    need(t['schema']=='z1_startup013','schema differs')
    reset=t['reset']; need(set(reset)=={'sample','command','command_valid','state'},'reset fields differ'); need(type(reset['sample']) is int and reset['sample']==0 and reset['command'] is None and reset['command_valid'] is False,'reset command must be unapplied')
    check_channels(reset['state'],STATE_CHANNELS)
    rows=t['physics']; policies=t['policy']
    need(0<len(rows)<=800 and 0<len(policies)<=10,'sample cap or empty trace')
    for i,r in enumerate(rows,1):
        need(set(r)=={'sample','time_s','pd_count','policy_count','site_lag','channels'},'physics fields differ')
        need(all(type(r[k]) is int for k in ('sample','pd_count','policy_count','site_lag')),'integer clocks required')
        need((r['sample'],r['time_s'],r['pd_count'],r['policy_count'],r['site_lag'])==(i,i*PHYSICS_DT,(i-1)//8+1,(i-1)//80+1,-1),'physics clock differs')
        check_channels(r['channels'],PHYSICS_CHANNELS)
    need(len(policies)==(len(rows)-1)//80+1,'policy count differs')
    for i,p in enumerate(policies):
        need(set(p)=={'sample','actor_input','raw_action','clipped_action'} and type(p['sample']) is int and p['sample']==i*80,'policy clock differs')
        for k,shape in (('actor_input',(32,43)),('raw_action',(32,13)),('clipped_action',(32,13))): check_array(p[k],shape)
    need(t['reason'] in ('horizon','native','external'),'unknown ending')
    need(t['censored'] is (len(rows)<800),'censoring differs')
    if t['reason']=='horizon': need(len(rows)==800 and t['causes'] is None,'incomplete horizon')
    else:
        causes=t['causes']; need(type(causes) is dict and set(causes)=={'time_out','nail_driven'},'native causes missing')
        for flags in causes.values():
            need(type(flags) is list and len(flags)==32 and all(type(x) is bool for x in flags),'cause flags differ')
        if t['reason']=='native': need(any(any(v) for v in causes.values()),'no native cause')
    validate_common(t['common'])
    terminal_flags=t['common']['ending_state']['flags']
    if t['reason']=='horizon':
        need(not any(terminal_flags['reset']),'horizon has native terminal flags')
    else:
        for key in ('time_out','nail_driven'):
            need(terminal_flags[key]==t['causes'][key],'latched causes differ from terminal flags')
        if t['reason']=='external':
            need(not any(terminal_flags['reset']),'external end has native terminal flags')
    need(t['common']['ending_state']['sample']==len(rows),'common ending differs')
    for i,boundary in enumerate(t['common']['policy_boundaries']):
        for key in ('actor_input','raw_action','clipped_action'):
            need(boundary[key]==policies[i][key],'common consumed policy arrays differ')
        for key in ('qpos','qvel'):
            need(boundary[key]==rows[boundary['sample']-1]['channels'][key],'common boundary state differs')
    for key in ('qpos','qvel'):
        need(t['common']['ending_state'][key]==rows[-1]['channels'][key],'ending state differs')
    return t


COMMON_FIELDS=('reset_physical_hash','reset_noise_hash','bank_hash',
               'reset_controller_counters','policy_boundaries','ending_state',
               'starting_rng','final_rng')


def check_counters(value, sample):
    need(type(value) is dict and set(value)=={'physics','pd','policy'},'counter fields differ')
    expected={'physics':sample,'pd':(sample+7)//8,'policy':(sample+79)//80}
    need(all(type(value[k]) is int and value[k]==v for k,v in expected.items()),'counter values differ')


def check_flags(value):
    need(type(value) is dict and set(value)=={'reset','time_out','nail_driven'},'termination flags missing')
    for flags in value.values():
        need(type(flags) is list and len(flags)==32 and all(type(x) is bool for x in flags),'invalid termination flags')
    need(value['reset']==[a or b for a,b in zip(value['time_out'],value['nail_driven'])],
         'reset flags differ from native cause union')


def validate_common(value):
    need(type(value) is dict and set(value)==set(COMMON_FIELDS),'incomplete common provenance')
    for key in ('reset_physical_hash','reset_noise_hash','bank_hash','starting_rng','final_rng'):
        digest=value[key]
        need(type(digest) is str and len(digest)==64 and all(c in '0123456789abcdef' for c in digest),'invalid provenance digest')
    check_counters(value['reset_controller_counters'],0)
    boundaries=value['policy_boundaries']
    need(type(boundaries) is list and 1<=len(boundaries)<=10,'common policy boundaries missing')
    for i,row in enumerate(boundaries,1):
        need(type(row) is dict and set(row)=={'sample','actor_input','raw_action','clipped_action','qpos','qvel','counters','flags'},'common boundary fields differ')
        need(type(row['sample']) is int and row['sample']==i*80,'boundary sample differs')
        for k,shape in (('actor_input',(32,43)),('raw_action',(32,13)),('clipped_action',(32,13)),('qpos',(32,6)),('qvel',(32,6))): check_array(row[k],shape)
        check_counters(row['counters'],row['sample']); check_flags(row['flags'])
        if i<len(boundaries):
            need(not any(row['flags']['reset']),'native flags before global final boundary')
    ending=value['ending_state']
    need(type(ending) is dict and set(ending)=={'sample','qpos','qvel','counters','flags'},'common ending fields differ')
    need(type(ending['sample']) is int and ending['sample']==len(boundaries)*80,'ending boundary differs')
    for k in ('qpos','qvel'): check_array(ending[k],(32,6))
    check_counters(ending['counters'],ending['sample']); check_flags(ending['flags'])
    for key in ('qpos','qvel','flags'):
        need(ending[key]==boundaries[-1][key],'ending differs from last common boundary')


def validate_common_parity(a,b):
    validate_common(a); validate_common(b)
    need(a==b,'exact common parity failed')
    return True


def serialized_bytes(t):
    validate_trace(t)
    # Fixed schema limits every array, string, and scalar before serialization.
    return json.dumps(t,sort_keys=True,separators=(',',':'),allow_nan=False,ensure_ascii=True).encode('ascii')


def serialized_byte_bound(t):
    """Exact admitted byte bound for this immutable serialization snapshot."""
    return len(serialized_bytes(t))


def maximum_serialized_bytes():
    """Conservative JSON tree bound, independent of observed simulation values.

    Numeric leaves are at most25 bytes; each array adds brackets/commas. Fixed
    per-record allowances exceed all literal keys, counters and digest strings.
    No arbitrary text or additional channels are allowed by validate_trace.
    """
    def array_bound(shape):
        if not shape:
            return 25
        n=shape[0]
        return 2+n*array_bound(shape[1:])+max(0,n-1)
    def channels_bound(schema):
        return 2+sum(len(name)+4+array_bound(shape)+1 for name,shape in schema)
    state=channels_bound(STATE_CHANNELS)
    consumed=channels_bound((('actor_input',(32,43)),('raw_action',(32,13)),
                             ('clipped_action',(32,13))))
    flags=3*array_bound((32,))+256
    common=4096+10*(state+consumed+flags+1024)+state+flags+1024
    return (4096+state+800*(channels_bound(PHYSICS_CHANNELS)+512)
            +10*(consumed+256)+common)


def strict_velocity_summary(rows):
    first=[[None]*6 for _ in range(32)]; peak=[[0.]*6 for _ in range(32)]; counts=[[0]*6 for _ in range(32)]
    need(0<len(rows)<=800,'velocity sample cap')
    for i,row in enumerate(rows,1):
        q=row['qvel']; check_array(q,(32,6))
        for w in range(32):
            for j in range(6):
                v=abs(q[w][j]); peak[w][j]=max(peak[w][j],v)
                if v>3.1415:
                    counts[w][j]+=1
                    if first[w][j] is None: first[w][j]=i
    return dict(first_crossing=first,peak=peak,exceedance_count=counts)
