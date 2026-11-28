"""Current-index-only science batch preflight, using unchanged565."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import types

CPU='/cephhome/eunikhilr/campaigns/z1-horizon-evaluation-20261027-staged-integration002'
SELECTED=[1,2,4,5,7,8,10,11,13,14,16,17]
SUPERVISOR_SHA='565bb43027d8c9a98505603985d7a95b8f54c093c51e6cbcb2ba947f1507c4fd'
def check(index):
    if type(index)is not int or index not in SELECTED:raise ValueError('exact science index required')
    path=Path(CPU)/'package-staged-integration002/supervisor/cpu_supervisor.py'
    if path.is_symlink():raise ValueError('supervisor symlink')
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=SUPERVISOR_SHA:raise ValueError('supervisor source drift')
    c=types.ModuleType('science_consumer005');c.__file__=str(path);exec(compile(data,str(path),'exec'),c.__dict__)
    manifest=c.load_release(Path(CPU)/'admission-staged-integration002/science/release.json')
    authority=c.bound(manifest['authority'])
    if authority.get('execution_phase')!='science160' or authority.get('selected_indices')!=SELECTED:raise ValueError('all12 science authority required')
    c.require_selected(manifest,index)
    slot=manifest['slots'][index];intent=slot['intent'];c.verify_qualification(intent,slot['qualification_seal'])
    claim=Path(intent['claim_path'])
    for path in (Path(intent['output_root']),Path(slot['private_root']),claim,claim.with_name(claim.stem+'.supervisor.json')):
        for parent in path.parents:
            if parent.is_symlink() or not parent.is_dir():raise ValueError('real prepared parent required')
        if os.path.lexists(path):raise ValueError('current science leaf already consumed')
    return {'status':'CURRENT_SCIENCE_PREFLIGHT','index':index,'leaves_created':False}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--index',type=int,required=True);a=p.parse_args();print(json.dumps(check(a.index)))
