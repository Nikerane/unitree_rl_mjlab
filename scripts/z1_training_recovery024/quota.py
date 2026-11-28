"""One complete, disjoint reservation across recovery, future evaluation and peers."""
import os
from pathlib import Path
from .files import need
from .science import ROOT,EVALUATION_ROOT

MIB=1024**2
TRAINING=7936*MIB
EVALUATION=3096*MIB
FLOOR=1024**3
SPARE=2*1024**3
EXTERNAL_CAP=1536*MIB
EXTERNAL_ROOT='/cephhome/eunikhilr/campaigns/supermimic_night_20261031T0033Z'


def required_free(*,training_used,evaluation_used,external_used):
    need(all(type(v)is int and v>=0 for v in (training_used,evaluation_used,external_used)),'quota quantities differ')
    need(training_used<=TRAINING and evaluation_used<=EVALUATION,'new namespace total cap exceeded')
    return FLOOR+SPARE+TRAINING-training_used+EVALUATION-evaluation_used+max(0,EXTERNAL_CAP-external_used)


def admit(*,actual_free,training_used,evaluation_used,external_used):
    need(type(actual_free)is int and actual_free>=0,'actual quota free required')
    required=required_free(training_used=training_used,evaluation_used=evaluation_used,external_used=external_used)
    need(actual_free>=required,'HOLD: full fresh training/evaluation/external reservations plus floor and spare do not fit')
    return required


def ceph_free(getxattr=None):
    getter=os.getxattr if getxattr is None else getxattr
    maximum=int(getter('/cephhome/eunikhilr','ceph.quota.max_bytes'))
    used=int(getter('/cephhome/eunikhilr','ceph.dir.rbytes'))
    need(maximum==100*1024**3 and 0<=used<=maximum,'exact user Ceph quota required')
    return maximum-used


def external_usage(getxattr=None):
    # The other campaign has a legitimate pydeps symlink. Ceph's own recursive
    # byte counter charges it correctly; our strict owned-tree scanner must not
    # traverse or reject another campaign's layout.
    getter=os.getxattr if getxattr is None else getxattr
    path=Path(EXTERNAL_ROOT)
    need(not any(p.is_symlink()for p in(path,*path.parents)),'external root/ancestor symlink forbidden')
    try:used=int(getter(EXTERNAL_ROOT,'ceph.dir.rbytes'))
    except FileNotFoundError:return 0  # Remaining full cap is conservative after owner cleanup.
    need(used>=0,'external recursive bytes invalid')
    return used


def check_active(release,*,scan,index=None,output=None,private=None,pending_bytes=0):
    """Own trees only; sampled at one second and once after child finalization."""
    if index is not None:
        cell=release['cells'][index];output,private=cell['output'],cell['private']
        raw_cap,private_cap=release['limits']['output_bytes'],release['limits']['private_bytes']
    else:raw_cap,private_cap=16*MIB,128*MIB
    need(scan(output)+pending_bytes<=raw_cap and scan(private)<=private_cap,'own output/private cap exceeded')


def check(release,*,scan,quota_free=ceph_free,other_usage=external_usage,active=None,pending=None):
    """Disjoint sampled bytes first, then fresh global quota. No failed-root credit."""
    need(release['root']==ROOT and release['evaluation_root']==EVALUATION_ROOT,'new quota namespaces differ')
    root=Path(ROOT);limits=release['limits'];classified=0;excess=0
    pending={}if pending is None else pending
    need(all(type(n)is int and n>=0 and Path(p).is_relative_to(root)and not os.path.lexists(p)
             for p,n in pending.items()),'prospective exclusive byte paths differ')
    additions=sum(pending.values())
    def measured(path):
        p=Path(path)
        return scan(p)+sum(n for target,n in pending.items()if Path(target).is_relative_to(p))
    if root.exists():need(root.is_dir()and not any(p.is_symlink()for p in(root,*root.parents)),'regular owned root required')
    names={f'cell-{c["index"]:02d}'for c in release['cells']if c['category']!='retained_completed'}
    for category in ('outputs','private'):
        folder=root/category
        if folder.exists():
            need(folder.is_dir()and not folder.is_symlink(),'owned case container differs')
            for p in folder.iterdir():need(p.name in names and p.is_dir()and not p.is_symlink(),'unknown/retained case in fresh namespace')
    for c in release['cells']:
        if c['category']=='retained_completed':continue
        for key,cap in (('output',limits['output_bytes']),('private',limits['private_bytes'])):
            size=measured(c[key]);classified+=size;excess+=max(0,size-cap)
            if active==c['index']:need(size<=cap,'own '+key+' cap exceeded')
        if active==c['index']:
            for name in ('stdout.log','stderr.log'):
                p=Path(c['output'])/name
                if p.exists():need(not p.is_symlink()and p.stat().st_size<=16*MIB,'own log cap exceeded')
    need(excess<=limits['reserve_bytes'],'shared training overshoot contingency exhausted')
    qualification=measured(root/'qualification')
    need(qualification<=limits['qualification_bytes'],'qualification byte cap exceeded')
    controls=0
    if root.exists():
        for p in root.iterdir():
            if p.name in ('outputs','private','qualification'):continue
            need(not p.is_symlink(),'owned control symlink forbidden')
            if p.is_dir():controls+=measured(p)
            else:
                import stat
                s=p.stat();need(stat.S_ISREG(s.st_mode),'regular control required');controls+=s.st_size
        controls+=sum(n for target,n in pending.items()if Path(target).relative_to(root).parts[0]
                      not in ('outputs','private','qualification')and not(root/Path(target).relative_to(root).parts[0]).exists())
    need(controls<=limits['control_bytes'],'control byte cap exceeded')
    training_used=classified+qualification+controls
    evaluation_used=scan(EVALUATION_ROOT)
    external_used=other_usage()
    actual=quota_free()-additions
    required=admit(actual_free=actual,training_used=training_used,evaluation_used=evaluation_used,external_used=external_used)
    return dict(training_used=training_used,evaluation_used=evaluation_used,external_used=external_used,
                actual_free=actual,required_free=required,remaining_external=max(0,EXTERNAL_CAP-external_used))
