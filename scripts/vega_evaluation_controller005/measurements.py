"""Streaming lossless standard CSV shards with explicit null/status columns."""
import csv
import gzip
import hashlib
import io
import os
from pathlib import Path
from journal import encoded,sync_directory
from reviews import CHANNELS,METRICS,WINDOWS,LOAD_CAPS,metrics,require,reference,check_context,json_ref

class BoundedSink(io.RawIOBase):
    def __init__(self,path,guard,context):
        self.path=Path(path);self.guard=guard;self.context=context;self.count=0
        self.fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    def writable(self):return True
    def write(self,data):
        check_context(self.context,preserving=True);self.guard(len(data))
        view=memoryview(data)
        while view:
            n=os.write(self.fd,view[:65536]);require(n>0,'short table write');view=view[n:]
        self.count+=len(data);return len(data)
    def close(self):
        if not self.closed:
            os.fsync(self.fd);os.close(self.fd);sync_directory(self.path.parent)
        super().close()

def case_shard(root,case_id,result,identity,guard,context):
    path=Path(root)/(case_id+'-windows.csv.gz');sink=BoundedSink(path,guard,context)
    rows=0
    try:
        with gzip.GzipFile(filename='',mode='wb',fileobj=sink,mtime=0) as gz:
            with io.TextIOWrapper(gz,encoding='utf-8',newline='') as text:
                writer=csv.writer(text,lineterminator='\n')
                writer.writerow(('world_id','window','start','stop','channel','joint','limit','status','missing_reason',*METRICS))
                for world,row in enumerate(result['classifications']):
                    contact=row['classification']=='CONTACT_COMPLETE'
                    for window,(start,stop) in WINDOWS.items():
                        for channel in CHANNELS:
                            for joint in range(6):
                                stats=metrics(result['trace'],world,start,stop,channel,joint) if contact else {k:None for k in METRICS}
                                writer.writerow((world,window,start,stop,channel,joint+1,3.1415 if channel=='velocity' else LOAD_CAPS[joint],'MEASURED' if contact else 'NOT_APPLICABLE_NO_CONTACT','' if contact else row['classification'],*('null' if stats[k]is None else repr(stats[k]) for k in METRICS)))
                                rows+=1
    finally:sink.close()
    require(rows==3840,'all32x5x4x6 measurement rows required')
    starts=result['starts'];contact=sum(r['classification']=='CONTACT_COMPLETE' for r in starts)
    return dict(schema='z1_case_measurement005_v1',identity=identity,case_id=case_id,windows=reference(path),rows=rows,starts=starts,denominators=dict(all_first_episodes=32,contact_801=contact,genuine_no_contact=32-contact,unknown=0),float_encoding='round-trip repr float64; literal null with explicit missing_reason',window_bounds=WINDOWS)

def final_report(results,first_anchor,write):
    """All actual1920 science starts, separate192 technical starts; no filtering."""
    science=[];technical=[];cases=[]
    for index,value in sorted(results.items()):
        for ref in value['case_evidence'].values():
            case=json_ref(ref);cases.append((index,ref,case))
            rows=science if index%3 else technical
            for row in case['starts']:rows.append(dict(row,identity=case['identity'],index=index))
    require(len(science)==1920 and len(technical)==160,'full17-slot population required')
    require(len({(r['identity']['policy_id'],r['identity']['bank'],r['case_id'],r['world_id']) for r in science})==1920,'science population duplicate')
    groups={}
    for row in science:
        key=(row['identity']['policy_id'],row['identity']['bank'],row['case_id'])
        group=groups.setdefault(key,dict(starts=0,contact_801=0,genuine_no_contact=0,unknown=0,depth200_sum=0.,depth200_measured=0))
        group['starts']+=1;group['contact_801']+=row['classification']=='CONTACT_COMPLETE';group['genuine_no_contact']+=row['classification'].startswith('NO_CONTACT')
        if row['depth200_m']is not None:group['depth200_sum']+=row['depth200_m'];group['depth200_measured']+=1
    require(len(groups)==60 and all(v['starts']==32 for v in groups.values()),'complete6policyx2bankx5case denominator')
    index=write('measurement-index.json',dict(schema='z1_science_measurement_index005_v1',science_starts=1920,technical_starts=192,unchanged_first=first_anchor,case_shards=[dict(index=i,reference=ref) for i,ref,_ in cases],groups=[dict(policy_id=k[0],bank=k[1],case_id=k[2],**v) for k,v in sorted(groups.items())]))
    lines=['# Recorded first-episode evaluation005','', 'Science:1920 original first starts; technical:192 (32 immutable first004 +160 new own32).','All measurements retain unsafe and missing outcomes. Genuine misses have null contact metrics, never zero loads.','The native200/800 half-open policy horizon differs from the literal201/801 inclusive endpoint and the recorded policy-step boundary.','Changing the horizon also changes delayed reward payout; this comparison cannot isolate a pure coverage effect.','Banks20261041 and2026101601 reuse the declared populations; neither is described as held out.','Warmup, entropy and normalization are separate unanswered questions. No extra rollout, video or plot was generated.','', 'Complete per-case safety CSV shards contain all5 windows x4 channels x6 joints and all first episodes, including separately computed max(rolling,held).','', '|Policy|Bank|Case|Starts|Contact801|Genuine miss|Depth200 measured|Mean depth200|','|---|---:|---|---:|---:|---:|---:|---:|']
    for key,g in sorted(groups.items()):
        mean=g['depth200_sum']/g['depth200_measured'] if g['depth200_measured'] else None
        lines.append('|%s|%s|%s|32|%d|%d|%d|%s|' %(*key,g['contact_801'],g['genuine_no_contact'],g['depth200_measured'],'null (no contact endpoint)' if mean is None else repr(mean)))
    lines+=['','## Paired policy summaries by training seed','Same seed, bank and case; means use the separately reported measured denominator. Differences remain confounded by delayed payout.']
    for seed in (2026102301,2026102302,2026102303):
        for bank in (20261041,2026101601):
            for case in ('original-route-1','start-minus10mm','original-route+0','start-plus10mm','original-route+1'):
                a=groups[('native50-seed%d'%seed,bank,case)];b=groups[('extended200-seed%d'%seed,bank,case)]
                delta=b['depth200_sum']/b['depth200_measured']-a['depth200_sum']/a['depth200_measured'] if a['depth200_measured'] and b['depth200_measured'] else None
                lines.append('- seed%d bank%d %s: extended−native mean depth200=%s; measured denominators%d/%d out of32/32.'%(seed,bank,case,repr(delta),b['depth200_measured'],a['depth200_measured']))
    return index,'\n'.join(lines)+'\n'
