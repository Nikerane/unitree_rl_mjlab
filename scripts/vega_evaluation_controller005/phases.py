"""Literal005 phase closure: unchanged565/86 consumers and independent archives.

Only recorded data and fixed reviewed source is consumed. This module never
submits/cancels jobs, imports target environments, or executes configurable code.
"""
from __future__ import annotations
import copy
import hashlib
import os
from pathlib import Path
import stat
import sys
import threading
import time
import types
import captures
import measurements
import reviews as rv
from journal import encoded,decode,read_file,sync_directory
from scheduler import run_process

CPU_ROOT='/cephhome/eunikhilr/campaigns/z1-horizon-evaluation-20261027-staged-integration002'
CONTROL_ROOT=CPU_ROOT+'/admission-staged-integration002/autonomous005'
BACKUP_ROOT='/cephhome/eunikhilr/campaign-backups/z1-horizon-evaluation-20261027-autonomous005'
CLAIM_ROOT='/cephhome/eunikhilr/campaigns/.horizon-cpu-once'
EVIDENCE_ROOT=CPU_ROOT+'/evidence-autonomous005'
PYTHON='/cephhome/eunikhilr/repos/unitree_rl_mjlab/.venv/bin/python'
INDICES={'remaining':[3,6,9,12,15],'science':[1,2,4,5,7,8,10,11,13,14,16,17]}
PARENT_SHA='f6a2106db03821712c0e74119afa878c8d040c35378607e606ce9611e31410bf'
PRESERVATION_SHA='be0dca5fe9175b253b5c297ce3e67b72012678bee99389cea42d71e114aae47b'
FIRST=dict(index=0,job_id='48670474',raw_root=CPU_ROOT+'/runs/native50-seed2026102301/own_cpu32-staged-integration002',raw_tree_sha256='d613720574402d927378417349fbc68e680c2979b9f0969afb00aa60962d7588',seal_sha256='7a057792712b75a4a288ef3565e0ba405d23ecbf71c0d037a40a3ee8d71fb16a',receipt_sha256='f226830f8f46f263637ae9dee62c05872869b7b7b2dfcea4b1ae551da9948fd0',archive_sha256='72177aa88808f2c0cb06898db8f03d7f3e17a70697d2dfb61e738770a92d6dbc')
FIRST_SEAL=CPU_ROOT+'/admission-staged-integration002/first/qualification-review001/own32-qualification-seal.json'
FIRST_RECEIPT='/cephhome/eunikhilr/campaign-backups/z1-horizon-evaluation-20261027-resident004/native50-seed2026102301/own_cpu32-staged-integration002/job-48670474/consumer-receipt.json'
POSE_SHAS=dict(catalog='354f8b51dff6883d6df2b946c1bebdc748cb35d98fc4eb955193201691d81d66',minus='d4ed7d59afaf912af741f0f60a976948f779cbef9723ad17b44c20486282a78d',plus='04f3acfc45fc557ec9a6a8dd01142693d5a79c38018de991d7f9b64f067aae73',tape='2aa74ab52a8967f42562b1ebf39056994b72f78247d961540341484053ec935b',compatibility='d084f9c0119c4cd05faff8b467e84726249b8a7beeb70b72296530fc1c650683')
SHARED_SHAS=dict(archive_sha256='3d16a8dbc078f6b904c0b713aa5c8188753cf624c1914078a462f2df358e017d',mac_readback='1878584cf10adaefe4f60491f1e36c5624f44b2ddd58d889f235d623affd40c2',vega_readback='34fa3ec5b80c5c4d0103bb0480a0ca37b4d3a5978a77699740d7875641f5022a')

def require(value,message):rv.require(value,message)

def operative_walk(value):
    """Walk typed operative JSON. Historical bytes are read only via mirrors."""
    if isinstance(value,dict):
        if set(value)=={'path','sha256'}:rv.bound(value,remote=True);return
        for key,item in value.items():
            if key=='immutable_provenance':continue
            operative_walk(item)
    elif isinstance(value,list):
        for item in value:operative_walk(item)
    elif isinstance(value,str) and value.startswith('/'):
        rv.operative_path(value)

def validate_closure(config):
    ref=config['phase_inputs'];catalog=rv.json_ref(ref,remote=True)
    require(set(catalog)=={'schema','preservation_authority','capacity_contract','layout','manifest_templates','human_exception','delegated_instruction','shared_source','pose_controls','mirrors','staging','immutable_provenance'},'closed phase input catalogue fields')
    require(catalog['schema']=='z1_phase_inputs005_v1','phase input schema')
    require(set(catalog['manifest_templates'])==set(INDICES),'both phase templates required')
    require(set(catalog['pose_controls'])==set(POSE_SHAS),'exact pose controls')
    for role,expected in POSE_SHAS.items():
        ref=catalog['pose_controls'][role];require(ref['sha256']==expected,'immutable pose pin differs');rv.bound(ref,remote=True)
    require(catalog['shared_source']['archive_sha256']==SHARED_SHAS['archive_sha256'],'shared archive pin')
    for role in ('mac_readback','vega_readback'):
        ref=catalog['shared_source'][role];require(ref['sha256']==SHARED_SHAS[role],'shared readback pin');rv.bound(ref,remote=True)
    for row in catalog['mirrors']:
        require(set(row)=={'original','remote','purpose'},'typed mirror record')
        require(row['purpose'] in ('immutable_provenance','operative_projection'),'mirror purpose')
        rv.bound(row['remote'],remote=True)
        require(set(row['original'])=={'path','sha256'},'original provenance reference')
        if row['purpose']=='immutable_provenance':require(row['remote']['sha256']==row['original']['sha256'],'exact historical mirror bytes changed')
    for key in ('preservation_authority','capacity_contract','layout','human_exception','delegated_instruction'):rv.bound(catalog[key],remote=True)
    instruction=rv.json_ref(catalog['delegated_instruction'],remote=True)
    require(instruction.get('schema')=='z1_delegated_instruction005_v1' and isinstance(instruction.get('human_text'),str) and instruction['human_text'].strip() and instruction.get('source_manifest')==config['source_manifest'],'root-bound actual delegated instruction')
    for ref in catalog['manifest_templates'].values():
        manifest=rv.json_ref(ref,remote=True,cap=rv.MANIFEST_CAP)
        require(manifest.get('authority')is None and manifest.get('authority_archive')is None,'templates must be neutral and acyclic')
        operative_walk(manifest)
    for row in catalog['staging']:
        require(set(row)=={'path','sha256','bytes'},'explicit staging inventory')
        path=rv.bound({k:row[k] for k in ('path','sha256')},remote=True,cap=201326592)
        require(path.stat().st_size==row['bytes'],'staging byte identity')
    return catalog

def _write(path,data):
    path=Path(path);fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    try:
        pending=memoryview(data)
        while pending:
            count=os.write(fd,pending[:65536]);require(count>0,'short phase publication');pending=pending[count:]
        os.fsync(fd)
    finally:os.close(fd)
    sync_directory(path.parent);return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest())

class PhaseAdapter:
    def __init__(self,config):
        self.config=copy.deepcopy(config);self.catalog=validate_closure(config)
        config_path=Path(CONTROL_ROOT)/'controller-config.json'
        require(rv.read_json(config_path)==config,'config changed after delegation authentication')
        self.config_sha=rv.sha(config_path)
        self.c=rv.load_pinned(CPU_ROOT+'/package-staged-integration002/supervisor/cpu_supervisor.py',rv.SUPERVISOR_SHA,'closed_supervisor005')
        self.w=rv.load_pinned(CPU_ROOT+'/seal-bundle-staged-integration002/seal-tools/build_own32_seal.py',rv.SEALER_SHA,'closed_sealer005')
        # The bootstrap authenticates root's generic source authority BEFORE it
        # imports the separately closed13-source preservation graph.
        manifest=rv.json_ref(config['preservation_manifest'],remote=True)
        require(config['preservation_manifest']['sha256']==PRESERVATION_SHA,'preservation graph pin')
        source=Path(config['preservation_manifest']['path']).parent/'independent_verify.py'
        record=manifest['files']['independent_verify.py']
        self.entry=rv.load_pinned(source,record['sha256'],'closed_preservation_entry005');self.preservation_entry=str(source)
        authority=self.generic_request('bootstrap',{'path':CONTROL_ROOT+'/bootstrap-ledger.json','sha256':'0'*64},600)
        modules=self.entry.load_verified_package(config['preservation_manifest'],authority,CONTROL_ROOT)
        self.archive=modules['vega_policy_archive.resident_archive'];self.r=modules['vega_policy_archive.reservation']
        self.prepared={};self.results={};self.seals={0:dict(path=FIRST_SEAL,sha256=FIRST['seal_sha256'])}
        self.retained={};self.lock=threading.RLock();self.active=None
        self.live_R=self.r._ledger_budget(self._zero())
        self.initial_metadata=self._metadata_bindings()
    def _metadata_bindings(self):
        refs=[dict(path=CONTROL_ROOT+'/controller-config.json',sha256=self.config_sha),self.config['source_manifest'],self.config['preservation_manifest'],self.config['phase_inputs'],*self.config['batches'].values()]
        for spec in (self.config['source_manifest'],self.config['preservation_manifest']):
            manifest=rv.json_ref(spec,remote=True)
            for name,record in manifest.get('sources',manifest.get('files',{})).items():
                refs.append(dict(path=str(Path(spec['path']).parent/name),sha256=record['sha256']))
        refs.extend(self.catalog['manifest_templates'].values())
        refs.extend({k:row[k] for k in ('path','sha256')} for row in self.catalog['staging'])
        for ref in refs:rv.bound(ref,remote=True,cap=201326592)
        return [(ref,tuple(getattr(os.stat(ref['path']),k) for k in ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns'))) for ref in refs]
    def _fresh(self):
        for ref,signature in self.initial_metadata:
            rv.operative_path(ref['path']);info=os.stat(ref['path'])
            require(tuple(getattr(info,k) for k in ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns'))==signature,'source/config metadata drift')
    def _shared(self,pending=0):
        controls=captures.usage(CONTROL_ROOT,67108864-2097152,pending)+captures.usage(BACKUP_ROOT+'/control-only',67108864)
        controls+=sum(captures.usage(CPU_ROOT+'/admission-staged-integration002/'+phase,67108864) for phase in INDICES)
        require(controls<=67108864-2097152,'shared controls including archives exceed budget')
        derived=captures.usage(CPU_ROOT+'/derived-autonomous005',671088640)
        return controls,derived
    def _guard_write(self,n,context,transaction=None,*,role='provenance'):
        rv.check_context(context,preserving=True)
        transaction=self.active if transaction is None else transaction
        if transaction:
            reservation=transaction['reservation'];usage=self.r.current_usage(reservation,deadline=context['deadline'])
            free=self.archive.quota_headroom()
            self.r.check_reservation(reservation,usage,free_bytes=free,pending=dict(raw=0,archive=0,provenance=n if role=='provenance' else 0))
            if role!='provenance':require(free-n>=max(self.r.IMMUTABLE,reservation['R']-sum(usage.values())),'shared pending write quota')
        else:
            require(self.archive.quota_headroom()-n>=self.live_R,'control pending quota')
        self._shared(n if role=='controls' else 0)
        if role=='derived':captures.usage(CPU_ROOT+'/derived-autonomous005',671088640,n)
    def _zero(self):
        return self.r.zero_ledger(preissue=dict(schema='z1_vega_preissue_descriptor_v1',kind='CONTROL_ONLY'),layout_sha256=self.catalog['layout']['sha256'],staging_bytes=sum(row['bytes'] for row in self.catalog['staging']))
    def publish(self,path,value,context,cap=1048576):
        data=encoded(value)+b'\n';require(len(data)<=cap,'phase JSON byte bound')
        role='provenance' if str(path).startswith(EVIDENCE_ROOT+'/') else 'derived' if str(path).startswith(CPU_ROOT+'/derived-autonomous005/') else 'controls'
        self._guard_write(len(data),context,role=role);return _write(path,data)
    def generic_request(self,name,ledger_ref,seconds):
        base=CONTROL_ROOT+'/input-bundles/'+name
        return dict(schema='z1_horizon_vega_resident_archive_request_v1',kind='CONTROL_ONLY',backend_mode='VEGA_RESIDENT_FULL_ARCHIVE_VEGA_PROCESS_V1',helper_package_reference=self.config['preservation_manifest'],remote_helper_package_reference=self.config['preservation_manifest'],preservation_authority=self.catalog['preservation_authority'],control_root=CONTROL_ROOT,control_id=name,capacity_ledger_reference=ledger_ref,source_root=base+'/controls',private_root=base+'/private',remote_archive_destination=BACKUP_ROOT+'/control-only/'+name,max_source_bytes=67108864,max_archive_bytes=67108864,max_metadata_bytes=4194304,max_evidence_bytes=8388608,max_members=8192,wall_seconds=seconds,future_reserve_bytes=11274289152,remote_future_reserve_bytes=11274289152)
    def _child(self,request,path,context):
        rv.check_context(context,preserving=True)
        ref=self.publish(path,request,context,8388608)
        manifest=rv.json_ref(self.config['preservation_manifest'],remote=True)
        require(rv.sha(self.preservation_entry)==manifest['files']['independent_verify.py']['sha256'],'verifier entry drift')
        seconds=min(request['wall_seconds'],context['deadline']-time.monotonic())
        require(seconds>0,'no preservation lifetime')
        raw=run_process([PYTHON,'-B','-I','-S',self.preservation_entry,'--request',ref['path'],'--output',CONTROL_ROOT],timeout=seconds,cap=8192)
        proof=self.publish(Path(path).with_name(Path(path).stem+'-child.json'),raw,context)
        require(raw['returncode']==0 and raw['complete_eof']is True and raw['outcome']=='KNOWN','independent child must reap exit0 and both EOFs')
        result=decode(raw['stdout'].encode());rv.bound(result,remote=True)
        return result,proof
    def preserve_controls(self,name,refs,context):
        base=Path(CONTROL_ROOT)/'input-bundles'/name
        base.mkdir(parents=True,exist_ok=False);(base/'controls').mkdir();(base/'private').mkdir()
        for i,ref in enumerate(refs):
            data=read_file(rv.bound(ref,remote=True),rv.MANIFEST_CAP);self._guard_write(len(data),context,role='controls')
            _write(base/'controls'/('%03d-'%i+Path(ref['path']).name),data)
        ledger_ref=self.publish(base/'ledger.json',self._zero(),context)
        seconds=min(600,int(context['deadline']-time.monotonic()));require(seconds>0,'control preservation deadline')
        result,child=self._child(self.generic_request(name,ledger_ref,seconds),base/'request.json',context)
        receipt=rv.json_ref(result,remote=True)
        require(receipt.get('schema')=='z1_vega_control_archive_receipt_v1' and receipt.get('control_id')==name and receipt.get('kind')=='CONTROL_ONLY','independent control receipt identity')
        require(receipt.get('status')=='PASS' and receipt.get('independent_readback')=='PASS','control full independent proof')
        nodes=receipt['node_metadata']
        for i,ref in enumerate(refs):
            node=nodes['policy-tree/%03d-'%i+Path(ref['path']).name]
            require(node['sha256']==ref['sha256'],'preserved control exact bytes')
        return result,child
    def first_anchor(self,manifest):
        require(self.seals[0]==dict(path=FIRST_SEAL,sha256=FIRST['seal_sha256']),'first seal immutable identity')
        seal=rv.json_ref(self.seals[0],remote=True)
        require(seal['raw_root']==FIRST['raw_root'] and seal['raw_tree_sha256']==FIRST['raw_tree_sha256'],'first root/digest changed')
        require(seal['independent_backup']==dict(path=FIRST_RECEIPT,sha256=FIRST['receipt_sha256']),'first actual receipt unchanged')
        actual_release=rv.read_json(CPU_ROOT+'/admission-staged-integration002/first/release.json')
        actual_manifest=rv.json_ref(actual_release['manifest'],remote=True,cap=rv.MANIFEST_CAP)
        actual_authority=rv.json_ref(actual_manifest['authority'],remote=True)
        require(self.catalog['human_exception']['sha256']==actual_authority['human_exception']['sha256'],'exact historical six-attempt exception bytes required')
        receipt=rv.json_ref(seal['independent_backup'],remote=True)
        require(receipt['archive_sha256']==FIRST['archive_sha256'],'first archive identity')
        self.c.verify_qualification(manifest['slots'][0]['intent'],self.seals[0])
    def _absence(self,manifest,index):
        require(index in sum(INDICES.values(),[]),'index0 never replayed')
        slot=manifest['slots'][index];intent=slot['intent'];row=self.r.indexed_rows()[index]
        require(intent['output_root']==row['run_root'] and slot['private_root']==row['private_root'],'actual CPU index mapping')
        claim=Path(intent['claim_path']);require(claim.parent==Path(CLAIM_ROOT),'closed claim root')
        for path in (Path(row['run_root']),Path(row['private_root']),claim,claim.with_name(claim.stem+'.supervisor.json')):
            rv.operative_path(str(path));require(not os.path.lexists(path),'current unissued leaf or claim exists')
    def prepare_once(self,phase,context):
        rv.check_context(context);require(phase in INDICES and phase not in self.prepared,'phase prepared exactly once')
        manifest=copy.deepcopy(rv.json_ref(self.catalog['manifest_templates'][phase],remote=True,cap=rv.MANIFEST_CAP))
        self.c.validate_matrix(manifest);self.first_anchor(manifest)
        require(manifest['supervisor_sha256']==rv.SUPERVISOR_SHA,'manifest supervisor')
        if phase=='science':
            require(set(self.seals)=={0,3,6,9,12,15},'all six genuine own seals required')
            for i,seal in self.seals.items():self.c.verify_qualification(manifest['slots'][i]['intent'],seal)
            pose=rv.json_ref(self.catalog['pose_controls']['catalog'],remote=True)
            for i in INDICES[phase]:
                intent=manifest['slots'][i]['intent'];require(intent['pose_catalog']==pose,'exact inline historical pose floats')
                manifest['slots'][i]['qualification_seal']=self.seals[(i//3)*3]
        for index in INDICES[phase]:
            intent=manifest['slots'][index]['intent'];rv.validate_scope(intent)
            require(intent['observer_identity']==rv.OBSERVER_SHAS,'frozen producer/package identity changed')
            self.c.verify_intent_inventory(intent)
            self.c.audit_training(manifest['slots'][index]['training_bindings'],tensor_audit=False)
            manifest['slots'][index]['intent']['status']='ADMITTED_ONCE'
            self._absence(manifest,index)
        manifest['preservation_contract']=dict(schema='z1_vega_resident_preservation_contract_v1',mode=self.archive.MODE,backend_package=self.config['preservation_manifest'],capacity_contract=self.catalog['capacity_contract'],backup_root=BACKUP_ROOT,control_root=CONTROL_ROOT)
        authority=dict(schema='z1_delegated_phase_authority005_v1',status='ADMITTED_ONCE',execution_phase='remaining_own32' if phase=='remaining' else 'science160',selected_indices=INDICES[phase],slot_keys=[s['intent']['claim_key'] for s in manifest['slots']],supervisor_sha256=rv.SUPERVISOR_SHA,allocation_contract_sha256=self.c.allocation_contract_sha256(manifest),first_qualification_seal=self.seals[0],own_qualification_seals={str(i):ref for i,ref in self.seals.items()},human_exception=self.catalog['human_exception'],delegated_builder=dict(source_manifest=self.config['source_manifest'],config_sha256=context['config_sha256'],nonce=context['nonce'],delegation=context['delegation_reference'],human_instruction=self.catalog['delegated_instruction']),pose_controls=self.catalog['pose_controls'] if phase=='science' else None)
        root=Path(CPU_ROOT)/'admission-staged-integration002'/phase;root.mkdir(exist_ok=False)
        auth=self.publish(root/'authority.json',authority,context)
        backed,child=self.preserve_controls(phase+'-authority',[auth],context)
        archive_ref=self.publish(root/'authority-archive.json',dict(status='PASS',independent_readback='PASS',authority_sha256=auth['sha256'],full_receipt=backed,independent_child=child),context)
        manifest.update(authority=auth,authority_archive=archive_ref)
        manifest_ref=self.publish(root/'manifest.json',manifest,context,rv.MANIFEST_CAP)
        release=self.publish(root/'release.json',dict(status='ADMITTED_ONCE',manifest=manifest_ref),context)
        addendum,add_child=self.preserve_controls(phase+'-closure',[auth,archive_ref,manifest_ref,release],context)
        self.publish(root/'closure-addendum.json',dict(full_receipt=addendum,independent_child=add_child,release=release),context)
        actual=self.c.load_release(release['path']);require(actual==manifest,'actual565 phase release gate')
        for i in INDICES[phase]:self.c.require_selected(actual,i)
        if phase=='remaining':
            helper_path=CPU_ROOT+'/admission-staged-integration002/parent_setup_remaining.py'
            # Helper is an immutable operative source in the mirrored catalogue;
            # the trusted config pins the entire catalogue before any loading.
            matching=[r for r in self.catalog['staging'] if r['path']==helper_path]
            require(len(matching)==1 and matching[0]['sha256']==PARENT_SHA,'remaining parent helper literal source pin')
            parent=rv.load_pinned(helper_path,PARENT_SHA,'closed_remaining_parent005')
            parent.prepare_parents(actual,auth,archive_ref)
            self.remaining_parent=parent
        else:
            for i in INDICES[phase]:
                self._absence(actual,i)
                slot=actual['slots'][i]
                for path in (Path(slot['intent']['output_root']).parent,Path(slot['private_root']).parent,Path(CLAIM_ROOT)):
                    path.mkdir(parents=True,exist_ok=True);sync_directory(path)
        for i in INDICES[phase]:
            root=Path(EVIDENCE_ROOT)/('slot%02d'%i);root.mkdir(parents=True,exist_ok=False);sync_directory(root.parent)
        self.prepared[phase]=dict(manifest=actual,manifest_ref=manifest_ref,release=release)
    def preflight_current(self,phase,index,context):
        rv.check_context(context);require(index in INDICES[phase] and phase in self.prepared,'prepared selected index')
        record=self.prepared[phase];actual=self.c.load_release(record['release']['path']);require(actual==record['manifest'],'phase manifest drift')
        self.c.require_selected(actual,index);self._absence(actual,index)
        if phase=='remaining':self.remaining_parent.check(actual,[index])
    def reserve(self,phase,index,context):
        rv.check_context(context);release=self.prepared[phase]['release']
        descriptor=self.r.preissue_descriptor(index=index,release=release,nonce=context['nonce'])
        ledger=self.r.zero_ledger(preissue=descriptor,layout_sha256=self.catalog['layout']['sha256'],staging_bytes=sum(row['bytes'] for row in self.catalog['staging']))
        for row in ledger['slots']:
            key=(row['policy_id'],row['scope'],row['bank'])
            if key in self.retained:row['retained']=copy.deepcopy(self.retained[key])
        credit_request={'helper_package_reference':self.config['preservation_manifest']}
        reservation=self.r.make_reservation(ledger,index=index,release=release,nonce=context['nonce'],ledger_sha256=self.r.digest(ledger),active=[],credit_request=credit_request,deadline=context['deadline'])
        self.r.validate_reservation(reservation,ledger,credit_request=credit_request,deadline=context['deadline'])
        require(len(encoded(ledger))+1<=1048576 and len(encoded(reservation))+1<=1048576,'actual ledger/reservation1MiB cap')
        result=dict(descriptor=descriptor,ledger=ledger,reservation=reservation)
        with self.lock:self.active=result
        return result
    def resource_check(self,transaction,context):
        # Sole guardian callback. Read-only and never submits/writes.
        require(context['config_sha256']==self.config_sha,'delegated config byte identity')
        self._fresh();controls,derived=self._shared();free=self.archive.quota_headroom()
        if transaction:
            usage=self.r.current_usage(transaction['reservation'],deadline=min(context['deadline'],time.monotonic()+.09))
            result=self.r.check_reservation(transaction['reservation'],usage,free_bytes=free)
        else:
            require(free>=self.live_R,'quota below authenticated shared reservation')
            result={}
        return dict(result,free_bytes=free,controls_bytes=controls,derived_bytes=derived)
    def _policy_request(self,phase,index,transaction,identity,observation,context):
        stage=self.prepared[phase];slot=stage['manifest']['slots'][index];intent=rv.read_json(Path(slot['intent']['output_root'])/'intent.json')
        root=Path(EVIDENCE_ROOT)/('slot%02d'%index)
        controls=[r for r in observation['raw'] if r.get('argv')==['scontrol','show','job',identity['job_id'],'-o']]
        require(len(controls)==1 and controls[0]['complete_eof']is True and controls[0]['returncode']==0,'actual consumer-compatible scheduler capture required')
        source=dict(observed_epoch=time.time(),scheduler=dict(scontrol=controls[0]),observation=observation)
        source_ref=self.publish(root/'terminal-scheduler-source.json',source,context)
        capture=dict(schema='z1_slurm_identity_capture_v1',job_id=identity['job_id'],accounting_job_id=identity['array_job_id']+'_'+str(index),observed_epoch=source['observed_epoch'],capture=controls[0],source_reference=source_ref)
        identity_ref=self.publish(root/'scheduler-identity.json',capture,context)
        rawroot=Path(intent['output_root']);records={}
        for name in ('intent.json','supervisor-terminal.json','worker-result.json'):
            path=rawroot/name
            if path.exists():records[name]=dict(sha256=rv.sha(path),value=rv.read_json(path))
        require('intent.json' in records and 'supervisor-terminal.json' in records,'actual terminal and intent needed for policy preservation')
        terminal=records['supervisor-terminal.json']['value'];row=transaction['descriptor']['slot']
        observed=dict(schema='z1_horizon_terminal_observation_v1',policy=intent['policy'],policy_id=row['policy_id'],scope=row['scope'],bank=row['bank'],job_id=identity['job_id'],source_root=row['run_root'],private_root=row['private_root'],guard_status=terminal['status'],guard_returncode=terminal['returncode'],slurm_terminal=observation['terminal'],records=records)
        observed_ref=self.publish(root/'terminal-observation.json',observed,context,8388608)
        request=dict(schema='z1_horizon_vega_resident_archive_request_v1',backend_mode=self.archive.MODE,campaign_root='/cephhome/eunikhilr/campaigns/z1-horizon-training-20261023-v1',policy=intent['policy'],policy_id=row['policy_id'],scope=row['scope'],bank=row['bank'],job_id=identity['job_id'],source_root=row['run_root'],private_root=row['private_root'],guard_status=terminal['status'],guard_returncode=terminal['returncode'],ssh_host='vega',quota_root='/cephhome/eunikhilr',remote_python=PYTHON,remote_archive_root=BACKUP_ROOT,remote_archive_destination=BACKUP_ROOT+'/'+row['policy_id']+'/'+Path(row['run_root']).name+'/job-'+identity['job_id'],control_root=CONTROL_ROOT,helper_package_reference=self.config['preservation_manifest'],remote_helper_package_reference=self.config['preservation_manifest'],capacity_contract_reference=self.catalog['capacity_contract'],remote_capacity_contract_reference=self.catalog['capacity_contract'],capacity_ledger_reference=transaction['ledger_reference'],reservation_reference=transaction['reservation_reference'],cpu_layout=rv.json_ref(self.catalog['layout']),cpu_layout_reference=self.catalog['layout'],cpu_supervisor_manifest=stage['manifest_ref'],cpu_supervisor_release=stage['release'],remote_supervisor_release=stage['release'],scheduler_identity_capture=capture,scheduler_identity_reference=identity_ref,root_terminal_evidence=observed_ref,shared_source=self.catalog['shared_source'],training_manifest_sha256=intent['source_identity']['training_manifest_sha256'],max_source_bytes=167772160,max_archive_bytes=201326592,max_metadata_bytes=4194304,max_evidence_bytes=8388608,max_members=8192,wall_seconds=min(600,int(context['deadline']-time.monotonic())),future_reserve_bytes=11274289152,remote_future_reserve_bytes=11274289152,operation_growth_bytes=293601280)
        require(request['wall_seconds']>0,'policy archive lifetime');return request,intent
    def _credits(self,request,compact_ref,context):
        compact=rv.json_ref(compact_ref,remote=True)
        verified=self.archive._credit_closure(request,compact,context['deadline'])
        slot=next(row for row in self.r.layout_rows() if (row['policy_id'],row['scope'],row['bank'])==(request['policy_id'],request['scope'],request['bank']))
        candidates={'raw':[],'archive':[],'provenance':[]}
        for node in verified['source_nodes'].values():
            if node['type']=='file':candidates['raw'].append((node['source_path'],node['sha256']))
        candidates['raw'].sort(key=lambda item:(-Path(item[0]).stat().st_size,item[0]))
        candidates['raw']=candidates['raw'][:40 if request['scope']=='own_cpu32' else 80]
        candidates['archive']=[(verified['created']['archive_path'],verified['created']['archive_sha256'])]
        refs=[*verified['refs'].values(),compact['provenance'],compact['independent_backup'],*verified['protocol_stages'].values()]
        candidates['provenance']=sorted({(ref['path'],ref['sha256']) for ref in refs})
        result={role:[] for role in candidates}
        for role,items in candidates.items():
            for path,digest in items:
                st=os.lstat(path);obj=dict(path=path,bytes=st.st_size,sha256=digest,device=st.st_dev,inode=st.st_ino,link_count=st.st_nlink,proof=compact_ref)
                self.archive._authenticate_credit_item(slot,role,obj,verified,context['deadline']);result[role].append(obj)
        self.retained[(slot['policy_id'],slot['scope'],slot['bank'])]=result
        ledger=self._zero()
        for row in ledger['slots']:
            key=(row['policy_id'],row['scope'],row['bank'])
            if key in self.retained:row['retained']=copy.deepcopy(self.retained[key])
        self.live_R=self.r._ledger_budget(ledger)
        return compact['independent_backup']
    def _failure(self,index,transaction,identity,observation,context):
        """Archive available evidence only; never fabricate absent intent/claims."""
        root=Path(EVIDENCE_ROOT)/('slot%02d'%index)
        refs=[self.publish(root/'failed-observation.json',dict(index=index,identity=identity,observation=observation,qualified=False),context,8388608)]
        # All available originals remain in place. A small-control copy captures
        # logs/claims and partial raw bytes when a policy archive cannot exist.
        slot=transaction['descriptor']['slot'];manifest=self.prepared['remaining' if index%3==0 else 'science']['manifest'];intent=manifest['slots'][index]['intent']
        paths=[Path(slot['run_root']),Path(slot['private_root']),root,Path(intent['claim_path']),Path(intent['claim_path']).with_name(Path(intent['claim_path']).stem+'.supervisor.json')]
        available=[];total=0
        for path in paths:
            files=[path] if path.is_file() else sorted(path.rglob('*')) if path.is_dir() else []
            for item in files:
                st=item.lstat();require(stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode),'failed evidence special node')
                if stat.S_ISREG(st.st_mode):
                    total+=st.st_size;require(total<=67108864,'failed control-only available evidence exceeds64MiB; originals retained HOLD')
                    available.append(rv.reference(item))
        receipt,child=self.preserve_controls('failed-slot%02d'%index,refs+available,context)
        return dict(qualified=False,kind='CONTROL_ONLY',available_evidence=receipt,independent_child=child,missing_policy_archive_reason='No qualifying complete actual policy terminal; available originals retained without fabricated records')
    def terminal(self,phase,index,transaction,identity,observation,context):
        rv.check_context(context,preserving=True)
        with self.lock:self.active=transaction
        slot=self.prepared[phase]['manifest']['slots'][index];root=Path(slot['intent']['output_root'])
        if not observation or not observation.get('terminal') or not identity or not (root/'intent.json').is_file() or not (root/'supervisor-terminal.json').is_file():
            return self._failure(index,transaction,identity,observation,context)
        request,intent=self._policy_request(phase,index,transaction,identity,observation,context)
        evidence=Path(EVIDENCE_ROOT)/('slot%02d'%index)
        receipt,child=self._child(request,evidence/'archive-request.json',context)
        compact=rv.reference(Path(CONTROL_ROOT)/(request['policy_id']+'-'+request['job_id']+'-receipt.json'))
        require(self._credits(request,compact,context)==receipt,'reaped child full receipt differs from compact proof closure')
        if observation['state']!='COMPLETED' or observation['exit_code']!='0:0':
            return dict(qualified=False,independent_backup=receipt,compact=compact,independent_child=child)
        identity_record=dict(index=index,job_id=identity['job_id'],policy_id=intent['policy']['policy_id'],arm=intent['policy']['arm'],training_seed=intent['policy']['training_seed'],bank=None if phase=='remaining' else intent['evaluation_seed'],release=self.prepared[phase]['release'],intent=rv.reference(root/'intent.json'))
        def emit_case(case_id,result):
            shard=measurements.case_shard(evidence,case_id,result,identity_record,lambda n:self._guard_write(n,context,transaction),context)
            return self.publish(evidence/(case_id+'-measurement.json'),shard,context)
        computation=rv.review_recorded(self.w,self.c,intent,root,slot,identity,emit_case,context)
        computation_ref=self.publish(evidence/'computation.json',computation,context)
        review_refs={kind:self.publish(evidence/(kind+'-review.json'),review,context) for kind,review in rv.promoted_reviews(computation).items()}
        backed,review_child=self.preserve_controls('slot%02d-review'%index,[computation_ref,*review_refs.values(),*computation['case_evidence'].values(),*[rv.json_ref(ref)['windows'] for ref in computation['case_evidence'].values()]],context)
        result=dict(qualified=True,independent_backup=receipt,compact=compact,independent_child=child,computation=computation_ref,case_evidence=computation['case_evidence'],review_archive=backed,review_child=review_child)
        if phase=='remaining':
            seal_request=dict(schema='z1_own_cpu32_seal_request_v1',intent=rv.reference(root/'intent.json'),raw_root=str(root),independent_backup=receipt,seal_output=str(evidence/'own32-qualification-seal.json'),**{kind+'_review':ref for kind,ref in review_refs.items()})
            for kind,ref in review_refs.items():rv.verify_computation(rv.json_ref(ref),computation)
            seal=self.w.build(seal_request);seal={k:seal[k] for k in ('path','sha256')}
            self.c.verify_qualification(intent,seal);self.seals[index]=seal;result['seal']=seal
            seal_backup,seal_child=self.preserve_controls('slot%02d-seal'%index,[seal],context)
            result.update(seal_archive=seal_backup,seal_child=seal_child)
        self.results[index]=result
        return result
    def phase_complete(self,phase,context):
        rv.check_context(context)
        require(all(i in self.results and self.results[i]['qualified']is True for i in INDICES[phase]),'all selected slots must qualify')
        if phase=='remaining':
            require(set(self.seals)=={0,3,6,9,12,15},'all six actual seals')
            for i,ref in self.seals.items():self.c.verify_qualification(self.prepared[phase]['manifest']['slots'][i]['intent'],ref)
        else:
            root=Path(CPU_ROOT)/'derived-autonomous005';root.mkdir(exist_ok=False)
            def write(name,value):return self.publish(root/name,value,context)
            index,report=measurements.final_report(self.results,FIRST,write)
            body=report.encode();self._guard_write(len(body),context,role='derived');report_ref=_write(root/'report.md',body)
            self.publish(root/'report-index.json',dict(measurements=index,report=report_ref,scope=dict(science_starts=1920,technical_starts=192),plots=0,video=dict(status='NOT_GENERATED',reason='No recorded video input declared; no extra rollout permitted')),context)
