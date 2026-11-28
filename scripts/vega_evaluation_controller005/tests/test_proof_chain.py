"""Real005 verifier/writer archives and successive nonzero credit in temp roots.

Only roots, actual host/interpreter, quota source and scheduler observations are
synthetic. Full archive, member, application, process and credit gates execute.
No real scheduler executable, environment or checkpoint loader is invoked.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from recorded_fixture import FROZEN,fixture,load,put,ref,factory
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]
SUPPORT=load(REPO/'scripts/vega_autonomous_successor005/tests/fixture_support.py','profile_fixture005')

class ProofChainTests(unittest.TestCase):
    def test_successive_real005_science_archives_admit_nonzero_credit_and_deny_foreign(self):self._chain(True)
    def test_real005_own32_full_archive_and_actual_unchanged_sealer(self):self._chain(False)
    def _chain(self,science):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d).resolve();helper,cpu,backup,manifest_ref=SUPPORT.translated_package(base)
            cpu=Path(cpu);backup=Path(backup);control=cpu/'admission-staged-integration002/autonomous005';control.mkdir(parents=True)
            supervisor=cpu/'package-staged-integration002/supervisor/cpu_supervisor.py';supervisor.parent.mkdir(parents=True)
            source=(FROZEN/'package/supervisor/cpu_supervisor.py').read_text().replace(SUPPORT.CPU,str(cpu)).replace('/cephhome/eunikhilr/campaigns/.horizon-cpu-once',str(base/'claims'))
            supervisor.write_text(source);sup_sha=ref(supervisor)['sha256']
            # Translated fixture source retains real gates and actual platform.
            for path in helper.rglob('*.py'):
                text=path.read_text().replace('565bb43027d8c9a98505603985d7a95b8f54c093c51e6cbcb2ba947f1507c4fd',sup_sha).replace('/cephhome/eunikhilr/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12',str(Path(sys.executable).resolve())).replace('d778d0b551287fb5f06c4464f78b616c086f8d42e94d8cfc209b12324cf937a1',ref(Path(sys.executable).resolve())['sha256'])
                text=text.replace('quota = int(os.getxattr(quota_root, "ceph.quota.max_bytes"))','quota = 10**12').replace('used = int(os.getxattr(quota_root, "ceph.dir.rbytes"))','used = 0').replace('filesystem = shutil.disk_usage(quota_root).free','filesystem = 10**12')
                # Observe deterministic synthetic scheduler records; preserve the
                # exact parser and allocation identity checks below this line.
                text=text.replace('process = subprocess.run(argv, capture_output=True, text=True, timeout=20)',"process = type('FixtureCapture', (), dict(returncode=0, stderr='', stdout=(job_id+'_'+str(int(job_id)-12300)+'|'+job_id+'|COMPLETED|0:0|2026-01-01|2026-01-01|1|cn0290|2\\n') if name=='sacct' else ''))()")
                path.write_text(text)
            # Rebind translated compat literals, not production pins.
            init=helper/'archive/compat/__init__.py';text=init.read_text()
            for name in ('archive_contract.py','policy_archive.py','remote_policy_archive.py'):
                import re
                # Each compat module is bound by filename in a small literal map.
                pattern=r"('"+re.escape(name)+r"'\s*:\s*')[0-9a-f]{64}(')"
                text=re.sub(pattern,lambda m:m[1]+ref(helper/'archive/compat'/name)['sha256']+m[2],text)
            init.write_text(text);manifest_ref=SUPPORT.manifest(helper)
            r=SUPPORT.load(helper/'reservation.py','fixture_chain_reservation');c=load(supervisor,'fixture_chain_consumer')
            layout_ref=put(control/'layout.json',dict(schema='z1_horizon_cpu_archive_layout_v1',root=str(cpu),slots=r.layout_rows()))
            capacity_ref=put(control/'capacity.json',dict(schema='z1_vega_resident_capacity_contract_v1',rule_version='capacity-ledger-ruling002',slots=r.layout_rows(),slot_caps=r.CAPS,shared_caps=r.SHARED,immutable_reserve_bytes=r.IMMUTABLE,control_root=str(control),shared_controls_bytes=67108864,working_metadata_bytes=92274688))
            policies=[]
            for seed in (2026102301,2026102302,2026102303):
                for arm in ('native50','extended200'):policies.append(dict(policy_id=f'{arm}-seed{seed}',arm=arm,training_seed=seed,task=c.BASE+'-Horizon-'+arm,native_window_s=.05 if arm=='native50' else .2))
            for policy in policies:
                checkpoint=base/(policy['policy_id']+'.pt');checkpoint.write_bytes(b'synthetic');policy.update(checkpoint_path=str(checkpoint),checkpoint_sha256=ref(checkpoint)['sha256'])
            slots=[]
            for row in r.indexed_rows():
                policy=next(p for p in policies if p['policy_id']==row['policy_id']);own=row['scope']=='own_cpu32';key=row['policy_id']+'-'+('own_cpu32' if own else 'science160-bank'+str(row['bank']))+'-staged-integration002'
                intent=dict(policy=policy,scope=row['scope'],evaluation_seed=2026101602 if own else row['bank'],attempts=32 if own else 160,cases=['original-route+1'] if own else c.CASES,status='ADMITTED_ONCE',retry_allowed=False,resume_allowed=False,claim_key=key,claim_path=str(base/'claims'/(key+'.json')),output_root=row['run_root'],python=ref(Path(sys.executable).resolve()))
                slots.append(dict(intent=intent,private_root=row['private_root'],limits=dict(future_reserve_bytes=11274289152)))
            manifest=dict(schema='z1_horizon_cpu_supervisor_v1',campaign_root=str(cpu),claim_root=str(base/'claims'),policies=policies,slots=slots,supervisor_sha256=sup_sha,preservation_contract=dict(schema='z1_vega_resident_preservation_contract_v1',mode='VEGA_RESIDENT_FULL_ARCHIVE_VEGA_PROCESS_V1',backend_package=manifest_ref,capacity_contract=capacity_ref,backup_root=str(backup),control_root=str(control)))
            first_seal=None
            if not science:
                packet=base/'first';packet.mkdir();first_req,first_intent,_=fixture(packet)
                old=Path(first_req['raw_root']);first_raw=Path(slots[0]['intent']['output_root']);first_raw.parent.mkdir(parents=True);old.rename(first_raw)
                for path in first_raw.rglob('*.json'):path.write_text(path.read_text().replace(str(old),str(first_raw)))
                first_intent=json.loads((first_raw/'intent.json').read_text());first_intent.update(policy=slots[0]['intent']['policy'],output_root=str(first_raw));put(first_raw/'intent.json',first_intent)
                training=json.loads((first_raw/'training-audit.json').read_text());training['policy']=first_intent['policy'];put(first_raw/'training-audit.json',training)
                worker=json.loads((first_raw/'worker-result.json').read_text());worker['reports'][0]['report_sha256']=ref(first_raw/'original-route+1/report.json')['sha256'];put(first_raw/'worker-result.json',worker)
                first_req.update(raw_root=str(first_raw),intent=ref(first_raw/'intent.json'))
                members=factory.w.inventory(first_raw);tree=factory.w.tree_digest(members)
                first_req['independent_backup']=put(packet/'trusted-first-fixture-backup.json',dict(status='PASS',independent_readback='PASS',policy=first_intent['policy'],members=members,tree_sha256=tree,fixture_only=True))
                for kind in ('raw','runtime','parity'):
                    review=json.loads(Path(first_req[kind+'_review']['path']).read_text());review.update(raw_tree_sha256=tree,intent_sha256=first_req['intent']['sha256'],policy=first_intent['policy']);first_req[kind+'_review']=put(Path(first_req[kind+'_review']['path']),review)
                first_seal=factory.w.build(first_req);first_seal={k:first_seal[k] for k in ('path','sha256')}
                slots[0]['intent'].update({k:first_intent[k] for k in ('runtime_identity','source_identity','observer_identity','runtime_roles','runtime_files')})
            authority=put(control/'science-authority.json',dict(status='ADMITTED_ONCE',execution_phase='science160' if science else 'remaining_own32',selected_indices=[1,2,4,5,7,8,10,11,13,14,16,17] if science else [3,6,9,12,15],first_qualification_seal=first_seal,supervisor_sha256=sup_sha,slot_keys=[s['intent']['claim_key'] for s in slots],allocation_contract_sha256=c.allocation_contract_sha256(manifest)))
            manifest['authority']=authority;manifest['authority_archive']=put(control/'science-authority-archive.json',dict(status='PASS',independent_readback='PASS',authority_sha256=authority['sha256'],fixture_only='trusted synthetic root admission, not policy credit'))
            phase=cpu/'admission-staged-integration002'/('science' if science else 'remaining');phase.mkdir();cpu_manifest=put(phase/'manifest.json',manifest);release=put(phase/'release.json',dict(status='ADMITTED_ONCE',manifest=cpu_manifest))
            shared={};sharedsha='3d16a8dbc078f6b904c0b713aa5c8188753cf624c1914078a462f2df358e017d'
            for role in ('mac_readback','vega_readback'):shared[role]=put(control/(role+'.json'),dict(status='PASS',archive_sha256=sharedsha,all_regular_file_hashes_verified=True,exact_member_set=True,fixture_only=True))
            shared['archive_sha256']=sharedsha
            retained=None;previous_request=None;proof_refs=[]
            for index in ((1,4) if science else (3,)):
                # Different policy, same bank, so fake accounting alias remains_1
                # while actual array_task index in capture matches observed alias.
                row=r.indexed_rows()[index];policy=slots[index]['intent']['policy'];packet=base/('packet%d'%index);packet.mkdir()
                req,intent,reports=fixture(packet,science=science,miss=True,arm=policy['arm']);old=Path(req['raw_root']);raw=Path(row['run_root']);raw.parent.mkdir(parents=True,exist_ok=True);old.rename(raw)
                # Fixture construction before its first archival snapshot only.
                for path in raw.rglob('*.json'):
                    value=path.read_text().replace(str(old),str(raw));path.write_text(value)
                worker=json.loads((raw/'worker-result.json').read_text());worker.update(status='RAW_REVIEW_REQUIRED')
                for record in worker['reports']:record['report_sha256']=ref(raw/record['case_id']/'report.json')['sha256']
                put(raw/'worker-result.json',worker)
                job=str(12300+index);intent.update(policy=policy,output_root=str(raw),evaluation_seed=row['bank'] if science else 2026101602,supervisor_context={'release_sha256':release['sha256']});put(raw/'intent.json',intent)
                training=json.loads((raw/'training-audit.json').read_text());training['policy']=policy;put(raw/'training-audit.json',training)
                put(raw/'supervisor-terminal.json',dict(status='RAW_REVIEW_REQUIRED',returncode=0,allocation={'SLURM_JOB_ID':job}))
                private=Path(row['private_root']);private.mkdir(parents=True);(private/'cache').write_bytes(b'recorded private cache\x00')
                descriptor=r.preissue_descriptor(index=index,release=release,nonce='a'*32);ledger=r.zero_ledger(preissue=descriptor,layout_sha256=layout_ref['sha256'])
                if retained:
                    dest=next(v for v in ledger['slots'] if v['policy_id']==retained[0] and v['scope']=='science160' and v['bank']==20261041);dest['retained']=retained[1]
                # Load exact pinned graph before real credit authentication.
                request_seed=dict(schema='z1_horizon_vega_resident_archive_request_v1',backend_mode='VEGA_RESIDENT_FULL_ARCHIVE_VEGA_PROCESS_V1',remote_archive_root=str(backup),cpu_supervisor_manifest=cpu_manifest,helper_package_reference=manifest_ref,remote_helper_package_reference=manifest_ref,remote_supervisor_release=release,cpu_supervisor_release=release,remote_capacity_contract_reference=capacity_ref,capacity_contract_reference=capacity_ref,control_root=str(control))
                entry=SUPPORT.load(helper/'independent_verify.py','chain_entry')
                modules=entry.load_verified_package(manifest_ref,request_seed,str(control));a=modules['vega_policy_archive.resident_archive'];r=modules['vega_policy_archive.reservation']
                reservation=r.make_reservation(ledger,index=index,release=release,nonce='a'*32,ledger_sha256=r.digest(ledger),active=[],credit_request=dict(helper_package_reference=manifest_ref),deadline=time.monotonic()+120)
                if retained:self.assertLess(reservation['R'],20887633920)
                ledger_ref=put(control/('ledger%d.json'%index),ledger);reservation_ref=put(control/('reservation%d.json'%index),reservation)
                capture=dict(argv=['scontrol','show','job',job,'-o'],returncode=0,stdout=f'JobId={job} ArrayJobId={job} ArrayTaskId={index} JobState=COMPLETED',stderr='')
                source=put(control/('scheduler%d.json'%index),dict(observed_epoch=1.,scheduler=dict(scontrol=capture)))
                identity=dict(schema='z1_slurm_identity_capture_v1',job_id=job,accounting_job_id=job+'_'+str(index),capture=capture,observed_epoch=1.,source_reference=source);identity_ref=put(control/('identity%d.json'%index),identity)
                records={name:dict(sha256=ref(raw/name)['sha256'],value=json.loads((raw/name).read_text())) for name in ('intent.json','supervisor-terminal.json','worker-result.json')}
                common=dict(policy=policy,policy_id=policy['policy_id'],scope=row['scope'],bank=row['bank'],job_id=job,source_root=str(raw),private_root=str(private),guard_status='RAW_REVIEW_REQUIRED',guard_returncode=0)
                observation=put(control/('observation%d.json'%index),dict(common,schema='z1_horizon_terminal_observation_v1',slurm_terminal=True,records=records))
                request=dict(common,schema='z1_horizon_vega_resident_archive_request_v1',backend_mode=a.MODE,campaign_root='/cephhome/eunikhilr/campaigns/z1-horizon-training-20261023-v1',ssh_host='vega',quota_root=str(base),remote_python=sys.executable,control_root=str(control),remote_archive_root=str(backup),remote_archive_destination=str(backup/policy['policy_id']/raw.name/('job-'+job)),helper_package_reference=manifest_ref,remote_helper_package_reference=manifest_ref,capacity_contract_reference=capacity_ref,remote_capacity_contract_reference=capacity_ref,capacity_ledger_reference=ledger_ref,reservation_reference=reservation_ref,cpu_layout=json.loads(Path(layout_ref['path']).read_text()),cpu_layout_reference=layout_ref,cpu_supervisor_manifest=cpu_manifest,cpu_supervisor_release=release,remote_supervisor_release=release,scheduler_identity_capture=identity,scheduler_identity_reference=identity_ref,root_terminal_evidence=observation,shared_source=shared,max_source_bytes=167772160,max_archive_bytes=201326592,max_metadata_bytes=4194304,max_evidence_bytes=8388608,max_members=8192,wall_seconds=120,future_reserve_bytes=11274289152,remote_future_reserve_bytes=11274289152)
                request_ref=put(control/('request%d.json'%index),request)
                child=subprocess.run([sys.executable,'-B','-I','-S',str(helper/'independent_verify.py'),'--request',request_ref['path'],'--output',str(control)],capture_output=True,timeout=120)
                self.assertEqual(child.returncode,0,child.stderr.decode());full_ref=json.loads(child.stdout);compact_ref=ref(control/(policy['policy_id']+'-'+job+'-receipt.json'));proof_refs.append(compact_ref)
                compact=json.loads(Path(compact_ref['path']).read_text());self.assertEqual(compact['independent_backup'],full_ref);verified=a._credit_closure(request,compact,time.monotonic()+120)
                source_nodes=[n for n in verified['source_nodes'].values() if n['type']=='file'];source_nodes.sort(key=lambda n:n['bytes'],reverse=True)
                credit={'raw':[],'archive':[],'provenance':[]}
                for n in source_nodes[:4]:
                    p=Path(n['source_path']);st=p.stat();item=dict(path=str(p),bytes=st.st_size,sha256=ref(p)['sha256'],device=st.st_dev,inode=st.st_ino,link_count=st.st_nlink,proof=compact_ref)
                    a._authenticate_credit_item(row,'raw',item,verified,time.monotonic()+30);credit['raw'].append(item)
                if not science:
                    members=factory.w.inventory(raw);tree=factory.w.tree_digest(members)
                    req.update(raw_root=str(raw),intent=ref(raw/'intent.json'),independent_backup=full_ref)
                    for kind in ('raw','runtime','parity'):
                        review=json.loads(Path(req[kind+'_review']['path']).read_text());review.update(raw_tree_sha256=tree,intent_sha256=req['intent']['sha256'],policy=policy);req[kind+'_review']=put(Path(req[kind+'_review']['path']),review)
                    sealed=factory.w.build(req);factory.w.load_consumer().verify_qualification(intent,{k:sealed[k] for k in ('path','sha256')})
                self.assertGreater(sum(item['bytes'] for item in credit['raw']),0);retained=(policy['policy_id'],credit)
                with self.assertRaises(ValueError):a._authenticate_credit_item(dict(row,policy_id='foreign'),'raw',credit['raw'][0],verified,time.monotonic()+30)
            self.assertEqual(len(proof_refs),2 if science else 1)
