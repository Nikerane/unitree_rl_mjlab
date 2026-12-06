"""Verify the actual Vega output paths, scratch and allocated GPU budget."""
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    stage, scratch = map(Path,sys.argv[1:3])
    mode=sys.argv[3]
    stage=stage.resolve()
    project=Path("/ceph/hpc/data/d2026d06-166-users")
    assert project in stage.parents and mode in ("preflight","train")
    assert stage==Path(os.environ["VEGA_RUN_DIR"]).resolve()==Path(os.environ["SLURM_SUBMIT_DIR"]).resolve()
    assert Path("/tmp") in scratch.resolve().parents and scratch.is_dir()
    job=os.environ["SLURM_JOB_ID"]
    row=subprocess.check_output(["scontrol","show","job","-o",job],text=True)
    fields=dict(part.split("=",1) for part in row.split() if "=" in part)
    assert Path(fields["WorkDir"]).resolve()==stage
    for k,suffix in (("StdOut",".out"),("StdErr",".err")):
        path=Path(fields[k])
        assert path.parent.resolve()==stage/"slurm-logs" and path.suffix==suffix
    assert fields["NumNodes"]=="1"
    for key in ("AllocTRES","ReqTRES"):
        assert "gres/gpu=1" in fields[key].split(",")
    assert fields["MinMemoryNode"]=="32G"
    h,m,s=map(int,fields["TimeLimit"].split(":"))
    limit=h*3600+m*60+s
    assert 0<limit<=6000
    arms=(stage/"wave.tsv").read_text().splitlines()
    record=dict(stage=str(stage),workdir=fields["WorkDir"],stdout=fields["StdOut"],stderr=fields["StdErr"],
                job=job,mode=mode,allocated=fields["AllocTRES"],requested=fields["ReqTRES"],
                time_limit_seconds=limit,node=os.environ.get("SLURMD_NODENAME"),
                temporary_work_and_caches=str(scratch.resolve()),planned_arms=len(arms),
                per_policy_ppo_updates=200,per_policy_transitions=200*24*1024,
                stage_gpu_hour_upper_bound_including_preflight=(len(arms)+1)*6000/3600)
    record["project_quota_bytes"]=int(os.getxattr(project,"ceph.quota.max_bytes"))
    record["project_used_bytes_at_start"]=int(os.getxattr(project,"ceph.dir.rbytes"))
    record["project_available_bytes_at_start"]=record["project_quota_bytes"]-record["project_used_bytes_at_start"]
    if mode=="train":
        record["arm"]=arms[int(os.environ["SLURM_ARRAY_TASK_ID"])].split()[0]
        record["output_directory"]=str(stage/"runs"/record["arm"])
    else:
        record["output_directory"]=str(stage/("preflight-"+job))
    name="allocation-"+job+"-"+os.environ.get("SLURM_RESTART_COUNT","0")+".json"
    (stage/name).write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    main()
