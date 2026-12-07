"""Execute the fixed independent confirmation plan using at most four CPUs."""
from pathlib import Path
import concurrent.futures
import datetime
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'output/clean_bulk_chain_confirmation_20261026'
PLAN = OUT/'production_plan.json'

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def main():
    # Lower scheduling priority; keep the laptop responsive.
    try:
        os.nice(5)
    except PermissionError:
        pass  # Some app sandboxes do not permit priority adjustments.
    plan = json.loads(PLAN.read_text())
    lock = OUT/'launcher.lock'
    fd = os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode());os.close(fd)
    state = dict(status='running', pid=os.getpid(), started_utc=utc(),
                 max_workers=plan['max_workers'], completed=[], failed=[])
    def save():
        state['updated_utc']=utc()
        tmp=OUT/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n')
        tmp.replace(OUT/'status.json')
    save()
    def run(job):
        name=f"d{job['d']}_s{job['seed']}"
        path=OUT/f'{name}.json'
        if path.exists():
            r=json.loads(path.read_text())
            if r['status']=='complete' and r['n_chains']==job['shots'] and r['seed']==job['seed']:
                return name,0,'already complete'
            return name,1,'Existing incomplete output; preserve for inspection, do not double count.'
        cmd=[sys.executable,str(ROOT/'manuscript/figures/scripts/run_clean_bulk_chain.py'),
             '--d',str(job['d']),'--shots',str(job['shots']),'--seed',str(job['seed']),
             '--out',str(path)]
        with (OUT/f'{name}.log').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            (OUT/f'{name}.pid').write_text(str(proc.pid)+'\n')
            rc=proc.wait()
        return name,rc,'finished'
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=plan['max_workers']) as pool:
            pending=[pool.submit(run,j) for j in plan['fixed_production_jobs']]
            for fut in concurrent.futures.as_completed(pending):
                name,rc,note=fut.result()
                state['completed' if rc==0 else 'failed'].append(dict(name=name,returncode=rc,note=note))
                print(utc(),name,rc,note,flush=True);save()
        if state['failed']:
            state['status']='failed'
        else:
            cmd=[sys.executable,str(ROOT/'manuscript/figures/scripts/plot_mbqc_clean_bulk_panel_b.py'),
                 '--run-dir',str(OUT),'--out-dir',str(ROOT/'manuscript/figures/candidates/mbqc_clean_bulk_panel_b_confirmation_20261026')]
            with (OUT/'plot.log').open('w') as log:
                result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            state['plot_returncode']=result.returncode
            state['status']='complete' if result.returncode==0 else 'plot_failed'
        state['finished_utc']=utc();save()
    finally:
        lock.unlink(missing_ok=True)

if __name__=='__main__':
    main()
