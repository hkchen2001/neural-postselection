"""Fixed-budget extension of the validated clean-bulk chain reference to p grid."""
from pathlib import Path
import concurrent.futures
import datetime
import hashlib
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'output/clean_bulk_p_grid_20261026'
WORKER=ROOT/'manuscript/figures/scripts/run_clean_bulk_chain.py'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plan_path=OUT/'production_plan.json'
    if plan_path.exists():
        raise FileExistsError('Existing plan: inspect results before any restart.')
    # Sizes chosen before observing new results; no stopping on failures.
    cells=[(9,.01,60_000_000,6),(7,.01,5_000_000,1),(5,.01,1_000_000,1),
           (9,.02,2_000_000,1),(7,.02,500_000,1),(5,.02,200_000,1),
           (9,.025,1_000_000,1),(7,.025,200_000,1),(5,.025,100_000,1)]
    jobs=[]
    for d,p,n,parts in cells:
        for i in range(parts):
            seed=261028001+len(jobs)
            name=f'd{d}_p{str(p).replace(".","p")}_s{seed}'
            jobs.append(dict(d=d,p=p,shots=n//parts,seed=seed,name=name))
    plan=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        fixed_production_jobs=jobs,max_workers=4,
        reused_p005_plan='output/clean_bulk_chain_confirmation_20261026/production_plan.json',
        worker_sha256=hashlib.sha256(WORKER.read_bytes()).hexdigest(),
        construction='Same ten-block 10d-round chain. Bulk data faults and ALL check-measurement faults zero; 11 boundary-data layers retain probability p.',
        decoder='Original full-chain nominal MWPM at each p=q=p_readout; unchanged between selected, unselected and ideal-resource controls at that p.',
        pooling='Sum independent fixed-budget counts within each (d,p); reuse only confirmation-plan p=.005 seeds. Never include pilot, smoke or decoder-challenge runs.')
    plan_path.write_text(json.dumps(plan,indent=2)+'\n')
    state=dict(status='running',completed=[],failed=[])
    def save():
        state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        tmp=OUT/'status.json.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(OUT/'status.json')
    def run(j):
        path=OUT/f"{j['name']}.json"
        assert not path.exists()
        cmd=[sys.executable,str(WORKER),'--d',str(j['d']),'--p',str(j['p']),
             '--shots',str(j['shots']),'--seed',str(j['seed']),'--out',str(path)]
        with (OUT/f"{j['name']}.log").open('w') as log:
            r=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        return j['name'],r.returncode
    save()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(run,j) for j in jobs]
        for f in concurrent.futures.as_completed(futures):
            name,rc=f.result();state['completed' if rc==0 else 'failed'].append(dict(name=name,returncode=rc))
            print(name,rc,flush=True);save()
    state['status']='complete' if not state['failed'] else 'failed';save()

if __name__=='__main__':main()
