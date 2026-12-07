"""Exercise the original generators and trainers on small simulated datasets."""
from pathlib import Path
import subprocess,os,json,sys,time,argparse
parser=argparse.ArgumentParser(description="Small CPU integration check: simulate data, train briefly, and validate the data/training interfaces. Not a paper-scale training run.")
parser.add_argument('--output',type=Path,default=Path('outputs/smoke'))
parser.add_argument('--resume',action='store_true')
a=parser.parse_args()
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'code/research'
OUT=a.output.resolve()
if (OUT/'results.json').exists() and not a.resume:
    parser.error('Output already contains a run; choose a new directory or use --resume.')
OUT.mkdir(parents=True,exist_ok=True)
PY=sys.executable
ENV={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','MPLCONFIGDIR':'/tmp/np-mpl'}
records=json.loads((OUT/'results.json').read_text()) if (OUT/'results.json').exists() else []
def run(name,args,extra=None):
 if any(r['step']==name and r['returncode']==0 for r in records):return True
 t=time.time();p=subprocess.run([PY,*map(str,args)],cwd=ROOT,env={**ENV,**(extra or {})},capture_output=True,text=True,timeout=180)
 (OUT/(name+'.log')).write_text(p.stdout+'\n'+p.stderr)
 records.append({'step':name,'command':[PY,*map(str,args)],'returncode':p.returncode,'seconds':round(time.time()-t,2)})
 (OUT/'results.json').write_text(json.dumps(records,indent=2)+'\n')
 print(name,p.returncode,flush=True)
 if p.returncode: print((p.stdout+'\n'+p.stderr)[-2500:],flush=True);return False
 return True
for seed in range(1,5):
 if not run('bell_generate_'+str(seed),[SRC/'logical_bell_stim/offline/generate_offline_data.py','-d','5','--p-bell','.1','-q','.1','--shots','32','--frame-probs','1,0,0,0','--seed',seed,'--output-dir',OUT/'bell_raw']):sys.exit(1)
files=sorted((OUT/'bell_raw').glob('*.npz'))
common=['--epochs','1','--batch-size','8','--hidden-channels','128','--depth','6','--head-hidden-layers','2','--head-hidden-channels','256','--head-norm','--device','cpu','--amp','off','--num-workers','0']
if not run('bell_reference_train',[SRC/'logical_bell_stim/offline/train.py',files[0],'--val-data',files[1],'--input-repr','even2','--output',OUT/'bell_reference.pt',*common]):sys.exit(1)
if not run('bell_relabel',[SRC/'logical_bell_stim/online/generate_online_data.py',OUT/'bell_reference.pt',*files[2:],'--output-dir',OUT/'bell_labeled','--device','cpu','--batch-size','8']):sys.exit(1)
if not run('bell_online_train',[SRC/'logical_bell_stim/online/train.py',str(OUT/'bell_labeled/*.npz'),'--output',OUT/'bell_online.pt',*common]):sys.exit(1)
if not run('bell_d_round_generate',[SRC/'logical_bell_stim/bell3d/generate_online_data.py','-d','5','--shots','32','--shots-per-file','16','--batch-size','16','--output-dir',OUT/'bell3d_raw']):sys.exit(1)
if not run('bell_d_round_train',[SRC/'logical_bell_stim/bell3d/train.py',*[str(p) for p in sorted((OUT/'bell3d_raw').rglob('*.npz'))],'--output',OUT/'bell3d.pt','--epochs','1','--batch-size','4','--device','cpu','--amp','off','--num-workers','0']):sys.exit(1)
for ro in ['0.025','0.0']:
 tag='noisy' if float(ro) else 'perfect';data=OUT/('mbqc_'+tag)
 if not run('mbqc_'+tag+'_generate',[SRC/'20260824/gen_dataset.py',data,'--distances','5','--shots','128','--shots-per-part','64','--workers','1','-p','.025','-q','.025','--p-readout',ro]):sys.exit(1)
 if not run('mbqc_'+tag+'_train',[SRC/'20260824/train_attn.py',str(data/'*.npz'),'--output',OUT/('mbqc_'+tag+'.pt'),'--arch','st_attn','--n-heads','6','--head-hidden','192','--epochs','1','--batch-size','8','--balanced-bce','--drop-initial-layer','--drop-final-layer','--device','cpu','--amp','off','--num-workers','0']):sys.exit(1)
for ro in ['0.025','0.0']:
 tag='noisy' if float(ro) else 'perfect';cell=OUT/('collect_'+tag);data=OUT/('mixed_'+tag)
 if not run('film_'+tag+'_collect',[SRC/'stratified_data/collect_labeled.py','--d','5','--p','.025','--ro',ro,'--n-correct','32','--n-wrong','8','--shots','4096','--batch','256','--seed','201','--out',cell/'task_201.npz']):sys.exit(1)
 if not run('film_'+tag+'_merge',[SRC/'stratified_data/merge_labeled.py','--cell-dir',cell,'--out-dir',data,'--shard-shots','20']):sys.exit(1)
 if not run('film_'+tag+'_train',[SRC/'mixing-p-training/train_film.py','--d','5','--data-dir',data,'--p-train','.025','--init-ckpt',OUT/('mbqc_'+tag+'.pt'),'--output',OUT/('film_'+tag+'.pt'),'--epochs','1','--batch-per-cell','4','--max-steps','1','--val-max-batches','1','--device','cpu','--amp','off']):sys.exit(1)
print('All data-generation/training smoke stages passed.',flush=True)
