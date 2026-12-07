"""Direct full-chain Monte Carlo: fault-free blocks, original noisy boundaries.

Keep the nominal full-chain MWPM decoder. Remove all MPP measurement faults
and all interior data faults from the physical circuit; retain initial data,
nine seam-data layers, and final readout data errors at p. Fixed shot budget.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/qec_matplotlib')
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
import stim
import pymatching
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[3]
REPO = ROOT/'EA_partial_gap_estimation'
SOURCE = REPO/'20260824/build_circuit.py'
sys.path.insert(0, str(REPO/'logical_0_preparation'))
spec = importlib.util.spec_from_file_location('clean_bulk_upstream', SOURCE)
bc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bc)

def circuits(d, p):
    nominal = bc.build_circuit(d, rounds=10*d, p=p, q=p, p_readout=p)
    clean = stim.Circuit()
    layer = 0
    kept = []
    for inst in nominal:
        if inst.name == 'X_ERROR':
            if layer % d == 0:
                clean.append(inst)
                kept.append(layer)
            layer += 1
        elif inst.name == 'MPP':
            clean.append('MPP', inst.targets_copy(), 0.)
        else:
            clean.append(inst)
    assert layer == 10*d+1
    assert kept == list(range(0, 10*d+1, d))
    assert nominal.num_detectors == clean.num_detectors == (10*d+1)*d*(d-1)
    return nominal, clean, kept

def validate(d, p, nominal, clean, kept):
    """Check every DEM fault against the original spatial geometry, not samples."""
    checks, support, nc = bc.code_layout(d)
    expected = {}
    for layer in kept:
        for qi, cs in enumerate(checks):
            ds = tuple(sorted(layer*nc+c for c in cs))
            expected[(ds, qi in support)] = p
    found = {}
    for inst in clean.detector_error_model().flattened():
        if inst.type != 'error':
            continue
        ds = tuple(sorted(t.val for t in inst.targets_copy() if t.is_relative_detector_id()))
        ls = tuple(t.val for t in inst.targets_copy() if t.is_logical_observable_id())
        assert ls in ((), (0,))
        key = (ds, bool(ls))
        assert key not in found
        found[key] = inst.args_copy()[0]
    assert found.keys() == expected.keys()
    assert all(abs(found[k]-v)<1e-12 for k,v in expected.items())
    matcher = pymatching.Matching.from_detector_error_model(nominal.detector_error_model())
    # Every single retained physical fault must be corrected by the SAME nominal decoder.
    det = np.zeros((len(found), nominal.num_detectors), dtype=np.uint8)
    obs = np.zeros(len(found), dtype=np.uint8)
    for i, (ds, logical) in enumerate(found):
        det[i, list(ds)] = 1
        obs[i] = logical
    pred = matcher.decode_batch(np.packbits(det, axis=1, bitorder='little'),
                                bit_packed_shots=True)[:,0]
    assert np.array_equal(pred, obs)
    return matcher, dict(retained_fault_mechanisms=len(found),
        single_faults_tested=len(found), single_fault_failures=0,
        dem_geometry_exact=True, noisy_detector_layers=kept,
        visible_layers_have_no_fault_support=True)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--d', type=int, required=True)
    ap.add_argument('--p', type=float, default=.005)
    ap.add_argument('--shots', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--batch', type=int, default=8192)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    nominal, clean, kept = circuits(args.d, args.p)
    matcher, checks = validate(args.d, args.p, nominal, clean, kept)
    sampler = clean.compile_detector_sampler(seed=args.seed)
    started = time.monotonic()
    n = w = 0
    last = started
    def save(status):
        lo = 0. if w == 0 else float(beta.ppf(.025, w, n-w+1))
        hi = 1. if w == n else float(beta.ppf(.975, w+1, n-w))
        record = dict(d=args.d, p=args.p, rounds=10*args.d, n_blocks=10,
            n_chains=n, n_wrong=w, chain_ler=w/n if n else None,
            low95=lo, high95=hi, seed=args.seed, fixed_shots=args.shots,
            status=status, seconds=time.monotonic()-started, validation=checks,
            noise='all block-internal data faults and ALL check-measurement faults removed; initial plus nine seam data layers and final readout data errors retained at p',
            decoder='unchanged nominal full-chain MWPM: p=q=p_readout=p',
            uncertainty='95% Clopper-Pearson; fixed predetermined shot count',
            versions=dict(stim=stim.__version__, pymatching=pymatching.__version__,numpy=np.__version__),
            source_sha256={str(s.relative_to(ROOT)):hashlib.sha256(s.read_bytes()).hexdigest()
                for s in (Path(__file__), SOURCE, REPO/'logical_0_preparation/logical_zero_surface_code.py')},
            nominal_dem_sha256=hashlib.sha256(str(nominal.detector_error_model()).encode()).hexdigest(),
            clean_circuit_sha256=hashlib.sha256(str(clean).encode()).hexdigest())
        tmp=args.out.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(record, indent=2)+'\n')
        tmp.replace(args.out)
    while n < args.shots:
        take = min(args.batch, args.shots-n)
        det, obs = sampler.sample(take, separate_observables=True, bit_packed=True)
        pred = matcher.decode_batch(det, bit_packed_shots=True, bit_packed_predictions=True)
        w += int(np.count_nonzero(pred[:,0] != obs[:,0]))
        n += take
        now = time.monotonic()
        if now-last > 25 or n == args.shots:
            save('complete' if n == args.shots else 'running')
            print(json.dumps(dict(d=args.d,n=n,w=w,seconds=now-started,
                                  chains_per_second=n/(now-started))),flush=True)
            last=now
    clean.to_file(args.out.with_suffix('.stim'))

if __name__ == '__main__':
    main()
