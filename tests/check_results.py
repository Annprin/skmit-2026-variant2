"""Check real Polus runs, including solution equivalence and MPI partitions."""
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_json(path):
    with path.open() as stream:
        return json.load(stream)


def load_grid(path):
    with path.open() as f:
        return [float(r['w']) for r in csv.DictReader(f)]


def main():
    checks = []
    main_dir = ROOT/'results/main'
    baseline = load_grid(main_dir/'seq_80x80_p1_t1.csv')
    results = []
    for suite in ['main', 'appendix']:
        folder = ROOT/'results'/suite
        for pattern in ['seq_*.json', 'omp_*.json', 'mpi_*.json', 'hybrid_*.json']:
            for path in sorted(folder.glob(pattern)):
                r = load_json(path)
                assert r.get('revision')=='review-20261128', path
                assert r['converged'], path
                assert r['iterations'] <= (r['m']-1)*(r['n']-1), path
                assert r['update_norm'] < r['tol'], path
                assert math.isfinite(r['true_residual']) and r['seconds'] > 0, path
                assert abs(r['area']-.5) < 1e-10, (path, r['area'])
                xcounts = [r['m']//r['px'] + (i < r['m']%r['px']) + 1 for i in range(r['px'])]
                ycounts = [r['n']//r['py'] + (i < r['n']%r['py']) + 1 for i in range(r['py'])]
                assert max(xcounts)-min(xcounts) <= 1
                assert max(ycounts)-min(ycounts) <= 1
                if r['mode'] in ['mpi','hybrid']:
                    assert min(xcounts)/max(ycounts) >= .5
                    assert max(xcounts)/min(ycounts) <= 2
                occupied=set()
                for rank in range(r['ranks']):
                    trace=path.parent/'placements'/(path.stem+'.rank%d.csv'%rank)
                    host_path=path.parent/'placements'/(path.stem+'.rank%d.host.json'%rank)
                    host=load_json(host_path)
                    with trace.open() as stream: placement=list(csv.DictReader(stream))
                    assert len(placement)==r['threads'],(path,rank)
                    assert set(int(row['cpu_start']) for row in placement)==set(host['selected_cpus'])
                    for row in placement:
                        assert row['allowed_count']=='1' and row['cpu_start']==row['cpu_end'],(path,row)
                        key=(host['host'],row['cpu_start'])
                        assert key not in occupied,(path,key)
                        occupied.add(key)
                if suite == 'main' and r['m'] == 80 and r['n'] == 80:
                    values = load_grid(path.with_suffix('.csv'))
                    error = max(abs(a-b) for a, b in zip(baseline, values))
                    assert len(values) == len(baseline)
                    assert error < 1e-7, (path, error)
                    checks.append({'test': 'parallel_vs_seq', 'case': path.stem, 'max_error': error})
                r['suite'] = suite
                results.append(r)
    sequential_runs = [r for r in results if r['suite']=='main' and r['mode']=='seq']
    supplementary_runs = [r for r in results if r['suite']=='main' and r['mode']!='seq']
    assert len(sequential_runs) == 3
    assert {(r['m'],r['n']) for r in sequential_runs} == {(20,20),(40,40),(80,80)}
    assert {(r['m'],r['n'],r['threads']) for r in supplementary_runs} == {(80,80,1),(80,80,4),(80,80,16)}
    uneven = load_grid(main_dir/'uneven_p1.csv')
    for p in [2, 4]:
        values = load_grid(main_dir/('uneven_p%d.csv' % p))
        error = max(abs(a-b) for a, b in zip(uneven, values))
        assert len(values) == len(uneven) and error < 1e-8
        checks.append({'test': 'uneven_mpi_vs_1rank', 'ranks': p, 'max_error': error})
    manufactured = [load_json(main_dir/('manufactured_%d.json' % n)) for n in [20, 40, 80]]
    assert all(r['converged'] for r in manufactured)
    for a, b in zip(manufactured, manufactured[1:]):
        assert b['exact_error'] < a['exact_error']/2
    checks.append({'test': 'manufactured_convergence', 'errors': [r['exact_error'] for r in manufactured]})
    for r in results:
        if r['mode'] != 'seq':
            seq = next(v for v in results if v['mode']=='seq' and v['suite']==r['suite']
                       and v['m']==r['m'] and v['n']==r['n'])
            error = abs(r['checksum']-seq['checksum'])
            assert error < 1e-7, (r, error)
    appendix_count = sum(r['suite']=='appendix' for r in results)
    summary = {'passed': True, 'main_runs': len(sequential_runs), 'appendix_runs': appendix_count,
               'report_runs': len(sequential_runs)+len(supplementary_runs)+appendix_count,
               'omp80_runs':len(supplementary_runs),
               'appendix_complete': appendix_count == 26, 'checks': checks}
    destination = ROOT/'results/validation.json'
    with destination.open('w') as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
