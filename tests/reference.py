"""Independent sparse-direct verification of the sequential finite differences.

Run locally: python3 tests/reference.py. Requires numpy and scipy.
Geometry is integrated by horizontal slices, independently of C++ clipping.
"""
import csv
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[1]


def slice_area(x, y, hx, hy):
    x1, x2 = x - hx / 2, x + hx / 2
    y1, y2 = max(0, y - hy / 2), min(1, y + hy / 2)
    if y1 >= y2:
        return 0.0
    cuts = sorted({y1, y2, *[t for t in (-x1, -x2, (1-x1)/2, (1-x2)/2)
                            if y1 < t < y2]})

    def width(t):
        return max(0.0, min(x2, 1 - 2*t) - max(x1, -t))

    return sum((b-a)*(width(a)+width(b))/2 for a, b in zip(cuts, cuts[1:]))


def reference(m, n):
    hx, hy = 2.5/m, 1.5/n
    epsilon = max(hx, hy)**2
    count = (m-1)*(n-1)
    matrix = lil_matrix((count, count))
    rhs = np.zeros(count)
    area = 0
    for i in range(1, m):
        for j in range(1, n):
            k = (i-1)*(n-1) + j-1
            x, y = -1.25 + i*hx, -.25 + j*hy
            s = slice_area(x, y, hx, hy)
            area += s
            fraction = s/(hx*hy)
            matrix[k, k] = 2/hx**2 + 2/hy**2 + (1-fraction)/epsilon**2
            for di, dj, coeff in [(1, 0, -1/hx**2), (-1, 0, -1/hx**2),
                                  (0, 1, -1/hy**2), (0, -1, -1/hy**2)]:
                if 0 < i+di < m and 0 < j+dj < n:
                    matrix[k, (i+di-1)*(n-1)+j+dj-1] = coeff
            # Direct neighbour evaluation, independent of the trigonometric identity.
            g = math.sin(x+y)
            lap = (math.sin(x+hx+y)-2*g+math.sin(x-hx+y))/hx**2
            lap += (math.sin(x+y+hy)-2*g+math.sin(x+y-hy))/hy**2
            rhs[k] = fraction + lap
    assert abs(area-.5) < 1e-12, area
    return spsolve(matrix.tocsr(), rhs)


def main():
    errors = []
    with tempfile.TemporaryDirectory() as tmp:
        for m, n in [(12, 14), (20, 20), (23, 17), (9, 120), (120, 9)]:
            path = Path(tmp)/'solution.csv'
            process = subprocess.run([str(ROOT/'bin/poisson_seq'), '--m', str(m), '--n', str(n),
                                      '--tol', '1e-13', '--repeats', '1', '--solution', str(path)],
                                     check=True, capture_output=True, text=True)
            result = json.loads(process.stdout)
            with path.open() as f:
                rows = list(csv.DictReader(f))
            u = np.array([float(r['w'])-math.sin(float(r['x'])+float(r['y'])) for r in rows
                          if 0 < int(r['i']) < m and 0 < int(r['j']) < n])
            error = float(np.max(np.abs(u-reference(m, n))))
            assert error < 1e-10, error
            assert result['converged'] and result['update_norm'] < 1e-13
            assert abs(result['area']-.5) < 1e-12
            for r in rows:
                if int(r['i']) in (0, m) or int(r['j']) in (0, n):
                    assert abs(float(r['w'])-math.sin(float(r['x'])+float(r['y']))) < 1e-14
            errors.append({'m': m, 'n': n, 'max_error_vs_direct': error})
    print(json.dumps({'passed': True, 'tests': errors}, indent=2))


if __name__ == '__main__':
    main()
