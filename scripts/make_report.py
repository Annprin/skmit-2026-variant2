"""Generate figures and LaTeX tables from Polus measurements.

Small grids: sequential scaling and a separate OpenMP 80x80 comparison.
The final PDF is compiled from report/report.tex by scripts/build_report.sh.
"""
import base64
import csv
import html
import json
import math
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/polus-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'report'
GENERATED = OUT/'generated'
GENERATED.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'savefig.dpi': 180})
NAMES = {'seq': 'Последовательная', 'omp': 'OpenMP', 'mpi': 'MPI', 'hybrid': 'MPI + OpenMP'}


def read_results():
    rows = []
    for suite in ['main', 'appendix']:
        modes = ['seq','omp'] if suite == 'main' else list(NAMES)
        for mode in modes:
            for path in (ROOT/'results'/suite).glob(mode+'_*.json'):
                r = json.loads(path.read_text())
                assert r['converged'] and r['seconds'] > 0, path
                assert r.get('revision')=='review-20261128', path
                r['suite'] = suite
                rows.append(r)
    for r in rows:
        base = next(v for v in rows if v['mode']=='seq' and v['suite']==r['suite']
                    and v['m']==r['m'] and v['n']==r['n'])
        r['speedup'] = base['seconds']/r['seconds']
    rows.sort(key=lambda r: (r['suite'], r['m'], list(NAMES).index(r['mode']), r['ranks'], r['threads']))
    assert sum(r['suite']=='main' for r in rows) == 6
    assert sum(r['suite']=='appendix' for r in rows) == 26
    return rows


def grid(path):
    a = np.genfromtxt(path, delimiter=',', names=True)
    shape = (int(a['i'].max())+1, int(a['j'].max())+1)
    return {name: a[name].reshape(shape) for name in a.dtype.names}


def save_figure(fig, name):
    fig.savefig(OUT/(name+'.png'), bbox_inches='tight')
    fig.savefig(OUT/(name+'.pdf'), bbox_inches='tight')
    plt.close(fig)


def make_figures(rows):
    sequential = [r for r in rows if r['suite']=='main' and r['mode']=='seq']
    sizes = np.array([r['m'] for r in sequential])
    times = np.array([r['seconds'] for r in sequential])
    iterations = np.array([r['iterations'] for r in sequential])
    unknowns = (sizes-1)**2
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].loglog(sizes, times, 'o-', label='Измеренное время')
    axes[0].loglog(sizes, times[0]*(sizes/sizes[0])**2, '--', color='#8a929c', label='Ориентир M²')
    axes[0].loglog(sizes, times[0]*(sizes/sizes[0])**3, ':', color='#d07826', label='Ориентир M³')
    axes[0].set_xticks(sizes, labels=[str(n) for n in sizes])
    axes[0].set(xlabel='M = N', ylabel='Время решения, с', title='Последовательная программа')
    axes[0].legend(fontsize=8); axes[0].grid(alpha=.2, which='both')
    axes[1].plot(sizes, times/(iterations*unknowns)*1e9, 'o-', color='#087f8c')
    axes[1].set_xticks(sizes)
    axes[1].set(xlabel='M = N', ylabel='T / [K (M−1)(N−1)], нс', title='Время на неизвестное за итерацию')
    axes[1].grid(alpha=.2)
    fig.tight_layout(); save_figure(fig, 'sequential_scaling')

    triangle = np.array([[0, 0], [1, 0], [-1, 1], [0, 0]])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.add_patch(Polygon(triangle[:3], facecolor='#d9eff2', edgecolor='#087f8c', lw=2))
    for x in np.linspace(-1.25, 1.25, 21): ax.axvline(x, color='#dde1e5', lw=.35, zorder=0)
    for y in np.linspace(-.25, 1.25, 21): ax.axhline(y, color='#dde1e5', lw=.35, zorder=0)
    for point, label in zip(triangle[:3], ['A (0, 0)', 'B (1, 0)', 'C (−1, 1)']):
        ax.annotate(label, point, xytext=(4, 8), textcoords='offset points')
    ax.set(xlim=(-1.25, 1.25), ylim=(-.25, 1.25), xlabel='x', ylabel='y',
           title='Область варианта 2 и охватывающий прямоугольник Π')
    ax.set_aspect('equal'); save_figure(fig, 'domain')

    a = grid(ROOT/'results/appendix/solution800x1200.csv')
    fig = plt.figure(figsize=(12, 4.8))
    ax = fig.add_subplot(121)
    z = np.ma.masked_where(a['inside']==0, a['w'])
    image = ax.pcolormesh(a['x'], a['y'], z, cmap='viridis', shading='auto', rasterized=True)
    ax.plot(triangle[:, 0], triangle[:, 1], color='#162536', lw=1)
    ax.set(xlabel='x', ylabel='y', title='Приближённое решение внутри D')
    ax.set_aspect('equal'); fig.colorbar(image, ax=ax, shrink=.75, label='w(x,y)')
    ax = fig.add_subplot(122, projection='3d')
    zz = np.where(a['inside'], a['w'], np.nan)
    ax.plot_surface(a['x'][::5, ::5], a['y'][::5, ::5], zz[::5, ::5],
                    cmap='viridis', linewidth=0, antialiased=True)
    ax.set(xlabel='x', ylabel='y', zlabel='w', title='Сетка 800×1200')
    ax.view_init(elev=30, azim=-125); ax.set_xlim(-1.1, 1.1); ax.set_ylim(-.05, 1.05)
    fig.tight_layout(); save_figure(fig, 'solution')

    selected = [r for r in rows if r['suite']=='appendix']
    for mode in ['omp', 'mpi', 'hybrid']:
        fig, ax = plt.subplots(figsize=(7.3, 4.1))
        for m in [400, 800]:
            cases = [r for r in selected if r['mode']==mode and r['m']==m]
            x = [r['ranks']*r['threads'] for r in cases]
            line, = ax.plot(x, [r['speedup'] for r in cases], 'o-', label=f"{m}×{cases[0]['n']}")
            if mode=='hybrid':
                for r, xx in zip(cases, x):
                    first_point = m==400 and xx==min(x)
                    ax.annotate(f"{r['ranks']}×{r['threads']}", (xx, r['speedup']),
                                xytext=(-5, 8) if first_point else (0, -10 if m==400 else 10),
                                textcoords='offset points', ha='right' if first_point else 'center',
                                va='top' if m==400 and not first_point else 'bottom', fontsize=9,
                                color=line.get_color(), zorder=5,
                                bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1))
        if mode=='hybrid':
            ax.set_xticks([2, 4, 8, 16, 32])
            ax.set_xlim(0, 35)
            ax.set_ylim(0, 1.15*max(r['speedup'] for r in selected if r['mode']==mode))
        ax.axhline(1, color='#a1a7b0', lw=.7, ls='--')
        ax.set(title=NAMES[mode]+': измеренное ускорение', xlabel='Число процессов × потоков', ylabel='Tпосл / Tпар')
        ax.grid(alpha=.2); ax.legend()
        fig.tight_layout(); save_figure(fig, 'speedup_'+mode)

    exact = [json.loads((ROOT/f'results/main/manufactured_{m}.json').read_text()) for m in [20, 40, 80]]
    h = np.array([2.5/r['m'] for r in exact]); error = np.array([r['exact_error'] for r in exact])
    history = np.genfromtxt(ROOT/'results/main/history80.csv', delimiter=',', names=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].loglog(h, error, 'o-', label='Проверочная задача')
    axes[0].loglog(h, error[0]*(h/h[0])**2, '--', label='Ориентир h²')
    axes[0].set(xlabel='h', ylabel='max |w − sin(x+y)|', title='Проверка сгущением сетки')
    axes[0].legend(); axes[0].grid(alpha=.2, which='both')
    axes[1].semilogy(history['iteration'], history['update_norm'], label='Норма изменения')
    axes[1].axhline(1e-8, color='#c54b46', ls='--', label='δ = 10⁻⁸')
    axes[1].set(xlabel='Итерация', ylabel='Норма', title='PCG: основная задача 80×80')
    axes[1].legend(); axes[1].grid(alpha=.2)
    fig.tight_layout(); save_figure(fig, 'convergence')


def number(value, digits=6):
    return r'\num{'+f'{value:.{digits}f}'+'}'


def table(name, rows):
    (GENERATED/(name+'.tex')).write_text(''.join(' & '.join(str(v) for v in row)+r' \\'+'\n' for row in rows))


def make_tables(rows):
    small = [r for r in rows if r['suite']=='main' and r['mode']=='seq']
    omp80 = [r for r in rows if r['suite']=='main' and r['mode']=='omp']
    large = [r for r in rows if r['suite']=='appendix']
    table('sequential', [[f"${r['m']}\\times{r['n']}$", (r['m']-1)*(r['n']-1), r['iterations'],
                          number(r['seconds'],9), '--' if i==0 else number(r['seconds']/small[i-1]['seconds'],3)]
                         for i,r in enumerate(small)])
    baseline80=next(r for r in small if r['m']==80)
    table('omp80', [['Последовательная','---',baseline80['iterations'],number(baseline80['seconds'],9),number(1,3)]]+
          [['OpenMP',r['threads'],r['iterations'],number(r['seconds'],9),number(r['speedup'],3)] for r in omp80])
    table('baseline', [[f"${r['m']}\\times{r['n']}$", r['iterations'], number(r['seconds'])]
                       for r in large if r['mode']=='seq'])
    for mode in ['omp','mpi','hybrid']:
        cases = [r for r in large if r['mode']==mode]
        columns = []
        for r in cases:
            row = [f"${r['m']}\\times{r['n']}$"]
            if mode in ['mpi','hybrid']: row.append(r['ranks'])
            if mode in ['omp','hybrid']: row.append(r['threads'])
            row += [r['iterations'], number(r['seconds']), number(r['speedup'],3)]
            columns.append(row)
        table(mode, columns)
    table('topology', [[f"${r['m']}\\times{r['n']}$", r['ranks'], f"${r['px']}\\times{r['py']}$"]
                       for r in large if r['mode']=='mpi'])
    best_parallel = [min((r for r in large if r['m']==m and r['mode']==mode),
                         key=lambda r:r['seconds'])
                     for m in [400,800] for mode in ['omp','mpi','hybrid']]
    table('summary', [[f"${r['m']}\\times{r['n']}$", NAMES[r['mode']],
                       f"${r['ranks']}\\times{r['threads']}$", number(r['seconds']),
                       number(r['speedup'],3)] for r in best_parallel])
    manufactured = [json.loads((ROOT/f'results/main/manufactured_{m}.json').read_text()) for m in [20,40,80]]
    table('manufactured', [[f"${r['m']}\\times{r['n']}$", r'\num{'+f"{r['exact_error']:.6e}"+'}'] for r in manufactured])
    ratios = [small[i+1]['seconds']/small[i]['seconds'] for i in [0,1]]
    powers = [math.log(x,2) for x in ratios]
    normalized = [r['seconds']/((r['m']-1)*(r['n']-1)*r['iterations'])*1e9 for r in small]
    macros = {'TimeGrowthOne':f'{ratios[0]:.2f}','TimeGrowthTwo':f'{ratios[1]:.2f}',
              'EmpiricalPowerOne':f'{powers[0]:.2f}','EmpiricalPowerTwo':f'{powers[1]:.2f}',
              'CostPerUnknownMin':f'{min(normalized):.2f}','CostPerUnknownMax':f'{max(normalized):.2f}',
              'ResidualEighty':f"{small[-1]['relative_residual']:.6e}"}
    for r,label in zip(small,['Twenty','Forty','Eighty']):
        macros['SeqMilliseconds'+label]=f"{r['seconds']*1000:.6f}"
    for r,label in zip(omp80,['One','Four','Sixteen']):
        macros['OmpEightyMilliseconds'+label]=f"{r['seconds']*1000:.6f}"
        macros['OmpEightySpeedup'+label]=f"{r['speedup']:.3f}"
    four=next(r for r in omp80 if r['threads']==4)
    sixteen=next(r for r in omp80 if r['threads']==16)
    macros['OmpEightySixteenSlowdownPercent']=f"{100*(sixteen['seconds']/four['seconds']-1):.1f}"
    for m,label in [(400,'Small'),(800,'Large')]:
        cases=[r for r in large if r['mode']=='omp' and r['m']==m]
        best=min(cases,key=lambda r:r['seconds'])
        macros['BestOmpThreads'+label]=str(best['threads'])
        macros['BestOmpSpeedup'+label]=f"{best['speedup']:.3f}"
    diagnostic=json.loads((ROOT/'results/review_20261128/analysis.json').read_text())
    table('affinity', [[f"${r['m']}\\times{r['n']}$",r['threads'],number(r['cases']['legacy']['seconds']),
                       number(r['cases']['bound_legacy']['seconds']),number(r['cases']['balanced']['seconds'])]
                      for r in diagnostic['binding_cases']])
    table('kernels', [[f"${r['m']}\\times{r['n']}$",r['threads'],number(r['forkjoin_seconds']),
                      number(r['persistent_seconds'])] for r in diagnostic['kernel_cases']])
    table('spin', [[f"${r['m']}\\times{r['n']}$",r['threads'],number(r['seconds']['0']),
                   number(r['seconds']['1000']),number(r['seconds']['300000'])]
                  for r in diagnostic['spin_cases']])
    labels={'legacy':'Без закрепления','bound_legacy':'Старый список CPU','balanced':'Равномерный список CPU'}
    table('placement', [[labels[r['policy']],r['threads'],r['allowed_per_thread_max'],
                        r['max_allowed_smt_per_core'],r['max_threads_per_core_at_start'],r['migrations_observed']]
                       for r in diagnostic['placement']])
    finest=next(r for r in large if r['mode']=='seq' and r['m']==800)
    macros['ClippedCells']=str(finest['clipped_cells'])
    macros['TotalCells']=str((finest['m']-1)*(finest['n']-1))
    macros['ClippedPercent']=f"{100*finest['clipped_cells']/((finest['m']-1)*(finest['n']-1)):.3f}"
    macros['KernelCheckCount']=str(diagnostic['kernel_check_count'])
    bs = chr(92)
    (GENERATED/'metrics.tex').write_text(''.join(bs+'newcommand{'+bs+key+'}{'+bs+'num{'+value+'}}\n' for key,value in macros.items()))
    columns = ['suite','mode','m','n','ranks','threads','px','py','iterations','seconds','speedup',
               'tol','epsilon','update_norm','true_residual','relative_residual','restarts','area']
    with (OUT/'tables.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    return ratios


def make_html(rows):
    parts=['<h1>Задание 1. Вариант 2</h1><p>Основной отчёт подготовлен в LaTeX: '
           '<a href="report.pdf">PDF</a>, <a href="report.tex">исходник .tex</a>.</p>',
           '<h2>Последовательная программа: зависимость времени от размера сетки</h2>']
    def html_table(selected):
        return '<table><tr><th>Программа</th><th>M×N</th><th>MPI</th><th>OMP</th><th>Итерации</th><th>Время, с</th><th>Ускорение</th></tr>'+''.join(
            '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [NAMES[r['mode']],f"{r['m']}×{r['n']}",r['ranks'],r['threads'],r['iterations'],f"{r['seconds']:.9f}",'—' if r['suite']=='main' else f"{r['speedup']:.3f}"])+'</tr>' for r in selected)+'</table>'
    parts.append(html_table([r for r in rows if r['suite']=='main' and r['mode']=='seq']))
    parts.append('<img src="data:image/png;base64,'+base64.b64encode((OUT/'sequential_scaling.png').read_bytes()).decode()+'">')
    parts += ['<h2>OpenMP на сетке 80×80</h2>',html_table([r for r in rows if r['suite']=='main' and r['m']==80])]
    for mode in ['omp','mpi','hybrid']:
        parts += ['<h2>'+NAMES[mode]+': сетки из таблиц задания</h2>',
                  html_table([r for r in rows if r['suite']=='appendix' and r['mode'] in ['seq',mode]])]
    style='body{max-width:1000px;margin:40px auto;font:16px/1.5 system-ui;color:#203040}table{width:100%;border-collapse:collapse}th,td{border:1px solid #ddd;padding:8px;text-align:right}th{background:#e0f1f3}img{max-width:100%}'
    (OUT/'report.html').write_text('<!doctype html><html lang="ru"><meta charset="utf-8"><title>Вариант 2</title><style>'+style+'</style><body>'+''.join(parts)+'</body></html>')


def main():
    rows=read_results(); make_figures(rows); ratios=make_tables(rows); make_html(rows)
    print(json.dumps({'sequential_scaling_runs':3,'omp80_runs':3,'large_grid_runs':26,'report_runs':32,
                      'time_growth_factors':ratios,'latex':str(OUT/'report.tex')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
