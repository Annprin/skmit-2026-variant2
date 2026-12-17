"""Generate the CUDA supplement from validated rank records, including controls."""
from pathlib import Path
import csv
import json
import os
import math
os.environ.setdefault('MPLCONFIGDIR','/tmp/polus-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from cuda_data import ROOT,DATA,GRIDS,SMALL,CPU,GPU,PHASES,collect,load_case

OUT=ROOT/'report'
GEN=OUT/'generated'
LABEL={'seq':'Посл.','omp':'OMP 20','mpi':'MPI 20','hybrid':r'MPI $20\!\times\!8$','cuda':'GPU'}
def label(r):
    return 'GPU '+str(r['ranks']) if r['mode']=='cuda' else LABEL[r['mode']]
def number(x,dec=3):
    return r'\num{'+format(x,'.%df'%dec)+'}'
def fmt(x):
    if x==0: return '---'
    if x<0.00005: return r'$<0{,}00005$'
    return number(x,4)
def grid_name(g):
    return '$%d\\times%d$'%g[:2]
def group(rows,m):
    return [r for r in rows if r['m']==m]
def case(rows,m,mode,p=0):
    return next(r for r in group(rows,m) if r['mode']==mode and (not p or r['ranks']==p))
def tex_table(title,columns,lines,ref,small=False):
    spec='l'+'r'*(len(columns)-1)
    return ('\\begin{table}[H]\n\\centering\\'+('scriptsize' if small else 'small')+
            '\n\\setlength{\\tabcolsep}{'+('3.2' if small else '4.3')+'pt}\n'+
            r'\caption{'+title+'}\\label{tab:'+ref+'}\n'+
            r'\begin{tabular}{'+spec+'}\\toprule\n'+' & '.join(columns)+r' \\\midrule'+'\n'+
            '\n'.join(' & '.join(line)+r' \\' if isinstance(line,list) else line for line in lines)+
            '\n\\bottomrule\\end{tabular}\n\\end{table}\n')

def tables(rows):
    desc=[
        ('all','Полное время и время PCG в секундах. Ускорение $S$ и эффективность $E$ рассчитаны по полному времени. $S_K$ относится к PCG.',
         ['Вариант','$K$','$T$','$T_K$','$S$','$E$','$S_K$'],
         lambda r:[label(r),str(r['iterations']),number(r['total'],4),number(r['pcg_max'],4),
                   number(r['speedup']),number(r['efficiency']),number(r['pcg_speedup'])]),
        ('loops','Время вычислительных циклов на процессе с максимальным полным временем, с.',
         ['Вариант','Коэф.','Старт','$Ap$','$u,r,z$','$p$','Ред.','Контр. $Au$','Нормы'],
         lambda r:[label(r)]+[fmt(r[k]) for k in ('coeff','start','apply','update','direction','reduce','verify_apply','verify')]),
        ('comms','Инициализация, упаковка, обмены, копирование и завершение на том же процессе, с.',
         ['Вариант','Начало','Упак.','Слои','Суммы','H2D','D2H','Конец'],
         lambda r:[label(r)]+[fmt(r[k]) for k in ('init','pack','halo','global','h2d','d2h','finish')])]
    for key,title,columns,render in desc:
        lines=[]
        for i,grid in enumerate(GRIDS):
            if i: lines.append(r'\midrule')
            lines.append(r'\multicolumn{%d}{l}{%s, %s} \\'%(len(columns),grid_name(grid),
                ('до сходимости' if not grid[2] else 'фиксированное число шагов')))
            lines.extend(render(r) for r in group(rows,grid[0]))
        (GEN/('cuda_'+key+'.tex')).write_text(tex_table(title,columns,lines,'cuda-'+key, key!='all'))

def plots(rows,control):
    # Separate homogeneous CPU efficiency and heterogeneous CPU-to-GPU ratios.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    colors=['#316a90','#349893','#9668a5','#c07029']
    configs=CPU[1:]+GPU
    figures=[('speedup','speedup','Ускорение по полному времени','Tпосл / T'),
             ('efficiency','efficiency','Ускорение на единицу ресурса','S / q')]
    for file,metric,title,ylabel in figures:
        fig,axes=plt.subplots(1,2,figsize=(10,3.8))
        for ax,subset,labels in zip(axes,[configs[:2],configs[2:]],
                                    [['OpenMP 20','MPI 20'],['1 GPU','2 GPU']]):
            for i,grid in enumerate(GRIDS):
                vals=[]
                for mode,p,t in subset:
                    candidates=[r for r in group(rows,grid[0]) if r['mode']==mode and r['ranks']==p]
                    vals.append(candidates[0][metric] if candidates else np.nan)
                x=np.arange(len(subset))+(i-1.5)*.198
                ax.bar(x,vals,width=.182,color=colors[i],label='%d×%d'%grid[:2],zorder=3)
            ax.set_xticks(range(len(labels)),labels)
            ax.set_ylabel(ylabel)
            ax.set_axisbelow(True)
            ax.grid(axis='y',alpha=.25)
            ax.set_ylim(bottom=0)
        fig.suptitle(title,fontsize=12)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=9)
        fig.tight_layout(rect=(0,.10,1,.97),w_pad=2.2)
        for ext in ['png','pdf']: fig.savefig(OUT/('cuda_'+file+'.'+ext),dpi=185,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,2.65))
    for ax,metric,title in zip(axes,['speedup','efficiency'],['Ускорение на c2','Эффективность на c2']):
        vals=[r[metric] for r in control[1:]]
        bars=ax.bar(['OpenMP 20','MPI 20','MPI+OMP 20×8'],vals,color=colors[:3],width=.62)
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
        ax.set_ylim(0,1.25*max(vals))
        ax.set_title(title,fontsize=11)
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.25)
    fig.tight_layout(w_pad=2.5)
    for ext in ['png','pdf']: fig.savefig(OUT/('cuda_smt.'+ext),dpi=185,bbox_inches='tight')
    plt.close(fig)

def validate_table(rows,smalls,checks):
    cases=[]
    for c in checks['fields']:
        m,p=c['m'],c['gpus']
        r=case(smalls,m,'cuda',p)
        cases.append([grid_name((m,c['n'])),str(p),str(r['iterations']),
                      number(r['total'],4),r'\num{%.3e}'%c['max_difference'],
                      r'\num{%.3e}'%r['relative_residual']])
    (GEN/'cuda_checks.tex').write_text(tex_table('Проверочные расчёты на GPU с записью всего поля. Разность вычислена относительно последовательного решения.',
        ['Сетка','GPU','$K$','$T$, с',r'$\max |w_{GPU}-w_{seq}|$',r'$\|b-Au\|/\|b\|$'],cases,'cuda-checks'))
    lines=[]
    for g in GRIDS:
        for r in group(rows,g[0]):
            if r['mode']!='cuda': continue
            lines.append([grid_name(g),str(r['ranks']),number(r['mem_pct'],2),
                          r'\num{%.3e}'%r['update_norm'],r'\num{%.3e}'%r['relative_residual'],
                          r'\num{%.2e}'%r['checksum_diff']])
    (GEN/'cuda_memory.tex').write_text(tex_table('Занятая доля памяти одной карты, норма последнего шага, относительная невязка и модуль разности контрольных сумм с последовательной версией.',
        ['Сетка','GPU',r'Память, \%',r'$\|\Delta u\|_E$',r'$\|r\|/\|b\|$',r'$|\Delta C|$'],lines,'cuda-memory'))

def interpret(rows,checks):
    def host(name):
        return (DATA / (name+'.environment.txt')).read_text().splitlines()[0].split('.')[0].replace('polus-','').replace('-ib','')
    node=host('node')
    (GEN/'cuda_hosts.tex').write_text(
        f'Последовательный, OpenMP-, MPI- и GPU-варианты работали на одном выделенном узле {node} с двумя Tesla P100-SXM2 по 16~Гбайт. '
        'Оба ускорителя работали в эксклюзивном режиме. Для двух процессов MPI+CUDA использовано размещение по одному процессу на сокет. '
        'В отдельном опыте на c2 исследована конфигурация из 20 процессов по восемь потоков при включённом SMT8.\n')
    lines=[]
    for g in GRIDS[:-1]:
        a=case(rows,g[0],'cuda',1)
        b=case(rows,g[0],'cuda',2)
        lines.append([grid_name(g),number(a['total'],4),number(b['total'],4),number(a['total']/b['total']),
                      number(a['total']/(2*b['total'])),number(b['halo']+b['global'],4)])
    (GEN/'cuda_scale.tex').write_text(tex_table(
        'Переход с одной карты на две. Последний столбец показывает время вызовов MPI для слоёв и глобальных редукций на двух картах.',
        ['Сетка','$T_1$, с','$T_2$, с','$T_1/T_2$',r'$E_{1\to2}$','MPI, с'],lines,'cuda-scale'))
    ctrl=[]
    for g in GRIDS:
        for c in (GPU if g[0]!=16800 else GPU[1:]):
            old=load_case(g,c,ROOT/'results/cuda_shared')
            new=case(rows,g[0],'cuda',c[1])
            assert old['iterations']==new['iterations'] and math.isclose(old['checksum'],new['checksum'],abs_tol=1e-12)
            ctrl.append([grid_name(g),str(c[1]),number(old['total'],4),number(new['total'],4),
                         number(old['pcg_max'],4),number(new['pcg_max'],4)])
    (GEN/'cuda_control.tex').write_text(tex_table(
        'Контрольный и основной запуски на GPU. Указано полное время $T$ и время решателя $T_K$, с.',
        ['Сетка','GPU',r'$T_{\text{контр}}$',r'$T_{\text{осн}}$',r'$T_{K,\text{контр}}$',r'$T_{K,\text{осн}}$'],ctrl,'cuda-control'))
    delta=max(x['max_difference'] for x in checks['fields'])
    err=max(x.get('manufactured_error',0) for x in checks['fields'])
    direct=max(x.get('direct_error',0) for x in checks['fields'])
    (GEN/'cuda_accuracy.tex').write_text(
        r'Максимальная поузловая разность с последовательной версией составила \num{%.3e}. '
        r'При $\delta=10^{-8}$ на $81\times83$ максимум разности с прямым решением '
        r'той же разностной системы в SciPy составил \num{%.3e}. Это сравнение учитывает и ошибку остановки PCG. '
        r'В проверочной задаче отклонение от $\sin(x+y)$ равно \num{%.3e}. '
        r'Во всей декабрьской серии на четырёх расчётных сетках максимальные абсолютные '
        r'разности контрольных сумм и относительных невязок с последовательной версией составили '
        r'\num{%.3e} и \num{%.3e} соответственно.'%(delta,direct,err,checks['max_checksum_diff'],checks['max_residual_diff']))

    # Separate numerical performance from cold start and transfer costs.
    def best_cpu(m):
        return min((case(rows,m,mode) for mode in ('mpi','omp')),key=lambda r:r['total'])
    def best_gpu(m):
        return min((r for r in group(rows,m) if r['mode']=='cuda'),key=lambda r:r['total'])
    def show(m):
        cpu=best_cpu(m)
        gpu=best_gpu(m)
        q=gpu['ranks']
        which='одной карте' if q==1 else 'двух картах'
        return (f'На сетке {grid_name((m,cpu["n"]))} лучший результат MPI+CUDA получен на {which} '
                f'и составил {number(gpu["total"],4)}~с. Минимальное время среди MPI и OpenMP '
                f'равно {number(cpu["total"],4)}~с ({label(cpu)}). ')
    a=case(rows,800,'cuda',1)
    b=case(rows,800,'cuda',2)
    large=case(rows,12000,'cuda',1)
    pair=case(rows,12000,'cuda',2)
    largest=case(rows,16800,'cuda',2)
    text=show(800)+show(1600)
    text+=(r'При $800\times1200$ на инициализацию и завершение на одной карте пришлось '
           +number(100*(a['init']+a['finish'])/a['total'],1)+r'\% полного времени. Эти затраты почти не зависят '
           r'от числа итераций и заметны при коротком решении. ')
    text+=(r'На $12000\times19200$ матрично-векторный цикл, обновление $u,r,z$ '
           r'и пересчёт $p$ вместе заняли '+number(large['apply']+large['update']+large['direction'])+
           r'~с на одной карте. Многократный проход по восьми массивам при малом числе '
           r'операций на элемент делает важной пропускную способность памяти.')
    (GEN/'cuda_interpretation.tex').write_text(text+'\n')
    text=(r'При переходе на две карты объём локальной работы примерно вдвое меньше. '
          r'На каждой итерации добавляются обмен слоем и две глобальные редукции. '
          r'На $800\times1200$ вызовы MPI занимают '+number(100*(b['halo']+b['global'])/b['total'],1)+
          r'\% полного времени двух процессов, а на $12000\times19200$ --- '+
          number(100*(pair['halo']+pair['global'])/pair['total'],1)+
          r'\% времени самого медленного процесса. '
          r'На большей сетке копирование с GPU на CPU, включая возврат решения, заняло '+
          number(pair['d2h'])+r'~с. Эти расходы и инициализация устройств ограничивают выигрыш от второй карты.')
    mpi=case(rows,12000,'mpi')
    text+=(r' Для сравнения, на $12000\times19200$ у 20 процессов MPI цикл обновления '
          r'$u,r,z$ занял '+number(mpi['update'])+r'~с, тогда как на обмены слоями '
          r'и глобальные операции вместе ушло '+number(mpi['halo']+mpi['global'])+
          r'~с. Основной вклад в это время внесли локальные вычисления.')
    (GEN/'cuda_scaling_text.tex').write_text(text+'\n')
    text=(r'\subsection*{Результаты этапа MPI+CUDA}'+'\n'+
          r'В декабрьской серии на основной задаче все варианты достигли заданного '
          r'критерия за '+str(a['iterations'])+r' итераций на $800\times1200$ и за '+
          str(case(rows,1600,'cuda',1)['iterations'])+r' на $1600\times2400$. '
          r'Максимальная разность полей CPU и GPU в двух поузловых проверках равна '
          r'\num{%.3e}.'%delta+'\n\n'+
          r'На $12000\times19200$ за 32 шага последовательная программа затратила '+
          number(case(rows,12000,'seq')['total'])+r'~с, одна карта --- '+number(large['total'])+
          r'~с, две карты --- '+number(pair['total'])+r'~с. Ускорения относительно последовательного '
          r'запуска составили '+number(large['speedup'],2)+' и '+number(pair['speedup'],2)+
          r' соответственно. '+show(16800)+
          r'На этой сетке после 16 шагов ускорение двух карт относительно последовательной версии составило '+
          number(largest['speedup'],2)+r'. Относительно лучшей из версий MPI и OpenMP две карты ускорили '
          r'выполнение на $12000\times19200$ в '+number(best_cpu(12000)['total']/pair['total'],2)+
          r' раза, на $16800\times27000$ --- в '+number(best_cpu(16800)['total']/largest['total'],2)+
          r' раза. Эти два опыта измеряют стоимость фиксированного объёма работы. ' 
          r'Точность окончательного решения по ним не оценивалась.')
    (GEN/'cuda_conclusion.tex').write_text(text+'\n')

def smt_tables(control,rows):
    lines=[[label(r),number(r['total'],4),number(r['pcg_max'],4),number(r['speedup']),number(r['efficiency'])] for r in control]
    text=tex_table(r'Контрольная серия на c2, $800\times1200$, 727 итераций. Времена в секундах. База для $S$ и $E$ взята на c2.',
        ['Программа','$T$','$T_K$','$S$','$E$'],lines,'smt-summary')
    for key,caption,cols,keys in [
        ('cycles','Время вычислительных циклов на c2, с.',
         ['Коэф.','Старт','$Ap$','$u,r,z$','$p$','Контр. $Au$','Нормы'],
         ['coeff','start','apply','update','direction','verify_apply','verify']),
        ('mpi','Время инициализации, коммуникаций и завершения на c2, с.',
         ['Начало','Упак.','Слои','Суммы','Конец'],['init','pack','halo','global','finish'])]:
        text+=tex_table(caption,['Программа']+cols,[[label(r)]+[fmt(r[k]) for k in keys] for r in control],'smt-'+key,True)
    text+=r"""\begin{figure}[H]
\centering\includegraphics[width=.95\textwidth]{cuda_smt.pdf}
\caption{Контрольное сравнение на c2. При $20\times8$ эффективность рассчитана на 160 потоков.}
\end{figure}
"""
    text+=('На c2 последовательное решение заняло '+number(control[0]['total'])+
           '~с, на c4 --- '+number(case(rows,800,'seq')['total'])+
           r'~с. Поэтому сравнение между узлами не использовано для расчёта ускорения. '
           r'По измерениям нельзя однозначно установить причину различия. '
           r'На c2 переход от MPI к MPI+OpenMP изменил полное время с '+
           number(control[2]['total'])+' до '+number(control[3]['total'])+
           r'~с. При восьми потоках на ядро ресурсы ядра остаются общими. '
           r'Увеличение числа потоков в восемь раз не даёт пропорционального выигрыша.')
    (GEN/'cuda_smt.tex').write_text(text+'\n')

def main():
    rows=collect()
    smalls=collect(SMALL)
    checks=json.loads((DATA/'validation.json').read_text())
    assert checks['passed']
    interpret(rows,checks)
    tables(rows)
    control=collect(GRIDS[:1],control=True)
    smt_tables(control,rows)
    plots(rows,control)
    validate_table(rows,smalls,checks)
    with (OUT/'cuda_tables.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows+smalls)
    with (OUT/'cuda_c2_control.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(control[0]))
        writer.writeheader()
        writer.writerows(control)
    for r in rows:
        print(r['m'],label(r),*(round(r[k],4) for k in ('total','pcg_max','speedup','efficiency','pcg_speedup')))
if __name__=='__main__': main()
