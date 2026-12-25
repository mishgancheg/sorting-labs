"""Повтор измерений для НИР. Требуется исходный проект sorting-labs."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from math import log2, isclose
from dataclasses import replace
from itertools import product, groupby
from random import Random
from statistics import mean
from collections import Counter, defaultdict
from unittest.mock import patch

if not __debug__:
    raise RuntimeError("Нужны активные проверки. Уберите -O и PYTHONOPTIMIZE.")
cli = argparse.ArgumentParser()
cli.add_argument("--project", required=True, type=Path)
cli.add_argument("--out", required=True, type=Path)
cli.add_argument("--full", action="store_true")
args = cli.parse_args()
root = args.project.resolve()
out = args.out.resolve()
if not (root/"src/sorting_lab").is_dir():
    raise FileNotFoundError("Укажите корень sorting-labs с папкой src")
if out.exists() and any(out.iterdir()):
    raise FileExistsError("Для прогона выберите новый пустой каталог")
out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/"src"))
import sorting_lab
from sorting_lab import get_algorithm
from sorting_lab.bench.metrics import measure
from sorting_lab.datasets.generators import GENERATORS
from sorting_lab.datasets.measures import measure_presortedness
from sorting_lab.algorithms.introsort import Introsort
from sorting_lab.algorithms.powersort import Powersort
from sorting_lab.algorithms import timsort as tim, powersort as power
from sorting_lab.base import default_compare
assert Path(sorting_lab.__file__).resolve().is_relative_to(root/"src")

def write(file, rows):
    with (out/(file+".csv")).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def check_source():
    src=root/"results/scaling.csv"
    with src.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    names="adaptive_heapsort bitonic_sort heapsort introsort merge_sort pdqsort powersort smoothsort splitsort timsort".split()
    ds="random_uniform sorted_ascending zigzag organpipe runs_geometric median3_killer".split()
    sizes=[500*2**j for j in range(8)]+[40000]
    assert len(rows)==540
    assert {(d["algorithm"],d["dataset"],int(d["n"])) for d in rows}==set(product(names,ds,sizes))
    for d in rows:
        n=int(d["n"])
        q=int(d["comparisons"])/(n*log2(n))
        assert isclose(q,float(d["comparisons_per_nlogn"]),rel_tol=1e-10)
    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(python=platform.python_version(),platform=platform.platform(),
                  scaling_sha256=digest(src),full=args.full,
                  modules={p.relative_to(root).as_posix():digest(p)
                           for p in sorted((root/"src/sorting_lab").rglob("*.py"))})
    (out/"environment.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print("Контроль исходных данных",manifest["scaling_sha256"],flush=True)

def run(name,x):
    r=measure(get_algorithm(name),x)
    assert r.correct
    return r

def network(n):
    k=(n-1).bit_length()
    return n-1+(1<<k)*k*(k+1)//4

def merge_max(n):
    w,total=1,0
    while w<n:
        q,r=divmod(n,2*w)
        total+=q*(2*w-1)+(r-1 if r>w else 0)
        w*=2
    return total

def verify_scaling():
    with open(root/'results/scaling.csv',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
    measured,properties=[],[]
    for (g,n),group in groupby(sorted(rows,key=lambda d:(d["dataset"],int(d["n"]))),lambda d:(d['dataset'],int(d['n']))):
        x=GENERATORS[g](n,seed=42)
        properties.append(dict(dataset=g,distinct=len(set(x)),**measure_presortedness(x)))
        for d in group:
            name=d['algorithm']
            r=run(name,x)
            if name=='bitonic_sort': assert r.comparisons==network(n)
            if name=='merge_sort': assert r.comparisons<=merge_max(n)
            matches=(r.comparisons,r.moves)==(int(d['comparisons']),int(d['moves']))
            measured.append(dict(dataset=g,n=n,algorithm=name,C=r.comparisons,W=r.moves,matches=matches,correct=r.correct))
            if not matches: print(g,n,name,r.comparisons,d['comparisons'],flush=True)
        print(g,n,flush=True)
    write('repeated',measured)
    write('properties',properties)
    assert len(measured)==540 and all(r['matches'] for r in measured)

class Traced(Introsort):
    """Учитываем сравнения по этапам, не меняя основной цикл алгоритма."""
    def __init__(self):
        super().__init__()
        self.count=defaultdict(int)
        self.sizes=[]
        def meter(f,label):
            def inner(*args):
                comparator=args[-1]
                before=comparator.comparisons
                if label=='heap': self.sizes.append(args[2]-args[1])
                result=f(*args)
                self.count[label]+=comparator.comparisons-before
                return result
            return inner
        self._median_of_three=meter(self._median_of_three,'median')
        self._partition=meter(self._partition,'partition')
        self._insertion_sort=meter(self._insertion_sort,'insertion')
        self._heapsort.sort_range=meter(self._heapsort.sort_range,'heap')

def trace():
    results=[]
    for n in [500,1000,2000,4000,8000,16000,32000,40000,64000]:
        for g in ['random_uniform','sorted_ascending','zigzag','organpipe','runs_geometric','median3_killer']:
            a=Traced()
            r=measure(a,GENERATORS[g](n,seed=42))
            assert r.correct and sum(a.count.values())==r.comparisons
            results.append(dict(n=n,dataset=g,depth=2*(n.bit_length()-1),calls=len(a.sizes),elements=sum(a.sizes),max_span=max(a.sizes,default=0),pivot_partition=a.count['median']+a.count['partition'],heap=a.count['heap'],insertion=a.count['insertion'],C=r.comparisons))
    write('introsort',results)

def steps():
    results=[]
    for n in [1023,1024,1025,1026]:
        for g in ['random_uniform','sorted_ascending','zigzag','organpipe','runs_geometric','median3_killer']:
            r=run('bitonic_sort',GENERATORS[g](n,seed=42))
            assert r.comparisons==network(n)
            results.append(dict(n=n,dataset=g,C=r.comparisons,W=r.moves))
    write('steps',results)

class Multi(Powersort):
    """Алгоритм 2 из Cawley Gelling и соавт. (2023), k=2,4.
    Полный буфер, устойчивый двоичный турнир без сравнений с фиктивными ключами.
    Поиск и удлинение серий заимствованы из исходного Powersort.
    """
    def __init__(self,k=4):
        assert k in (2,4)
        self.k=k
        super().__init__()
        self.info=replace(self.info,name=f'pilot_ps{k}',full_name=f'{k}-way Powersort (pilot)',
                          notes='Эксперимент с полным буфером.')
    def sort(self,data,compare=default_compare):
        self.M=0
        self.arities=Counter()
        self.runs=[]
        n=len(data)
        if n<2: return
        stack=[]
        def collapse(left,right,final):
            # При сканировании снимаем равные степени. В конце снимаем до k-1 серий.
            top=stack[-1][1]
            edges=[right,left]
            while stack and (len(edges)<self.k+1 if final else stack[-1][1]==top):
                edges.append(stack.pop()[0])
            assert 3<=len(edges)<=self.k+1
            self.tournament(data,edges[::-1],compare)
            return edges[-1]
        a=0
        b=self._extend_run(data,0,n,compare)
        self.runs.append(b)
        while b<n:
            c=self._extend_run(data,b,n,compare)
            self.runs.append(c-b)
            p=self._node_power(a,b,c,n)
            if self.k==4: p=(p+1)//2
            while stack and stack[-1][1]>p:
                a=collapse(a,b,False)
            stack.append((a,p))
            a,b=b,c
        while stack: a=collapse(a,b,True)
        assert a==0 and sum(self.runs)==n
        assert sum((k-1)*v for k,v in self.arities.items())==len(self.runs)-1
    def tournament(self,data,e,cmp):
        l,r=e[0],e[-1]
        a=len(e)-1
        self.M+=r-l
        self.arities[a]+=1
        buf=list(data[l:r])
        pos=[x-l for x in e[:-1]]
        ends=[x-l for x in e[1:]]
        base=2 if a==2 else 4
        tree=[None]*(2*base)
        for i in range(a): tree[base+i]=i
        def win(i,j):
            if i is None: return j
            if j is None: return i
            return j if cmp(buf[pos[j]],buf[pos[i]])<0 else i
        for t in range(base-1,0,-1): tree[t]=win(tree[2*t],tree[2*t+1])
        for dest in range(l,r):
            u=tree[1]
            data[dest]=buf[pos[u]]
            pos[u]+=1
            t=base+u
            if pos[u]==ends[u]: tree[t]=None
            while t>1:
                t//=2
                tree[t]=win(tree[2*t],tree[2*t+1])
        assert pos==ends

def tests():
    rng=Random(882)
    ctr=Counter()
    for k in (2,4):
        a=Multi(k)
        for n in range(8):
            for x in product(range(3),repeat=n):
                y=list(x)
                a.sort(y)
                assert y==sorted(x)
        for n in list(range(2,260))+[499,1000,1025,8000]:
            x=[(rng.randrange(9),i) for i in range(n)]
            for sign in (-1,1):
                y=x.copy()
                a.sort(y,lambda i,j:sign*(i[0]-j[0]))
                assert y==sorted(x,key=lambda p:sign*p[0])
                if k==4: ctr.update(a.arities)
        a.sort([1]*512)
        assert a.M==0
    assert set(ctr)=={2,3,4}
    print('Проверены устойчивость и слияния 2, 3 и 4 серий',flush=True)

def pilot():
    rows=[]
    for g in ('random_uniform','runs_geometric'):
        for seed in range(30):
            x=GENERATORS[g](8000,seed=seed)
            d=dict(dataset=g,seed=seed,n=len(x))
            for name in ('timsort','powersort','pdqsort'):
                m=run(name,x)
                d[name]=m.comparisons
                d['W_'+name]=m.moves
            for k in (2,4):
                algo=Multi(k)
                r=measure(algo,x)
                assert r.correct
                if k==2:
                    assert r.comparisons==d['powersort']
                    lens=algo.runs
                else: assert lens==algo.runs
                d['runs']=len(lens)
                d['M'+str(k)]=algo.M
                d['C'+str(k)]=r.comparisons
                for j in range(2,k+1):
                    d[f'merges_{k}_arity{j}']=algo.arities[j]
            rows.append(d)
        print(g,{z:round(mean(r[z] for r in rows if r['dataset']==g),2) for z in d if z!='dataset'},flush=True)
    write('pilot',rows)

def adverse():
    rows=[]
    n=8000
    for g in ('median3_killer','organpipe','interleaving'):
        if g=='interleaving':
            x=[i+j*125 for i in range(125) for j in range(64)]
            controls=[[i*64+j for i in reversed(range(125)) for j in range(64)]]
        else:
            x=GENERATORS[g](n,seed=42)
            controls=[]
            for seed in range(30):
                z=x.copy()
                Random(seed).shuffle(z)
                controls.append(z)
        assert all(sorted(z)==sorted(x) for z in controls)
        for alg in ('timsort','powersort','ps4','pdqsort','introsort'):
            def count(x):
                if alg!='ps4': return run(alg,x).comparisons
                r=measure(Multi(4),x)
                assert r.correct
                return r.comparisons
            c=count(x)
            cc=[count(z) for z in controls]
            for i,v in enumerate(cc):
                rows.append(dict(dataset=g,algorithm=alg,n=n,C_case=c,C_control=v,seed=i if len(cc)>1 else 'fixed'))
            print(g,alg,c,round(mean(cc),2),round(c/mean(cc),4),flush=True)
    write('adverse',rows)

def jumps():
    rows=[]
    for a,g,ns in [('bitonic_sort','random_uniform',[32000,32768,32769,40000,64000]),('merge_sort','sorted_ascending',range(1000,1051))]:
        for n in ns:
            x=GENERATORS[g](n,seed=42)
            c=run(a,x).comparisons
            if a=='bitonic_sort':
                assert c==network(n)
                print(n,c,c/(n*log2(n)),flush=True)
            rows.append(dict(algorithm=a,n=n,dataset=g,C=c,q=c/(n*log2(n))))
    write('jumps',rows)

def controls():
    with open(out/'pilot.csv',encoding='utf-8-sig') as file:
        original=[row for row in csv.DictReader(file) if row['dataset']=='runs_geometric']
    assert len(original)==30
    rows=[]
    for row in original:
        s=int(row['seed'])
        x=GENERATORS['runs_geometric'](8000,seed=s)
        Random(2000+s).shuffle(x)
        assert sorted(x)==list(range(8000))
        z=dict(seed=s,shuffle_seed=2000+s)
        for name in ('powersort','timsort','pdqsort','C4'):
            r=measure(Multi(4),x) if name=='C4' else run(name,x)
            assert r.correct
            z[name+'_shuffled']=r.comparisons
            z[name+'_runs']=int(row[name])
        rows.append(z)
    write('control',rows)

def thresholds():
    rows=[]
    for g in ['random_uniform','runs_geometric']:
        for seed in range(30):
            n=8000
            x=GENERATORS[g](n,seed=seed)
            assert tim._merge_compute_minrun(n)==63 and power.MIN_RUN_LEN==16
            samp=dict(seed=seed,dataset=g)
            for v in (16,63):
                with patch.object(tim,'_merge_compute_minrun',lambda n:v),patch.object(power,'MIN_RUN_LEN',v):
                    samp['tim'+str(v)]=run('timsort',x).comparisons
                    samp['power'+str(v)]=run('powersort',x).comparisons
            rows.append(samp)
    write('thresholds',rows)


if __name__=="__main__":
    check_source()
    tests()
    pilot()
    adverse()
    jumps()
    steps()
    controls()
    thresholds()
    if args.full:
        trace()
        verify_scaling()
    print("Готово",out)
