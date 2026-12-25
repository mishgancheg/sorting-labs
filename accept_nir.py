"""Численные регрессионные проверки именно для предоставленной версии проекта."""
from pathlib import Path
from statistics import mean
from math import log2, isclose
import sys
import csv

if not __debug__:
    raise RuntimeError("Уберите -O и PYTHONOPTIMIZE")
out = Path(sys.argv[1])
def read(name, count):
    with (out / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == count, (name,len(rows),count)
    return rows

algs = ["introsort","pdqsort","timsort","powersort","ps4"]
# Пары (C специального входа, сумма C всех его контролей).
checks = {
    "median3_killer": [(379219,3769429),(119826,3672653),(46882,2790896),
                       (46458,2810793),(46458,2890295)],
    "organpipe": [(289170,3680214),(158358,3620813),(15998,2790993),
                  (15997,2811063),(15997,2890486)],
    "interleaving": [(124389,102799),(120163,98846),(63427,36415),
                     (63373,35775),(65955,38463)]
}
ad = read("adverse",305)
all_seeds = {str(i) for i in range(30)}
for g, cases in checks.items():
    expected = {"fixed"} if g == "interleaving" else all_seeds
    for alg, (num, den) in zip(algs,cases,strict=True):
        rr = [r for r in ad if (r["dataset"],r["algorithm"]) == (g,alg)]
        assert {r["seed"] for r in rr} == expected and len(rr) == len(expected)
        assert {int(r["C_case"]) for r in rr} == {num}
        assert all(int(r["n"])==8000 and int(r["C_control"])>0 for r in rr)
        assert sum(int(r["C_control"]) for r in rr) == den
        print(g,alg,round(num/mean(int(r["C_control"]) for r in rr),6))

pp = read("pilot",60)
th = read("thresholds",60)
td = {(r["dataset"],r["seed"]):r for r in th}
assert len(td)==60
expect = {
    "random_uniform": (2790914,2810531,2890017,3600591,2154240,1353600),
    "runs_geometric": (2445047,1991966,2027093,3746778,1863261,1060779)
}
for g, totals in expect.items():
    rr = [r for r in pp if r["dataset"]==g]
    assert len(rr)==30 and {r["seed"] for r in rr}==all_seeds
    keys = ("timsort","C2","C4","pdqsort","M2","M4")
    assert tuple(sum(int(r[k]) for r in rr) for k in keys)==totals
    for r in rr:
        t = td[g,r["seed"]]
        assert int(r["n"])==8000
        assert r["C2"]==r["powersort"]==t["power16"]
        assert r["timsort"]==t["tim63"]
        assert int(r["M4"])<int(r["M2"])
        assert int(r["merges_2_arity2"])==int(r["runs"])-1
        assert sum((j-1)*int(r[f"merges_4_arity{j}"]) for j in (2,3,4))==int(r["runs"])-1
    assert {int(r["seed"]) for r in rr if int(r["C4"])<int(r["C2"])} == (
        set() if g=="random_uniform" else {2,18,20})
    print(g,"ΔM, ΔC (%)",*[round(100*(totals[i]/totals[i-1]-1),4) for i in (5,2)])

ctrl = read("control",30)
geo = {r["seed"]:r for r in pp if r["dataset"]=="runs_geometric"}
assert {r["seed"] for r in ctrl}==all_seeds
for r in ctrl:
    assert int(r["shuffle_seed"])==int(r["seed"])+2000
    for k in ("powersort","C4","timsort","pdqsort"):
        assert r[k+"_runs"]==geo[r["seed"]][k]
for k, total in zip(("powersort","C4","timsort","pdqsort"),
                    (2810700,2890137,2791519,3666932), strict=True):
    assert sum(int(r[k+"_shuffled"]) for r in ctrl)==total

step = read("steps",24)
jump = read("jumps",56)
datasets = {"random_uniform","sorted_ascending","organpipe","zigzag",
            "runs_geometric","median3_killer"}
assert {(int(r["n"]),r["dataset"]) for r in step}=={
    (n,g) for n in range(1023,1027) for g in datasets}
assert {(r["algorithm"],int(r["n"])) for r in jump}==(
    {("bitonic_sort",n) for n in (32000,32768,32769,40000,64000)}
    | {("merge_sort",n) for n in range(1000,1051)})
for r in step+jump:
    n=int(r["n"])
    k=(n-1).bit_length()
    if r.get("algorithm")=="merge_sort":
        # На возрастающем входе при наличии правой части исчерпывается левая.
        c=sum(w*(n//(2*w)+int(n%(2*w)>w)) for w in (1<<j for j in range(k)))
    else:
        c=n-1+(1<<k)*k*(k+1)//4
    assert int(r["C"])==c
    if "q" in r:
        assert isclose(float(r["q"]),c/(n*log2(n)),rel_tol=1e-10)
if (out/"repeated.csv").exists():
    assert all(r["correct"]==r["matches"]=="True" for r in read("repeated",540))
    for r in read("introsort",54):
        assert sum(int(r[k]) for k in ("pivot_partition","heap","insertion"))==int(r["C"])
print("Контрольные значения совпали")
