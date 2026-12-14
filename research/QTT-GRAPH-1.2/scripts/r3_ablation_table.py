import csv
import glob
import json
import os
import statistics as st
ROOT = r'C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.2'
rows = []
def add(**kw): rows.append(kw)
# baseline modes from the formal benchmark
import collections
bench = collections.defaultdict(list)
for p in glob.glob(os.path.join(ROOT,'benchmarks','raw','bench_*.json')):
    d = json.load(open(p, encoding='utf-8'))
    bench[d['label']] += [r['wall_s'] for r in d['records'] if r['rep'] >= 1]
for lab, desc in (('B1','eager official path'),('F1','static shapes, no graph'),
                  ('F2','predictor graph only'),('F4','predictor+talker in one graph')):
    if lab in bench:
        add(experiment='A_eager_vs_graph', factor=lab, description=desc,
            n=len(bench[lab]), median_s=round(st.median(bench[lab]),3),
            speedup_vs_B1=round(st.median(bench['B1'])/st.median(bench[lab]),3),
            codes_hash='7de7a0ea73da', source='benchmarks/raw/bench_*.json')
# F3 dose-response
f3=[]
for p in glob.glob(os.path.join(ROOT,'benchmarks','raw','bench_talker_graph_*.json')):
    d=json.load(open(p,encoding='utf-8')); f3 += [r['wall_s'] for r in d['records'] if r['rep']>=1]
if f3:
    add(experiment='B_graph_granularity', factor='F3', description='talker step graph only (predictor eager)',
        n=len(f3), median_s=round(st.median(f3),3),
        speedup_vs_B1=round(st.median(bench['B1'])/st.median(f3),3),
        codes_hash='7de7a0ea73da', source='benchmarks/raw/bench_talker_graph_*.json')
# sync ablations
for p in glob.glob(os.path.join(ROOT,'ablation','*.json')):
    d=json.load(open(p,encoding='utf-8'))
    w=[r['wall_s'] for r in d['records'] if r['rep']>=1]
    if w:
        add(experiment='C_synchronization', factor=d['label']+'_'+d['ablate'],
            description=('synchronise after every replay' if d['ablate']=='sync1' else 'synchronise every 10 replays'),
            n=len(w), median_s=round(st.median(w),3),
            speedup_vs_B1=round(st.median(bench['B1'])/st.median(w),3),
            codes_hash=d['records'][0]['codes_sha256'][:12], source='ablation/ablate_*.json')
out = os.path.join(ROOT,'ablation','ABLATION_EXPERIMENTS.csv')
with open(out,'w',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
