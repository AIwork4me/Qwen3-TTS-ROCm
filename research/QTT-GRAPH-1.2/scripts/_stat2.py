import json
d=json.load(open(r'C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.2/benchmarks/B1_F1_F2_F4_STATISTICS.json',encoding='utf-8'))
for lab in ('B1','F1','F2','F4'):
    m=d['per_mode'][lab]
    print(lab, 'peakMB', m['peak_alloc_mb_median'], 'per_proc', m['per_process_wall_s'], 'frames/s', m['frames_per_s_median'])
r=json.load(open(r'C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.2/benchmarks/B1_F1_F2_F4_RAW_BENCHMARK.csv'.replace('.csv','.csv'),encoding='utf-8')) if False else None
import csv
rows=list(csv.DictReader(open(r'C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.2/benchmarks/B1_F1_F2_F4_RAW_BENCHMARK.csv',encoding='utf-8')))
from collections import defaultdict
g=defaultdict(list)
for x in rows: g[(x['label'],x['rep'])].append(float(x['wall_s']))
for lab in ('B1','F1','F2','F4'):
    print(lab, 'by rep median:', [round(sorted(g[(lab,str(i))])[1],2) for i in range(5)])
print('total rows', len(rows))
