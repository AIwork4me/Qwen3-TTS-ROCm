import json
import glob
import statistics as st
print("=== F3 (talker_graph) ===")
vals=[]
for p in sorted(glob.glob(r'C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.2/benchmarks/raw/bench_talker_graph_*.json')):
    d=json.load(open(p,encoding='utf-8'))
    w=[r['wall_s'] for r in d['records']]
    vals+=w
    print(d['tag'], w, 'hash', d['records'][0]['codes_sha256'][:12], 'capture', d.get('capture_ms'))
print('F3 median', st.median(vals), 'n', len(vals))
print("=== ablations ===")
for p in sorted(glob.glob(r'C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.2/ablation/*.json')):
    d=json.load(open(p,encoding='utf-8'))
    print(d['label'], d['ablate'], [r['wall_s'] for r in d['records']], 'hash', d['records'][0]['codes_sha256'][:12])
