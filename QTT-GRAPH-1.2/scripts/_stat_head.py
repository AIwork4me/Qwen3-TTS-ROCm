import json
d=json.load(open(r'C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.2/benchmarks/B1_F1_F2_F4_STATISTICS.json',encoding='utf-8'))
for lab in ('B1','F1','F2','F4'):
    m=d['per_mode'][lab]
    w=m['wall_s']
    print(f"{lab}: n={m['n_generations']} procs={m['n_processes']} median={w['median']:.3f}s mean={w['mean']:.3f} sd={w['sd']:.3f} p95={w['p95']:.3f} CI={w['ci95']} ms/frame={m['ms_per_frame']['median']:.2f} rtf={m['rtf_median']} rt_speed={m['realtime_speed_median']} hash={m['codes_sha256_set'][0][:12]} frames={m['frames']}")
print(json.dumps(d['speedups'],indent=1))
print(d['equivalence'])
