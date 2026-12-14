import json
import glob
import statistics as st
for p in sorted(glob.glob(r'C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.2/benchmarks/timeline/*_t2.json')):
    d=json.load(open(p,encoding='utf-8')); r=d['runs'][0]
    g=r['gpu_span_ms']; h=r['host_ms']; gap=r.get('gap_ms',[])
    print(d['label'], 'frames',r['frames'],'marks',r['marks_n'],'wall',r['wall_s'])
    print('   gpu_work ms: median %.2f sum %.1f | host ms: median %.2f sum %.1f | gap ms: median %.2f sum %.1f' % (
        st.median(g), sum(g), st.median(h), sum(h), st.median(gap) if gap else -1, sum(gap)))
    print('   gpu first5', [round(x,1) for x in g[:5]], 'last5', [round(x,1) for x in g[-5:]])
