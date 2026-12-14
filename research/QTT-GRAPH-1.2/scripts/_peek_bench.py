import json
import sys
import glob
for p in sorted(glob.glob(sys.argv[1])):
    d=json.load(open(p,encoding='utf-8'))
    print('==',d['backend'],d['tag'],'load_s',d['load_s'],'capture_ms',d.get('capture_ms'))
    print('   warmup',d.get('warmup'))
    for r in d['records']:
        print('   rep',r['rep'],'wall',r['wall_s'],'ms/frame',r['ms_per_frame'],'marks',r['frame_marks_n'],
              'host median',(r.get('frame_host_ms') or {}).get('median'),
              'p95',(r.get('frame_host_ms') or {}).get('p95'),
              'peakMB',(r.get('peak_vram') or {}).get('allocated_mb'),
              'hash',r['codes_sha256'][:12])
