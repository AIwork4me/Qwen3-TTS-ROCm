import json
import sys
for l in open(sys.argv[1],encoding='utf-8'):
    r=json.loads(l); m=r.get('marks') or {}
    def g(k,f='t_iso'): return (m.get(k) or {}).get(f)
    print(json.dumps({
      'attempt':r.get('attempt'),'variant':r.get('variant'),'mode':r.get('mode'),'verdict':r.get('verdict'),
      'window':r.get('window'),'bytes':r.get('trace_bytes'),
      'cli_start':g('CLI_PROCESS_START'),'connected':g('GPU_PROCESS_CONNECTED'),'ready':g('RGP_READY'),
      'requested':g('RGP_CAPTURE_REQUESTED'),'armed':g('RGP_CAPTURE_ARMED'),'complete':g('CAPTURE_COMPLETE'),
      'armed_rel_ms':g('RGP_CAPTURE_ARMED','t_rel_ms'),'req_rel_ms':g('RGP_CAPTURE_REQUESTED','t_rel_ms'),
      'req_to_arm_ms': (round((g('RGP_CAPTURE_ARMED','t_wall')-g('RGP_CAPTURE_REQUESTED','t_wall'))*1000) if g('RGP_CAPTURE_REQUESTED','t_wall') and g('RGP_CAPTURE_ARMED','t_wall') else None),
      'arm_to_complete_s': (round(g('CAPTURE_COMPLETE','t_wall')-g('RGP_CAPTURE_ARMED','t_wall'),3) if g('CAPTURE_COMPLETE','t_wall') and g('RGP_CAPTURE_ARMED','t_wall') else None),
      'target_wall_s':r.get('target_wall_s'),'target_frames':r.get('target_frames'),
      'codes':(r.get('target_codes_sha256') or '')[:16],'clocks_peak':r.get('clocks_to_peak'),
      'model_ready_ms':r.get('model_ready_ms'),'elapsed_s':r.get('elapsed_s')}))
