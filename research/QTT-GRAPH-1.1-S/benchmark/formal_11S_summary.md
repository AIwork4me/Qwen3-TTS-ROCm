# QTT-GRAPH-1.1-S formal head-to-head (preregistered matrix, 5 cold processes x 3 seeds)

Admitted records: 115; excluded: 5 (see JSON). Primary = geometric mean of vd_short/vd_tech paired medians; processes are the independent units.

| Model | Workload | Official B1 s | F4 s | Speedup (paired median) | CI95 (pairs) | CI95 (process-cluster) | Real-time speed | Bit-exact |
|---|---|---|---|---|---|---|---|---|
| VoiceDesign | VoiceDesign Short | 24.85 | 8.26 | **2.958x** | [2.9048, 3.0443] | [2.9062, 3.0144] | 1.9747x | True (15/15) |
| VoiceDesign | VoiceDesign Technical | 29.671 | 9.894 | **2.9493x** | [2.9043, 2.9989] | [2.9129, 2.9989] | 1.9797x | True (15/15) |
| Base | Base ICL Short | 25.638 | 8.701 | **2.922x** | [2.9008, 2.9357] | [2.9187, 2.9355] | 1.9717x | True (15/15) |
| Base | Base ICL Technical | 62.423 | 21.422 | **2.8945x** | [2.8435, 2.9204] | [2.7991, 2.9101] | 1.9566x | True (10/10) |

**Primary performance target (geomean vd_short x vd_tech, warm, paired): 2.9536x — NOT MET**; claim level: target_not_reached.
**Primary correctness target: all F4 records bit-exact vs B1 (codes+PCM+frames+sr+EOS, natural EOS): MET**.

## Per-process paired medians (independence check)

- vd_short: {"q0": 2.958, "q1": 2.8689, "q2": 2.999, "q3": 3.0443, "q4": 2.9637}
- vd_tech: {"q0": 2.9813, "q1": 2.9493, "q2": 2.5638, "q3": 2.9989, "q4": 2.9451}
- base_short: {"q0": 2.922, "q1": 2.9187, "q2": 2.9355, "q3": 2.92, "q4": 2.9292}
- base_tech: {"q0": 2.9889, "q1": 2.8977, "q2": 2.9071, "q3": 2.8983, "q4": 2.6536}

## Cold capture cost (per process, per backend; lands in warmup, excluded from warm stats)

- voice-design/full_graph: q0 343.2ms ['talker_step_cap512_official']; q1 336.4ms ['talker_step_cap512_official']; q2 357.3ms ['talker_step_cap512_official']; q3 421.1ms ['talker_step_cap512_official']; q4 335.8ms ['talker_step_cap512_official']
- base/full_graph: q0 335.3ms ['talker_step_cap512_official']; q1 337.4ms ['talker_step_cap512_official']; q2 343.9ms ['talker_step_cap512_official']; q3 336.0ms ['talker_step_cap512_official']; q4 336.0ms ['talker_step_cap512_official']

## Cross-process B1 identity (same scenario+seed across 5 processes)

```json
{
 "vd_short": {
  "101": {
   "identical_across_processes": true
  },
  "102": {
   "identical_across_processes": true
  },
  "103": {
   "identical_across_processes": true
  }
 },
 "vd_tech": {
  "102": {
   "identical_across_processes": true
  },
  "103": {
   "identical_across_processes": true
  },
  "104": {
   "identical_across_processes": true
  }
 },
 "base_short": {
  "201": {
   "identical_across_processes": true
  },
  "202": {
   "identical_across_processes": true
  },
  "203": {
   "identical_across_processes": true
  }
 },
 "base_tech": {
  "202": {
   "identical_across_processes": true
  },
  "203": {
   "identical_across_processes": true
  },
  "204": {
   "identical_across_processes": true
  }
 }
}
```
