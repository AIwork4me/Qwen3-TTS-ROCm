# QTT-GRAPH-1.0 — quality report (R7)

- ASR (CER/WER): EVALUATOR_UNAVAILABLE (no ASR model installed; nothing installed for this mission)
- Speaker similarity: EVALUATOR_UNAVAILABLE (no speaker embedding model installed)
- Human listening: PENDING_HUMAN_REVIEW (artifacts/QTT-GRAPH-1.0/listening/ab.html)

| Model / scenario / backend | n | bit-exact vs B1 (Tier S) | red-flagged (objective) | incomplete | median audio s | F0 median Hz (range) |
|---|---|---|---|---|---|---|
| base | base_short | B2 official (transformers eager attention) | 2 | 0/2 | 0 | 0 | 18.88 | 207.6 – 215.1 |
| base | base_short | full_graph | 4 | 4/4 | 0 | 0 | 18.4 | 219.0 – 224.7 |
| base | base_short | hybrid | 4 | 4/4 | 0 | 0 | 18.4 | 219.0 – 224.7 |
| base | base_short | B1 official (sdpa + MATH backend) | 4 | 0/4 | 0 | 0 | 18.4 | 219.0 – 224.7 |
| base | base_short | pred_graph | 4 | 4/4 | 0 | 0 | 18.4 | 219.0 – 224.7 |
| base | base_tech | B2 official (transformers eager attention) | 2 | 0/2 | 0 | 0 | 41.84 | 195.7 – 205.4 |
| base | base_tech | full_graph | 4 | 4/4 | 0 | 0 | 42.64 | 197.6 – 198.2 |
| base | base_tech | hybrid | 4 | 4/4 | 0 | 0 | 42.64 | 197.6 – 198.2 |
| base | base_tech | B1 official (sdpa + MATH backend) | 4 | 0/4 | 0 | 0 | 42.64 | 197.6 – 198.2 |
| base | base_tech | pred_graph | 4 | 4/4 | 0 | 0 | 42.64 | 197.6 – 198.2 |
| voice-design | vd_long | full_graph | 1 | 0/1 | 0 | 0 | 198.08 | 185.6 – 185.6 |
| voice-design | vd_long | hybrid | 1 | 0/1 | 0 | 0 | 198.08 | 185.6 – 185.6 |
| voice-design | vd_long | B1 official (sdpa + MATH backend) | 1 | 0/1 | 0 | 0 | 197.6 | 187.4 – 187.4 |
| voice-design | vd_short | B2 official (transformers eager attention) | 3 | 0/3 | 0 | 0 | 16.48 | 201.2 – 209.6 |
| voice-design | vd_short | full_graph | 6 | 6/6 | 0 | 0 | 16.08 | 211.3 – 218.0 |
| voice-design | vd_short | hybrid | 6 | 6/6 | 0 | 0 | 16.08 | 211.3 – 218.0 |
| voice-design | vd_short | lean_eager | 6 | 6/6 | 0 | 0 | 16.08 | 211.3 – 218.0 |
| voice-design | vd_short | B1 official (sdpa + MATH backend) | 8 | 0/8 | 0 | 0 | 16.08 | 211.3 – 218.0 |
| voice-design | vd_short | pred_graph | 6 | 6/6 | 0 | 0 | 16.08 | 211.3 – 218.0 |
| voice-design | vd_short | talker_graph | 6 | 6/6 | 0 | 0 | 16.08 | 211.3 – 218.0 |
| voice-design | vd_tech | B2 official (transformers eager attention) | 3 | 0/3 | 1 | 0 | 17.92 | 186.9 – 215.2 |
| voice-design | vd_tech | full_graph | 6 | 6/6 | 0 | 0 | 19.6 | 172.2 – 233.2 |
| voice-design | vd_tech | hybrid | 6 | 6/6 | 0 | 0 | 19.6 | 172.2 – 233.2 |
| voice-design | vd_tech | lean_eager | 6 | 6/6 | 0 | 0 | 19.6 | 172.2 – 233.2 |
| voice-design | vd_tech | B1 official (sdpa + MATH backend) | 8 | 0/8 | 0 | 0 | 19.6 | 172.2 – 233.2 |
| voice-design | vd_tech | pred_graph | 6 | 6/6 | 0 | 0 | 19.6 | 172.2 – 233.2 |
| voice-design | vd_tech | talker_graph | 6 | 6/6 | 0 | 0 | 19.6 | 172.2 – 233.2 |

## Red flags (objective proxy outside the frozen tolerance)

- voice-design / vd_tech / B2 official (transformers eager attention) / seed 103: F0 ratio 0.894
