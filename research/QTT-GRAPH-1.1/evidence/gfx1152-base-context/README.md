# Radeon 860M · Base voice clone · context limit

2026-12-15 · Windows 11 · gfx1152 · 860m-f4-v2

One application run with the [fixed 14.48 s reference and transcript](https://github.com/AIwork4me/VoiceDesignStudio/tree/f27095efb87af53016baf9e1b63e0f83462d042f/voice-gallery/engineer-conversation). One Base session encoded the reference once with in-context learning. The same Mandarin script ran in three consecutive calls, followed by a single call on their exact concatenation. The seed reset to 97 for each call. [Session data](session.json) retains hashes, settings and dispatch records. The script and generated speech remain local.

| Call | Input tokens | Output tokens incl. EOS | Audio (s) | Generate (s) | Replays | Reported final path |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Section 1 | 303 | 192 | 15.28 | 40.12 | 191 | full_graph |
| Section 2 | 334 | 332 | 26.48 | 75.51 | 331 | full_graph |
| Section 3 | 337 | 297 | 23.68 | 63.03 | 296 | full_graph |
| Whole script | 490 | 771 | 61.60 | 505.37 | 534 | official after fallback |

The whole call recorded `KV length > 1024`. Its input and replay count sum to 1024. The next position exceeds the largest bucket in [the capacity check](../../../../runtime/qtt_runtime/gfx1152_f4.py). The job completed with EOS. A successful exit alone cannot establish that the accelerated graph handled the full utterance.

The three shorter calls stayed within capacity for this text and produced 65.44 seconds of speech in 178.66 seconds of aggregate generation time. For planning, count the prompt, input and generated positions together and keep headroom. A fixed duration in seconds cannot guarantee graph coverage.

Timing includes generation, fallback work where applicable, synchronization and waveform decoding. Model loading, reference preparation and final editing are excluded. The calls have different context, startup conditions, output lengths and execution paths. This observation cannot establish a lossless speedup, equivalence, latency guarantees or an effect of acceleration on voice identity. The dispatch policy and runtime are unchanged.
