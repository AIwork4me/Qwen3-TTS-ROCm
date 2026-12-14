# Optional Radeon 860M predictor extension

This branch carries one extra module for [qtt_runtime 1.1.0](https://github.com/AIwork4me/Qwen3-TTS-ROCm/tree/72308a7df23c473a330c1d74983645b285367f77/runtime). Extract that runtime first, then place [gfx1152.py](qtt_runtime/gfx1152.py) beside its unchanged `core.py`. Use the [Studio installation commands](https://github.com/AIwork4me/VoiceDesignStudio/blob/b10e330cf1c19ba22b71d830459618ffa642badd/docs/amd-runtime.md) for the exact revisions.

The Studio worker supplies the loaded model and its snapshot revision. Only the predictor is captured. The extension checks the first frame of each utterance and retries through official generation on a mismatch. General `graph_backend` selection is unchanged. Set `VDS_QTT=off` before launching the Studio to use official GPU inference directly.

See the [matched audio checks, limitations and reproduction steps](../research/QTT-GRAPH-1.1/evidence/gfx1152-f2/README.md).
