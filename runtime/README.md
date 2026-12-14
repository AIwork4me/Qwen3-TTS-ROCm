# Optional Radeon 860M extensions

Extract [qtt_runtime 1.1.0](https://github.com/AIwork4me/Qwen3-TTS-ROCm/tree/72308a7df23c473a330c1d74983645b285367f77/runtime) first. Place the four modules in this branch's [qtt_runtime](qtt_runtime/) directory beside its unchanged `core.py`. The [Studio installation instructions](https://github.com/AIwork4me/VoiceDesignStudio/blob/feat/windows-gfx1152-qtt/docs/amd-runtime.md) pin both archives. The global selector and its platform list remain unchanged.

The Studio worker supplies the loaded model and its trusted snapshot revision. Only use these profiles on a dedicated serial worker. Never overlap requests or stack graphs. The F4 capture temporarily changes the model's linear forwards and the Transformers attention registry. Context managers restore both.

* [Checked F4](qtt_runtime/checked_860m.py) captures both the talker and the predictor. It uses a [length-aware attention layout](qtt_runtime/gfx1152_f4.py) and a locally compiled [BF16 HIP kernel](qtt_runtime/gemv_860m.py) for single-vector projections. See the [F4 experiments](../research/QTT-GRAPH-1.1/evidence/gfx1152-f4/README.md) for the pinned setup, test coverage and limitations.
* [Checked F2](qtt_runtime/gfx1152.py) keeps the official outer loop and dynamic cache. This [predictor-only profile](../research/QTT-GRAPH-1.1/evidence/gfx1152-f2/README.md) works on its own and also covers an unavailable F4 compiler.

The worker compares the first frame of each utterance against the official path. F4 repeats the check on each cache expansion. A mismatch discards that generation, restores random state and retries the whole request on the official GPU path. This check cannot detect all later differences. Use `VDS_QTT=off` at Studio launch for official generation.
