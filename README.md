# emotion-globe-story

A compact VAD (valence/arousal/dominance) dataset + encoding demo for emotion-conditioned story control.

This repository currently provides:

1. A curated phrase-level VAD table (`emotion_vad_unique.csv`).
2. A pairwise transition table (`emotion_vad_pairs.csv`) with direction vectors for vMF-style control.
3. Utility code to load VAD data, compute intensity, train a small SVAE, and generate latent coordinates.
4. A Plotly demo builder that writes `docs/index.html` and overlays a vMF-guided SVAE decoder trajectory.
5. A Qwen integration module that turns SVAE+vMF controls into per-chunk prompts and runs a story loop (mock or transformers backend).

## Repository layout

- `data/emotion_vad_unique.csv`  
  Base table of unique emotions and example phrases with normalized V/A/D values in `[0, 1]`.
- `data/emotion_vad_pairs.csv`  
  Source/target emotion pairs with VAD deltas and normalized direction vectors (`vmf_mu_*`) suitable for vMF-style directional conditioning.
- `src/vad_utils.py`  
  `load_vad_data`, `load_vad_pairs`, `add_intensity`, `build_cluster_centers`, `SVAE`, `train_svae`, and `decode_vmf_guided_path`.
- `src/build_demo.py`  
  Loads base/pair tables, computes SVAE latents, decodes a vMF-guided control path, and writes a 3D visualization to `docs/index.html`.
- `src/qwen_integration.py`  
  Builds control chunks from dataset + SVAE + vMF and runs a chunked story loop via either a mock backend or a real transformers Qwen backend.
- `src/run_qwen_story_demo.py`  
  CLI entrypoint for running the Qwen-controlled story loop.
- `docs/index.html`  
  Generated static demo page.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run current system

### 1) Generate the visualization

```bash
python src/build_demo.py
```

### 2) Serve docs locally

```bash
python -m http.server --directory docs 8000
```

Open: `http://localhost:8000`

## SVAE + vMF decoder stream (as implemented)

The implemented code path is:

1. Read phrase VAD rows from `data/emotion_vad_unique.csv`.
2. Compute scalar `intensity = ||[V,A,D]||`.
3. Train SVAE on the VAD vectors with:
   - reconstruction loss on VAD,
   - KL regularization,
   - supervised head predicting intensity.
4. Emit latent columns `svae_1`, `svae_2`, ... from encoder mean (`mu`).
5. In the demo, apply vMF directions from `emotion_vad_pairs.csv`, encode moved points, decode them back to VAD, and plot the decoded trajectory.

In symbols:

`x_t=[V,A,D] -> SVAE -> z_t(mu) -> decoder(x_hat); vMF(mu,kappa) steers x_t transitions`

This is implemented by `train_svae` + `decode_vmf_guided_path` in `src/vad_utils.py`, and consumed by `src/build_demo.py`.

## Qwen integration (implemented)

`src/qwen_integration.py` wires the dataset controls into a decoder loop:

1. Build control chunks from `emotion_vad_unique.csv` + `emotion_vad_pairs.csv`.
2. For each chunk, construct payload fields:
   - `vad`: current decoded VAD state
   - `svae`: nearest latent coordinates (`svae_1`, `svae_2`)
   - `vmf_mu`: direction vector from the active source/target pair
   - `kappa`: concentration-like strength scalar
3. Render these into a structured prompt (`render_qwen_prompt`).
4. Call a backend:
   - `PromptEchoBackend` (offline test path), or
   - `TransformersQwenBackend` (real local model via `transformers`).

The chunk loop is executed by `run_story_loop`.

### Run with offline mock backend

```bash
python src/run_qwen_story_demo.py --backend mock --chunks 6
```

### Run with transformers Qwen backend

```bash
python src/run_qwen_story_demo.py \
  --backend transformers \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --chunks 6
```

> Note: transformers mode requires model download / local cache and suitable hardware.

## vMF-oriented pair structure

To support directional control, `data/emotion_vad_pairs.csv` contains pair rows:

- `source_emotion`, `target_emotion`
- `source_*`, `target_*`
- `delta_* = target - source`
- `vmf_mu_* = delta / ||delta||`

Interpretation:

- `vmf_mu_*` is a unit direction in VAD space.
- Use `mu = (vmf_mu_valence, vmf_mu_arousal, vmf_mu_dominance)` and `kappa` to control directional steering strength.

## Notes

- Keep `emotion_vad_unique.csv` as the canonical phrase table.
- Keep `emotion_vad_pairs.csv` as directional transitions for vMF-style steering.
- If you expand emotions, regenerate pair rows so transitions remain consistent.
