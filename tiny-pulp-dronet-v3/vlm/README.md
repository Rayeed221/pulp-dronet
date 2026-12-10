# PULP-Dronet + Qwen3.5-0.8B: a VLM co-pilot

This folder adds a **Vision-Language Model (VLM)**, [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B),
to PULP-Dronet v3 and Tiny-PULP-Dronet v3. With it, the drone can tell you **what it is seeing** and
**where it is going**.

| | PULP-Dronet CNN | Qwen3.5-0.8B VLM |
|---|---|---|
| Runs on | the drone (GAP8, AI-deck) | the ground station (laptop, Jetson, server) |
| Size | 320 kB / 2.9 kB | ~0.9 B parameters (~1-2 GB) |
| Speed | 19-139 fps | ~0.5-5 answers/s on a GPU, ~10-20 s/answer on a laptop CPU |
| Output | steering + collision probability | scene, obstacles, free space, advice, goal direction, text |
| Role | **reactive control and collision avoidance** | **semantic understanding, goal, explanation** |

The VLM is far too big for the GAP8 (512 kB L2 memory), so it runs off-board. It gets the camera frames
over the AI-deck Wi-Fi stream. **The on-board CNN stays in charge of safety.** The VLM can only slow the
drone down, add a bounded yaw bias, or ask it to stop or land. Its answers are ignored when they are
too old (`max_age`) or not confident enough.

```
 AI-deck camera ──Wi-Fi JPEG──► ground station ─┬─► PULP-Dronet (host copy, or read over radio)
                                                └─► Qwen3.5-0.8B (async, latest frame only)
                                                          │
                                       fusion (speed scale ≤ 1, yaw bias ≤ 0.5) ──radio──► Crazyflie
```

## 1. Install

Use a separate Python environment. Qwen3.5 needs a recent `torch`/`transformers`, which do not mix
with the old training environment in `conda_deps.yml`.

```bash
cd tiny-pulp-dronet-v3
pip install -r vlm/requirements.txt
```

Then pick **one** way to run the model:

| Backend | Setup | Flag |
|---|---|---|
| **Ollama** (default, easiest) | `ollama pull qwen3.5:0.8b` | `--backend ollama` |
| **Hugging Face Transformers** (in-process, CPU/CUDA/MPS) | weights are downloaded on first run | `--backend transformers` |
| **llama.cpp** `llama-server` (GGUF, very fast on CPU) | `llama-server -hf <a Qwen3.5-0.8B GGUF repo> --port 8080` (vision needs the matching mmproj file) | `--backend llamacpp` |
| **vLLM** (GPU) | `vllm serve Qwen/Qwen3.5-0.8B --port 8000` | `--backend vllm` |
| **SGLang** (GPU) | `python -m sglang.launch_server --model-path Qwen/Qwen3.5-0.8B` | `--backend sglang` |
| **LM Studio** | load a Qwen3.5-0.8B model, start the server | `--backend lmstudio` |
| any other OpenAI-compatible server | | `--backend openai --base_url http://HOST:PORT/v1` |
| **mock** (no model, for tests/dry runs) | | `--backend mock` |

Common options: `--vlm_model`, `--ollama_host`, `--base_url`, `--vlm_device cuda`, `--max_new_tokens`,
`--temperature`, `--image_max_side`. Qwen3.5 "thinking" is always switched off for low latency.

## 2. Ways to use it

### a) Ask questions about an image: `vlm_chat.py`
```bash
python vlm_chat.py --image frame.jpeg --question "What is in front of the drone?"
python vlm_chat.py --image frame.jpeg --dronet          # interactive, with the CNN outputs as context
python vlm_chat.py --source aideck:192.168.4.1:5000     # chat about the live camera
```

### b) Offline analysis of recordings and the dataset: `vlm_offline.py`
```bash
# structured understanding + fused command on the test set, annotated video, metrics vs labels
python vlm_offline.py --input dataset/testing --dataset --mode navigate --limit 300 --eval --video out/nav.mp4

# describe a flight video, 1 frame every 15
python vlm_offline.py --input flight.mp4 --mode describe --every_n 15

# let the VLM explain each PULP-Dronet decision
python vlm_offline.py --input some/images/ --mode explain

# semantic auto-labelling of the dataset (scene, lighting, obstacle, risk, people, caption)
python vlm_offline.py --input dataset/training --dataset --partition all --mode label --csv vlm_labels.csv

# VLM collision judgement vs ground truth (compare VLM, CNN, and CNN+VLM)
python vlm_offline.py --input dataset/testing --dataset --mode collision --eval
```
Outputs: a `.jsonl` file (`--out`) with one record per frame, plus an optional `.csv` and `.mp4`.

### c) Live ground-station co-pilot: `vlm_live.py`
The `--source` can be `aideck[:IP[:PORT]]`, `webcam[:N]`, a video, an image folder, or `dataset:PATH`.

```bash
# 1. no drone: test on a video, CNN on the host
python vlm_live.py --source flight.mp4 --show

# 2. real drone, read only: the AI-deck streams images, the on-board CNN outputs are read over the radio
python vlm_live.py --source aideck --dronet drone --control monitor --show --log flight.jsonl

# 3. supervisor, ORIGINAL firmware: the VLM scales the max forward speed (DRONET_PARAMS.fwd_index)
python vlm_live.py --source aideck --dronet drone --control supervisor --show

# 4. full fusion, PATCHED firmware: speed scale + yaw bias toward free space or a goal
python vlm_live.py --source aideck --dronet drone --control fusion --goal "the open door" --show
```
While it runs:
- **Window keys:** `t` take off, `l` land, `s` trip summary, `q` quit.
- **Terminal:** type any question, for example "what is on your left?". `/summary` gives the trip summary.

The side panel shows the scene, obstacles, free space, the VLM advice, the final command, and a
regularly updated **"where it is going"** summary. The summary is built from a rolling memory of past
observations (`--summary_every`).

### d) As a Python library
```python
from vlm import create_backend, VLMCopilot, DronetVLMFusion
from vlm.dronet_runner import DronetRunner
from PIL import Image

img = Image.open("frame.jpeg")
copilot = VLMCopilot(create_backend("ollama"), goal="the exit door")
steer, coll = DronetRunner("tiny").predict(img)
scene = copilot.analyze(img, steer, coll)        # SceneUnderstanding (scene, obstacles, advice, ...)
cmd = DronetVLMFusion().fuse(steer, coll, scene) # FusedCommand (forward m/s, yaw deg/s, land)
print(scene.description, cmd.forward_velocity, cmd.yaw_rate)
print(copilot.ask("Where are you going?"))
```

## 3. Getting the camera stream from the drone

- **Dataset-collection streamer:** `dataset_collection_framework/GAP8_streamer` (port 5000).
- **PULP-Dronet GAP8 app:** uncomment `#define JPEG_STREAMER 1` in
  `drone-applications/gap8-dronet-app/*/DORY_network/src/main.c`. The drone then runs the CNN and
  streams frames at the same time.

The receiver (`vlm/sources.py::AIDeckSource`) splits the TCP stream on JPEG start markers, so it
tolerates extra bytes such as timestamps. It always keeps only the **latest** frame.

## 4. Firmware patch (fusion mode)

`drone-applications/crazyflie-dronet-app` has a new parameter group, `VLM`:

| Param | Type | Default | Meaning |
|---|---|---|---|
| `VLM.enable` | uint8 | `ENABLE_VLM` (1) | accept VLM inputs |
| `VLM.yaw_bias` | float | 0 | added to the CNN steering, clamped to ±`VLM_MAX_YAW_BIAS` (0.5) |
| `VLM.spd_scale` | float | 1 | multiplies the forward velocity, clamped to [0, 1] |
| `VLM.heartbeat` | uint16 | 0 | incremented by the ground station; with no change for `VLM_TIMEOUT_MS` (1 s), the VLM inputs are ignored |

With the default values, or with no ground station, the drone flies **exactly as before**. The bias
and the scale only change the setpoint. The low-pass filter state and the emergency brake still use
the pure CNN output.

## 5. Notes and limits

- A 0.8B model is fast but **not reliable enough to be trusted alone**. In a small sanity check on six
  grayscale Himax frames (the samples in `imgs/dataset.jpg`), `--mode collision --eval` got the
  collision label right on 1 of 6 frames; the PULP-Dronet CNN got 4 of 6. In `navigate` mode the VLM
  called the path clear on every frame, including ones with a door right in front of the drone. That
  is why it can only make the drone more conservative. Six frames is not a benchmark: run
  `--mode collision --eval` on the real test set to measure it on your data.
  Bigger Qwen3.5 models (2B, 4B) work with the same code: change `--vlm_model`.
- Measured on a CPU-only cloud machine (transformers, fp32): ~12-25 s per answer. Use a GPU, Ollama, or
  llama.cpp for real-time use, and lower `--image_max_side` / `--max_new_tokens` for speed.
- By default, the description of the previous frame is **not** given to the VLM. Small models tend to
  copy it (enable with `--context`). The trip memory still gives the "where is it going" view.
- Next step: the `label` mode produces semantic labels for the whole dataset. You can use them to
  distill VLM knowledge into a new head of the tiny CNN, so it runs on board.

## 6. Tests
```bash
python -m pytest vlm/tests -q     # no model needed: parsing, fusion, AI-deck stream, HTTP backends, radio link
```
