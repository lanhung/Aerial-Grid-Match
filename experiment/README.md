# Replaying the development experiment

[中文说明](#中文运行说明) · [Project overview](../README.md) · [Zenodo](https://doi.org/10.5281/zenodo.25481990)

Use the **v0.2.0** source with the matching public results archive. Start in this directory. Use a separate environment for the earlier image-only tools, which pin different versions of OpenCV and NumPy.

## Run offline with the archived predictions

1. Download `aerial-grid-match-dev-v0.1.0.zip` and `aerial-grid-match-results-v0.2.0.zip` from the [development record](https://doi.org/10.5281/zenodo.25481990). Place both next to this README. The first file is identical to [the original archive](https://doi.org/10.5281/zenodo.25481991).
2. Use Python 3.11 or 3.12. Activate a clean virtual environment. Keep the image ZIP intact. Extract the results ZIP into this directory. The following commands use the original file names.

~~~bash
python -m pip install -r requirements.txt
python -m zipfile -e aerial-grid-match-results-v0.2.0.zip .
python -X utf8 scripts/replay.py
python -X utf8 scripts/restore_inputs.py
python -X utf8 scripts/smoke.py
python -X utf8 scripts/dashboard.py
~~~

Open `viewer.html` locally to inspect the 89 lineups. Click images to enlarge. Toggle the current and earlier windows, select a simulated grid rule, or reveal the scoring reference. The page embeds preview images. No web service is required.

The replay checks the released files, matches the original development ZIP hash, recalibrates on 64 main plus seven absent lineups and compares nine outputs in a temporary directory. Cross-platform rounding in unrounded per-candidate scores and margins is reported up to an absolute difference of 1e-15. Every choice, table and summary must agree. Exact byte hashes require preserving line endings. Do not use Python's optimization flags.

## What is in the experiment

- The two caption sentences guide Qwen2.5-VL-7B-Instruct in proposing image regions. An invalid proposal is replaced by a corner-based crop and marked. A window is a hypothesis about the evidence.
- Each candidate receives a visual score from full-image gradient matching and two local checks. On a board with the query, a crop and all four references, the model answers a yes/no question about each reference in forward and reverse order. Its contribution comes from the mean difference between yes and no log probabilities. The combined score is `0.68 G + 0.32 L + 0.055 tanh(delta / 2)`.
- A top score of at least 0.14 and a gap of at least 0.04 are required. Both orders must agree on the leading cell. An unresolved match retains all four cells. The simulated permissions allow either a 1 km parent square or a 500 m child square.
- The coordinate check uses archived anonymous cell outcomes only. The single-window baseline searches with the first window, an approximation to matching one explicit target. The whole-board model also ran with four cyclic permutations. The original order favored D in 83 of 89 cases.
- The paired variants mask the primary window or an equal-area control, remove directional or matched-length other characters, or remove a directional sentence. Across the 16 validation queries no final selection changed. Only 8 of 160 windows reached 0.5 IoU with previous machine proposals. Neither window set provides human ground truth.

Use `results/metrics.csv` with the `validation` group first. The `all` group contains calibration examples. The 18 rerun decisions were unchanged, while both windows stayed identical on 16 reruns. The same 16 sites supply two absent controls. No independent evaluation set was used.

## Optional local inference on Windows

The recorded run used a 6 GB RTX 3060 Laptop GPU with llama.cpp b7050, CUDA 12.4, 24 offloaded layers and Qwen2.5-VL-7B-Instruct in Q4_K_M with the Q8_0 vision projection. The original full-precision model was not compared. Model files and executables are excluded. Review the [model repository](https://huggingface.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF/tree/508edd0afaa66bb9e9f40587acc2184f02daf1f6) and [runtime release](https://github.com/ggml-org/llama.cpp/releases/tag/b7050) before downloading. The following optional commands require the results ZIP above. The first two use the network.

~~~powershell
python -X utf8 runtime/fetch.py hf
python -X utf8 runtime/fetch.py ll
python -X utf8 scripts/smoke.py --inference
python -X utf8 scripts/review.py
~~~

The desktop form requires Tk. Provide one 576 × 576 query and four different 800 × 800 references, JPEG or PNG, all north-up at 0.625 m per pixel. Provide two Chinese sentences and select a simulated rule. A local loopback server is started for the operation and stopped afterwards. Each report is written to a new directory. Additional checks with RootSIFT and ORB can withhold a simulated policy conclusion when evidence is weak. Raw development scores remain separate. No output authorizes real-world release.

Run `python -X utf8 scripts/rerun_model.py ../new-trial` for a fresh model experiment in a new directory. Add `--prepare-only` for an input check without inference. GPU, library and runtime differences can change scores, crops and timing.

## Separate evaluation templates

The three empty CSV templates under `proposal/` and `python scripts/benchmark.py --selftest` illustrate a separate protocol for 200 sites and four methods. The self-test uses synthetic rows. Do not substitute permission assignments or these development predictions for independently established reference classes. The published results contain no formal benchmark scores.

## 中文运行说明

在本目录把两个 ZIP 放在一起，仅解压结果包。按上方命令安装依赖并执行复算。第一步核验记录，无需显卡。还原图片后生成 viewer.html，可按开发区块、未决、窗口佐证等筛选。启动脚本默认使用本目录的 .venv 虚拟环境。

验证区共 16 个不同地点，另有 2 组复用查询的库外对照。融合方法正确定位 14 个，2 个未决。未决时保留全体候选，真实格保留率需结合候选数解释。开发组采用模拟许可，未实施人工审核或独立盲测。新样例报告加做证据检查，未决时不要据此推断安全。
