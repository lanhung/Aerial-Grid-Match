# Native BF16 matching and development replay

[中文运行说明](#中文运行说明) · [Development records on Zenodo](https://doi.org/10.5281/zenodo.25481990) · [Source credits](../PROVENANCE.md)

This directory implements the native Qwen2.5-VL BF16 comparison (AGM-23.1) and the multiscale matcher (AGM-23.2). The default profile uses named points and boxes from Qwen. It omits the per-candidate yes/no logits. Its output is one cell or a deferral that retains all four cells.

## Reproduce the development results

Use Python 3.11 or later. Run from the **repository root**. Leave each downloaded ZIP intact in the parent directory. The score replay and tests require only the standard library.

```sh
python -m unittest matcher.test_matcher
python -m matcher.replay ../aerial-grid-match-results-v0.3.0.zip --output replay-v3
```

Replay verifies the archive digest, recalculates the two threshold pairs using only the 64 calibration sites and 7 reused absent lineups, then compares all 19 sets of counts against the saved tables. The new output directory contains `metrics.json` and `predictions.csv`. The identifiers in this CSV are the same as those in the earlier public releases.

To recalculate geometry from the original pixels and cached Qwen responses, use a separate environment and add the v0.1.0 image archive.

```sh
python -m pip install -r matcher/requirements.txt
python -m matcher.replay ../aerial-grid-match-results-v0.3.0.zip --images ../aerial-grid-match-dev-v0.1.0.zip
```

The pixel check compares the proposed evidence windows and final default choices for 89 lineups. Floating-point and keypoint differences may occur across OpenCV builds.

## Run a new case

Use a CUDA environment with BF16 support. Tested with an RTX 4090, PyTorch 2.6.0 and the [Qwen2.5-VL-7B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5). Supply an existing local checkpoint directory. The program uses offline model loading. No model weights are distributed.

Put five different, north-up RGB images at 0.625 m per pixel and a UTF-8 description in a directory named `case`.

| Name | Contents |
|---|---|
| `query.jpg` | 576 × 576 query |
| `A.jpg`, `B.jpg`, `C.jpg`, `D.jpg` | Four 800 × 800 reference cells |
| `说明.txt` | Two short Chinese sentences separated by 。 describing visible features. Omit coordinates and personal information |

Use exactly one lowercase .jpg, .jpeg or .png extension per image. Use an unused output path.

```sh
python -m pip install -r matcher/requirements-gpu.txt
python -m matcher.review case report --model ../models/Qwen2.5-VL-7B-Instruct --arm SIM-P1
python -m matcher.review case report-comparison --model ../models/Qwen2.5-VL-7B-Instruct --arm SIM-S1 --compare
```

Open `review.html` locally. It embeds the images. Keep this file and `result.json` private when processing private inputs. The JSON includes input hashes, raw responses, evidence and reasons for deferral. The optional comparison runs the whole-board control, single-target match, candidate-order checks and paired interventions. The shorter caption for a new case uses the first sentence. The coordinate control abstains on inputs without explicit fields. No coordinate-injection control is fabricated for new inputs.

The simulation treats an accepted cell as 500 m. The example thresholds are 1,000 m for SIM-P1 and 500 m for SIM-S1. Unresolved cases always return REVIEW. The flags are research outputs with no real-world authorization effect.

## Development results

Each main lineup contains its matching reference. A correct selection, wrong selection and deferral are mutually exclusive. An absent lineup reuses a query with four distractors. A false match on one of these lineups is counted separately.

| Method | Correct / 80 | Wrong | Deferred | False matches / 9 absent |
|---|---:|---:|---:|---:|
| Coordinate fields removed | 0 | 0 | 80 | 0 |
| Single named target | 44 | 5 | 31 | 0 |
| Whole-board Qwen, original order | 25 | 54 | 1 | 9 |
| Full-image gradient only | 73 | 0 | 7 | 0 |
| AGM-23.1 prototype | 72 | 0 | 8 | 0 |
| AGM-23.1 with primary window masked | 57 | 0 | 23 | 1 |
| AGM-23.1 with control window masked | 70 | 0 | 10 | 0 |
| AGM-23.2 with candidate logits | 75 | 0 | 5 | 0 |
| AGM-23.2 without point proposals | 58 | 0 | 22 | 0 |
| AGM-23.2 without box repair and small boxes | 74 | 0 | 6 | 0 |
| AGM-23.2 spatial decision before evidence checks | 76 | 0 | 4 | 0 |
| **AGM-23.2 default, without candidate logits** | **75** | **0** | **5** | **0** |

AGM-23.1 combines global gradients, two local windows and model scores in forward and reversed candidate order. The single-target and prototype cutoffs use a fixed grid search on calibration cases. The paired interventions include masking an evidence region or a same-size control, removing directional or matched control characters, and shortening the description. Field A is a separate positive control with location information supplied. The cached field outputs are categorical. The imagery package withholds precise geography.

AGM-23.2 combines three gradient scales, a RootSIFT translation vote and tile agreement. At least one named proposal must align better than competing cells. A weaker geometric match can require two supported regions. The spatial-only diagnostic removes this evidence requirement. The default profile retains it and saves the extra model comparisons because the full and reduced profiles tied on the development totals.

The prototype selected 59/64 calibration and 13/16 validation sites correctly. The default selected 61/64 and 14/16 respectively. Four deferred cases became correct and one correct case became deferred. The validation block has already informed method development. The small counts and repeated comparisons limit generalization. These are machine-referenced location results. No independent test materials, human judgments or real-world disclosure measurements are provided.

## 中文运行说明

在仓库根目录执行上面的命令。只复算表格时，下载 v0.3.0 结果包即可，不需要显卡。加上 v0.1.0 图像包和 `--images` 参数可以从像素重算几何特征。开发集共 80 个地点，另有 9 组复用查询图的无匹配对照。所有分组和对照都采用已公开的开发编号。

新样例需要本地 Qwen 权重和支持 BF16 的显卡。输入一张 576 × 576 查询图、四张 800 × 800 参照图及两句中文描述。图像北向上，分辨率保持一致。运行后打开输出目录的 `review.html` 查看证据框。加 `--compare` 可在 `result.json` 中查看基线和消融实验。证据不足时保留四格。模拟结果不能作为实际放行依据。
