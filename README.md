# Aerial Grid Match

**航片网格定位与证据标注** · Iowa NAIP · 2019 ↔ 2021 · v0.3.0

Given a 2021 aerial photograph and four 2019 reference images, which reference best explains the road junctions, stream bends or field edges in the photograph? Aerial Grid Match provides a pixel-based baseline, localized evidence checks and a viewer for the machine-annotated development dataset.

The development set has **100 sites, 110 lineups, 540 JPEGs and 200 proposed evidence regions**. Ten queries reappear with a different set of four candidates that excludes the matching location. It contains no human gold labels. A separate evaluation split, explicit coordinates and model weights are excluded.

## Native BF16 and multiscale matching · v0.3.0

[Run or replay the matcher](matcher/README.md) · [Development data and results](https://doi.org/10.5281/zenodo.25481990) · [Previous code](https://github.com/lanhung/Aerial-Grid-Match/tree/v0.2.0)

The new matcher uses Qwen2.5-VL for named points and boxes, then checks image alignment at multiple scales. It selected the correct cell in 75 of 80 development lineups and deferred on five. It made no selections on nine reused queries with the match removed. The earlier native BF16 prototype selected 72 of 80 correctly. Development results informed the choice of method.

The new [guide](matcher/README.md) covers offline replay of 19 comparisons, optional image-based verification and a local GPU command that produces an annotated HTML report. The [v0.2.0 experiment](experiment/README.md) below uses a different inference setup.

v0.3.0 新增多尺度定位、证据框和定位点核对、三种基线与消融实验。可在无显卡环境复算开发集结果，也可用本地显卡处理新样例。[中文运行说明](matcher/README.md#中文运行说明)

## Development experiment · v0.2.0

[Data and results on Zenodo](https://doi.org/10.5281/zenodo.25481990) · [Experiment guide](experiment/README.md) · [Data credits](PROVENANCE.md)

The v0.2.0 experiment uses 80 of the 100 public development sites. A spatial block containing 16 sites was set aside for validation and 64 sites were used to calibrate thresholds. Nine additional lineups omit the true reference and reuse existing queries.

| Method | Correct selections out of 16 | Wrong selections | Unresolved | False matches on 2 absent lineups |
|---|---:|---:|---:|---:|
| Full-image gradient matching | 15 | 0 | 1 | 0 |
| Single-window matching | 14 | 0 | 2 | 1 |
| Whole-board Qwen2.5-VL choice | 4 | 12 | 0 | 2 |
| Visual and language fusion | 14 | 0 | 2 | 0 |

Adding the model did not improve the number of correct selections over full-image gradient matching on this block. Results describe location matching within the development set. The experiment did not measure real-world disclosure errors or human review performance.

The original image-only workflow remains available below.

## Quick start

Use Python 3.11 or newer. The verifier uses only the standard library. Put `aerial-grid-match-dev-v0.1.0.zip` next to this repository and run the following commands from the repository root. Keep the archive zipped. Output files must have new names.

```bash
python tools/verify.py ../aerial-grid-match-dev-v0.1.0.zip --viewer viewer.html
```

Open `viewer.html` locally. Search by ID or Chinese caption, filter lineups, toggle the two evidence regions, or click a photograph to enlarge it. The HTML embeds the JPEGs and can be large.

The data archive is versioned separately from the code. Its expected SHA-256 digest is `bb578018c19f182d9857f87ffad740bea6dd6b5f8ec96bc5be4bdcd5412037b2`. The verifier checks the digest, per-member hashes, the link between inputs and labels, text spans and COCO coordinates. The [original dataset DOI](https://doi.org/10.5281/zenodo.25481991) identifies the exact ZIP used here.

## Run the matching baseline

In a dedicated Python environment install the tested dependencies. The matching run reads image bytes via the answer-free input manifest. No API key, network connection, GPU or model weights are needed for inference.

```bash
python -m pip install -r requirements.txt
python tools/match.py ../aerial-grid-match-dev-v0.1.0.zip predictions.jsonl --workers 3
```

RootSIFT and a directional-gradient template vote on the four references. ORB can resolve a disagreement. A candidate must be supported by two methods whose estimated translations differ by at most 16 pixels. Low support leaves the decision open. Each JSONL record contains the image-only choice, individual votes and alignment evidence.

To check the existing machine annotations, run the following command separately.

```bash
python tools/match.py ../aerial-grid-match-dev-v0.1.0.zip replay.jsonl --audit
```

Audit mode combines new votes with **archived AI review decisions** and evaluates the stored boxes. It reads annotations. It cannot regenerate free-text notes or substitute for a blind evaluation. Local checks use half-resolution gradient fields with a small shift search. A box supports the selected reference if it ranks first with correlation at least 0.25 and leads the runner-up by at least 0.05. Numerical details can vary by OpenCV version and platform.

| Development check | Count |
|---|---:|
| Image-only consensus on a unique candidate | 37 of 110 lineups |
| Remaining lineups assessed visually by AI | 73 of 110 |
| Main queries with a unique proposal after arbitration | 99 of 100 |
| Alternative lineups rejected / left uncertain | 5 / 5 of 10 |

These are workflow counts. The final proposals reuse visual assessments. No independent accuracy, real-world privacy guarantees or human agreement metrics are claimed. The two simulated permissions change only the allowed grid size. They must not be counted as separate observations or used to claim a balanced leakage benchmark.

## Other tools

- [Collection scripts](collection/README.md) describe the optional Linux workflow for new NAIP samples. The released ZIP is sufficient for matching.
- [Local web viewer](web/README.md) loads one lineup at a time via a loopback-only Tornado server.
- [Data provenance and credits](PROVENANCE.md) describes the source data. Original coordinates, private review materials and deployment credentials are excluded.

## 中文说明

输入清单位于数据包的 `inputs.jsonl`，含待审图、四张参照和两句中文描述。按 event_id 关联机器标注。重复查询与配对版本按 site_id 分组，不能跨训练与评估分区。标注框采用左上原点，右下边界不含。COCO 文件使用左、上、宽、高。原有匹配基线仅比较图像像素。机器复判和局部框复算使用了既有记录。

v0.2.0 新增本地 Qwen2.5-VL 推理、对照实验、证据复算和单件审查工具。标注和复核均由机器执行。[实验说明与运行步骤](experiment/README.md)包括已知局限。请勿将证据不足或库外拒识解释为没有位置泄露风险。
