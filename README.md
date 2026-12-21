# Aerial Grid Match

**航片网格定位与证据标注** · Iowa NAIP · 2019 ↔ 2021 · v0.1.0

Given a 2021 aerial photograph and four 2019 reference images, which reference best explains the road junctions, stream bends or field edges in the photograph? Aerial Grid Match provides a pixel-based baseline, localized evidence checks and a viewer for the machine-annotated development dataset.

The development set has **100 sites, 110 lineups, 540 JPEGs and 200 proposed evidence regions**. Ten queries reappear with a different set of four candidates that excludes the matching location. It contains no human gold labels. A separate evaluation split, explicit coordinates and model weights are excluded.

## Quick start

Use Python 3.11 or newer. The verifier uses only the standard library. Put `aerial-grid-match-dev-v0.1.0.zip` next to this repository and run the following commands from the repository root. Keep the archive zipped. Output files must have new names.

```bash
python tools/verify.py ../aerial-grid-match-dev-v0.1.0.zip --viewer viewer.html
```

Open `viewer.html` locally. Search by ID or Chinese caption, filter lineups, toggle the two evidence regions, or click a photograph to enlarge it. The HTML embeds the JPEGs and can be large.

The data archive is versioned separately from the code. Its expected SHA-256 digest is `bb578018c19f182d9857f87ffad740bea6dd6b5f8ec96bc5be4bdcd5412037b2`. The verifier checks the digest, per-member hashes, the link between inputs and labels, text spans and COCO coordinates. A dataset DOI will be added here after registration.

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

输入清单位于数据包的 `inputs.jsonl`，含待审图、四张参照和两句中文描述。按 event_id 关联机器标注。重复查询与配对版本按 site_id 分组，不能跨训练与评估分区。标注框采用左上原点，右下边界不含。COCO 文件使用左、上、宽、高。算法仅比较图像像素。机器复判和局部框复算使用了既有记录。

本版仅提供开发数据的核验、匹配、证据检查与浏览流程。没有运行 Qwen 推理，没有进行双人独立标注。请勿将证据不足或库外拒识解释为没有位置泄露风险。
