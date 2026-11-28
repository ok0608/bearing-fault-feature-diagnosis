# Rolling Bearing Fault Diagnosis

A reproducible Python pipeline for rolling-bearing fault classification using multi-domain feature extraction, mutual-information feature selection, PCA dimensionality reduction, and an RBF-kernel SVM.

## Project structure

```text
.
├── data/
│   ├── raw/                 # Four CWRU MATLAB vibration records
│   └── processed/           # Extracted feature table and dataset metadata
├── results/
│   ├── figures/              # Experiment figures
│   ├── 实验指标.csv
│   ├── 混淆矩阵.csv
│   ├── 互信息特征排序.csv
│   └── 实验配置.json
├── src/
│   └── pipeline.py           # End-to-end processing and classification
├── 数据说明.txt
├── 文献与数据来源.txt
├── requirements.txt
└── .gitignore
```

## Dataset

The project uses four drive-end vibration records from the Case Western Reserve University (CWRU) Bearing Data Center:

| File | Class |
|---|---|
| `97.mat` | Normal |
| `105.mat` | Inner-race fault |
| `118.mat` | Rolling-element fault |
| `130.mat` | Outer-race fault |

The original records have different sampling rates. The pipeline resamples the 48 kHz normal record to 12 kHz and processes all records at 12 kHz. More details are provided in `数据说明.txt` and `文献与数据来源.txt`.

## Requirements

Python 3.9 or later is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

From the repository root:

```bash
python src/pipeline.py --data_dir data/raw --output_dir results
```

The pipeline reads the raw `.mat` files, creates fixed-length windows, extracts 15 time- and frequency-domain features, performs a time-ordered train/test split within each record, fits standardization and mutual-information feature selection on the training set, applies PCA, trains an RBF-SVM classifier, and writes evaluation results.

## Experimental configuration

- Drive-end vibration signal
- Unified sampling frequency: 12,000 Hz
- Window length: 1,024 samples, non-overlapping
- Per-record chronological split: first 70% for training, remaining 30% for testing
- Candidate features: 15
- Mutual-information selection: top 8 features
- PCA cumulative explained-variance threshold: 95%
- RBF-SVM: `C=10`, `gamma=scale`

## Results and limitations

The included result files report the current run on the four supplied records. All records represent a limited set of operating conditions; each class is represented by one source record, and the test windows come from the later portion of the same record used for training. Therefore, the reported scores should not be interpreted as evidence of generalization to unseen machines, loads, speeds, acquisition sessions, or fault severities. A stronger evaluation would require independent records and record-level or condition-level held-out testing.

## Data provenance

The CWRU Bearing Data Center is the source of the vibration dataset. See `文献与数据来源.txt` for the source link and record notes.
