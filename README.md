# SIV-Bench-Hard

This directory contains the code for evaluating video understanding models on SIV-Bench-Hard.

## Data release and versioning

The authoritative SIV-Bench-Hard inputs are the 200 standalone clips named
`video_000.mp4` through `video_199.mp4`. Download `videos.zip` from the
[GitHub Releases page](https://github.com/kfq20/sivbench-hard/releases) and
extract it in the repository root. The archive checksum is recorded in
[`SHA256SUMS`](SHA256SUMS).

[`data/hard_mapping.csv`](data/hard_mapping.csv) provides the explicit mapping
from every Hard ID to its source-relative identifier, together with the
question, correct answer, per-video SHA-256 checksum, and file size. The source
identifier is provenance metadata; the released `video_NNN.mp4` file and its
checksum are the authoritative evaluation input.

The public 8,728-row `SIV-Bench-QA.tsv` belongs to an earlier SIV-Bench data
version. Its `video_path` column must **not** be used to reconstruct or infer
the SIV-Bench-Hard video mapping. In particular, matching Hard records to that
TSV by question text can lead to unrelated clips. The ACL paper reports the
later, human-verified 5,455-QA version of the full benchmark; this Hard release
contains only the dedicated 200-question subset.

The Hard clips were exported separately from the internal `tiktok_subtitle`
source tree. They should not be assumed to be byte-identical to any one of the
current Hugging Face `origin`, `w_sub`, or `wo_sub` directories. Use the release
archive for reproducible Hard evaluation.

## Configuration

Before running the scripts, you need to configure the following settings:

### 1. API Keys

Replace the placeholder API keys in the Python scripts with your actual keys:

**For OpenAI-compatible APIs** (in `test_others.py`, `evaluate_reasoning.py`):
```python
API_KEY = "YOUR_API_KEY_HERE"  # Replace with your actual API key
API_BASE = "https://api.example.com/v1"  # Replace with your API endpoint
```

**For Google Gemini API** (in `test_gemini.py`):
```python
API_KEY = "YOUR_GEMINI_API_KEY_HERE"  # Replace with your Gemini API key
```

### 2. File Paths

Update the paths in each script to match your local setup:

```python
# Example: Update these paths
VIDEO_BASE_PATH = "./videos/"  # Path to your video files
OUTPUT_FILE = "./results.json"  # Path for output files
QUESTIONS_FILE = "./data/questions.json"  # Path to questions file
```

### 3. Video Files

Download `videos.zip` from the
[Releases page](https://github.com/kfq20/sivbench-hard/releases), verify it
against `SHA256SUMS`, and extract it in the repository root. This creates the
`videos/` directory containing all 200 files. Video filenames correspond to
the entries in `data/questions.json` and `data/hard_mapping.csv`.

## Directory Structure

```
.
├── data/
│   ├── questions.json          # Question dataset
│   ├── human_gt.json           # Human ground truth annotations
│   └── hard_mapping.csv        # Hard ID, provenance, answer, and checksums
├── human_results/              # Human annotation results
│   ├── human1.json
│   ├── human2.json
│   └── human3.json
├── model_results/              # Model evaluation results
├── llm_judge_results/          # LLM judge evaluation results
├── SHA256SUMS                  # Checksum for the release video archive
├── videos/                     # Extracted release videos
├── test_others.py              # Frame-based model evaluation script
├── test_gemini.py              # Gemini video evaluation script
├── evaluate_reasoning.py       # LLM judge evaluation script
├── evaluate_accuracy.py        # Accuracy evaluation script
└── sanitize_for_anonymous_repo.py  # Sanitization script

```

## Running Evaluations

### Model Evaluation

```bash
# Evaluate with frame extraction (e.g., GPT-4V, Qwen)
python test_others.py

# Evaluate with Gemini (direct video upload)
python test_gemini.py
```

### LLM Judge Evaluation

```bash
# Evaluate reasoning quality
python evaluate_reasoning.py
```

### Accuracy Evaluation

```bash
# Compare model results with human ground truth
python evaluate_accuracy.py -m model_results/your_model.json -n YourModelName
```

## Dependencies

Install required packages:

```bash
pip install opencv-python requests tqdm openai google-generativeai
```

## Notes

- Ensure you have sufficient API credits before running large-scale evaluations
- The scripts support parallel processing to speed up evaluation
- Progress is automatically saved, allowing you to resume interrupted evaluations
- All absolute paths have been sanitized for anonymous submission
