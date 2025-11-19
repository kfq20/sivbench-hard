# Human Evaluation Benchmark - Setup Instructions

This directory contains the code for evaluating video understanding models on social relation reasoning tasks.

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

Place your video files in the `videos/` directory. Video files should be named according to the format specified in `data/questions.json` (e.g., `video_000.mp4`, `video_001.mp4`, etc.).

## Directory Structure

```
.
├── data/
│   ├── questions.json          # Question dataset
│   └── human_gt.json           # Human ground truth annotations
├── human_results/              # Human annotation results
│   ├── human1.json
│   ├── human2.json
│   └── human3.json
├── model_results/              # Model evaluation results
├── llm_judge_results/          # LLM judge evaluation results
├── videos/                     # Video files (not included)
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