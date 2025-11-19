#!/usr/bin/env python3
"""
Frame-based Video Model Evaluation with Parallel Processing
Parallel evaluation of 200 video Q&A questions using frame extraction
"""

import os
import json
import base64
import requests
import cv2
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict
import time
from tqdm import tqdm

# ============ Configuration ============
API_KEY = "YOUR_API_KEY_HERE"
API_BASE = "https://api.example.com/v1"
MODEL = "gpt-4o-mini-2024-07-18"

# Video configuration
NUM_FRAMES = 16  # Extract 16 frames per video
VIDEO_BASE_PATH = "./videos/"

# Parallel processing configuration
NUM_WORKERS = 10  # Number of parallel threads
BATCH_SIZE = 10   # Questions per batch

# Output configuration
OUTPUT_FILE = f"./{MODEL}_results.json"
TEMP_FILE = f"./{MODEL}_results_temp.json"
SAVE_INTERVAL = 5  # Save every 5 questions


# ============ Video Processing Functions ============
def extract_frames_from_video(video_path: str, num_frames: int = 16) -> List[str]:
    """
    Extract evenly spaced frames from video and convert to base64

    Args:
        video_path: Path to video file
        num_frames: Number of frames to extract

    Returns:
        List of base64-encoded frames
    """
    base64_frames = []

    if not os.path.exists(video_path):
        print(f"Warning: Video file not found: {video_path}")
        return base64_frames

    video = cv2.VideoCapture(video_path)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        video.release()
        print(f"Warning: Unable to read video frames: {video_path}")
        return base64_frames

    # Calculate sampling indices
    if total_frames <= num_frames:
        sample_indices = list(range(total_frames))
    else:
        step = (total_frames - 1) / (num_frames - 1)
        sample_indices = [int(step * i) for i in range(num_frames)]
        sample_indices[-1] = total_frames - 1

    # Extract and encode frames
    for idx in sample_indices:
        video.set(cv2.CAP_PROP_POS_FRAMES, idx)
        success, frame = video.read()
        if not success:
            continue

        # Compress and encode
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        base64_frame = base64.b64encode(buffer).decode("utf-8")
        base64_frames.append(base64_frame)

    video.release()
    return base64_frames


# ============ API Call Functions ============
def call_model_api(question_data: Dict, frames: List[str]) -> Dict:
    """
    Call model API for video Q&A

    Args:
        question_data: Question data (includes question, options, etc.)
        frames: List of base64-encoded video frames

    Returns:
        Dictionary containing the answer
    """
    # Build prompt
    question = question_data["question"]
    options = question_data["options"]

    # Format options
    options_text = "\n".join([f"{chr(65+i)}. {opt}" for i, opt in enumerate(options)])

    prompt = f"""Please watch the video and answer the following multiple-choice question.

Question: {question}

Options:
{options_text}

Please provide your answer strictly in the following format:

Answer: [Your chosen option letter, e.g., A/B/C/D/E]
Explanation: [Brief explanation in less than 50 words]

Important:
1. You must choose one option from the given choices
2. Keep your explanation concise and clear
3. Strictly follow the format above"""

    # Build request content
    content = [{"type": "text", "text": prompt}]

    # Add video frames
    for frame_b64 in frames:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{frame_b64}"
            }
        })

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {API_KEY}"
    }

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": content
            }
        ],
        "temperature": 0.1  # Low temperature for stable output
    }

    try:
        response = requests.post(
            f"{API_BASE}/chat/completions",
            headers=headers,
            json=payload,
            timeout=120
        )

        if response.status_code == 200:
            result = response.json()
            if 'choices' in result and len(result['choices']) > 0:
                model_response = result['choices'][0]['message']['content']
                return {
                    "success": True,
                    "response": model_response,
                    "usage": result.get('usage', {})
                }
            else:
                return {
                    "success": False,
                    "error": "Invalid response format",
                    "response": ""
                }
        else:
            error_msg = response.text
            return {
                "success": False,
                "error": f"API error {response.status_code}: {error_msg}",
                "response": ""
            }

    except Exception as e:
        return {
            "success": False,
            "error": f"Request exception: {str(e)}",
            "response": ""
        }


# ============ Parse Model Output ============
def parse_model_output(response_text: str) -> Dict:
    """
    Parse model output to extract answer and explanation

    Args:
        response_text: Raw model output

    Returns:
        Dictionary containing answer and explanation
    """
    lines = response_text.strip().split('\n')
    answer = None
    explanation = None

    for line in lines:
        line = line.strip()
        # Support both English and Chinese formats
        if line.startswith('Answer:') or line.startswith('Answer:'):
            answer = line.split(':', 1)[-1].strip()
            # Extract letter (A/B/C/D/E)
            if answer and len(answer) > 0:
                answer = answer[0].upper()
        elif line.startswith('Explanation:'):
            explanation = line.split(':', 1)[-1].strip()

    return {
        "answer": answer,
        "explanation": explanation
    }


# ============ Process Single Question ============
def process_single_question(question_data: Dict) -> Dict:
    """
    Process single question: extract frames -> call API -> parse result

    Args:
        question_data: Question data

    Returns:
        Result dictionary
    """
    start_time = time.time()

    # Build video path
    video_file = question_data["video_file"]
    video_path = os.path.join(VIDEO_BASE_PATH, video_file)

    result = {
        "question_id": question_data["id"],
        "question": question_data["question"],
        "video_file": video_file,
        "model_answer": None,
        "model_answer_index": None,
        "model_explanation": None,
        "is_correct": False,
        "success": False,
        "error": None,
        "processing_time": 0
    }

    try:
        # 1. Extract video frames
        frames = extract_frames_from_video(video_path, NUM_FRAMES)

        if len(frames) == 0:
            result["error"] = "Failed to extract video frames"
            return result

        # 2. Call API
        api_result = call_model_api(question_data, frames)

        if not api_result["success"]:
            result["error"] = api_result["error"]
            return result

        # 3. Parse output
        parsed = parse_model_output(api_result["response"])
        result["model_answer"] = parsed["answer"]
        result["model_explanation"] = parsed["explanation"]
        result["raw_response"] = api_result["response"]

        # 4. Convert answer to index
        if parsed["answer"] and parsed["answer"] in "ABCDE":
            result["model_answer_index"] = ord(parsed["answer"]) - ord('A')

        result["success"] = True

    except Exception as e:
        result["error"] = f"Processing exception: {str(e)}"

    result["processing_time"] = time.time() - start_time
    return result


# ============ Save Progress ============
def save_progress(results: List[Dict], is_final: bool = False):
    """
    Save current progress to temporary or final file

    Args:
        results: Current results list
        is_final: Whether this is the final save
    """
    output_file = OUTPUT_FILE if is_final else TEMP_FILE

    # Sort by question_id
    sorted_results = sorted(results, key=lambda x: x["question_id"])

    # Calculate statistics
    success_count = sum(1 for r in sorted_results if r["success"])

    output_data = {
        "metadata": {
            "total_questions": len(sorted_results),
            "success_count": success_count,
            "model": MODEL,
            "num_frames": NUM_FRAMES,
            "num_workers": NUM_WORKERS,
            "last_update": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "results": sorted_results
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)


# ============ Load Existing Results ============
def load_existing_results() -> Dict[int, Dict]:
    """
    Load existing results from temporary or final file

    Returns:
        Dictionary {question_id: result}
    """
    existing_results = {}

    # Try loading from temporary file first
    load_file = TEMP_FILE if os.path.exists(TEMP_FILE) else OUTPUT_FILE

    if os.path.exists(load_file):
        try:
            with open(load_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for result in data.get("results", []):
                    # Only load successful results
                    if result.get("success", False):
                        existing_results[result["question_id"]] = result

            if existing_results:
                print(f"Loaded {len(existing_results)} completed questions from {load_file}")
        except Exception as e:
            print(f"Warning: Failed to load existing results: {e}")

    return existing_results


# ============ Batch Processing ============
def process_questions_parallel(questions: List[Dict], num_workers: int = 20) -> List[Dict]:
    """
    Process all questions in parallel (supports resume)

    Args:
        questions: List of questions
        num_workers: Number of parallel threads

    Returns:
        Results list
    """
    # Load existing results
    existing_results = load_existing_results()

    # Filter questions to process
    questions_to_process = [
        q for q in questions
        if q["id"] not in existing_results
    ]

    # Display info if there are completed questions
    if existing_results:
        print(f"Completed: {len(existing_results)} questions")
        print(f"To process: {len(questions_to_process)} questions")

    # Results list (including existing and new results)
    all_results = list(existing_results.values())
    results_lock = __import__('threading').Lock()
    completed_count = len(existing_results)

    if not questions_to_process:
        print("All questions completed!")
        return all_results

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks
        future_to_idx = {
            executor.submit(process_single_question, q): idx
            for idx, q in enumerate(questions_to_process)
        }

        # Use progress bar
        with tqdm(total=len(questions_to_process), desc="Processing questions") as pbar:
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    result = future.result()

                    with results_lock:
                        all_results.append(result)
                        completed_count += 1

                        # Save periodically
                        if completed_count % SAVE_INTERVAL == 0:
                            save_progress(all_results, is_final=False)
                            pbar.set_postfix_str(f"Saved {completed_count} questions")

                    pbar.update(1)

                    # Display progress info
                    if result["success"]:
                        status = "✓" if result.get("is_correct", False) else "✗"
                        pbar.set_postfix_str(
                            f"ID={result['question_id']} {status}"
                        )
                except Exception as e:
                    print(f"\nException processing question {idx}: {e}")
                    pbar.update(1)

    # Save one last time
    save_progress(all_results, is_final=False)

    # Sort by original order
    all_results.sort(key=lambda x: x["question_id"])
    return all_results


# ============ Main Function ============
def main():
    print("=" * 70)
    print("Frame-based Video Model Evaluation - Parallel Processing")
    print("=" * 70)

    # 1. Load questions
    questions_file = "./data/questions.json"
    print(f"\nLoading questions file: {questions_file}")

    with open(questions_file, 'r', encoding='utf-8') as f:
        questions = json.load(f)

    print(f"Successfully loaded {len(questions)} questions")

    # 2. Parallel processing
    print(f"\nStarting parallel processing (threads: {NUM_WORKERS})")
    print(f"   - Extracting {NUM_FRAMES} frames per video")
    print(f"   - Using model: {MODEL}")
    print()

    start_time = time.time()
    results = process_questions_parallel(questions, num_workers=NUM_WORKERS)
    total_time = time.time() - start_time

    # 3. Statistics
    print("\n" + "=" * 70)
    print("Evaluation Results Statistics")
    print("=" * 70)

    success_count = sum(1 for r in results if r["success"])

    print(f"Total questions:       {len(results)}")
    print(f"Successfully processed: {success_count} ({success_count/len(results)*100:.1f}%)")

    print(f"\nTotal time:            {total_time:.1f} seconds")
    print(f"Average per question:  {total_time/len(results):.1f} seconds")

    # 4. Save final results
    print(f"\nSaving final results to: {OUTPUT_FILE}")

    save_progress(results, is_final=True)

    print(f"Results saved")

    # Clean up temporary file
    if os.path.exists(TEMP_FILE):
        os.remove(TEMP_FILE)
        print(f"Temporary file cleaned up")

    # 5. Display some error cases
    failed_results = [r for r in results if not r["success"]]
    if failed_results:
        print(f"\nFailed cases ({len(failed_results)} total):")
        for r in failed_results[:5]:  # Show first 5
            print(f"   - Question ID {r['question_id']}: {r['error']}")

    print("\n" + "=" * 70)
    print("Evaluation complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
