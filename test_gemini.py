#!/usr/bin/env python3
"""
Gemini Video Model Evaluation with Parallel Processing
Parallel evaluation of 200 video Q&A questions using Gemini
"""

import os
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict
from tqdm import tqdm
from google import genai

API_KEY = "YOUR_GEMINI_API_KEY_HERE"  # totalAPI key

MODEL = "gemini-3-pro-preview"  # or "gemini-2.5-pro-preview-03-25"
VIDEO_BASE_PATH = "./videos/"

# Parallel processing configuration
NUM_WORKERS = 10  # Gemini，3total
MAX_RETRIES = 5
RETRY_DELAY = 2  # seconds

# Output configuration
OUTPUT_FILE = f"./{MODEL}_results.json"
TEMP_FILE = f"./{MODEL}_results_temp.json"
SAVE_INTERVAL = 5  # 5totalquestions


client = genai.Client(api_key=API_KEY)


def call_gemini_api(question_data: Dict) -> Dict:
    """
    Call Gemini API for video Q&A (direct video upload)

    Args:
        question_data: questions（question, options）

    Returns:
    """

    # Build video path
    video_file = question_data["video_file"]
    video_path = os.path.join(VIDEO_BASE_PATH, video_file)

    if not os.path.exists(video_path):
        return {
            "success": False,
            "error": f"Video file not found: {video_path}",
            "response": ""
        }

    # Build prompt (same format as qwen)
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

    try:
        # 1. Upload video file
        for attempt in range(MAX_RETRIES):
            try:
                video_file_obj = client.files.upload(file=video_path)

                # Wait for video processing
                while video_file_obj.state.name == "PROCESSING":
                    time.sleep(1)
                    video_file_obj = client.files.get(name=video_file_obj.name)

                if video_file_obj.state.name == "FAILED":
                    return {
                        "success": False,
                        "error": "Video upload failed",
                        "response": ""
                    }
                break

            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                else:
                    return {
                        "success": False,
                        "error": f"Video upload failed: {str(e)}",
                        "response": ""
                    }

        # 2. Call API to generate response
        for attempt in range(MAX_RETRIES):
            try:
                response = client.models.generate_content(
                    model=MODEL,
                    contents=[video_file_obj, prompt],
                )

                return {
                    "success": True,
                    "response": response.text,
                    "usage": {}  # Gemini APIusage
                }

            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY)
                else:
                    return {
                        "success": False,
                        "error": f"API call failed: {str(e)}",
                        "response": ""
                    }

    except Exception as e:
        return {
            "success": False,
            "error": f"Request exception: {str(e)}",
            "response": ""
        }


def parse_model_output(response_text: str) -> Dict:
    """
    Parse model output to extract answer and explanation

    Args:
        response_text: 

    Returns:
        answerexplanation
    """
    lines = response_text.strip().split('\n')
    answer = None
    explanation = None

    for line in lines:
        line = line.strip()
        # Support both English and Chinese formats
        if line.startswith('：') or line.startswith(':') or \
           line.startswith('Answer:') or line.startswith('Answer：'):
            answer = line.split('：', 1)[-1].split(':', 1)[-1].strip()
            # Extract letter (A/B/C/D/E)
            if answer and len(answer) > 0:
                answer = answer[0].upper()
        elif line.startswith('：') or line.startswith(':') or \
             line.startswith('Explanation:') or line.startswith('Explanation：'):
            explanation = line.split('：', 1)[-1].split(':', 1)[-1].strip()

    return {
        "answer": answer,
        "explanation": explanation
    }


def process_single_question(question_data: Dict) -> Dict:
    """
    Process single question: upload video -> call API -> parse result

    Args:
        question_data: questions

    Returns:
    """
    start_time = time.time()

    result = {
        "question_id": question_data["id"],
        "question": question_data["question"],
        "video_file": question_data["video_file"],
        "correct_answer_index": question_data["correct_answer_index"],
        "correct_answer": question_data["correct_answer"],
        "model_answer": None,
        "model_answer_index": None,
        "model_explanation": None,
        "is_correct": False,
        "success": False,
        "error": None,
        "processing_time": 0
    }

    try:
        api_result = call_gemini_api(question_data)

        if not api_result["success"]:
            result["error"] = api_result["error"]
            return result

        parsed = parse_model_output(api_result["response"])
        result["model_answer"] = parsed["answer"]
        result["model_explanation"] = parsed["explanation"]
        result["raw_response"] = api_result["response"]

        if parsed["answer"] and parsed["answer"] in "ABCDE":
            result["model_answer_index"] = ord(parsed["answer"]) - ord('A')
            result["is_correct"] = (result["model_answer_index"] == question_data["correct_answer_index"])

        result["success"] = True

    except Exception as e:
        result["error"] = f": {str(e)}"

    result["processing_time"] = time.time() - start_time
    return result


def save_progress(results: List[Dict], is_final: bool = False):
    """
    Save current progress to temporary or final file

    Args:
        results: Results list
        is_final: 
    """
    output_file = OUTPUT_FILE if is_final else TEMP_FILE

    # Sort by question_id
    sorted_results = sorted(results, key=lambda x: x["question_id"])

    # Calculate statistics
    success_count = sum(1 for r in sorted_results if r["success"])
    correct_count = sum(1 for r in sorted_results if r["is_correct"])

    output_data = {
        "metadata": {
            "total_questions": len(sorted_results),
            "success_count": success_count,
            "correct_count": correct_count,
            "accuracy": correct_count / success_count * 100 if success_count > 0 else 0,
            "model": MODEL,
            "num_workers": NUM_WORKERS,
            "last_update": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "results": sorted_results
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)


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
                print(f"✓  {load_file}  {len(existing_results)} totalCompletedquestions")
        except Exception as e:
            print(f"⚠️  Failed to load existing results: {e}")

    return existing_results


def process_questions_parallel(questions: List[Dict], num_workers: int = 3) -> List[Dict]:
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
        print(f"📋 Completed: {len(existing_results)} questions")
        print(f"🔄 To process: {len(questions_to_process)} questions")

    all_results = list(existing_results.values())
    results_lock = __import__('threading').Lock()
    completed_count = len(existing_results)

    if not questions_to_process:
        print("✅ questionsCompleted！")
        return all_results

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks
        future_to_idx = {
            executor.submit(process_single_question, q): idx
            for idx, q in enumerate(questions_to_process)
        }

        # Use progress bar
        with tqdm(total=len(questions_to_process), desc="questions") as pbar:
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
                            pbar.set_postfix_str(f"💾 Saved {completed_count} questions")

                    pbar.update(1)

                    # Display progress info
                    if result["success"]:
                        status = "✓" if result["is_correct"] else "✗"
                        pbar.set_postfix_str(
                            f"ID={result['question_id']} {status}"
                        )
                except Exception as e:
                    print(f"\nquestions {idx} : {e}")
                    pbar.update(1)

    # Save one last time
    save_progress(all_results, is_final=False)

    # Sort by original order
    all_results.sort(key=lambda x: x["question_id"])
    return all_results


def main():
    print("=" * 70)
    print("Gemini Video Model Evaluation - Parallel Processing")
    print("=" * 70)

    # 1. Load questions
    questions_file = "./questions_en.json"
    print(f"\n📖 Load questions: {questions_file}")

    with open(questions_file, 'r', encoding='utf-8') as f:
        questions = json.load(f)

    print(f"✓  {len(questions)} questions")

    # 2. Parallel processing
    print(f"\n🚀 Parallel processing (threads: {NUM_WORKERS})")
    print(f"   - Gemini processes complete videos directly")
    print(f"   - Using model: {MODEL}")
    print()

    start_time = time.time()
    results = process_questions_parallel(questions, num_workers=NUM_WORKERS)
    total_time = time.time() - start_time

    # 3. Statistics
    print("\n" + "=" * 70)
    print("📊 Evaluation Results Statistics")
    print("=" * 70)

    success_count = sum(1 for r in results if r["success"])
    correct_count = sum(1 for r in results if r["is_correct"])

    print(f"questions:      {len(results)}")
    print(f"Successfully processed:      {success_count} ({success_count/len(results)*100:.1f}%)")
    print(f"Correct answers:      {correct_count} ({correct_count/len(results)*100:.1f}%)")

    if success_count > 0:
        accuracy = correct_count / success_count * 100
        print(f"Accuracy:        {accuracy:.2f}%")

    print(f"\nTotal time:        {total_time:.1f} seconds")
    print(f"questions:      {total_time/len(results):.1f} seconds")

    # 4. Save final results
    print(f"\n💾 Save final results: {OUTPUT_FILE}")

    save_progress(results, is_final=True)

    print(f"✓ Saved")

    # Clean up temporary file
    if os.path.exists(TEMP_FILE):
        os.remove(TEMP_FILE)
        print(f"✓ Clean up temporary file")

    # 5. Display some error cases
    failed_results = [r for r in results if not r["success"]]
    if failed_results:
        print(f"\n⚠️  Failed cases ({len(failed_results)} total):")
        for r in failed_results[:5]:  # Show first 5
            print(f"   - questionsID {r['question_id']}: {r['error']}")

    print("\n" + "=" * 70)
    print("✅ Evaluation complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
