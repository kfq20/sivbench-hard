#!/usr/bin/env python3

import json
import time
import sys
import os
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from openai import OpenAI

API_KEY = "YOUR_API_KEY_HERE"
BASE_URL = "https://api.example.com/v1"
JUDGE_MODEL = "gpt-4o-mini-2024-07-18"

# Parallel processing configuration
NUM_WORKERS = 50
MAX_RETRIES = 3
RETRY_DELAY = 2
SAVE_INTERVAL = 10  # 10questions

# Data paths
HUMAN1_FILE = "./human_results/human1.json"
HUMAN2_FILE = "./human_results/human2.json"
HUMAN3_FILE = "./human_results/human3.json"
QUESTIONS_FILE = "./questions_en.json"

DEFAULT_MODEL_FILES = [
    "./model_results/gemini_pro_results.json",
    "./model_results/qwen25_7b_results.json"
]

# Output directory
OUTPUT_DIR = "./llm_judge_results"

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


JUDGE_PROMPT_TEMPLATE = """You are an expert evaluator assessing the quality of AI model reasoning compared to human reasoning.

**Task Context:**
Question: {question}
Options: {options}

**Human References (3 human reasonings):**
Human 1: {human1_reason}
Human 2: {human2_reason}
Human 3: {human3_reason}

**Model Response to Evaluate:**
Model: {model_name}
Model's Answer: {model_answer}
Model's Reasoning: {model_reason}

**Evaluation Instructions:**
Please evaluate the model's reasoning quality across the following dimensions. Remember, we assume human-centered AI development, so human reasoning processes are the gold standard to approximate, even if a human's choice is incorrect.

Rate each dimension on a scale of 1-5:
- 1: Very Poor
- 2: Poor
- 3: Fair
- 4: Good
- 5: Excellent

**Evaluation Dimensions:**

1. **Relevance ()**: Does the reasoning address the key aspects of the question and video content?

2. **Alignment with Human Reasoning ()**: How similar is the model's reasoning process to the human references? Does it consider similar factors and perspectives?

3. **Logical Coherence ()**: Is the reasoning logically sound and internally consistent?

4. **Depth of Analysis ()**: Does the reasoning show deep understanding of social relations, emotions, and context?

5. **Conciseness ()**: Is the reasoning clear and concise without unnecessary verbosity?

**Response Format (JSON only):**
{{
  "relevance": {{
    "score": <1-5>,
    "justification": "<brief explanation>"
  }},
  "alignment_with_human": {{
    "score": <1-5>,
    "justification": "<brief explanation>"
  }},
  "logical_coherence": {{
    "score": <1-5>,
    "justification": "<brief explanation>"
  }},
  "depth_of_analysis": {{
    "score": <1-5>,
    "justification": "<brief explanation>"
  }},
  "conciseness": {{
    "score": <1-5>,
    "justification": "<brief explanation>"
  }},
  "overall_score": <average of 5 dimensions>,
  "overall_comment": "<2-3 sentences summarizing the model's reasoning quality>"
}}

Respond ONLY with valid JSON. Do not include any text before or after the JSON.
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description='LLM Judge - ',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
:
  %(prog)s  # 
  %(prog)s model1.json model2.json  # 
  %(prog)s model_results/*.json  # 
        """
    )

    parser.add_argument(
        'model_files',
        nargs='*',
        help='（JSON）'
    )

    parser.add_argument(
        '--workers',
        type=int,
        default=NUM_WORKERS,
        help=f'threads（: {NUM_WORKERS}）'
    )

    return parser.parse_args()


def get_model_name_from_file(model_file, model_data):
    """

    Args:
        model_file: 
        model_data: 

    Returns:
    """
    if 'metadata' in model_data and 'model' in model_data['metadata']:
        return model_data['metadata']['model']

    basename = os.path.basename(model_file)
    name = basename.replace('_results.json', '').replace('.json', '')
    return name


def load_data(model_files):
    """
    、questions

    Args:
        model_files: 

    Returns:
        human1, human2, human3, questions, models_data
    """
    print("📖 ...")

    with open(HUMAN1_FILE, 'r', encoding='utf-8') as f:
        human1 = json.load(f)
    with open(HUMAN2_FILE, 'r', encoding='utf-8') as f:
        human2 = json.load(f)
    with open(HUMAN3_FILE, 'r', encoding='utf-8') as f:
        human3 = json.load(f)
    with open(QUESTIONS_FILE, 'r', encoding='utf-8') as f:
        questions = json.load(f)

    print(f"✓ questions")

    models_data = []
    for model_file in model_files:
        if not os.path.exists(model_file):
            print(f"⚠️  : {model_file}")
            continue

        try:
            with open(model_file, 'r', encoding='utf-8') as f:
                model_data = json.load(f)

            model_name = get_model_name_from_file(model_file, model_data)

            models_data.append({
                'file': model_file,
                'name': model_name,
                'data': model_data
            })

            print(f"✓ : {model_name}")

        except Exception as e:
            print(f"❌  {model_file}: {e}")

    return human1, human2, human3, questions, models_data


def prepare_evaluation_data(human1, human2, human3, questions, models_data):
    """
    ，

    Returns:
        eval_data: ，total
    """
    print("\n📝 ...")

    human1_dict = {item['question_id']: item for item in human1['answers']}
    human2_dict = {item['question_id']: item for item in human2['answers']}
    human3_dict = {item['question_id']: item for item in human3['answers']}
    questions_dict = {item['id']: item for item in questions}

    eval_data = []

    for model_info in models_data:
        model_name = model_info['name']
        model_results = model_info['data']['results']
        model_dict = {item['question_id']: item for item in model_results}

        all_ids = set(human1_dict.keys()) & set(human2_dict.keys()) & set(human3_dict.keys()) & \
                  set(model_dict.keys()) & set(questions_dict.keys())

        for qid in sorted(all_ids):
            h1_reason = human1_dict[qid].get('reason', '').strip() if human1_dict[qid].get('reason') else ''
            h2_reason = human2_dict[qid].get('reason', '').strip() if human2_dict[qid].get('reason') else ''
            h3_reason = human3_dict[qid].get('reason', '').strip() if human3_dict[qid].get('reason') else ''
            model_reason = model_dict[qid].get('model_explanation', '').strip() if model_dict[qid].get('model_explanation') else ''

            if not all([h1_reason, h2_reason, h3_reason, model_reason]):
                continue

            question_data = questions_dict[qid]

            eval_data.append({
                'question_id': qid,
                'question': question_data['question'],
                'options': question_data['options'],
                'correct_answer_index': question_data['correct_answer_index'],
                'correct_answer': question_data['correct_answer'],
                'human1_reason': h1_reason,
                'human2_reason': h2_reason,
                'human3_reason': h3_reason,
                'model_name': model_name,
                'model_answer': model_dict[qid].get('model_answer', 'N/A'),
                'model_answer_index': model_dict[qid].get('model_answer_index', -1),
                'model_reason': model_reason,
                'model_is_correct': model_dict[qid].get('is_correct', False)
            })

    print(f"✓  {len(eval_data)} total")

    model_counts = {}
    for item in eval_data:
        model_counts[item['model_name']] = model_counts.get(item['model_name'], 0) + 1

    for model_name, count in model_counts.items():
        print(f"  - {model_name}: {count} questions")

    return eval_data


def call_llm_judge(eval_item):
    """
    GPT-4o-mini

    Args:
        eval_item: 

    Returns:
    """
    # Format options
    options_text = "\n".join([f"{chr(65+i)}. {opt}"
                              for i, opt in enumerate(eval_item['options'])])

    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=eval_item['question'],
        options=options_text,
        human1_reason=eval_item['human1_reason'],
        human2_reason=eval_item['human2_reason'],
        human3_reason=eval_item['human3_reason'],
        model_name=eval_item['model_name'],
        model_answer=eval_item['model_answer'],
        model_reason=eval_item['model_reason']
    )

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model=JUDGE_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert evaluator. Respond only with valid JSON."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3,
                max_tokens=1000
            )

            response_text = response.choices[0].message.content.strip()

            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
                response_text = response_text.strip()

            judgment = json.loads(response_text)

            return {
                'success': True,
                'judgment': judgment,
                'error': None
            }

        except json.JSONDecodeError as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
            else:
                return {
                    'success': False,
                    'judgment': None,
                    'error': f'JSON: {str(e)}',
                    'raw_response': response_text if 'response_text' in locals() else ''
                }

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
            else:
                return {
                    'success': False,
                    'judgment': None,
                    'error': f'API call failed: {str(e)}'
                }

    return {
        'success': False,
        'judgment': None,
        'error': ''
    }


def process_single_evaluation(eval_item):
    result = {
        'question_id': eval_item['question_id'],
        'model_name': eval_item['model_name'],
        'model_answer': eval_item['model_answer'],
        'model_is_correct': eval_item['model_is_correct'],
        'success': False,
        'scores': None,
        'error': None
    }

    judge_result = call_llm_judge(eval_item)

    if judge_result['success']:
        result['success'] = True
        result['scores'] = judge_result['judgment']
    else:
        result['error'] = judge_result['error']
        if 'raw_response' in judge_result:
            result['raw_response'] = judge_result['raw_response']

    return result


def generate_output_filename(models_data):
    if len(models_data) == 1:
        model_name = models_data[0]['name']
        return f"analysis_llm_judge_{model_name}.json"
    else:
        return "analysis_llm_judge_results.json"


def save_progress(results, output_file, temp_file, is_final=False):
    save_file = output_file if is_final else temp_file

    sorted_results = sorted(results, key=lambda x: (x['question_id'], x['model_name']))

    success_count = sum(1 for r in sorted_results if r['success'])

    model_stats = {}
    for r in sorted_results:
        model_name = r['model_name']
        if model_name not in model_stats:
            model_stats[model_name] = {'results': [], 'success_count': 0}

        if r['success']:
            model_stats[model_name]['results'].append(r)
            model_stats[model_name]['success_count'] += 1

    summary = {}
    for model_name, stats in model_stats.items():
        results_list = stats['results']

        dimensions = ['relevance', 'alignment_with_human', 'logical_coherence',
                      'depth_of_analysis', 'conciseness', 'overall_score']

        avg_scores = {}
        for dim in dimensions:
            scores = []
            for r in results_list:
                if r['scores']:
                    if dim == 'overall_score':
                        scores.append(r['scores'].get(dim, 0))
                    else:
                        scores.append(r['scores'].get(dim, {}).get('score', 0))

            avg_scores[dim] = sum(scores) / len(scores) if scores else 0

        summary[model_name] = {
            'evaluated_count': len(results_list),
            'average_scores': avg_scores
        }

    output_data = {
        'metadata': {
            'total_evaluations': len(sorted_results),
            'success_count': success_count,
            'judge_model': JUDGE_MODEL,
            'last_update': time.strftime("%Y-%m-%d %H:%M:%S")
        },
        'summary': summary,
        'results': sorted_results
    }

    with open(save_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)


# ============ Load existing results ============
def load_existing_results(temp_file):
    existing_results = {}

    if os.path.exists(temp_file):
        try:
            with open(temp_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for result in data.get('results', []):
                    if result.get('success', False):
                        key = (result['question_id'], result['model_name'])
                        existing_results[key] = result

            if existing_results:
                print(f"✓  {temp_file}  {len(existing_results)} totalCompleted")
        except Exception as e:
            print(f"⚠️  Failed to load existing results: {e}")

    return existing_results


def evaluate_all_parallel(eval_data, output_file, temp_file, num_workers=5):
    # Load existing results
    existing_results = load_existing_results(temp_file)

    tasks_to_process = [
        item for item in eval_data
        if (item['question_id'], item['model_name']) not in existing_results
    ]

    if existing_results:
        print(f"📋 Completed: {len(existing_results)} total")
        print(f"🔄 To process: {len(tasks_to_process)} total")

    all_results = list(existing_results.values())

    if not tasks_to_process:
        print("✅ Completed！")
        return all_results

    results_lock = __import__('threading').Lock()
    completed_count = len(existing_results)

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_task = {
            executor.submit(process_single_evaluation, task): task
            for task in tasks_to_process
        }

        with tqdm(total=len(tasks_to_process), desc="LLM Judge") as pbar:
            for future in as_completed(future_to_task):
                try:
                    result = future.result()

                    with results_lock:
                        all_results.append(result)
                        completed_count += 1

                        # Save periodically
                        if completed_count % SAVE_INTERVAL == 0:
                            save_progress(all_results, output_file, temp_file, is_final=False)
                            pbar.set_postfix_str(f"💾 Saved")

                    if result['success']:
                        overall = result['scores'].get('overall_score', 0)
                        pbar.set_postfix_str(
                            f"Q{result['question_id']} {result['model_name']}: {overall:.1f}/5"
                        )

                except Exception as e:
                    print(f"\n: {e}")

                pbar.update(1)

    # Save one last time
    save_progress(all_results, output_file, temp_file, is_final=False)

    return all_results


def print_statistics(results):
    print("\n" + "=" * 70)
    print("📊 Evaluation Results Statistics")
    print("=" * 70)

    success_count = sum(1 for r in results if r['success'])
    print(f":      {len(results)}")
    print(f":      {success_count} ({success_count/len(results)*100:.1f}%)")

    model_results = {}
    for r in results:
        model_name = r['model_name']
        if model_name not in model_results:
            model_results[model_name] = []
        if r['success']:
            model_results[model_name].append(r)

    for model_name, model_res in model_results.items():
        print(f"\n{model_name}:    {len(model_res)} total")

    def print_avg_scores(model_name, model_res):
        if not model_res:
            return

        dimensions = {
            'relevance': '',
            'alignment_with_human': '',
            'logical_coherence': '',
            'depth_of_analysis': '',
            'conciseness': '',
            'overall_score': ''
        }

        print(f"\n{model_name} :")
        for dim_key, dim_name in dimensions.items():
            scores = []
            for r in model_res:
                if dim_key == 'overall_score':
                    scores.append(r['scores'].get(dim_key, 0))
                else:
                    scores.append(r['scores'].get(dim_key, {}).get('score', 0))

            avg = sum(scores) / len(scores) if scores else 0
            print(f"  {dim_name:12s}: {avg:.2f}/5.00")

    for model_name, model_res in model_results.items():
        print_avg_scores(model_name, model_res)


def main():
    print("=" * 70)
    print("2: LLM Judge ")
    print("=" * 70)

    args = parse_args()

    if args.model_files:
        model_files = args.model_files
        print(f"\n📂  {len(model_files)} total")
    else:
        model_files = DEFAULT_MODEL_FILES
        print(f"\n📂 （）")

    human1, human2, human3, questions, models_data = load_data(model_files)

    if not models_data:
        print("\n❌ ")
        sys.exit(1)

    output_filename = generate_output_filename(models_data)
    output_file = os.path.join(OUTPUT_DIR, output_filename)
    temp_file = output_file.replace('.json', '_temp.json')

    print(f"\n💾 : {output_file}")

    eval_data = prepare_evaluation_data(human1, human2, human3, questions, models_data)

    if not eval_data:
        print("\n❌ ")
        sys.exit(1)

    print(f"\n🚀  (: {args.workers})")
    start_time = time.time()

    results = evaluate_all_parallel(eval_data, output_file, temp_file, num_workers=args.workers)

    total_time = time.time() - start_time

    # 6. Statistics
    print_statistics(results)

    print(f"\nTotal time:        {total_time:.1f} seconds")

    # 7. Save final results
    print(f"\n💾 Save final results: {output_file}")
    save_progress(results, output_file, temp_file, is_final=True)
    print(f"✓ Saved")

    # Clean up temporary file
    if os.path.exists(temp_file):
        os.remove(temp_file)
        print(f"✓ Clean up temporary file")

    print("\n" + "=" * 70)
    print("✅ Evaluation complete!")
    print("=" * 70)


if __name__ == "__main__":
    main()
