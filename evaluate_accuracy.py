#!/usr/bin/env python3
"""
 Ground Truth Accuracy
"""

import json
import argparse
import os
from typing import Dict, List

# Default file paths
DEFAULT_HUMAN_ANSWERS_FILE = "./data/human_gt.json"
DEFAULT_MODEL_RESULTS_FILE = "./gemini_results.json"
DEFAULT_OUTPUT_DIR = "./model_results"


def load_data(human_file: str, model_file: str):
    with open(human_file, 'r', encoding='utf-8') as f:
        human_data = json.load(f)

    with open(model_file, 'r', encoding='utf-8') as f:
        model_data = json.load(f)

    return human_data, model_data


def build_human_gt_dict(human_data: Dict) -> Dict[int, int]:
    """
    ：question_id -> selected_answer_index

    Args:
        human_data: 

    Returns:
        ，keyquestion_id，value
    """
    human_gt = {}
    for answer in human_data["answers"]:
        question_id = answer["question_id"]
        if "selected" in answer:
            selected_index = answer["selected"]
        else:
            selected_index = answer["correct_answer"]
        human_gt[question_id] = selected_index

    return human_gt


def evaluate_model_with_human_gt(model_results: List[Dict], human_gt: Dict[int, int], model_name: str = "Model") -> Dict:
    """
    GTAccuracy

    Args:
        model_results: Results list
        human_gt: ground truth
        model_name: ，

    Returns:
    """
    evaluated_results = []
    correct_count = 0
    total_evaluated = 0

    for result in model_results:
        question_id = result["question_id"]

        if question_id not in human_gt:
            continue

        total_evaluated += 1

        human_answer_index = human_gt[question_id]

        model_answer_index = result.get("model_answer_index")

        is_correct = (model_answer_index == human_answer_index)

        if is_correct:
            correct_count += 1

        evaluated_result = {
            "question_id": question_id,
            "video_file": result["video_file"],
            "question": result["question"],
            "human_answer_index": human_answer_index,
            "model_answer_index": model_answer_index,
            "model_answer_letter": result.get("model_answer"),
            "is_correct": is_correct,
            "model_explanation": result.get("model_explanation"),
            "model_raw_response": result.get("raw_response"),
            "model_success": result.get("success"),
            "model_error": result.get("error")
        }

        evaluated_results.append(evaluated_result)

    accuracy = (correct_count / total_evaluated * 100) if total_evaluated > 0 else 0

    return {
        "model_name": model_name,
        "total_evaluated": total_evaluated,
        "correct_count": correct_count,
        "accuracy": accuracy,
        "evaluated_results": evaluated_results
    }


def generate_detailed_report(evaluation: Dict):
    model_name = evaluation.get('model_name', 'Model')
    print(f"{model_name}: {evaluation['correct_count']}/{evaluation['total_evaluated']} ({evaluation['accuracy']:.2f}%)")

def parse_arguments():
    parser = argparse.ArgumentParser(
        description=' Ground Truth Accuracy',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
:
  python evaluate_qwen_vs_human.py

  python evaluate_qwen_vs_human.py -m gemini_results.json -n Gemini

  python evaluate_qwen_vs_human.py -h human1.json -m qwen_results.json -n Qwen -o output.json
        """
    )

    parser.add_argument(
        '-m', '--model-file',
        type=str,
        default=DEFAULT_MODEL_RESULTS_FILE,
        help=f' (: {DEFAULT_MODEL_RESULTS_FILE})'
    )

    parser.add_argument(
        '-H', '--human-file',
        type=str,
        default=DEFAULT_HUMAN_ANSWERS_FILE,
        help=f' (: {DEFAULT_HUMAN_ANSWERS_FILE})'
    )

    parser.add_argument(
        '-n', '--model-name',
        type=str,
        default=None,
        help='（，）'
    )

    parser.add_argument(
        '-o', '--output-file',
        type=str,
        default=None,
        help='（���'
    )

    return parser.parse_args()


def extract_model_name_from_file(file_path: str) -> str:
    basename = os.path.basename(file_path)
    if basename.endswith('_results.json'):
        return basename[:-13].capitalize()
    elif basename.endswith('.json'):
        return basename[:-5].capitalize()
    return basename


def main():
    args = parse_arguments()

    model_name = args.model_name
    if model_name is None:
        model_name = extract_model_name_from_file(args.model_file)

    output_file = args.output_file
    if output_file is None:
        output_filename = f"{model_name.lower()}_vs_human_evaluation.json"
        output_file = os.path.join(DEFAULT_OUTPUT_DIR, output_filename)

    human_data, model_data = load_data(args.human_file, args.model_file)

    human_gt = build_human_gt_dict(human_data)
    evaluation = evaluate_model_with_human_gt(model_data['results'], human_gt, model_name)

    generate_detailed_report(evaluation)

    output_data = {
        "metadata": {
            "evaluation_method": "human_annotated_ground_truth",
            "model_name": model_name,
            "human_answers_file": args.human_file,
            "model_results_file": args.model_file,
            "total_evaluated": evaluation["total_evaluated"],
            "correct_count": evaluation["correct_count"],
            "accuracy": evaluation["accuracy"]
        },
        "evaluation_results": evaluation["evaluated_results"]
    }

    # os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # with open(output_file, 'w', encoding='utf-8') as f:
    #     json.dump(output_data, f, indent=2, ensure_ascii=False)

    print()

if __name__ == "__main__":
    main()
