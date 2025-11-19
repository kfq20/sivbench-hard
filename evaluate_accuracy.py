#!/usr/bin/env python3
"""
使用人类标注结果作为 Ground Truth 来评估模型的准确率
"""

import json
import argparse
import os
from typing import Dict, List

# 默认文件路径
DEFAULT_HUMAN_ANSWERS_FILE = "./data/human_gt.json"
DEFAULT_MODEL_RESULTS_FILE = "./gemini_results.json"
DEFAULT_OUTPUT_DIR = "./model_results"


def load_data(human_file: str, model_file: str):
    """加载人类答案和模型结果"""
    with open(human_file, 'r', encoding='utf-8') as f:
        human_data = json.load(f)

    with open(model_file, 'r', encoding='utf-8') as f:
        model_data = json.load(f)

    return human_data, model_data


def build_human_gt_dict(human_data: Dict) -> Dict[int, int]:
    """
    构建人类答案字典：question_id -> selected_answer_index

    Args:
        human_data: 人类标注数据

    Returns:
        字典，key为question_id，value为人类选择的答案索引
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
    使用人类标注作为GT评估模型的准确率

    Args:
        model_results: 模型的结果列表
        human_gt: 人类标注的ground truth字典
        model_name: 模型名称，用于显示

    Returns:
        评估结果字典
    """
    evaluated_results = []
    correct_count = 0
    total_evaluated = 0

    for result in model_results:
        question_id = result["question_id"]

        # 只评估人类已标注的问题
        if question_id not in human_gt:
            continue

        total_evaluated += 1

        # 获取人类标注的正确答案
        human_answer_index = human_gt[question_id]

        # 获取模型的答案
        model_answer_index = result.get("model_answer_index")

        # 判断是否正确（与人类答案一致）
        is_correct = (model_answer_index == human_answer_index)

        if is_correct:
            correct_count += 1

        # 构建评估结果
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

    # 计算准确率
    accuracy = (correct_count / total_evaluated * 100) if total_evaluated > 0 else 0

    return {
        "model_name": model_name,
        "total_evaluated": total_evaluated,
        "correct_count": correct_count,
        "accuracy": accuracy,
        "evaluated_results": evaluated_results
    }


def generate_detailed_report(evaluation: Dict):
    """输出精简报告"""
    model_name = evaluation.get('model_name', 'Model')
    print(f"{model_name}: {evaluation['correct_count']}/{evaluation['total_evaluated']} ({evaluation['accuracy']:.2f}%)")

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='使用人类标注结果作为 Ground Truth 来评估模型的准确率',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用默认文件
  python evaluate_qwen_vs_human.py

  # 指定模型文件
  python evaluate_qwen_vs_human.py -m gemini_results.json -n Gemini

  # 指定所有文件
  python evaluate_qwen_vs_human.py -h human1.json -m qwen_results.json -n Qwen -o output.json
        """
    )

    parser.add_argument(
        '-m', '--model-file',
        type=str,
        default=DEFAULT_MODEL_RESULTS_FILE,
        help=f'模型结果文件路径 (默认: {DEFAULT_MODEL_RESULTS_FILE})'
    )

    parser.add_argument(
        '-H', '--human-file',
        type=str,
        default=DEFAULT_HUMAN_ANSWERS_FILE,
        help=f'人类标注文件路径 (默认: {DEFAULT_HUMAN_ANSWERS_FILE})'
    )

    parser.add_argument(
        '-n', '--model-name',
        type=str,
        default=None,
        help='模型名称（用于报告显示，默认从文件名提取）'
    )

    parser.add_argument(
        '-o', '--output-file',
        type=str,
        default=None,
        help='输出文件路径（默认根据模型名称生成���'
    )

    return parser.parse_args()


def extract_model_name_from_file(file_path: str) -> str:
    """从文件路径中提取模型名称"""
    basename = os.path.basename(file_path)
    # 移除 _results.json 后缀
    if basename.endswith('_results.json'):
        return basename[:-13].capitalize()
    # 移除 .json 后缀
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

    # # 确保输出目录存在
    # os.makedirs(os.path.dirname(output_file), exist_ok=True)

    # with open(output_file, 'w', encoding='utf-8') as f:
    #     json.dump(output_data, f, indent=2, ensure_ascii=False)

    print()

if __name__ == "__main__":
    main()
