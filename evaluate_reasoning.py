#!/usr/bin/env python3
"""
方法2: LLM Judge评分系统
使用GPT-4o-mini评估模型推理质量，以人类推理为参考标准

用法:
  python3 analysis_2_llm_judge.py  # 分析所有默认模型
  python3 analysis_2_llm_judge.py model1.json model2.json  # 分析指定模型文件
  python3 analysis_2_llm_judge.py model_results/*.json  # 分析目录下所有模型
"""

import json
import time
import sys
import os
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from openai import OpenAI

# ============ 配置 ============
API_KEY = "YOUR_API_KEY_HERE"
BASE_URL = "https://api.example.com/v1"
JUDGE_MODEL = "gpt-4o-mini-2024-07-18"

# 并行配置
NUM_WORKERS = 50
MAX_RETRIES = 3
RETRY_DELAY = 2
SAVE_INTERVAL = 10  # 每处理10题保存一次

# 数据路径
HUMAN1_FILE = "./human_results/human1.json"
HUMAN2_FILE = "./human_results/human2.json"
HUMAN3_FILE = "./human_results/human3.json"
QUESTIONS_FILE = "./questions_en.json"

# 默认模型文件（如果不指定命令行参数）
DEFAULT_MODEL_FILES = [
    "./model_results/gemini_pro_results.json",
    "./model_results/qwen25_7b_results.json"
]

# 输出目录
OUTPUT_DIR = "./llm_judge_results"

# ============ 初始化客户端 ============
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)


# ============ 评分提示词 ============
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

1. **Relevance (相关性)**: Does the reasoning address the key aspects of the question and video content?

2. **Alignment with Human Reasoning (与人类推理的对齐度)**: How similar is the model's reasoning process to the human references? Does it consider similar factors and perspectives?

3. **Logical Coherence (逻辑连贯性)**: Is the reasoning logically sound and internally consistent?

4. **Depth of Analysis (分析深度)**: Does the reasoning show deep understanding of social relations, emotions, and context?

5. **Conciseness (简洁性)**: Is the reasoning clear and concise without unnecessary verbosity?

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


# ============ 解析命令行参数 ============
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='LLM Judge评分系统 - 评估模型推理质量',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s  # 分析默认模型
  %(prog)s model1.json model2.json  # 分析指定模型
  %(prog)s model_results/*.json  # 分析目录下所有模型
        """
    )

    parser.add_argument(
        'model_files',
        nargs='*',
        help='要分析的模型文件路径（JSON格式）'
    )

    parser.add_argument(
        '--workers',
        type=int,
        default=NUM_WORKERS,
        help=f'并发线程数（默认: {NUM_WORKERS}）'
    )

    return parser.parse_args()


# ============ 获取模型名称 ============
def get_model_name_from_file(model_file, model_data):
    """
    从文件路径或数据中提取模型名称

    Args:
        model_file: 模型文件路径
        model_data: 模型数据

    Returns:
        模型名称
    """
    # 尝试从metadata中获取
    if 'metadata' in model_data and 'model' in model_data['metadata']:
        return model_data['metadata']['model']

    # 从文件名提取
    basename = os.path.basename(model_file)
    name = basename.replace('_results.json', '').replace('.json', '')
    return name


# ============ 加载数据 ============
def load_data(model_files):
    """
    加载人类数据、问题和模型数据

    Args:
        model_files: 模型文件路径列表

    Returns:
        human1, human2, human3, questions, models_data
    """
    print("📖 加载数据文件...")

    # 加载人类数据
    with open(HUMAN1_FILE, 'r', encoding='utf-8') as f:
        human1 = json.load(f)
    with open(HUMAN2_FILE, 'r', encoding='utf-8') as f:
        human2 = json.load(f)
    with open(HUMAN3_FILE, 'r', encoding='utf-8') as f:
        human3 = json.load(f)
    with open(QUESTIONS_FILE, 'r', encoding='utf-8') as f:
        questions = json.load(f)

    print(f"✓ 加载人类数据和问题")

    # 加载模型数据
    models_data = []
    for model_file in model_files:
        if not os.path.exists(model_file):
            print(f"⚠️  文件不存在: {model_file}")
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

            print(f"✓ 加载模型: {model_name}")

        except Exception as e:
            print(f"❌ 加载模型失败 {model_file}: {e}")

    return human1, human2, human3, questions, models_data


# ============ 准备评估数据 ============
def prepare_evaluation_data(human1, human2, human3, questions, models_data):
    """
    准备评估数据，对齐所有来源

    Returns:
        eval_data: 列表，每个元素包含评估所需的所有信息
    """
    print("\n📝 准备评估数据...")

    # 转换为字典
    human1_dict = {item['question_id']: item for item in human1['answers']}
    human2_dict = {item['question_id']: item for item in human2['answers']}
    human3_dict = {item['question_id']: item for item in human3['answers']}
    questions_dict = {item['id']: item for item in questions}

    eval_data = []

    for model_info in models_data:
        model_name = model_info['name']
        model_results = model_info['data']['results']
        model_dict = {item['question_id']: item for item in model_results}

        # 找到所有数据都完整的问题
        all_ids = set(human1_dict.keys()) & set(human2_dict.keys()) & set(human3_dict.keys()) & \
                  set(model_dict.keys()) & set(questions_dict.keys())

        for qid in sorted(all_ids):
            # 检查所有推理都存在且不为None
            h1_reason = human1_dict[qid].get('reason', '').strip() if human1_dict[qid].get('reason') else ''
            h2_reason = human2_dict[qid].get('reason', '').strip() if human2_dict[qid].get('reason') else ''
            h3_reason = human3_dict[qid].get('reason', '').strip() if human3_dict[qid].get('reason') else ''
            model_reason = model_dict[qid].get('model_explanation', '').strip() if model_dict[qid].get('model_explanation') else ''

            # 跳过任何空推理或None值
            if not all([h1_reason, h2_reason, h3_reason, model_reason]):
                continue

            question_data = questions_dict[qid]

            # 创建评估任务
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

    print(f"✓ 准备了 {len(eval_data)} 个评估任务")

    # 统计每个模型的任务数
    model_counts = {}
    for item in eval_data:
        model_counts[item['model_name']] = model_counts.get(item['model_name'], 0) + 1

    for model_name, count in model_counts.items():
        print(f"  - {model_name}: {count} 题")

    return eval_data


# ============ 调用LLM Judge ============
def call_llm_judge(eval_item):
    """
    调用GPT-4o-mini进行评分

    Args:
        eval_item: 评估数据项

    Returns:
        评分结果
    """
    # 格式化选项
    options_text = "\n".join([f"{chr(65+i)}. {opt}"
                              for i, opt in enumerate(eval_item['options'])])

    # 构建prompt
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

            # 尝试解析JSON
            # 移除可能的markdown代码块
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
                    'error': f'JSON解析失败: {str(e)}',
                    'raw_response': response_text if 'response_text' in locals() else ''
                }

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY)
            else:
                return {
                    'success': False,
                    'judgment': None,
                    'error': f'API调用失败: {str(e)}'
                }

    return {
        'success': False,
        'judgment': None,
        'error': '超过最大重试次数'
    }


# ============ 处理单个评估任务 ============
def process_single_evaluation(eval_item):
    """处理单个评估任务"""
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


# ============ 生成输出文件名 ============
def generate_output_filename(models_data):
    """生成输出文件名"""
    if len(models_data) == 1:
        model_name = models_data[0]['name']
        return f"analysis_llm_judge_{model_name}.json"
    else:
        return "analysis_llm_judge_results.json"


# ============ 保存进度 ============
def save_progress(results, output_file, temp_file, is_final=False):
    """保存当前进度"""
    save_file = output_file if is_final else temp_file

    # 按question_id和model_name排序
    sorted_results = sorted(results, key=lambda x: (x['question_id'], x['model_name']))

    # 计算统计
    success_count = sum(1 for r in sorted_results if r['success'])

    # 按模型分组统计
    model_stats = {}
    for r in sorted_results:
        model_name = r['model_name']
        if model_name not in model_stats:
            model_stats[model_name] = {'results': [], 'success_count': 0}

        if r['success']:
            model_stats[model_name]['results'].append(r)
            model_stats[model_name]['success_count'] += 1

    # 计算每个模型的平均分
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


# ============ 加载已有结果 ============
def load_existing_results(temp_file):
    """加载已有的评估结果"""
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
                print(f"✓ 从 {temp_file} 加载了 {len(existing_results)} 个已完成的评估")
        except Exception as e:
            print(f"⚠️  加载现有结果失败: {e}")

    return existing_results


# ============ 批量评估 ============
def evaluate_all_parallel(eval_data, output_file, temp_file, num_workers=5):
    """并行评估所有任务"""
    # 加载已有结果
    existing_results = load_existing_results(temp_file)

    # 过滤出需要处理的任务
    tasks_to_process = [
        item for item in eval_data
        if (item['question_id'], item['model_name']) not in existing_results
    ]

    if existing_results:
        print(f"📋 已完成: {len(existing_results)} 个评估")
        print(f"🔄 待处理: {len(tasks_to_process)} 个评估")

    all_results = list(existing_results.values())

    if not tasks_to_process:
        print("✅ 所有评估已完成！")
        return all_results

    results_lock = __import__('threading').Lock()
    completed_count = len(existing_results)

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_task = {
            executor.submit(process_single_evaluation, task): task
            for task in tasks_to_process
        }

        with tqdm(total=len(tasks_to_process), desc="LLM Judge评估") as pbar:
            for future in as_completed(future_to_task):
                try:
                    result = future.result()

                    with results_lock:
                        all_results.append(result)
                        completed_count += 1

                        # 定期保存
                        if completed_count % SAVE_INTERVAL == 0:
                            save_progress(all_results, output_file, temp_file, is_final=False)
                            pbar.set_postfix_str(f"💾 已保存")

                    # 显示状态
                    if result['success']:
                        overall = result['scores'].get('overall_score', 0)
                        pbar.set_postfix_str(
                            f"Q{result['question_id']} {result['model_name']}: {overall:.1f}/5"
                        )

                except Exception as e:
                    print(f"\n处理评估任务时发生异常: {e}")

                pbar.update(1)

    # 最后保存一次
    save_progress(all_results, output_file, temp_file, is_final=False)

    return all_results


# ============ 打印统计结果 ============
def print_statistics(results):
    """打印评估结果统计"""
    print("\n" + "=" * 70)
    print("📊 评估结果统计")
    print("=" * 70)

    success_count = sum(1 for r in results if r['success'])
    print(f"总评估数:      {len(results)}")
    print(f"成功评估:      {success_count} ({success_count/len(results)*100:.1f}%)")

    # 按模型统计
    model_results = {}
    for r in results:
        model_name = r['model_name']
        if model_name not in model_results:
            model_results[model_name] = []
        if r['success']:
            model_results[model_name].append(r)

    for model_name, model_res in model_results.items():
        print(f"\n{model_name}:    {len(model_res)} 个评估")

    # 计算平均分
    def print_avg_scores(model_name, model_res):
        if not model_res:
            return

        dimensions = {
            'relevance': '相关性',
            'alignment_with_human': '与人类对齐度',
            'logical_coherence': '逻辑连贯性',
            'depth_of_analysis': '分析深度',
            'conciseness': '简洁性',
            'overall_score': '总体评分'
        }

        print(f"\n{model_name} 平均评分:")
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


# ============ 主函数 ============
def main():
    print("=" * 70)
    print("方法2: LLM Judge 评分系统")
    print("=" * 70)

    # 1. 解析命令行参数
    args = parse_args()

    # 确定要分析的模型文件
    if args.model_files:
        model_files = args.model_files
        print(f"\n📂 分析指定的 {len(model_files)} 个模型文件")
    else:
        model_files = DEFAULT_MODEL_FILES
        print(f"\n📂 分析默认模型（未指定文件）")

    # 2. 加载数据
    human1, human2, human3, questions, models_data = load_data(model_files)

    if not models_data:
        print("\n❌ 没有成功加载任何模型数据")
        sys.exit(1)

    # 3. 生成输出文件名
    output_filename = generate_output_filename(models_data)
    output_file = os.path.join(OUTPUT_DIR, output_filename)
    temp_file = output_file.replace('.json', '_temp.json')

    print(f"\n💾 输出文件: {output_file}")

    # 4. 准备评估数据
    eval_data = prepare_evaluation_data(human1, human2, human3, questions, models_data)

    if not eval_data:
        print("\n❌ 没有准备任何评估数据")
        sys.exit(1)

    # 5. 并行评估
    print(f"\n🚀 开始评估 (并发数: {args.workers})")
    start_time = time.time()

    results = evaluate_all_parallel(eval_data, output_file, temp_file, num_workers=args.workers)

    total_time = time.time() - start_time

    # 6. 统计结果
    print_statistics(results)

    print(f"\n总耗时:        {total_time:.1f} 秒")

    # 7. 保存最终结果
    print(f"\n💾 保存最终结果到: {output_file}")
    save_progress(results, output_file, temp_file, is_final=True)
    print(f"✓ 结果已保存")

    # 清理临时文件
    if os.path.exists(temp_file):
        os.remove(temp_file)
        print(f"✓ 已清理临时文件")

    print("\n" + "=" * 70)
    print("✅ 评估完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
