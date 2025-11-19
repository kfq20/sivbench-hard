#!/usr/bin/env python3
"""
Qwen Video Model Evaluation with Parallel Processing
使用Qwen模型并行测试200道视频问答题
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

# ============ 配置 ============
API_KEY = "sk-eYCTwG0C6tIvrQLXTvr1yl2ekbdt6ewDWEe0A8F42W8dMzs6"
API_BASE = "https://api.bltcy.ai/v1"
MODEL = "gpt-4o-mini-2024-07-18"

# 视频配置
NUM_FRAMES = 16  # 每个视频提取16帧
VIDEO_BASE_PATH = "./videos/"

# 并行配置
NUM_WORKERS = 10  # 并行开20个线程
BATCH_SIZE = 10   # 每个batch 10题

# 输出配置
OUTPUT_FILE = f"./{MODEL}_results.json"
TEMP_FILE = f"./{MODEL}_results_temp.json"
SAVE_INTERVAL = 5  # 每处理5个问题保存一次


# ============ 视频处理函数 ============
def extract_frames_from_video(video_path: str, num_frames: int = 16) -> List[str]:
    """
    从视频中均匀提取指定数量的帧，并转换为base64编码

    Args:
        video_path: 视频文件路径
        num_frames: 要提取的帧数

    Returns:
        base64编码的帧列表
    """
    base64_frames = []

    if not os.path.exists(video_path):
        print(f"⚠️  视频文件不存在: {video_path}")
        return base64_frames

    video = cv2.VideoCapture(video_path)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames <= 0:
        video.release()
        print(f"⚠️  无法读取视频帧: {video_path}")
        return base64_frames

    # 计算采样索引
    if total_frames <= num_frames:
        sample_indices = list(range(total_frames))
    else:
        step = (total_frames - 1) / (num_frames - 1)
        sample_indices = [int(step * i) for i in range(num_frames)]
        sample_indices[-1] = total_frames - 1

    # 提取并编码帧
    for idx in sample_indices:
        video.set(cv2.CAP_PROP_POS_FRAMES, idx)
        success, frame = video.read()
        if not success:
            continue

        # 压缩并编码
        _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        base64_frame = base64.b64encode(buffer).decode("utf-8")
        base64_frames.append(base64_frame)

    video.release()
    return base64_frames


# ============ API调用函数 ============
def call_qwen_api(question_data: Dict, frames: List[str]) -> Dict:
    """
    调用Qwen API进行视频问答

    Args:
        question_data: 问题数据（包含question, options等）
        frames: 视频帧的base64编码列表

    Returns:
        包含答案的字典
    """
    # 构建提示词
    question = question_data["question"]
    options = question_data["options"]

    # 格式化选项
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

    # 构建请求内容
    content = [{"type": "text", "text": prompt}]

    # 添加视频帧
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
        "temperature": 0.1  # 低温度使输出更稳定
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
                    "error": "响应格式异常",
                    "response": ""
                }
        else:
            error_msg = response.text
            return {
                "success": False,
                "error": f"API错误 {response.status_code}: {error_msg}",
                "response": ""
            }

    except Exception as e:
        return {
            "success": False,
            "error": f"请求异常: {str(e)}",
            "response": ""
        }


# ============ 解析模型输出 ============
def parse_model_output(response_text: str) -> Dict:
    """
    解析模型输出，提取答案和理由

    Args:
        response_text: 模型的原始输出

    Returns:
        包含answer和explanation的字典
    """
    lines = response_text.strip().split('\n')
    answer = None
    explanation = None

    for line in lines:
        line = line.strip()
        # 支持中英文格式
        if line.startswith('答案：') or line.startswith('答案:') or \
           line.startswith('Answer:') or line.startswith('Answer：'):
            answer = line.split('：', 1)[-1].split(':', 1)[-1].strip()
            # 提取字母（A/B/C/D/E）
            if answer and len(answer) > 0:
                answer = answer[0].upper()
        elif line.startswith('理由：') or line.startswith('理由:') or \
             line.startswith('Explanation:') or line.startswith('Explanation：'):
            explanation = line.split('：', 1)[-1].split(':', 1)[-1].strip()

    return {
        "answer": answer,
        "explanation": explanation
    }


# ============ 处理单个问题 ============
def process_single_question(question_data: Dict) -> Dict:
    """
    处理单个问题：提取视频帧 -> 调用API -> 解析结果

    Args:
        question_data: 问题数据

    Returns:
        结果字典
    """
    start_time = time.time()

    # 构建视频路径
    video_file = question_data["video_file"]
    video_path = os.path.join(VIDEO_BASE_PATH, video_file)

    result = {
        "question_id": question_data["id"],
        "question": question_data["question"],
        "video_file": video_file,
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
        # 1. 提取视频帧
        frames = extract_frames_from_video(video_path, NUM_FRAMES)

        if len(frames) == 0:
            result["error"] = "无法提取视频帧"
            return result

        # 2. 调用API
        api_result = call_qwen_api(question_data, frames)

        if not api_result["success"]:
            result["error"] = api_result["error"]
            return result

        # 3. 解析输出
        parsed = parse_model_output(api_result["response"])
        result["model_answer"] = parsed["answer"]
        result["model_explanation"] = parsed["explanation"]
        result["raw_response"] = api_result["response"]

        # 4. 转换答案为索引
        if parsed["answer"] and parsed["answer"] in "ABCDE":
            result["model_answer_index"] = ord(parsed["answer"]) - ord('A')
            result["is_correct"] = (result["model_answer_index"] == question_data["correct_answer_index"])

        result["success"] = True

    except Exception as e:
        result["error"] = f"处理异常: {str(e)}"

    result["processing_time"] = time.time() - start_time
    return result


# ============ 保存进度 ============
def save_progress(results: List[Dict], is_final: bool = False):
    """
    保存当前进度到临时文件或最终文件

    Args:
        results: 当前结果列表
        is_final: 是否为最终保存
    """
    output_file = OUTPUT_FILE if is_final else TEMP_FILE

    # 按question_id排序
    sorted_results = sorted(results, key=lambda x: x["question_id"])

    # 计算统计信息
    success_count = sum(1 for r in sorted_results if r["success"])
    correct_count = sum(1 for r in sorted_results if r["is_correct"])

    output_data = {
        "metadata": {
            "total_questions": len(sorted_results),
            "success_count": success_count,
            "correct_count": correct_count,
            "accuracy": correct_count / success_count * 100 if success_count > 0 else 0,
            "model": MODEL,
            "num_frames": NUM_FRAMES,
            "num_workers": NUM_WORKERS,
            "last_update": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "results": sorted_results
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)


# ============ 加载已有进度 ============
def load_existing_results() -> Dict[int, Dict]:
    """
    加载已有的结果（从临时文件或最终文件）

    Returns:
        字典 {question_id: result}
    """
    existing_results = {}

    # 优先从临时文件加载
    load_file = TEMP_FILE if os.path.exists(TEMP_FILE) else OUTPUT_FILE

    if os.path.exists(load_file):
        try:
            with open(load_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for result in data.get("results", []):
                    # 只加载成功的结果
                    if result.get("success", False):
                        existing_results[result["question_id"]] = result

            if existing_results:
                print(f"✓ 从 {load_file} 加载了 {len(existing_results)} 个已完成的问题")
        except Exception as e:
            print(f"⚠️  加载现有结果失败: {e}")

    return existing_results


# ============ 批量处理 ============
def process_questions_parallel(questions: List[Dict], num_workers: int = 20) -> List[Dict]:
    """
    并行处理所有问题（支持断点续传）

    Args:
        questions: 问题列表
        num_workers: 并行线程数

    Returns:
        结果列表
    """
    # 加载已有结果
    existing_results = load_existing_results()

    # 过滤出需要处理的问题
    questions_to_process = [
        q for q in questions
        if q["id"] not in existing_results
    ]

    # 如果有已完成的问题，显示信息
    if existing_results:
        print(f"📋 已完成: {len(existing_results)} 题")
        print(f"🔄 待处理: {len(questions_to_process)} 题")

    # 结果列表（包含已有结果和新结果）
    all_results = list(existing_results.values())
    results_lock = __import__('threading').Lock()
    completed_count = len(existing_results)

    if not questions_to_process:
        print("✅ 所有问题已完成！")
        return all_results

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        # 提交所有任务
        future_to_idx = {
            executor.submit(process_single_question, q): idx
            for idx, q in enumerate(questions_to_process)
        }

        # 使用进度条
        with tqdm(total=len(questions_to_process), desc="处理问题") as pbar:
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                try:
                    result = future.result()

                    with results_lock:
                        all_results.append(result)
                        completed_count += 1

                        # 定期保存
                        if completed_count % SAVE_INTERVAL == 0:
                            save_progress(all_results, is_final=False)
                            pbar.set_postfix_str(f"💾 已保存 {completed_count} 题")

                    pbar.update(1)

                    # 显示进度信息
                    if result["success"]:
                        status = "✓" if result["is_correct"] else "✗"
                        pbar.set_postfix_str(
                            f"ID={result['question_id']} {status}"
                        )
                except Exception as e:
                    print(f"\n处理问题 {idx} 时发生异常: {e}")
                    pbar.update(1)

    # 最后保存一次
    save_progress(all_results, is_final=False)

    # 按照原始顺序排序
    all_results.sort(key=lambda x: x["question_id"])
    return all_results


# ============ 主函数 ============
def main():
    print("=" * 70)
    print("Qwen Video Model Evaluation - Parallel Processing")
    print("=" * 70)

    # 1. 加载问题
    questions_file = "./questions_en.json"
    print(f"\n📖 加载问题文件: {questions_file}")

    with open(questions_file, 'r', encoding='utf-8') as f:
        questions = json.load(f)

    print(f"✓ 成功加载 {len(questions)} 道问题")

    # 2. 并行处理
    print(f"\n🚀 开始并行处理 (线程数: {NUM_WORKERS})")
    print(f"   - 每个视频提取 {NUM_FRAMES} 帧")
    print(f"   - 使用模型: {MODEL}")
    print()

    start_time = time.time()
    results = process_questions_parallel(questions, num_workers=NUM_WORKERS)
    total_time = time.time() - start_time

    # 3. 统计结果
    print("\n" + "=" * 70)
    print("📊 评估结果统计")
    print("=" * 70)

    success_count = sum(1 for r in results if r["success"])
    correct_count = sum(1 for r in results if r["is_correct"])

    print(f"总问题数:      {len(results)}")
    print(f"成功处理:      {success_count} ({success_count/len(results)*100:.1f}%)")
    print(f"回答正确:      {correct_count} ({correct_count/len(results)*100:.1f}%)")

    if success_count > 0:
        accuracy = correct_count / success_count * 100
        print(f"准确率:        {accuracy:.2f}%")

    print(f"\n总耗时:        {total_time:.1f} 秒")
    print(f"平均每题:      {total_time/len(results):.1f} 秒")

    # 4. 保存最终结果
    print(f"\n💾 保存最终结果到: {OUTPUT_FILE}")

    save_progress(results, is_final=True)

    print(f"✓ 结果已保存")

    # 清理临时文件
    if os.path.exists(TEMP_FILE):
        os.remove(TEMP_FILE)
        print(f"✓ 已清理临时文件")

    # 5. 显示部分错误案例
    failed_results = [r for r in results if not r["success"]]
    if failed_results:
        print(f"\n⚠️  失败案例 ({len(failed_results)} 个):")
        for r in failed_results[:5]:  # 只显示前5个
            print(f"   - 问题ID {r['question_id']}: {r['error']}")

    print("\n" + "=" * 70)
    print("✅ 评估完成！")
    print("=" * 70)


if __name__ == "__main__":
    main()
