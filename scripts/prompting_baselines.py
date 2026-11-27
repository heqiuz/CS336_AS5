"""Evaluate GSM8K prompt templates against a running vLLM server."""

import argparse
import json
from itertools import batched
from pathlib import Path

from cs336_alignment.drgrpo_grader import question_only_reward_fn, r1_zero_reward_fn
from cs336_alignment.vllm_utils import generate_completions


ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "data/gsm8k/test.jsonl"
PROMPT_DIR = ROOT / "cs336_alignment/prompts"
R1_TEMPLATES = ("r1_zero.prompt", "r1_zero_three_shot_gsm8k.prompt")
MODEL_ID = "allenai/OLMo-2-0425-1B"
BASE_URL = "http://127.0.0.1:8000"


def prompting_baselines(
    prompt_path: str | Path,
    *,
    data_path: str | Path = TEST_PATH,
    model_id: str = MODEL_ID,
    base_url: str = BASE_URL,
    n: int = 1,
) -> None:
    if n < 1:
        raise ValueError("n must be positive")

    # 模板只读一次，保留换行。每道题稍后填入同一个 {question} 占位符。
    prompt_path = Path(prompt_path)
    template = prompt_path.read_text(encoding="utf-8")
    sampling_params = {"temperature": 1.0, "max_tokens": 512, "n": n, "seed": 0}
    if prompt_path.name in R1_TEMPLATES:
        # R1 评分器需要看到闭合标签，因此生成到 </answer> 时要把它保留在回答中。
        reward_fn = r1_zero_reward_fn
        sampling_params.update(stop=["</answer>"], include_stop_str_in_output=True)
    else:
        reward_fn = question_only_reward_fn

    counts = {1: 0, 2: 0, 3: 0}
    samples = {2: [], 3: []}
    with Path(data_path).open(encoding="utf-8") as dataset:
        records = (json.loads(line) for line in dataset if line.strip())
        for batch in batched(records, 32):
            prompts = [template.format(question=record["question"]) for record in batch]
            completions = generate_completions(
                vllm_base_url=base_url,
                model_id=model_id,
                prompts=prompts,
                sampling_params=sampling_params,
            )
            expected = len(prompts) * n
            if len(completions) != expected:
                raise ValueError(f"Expected {expected} completions, received {len(completions)}")

            # 同一道题的 n 份回答在返回列表中相邻，每份都要与这道题的最终答案单独评分。
            for index, completion in enumerate(completions):
                question_index = index // n
                record = batch[question_index]
                ground_truth = record["answer"].rsplit("####", 1)[-1].strip()
                reward = reward_fn(completion.text, ground_truth)
                # 第 2、3 类的答案分都是零，先看格式分才能区分它们。
                if reward["format_reward"] == 0:
                    category = 3
                elif reward["answer_reward"] == 0:
                    category = 2
                else:
                    category = 1
                counts[category] += 1

                # 第 2、3 类各留最多十份供人工检查，样本数和总计数分开。
                if category in samples and len(samples[category]) < 10:
                    samples[category].append(
                        {
                            "question": record["question"],
                            "prompt": prompts[question_index],
                            "answer": ground_truth,
                            "response": completion.text,
                        }
                    )

    print(f"{prompt_path.name}  cat1={counts[1]}  cat2={counts[2]}  cat3={counts[3]}")
    for category, examples in samples.items():
        print(f"cat{category} examples")
        for example in examples:
            print(json.dumps(example, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "prompt_paths",
        nargs="*",
        type=Path,
        default=[PROMPT_DIR / name for name in ("question_only.prompt", *R1_TEMPLATES)],
        help="Prompt files to evaluate (default: all three course templates)",
    )
    parser.add_argument("--data-path", type=Path, default=TEST_PATH)
    parser.add_argument("--model-id", default=MODEL_ID, help="Model name exposed by the vLLM server")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--n", type=int, default=1, help="Number of responses per question")
    args = parser.parse_args()
    for prompt_path in args.prompt_paths:
        prompting_baselines(
            prompt_path,
            data_path=args.data_path,
            model_id=args.model_id,
            base_url=args.base_url,
            n=args.n,
        )
