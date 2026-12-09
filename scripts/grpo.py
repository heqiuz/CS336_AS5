# |  |  |
# |---|---|
# | main | 读取模型、数据路径和实验参数，初始化训练模型、优化器与 vLLM，组织多轮采样、更新和验证。 |
# | collect_rollouts | 从训练集取题目，通过 vLLM 生成回答，整理出彼此对应的 prompt、回答、标准答案。 |
# | evaluate_policy | 在验证集上评测当前策略，记录奖励、回答长度和生成样例。这里可以复用你写提示词基线时熟悉的模板和 grader。 |

import argparse
import json
import random
from pathlib import Path

import torch

from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.grpo import (
    compute_rollout_rewards, get_response_log_probs, grpo_train_step, tokenize_prompt_and_output,
)
from cs336_alignment.vllm_utils import VLLMServer

model_path = "./cs336_alignment/model/allenai--OLMo-2-0425-1B/snapshots/master"
train_data = "./data/gsm8k/train.jsonl"
val_data = "./data/gsm8k/test.jsonl"
r1_path = "./cs336_alignment/prompts/r1_zero.prompt"
only_question_path = "./cs336_alignment/prompts/question_only.prompt"
r1_three_shot_path = "./cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt"
sampling_params = {
    "temperature":1.0,
    "max_tokens":512,
    "n":8,
    "seed":0,       #0,11,88,666
    "stop":["</answer>"],
    "include_stop_str_in_output":True
}

training_params = {
    "n_train_examples" : 6400 ,
    "n_val_examples" : 1024 ,
    "num_rollout_steps" : 200 ,
    "learning_rate" : 1e-5 ,      # 1e-5,5e-6,2e-5
    "rollout_batch_size" : 256 ,
    "train_batch_size" : 256 ,
    "group_size" : 8 ,
    "gradient_accumulation_steps" : 64,
    "max_grad_norm" : 1.0,
    "val_interval" : 10,
    "log_rollout_interval": 40
}

TRAINING_PRESETS = {
    "onpolicy": training_params,
    # 每批 8 条回答，分两次反传，每次前向 4 条。
    "offpolicy": {**training_params, "train_batch_size": 8, "gradient_accumulation_steps": 2},
}

VARIANTS = {
    "grpo": {"baseline": "mean", "advantage_normalizer": "std", "loss_normalization": "sequence"},
    "grpo_constant": {"baseline": "mean", "advantage_normalizer": "std", "loss_normalization": "constant"},
    "dr_grpo": {"baseline": "mean", "advantage_normalizer": "none", "loss_normalization": "constant"},
    "rft": {"baseline": "none", "advantage_normalizer": "none", "loss_normalization": "constant"},
    "maxrl": {"baseline": "mean", "advantage_normalizer": "mean", "loss_normalization": "constant"},
    # off-policy 实验沿用标准 GRPO 的 advantage 和 loss 归一化。
    "offpolicy_naive": {"importance_reweighting_method": "none"},
    "offpolicy_noclip": {"importance_reweighting_method": "noclip"},
    "offpolicy_clip": {"importance_reweighting_method": "grpo", "cliprange": 0.2},
    "offpolicy_gspo": {"importance_reweighting_method": "gspo", "cliprange": 3e-4},
}


# wandb
wandb_entity = "zhangheqiuzzz-zju"
project = "cs336_grpo"
# Dictionary with hyperparameters
# config = {
#     'epochs' : 10,
#     'lr' : 0.01
# }


def collect_rollouts(data,prompt,vllm_server,sampling_params,batch_size):
    template = Path(prompt).read_text(encoding="utf-8")
    questions =[]
    ground_truth = []
    for qa in data:
        question = qa["question"]
        questions.append(question)
        ground_truth.append(qa["answer"].split("####")[-1].strip())
    prompts = [ template.format(question = q) for q in questions]
    completion = vllm_server.generate_completions(prompts,sampling_params,batch_size)

    repeated_prompts = [ p for p in prompts for _ in range(sampling_params["n"])]
    ground_truth = [g for g in ground_truth for _ in range(sampling_params["n"])] 
    response = [c.text for c in completion]
    
    return repeated_prompts,response,ground_truth,completion

def evaluate_policy():
    pass


@torch.no_grad()
def compute_old_log_probs(model, tokenizer, prompts, responses, microbatch_size):
    # 同一个训练批次一起 padding，保证之后 old/new log-prob 的每一列对齐。
    data = tokenize_prompt_and_output(prompts, responses, tokenizer)
    old_log_probs = []
    for start in range(0, len(responses), microbatch_size):
        rows = slice(start, start + microbatch_size)
        result = get_response_log_probs(
            model, data["input_ids"][rows].to(model.device), data["labels"][rows].to(model.device),
        )
        old_log_probs.append(result["log_probs"].cpu())
    return torch.cat(old_log_probs)


def main(model_path = model_path,prompt = r1_path,
         train_path =train_data,val_path = val_data ,sampling_params = sampling_params,
         training_params=None, variant="grpo"):
    import swanlab
    import wandb
    from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

    off_policy = variant.startswith("offpolicy_")
    preset = TRAINING_PRESETS["offpolicy" if off_policy else "onpolicy"]
    t_p = {**preset, **(training_params or {})}
    train_batch_size = t_p["train_batch_size"]
    accum_steps = t_p["gradient_accumulation_steps"]
    group_size = t_p["group_size"]
    if group_size < 1 or sampling_params["n"] != group_size:
        raise ValueError("Sampling n must equal a positive group_size.")
    if any(size < group_size or size % group_size for size in (t_p["rollout_batch_size"], train_batch_size)):
        raise ValueError("Rollout and train batches must contain whole groups of responses.")
    if not 1 <= accum_steps <= train_batch_size:
        raise ValueError("gradient_accumulation_steps must be between 1 and train_batch_size.")
    seed = sampling_params["seed"]
    variant_params = {**VARIANTS["grpo"], **VARIANTS[variant]}
    if variant_params["loss_normalization"] == "constant":
        variant_params["normalization_constant"] = t_p["train_batch_size"] * sampling_params["max_tokens"]
    val_sampling_params = {**sampling_params, "n": 1}

    server = VLLMServer(model_id=model_path,gpu = 1,gpu_memory_utilization=0.7,seed = seed)
    server.start()
    server.init_weight_sync("cuda:0")

    with open(train_path, encoding="utf-8") as f:
        training_set = [json.loads(line) for line in f if line.strip()]
    with open(val_path, encoding="utf-8") as f:
        val_set = [json.loads(line) for line in f if line.strip()]

    model,tokenizer = get_model_and_tokenizer(model_path,"cuda:0")
    optimizer = torch.optim.AdamW(model.parameters(), lr=t_p["learning_rate"],
                                betas=(0.9, 0.95), weight_decay=0.0 )

    rng = random.Random(seed)
    train_data = rng.sample(training_set,k = t_p["n_train_examples"])
    val_data = rng.sample(val_set,k = t_p["n_val_examples"])
    swanlab.sync_wandb(wandb_run = False)
    with wandb.init(
        entity=wandb_entity,
        project=project,
        name=f"{variant}_seed{seed}_lr{t_p['learning_rate']}",
        config={**t_p, **variant_params, "variant": variant, "seed": seed},
    ) as run:
        columns = ["policy_step", "split", "question", "response", "ground_truth"]
        sample_rows = []

        run.define_metric("global_step")
        train_axis = "train_step" if off_policy else "global_step"
        if off_policy:
            run.define_metric("train_step")
            run.define_metric("clip_fraction", step_metric=train_axis)
        for metric in ("train_loss", "gradient_norm", "token_entropy", "train_mean_reward", "train_avg_format_reward"):
            run.define_metric(metric, step_metric=train_axis)
        run.define_metric("val_mean_reward", step_metric="global_step")
        run.define_metric("val_avg_format_reward", step_metric="global_step")
        run.define_metric("avg_response_length", step_metric="global_step")

        train_step = 0
        for i in range(t_p["num_rollout_steps"]):
            b_s = t_p["rollout_batch_size"] // group_size
            batch = rng.sample(population=train_data, k=b_s)
            repeated_prompts,response,ground_truth,_ = collect_rollouts(batch,prompt,server,
                                    sampling_params,b_s,)
            if any(response) is False:
                continue
            policy_step = i + 1
            if policy_step % t_p["log_rollout_interval"] == 0:
                for question_index, example in enumerate(batch[:3]):
                    # 每道题的 n 条回答连续存放，取其中第一条作为样例。
                    first_response = question_index * sampling_params["n"]
                    sample_rows.append([
                        policy_step, "train", example["question"],
                        response[first_response], ground_truth[first_response],
                    ])
                table = swanlab.echarts.Table()
                table.add(columns, sample_rows.copy())
                swanlab.log({"rollout_samples": table}, step=policy_step)

            # 同题回答连续排列。off-policy 将 256 条按 8 条切出 32 个训练批次。
            batches = [slice(start, start + train_batch_size) for start in range(0, len(response), train_batch_size)]
            old_batches = [None] * len(batches)
            if variant_params.get("importance_reweighting_method", "none") != "none":
                # 所有旧概率都在第一次 optimizer.step() 之前算完。
                old_batches = [
                    compute_old_log_probs(
                        model, tokenizer, repeated_prompts[rows], response[rows], train_batch_size // accum_steps,
                    )
                    for rows in batches
                ]
            for rows, old_log_probs in zip(batches, old_batches):
                loss, metadata = grpo_train_step(
                    model, tokenizer, optimizer, accum_steps, t_p["max_grad_norm"], r1_zero_reward_fn,
                    repeated_prompts[rows], response[rows], ground_truth[rows], group_size,
                    old_log_probs=old_log_probs, **variant_params,
                )
                train_step += 1
                train_rewards = metadata["avg_rewards"]
                metrics = {
                    "global_step": policy_step, "train_loss": loss.item(),
                    "gradient_norm": metadata["grad_norm"].item(), "token_entropy": metadata["token_entropy"].item(),
                    "train_mean_reward": train_rewards["mean_reward"],
                    "train_avg_format_reward": train_rewards["avg_format_reward"],
                }
                if off_policy:
                    metrics.update(train_step=train_step, clip_fraction=metadata["clip_fraction"].item())
                run.log(metrics)
            # 整轮训练完成后再把最新权重同步给 vLLM。
            server.sync_policy_weights(model)

            if (i + 1) % t_p["val_interval"] == 0:
                _,val_response,val_ground_truth,completion = collect_rollouts(val_data,prompt,server,
                                                    val_sampling_params,b_s,)
                _ , val_rewards = compute_rollout_rewards(r1_zero_reward_fn,val_response,
                                                                val_ground_truth)
                length = 0 
                for c in completion:
                    length += len(c.token_ids)
                avg_len = length / len(completion)

                run.log({"global_step":i + 1,"val_mean_reward":val_rewards["mean_reward"],"val_avg_format_reward":val_rewards["avg_format_reward"],
                         "avg_response_length":avg_len})

        run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run an on-policy or off-policy GRPO experiment.")
    parser.add_argument("--variant", choices=VARIANTS, default="grpo")
    parser.add_argument("--seed", type=int, default=sampling_params["seed"])
    parser.add_argument("--gradient-accumulation-steps", type=int)
    args = parser.parse_args()
    overrides = {}
    if args.gradient_accumulation_steps is not None:
        overrides["gradient_accumulation_steps"] = args.gradient_accumulation_steps
    main(variant=args.variant, sampling_params={**sampling_params, "seed": args.seed}, training_params=overrides)
