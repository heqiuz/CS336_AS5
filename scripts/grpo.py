# |  |  |
# |---|---|
# | main | 读取模型、数据路径和实验参数，初始化训练模型、优化器与 vLLM，组织多轮采样、更新和验证。 |
# | collect_rollouts | 从训练集取题目，通过 vLLM 生成回答，整理出彼此对应的 prompt、回答、标准答案。 |
# | evaluate_policy | 在验证集上评测当前策略，记录奖励、回答长度和生成样例。这里可以复用你写提示词基线时熟悉的模板和 grader。 |

import argparse

from cs336_alignment.vllm_utils import *
from cs336_alignment.grpo import grpo_train_step,compute_rollout_rewards
from cs336_alignment.checkpoint import get_model_and_tokenizer
import random
import json
from pathlib import Path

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

# 作业里的 on-policy 变体共用同一个训练步，只切换这三项参数。
VARIANTS = {
    "grpo": {"baseline": "mean", "advantage_normalizer": "std", "loss_normalization": "sequence"},
    "grpo_constant": {"baseline": "mean", "advantage_normalizer": "std", "loss_normalization": "constant"},
    "dr_grpo": {"baseline": "mean", "advantage_normalizer": "none", "loss_normalization": "constant"},
    "rft": {"baseline": "none", "advantage_normalizer": "none", "loss_normalization": "constant"},
    "maxrl": {"baseline": "mean", "advantage_normalizer": "mean", "loss_normalization": "constant"},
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

def main(model_path = model_path,prompt = r1_path,
         train_path =train_data,val_path = val_data ,sampling_params = sampling_params,
         training_params = training_params, variant="grpo"):
    import swanlab
    import wandb
    from cs336_alignment.drgrpo_grader import r1_zero_reward_fn

    t_p = training_params
    seed = sampling_params["seed"]
    variant_params = VARIANTS[variant].copy()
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
        run.define_metric("train_loss", step_metric="global_step")
        run.define_metric("gradient_norm",step_metric="global_step")
        run.define_metric("token_entropy",step_metric="global_step")
        run.define_metric("train_mean_reward", step_metric="global_step")
        run.define_metric("train_avg_format_reward", step_metric="global_step")        
        run.define_metric("val_mean_reward", step_metric="global_step")
        run.define_metric("val_avg_format_reward", step_metric="global_step")
        run.define_metric("avg_response_length", step_metric="global_step")

        for i in range(training_params["num_rollout_steps"]):
            b_s = t_p["rollout_batch_size"] // t_p["group_size"]
            batch = rng.sample(train_data, k=b_s)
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

            loss, metadata = grpo_train_step(
                model, tokenizer, optimizer, t_p["gradient_accumulation_steps"],
                t_p["max_grad_norm"], r1_zero_reward_fn, repeated_prompts,
                response, ground_truth, t_p["group_size"], **variant_params,
            )
            train_rewards = metadata["avg_rewards"]

            server.sync_policy_weights(model)
            
            run.log({"global_step":i + 1,"train_loss":loss.item(),"gradient_norm":metadata["grad_norm"].item(),"token_entropy":metadata["token_entropy"].item(),
                     "train_mean_reward":train_rewards["mean_reward"],"train_avg_format_reward":train_rewards["avg_format_reward"]})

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
    parser = argparse.ArgumentParser(description="Run an on-policy GRPO experiment.")
    parser.add_argument("--variant", choices=VARIANTS, default="grpo")
    parser.add_argument("--seed", type=int, default=sampling_params["seed"])
    args = parser.parse_args()
    main(variant=args.variant, sampling_params={**sampling_params, "seed": args.seed})
