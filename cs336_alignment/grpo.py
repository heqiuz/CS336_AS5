# | get_response_log_probs | 用训练模型算每个 token 的 log probability，按需返回 token entropy。 |
# | compute_rollout_rewards | 调已有 grader，给每份回答打分，返回原始奖励和统计信息。 |
# | compute_group_normalized_rewards | 把同一道题的多份回答作为一组，从奖励得到每份回答的 advantage。 |
# | compute_policy_gradient_loss | 计算每个 token 的策略梯度损失。后面的 off-policy 和 GSPO 会扩展这里。 |
# | aggregate_loss_across_microbatch | 按 response_mask 和指定的归一化方式，把 token 损失汇总成一个标量。 |
# | grpo_train_step | 接收一批 rollout，组织梯度累积和一次优化器更新，返回 loss 和日志指标。 |

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizerBase,PreTrainedModel,PreTrainedTokenizer
from torch.optim import Optimizer
from torch.nn.functional import log_softmax
from torch.nn.utils import clip_grad_norm_
from typing import Callable,Literal

def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, torch.Tensor]:
    if len(prompt_strs) != len(output_strs):
        raise ValueError("Expected one output per prompt")
    if not prompt_strs:
        empty = torch.empty((0, 0), dtype=torch.long)
        return {"input_ids": empty, "labels": empty.clone(), "response_mask": empty.bool()}

    # 分别分词以保留回答的起点，每条样本先拼接自己的两段，再统一补齐。
    prompts = tokenizer(prompt_strs, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    outputs = tokenizer(output_strs, add_special_tokens=False, return_attention_mask=False)["input_ids"]
    sequences = []
    masks = []
    for prompt_ids, output_ids in zip(prompts, outputs):
        sequence = torch.tensor(prompt_ids + output_ids, dtype=torch.long)
        mask = torch.zeros_like(sequence, dtype=torch.bool)
        mask[len(prompt_ids):] = True
        sequences.append(sequence)
        masks.append(mask)

    token_ids = pad_sequence(sequences, batch_first=True, padding_value=tokenizer.pad_token_id)
    response_mask = pad_sequence(masks, batch_first=True, padding_value=False)
    # 每列 mask 标记这一列要预测的 token，所以它和 labels 一起去掉第一列。
    return {
        "input_ids": token_ids[:, :-1],
        "labels": token_ids[:, 1:].clone(),
        "response_mask": response_mask[:, 1:],
    }


def get_response_log_probs( model: PreTrainedModel, input_ids: torch.Tensor,
                            labels: torch.Tensor, return_token_entropy: bool = False, ) -> dict[str, torch.Tensor]:
    logits = model(input_ids).logits
    log_prob = log_softmax(logits, dim=-1)
    log_probs = torch.gather(log_prob,-1,labels.unsqueeze(-1)).squeeze(dim=-1)
    if return_token_entropy:
        probs = log_prob.exp()
        token_entropy = - (probs * log_prob).sum(-1)
        return {
            "log_probs":log_probs,
            "token_entropy":token_entropy
        }
    return {
        "log_probs":log_probs,
    }

def compute_rollout_rewards(  reward_fn: Callable[[str, str], dict[str, float]], 
                            rollout_responses: list[str], repeated_ground_truths: list[str], ) -> tuple[torch.Tensor, dict[str, float]]:
    rewards = []
    format_rewards = []
    for i in range(len(rollout_responses)):
        all_reward = reward_fn(rollout_responses[i],repeated_ground_truths[i])
        rewards.append(all_reward["reward"])
        format_rewards.append(all_reward["format_reward"])
    mean_reward = sum(rewards) /len(rewards)
    avg_format_reward = sum(format_rewards) /len(format_rewards)
    raw_rewards = torch.tensor(rewards,dtype = torch.float32)
    return (raw_rewards,{"mean_reward":mean_reward,"avg_format_reward":avg_format_reward})

def compute_group_normalized_rewards( raw_rewards: torch.Tensor, group_size: int,
                                      baseline: Literal["mean", "none"] = "mean", advantage_eps: float = 1e-6, 
                                      advantage_normalizer: Literal["std", "none", "mean"] = "std", ):
    raw_reward = raw_rewards.reshape(-1,group_size)
    if baseline == "mean":
        group_mean = raw_reward.mean(-1,keepdim=True)
        raw_reward = raw_reward - group_mean

    if advantage_normalizer =="std":
        group_std = torch.std(raw_reward,-1,keepdim=True)
        raw_reward = raw_reward/(group_std + advantage_eps)
    elif advantage_normalizer =="none":
        pass
    else:
        raw_reward = raw_reward/(group_mean + advantage_eps)

    rewards_mean = float(raw_rewards.mean().item())
    rewards_std = float(raw_rewards.std().item())
    rewards_max = float(raw_rewards.max().item())
    rewards_min = float(raw_rewards.min().item())

    return (raw_reward.reshape(raw_rewards.size()),{
        "mean":rewards_mean,
        "std":rewards_std,
        "max":rewards_max,
        "min":rewards_min
    })

def compute_policy_gradient_loss(raw_rewards_or_advantages: torch.Tensor, policy_log_probs: torch.Tensor, 
                                 importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
                                   old_log_probs: torch.Tensor | None = None, cliprange: float | None = None, 
                                   response_mask: torch.Tensor | None = None, ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    raw_rewards_or_advantages = raw_rewards_or_advantages.reshape(-1,1)
    loss = - raw_rewards_or_advantages * policy_log_probs
    return (loss,{})


def aggregate_loss_across_microbatch( per_token_policy_gradient_loss: torch.Tensor, mask: torch.Tensor,
                                      loss_normalization: Literal["sequence", "constant"] = "sequence", 
                                      normalization_constant: int | None = None, ) -> torch.Tensor:
    loss_sum = (per_token_policy_gradient_loss * mask).sum(dim=-1)
    if loss_normalization =="sequence":
        lengths = mask.sum(dim= -1)
        loss_per_seq = loss_sum / torch.clamp(lengths,1)
        loss = loss_per_seq.mean(dim=-1)
    else:
        loss = loss_sum.sum()/normalization_constant
    return loss

def grpo_train_step(model: PreTrainedModel, tokenizer: PreTrainedTokenizer, optimizer: Optimizer, 
                    gradient_accumulation_steps: int, max_grad_norm: float | None, 
                    reward_fn: Callable[[str, str], dict[str, float]], repeated_prompts: list[str], 
                    rollout_responses: list[str], repeated_ground_truths: list[str], 
                    group_size: int, # Reward normalization 
                    baseline: Literal["mean", "none"] = "mean", advantage_eps: float = 1e-6, 
                    advantage_normalizer: Literal["std", "none", "mean"] = "std", 
                    # Importance reweighting and clipping 
                    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none", 
                    old_log_probs: torch.Tensor | None = None, cliprange: float | None = None, 
                    # Loss normalization 
                    loss_normalization: Literal["sequence", "constant"] = "sequence", 
                    normalization_constant: int | None = None, ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:

    data = tokenize_prompt_and_output(repeated_prompts,rollout_responses,tokenizer)
    input_ids = data["input_ids"].to(device=model.device)
    labels = data["labels"].to(device=model.device)
    response_mask = data["response_mask"].to(device=model.device)
    microbatch_size = len(input_ids) // gradient_accumulation_steps
    losses = torch.zeros((),device=model.device)
    raw_rewards,avg = compute_rollout_rewards(reward_fn,rollout_responses,repeated_ground_truths)
    raw_rewards_or_advantages,_ = compute_group_normalized_rewards(raw_rewards,group_size,baseline,advantage_eps,
                                                                advantage_normalizer)

    origin_batch_size = len(input_ids)
    keep =  raw_rewards_or_advantages!=0
    input_ids = input_ids[keep]
    labels = labels[keep]
    response_mask = response_mask[keep]
    raw_rewards_or_advantages = raw_rewards_or_advantages[keep]

    raw_rewards_or_advantages = raw_rewards_or_advantages.to(device=model.device)
    entropy_sum = response_token_count = 0
    for i in range(0, len(input_ids), microbatch_size):  
        inputs_microbatch = input_ids[i:i+microbatch_size]
        labels_microbatch = labels[i:i+microbatch_size]

        log_probs = get_response_log_probs(model,inputs_microbatch,labels_microbatch,True)
        entropy = log_probs["token_entropy"].detach().masked_select(response_mask[i:i+microbatch_size])
        response_token_count += entropy.numel()
        entropy_sum += entropy.sum()
        per_token_policy_gradient_loss,_ = compute_policy_gradient_loss(raw_rewards_or_advantages[i:i+microbatch_size],log_probs["log_probs"],
                                                                        importance_reweighting_method,old_log_probs,cliprange
                                                                        ,response_mask[i:i+microbatch_size])
        loss = aggregate_loss_across_microbatch(per_token_policy_gradient_loss,response_mask[i:i+microbatch_size]
                                                ,loss_normalization,normalization_constant)
        if loss_normalization =="sequence":
            loss =loss * (len(inputs_microbatch) / origin_batch_size)
        losses = losses + loss 
        loss.backward()
    if response_token_count > 0:
        token_entropy = entropy_sum / response_token_count

        if max_grad_norm:
            grad_norm = clip_grad_norm_(model.parameters(),max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()
        return losses,{"grad_norm":grad_norm,"token_entropy":token_entropy,"avg_rewards":avg}
    else:
        token_entropy = torch.tensor(float("nan"), device=model.device)
        zero = torch.zeros((), device=model.device)
        optimizer.zero_grad()
        return zero, {"grad_norm": zero, "token_entropy": token_entropy, "avg_rewards": avg}