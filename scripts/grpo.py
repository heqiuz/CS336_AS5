# |  |  |
# |---|---|
# | main | 读取模型、数据路径和实验参数，初始化训练模型、优化器与 vLLM，组织多轮采样、更新和验证。 |
# | collect_rollouts | 从训练集取题目，通过 vLLM 生成回答，整理出彼此对应的 prompt、回答、标准答案。 |
# | evaluate_policy | 在验证集上评测当前策略，记录奖励、回答长度和生成样例。这里可以复用你写提示词基线时熟悉的模板和 grader。 |

def collect_rollouts():


def evaluate_policy():


def main(model,prompt,train_path,val_path,):


if __name__ == "__main__":
    main()