# ChillRL

 - This is a project which records all my code and learnings while venturing out into the world of RL and Post training. 
 - This should cover everything from classic RL and Post Training to the ushering fields of Agentic RL and Harness Optimization.

 This repo is for my own reference so it's not much expected to be properly updated, modular etc... It is also not a guarantee that each and every method is gonna be covered in this repo or its subsequent folders since this is curated as per my reference and choices, keeping in mind my own aims and goals.

  - For reference, I will be using the following roadmap:

# **Stage 1 — Classical RL Fundamentals**

This is where you are currently starting.

| Name / Algorithm | Where to Study | Hands-On |
|---|---|---|
| RL fundamentals: agent, environment, state, action, reward | David Silver Lecture 1; HF Deep RL Unit 1 | Implement a simple environment where an agent chooses actions and receives rewards. |
| Markov Decision Processes (MDPs) | David Silver Lecture 2 | Implement a small Gridworld MDP. Define states, actions, transitions, and rewards. |
| Returns and discounting | David Silver Lecture 2; HF Deep RL Unit 1 | Calculate discounted returns for sample trajectories using PyTorch. |
| Policies and value functions | David Silver Lecture 2 | Implement a simple policy and calculate state values for a toy environment. |
| Bellman equations | David Silver Lectures 2–3 | Implement value iteration on a small Gridworld. |
| Multi-Armed Bandits | David Silver Lecture 1; supplementary bandit tutorials | Implement epsilon-greedy and compare it with a random policy. |
| Monte Carlo prediction | David Silver Lecture 4 | Implement Monte Carlo estimation of state values. |
| Temporal Difference Learning (TD) | David Silver Lecture 4 | Implement TD(0) to estimate state values. |
| SARSA and Q-learning | David Silver Lecture 5; HF Deep RL Unit 2 | Implement tabular Q-learning and understand SARSA conceptually. |
| Value function approximation | David Silver Lecture 6 | Replace a tabular value function with a small PyTorch neural network. |

## **Priorities**

Lectures 1, 2, 4, 5, and 6 are especially useful.

- Lecture 3 is worth understanding, but you do not need to spend too much time on dynamic programming.
- Q-learning and DQN are not your main specialization, so do not go deep into Atari or game-playing material.

## **Sources**

- [David Silver’s RL Lectures](https://davidstarsilver.wordpress.com/teaching/)
- [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction)

---

# **Stage 2 — Policy Gradients and Modern RL Algorithms**

This is a particularly important stage. These concepts form the mathematical foundation for understanding PPO and GRPO.

| Name / Algorithm | Where to Study | Hands-On |
|---|---|---|
| Policy Gradient Theorem | David Silver Lecture 7 | Derive the policy-gradient objective and understand why log probabilities are used. |
| REINFORCE | David Silver Lecture 7; HF Deep RL Unit 4 | Implement REINFORCE from scratch in PyTorch on CartPole. |
| Baselines and variance reduction | HF Deep RL Unit 4; Unit 6 introduction | Add a baseline to REINFORCE and compare training stability. |
| Actor-Critic | HF Deep RL Unit 6 | Implement an actor and critic network and train using A2C. |
| Advantage estimation | HF Deep RL Unit 6; PPO material | Calculate advantages using TD errors. |
| Generalized Advantage Estimation (GAE) | PPO explanations and CleanRL implementation | Implement GAE from scratch and compare it with simple returns. |
| PPO (Proximal Policy Optimization) | HF Deep RL Unit 8, Parts 1 and 2 | Implement PPO on CartPole or LunarLander. Understand clipping, entropy, value loss, and KL divergence. |

## **High Priority**

Do not skip:

- REINFORCE
- Actor-Critic
- GAE
- PPO

You should understand the underlying mathematics and implement at least REINFORCE and PPO yourself.

You can skip the more extensive Unity robotics and multi-agent game-playing exercises in the Hugging Face course.

## **Sources**

- [Hugging Face Unit 4 — REINFORCE](https://huggingface.co/learn/deep-rl-course/unit4/introduction)
- [Hugging Face Unit 6 — Actor-Critic](https://huggingface.co/learn/deep-rl-course/unit6/introduction)
- [Hugging Face Unit 8 — PPO](https://huggingface.co/learn/deep-rl-course/unit8/introduction)

---

# **Stage 3 — LLM Post-Training & RL for LLMs**

### Part A — Non-RL Post-Training

A language model can learn from demonstrations, teacher supervision, or rewards. Understand all three before moving into multi-turn agent training.

| Name / Algorithm | Where to Study | Hands-On |
|---|---|---|
| LLM post-training overview | [HF Training Agents Blog — Step 0](https://huggingface.co/blog/huggingface/train-agents); Training Agents Course Unit 1 | Inspect agent traces. Identify prompts, assistant messages, tool calls, tool outputs, and final answers. |
| Supervised Fine-Tuning (SFT) | HF Training Agents Blog — Step 1; Course Unit 2; [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) | Fine-tune a small open model on successful agent traces using LoRA/QLoRA. |
| Agent trace datasets | HF Training Agents Course Unit 1–2 | Prepare a dataset of tool-use conversations using the correct chat template. |
| Knowledge distillation | HF Training Agents Blog — Step 2; Course Unit 3; [TRL DistillationTrainer](https://huggingface.co/docs/trl/distillation_trainer) | Distill a stronger teacher's behavior into a smaller model. Start with response-based distillation, then understand on-policy distillation. |
| Preference optimization: DPO | Supplementary: [TRL DPO Documentation](https://huggingface.co/docs/trl/dpo_trainer) | Understand chosen/rejected responses and the DPO objective. A small implementation is optional. |
| Reward functions and verifiers | HF Training Agents Blog — Step 3 | Write a reward function that checks whether a generated answer or code solution is correct. |
| GRPO (Group Relative Policy Optimization) | HF Training Agents Blog — Step 3; Course Unit 4; [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer) | Train a small model using GRPO on a task with objectively verifiable rewards. |

## **Important Distinctions**

- **SFT** teaches the model to imitate successful demonstrations.
- **Distillation** transfers knowledge from a teacher to a student.
- **DPO** teaches from preference comparisons.
- **GRPO** optimizes the model using rewards from its own sampled outputs.

### Part B — Reinforcement Learning for LLMs

| Name / Algorithm | Where to Study | Hands-on |
|---|---|---|
| RL for LLMs Introduction | [HF LLM Course – Chapter 12](https://huggingface.co/docs/course/en/chapter12/2) | Understand how token generation maps to RL. |
| RLHF (Reinforcement Learning from Human Feedback) | [HF RLHF Blog](https://huggingface.co/blog/rlhf) | Study the SFT → Reward Model → RL pipeline. |
| Reward Modelling | [TRL RewardTrainer](https://huggingface.co/docs/trl/reward_trainer) | Train a reward model on preference data. |
| PPO for LLMs | [HF RLHF Blog](https://huggingface.co/blog/rlhf); [HF Algorithm Guide](https://huggingface.co/blog/karina-zadorozhny/guide-to-llm-post-training-algorithms) | Implement the clipped PPO loss in PyTorch. |
| KL Regularization | [HF GRPO Guide](https://huggingface.co/docs/trl/grpo_trainer) | Calculate KL divergence between policy and reference distributions in PyTorch. |
| RLAIF (Reinforcement Learning from AI Feedback) | [Constitutional AI Paper](https://arxiv.org/abs/2212.08073) | Optional — generate AI preference labels. |
| RLVR (RL with Verifiable Rewards) | [HF Training Agents Blog – Step 3](https://huggingface.co/blog/huggingface/train-agents) | Write a verifiable reward function for a maths task. |
| GRPO (Group Relative Policy Optimization) | [HF Training Agents Course – Unit 4](https://huggingface.co/learn/training-agents-course); [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer) | Implement group-relative advantages in PyTorch and train a small LLM using GRPOTrainer. |
| Evaluation & Reward Hacking | [HF Training Agents Blog](https://huggingface.co/blog/huggingface/train-agents); [TRL GRPO Guide](https://huggingface.co/docs/trl/grpo_trainer) | Compare base and trained models on held-out tasks. |

### Recommended Study Order

RL for LLMs → RLHF → Reward Modelling → PPO → KL Regularization → RLVR → GRPO → Evaluation

RLAIF is supplementary.

### Before Moving to Agentic RL

- [ ] Understand RLHF and reward modelling.
- [ ] Understand PPO clipping and KL regularization.
- [ ] Explain GRPO's group-relative advantages.
- [ ] Implement a verifiable reward function.
- [ ] Train a small LLM using GRPO.
- [ ] Evaluate the trained model on held-out tasks.

**Main priority** — GRPO, reward engineering, policy optimization and evaluation.

### Recommended order

SFT → LoRA → Distillation → DPO → RLHF fundamentals → Reward Modelling → KL Regularization → PPO for LLMs → RLVR → GRPO

RLAIF is supplementary.

### Before moving to Stage 4 — Agentic RL

- [ ] Run and evaluate an SFT experiment.
- [ ] Understand preference optimization and reward modelling.
- [ ] Understand PPO clipping and KL regularization.
- [ ] Explain how GRPO computes group-relative advantages.
- [ ] Implement a verifiable reward function.
- [ ] Run a GRPO experiment and evaluate on held-out prompts.

**Main priority** — SFT, policy optimization, reward engineering and GRPO.

# **Stage 4 — Agentic RL: Environments and Multi-Turn Training**

This stage begins to resemble your actual interests.

| Name / Concept | Where to Study | Hands-On |
|---|---|---|
| RL environments for LLM agents | HF Training Agents Blog — Step 4; Course Unit 5 | Build a simple environment where an agent solves a task through multiple interactions. |
| Environment state and action spaces | OpenEnv documentation; AgentGym-RL | Define environment observations, available actions, and transitions. |
| Multi-turn rollouts | HF Training Agents Course Unit 5 | Collect complete trajectories containing multiple model calls and tool responses. |
| Tool-use RL | HF Training Agents Blog — Step 4; ToRL | Train or adapt a model to use tools, observe results, and continue reasoning. |
| Verifiable rewards | GRPO + OpenEnv examples | Reward actual task completion rather than whether the final response merely looks convincing. |
| Episode management | OpenEnv documentation | Implement resets, episode termination, environment state, and success conditions. |
| AgentGym-RL | [AgentGym-RL](https://github.com/WooooDyy/AgentGym) | Study its environment design and benchmarks. Reproduce or adapt one small task. |
| ToRL | [ToRL Research](https://arxiv.org/search/?query=ToRL&searchtype=all) | Study tool-integrated reasoning and how tool interactions can be incorporated into RL training. |

## **Main Hands-On Project**

Build a small multi-turn environment, connect it to a model, collect rollouts, calculate rewards, and train it with GRPO.

Do not begin with a complicated coding agent. Start with a constrained task whose success can be verified objectively.

# **Stage 5 — Advanced Agent Training Infrastructure**

Once you understand the environment and training loop, learn how to make the process efficient at scale.

| Name / Concept | Where to Study | Hands-On |
|---|---|---|
| Synchronous vs. asynchronous rollouts | HF Training Agents Blog — Step 5; TRL AsyncGRPO documentation | Understand the difference between generating rollouts synchronously and asynchronously. |
| AsyncGRPO | [TRL AsyncGRPO Documentation](https://huggingface.co/docs/trl/async_grpo_trainer) | Run a small asynchronous training example if suitable compute is available. |
| Disaggregated training and inference | HF Training Agents Blog — Step 5; [TRL Examples](https://huggingface.co/docs/trl/example_overview) | Understand how generation and optimization can run on separate GPUs. |
| vLLM and inference engines | [vLLM Documentation](https://docs.vllm.ai/) | Run inference using vLLM and understand its role in rollout generation. |
| Weight synchronization | AsyncGRPO and distributed training documentation | Understand how updated model weights are propagated to generation workers. |
| Stale rollouts and off-policy effects | PPO/GRPO literature and asynchronous RL material | Understand what happens when rollouts are generated using older policy weights. |
| Distributed rollout collection | TRL AsyncGRPO examples | Study parallel rollout workers and how their outputs are collected by the trainer. |
| Throughput and GPU utilization | TRL examples; vLLM documentation | Measure generation throughput and identify bottlenecks. |

## **Important Distinction**

**Asynchronous training and disaggregated training are related, but not identical.** You can have asynchronous rollouts without necessarily having a completely separate generation and training cluster.

Do not build distributed infrastructure merely to learn it. Understand the concepts first, then run the examples when you have suitable compute.

---

# **Stage 6 — Agentic RL for Harness Optimization**

This is where you move from learning existing algorithms to investigating your own research problems.

| Name / Concept | Where to Study | Hands-On |
|---|---|---|
| Agent harness architecture | HF Training Agents Blog — Step 5; multi-harness RL material | Study how an existing harness handles tools, memory, execution, recovery, and control flow. |
| Training through real harnesses | HF Training Agents Blog — Step 5; [Multi-Harness RL Guide](https://huggingface.co/spaces/Trackio/trl-multi-harness-rl) | Connect an RL training loop to a real agent harness. |
| Harness-aware rollout collection | AsyncGRPO, OpenEnv, and multi-harness RL examples | Collect complete task executions through your harness rather than isolated model responses. |
| Reward engineering for agents | GRPO and agent-environment literature | Design rewards for task completion, tool efficiency, recovery, and correctness. |
| Tool-selection policies | Policy gradients, GRPO, and contextual bandits | Train a model or lightweight policy to choose appropriate tools based on execution context. |
| Retry and recovery policies | Actor-Critic, GRPO, and agent trace research | Learn when an agent should retry, change strategy, recover, or stop. |
| Memory optimization | Agent memory research and RL environment design | Experiment with policies for what to retain, retrieve, and discard. |
| Harness configuration optimization | RL, contextual bandits, and black-box optimization | Optimize selected harness parameters against measurable task outcomes. |
| Evaluation and ablations | Agent benchmarks, statistical evaluation, and experiment design | Compare learned approaches against fixed harness policies using success rate, cost, latency, recovery metrics, and ablations. |