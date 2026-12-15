# Proximal Policy Optimization (PPO)

This section is part of the **LLM-Reinforcement-Learning** repository. It introduces PPO from its policy-gradient foundations through a from-scratch PyTorch implementation and an LLM/Qwen-oriented RLHF workflow.

## Key concepts

- **Actor / policy:** selects actions or predicts next-token distributions.
- **Critic / value function:** estimates expected future return.
- **Advantage:** measures how much better an action performed than the baseline expectation.
- **GAE:** computes a lower-variance advantage estimate using TD residuals.
- **Clipping:** limits the incentive for overly large policy probability changes.
- **Reference policy:** in RLHF, a frozen model used to measure and regularize policy drift.
- **Reward model:** scores generated responses; it is distinct from the PPO value function.

## Important notes

- The from-scratch implementation is designed for learning, not benchmark reproduction.
- PPO is on-policy: collect fresh rollouts after a limited number of optimization epochs.
- The Qwen notebook pins a legacy TRL API. Do not mix it with code written for a different TRL release.
- The Qwen notebook uses a deliberately weak toy reward only to demonstrate data flow. It must not be treated as a meaningful quality or safety reward.
- LLM PPO can require substantial GPU memory. Begin with a small checkpoint, short sequences, and tiny batches.
- Evaluate model behavior independently; reward-model score alone is insufficient.

## References

- Schulman et al. (2017), *Proximal Policy Optimization Algorithms*.
- Sutton & Barto, *Reinforcement Learning: An Introduction*, 2nd ed.
- Hugging Face TRL documentation: https://huggingface.co/docs/trl
- Qwen model collection: https://huggingface.co/Qwen
- Ouyang et al. (2022), *Training language models to follow instructions with human feedback*.
