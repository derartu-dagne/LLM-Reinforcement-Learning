# Direct Preference Optimization (DPO)

## Objectives
By completing this notebook, you will be able to:
1. **Understand the theoretical derivation** of Direct Preference Optimization (DPO) from KL-constrained reward maximization and the Bradley–Terry preference model, and see how it optimizes preferences without an explicit reward model or PPO loop.
2. **Prepare and format preference datasets** (`prompt`, `chosen`, `rejected`) into ChatML templates (`<|im_start|>user`, `<|im_start|>assistant`) and filter sequence lengths to fit GPU memory.
3. **Run Stage 1 — Supervised Fine-Tuning (SFT)** manually in PyTorch on `chosen` sequences using `HuggingFaceTB/SmolLM2-135M-Instruct` and inspect SFT training loss and sample generations.
4. **Run Stage 2 — Direct Preference Optimization (DPO)** manually in PyTorch using a trainable policy model ($\pi_\theta$) and a frozen reference model ($\pi_{\text{ref}}$), masking completion tokens via `get_logprob`.
5. **Compare SFT and DPO outputs** side by side and inspect DPO loss progression.

---

## Table of Contents
1. [Objectives](#objectives)
2. [Theoretical Derivation](#theoretical-derivation)
   - [KL-Constrained Objective & Optimal Policy](#kl-constrained-objective--optimal-policy)
   - [Bradley–Terry Model & DPO Loss](#bradleyterry-model--dpo-loss)
   - [Illustrative Example](#illustrative-example)
3. [Prerequisites](#prerequisites)
4. [Prepare Dataset](#prepare-dataset)
5. [Run Supervised Fine-tuning (SFT)](#run-supervised-fine-tuning-sft)
6. [Test Trained Model (SFT-ed Model)](#test-trained-model-sft-ed-model)
7. [Run DPO Training](#run-dpo-training)
   - [1. Load a Policy Model](#1-load-a-policy-model)
   - [2. Load a Reference Model](#2-load-a-reference-model)
   - [3. Create Dataset](#3-create-dataset)
   - [4. Train with DPO](#4-train-with-dpo)
   - [5. Test Generated Model](#5-test-generated-model)
8. [References](#references)

---

<a id="theoretical-derivation"></a>
## Theoretical Derivation

<a id="kl-constrained-objective--optimal-policy"></a>
### KL-Constrained Objective & Optimal Policy
Starting from the RLHF KL-constrained reward maximization problem with reverse KL divergence $\mathbb{D}_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ and hyperparameter $\beta$:

$$\max_{\pi_\theta} \; \mathbb{E}_{x,\, y \sim \pi_\theta(y|x)} \left[ r(x, y) - \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)} \right]$$

Setting the partition function $Z(x) = \sum_y \pi_{\text{ref}}(y|x) \exp\!\left(\frac{1}{\beta} r(x,y)\right)$ defines the optimal policy $\pi^*(y|x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y|x) \exp\!\left(\frac{1}{\beta} r(x,y)\right)$ and expresses the reward in terms of the policy and reference distributions[cite: 1]:

$$r(x,y) = \beta \log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$$

<a id="bradleyterry-model--dpo-loss"></a>
### Bradley–Terry Model & DPO Loss
Substituting $r(x,y)$ into the Bradley–Terry preference probability $p(y_1 \succ y_2 \mid x) = \sigma(r(x, y_1) - r(x, y_2))$ cancels $Z(x)$ and gives the DPO minimization objective over sequence log-probabilities $\log \pi(y) = \sum_{n=1}^N \log \pi(y^{(n)})$[cite: 1]:

$$\mathcal{L}_{\text{DPO}} = -\log \sigma\!\left( \beta \log \frac{\pi_\theta(y_1|x)}{\pi_{\text{ref}}(y_1|x)} - \beta \log \frac{\pi_\theta(y_2|x)}{\pi_{\text{ref}}(y_2|x)} \right)$$

<a id="illustrative-example"></a>
### Illustrative Example
From `HumanLLMs/Human-Like-DPO-Dataset` (`chosen` vs. `rejected`)[cite: 1]:
- **Prompt ($x$):** *"Oh, I just saw the best meme - have you seen it?"*[cite: 1]
- **Rejected ($y_2$):** *"I'm an artificial intelligence language model, I don't have personal experiences or opinions..."* *(Stiff, formal AI disclaimer)*[cite: 1]
- **Chosen ($y_1$):** *"😂 Ah, no I haven't! I'm dying to know, what's the meme about? Is it a funny cat or a ridiculous situation? Spill the beans! 🤣"* *(Casual, conversational tone)*[cite: 1]

---

<a id="prerequisites"></a>
<a id="prepare-dataset"></a>
<a id="run-supervised-fine-tuning-sft"></a>
<a id="test-trained-model-sft-ed-model"></a>
<a id="run-dpo-training"></a>
<a id="1-load-a-policy-model"></a>
<a id="2-load-a-reference-model"></a>
<a id="3-create-dataset"></a>
<a id="4-train-with-dpo"></a>
<a id="5-test-generated-model"></a>

<a id="references"></a>
## References
1. **Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023).** *Direct Preference Optimization: Your Language Model is Secretly a Reward Model.* NeurIPS 2023. https://arxiv.org/abs/2305.18290[cite: 1]
2. **Bradley, R. A., & Terry, M. E. (1952).** *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons.* Biometrika, 39(3/4), 324–345.
3. **Hong, J., Lee, N., & Thorne, J. (2024).** *ORPO: Monolithic Preference Optimization without Reference Model* / **MPO (Mixed Preference Optimization)** discussion in `02-dpo.ipynb` (https://arxiv.org/pdf/2403.19443)[cite: 1].
4. **Hugging Face Datasets & Models:** `HumanLLMs/Human-Like-DPO-Dataset` and `HuggingFaceTB/SmolLM2-135M-Instruct`[cite: 1].
