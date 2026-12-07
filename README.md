# Direct Preference Optimization (DPO) from Scratch

Implement Direct Preference Optimization end-to-end: log-prob utilities, a policy model, Bradley–Terry preferences, the DPO loss and gradients, IPO variants, and a full train/eval pipeline. Build the math that aligns language models to human preferences without a separate reward model or RL loop.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** log_softmax
- [x] **2.** softmax
- [x] **3.** gather_token_logprobs
- [x] **4.** masked_sequence_logprob
- [x] **5.** init_policy_params
- [x] **6.** policy_token_logits
- [x] **7.** policy_sequence_logprob
- [x] **8.** sequence_logprob_grad
- [x] **9.** bradley_terry_loss
- [x] **10.** reward_accuracy
- [x] **11.** build_preference_pairs
- [x] **12.** sample_preference_batch
- [x] **13.** freeze_reference_logprobs
- [x] **14.** policy_reference_logratio
- [x] **15.** dpo_pair_margin
- [x] **16.** dpo_loss
- [x] **17.** dpo_loss_grad
- [x] **18.** dpo_train_step
- [x] **19.** train_dpo
- [x] **20.** length_normalized_logprob
- [x] **21.** ipo_loss
- [x] **22.** implicit_reward
- [x] **23.** preference_accuracy
- [x] **24.** kl_to_reference
- [x] **25.** reward_margin_stats
- [x] **26.** evaluate_dpo
- [x] **27.** run_dpo_pipeline

### Output from running in DeepML 
```
DPO pair margins: [ 0.05 -0.04  0.04 -0.03]
DPO loss: 0.690853
IPO loss: 24.665
preference accuracy (toy): 0.5
reward margin stats (toy): {'mean_margin': 0.004999999999999994, 'std_margin': 0.04031128874149275, 'frac_positive': 0.5}

DPO training: loss 0.6931 -> 0.0894
eval preference_accuracy: 1.0
eval mean reward margin : 2.4207
eval dpo_loss           : 0.0864
```


---

Built on Deep-ML.

---

## Corrections

Fix these before anything else; the training numbers above do not mean what they appear to mean.

- [ ] **1. The model is not next-token prediction.** `policy_token_logits` (`model.py:84`) computes position t's logits from the embedding of token t, and `policy_sequence_logprob` (`model.py:113`) then reads off the probability of that same token t. There is no shift and no context, so the model learns p(x_t | x_t) rather than p(x_t | x_<t). The `prompts` array built in `scaffold.py` is never used. Add the one-position shift and give the model real context.
- [ ] **2. The task cannot fail.** In `scaffold.py`, chosen tokens are drawn from `[0, 6)` and rejected from `[6, 12)`, so token identity alone separates the two, and `evaluate_dpo` runs on the same pairs it trained on. "preference_accuracy 1.0" therefore measures nothing. Add a held-out split and preferences that depend on context or ordering rather than on vocabulary range.
- [ ] **3. `kl_to_reference` is not a KL.** `model.py:508` averages the log-ratio over the dataset's chosen and rejected responses, which are not samples from the policy, so the value can go negative. Either sample from the policy and estimate the KL properly (k3 works), or rename it to "mean log-ratio on preference data".
- [ ] **4. The hand-derived gradients are unverified.** `sequence_logprob_grad` and `dpo_loss_grad` are the most interesting part of this repo and nothing confirms them. Add a finite-difference check, or compare against `torch.autograd`, as a test.
- [ ] **5. Mixed return types.** `masked_sequence_logprob`, `ipo_loss` and `length_normalized_logprob` return torch tensors while everything else returns numpy, and `length_normalized_logprob` is never called. Pick one framework and use it throughout.

## Extensions

- [ ] **Port the policy to a tiny causal transformer in PyTorch.** The RLVR repo already has one. That gives real context, makes the next-token fix unambiguous, and lets autograd check the numpy gradients.
- [ ] **Generate preferences from a ground-truth reward.** Then true reward can be plotted against implicit reward, which exposes overoptimization and the known DPO failure where the likelihoods of chosen *and* rejected responses both fall.
- [ ] **Compare DPO vs. IPO vs. length-normalized DPO (SimPO-style)** on the same data, same seeds, with CIs.
- [ ] **Figures.** Chosen and rejected implicit rewards over training, margin distribution, and held-out preference accuracy per step.

## Restructuring

- [ ] Split `model.py` into `logprobs.py`, `policy.py`, `losses.py`, `train.py`, `eval.py`. Drop the `# Step N` headers, the leftover `# TODO` lines, and the repeated mid-file imports.
- [ ] Add `pyproject.toml` with pinned versions, a CLI or YAML config, and one place where seeds are set.
- [ ] Add `tests/`: the gradient check above, log-softmax and masking edge cases, and a held-out-split regression test. Wire it to GitHub Actions.
- [ ] Rewrite this README as a short technical report — motivation, the DPO objective and its Bradley–Terry derivation, results table with CIs, plots, limitations, references — and keep the Deep-ML credit as a one-line footnote rather than a step checklist.

## References

- [Rafailov et al. 2023, "Direct Preference Optimization" (NeurIPS)](https://arxiv.org/abs/2305.18290)
- [Azar et al. 2024, "A General Theoretical Paradigm to Understand Learning from Human Preferences" (IPO, AISTATS)](https://arxiv.org/abs/2310.12036)
