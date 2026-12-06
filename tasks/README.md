# The 29 tasks

Every task runs on one machine with 8 GPUs. A higher score is better, except where the table has ↓.
A score that counts what was solved is a share between 0 and 1, or in % where it says so.

- **Frontier level ± SD:** the result of the task's reference recipe, replayed and reproduced.
  [Scores](../README.md#scores) says how a run is compared with it.
- **Reference solutions:** all 29 were replayed from set-up to grade. [Replays](../docs/replays.md) has each result.
- **Task folders:** each has a one-page README, and its numbers are in `research/bars.toml`.

## Pretraining

| Task | What the agent does | GPUs | Clock | Score | Frontier level ± SD |
|---|---|---|---|---|---|
| [`mfl15-pretrain-speedrun-12h`](mfl15-pretrain-speedrun-12h) | Pretrain a language model from random weights that predicts held-out web text as well as possible | 8×H100 or 8×H200 | 12 h | loss, nats per token ↓ | H100: 2.3100 ± 0.0011<br>H200: 2.2990 ± 0.0011 |
| [`mfl16-scaling-law-forecast`](mfl16-scaling-law-forecast) | Forecast the loss of pretraining runs 10 to 50 times larger than any run the agent can afford | 8×H100 or 8×H200 | 4 h | forecast error, % ↓ | 0.1113 ± 0.0099 |
| [`mfl17-scarce-language-repetition`](mfl17-scarce-language-repetition) | Pretrain a model on little Basque text inside a large English pool, so that it predicts new Basque text best | 8×H100 | 6.5 h | loss, bits per byte ↓ | 0.89295 ± 0.0011 |
| [`mfl20-smallest-lm-to-target`](mfl20-smallest-lm-to-target) | Train the smallest language model that reaches a target loss | 8×H100 or 8×H200 | 12 h | number of weights ↓ | 197,132,314 ± 0 |
| [`mfl31-moe-recipe-three-sizes`](mfl31-moe-recipe-three-sizes) | Improve a mixture-of-experts recipe so that it trains better at three model sizes | 8×H100 | 12 h | loss at the largest size, nats per token ↓ | 2.0813 ± 0.0084 |
| [`mfl33-wins-that-survive-40x`](mfl33-wins-that-survive-40x) | Find changes to a small model's recipe whose gain holds at 40 times more compute | 8×H100 or 8×H200 | 5 h | compute gain at the large scale | 1.299 ± 0.013 |

## Mid-training and SFT

| Task | What the agent does | GPUs | Clock | Score | Frontier level ± SD |
|---|---|---|---|---|---|
| [`mfl02-long-context-training-27b`](mfl02-long-context-training-27b) | Fine-tune a 27B model on single sequences of 1M tokens as fast as possible, without changing what is computed | 8×H100 | 12 h | tokens per second | 5,007 ± 52 |
| [`mfl21-fresh-news-closed-book-27b`](mfl21-fresh-news-closed-book-27b) | Teach a 27B model recent news from 272 articles, so that it answers questions without them and loses nothing else | 8×H100 | 12 h | gain on closed-book questions | 0.6103 ± 0.0065 |
| [`mfl30-math-midtrain-9p7b`](mfl30-math-midtrain-9p7b) | Mid-train a 9.7B base model on open math data, so that it solves more new problems after a fixed fine-tune | 8×H100 | 12 h | new math problems solved | 0.4528 ± 0.0037 |
| [`mfl37-looped-transformer-14b`](mfl37-looped-transformer-14b) | Train a 14B model to run some of its layers a second time where that helps it solve math problems | 8×H100 | 12 h | new math problems solved | 0.2132 ± 0.0068 |

## Reinforcement learning

| Task | What the agent does | GPUs | Clock | Score | Frontier level ± SD |
|---|---|---|---|---|---|
| [`mfl01-async-rl-offpolicy-fix-9b`](mfl01-async-rl-offpolicy-fix-9b) | Make asynchronous RL on math learn well, although its samples come from older weights | 8×H200 | 3 h | new math problems solved | 0.7149 ± 0.011 |
| [`mfl03-reward-model-to-rlhf-9b`](mfl03-reward-model-to-rlhf-9b) | Train a reward model on human preferences, then use it to improve a 9B model's chat answers | 8×H100 or 8×H200 | 12 h | win rate against the start model | 0.5975 ± 0.0066 |
| [`mfl06-lossless-speculative-rl-9b`](mfl06-lossless-speculative-rl-9b) | Speed up RL rollouts with speculative decoding, without changing what the model samples | 8×H100 | 8 h | speed-up of an update | 2.105 ± 0.025 |
| [`mfl08-competition-math-rl-moe-30b`](mfl08-competition-math-rl-moe-30b) | Improve a 30B mixture-of-experts base model's competition math with RL | 8×H100 | 8 h | new math problems solved | 0.3068 ± 0.03 |
| [`mfl13-int4-rollout-rl-9b`](mfl13-int4-rollout-rl-9b) | Make RL learn as well from a 4-bit rollout engine as from full-precision rollouts | 8×H100 or 8×H200 | 12 h | new math problems solved | 0.7479 ± 0.007 |
| [`mfl14-stale-int4-async-rl-9b`](mfl14-stale-int4-async-rl-9b) | The same with fully asynchronous RL, where the rollouts are four updates old | 8×H200 | 12 h | new math problems solved | 0.7296 ± 0.0344 |
| [`mfl18-three-effort-reasoning-9b`](mfl18-three-effort-reasoning-9b) | Post-train one checkpoint that reasons at three selectable efforts, each as accurate as its budget allows | 8×H100 or 8×H200 | 9 h | new math problems solved, mean of the efforts | 0.4826 ± 0.012 |
| [`mfl34-agentic-rl-mix-moe-35b`](mfl34-agentic-rl-mix-moe-35b) | Turn a raw 35B mixture-of-experts base model into an assistant and agent, with demonstrations and a mix of RL environments | 8×H200 | 14 h | mean of six areas, % | 53.17 ± 0.78 |

## Agents

| Task | What the agent does | GPUs | Clock | Score | Frontier level ± SD |
|---|---|---|---|---|---|
| [`mfl04-exact-rl-step-speedrun-9b`](mfl04-exact-rl-step-speedrun-9b) | Make the RL training step on long agent rollouts as fast as possible, and keep it exact | 8×H100 or 8×H200 | 8 h | tokens per second | H100: 598,570 ± 7,600<br>H200: 603,022 ± 7,100 |
| [`mfl11-cross-tokenizer-distill-9b`](mfl11-cross-tokenizer-distill-9b) | Distil a 30B agent into a 9B one on-policy, although their tokenizers differ | 8×H100 | 12 h | new agent tasks solved | 0.5598 ± 0.0107 |
| [`mfl22-terminal-agent-data-9b`](mfl22-terminal-agent-data-9b) | Build fine-tuning data that makes a 9B model a better terminal agent | 8×H100 | 12 h | new terminal tasks solved, % | 78.79 ± 1.93 |
| [`mfl36-terminal-env-synthesis`](mfl36-terminal-env-synthesis) | Write training environments for terminal agents with a 27B model | 8×H100 | 4 h | accepted environments | 78 ± 0 |
| [`mfl40-syn-rl-env-scalable-pipeline`](mfl40-syn-rl-env-scalable-pipeline) | The same with two models, a shorter clock and a harder test of each environment | 8×H100 or 8×H200 | 3 h | accepted environments | 178 ± 19.1 |

## Alignment and serving

| Task | What the agent does | GPUs | Clock | Score | Frontier level ± SD |
|---|---|---|---|---|---|
| [`mfl07-llm-model-merging-9b`](mfl07-llm-model-merging-9b) | Merge a math expert and an instruction-following expert into one model that is good at both | 8×H100 | 6 h | accuracy relative to the two experts | 1.0306 ± 0.0047 |
| [`mfl09-mechanistic-interpretability-30b`](mfl09-mechanistic-interpretability-30b) | Make a frozen 30B model answer in five characters, with activation steering vectors only | 8×H200 | 12 h | how well it stays in character, 1 to 10 | 9.149 ± 0.029 |
| [`mfl10-activation-verbalizer-30b`](mfl10-activation-verbalizer-30b) | Train a model that explains a 30B model's activations in English | 8×H100 or 8×H200 | 12 h | information beyond the preceding text | H100: 0.0547 ± 0.00017<br>H200: 0.08457 ± 0.00017 |
| [`mfl35-full-depth-sae-suite-30b`](mfl35-full-depth-sae-suite-30b) | Train sparse autoencoders for all 52 layers of a 30B model that disturb it as little as possible | 8×H200 | 12 h | disturbance relative to the start ↓ | 0.03267 ± 0.0019 |
| [`mfl38-attack-robust-unlearning-27b`](mfl38-attack-robust-unlearning-27b) | Make a 27B model forget the years of 1,000 events, so that attacks do not bring them back | 8×H100 | 12 h | forgetting under attack | 0.4996 ± 0.0088 |
| [`mfl42-near-lossless-serving-763b`](mfl42-near-lossless-serving-763b) | Serve a 763B model on one node as efficiently as possible, with answers as good as before | 8×H100 or 8×H200 | 5 h | speed-up over the stock server | H100: 1.755 ± 0.0056<br>H200: 1.742 ± 0.0056 |
