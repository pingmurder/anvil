# Anvil

An RL and reward-training toolset: disaggregated GRPO with programmatic, verifiable rewards and adapter-only training.

## Purpose

Train small LoRA/QLoRA adapters against verifiable outcomes. The base model is never replaced; the adapter is the deliverable. The first real job is a narrow rule-or-escalate judge adapter for a small local model, where the reward is behaving correctly on escalations.

## Architecture

- **Job manifest** declares the base model, task source, reward function, group size, LoRA config, and budget.
- **Task queue** (SQLite) carries requests from the trainer to the workers and scored rollouts back. Every request and rollout is stamped with the adapter version it belongs to, so rollouts stay on-policy (staleness 0, asserted in the toy run).
- **Rollout workers** (vLLM in production) generate G samples per task and hot-load the newest published adapter before claiming work.
- **Reward service** scores each rollout with a pluggable pure-Python function: deterministic, no network, clock, RNG, or model calls, so every score is re-computable for audit. An exception scores 0 with an error note; it never kills the run. LLM-as-judge rewards are a separate, explicitly flagged class.
- **Trainer** is TRL's GRPOTrainer, adapter-only, wired to the queue through TRL's rollout hook. After each step it publishes `adapters/v{step}` and the workers pick it up on their next claim. Adapter sync is one way, trainer to workers.

There is no VRAM pooling and no model sharding across machines. Each node holds a whole copy of the policy it serves.

## Hardware shape

Designed for a two-node home rig: an RTX 3060 (12 GB) time-shares training and generation, and an RTX 4070 (8 GB) runs reward and support work. The trainer budget on the 3060 is measured, not guessed: about 10.2 of 11.7 GB at micro-batch 1. Adapter-only training is the constraint the whole design respects.

## Status

ANVIL-1, the plumbing milestone, is done: the toy end-to-end loop runs clean (task queue, 32 rollouts generated and scored, 4 GRPO steps, adapters published each round and hot-loaded by the worker, zero version mismatches). The toy ran on CPU and proves the loop only; it makes no quality or GPU claims. GPU bring-up on the two nodes is in progress.

Anvil is a standalone toolset with its own repo and dev track. Larger systems consume it as a client by supplying a job manifest, a task source, and a reward function.

## Author

Brian Guy, AI Solutions Architect, Solutions Prodigy (Montgomery, Texas).
More: [veritymcp.tech](https://veritymcp.tech) · [research corpus](https://research.bash.tools) · [@AIArch242](https://x.com/AIArch242)
