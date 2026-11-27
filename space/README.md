---
title: rollout-diff
emoji: 🤖
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
license: apache-2.0
---

# rollout-diff Space

A git diff for robot runs — compare two fixed-camera videos of the same robot job in the same start scene, with no VLM and no training (Apache-2.0).

## Deploying on Hugging Face Spaces

1. Create a new Gradio Space on Hugging Face:
   - **ZeroGPU** (free for eligible personal accounts with verified email > 30 days, up to 2 Spaces; HF PRO gives up to 10 Spaces and 8x daily quota) runs `--world-diff` fast on GPU.
   - **CPU basic** (free) also works for instant pre-computed examples and fast spatial + timing diff.
2. Push the files in this `space/` directory (`app.py`, `requirements.txt`, `README.md`) to your Space repo.
3. Pre-computed examples load automatically from the repository's `docs/demo/` folder (zero GPU used to view examples; only live user uploads up to 30 s invoke GPU inference).

## Example licences

- **BotFails** (`coffee_spill.html`): Apache-2.0 (`kantine/BotFails`).
- **Spinning table** (`spin_*.html`): public `ewinchell07` SO-101 spinning-table dataset (MIT on the author's robotics datasets; verify the specific dataset card on Hugging Face before redistributing raw videos).
