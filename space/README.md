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

1. Create a new Gradio Space on Hugging Face (select **ZeroGPU** if you have HF PRO / a Community GPU grant, or **CPU basic** for instant examples + fast spatial/timing diff).
2. Push the files in this `space/` directory (`app.py`, `requirements.txt`, `README.md`) to your Space repo.
3. Pre-computed examples load automatically from the repository's `docs/demo/` folder (zero GPU used to view examples; only live user uploads up to 30 s invoke GPU inference).

## Example licences

- **BotFails** (`coffee_spill.html`): Apache-2.0 (`kantine/BotFails`).
- **Spinning table** (`spin_*.html`): verify `ewinchell07/so101-spinning-table-*` dataset licence on Hugging Face before redistributing raw videos; the pre-computed HTML reports contain downsampled comparison frames from the public dataset.
