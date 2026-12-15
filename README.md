# Qualm: a second reader for ICU sepsis alarms

Qualm is a post-trained open language model that reviews each alarm from an ICU (Intensive Care Unit) sepsis screener and silences the ones the chart can explain away, citing the chart value it relied on. It can remove alarms but never add them.

Trained on PhysioNet 2019 hospital A and tested on hospital B, which it never saw:

| | gpt-oss-20b | Nemotron 3.5 Lightning |
|---|---|---|
| False alarms per patient per day | 4.7 → 3.6 (−24%) | 4.7 → 3.1 (−34%) |
| Septic patients alerted within 3 h of onset | 80.4% → 79.4% | 80.7% → 76.9% |
| PhysioNet 2019 utility (0 = never alarm, 1 = perfect) | 0.087 → 0.113 | 0.099 → 0.133 |
| Silenced alarms that were false | 97% | – |
| Draws of 3,000 hospital B patients | 3 | 5 |

**Research result only. Not a medical device and not for clinical care.**

Built by Lucy Lu for White Circle's [Halo Competition](https://github.com/whitecircle/halo) (December 2026). Everything below is free to download.

## Download

| What | Where | Licence |
|---|---|---|
| gpt-oss-20b veto, merged BF16 (16-bit brain floating point) weights (~42 GB) | [lucy143/gpt-oss-20b-sepsis-veto](https://huggingface.co/lucy143/gpt-oss-20b-sepsis-veto) | Apache 2.0 |
| Nemotron 3.5 Lightning veto, merged BF16 weights | [lucy143/nemotron-3.5-lightning-sepsis-veto](https://huggingface.co/lucy143/nemotron-3.5-lightning-sepsis-veto) | OpenMDW 1.1 (NVIDIA's base licence, kept with the weights) |
| gpt-oss training data: SFT (Supervised Fine-Tuning) sets, GRPO (Group Relative Policy Optimization) prompts, White Circle-scored groups, SFT adapter, trajectories | [lucy143/halo-sepsis-veto-training](https://huggingface.co/datasets/lucy143/halo-sepsis-veto-training) | CC BY 4.0 |
| Nemotron training data and SFT adapter | [lucy143/halo-nemotron-sepsis-veto-training](https://huggingface.co/datasets/lucy143/halo-nemotron-sepsis-veto-training) | CC BY 4.0 |
| Screener (LightGBM, 1.46 MB, runs in plain NumPy) | `models/signature-clean/` in the code below | see Code |
| Code, configs, experiment log, reproduction | [lucyellu/halo, branch `work`](https://github.com/lucyellu/halo/tree/0df38e88c4be2fc1161041a77e3b0460719a1b61) and [branch `work-nemotron`](https://github.com/lucyellu/halo/tree/d6c926706f74f3bfd1bf636fc81a495eaede05de) | Halo License (Apache 2.0 with White Circle's supplemental terms) |
| Source data | [PhysioNet/CinC Challenge 2019 v1.0.0](https://physionet.org/content/challenge-2019/1.0.0/) | CC BY 4.0 |

The code links above are pinned to the exact commits that were submitted.

## Try it

**Check the saved results on a laptop (seconds, no GPU, no keys):**

```bash
git clone -b work https://github.com/lucyellu/halo && cd halo
python3 competition/sepsis/reproduce.py recorded --out /tmp/sepsis-recorded
```

**Rebuild the screener's hospital B scores on CPU (a few minutes, needs NumPy):**

```bash
python3 competition/sepsis/reproduce.py screener --out /tmp/sepsis-screener
```

**Run the full three-seed evaluation with the public weights (about 75 minutes on one H100):**

```bash
bash competition/reproduction/run_gpu.sh /scratch/sepsis-three-seed
```

**Serve the gpt-oss veto:**

```bash
vllm serve lucy143/gpt-oss-20b-sepsis-veto
```

The clinical prompt and the `{"decision": "alarm" | "hold", "reason": ...}` reply format are in `competition/sepsis/judge_eval.py`. The full guide is [competition/reproduction/README.md](https://github.com/lucyellu/halo/blob/0df38e88c4be2fc1161041a77e3b0460719a1b61/competition/reproduction/README.md).

## How it works

1. **Screener.** A rebuild of the 2019 Challenge winner (Morrill et al.) with ICU length of stay and measurement counts removed, because those predicted sepsis at hospital A and not at hospital B. It scores every hour and raises an alarm above 0.50.
2. **Veto.** At each alarm the language model reads the last 24 hours of the chart and the screener's risk, then answers keep or hold with a one-sentence reason. An unreadable reply keeps the alarm.
3. **Training.** LoRA (Low-Rank Adaptation) SFT (Supervised Fine-Tuning) on balanced alarms, then offline GRPO (Group Relative Policy Optimization) with a reward that charges more for silencing a true alarm (−1.5) than for keeping a false one (−1). White Circle's policy service checked each reason against three rules: cite a chart value, don't contradict the decision, never veto a patient in shock.

## Ideas to build on

- Let the veto say "not sure yet" on charts unlike its training data, and keep the alarm then.
- Replace the single alarm with an hourly escalation ladder: watch, investigate, fluids, antibiotics, vasopressors.
- Test on eICU (eICU Collaborative Research Database) or MIMIC-IV (Medical Information Mart for Intensive Care IV) with verified onset labels, then in a silent bedside deployment.
- Try the veto behind a simple rule-based alert (SIRS (Systemic Inflammatory Response Syndrome), qSOFA (quick Sequential Organ Failure Assessment), NEWS2 (National Early Warning Score 2)), which raises far more false alarms than this screener.

## Limits

- Replays of public records from two hospitals. No bedside test. Hospital B also informed which checkpoint was picked.
- About 1 septic patient in 100 loses a timely alert with gpt-oss, and about 4 in 100 with Nemotron.
- In a simulated surge at about twice the usual sepsis rate, the veto made the score worse.
- Sepsis onset labels partly reflect when clinicians ordered cultures and antibiotics.

## Read more

- Paper: *coming soon*
- Blog post: [Hours Ahead, Not Years Away](https://lucylu.org/blog/hours-ahead-not-years-away/)
- Competition write-ups: [gpt-oss entry](https://huggingface.co/spaces/lucy143/halo-sepsis-veto) · [Nemotron entry](https://huggingface.co/spaces/lucy143/halo-nemotron-sepsis-veto)
- Demos: [Catching Sepsis Sooner](https://catching-sepsis-sooner.lovable.app) · [patient-by-patient explorer](https://sepsis-hub-8f3k2a.vercel.app/sepsis-viewer/index.html)

## Cite

See [CITATION.cff](CITATION.cff). Please also cite the PhysioNet 2019 Challenge (Reyna et al., 2020) and PhysioNet (Goldberger et al., 2000).

## Licence

This repository's own text is CC BY 4.0. Each linked artefact keeps the licence shown in the Download table.
