# MusicGen for Hindustani Classical Music — Raga Desh

**Parameter-efficient fine-tuning with LoRA and DoRA | CS787 Course Project, Group 29**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-PEFT-FFD21E) ![Google Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)

An end-to-end research project that adapts Meta's **MusicGen-small (593M parameters)** to instrumental Hindustani classical music in Raga Desh. We compare **Low-Rank Adaptation (LoRA)** and **Weight-Decomposed Low-Rank Adaptation (DoRA)** under matched training conditions, investigate how much domain-specific audio is needed, and quantify the trade-off between specialization and general text-to-music capability.

The workflow runs on Google Colab T4 GPUs, training only about 1% of the model parameters.

## Highlights

| 19.4% lower FAD | ~1% trainable parameters | 800 generated clips | 8 adapter experiments |
| :---: | :---: | :---: | :---: |
| 36.13 → 29.12 | Frozen pretrained backbone | Raga and general prompts | 2 methods × 4 data sizes |

- Full-data LoRA reduced KL divergence from **0.142 to 0.097** and increased the Indian-music tag score from **0.708 to 0.851**.
- LoRA and DoRA showed comparable quality in the tested configurations, but DoRA required **1.87×** the training time.
- General-prompt CLAP scores declined by approximately **8–14%** after adaptation.
- None of the 320 fine-tuned raga generations exceeded the experiment's nearest-neighbor memorization threshold.

The FAD improvement is a point-estimate reduction, not a statistically conclusive result by itself: the baseline and full-data adapter confidence intervals overlap.

## 1. Motivation and research questions

General-purpose text-to-music systems may reproduce the broad instrumentation of Hindustani music without capturing the characteristic sound of a particular raga. Full-model fine-tuning is also computationally demanding. This project studies whether a small trainable adapter can specialize a pretrained music generator with limited recordings and hardware.

The investigation focuses on four questions:

1. Can PEFT bring generated music closer to held-out Raga Desh recordings?
2. How does adaptation quality change with the amount of training audio?
3. Does specialization degrade the model's ability to follow unrelated music prompts?
4. Does DoRA provide a quality advantage over LoRA that justifies its additional compute cost?

## 2. Dataset

Seven instrumental Raga Desh performances (approximately 4.2 hours of source audio) cover sitar, sarangi, sarod, flute, harmonium, tabla and tanpura in different combinations.

### Preprocessing

- Decode recordings, convert to mono and resample to 32 kHz.
- Segment into non-overlapping 10-second clips.
- Remove mostly silent segments and clips with insufficient music content or excessive vocal/noise scores using RMS and PANNs CNN14 filtering.
- Associate every clip with a caption containing its raga and instrumentation.
- Cache discrete EnCodec representations for efficient training.

Of 1,524 initial clips, 1,418 passed filtering. Whole recordings, rather than neighboring clips, were assigned to separate dataset splits to reduce leakage.

| Split | Recordings | Clips | Filtered audio |
| --- | --- | ---: | ---: |
| Train | 5 | 923 | 153.8 min |
| Validation | 1 | 178 | 29.7 min |
| Test | 1 | 317 | 52.8 min |
| **Total** | **7** | **1,418** | **236.3 min** |

For the data-efficiency experiment, nested subsets were sampled with consistent recording proportions.

| Training fraction | Clips | Audio | Approx. passes at 300 steps |
| ---: | ---: | ---: | ---: |
| 100% | 923 | 153.8 min | 5.2 |
| 50% | 461 | 76.8 min | 10.4 |
| 25% | 232 | 38.7 min | 20.7 |
| 10% | 92 | 15.3 min | 52 |

## 3. Model and training methodology

MusicGen-small combines a T5 text encoder, an autoregressive Transformer decoder and an EnCodec audio codec. The decoder has 24 layers with a hidden dimension of 1,024 and 16 attention heads.

```mermaid
flowchart TD
    A[Raw Raga Desh recordings] --> B[32 kHz mono clips and quality filtering]
    B --> C[Manifest and recording-level splits]
    C --> D[Cached EnCodec tokens]
    C --> E[Cached T5 caption embeddings]
    D --> F[MusicGen-small decoder]
    E --> F
    F --> G[LoRA and DoRA adapter training]
    G --> H[Generate raga and general-prompt audio]
    I[Original MusicGen and second-seed baseline] --> H
    H --> J[PANNs and CLAP evaluation]
    J --> K[Data efficiency, forgetting and memorization analysis]
```

LoRA learns a low-rank update to frozen weight matrices. DoRA additionally learns weight magnitudes separately from the low-rank direction updates. Both methods adapt the query, key, value and output projections of self-attention and cross-attention across all 24 decoder layers (192 projections). The remaining pretrained weights are frozen.

### Training configuration

| Parameter | Value |
| --- | --- |
| Base model | `facebook/musicgen-small` |
| Adapter rank / alpha | 16 / 32 |
| Adapter dropout | 0.05 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| LR schedule | 5% warm-up, cosine decay |
| Effective batch size | 16 (2 × 8 accumulation steps) |
| Optimizer updates per run | 300 |
| Precision | FP16 mixed precision |
| Caption dropout | 10% |
| Validation / checkpoint interval | 50 steps |
| Seed | 42 |
| Hardware | NVIDIA T4 (16 GB) |

Implementation details include delayed-codebook training labels compatible with MusicGen, cached text embeddings, gradient checkpointing, gradient clipping and resumable training state. Pre-training checks validate token alignment, trainable parameter counts and gradient flow.

## 4. Experimental design and evaluation

Eight trained adapters and two baseline generation configurations (original MusicGen with two seed sets) produced 80 clips each: 40 samples of a held-out raga caption and 40 samples from distinct non-Indian prompts. Generation settings were held constant, with matched seeds across adapter comparisons.

Example raga prompt:

> Hindustani classical instrumental music in Raga Desh, featuring sitar and tabla with a tanpura drone.

Generated samples are 10-second, 32 kHz mono WAV files. Sampling uses top-k 250, temperature 1.0 and classifier-free guidance scale 3.0.

| Metric | Measures | Preferred direction on raga prompts |
| --- | --- | --- |
| FAD (PANNs CNN14) | Distance from real test audio in embedding space | Lower ↓ |
| CLAP similarity | Agreement between text and audio embeddings | Higher ↑ |
| KL divergence | Difference in aggregate audio-tag distributions | Lower ↓ |
| Indian-music tag score | Presence of Indian musical characteristics | Higher ↑ |

For general prompts, CLAP measures prompt adherence, drift FAD and drift KL measure changes relative to the base model, and the Indian-tag score measures unwanted style leakage. A second-seed baseline estimates natural sampling variation. Results include 95% confidence intervals from 200 bootstrap resamples.

## 5. Results

### Raga generation quality

The following values are the point estimates reported in Table 13 of the project report. Bold values mark the lowest FAD and KL and highest Indian-tag score among the adapters.

| Model | FAD ↓ | CLAP ↑ | KL ↓ | Indian-tag ↑ |
| --- | ---: | ---: | ---: | ---: |
| MusicGen (base) | 36.13 | 0.650 | 0.142 | 0.708 |
| MusicGen (second seed) | 39.66 | 0.655 | 0.153 | 0.663 |
| LoRA 100% | **29.12** | 0.677 | **0.097** | **0.851** |
| DoRA 100% | 30.65 | 0.679 | 0.108 | 0.848 |
| LoRA 50% | 37.29 | 0.679 | 0.151 | 0.818 |
| DoRA 50% | 35.62 | 0.679 | 0.147 | 0.824 |
| LoRA 25% | 35.42 | 0.676 | 0.154 | 0.818 |
| DoRA 25% | 36.41 | 0.687 | 0.163 | 0.812 |
| LoRA 10% | 45.38 | 0.675 | 0.242 | 0.734 |
| DoRA 10% | 42.22 | 0.687 | 0.218 | 0.745 |

![Raga data-efficiency results](figures/outputs_v2/fig1_data_efficiency_raga.png)

Text alignment improves even in small subsets, while improved audio-distribution similarity is observed with the full training set. The 10% runs show overfitting under the fixed update budget, with deteriorating validation loss and poorer FAD/KL results despite competitive CLAP scores.

### Forgetting and specialization trade-off

| General-prompt metric | Original model / noise floor | Fine-tuned adapters |
| --- | ---: | ---: |
| CLAP ↑ | 0.556 | 0.478–0.510 |
| Drift FAD ↓ | 17.79 (second-seed baseline) | 27.00–31.54 |
| Drift KL ↓ | 0.078 (second-seed baseline) | 0.107–0.140 |
| Indian-tag leakage ↓ | 0.0015 | 0.011–0.040 |

![Forgetting results](figures/outputs_v2/fig2_forgetting_general.png)

The fine-tuned models lose some general-prompt alignment, and the observed forgetting does not increase consistently with dataset fraction. Within this experiment, the full-data runs provide the strongest raga-quality gains without a corresponding increase in forgetting.

![Quality and forgetting trade-off](figures/outputs_v2/fig3_tradeoff.png)

### Computational efficiency: LoRA vs DoRA

| Metric | LoRA | DoRA |
| --- | ---: | ---: |
| Trainable parameters | 6,291,456 (1.06%) | 6,488,064 (1.09%) |
| Average training time | 16.2 min | 30.4 min |
| Peak GPU memory | 2.70 GB | 2.72 GB |
| Adapter size | 25.2 MB | 26.0 MB |

All 24 reported pairwise metric comparisons have overlapping confidence intervals. For the tested setting, the project selects **LoRA on the full training set** as the preferred quality–cost compromise. The eight training runs required approximately 3.1 GPU-hours in total.

![Training and validation loss](figures/outputs_v2/fig4_loss_curves.png)

### Memorization

A nearest-neighbor check compares CLAP audio embeddings of generated clips against training examples, using the maximum similarity of real held-out clips as the flag threshold. No fine-tuned raga sample (0/320) crossed its run-specific threshold. This is evidence against detected copying under this test, not proof that memorization is impossible.

## 6. Repository structure

The main paths used by the reported v2 workflow are shown below. Older experimental files or additional notebooks may also be present.

```text
musicgen-raga/
├── Notebooks/                  # End-to-end Colab workflow
│   ├── 01_data_prep.ipynb
│   ├── 02_encode_tokens.ipynb
│   ├── 03_train_v2_account_*.ipynb
│   ├── 04_generate_v2_account_*.ipynb
│   ├── 05_evaluate_v2.ipynb
│   └── 06_analysis_v2.ipynb
├── raw_audio/                  # Source recordings (if available)
├── data/                       # Manifest, processed clips and cached tokens
├── runs/
│   └── clips_10s_v2/           # Adapter weights, configs and training logs
├── outputs_v2/                 # Generated WAVs, prompts and sampling settings
├── eval/
│   └── outputs_v2/             # Metrics, confidence intervals, memorization results
├── figures/
│   └── outputs_v2/             # Result plots and summary tables
└── README.md
```

Useful artifacts:

- [Generated audio and prompt sets](outputs_v2/)
- [Evaluation metrics](eval/outputs_v2/results.csv)
- [Memorization results](eval/outputs_v2/memorization.csv)
- [Plots and efficiency tables](figures/outputs_v2/)
- [Final full-data LoRA adapter](runs/clips_10s_v2/lora_frac100/adapter_final/)

## 7. Reproducing the experiments

### Clone the repository

```bash
git clone https://github.com/ojasbajpai/musicgen-raga.git
cd musicgen-raga
```

If the repository is private, authenticate using an account with access.

### Environment

The original experiments use Google Colab with an NVIDIA T4 GPU and Python, PyTorch, Hugging Face Transformers, PEFT, PANNs and CLAP. Use the dependency installation cells in each notebook rather than a single global installation: the report records different Transformers versions for training/generation (5.22.2) and CLAP evaluation (4.57.1). It also records PEFT 0.21.2 and panns-inference 0.1.1. Exact run versions are saved in `summary.json`.

### Run the notebooks in order

Upload or copy the project to Google Drive if using the original Colab workflow. Mount Drive, update the project-root configuration in each notebook to your own folder, and select a GPU runtime for GPU-dependent stages. Review configuration and account-specific notebook variants before running.

| Stage | Notebook | Output |
| --- | --- | --- |
| 1. Data preparation | `01_data_prep.ipynb` | Filtered clips and split manifest |
| 2. Tokenization | `02_encode_tokens.ipynb` | Cached EnCodec tokens |
| 3. Training | `03_train_v2_account_*.ipynb` | Eight LoRA/DoRA adapters and logs |
| 4. Generation | `04_generate_v2_account_*.ipynb` | Audio from adapters and baseline |
| 5. Evaluation | `05_evaluate_v2.ipynb` | FAD, CLAP, KL, tags and memorization checks |
| 6. Analysis | `06_analysis_v2.ipynb` | Figures and efficiency tables |

The account variants divide the runs among the original contributors; together they cover the eight configurations. Use a fresh runtime for evaluation because of its separate dependency requirements. Analysis can run on CPU. To regenerate plots from existing complete results and training logs, start at stage 6 instead of retraining.

For reproduction of the reported audio results, use the **`adapter_final/`** weights after 300 updates. The `adapter_best/` weights correspond to minimum token-level validation loss, which was not a reliable indicator of audio-level improvement in this experiment.

The original workflow supports checkpoint-based resumption when complete training state is available. If intermediate checkpoints were excluded from Git, restoring them from an authorized backup is required to resume those runs.

## 8. Limitations and future work

- Only one raga and seven source performances were investigated; validation and test each use one held-out recording.
- Each configuration has one training run. Bootstrap intervals quantify sampling variability, not variability across training seeds.
- FAD is estimated from small generated sets, and the full-data versus baseline FAD intervals overlap. Absolute FAD should not be compared directly with results using different evaluation protocols.
- The evaluation measures broad audio and text characteristics, not the exact musical grammar of Raga Desh. No expert listening study or explicit pitch/phrase adherence metric was conducted.
- Equal update budgets imply very different numbers of training-data repetitions; the data-efficiency findings are conditional on that budget.
- General-prompt drift uses the original MusicGen as a reference rather than real non-Indian recordings.

Future directions include tonic-normalized pitch and characteristic-phrase analysis, more ragas and performers, multiple training seeds, larger evaluation sets, audio-metric-based checkpoint selection and methods to reduce forgetting.

## 9. Authors

**Group 29 — CS787 Course Project**

Ojas Bajpai · Subhajit Khan · Manthan Gupta · Pratik Chourasia · Bani Sinha

## 10. References and usage

- MusicGen: [Simple and Controllable Music Generation](https://arxiv.org/abs/2306.05284)
- LoRA: [Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- DoRA: [Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353)
- [MusicGen-small model card](https://huggingface.co/facebook/musicgen-small)
- Project report: *Parameter-Efficient Fine-Tuning of MusicGen for Hindustani Classical Music*, Group 29, CS787 (Tables 3–17 and accompanying figures).

This is an academic research project. The original model, dependencies, source recordings and generated artifacts may be subject to separate licensing and usage terms. No blanket redistribution license is asserted here; verify permissions before sharing audio, weights or derived data publicly.
