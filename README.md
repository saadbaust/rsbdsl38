# RSBdSL38: Toward Deployable Bangla Sign Language Recognition

Official dataset, code, and trained models for the paper:

> **Toward Deployable Bangla Sign Language Recognition with Expert-Validated Data and a Lightweight Attention-Based Model**
> Saad Ahmed, Md Khalid Syfullah
> Department of Computer Science and Engineering, Bangladesh Army University of Science and Technology (BAUST)
> *Preprint on arXiv (2026); submitted to Image and Vision Computing (Elsevier).*

## Cite this work

If you use **RSBdSL38** (the data), please cite the dataset:

```bibtex
@misc{ahmed2026rsbdsl38data,
  author    = {Ahmed, Saad and Syfullah, Md Khalid},
  title     = {{RSBdSL38-v1}},
  year      = {2026},
  publisher = {Mendeley Data},
  version   = {V1},
  doi       = {10.17632/tgvmb2jsdb.1},
  url       = {https://doi.org/10.17632/tgvmb2jsdb.1}
}
```

If you use the **model or code**, please cite the paper (update to the journal DOI on publication):

```bibtex
@misc{ahmed2026deployablebanglasignlanguage,
  author        = {Ahmed, Saad and Syfullah, Md Khalid},
  title         = {Toward Deployable Bangla Sign Language Recognition with Expert-Validated Data and a Lightweight Attention-Based Model},
  year          = {2026},
  eprint        = {2608.06252},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2608.06252},
  url           = {https://arxiv.org/abs/2608.06252}
}
```

## Overview

This repository accompanies two contributions:

1. **RSBdSL38** — an expert-validated Bangla Sign Language (BdSL) image dataset of **10,874 images** across all **38 canonical BdSL hand signs** (covering the 51 letters of the Bangla alphabet), collected from **36 real signers and volunteers** at three special-needs schools across Bangladesh and validated in full by a sign language expert.
2. **A lightweight attention CNN** trained from scratch — **298,470 parameters** (292,262 trainable, 1.14 MB) — that reaches **96.37%** test accuracy (95.72% ± 0.54% over five seeds), quantizes to a **0.48 MB INT8** model running at **3.98 ms/image (~250 FPS)** on a commodity smartphone, and generalizes across six public BdSL benchmarks without architectural change.

## Links

| Resource | Location |
| --- | --- |
| 📄 Paper (arXiv preprint) | https://arxiv.org/abs/2608.06252 |
| 🗂️ Dataset — citable DOI (Mendeley Data) | https://doi.org/10.17632/tgvmb2jsdb.1 |
| 🗂️ Dataset — browsable mirror (Kaggle) | https://www.kaggle.com/datasets/saadbaust/rsbdsl38-final |
| 💻 Code, trained weights & outputs | https://github.com/saadbaust/rsbdsl38 (this repository) |

> **Cite the Mendeley DOI** (`10.17632/tgvmb2jsdb.1`) for the dataset — it is permanent and citable. Kaggle is a convenience mirror only. The arXiv preprint carries the DOI `10.48550/arXiv.2608.06252`; swap it for the Elsevier journal DOI once the paper is published.

## Ethics & data collection

RSBdSL38 was collected from 36 participants: deaf and hard-of-hearing pupils (aged 8–15) recruited at three special-needs schools, and adult volunteers (aged 20–28). **Informed consent was obtained from every participant or their guardian.** Class labels were validated in full by a senior Bangla Sign Language teacher who instructs deaf and hard-of-hearing students.

Signed consent forms, participation certificates, and the expert's signed validation statement contain the names and signatures of minors, guardians, and the validating expert. **These are not included in this public repository.** They are retained by the authors and are available to the journal editor on confidential request. Please do not request identifiable participant documentation through public channels.

Use of RSBdSL38 is restricted to non-commercial research (see [License](#license)). Redistribution must preserve this notice and the attribution requirement.

## Repository structure

```
root:
├── proposed-custom-model/         # Main model
├── efficiency/                    # MACs, latency, INT8 quantization, on-device benchmarks
├── grad-cam/                      # Grad-CAM
├── signer-independent/            # Signer-independent evaluation
├── sota-models/                   # Pretrained efficient baselines
├── zero-shot-cross-dataset-eval/  # Zero-shot
├── LICENSE                        # Code license (MIT)
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

Each experiment folder contains its own code (notebook/scripts) and the run outputs saved from training — `.csv`/`.json` metrics, `.keras` weight checkpoints, and `.jpg`/`.pdf` figures — so every reported number can be regenerated, or the model reloaded from its best checkpoint without retraining.

## Reproducing the results

1. Download **RSBdSL38** from the dataset link above and place it in the expected path.
2. Open the notebook inside `proposed-custom-model/` and run all cells to train from scratch, or load the provided best checkpoint to evaluate directly.
3. For ablations, baselines, efficiency profiling, and explainability, run the notebook inside the corresponding folder.

The reference run uses **seed 42**; the five-seed sweep uses seeds **42–46**.

## Headline results

| Metric | Value |
| --- | --- |
| Test accuracy (seed 42) | 96.37% |
| Test accuracy (5-seed mean) | 95.72% ± 0.54% |
| Parameters | 298,470 (1.14 MB FP32) |
| INT8 model size | 0.48 MB |
| On-device latency (Snapdragon 7+ Gen 3) | 3.98 ms (~250 FPS) |
| Compute | 132.7 M MACs |

**Cross-dataset (retrained, no architectural change):** KU-BdSL 98.33% · BdSL47 97.81% · Shongket 95.15% · BdSL-38 94.57% · BAUST Lipi 93.56% · BdSL36 92.95% · merged 4-dataset corpus 97.04%.
**Zero-shot transfer to BdSL-38 (no fine-tuning):** 76.25%.

## License

- **Code:** MIT — see [LICENSE](LICENSE).
- **Dataset:** **CC BY-NC 4.0** (non-commercial, attribution required) — the data includes images of minors collected under informed consent, so use is limited to non-commercial research with attribution.

## Contact

Saad Ahmed — Department of CSE, BAUST — saadahmed@baust.edu.bd
