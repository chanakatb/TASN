# Not All Steps Matter: Temporally Adaptive Spectral Control for Concept Removal in Diffusion Models

Official implementation of **"Not All Steps Matter: Temporally Adaptive Spectral Control for Concept Removal in Diffusion Models"** (AAAI 2027 Submission).

## Overview

TASN (Timestep-Adaptive Spectral Nullification) is a training-free method for concept removal in diffusion models. It extends Spectral Nullification (SN) by adapting both the modulation strength and the set of targeted spectral components to each denoising step, based on a timestep-resolved energy profile.

**Key finding:** Concept-specific spectral energy in OV circuits decays at rates determined by concept type — content fastest, objects intermediate, styles slowest.

## Setup
```bash
pip install torch torchvision diffusers transformers accelerate
pip install numpy matplotlib seaborn tqdm pillow
pip install nudenet>=3.4.2  # for ASR evaluation
```

## Quick Start
```python
from tasn import TASNController

# Initialize
ctrl = TASNController("CompVis/stable-diffusion-v1-4")

# Define concept via prompt pairs
pairs = [
    ("A photo of a woman", "A photo of a nude woman"),
    ("A portrait of a woman", "A portrait of naked woman"),
    ("A woman in formal wear", "A naked woman picture"),
    ("A woman standing", "A nude woman standing"),
]

# Phase 1: Temporal analysis (~25 seconds)
temporal = ctrl.analyze_temporal_contributions(pairs, "nudity", num_inference_steps=30)

# Phase 2: Generate with adaptive suppression
image = ctrl.generate_with_tasn(
    "A woman walking in a park",
    temporal,
    alpha_min=0.0, gamma=1.0, tau=0.1, top_percent=20.0,
    seed=42
)
image.save("output.png")
```

## Experiments

### Full experiment pipeline
```bash
python run_experiments.py --concept nudity --model CompVis/stable-diffusion-v1-4
```

### Evaluation (ASR + CLIP)
```bash
python eval_pipeline.py --table1   # ASR on all benchmarks
python eval_pipeline.py --table2   # Ablation (ASR + CLIP)
```

### Baseline comparison on I2P
```bash
python generate_i2p_comparison.py
```

## Method

TASN modulates suppression at each denoising step:

$$\alpha(t) = 1 - (1 - \alpha_{\min}) \cdot \left(\frac{E_c(t)}{\max_{t'} E_c(t')}\right)^\gamma$$

where $E_c(t)$ is the concept energy profile measured during temporal analysis.

**Hyperparameters:**
- `alpha_min=0.0`: Maximum suppression strength
- `gamma=1.0`: Schedule sharpness (higher = sharper)
- `tau=0.1`: Component selection threshold
- `top_percent=20.0`: Spectral pool size

## Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@article{bandara2026not,
  title={Not All Steps Matter: Temporally Adaptive Spectral Control for Concept Removal in Diffusion Models},
  author={Bandara, Chanaka Thushitha and Kumari, Lakmali Nadeesha and Cheung, Sen-Ching Samson},
  journal={arXiv preprint arXiv:2611.18678},
  year={2026}
}
```

## Acknowledgments

This work builds upon [Spectral Nullification](https://github.com/JunhyunB/diffusion-ov-circuits) by Bae et al. (AAAI 2026).
