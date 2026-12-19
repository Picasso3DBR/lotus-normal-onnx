# Lotus Normal – ONNX (fp16)

Single-graph ONNX export of **Lotus-D Normal v1.1** ([jingheya/lotus-normal-d-v1-1](https://huggingface.co/jingheya/lotus-normal-d-v1-1)), a monocular surface normal estimator.

The graph contains the whole one-step pipeline (VAE encoder → UNet → VAE decoder) with the empty-prompt text embedding, the task embedding and timestep 999 baked in as constants. No scheduler, noise or text encoder is needed at runtime.

## File

Download from the [Releases](../../releases) page:

| File | Precision | Size |
|---|---|---|
| `lotus_normal_d_v1_1_fp16.onnx` | fp16 weights, fp32 input/output | 1.9 GB |

The file is built by the workflow in `.github/workflows/build.yml` (script in `tools/export.py`); the SHA-256 is in the release notes.

## Usage

- **Input** `image`: float32 `[1, 3, H, W]`, RGB in **0..1**. `H` and `W` must be multiples of 64 (512–1024 on the long side works well).
- **Output** `normal`: float32 `[1, 3, H, W]` in **-1..1**, camera space with **x to the left, y up, z toward the camera** (flip x for the usual x-right convention).
- Opset 17, batch 1, dynamic H/W. Tested with ONNX Runtime 1.29 (CPU); runs on DirectML and CUDA providers.

```python
import numpy as np, onnxruntime as ort
from PIL import Image
s = ort.InferenceSession("lotus_normal_d_v1_1_fp16.onnx")
im = Image.open("photo.jpg").convert("RGB").resize((1024, 576))
x = (np.asarray(im, np.float32) / 255).transpose(2, 0, 1)[None]
n = s.run(None, {"image": x})[0][0].transpose(1, 2, 0)   # H×W×3, -1..1
```

Mean angular difference to the original PyTorch fp32 pipeline: 0.06°.

## License and credits

The model weights are by the Lotus authors (EnVision-Research) and are released under the **Apache License 2.0**; this conversion keeps the same license (see `LICENSE`). Changes made: export to ONNX, fp16 weights, constants baked into the graph. Lotus is fine-tuned from Stable Diffusion 2 (Stability AI).

> He, Jing et al. *Lotus: Diffusion-based Visual Foundation Model for High-quality Dense Prediction.* arXiv:2409.18124, 2024. Code: https://github.com/EnVision-Research/Lotus
