---
title: TEOChat
emoji: 🛰️
colorFrom: blue
colorTo: indigo
sdk: gradio
python_version: "3.10"
sdk_version: "5.49.1"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Temporal Earth Observation vision-language assistant.
---

# TEOChat

A Hugging Face Gradio deployment of [TEOChat](https://huggingface.co/jirvin16/TEOChat), a vision-language assistant for temporal Earth-observation imagery.

## Deployment

This Space is designed for Hugging Face ZeroGPU:

- PyTorch 2.8.0
- Transformers 4.37.2
- FP16 model loading
- `@spaces.GPU` for inference
- no `bitsandbytes`
- no training/evaluation datasets bundled into the Space
- model weights downloaded from Hugging Face at runtime

The Space exposes an optical temporal specialist interface for temporal pairs (T1 and T2). Gradio and `spaces` are supplied by the Hugging Face Space runtime.

## Backend API

The `teochat` Gradio API accepts:

- `image_t1`: Filepath to the optical satellite image at time T1
- `image_t2`: Filepath to the optical satellite image at time T2
- `prompt`: Natural-language instruction / question for the specialist
- `max_new_tokens`: Maximum tokens to generate (default 256)

Output returns a normalized JSON payload containing the answer and parsed bounding boxes:

```json
{
  "status": "completed",
  "tool": "TEOChat",
  "answer": "...",
  "bounding_boxes": [],
  "input_regions": [],
  "evidence": {
    "observations": ["..."],
    "interpretations": [],
    "spatial_outputs": [],
    "confidence": null,
    "uncertainty": null
  }
}
```

## Model and attribution

Model: `jirvin16/TEOChat`

This deployment is an adaptation of the official TEOChat/Video-LLaVA code for a Gradio ZeroGPU Space. Please refer to the original project and model card for licensing, attribution, and usage restrictions.

## Original project

TEOChat: A Large Vision-Language Assistant for Temporal Earth Observation Data (ICLR 2025).

- Repository: https://github.com/ermongroup/TEOChat
- Model: https://huggingface.co/jirvin16/TEOChat
- Paper: https://arxiv.org/abs/2410.06234

