---
title: AKASHA Qwen Controller
sdk: gradio
app_file: app.py
python_version: "3.12"
---

# AKASHA Qwen Controller

The Qwen2.5-7B orchestration service for AKASHA. It accepts a user request, up to four physical image inputs, and an optional authoritative input manifest. In production, the backend supplies short-lived HTTPS S3 references after authenticating the user and checking object ownership.

## Interface

The Gradio interface accepts a user request, up to four signed image URL fields or direct files, and input manifest JSON. SAR pairing and temporal relationships must be declared in the manifest; filenames are never treated as scientific metadata.

## Architecture

- schemas.py defines Pydantic contracts.
- planner.py normalizes intent, checks compatibility, and creates the minimum sufficient tool plan.
- registry.py describes specialist capabilities.
- executor.py validates and dispatches calls while keeping artifacts request-local.
- services.py owns authenticated Gradio/HTTP clients for specialist Spaces.
- controller.py integrates specialist evidence and asks Qwen for the final answer.

## Supported workflows

- Single optical or multispectral image: GeoChat.
- Single SAR image: pseudo-RGB preprocessing, then GeoChat.
- Optical plus SAR: GeoChat analysis per modality, followed by Qwen synthesis.
- Bi-temporal imagery: M²CD change evidence, with semantic GeoChat inspection when required.
- Dual SAR: M²CD change evidence followed by request-local region preprocessing and GeoChat when needed.
- Up to four physical files can represent two logical SAR observations when the manifest declares each VV/VH pair.

Pseudo-RGB visualization uses R = VV, G = VH, and B = (VV + VH) / 2. This is a visualization transform, not a replacement for quantitative SAR values.

## Security

HF_TOKEN is read from Space Secrets and used for private specialist calls. In production, signed S3 URLs are short-lived capabilities: keep them out of logs and public responses. The API, not the controller, is responsible for Cognito authentication, S3 authorization, and ownership checks.

## Configuration

~~~env
HF_TOKEN=hf_...
GEOCHAT_SPACE=your-account/your-geochat-space
TEOCHAT_SPACE=your-account/your-teochat-space
M2CD_SPACE=your-account/your-m2cd-space
GEOCHAT_API_NAME=/geochat
TEOCHAT_API_NAME=/teochat
M2CD_API_NAME=/m2cd
QWEN_MODEL_ID=Qwen/Qwen2.5-7B-Instruct
MAX_CONTROLLER_STEPS=8
REQUEST_TIMEOUT_SECONDS=180
~~~

## Local checks

~~~bash
pip install -r requirements.txt
python -m compileall .
python -m pytest -q
python app.py
~~~

The Space metadata selects Gradio and Python 3.12. Install the Gradio and Spaces runtime dependencies required by app.py, plus the model/runtime dependencies in requirements.txt. Select compatible GPU hardware for Qwen generation. Hardware availability and pricing depend on your hosting provider and plan.


## Deploy this controller as a Hugging Face Space

The Space repository root must contain this directory's contents, not the parent AKASHA repository:

~~~text
Space root/
├── README.md
├── app.py
├── requirements.txt
└── qwen/
    └── controller/
~~~

Create a Gradio Space using Python 3.12, copy this folder's contents into its root, and push the files. Add HF_TOKEN as a Space Secret. Add the specialist Space IDs and API names as Variables. The token must be able to access private specialist Spaces and any gated model repository the controller loads.

**Hardware:** the current app.py constructs QwenEngine during module import. The engine requires CUDA and loads Qwen2.5-7B-Instruct in 4-bit. Use a dedicated GPU Space for the current code. The @spaces.GPU decorator on analyze() does not defer the startup model load and does not by itself make this entry point ZeroGPU-compatible.

Test the /analyze endpoint using the Space's generated API documentation. For the complete setup, see [../docs/HUGGINGFACE_SPACES.md](../docs/HUGGINGFACE_SPACES.md).
