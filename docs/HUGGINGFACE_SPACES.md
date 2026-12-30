# Hosting AKASHA Models on Hugging Face Spaces

This guide explains how to deploy the AKASHA model services as independent Gradio Spaces, install their dependencies, configure secrets and hardware, test their APIs, and connect them to the controller.

> **Cost note:** CPU Basic can build and serve lightweight apps, but it is not a practical inference target for these large vision-language models. ZeroGPU is available to eligible accounts with quotas and compatibility constraints. Dedicated GPU hardware is billed. Check current Spaces pricing before enabling paid hardware. A sleeping Space is not a reliable always-on production endpoint.

## 1. Model services and deployment readiness

| Service | Purpose | Source | Current state |
|---|---|---|---|
| Qwen controller | Plans tasks, selects tools, synthesizes evidence | agent/ | Gradio entry point included |
| GeoChat | Single-image remote-sensing question answering | models/geochat/ | Gradio entry point included |
| TEOChat | Temporal reasoning over optical T1/T2 image pairs | models/TeoChat/ | Gradio entry point included; intended for ZeroGPU |
| M²CD | Optical/SAR change detection | models/m2cd/ | Controller adapter exists, but standalone Gradio app is missing |

The intended call path is:

~~~mermaid
flowchart TD
    UI[React frontend] --> API[FastAPI backend]
    API --> S3[(Private S3)]
    API --> Q[Qwen controller Space]
    Q --> G[GeoChat Space]
    Q --> T[TEOChat Space]
    Q --> M[M²CD Space]
    G --> Q
    T --> Q
    M --> Q
    Q --> API
    API --> UI
~~~

The backend authenticates users, checks S3 object ownership, and creates short-lived image URLs. The controller uses its Hugging Face token to call specialist Spaces. Never put a Hugging Face token in a Vite frontend variable.

## 2. Prerequisites

You need:
- A Hugging Face account.
- Git and Git LFS.
- Python compatible with each Space's declared version.
- A Hugging Face token for private Space calls and any gated model repositories.
- Access accepted for gated upstream model repositories.
- Suitable GPU hardware or eligible ZeroGPU quota.
- Enough disk for model caches and temporary image uploads.

Install the Hub CLI and authenticate:

~~~bash
python -m pip install -U huggingface_hub
hf auth login
hf auth whoami
git lfs install
~~~

Create tokens at https://huggingface.co/settings/tokens. Use fine-grained permissions and never commit tokens to source code.

## 3. Create a Gradio Space

### Website method

1. Open https://huggingface.co/new-space.
2. Choose a unique name, for example akasha-qwen-controller, akasha-geochat, or akasha-teochat.
3. Select Gradio as the SDK.
4. Choose the Python version specified in the model directory's README front matter.
5. Choose Public or Private visibility. Public exposes source and app; Private restricts access. Protected visibility depends on the plan.
6. Create the Space.
7. Open Space Settings to configure secrets and hardware.

A Space is a Git repository. Each pushed commit automatically rebuilds and restarts the app.

### CLI method

Check hf repos create --help because CLI options can evolve. A basic example:

~~~bash
hf repos create YOUR_USERNAME/akasha-geochat \
  --type space \
  --space-sdk gradio \
  --public \
  --exist-ok
~~~

Choose GPU hardware in Space Settings after creation. Do not assume the default CPU hardware can load a large model.

## 4. Upload the app source

Each Space repository should contain only the app entry point, its model code/package, and its own dependency file. Do not copy the whole AKASHA monorepo into every Space.

Example for GeoChat:

~~~bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/akasha-geochat
cd akasha-geochat

# Copy the contents of AKASHA/models/geochat/ into this directory.
# Preserve the geochat/ package directory.
cp -r /path/to/Akasha/models/geochat/. .

git status
git add .
git commit -m "Deploy AKASHA GeoChat Gradio app"
git push
~~~

Repeat with agent/ for the Qwen controller and models/TeoChat/ for TEOChat. On Windows PowerShell, use Copy-Item instead of cp.

Alternatively, upload a directory with the Hub Python API:

~~~python
import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_folder(
    repo_id="YOUR_USERNAME/akasha-geochat",
    repo_type="space",
    folder_path="./models/geochat",
)
~~~

## 5. Space metadata and Python dependencies

The first lines of each Space README.md contain YAML metadata. Hugging Face uses this to identify the SDK, Python version, Gradio version, and app entry point.

The repository already includes Space metadata in:
- agent/README.md
- models/geochat/README.md
- models/TeoChat/README.md

Keep app.py at the Space repository root and ensure app_file points to it. Preserve the model's Python package directories.

Install the matching requirements.txt. Do not install the root project's machine-specific pip freeze file.

The Space runtime supplies Gradio and the spaces package in supported Gradio environments. The model requirements file supplies model-specific libraries. If a build log reports a missing package, add a compatible pinned dependency to that Space's requirements file.

### PyTorch and CUDA

The PyTorch wheel must match the selected CUDA runtime and GPU environment. Do not copy a local CUDA wheel from an unrelated machine. Pin a tested torch/torchvision pair for reproducible builds. TEOChat currently pins torch 2.8.0 and torchvision 0.23.0; keep that pair unless a replacement is tested.

### Model weights

Uploading Space source does not upload the upstream model weights. The inference code downloads weights from their model repositories at runtime.

- Confirm the Space owner's account can access the upstream model.
- Accept gated model terms before attempting downloads.
- Add a Hugging Face token as a Space Secret if the model download requires authentication.
- Do not commit large checkpoint files to the Space Git repository unless the license and storage design explicitly permit it.
- The default Space disk is not persistent across restarts. Use supported persistent storage or a model cache strategy if repeated downloads are too costly.

## 6. Hardware choices

### CPU Basic

Use CPU Basic for building, dependency checks, and lightweight UI testing. It is not a practical inference target for Qwen2.5-7B or these vision-language models.

### ZeroGPU

ZeroGPU allocates a shared GPU while a decorated function runs. It has quota and runtime constraints; it is not a permanently attached GPU.

- TEOChat loads its engine lazily inside the function decorated with spaces.GPU, which matches the intended ZeroGPU lifecycle.
- Qwen and GeoChat currently construct their model engines at module startup, before the decorated inference function runs. Do not assume these versions will work unchanged on ZeroGPU. Use a dedicated GPU Space or refactor and test model loading for ZeroGPU first.
- Check model VRAM, peak activation/KV-cache memory, image size, load time, and function duration against the allocation and quota.

### Dedicated GPU

For an always-available inference endpoint, choose a dedicated GPU tier with enough VRAM for weights, quantization overhead, CUDA context, image encoders, activations, and generation cache. A 7B model's 4-bit weight size alone is not a sufficient sizing estimate.

Hardware options and prices change. Review https://huggingface.co/pricing#spaces and stop or downgrade unused hardware.

## 7. Configure Space secrets and variables

Open Space → Settings → Variables and secrets.

Use **Secrets** for credentials:
- HF_TOKEN: token used by the controller to call private specialist Spaces and, if required, download gated model weights.

Use **Variables** for non-sensitive settings:
- QWEN_MODEL_ID
- GEOCHAT_SPACE
- TEOCHAT_SPACE
- M2CD_SPACE
- GEOCHAT_API_NAME
- TEOCHAT_API_NAME
- M2CD_API_NAME
- MAX_CONTROLLER_STEPS
- REQUEST_TIMEOUT_SECONDS

Secrets are injected into the Space process as environment variables. Normal variables are not secret and may be visible to people who can inspect the Space configuration. Never put tokens in normal variables.

For the Qwen controller Space, configure:

~~~text
HF_TOKEN = your Hugging Face token
GEOCHAT_SPACE = YOUR_USERNAME/akasha-geochat
TEOCHAT_SPACE = YOUR_USERNAME/akasha-teochat
M2CD_SPACE = YOUR_USERNAME/akasha-m2cd
GEOCHAT_API_NAME = /geochat
TEOCHAT_API_NAME = /teochat
M2CD_API_NAME = /m2cd
QWEN_MODEL_ID = Qwen/Qwen2.5-7B-Instruct
MAX_CONTROLLER_STEPS = 8
REQUEST_TIMEOUT_SECONDS = 180
~~~

M²CD values are placeholders until its standalone Gradio app exists. The token must have access to each private specialist Space. The backend separately needs a token to call the Qwen controller.

Changing secrets, variables, or hardware can restart a Space. Wait for the build and startup to finish before testing.

## 8. Deploy the individual models

### 8.1 Qwen controller

- Source: agent/
- Entry point: agent/app.py
- Model: Qwen/Qwen2.5-7B-Instruct
- API name: /analyze
- Python: 3.12

Steps:

1. Create a Gradio Space named akasha-qwen-controller.
2. Copy the contents of agent/ into the Space root, preserving qwen/controller/.
3. Install agent/requirements.txt and required Space runtime dependencies.
4. Add HF_TOKEN as a Space Secret and specialist IDs/API names as Variables.
5. Select a dedicated GPU for the current code.
6. Push the source and inspect build/runtime logs.
7. Test /analyze with an image and a short prompt using the Space's API panel.

The current app constructs QwenEngine during module import. QwenEngine requires CUDA and loads Qwen in 4-bit using bitsandbytes. The @spaces.GPU decorator on analyze() does not defer that startup model load, so it does not by itself make this entry point ZeroGPU-compatible.

### 8.2 GeoChat

- Source: models/geochat/
- Entry point: models/geochat/app.py
- API name: /geochat
- Python and Gradio versions: use the values in models/geochat/README.md.

Steps:

1. Create a Gradio Space named akasha-geochat.
2. Copy the entire contents of models/geochat/ into the Space root, including geochat/.
3. Install its requirements.txt and ensure torch/torchvision match the CUDA runtime.
4. Select a dedicated GPU for the current code.
5. Push the files and wait for the build.
6. Test /geochat with a PNG/JPEG and a supported TIFF/GeoTIFF.

The current app constructs GeoChatEngine at module startup, so do not assume ZeroGPU compatibility without refactoring and testing the load lifecycle.

Current Gradio inputs:
- image: required image filepath.
- prompt: required question.
- max_new_tokens: integer from 1 to 512.
- sar_vh: optional second SAR VH filepath paired with VV in the first input.

The controller adapter currently sends image, prompt, and max_new_tokens, but does not send sar_vh. Controller-driven VV/VH input therefore requires an adapter update. The standalone Space UI can still accept the second SAR file.

Review the GPL-3.0 metadata and upstream GeoChat model/code licenses before redistribution or hosting.

### 8.3 TEOChat

- Source: models/TeoChat/
- Entry point: models/TeoChat/app.py
- Model: jirvin16/TEOChat
- API name: /teochat
- Python: 3.10
- Gradio: 5.49.1

Steps:

1. Create a Gradio Space named akasha-teochat.
2. Copy the entire models/TeoChat/ directory into the Space root, including videollava/, teochat_engine.py, response_adapter.py, and service_contract.py.
3. Install its requirements.txt. Preserve the pinned torch/torchvision pair unless a replacement is tested.
4. Configure ZeroGPU if available and suitable. The current app creates the engine lazily inside its spaces.GPU-decorated inference function. If ZeroGPU is unavailable or the model exceeds its allocation, use a compatible dedicated GPU.
5. Push the files and wait for the build.
6. Test /teochat with two optical images from the same region in chronological order.

Current Gradio inputs:
- image_t1: first optical image.
- image_t2: second optical image.
- prompt: natural-language instruction.
- max_new_tokens: hidden numeric input, default 256.

The controller adapter sends the two images and prompt, so the hidden generation setting uses its default. The app returns normalized JSON evidence.

### 8.4 M²CD: standalone app still required

The repository contains a controller-side M²CD adapter, but does not currently contain models/m2cd/app.py or a populated dependency lockfile. This model cannot yet be deployed as an independent Space from this repository.

To complete it:

1. Add the licensed upstream M²CD inference code and checkpoint-loading implementation.
2. Create models/m2cd/app.py with a Gradio function accepting two file inputs named image_t1 and image_t2.
3. Define the structured output schema the controller consumes, including change masks/regions and relevant metadata.
4. Add a pinned requirements.txt compatible with the selected Python, PyTorch, CUDA, and GPU.
5. Add Space README metadata: sdk: gradio, app_file: app.py, Python version, Gradio version, and the correct upstream license.
6. Test representative optical/SAR pairs independently.
7. Confirm the API route is /m2cd and only then configure M2CD_SPACE and M2CD_API_NAME on the controller.

Do not advertise M²CD as independently hosted until this wrapper and its tests exist.

## 9. Test each Space before integration

For every Space:

1. Wait until its status is Running.
2. Run one example through the web UI.
3. Open the Space's Use via API panel and confirm the actual function name, input order, types, and output schema.
4. Test the same image formats and input types that the controller sends.
5. Inspect build/runtime logs for missing dependencies, gated-model errors, CUDA out-of-memory, and model load failures.
6. If the Space is private, test an authenticated API call using the token that will be configured on the controller.

Gradio's HTTP API details vary by Gradio version. Use the generated API documentation for the deployed Space as the source of truth. Do not copy an API URL from an unrelated Gradio version.

## 10. Connect specialist Spaces to the controller

Configure the Qwen controller Space Variables:

~~~env
GEOCHAT_SPACE=YOUR_USERNAME/akasha-geochat
TEOCHAT_SPACE=YOUR_USERNAME/akasha-teochat
M2CD_SPACE=YOUR_USERNAME/akasha-m2cd
GEOCHAT_API_NAME=/geochat
TEOCHAT_API_NAME=/teochat
M2CD_API_NAME=/m2cd
~~~

The controller's agent/qwen/controller/services.py currently sends:

| Adapter | Input keys |
|---|---|
| GeoChat | image, prompt, max_new_tokens |
| TEOChat | image_t1, image_t2, prompt |
| M²CD | image_t1, image_t2 |

Keep the Space function signatures and return schemas aligned with these adapters. If you change a Gradio signature, update the adapter and run an integration test.

## 11. Connect the controller to FastAPI

The backend calls the controller Space, not each specialist directly. Configure the backend environment:

~~~env
QWEN_SPACE=YOUR_USERNAME/akasha-qwen-controller
QWEN_API_NAME=/analyze
HF_TOKEN=your_hugging_face_token
~~~

Store HF_TOKEN in AWS Secrets Manager/Parameter Store for ECS. For local development, use an ignored backend .env file. Never expose the token with a VITE_ prefix.

Test the full path in this order:

1. Cognito sign-in.
2. Request a presigned S3 upload URL.
3. Upload an image to the authenticated user's S3 prefix.
4. Call POST /api/analyze.
5. Confirm the backend sends the temporary image reference to the controller.
6. Confirm the controller calls the selected specialist.
7. Confirm the final response reaches the frontend.

## 12. Security and operations checklist

- [ ] Model and code licenses reviewed.
- [ ] Each Space has the correct Python/Gradio metadata.
- [ ] Dependencies are pinned and the build succeeds.
- [ ] GPU hardware has enough VRAM for peak inference, not just model weights.
- [ ] Tokens and gated-repository credentials are Space Secrets.
- [ ] No secrets or signed S3 URLs appear in logs.
- [ ] Private Spaces are accessible to the controller token.
- [ ] Each Gradio API is tested using its generated API documentation.
- [ ] Controller adapters match the actual Space inputs and outputs.
- [ ] Cold-start and sleep behaviour is understood.
- [ ] Usage quotas, GPU charges, and model cache storage are monitored.
- [ ] M²CD is not enabled until its Gradio app and tests exist.

## 13. Official Hugging Face references

- Spaces overview: https://huggingface.co/docs/hub/spaces-overview
- Gradio Space configuration: https://huggingface.co/docs/hub/spaces-config-reference
- Manage Spaces with the Hub CLI/API: https://huggingface.co/docs/huggingface_hub/guides/manage-spaces
- Spaces pricing: https://huggingface.co/pricing#spaces
- ZeroGPU documentation: https://huggingface.co/docs/hub/zero-gpu
