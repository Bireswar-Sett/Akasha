# Hosting AKASHA Models on Hugging Face ZeroGPU Spaces

This guide covers ZeroGPU deployment of the AKASHA Qwen controller, GeoChat, and TEOChat as Gradio Spaces. M²CD is intentionally excluded.

> ZeroGPU is shared, quota-based inference, not a free always-on GPU server. Requests may queue, model startup can be cold, and daily GPU quotas apply. It is suitable for demos and experimentation, not a production SLA.

## 1. ZeroGPU at a glance

ZeroGPU dynamically allocates GPU resources while a decorated Gradio function runs. Current Hugging Face documentation lists:

| Allocation | VRAM | Quota multiplier |
|---|---:|---:|
| \`large\` (default) | 48 GB | 1× |
| \`xlarge\` | 96 GB | 2× |

The current documentation lists indicative daily quotas of 5 minutes for Free accounts, 40 minutes for PRO and Team, and 60 minutes for Enterprise. It also lists up to two hosted ZeroGPU Spaces for eligible free personal accounts and up to ten for PRO personal accounts. Eligibility and limits can change; verify the live page before planning your deployment.

ZeroGPU currently requires the Gradio SDK. Python and PyTorch versions must be selected from its live compatibility list. The default \`large\` allocation should be your starting point; \`xlarge\` costs twice the quota and may queue longer.

Official documentation: https://huggingface.co/docs/hub/spaces-zerogpu

## 2. How ZeroGPU model loading works

The important rule: **load models at module scope, move them to logical \`"cuda"\` during Space startup, and decorate the Gradio event handler with \`@spaces.GPU\`. Do not lazy-load models inside the decorated function.**

ZeroGPU provides a CUDA emulation layer during startup. This allows model placement to be prepared before a physical GPU is allocated. When the decorated function is called, the real GPU is attached for that request and released afterward.

Correct general pattern:

~~~python
import gradio as gr
import spaces
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "your-org/your-model"

# Load at module scope. Use the logical CUDA device.
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
).to("cuda")
model.eval()

@spaces.GPU(duration=45)
@torch.inference_mode()
def predict(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    output = model.generate(**inputs, max_new_tokens=128)
    return tokenizer.decode(output[0], skip_special_tokens=True)

gr.Interface(
    fn=predict,
    inputs=gr.Textbox(label="Prompt"),
    outputs=gr.Textbox(label="Response"),
).launch()
~~~

This is a template, not a replacement for the custom AKASHA model loaders.

Important rules:
- Import \`spaces\` before model initialization.
- Decorate the exact function registered with Gradio, not merely an internal helper.
- Use logical \`"cuda"\`, not numeric device IDs such as \`0\`, \`torch.cuda.set_device(0)\`, or \`device_map={"": 0}\`. The documented bitsandbytes path is a special case and supports ZeroGPU-aware quantization placement.
- Avoid lazy-loading patterns such as \`get_model()\`, \`@lru_cache\` around model construction, or \`if model is None\` inside the GPU function. They move model download and loading into the user's metered request.
- \`@spaces.GPU\` defaults to a 60-second reservation. Set a realistic duration based on measured worst-case inference time.
- A request can be rejected when its declared duration exceeds the user's remaining quota, even if the actual inference would have finished sooner.
- \`torch.compile\` is not supported on ZeroGPU. PyTorch ahead-of-time compilation is a separate option on supported versions.
- \`@spaces.GPU\` is a no-op outside ZeroGPU, so it can remain in code used on ordinary local CUDA machines.

For variable-length jobs, the decorator supports a duration callable that receives the decorated function's inputs and returns a reservation in seconds.

## 3. Prerequisites

You need:
- A Hugging Face account eligible to host ZeroGPU Spaces.
- Git and Git LFS.
- Python versions supported by ZeroGPU and the model dependencies.
- Access to upstream model repositories, including acceptance of gated-model terms.
- A Hugging Face token only where private Space calls or gated model downloads require it.

Install the Hub client and authenticate:

~~~bash
python -m pip install -U huggingface_hub
hf auth login
hf auth whoami
git lfs install
~~~

Create a fine-grained token at https://huggingface.co/settings/tokens. Never commit it.

## 4. Create a ZeroGPU Gradio Space

For each model:

1. Open https://huggingface.co/new-space.
2. Choose a name: \`akasha-qwen-controller\`, \`akasha-geochat\`, or \`akasha-teochat\`.
3. Select **Gradio** as the SDK. ZeroGPU is not a generic Docker or arbitrary-SDK GPU host.
4. Select **ZeroGPU** as the hardware. If it is missing, check account eligibility and plan requirements.
5. Choose a Python version from the current ZeroGPU compatibility list that also works with the model's dependencies. The repository metadata currently declares Python 3.12 for the controller, Python 3.12 for GeoChat, and Python 3.10 for TEOChat; verify these against the live compatibility list.
6. Choose Public or Private visibility.
7. Create the Space.

A Space is a Git repository. Pushing commits triggers rebuilds. The GPU is not permanently allocated just because the Space is running.

The Hub CLI is another option. Check \`hf repos create --help\` because flags can evolve:

~~~bash
hf repos create YOUR_USERNAME/akasha-geochat \
  --type space \
  --space-sdk gradio \
  --public \
  --exist-ok
~~~

Then select ZeroGPU in Space Settings → Hardware if it was not selected during creation.

## 5. Upload the model source

Each Space repository should contain only its app, model code/package, README metadata, and requirements file. Do not copy the entire AKASHA monorepo into every Space.

### GeoChat

~~~bash
git clone https://huggingface.co/spaces/YOUR_USERNAME/akasha-geochat
cd akasha-geochat

# Copy the contents of AKASHA/models/geochat/ into this Space root.
cp -r /path/to/Akasha/models/geochat/. .

git add .
git commit -m "Deploy AKASHA GeoChat ZeroGPU Space"
git push
~~~

Preserve the \`geochat/\` package directory.

### TEOChat

Create and clone \`YOUR_USERNAME/akasha-teochat\`, then copy the contents of \`AKASHA/models/TeoChat/\` into the Space root. Preserve \`app.py\`, \`teochat_engine.py\`, \`response_adapter.py\`, \`service_contract.py\`, \`videollava/\`, and the other required model files.

### Qwen controller

Create and clone \`YOUR_USERNAME/akasha-qwen-controller\`, then copy the contents of \`AKASHA/agent/\` into the Space root. Preserve \`app.py\`, \`requirements.txt\`, and the complete \`qwen/controller/\` package.

On Windows PowerShell, use \`Copy-Item -Recurse\` instead of \`cp -r\`. Inspect \`git status\` before committing. Do not upload virtual environments, caches, model weights, or secret files.

## 6. Space metadata, dependencies, and model weights

The first lines of each Space \`README.md\` contain YAML metadata. Keep the existing metadata files as a starting point:
- Controller: \`agent/README.md\`
- GeoChat: \`models/geochat/README.md\`
- TEOChat: \`models/TeoChat/README.md\`

Ensure \`sdk: gradio\`, \`app_file: app.py\`, Python version, and Gradio version are compatible with ZeroGPU. Keep \`app.py\` at the Space repository root.

Install each directory's own \`requirements.txt\`. Do not install the root project's machine-specific pip freeze. Pin a tested PyTorch/torchvision pair from the current ZeroGPU supported list. TEOChat currently pins torch 2.8.0 and torchvision 0.23.0; verify that pair against the live compatibility page before deployment.

The Space source upload does not include upstream model weights. The code downloads them from their Hugging Face repositories:
- Confirm the Space owner's account has access to the model.
- Accept gated-model terms while signed in.
- Add \`HF_TOKEN\` as a Space Secret only if authenticated downloads are required.
- Do not commit large checkpoint files to Git.
- A Space restart may trigger another model download unless a supported persistent storage/cache strategy is used.

## 7. AKASHA-specific ZeroGPU changes

The repository has Gradio entry points, but **the current versions are not all ZeroGPU-ready without review/adaptation**. Do not deploy and assume the presence of \`@spaces.GPU\` alone is sufficient.

### 7.1 Qwen controller

Files: \`agent/app.py\`, \`agent/qwen/controller/model.py\`.

The controller constructs \`QwenEngine()\` at module import, which is the correct loading phase. It loads Qwen2.5-7B-Instruct using 4-bit bitsandbytes quantization.

Before deployment:
1. Confirm the installed bitsandbytes, Transformers, and Accelerate versions are supported by the current ZeroGPU environment.
2. The current model loader uses \`device_map={"": 0}\`. Replace numeric device placement with the logical CUDA mapping supported by the ZeroGPU-aware bitsandbytes path (current guidance documents \`device_map="cuda"\` for this case).
3. Test the actual Space build and a real inference request. The device-map change alone does not guarantee compatibility.
4. Keep \`@spaces.GPU\` on the exact \`analyze()\` function passed to \`gr.Interface\`.
5. Measure the full controller orchestration time. Its current handler does not set a duration explicitly, so the default 60-second reservation applies.

### 7.2 GeoChat

Files: \`models/geochat/app.py\` and \`models/geochat/geochat/inference/\`.

GeoChat constructs \`GeoChatEngine()\` at module import, which follows the recommended loading phase. Its inference function is decorated with \`@spaces.GPU(duration=60)\`.

Before deployment:
1. Inspect the model loader and ensure placement uses logical \`"cuda"\`, not a numeric CUDA index.
2. Check custom CUDA initialization and quantization code for ZeroGPU compatibility.
3. Pin supported PyTorch, Transformers, and bitsandbytes versions.
4. Build the actual ZeroGPU Space and test representative image requests. Check logs for device placement and memory errors.

The current app accepts an image, prompt, max_new_tokens, and optional SAR VH image. The controller adapter currently sends image, prompt, and max_new_tokens only; it does not pass the optional SAR VH input.

### 7.3 TEOChat

Files: \`models/TeoChat/app.py\`, \`models/TeoChat/teochat_engine.py\`, and \`models/TeoChat/videollava/\`.

The current TEOChat app uses an \`@lru_cache\` factory that constructs the model inside the decorated request path. **Change this before ZeroGPU deployment.** Lazy loading inside \`@spaces.GPU\` is not the recommended ZeroGPU model lifecycle.

Refactor the Space app so that:
1. \`spaces\` is imported before model initialization.
2. The tokenizer, model, and processor are initialized at module scope.
3. The loader places the model on logical \`"cuda"\` during startup using a ZeroGPU-compatible loading path.
4. The function registered with Gradio is decorated with \`@spaces.GPU(duration=...)\`.
5. The decorated function performs inference using the already-loaded model and does not download or reconstruct it per request.

Inspect the internals of the existing \`load_model()\` implementation. If it uses integer device IDs or unsupported CUDA initialization, adapt that loader rather than simply moving the \`get_engine()\` call to the top of the file. Preserve the upstream processor and inference behaviour.

The current TEOChat handler declares a 120-second duration. Measure actual inference and quota behaviour, then set a realistic reservation. The requested duration consumes quota, not merely the actual time used.

## 8. Configure secrets and variables

Open each Space → **Settings → Variables and secrets**.

Use **Secrets** for credentials:
- \`HF_TOKEN\`: only when the app needs authenticated model downloads or calls private Spaces.

Use **Variables** for non-sensitive settings:
- \`QWEN_MODEL_ID\`
- \`GEOCHAT_SPACE\`
- \`TEOCHAT_SPACE\`
- \`GEOCHAT_API_NAME\`
- \`TEOCHAT_API_NAME\`
- \`MAX_CONTROLLER_STEPS\`
- \`REQUEST_TIMEOUT_SECONDS\`

For the Qwen controller Space:

~~~text
HF_TOKEN = your Hugging Face token
GEOCHAT_SPACE = YOUR_USERNAME/akasha-geochat
TEOCHAT_SPACE = YOUR_USERNAME/akasha-teochat
GEOCHAT_API_NAME = /geochat
TEOCHAT_API_NAME = /teochat
QWEN_MODEL_ID = Qwen/Qwen2.5-7B-Instruct
MAX_CONTROLLER_STEPS = 8
REQUEST_TIMEOUT_SECONDS = 180
~~~

The token must be able to access each private specialist Space and any gated model repository the app downloads from. If all models and Spaces are public, do not add an unnecessary token.

The FastAPI backend separately needs a server-side token to call a private controller Space. Store it in AWS Secrets Manager/Parameter Store in production or an ignored local \`.env\` file during development. Never expose it through a \`VITE_\` variable.

## 9. Set GPU durations

The \`@spaces.GPU\` decorator reserves GPU time. Its default is 60 seconds.

Measure representative and worst-case requests. Log elapsed time without logging secrets, signed URLs, or user image contents. Set the duration close to the measured upper bound.

~~~python
@spaces.GPU(duration=90)
def analyze(image, prompt):
    # Model is already loaded at module scope.
    return model_inference(image, prompt)
~~~

Do not set 180 seconds merely as a safety blanket. A request may fail if the user's remaining quota is less than the declared reservation, even when the real inference would finish sooner. For variable-duration workloads, ZeroGPU supports a duration callable that receives the function inputs and returns the reservation.

## 10. Test each Space

For each Space:

1. Wait for the build and app startup to finish.
2. Run a representative sample through the Space UI.
3. Confirm the request obtains a ZeroGPU allocation.
4. Inspect runtime logs for missing dependencies, gated-model errors, CUDA placement failures, out-of-memory errors, and duration failures.
5. Open **Use via API** and inspect the generated API documentation.
6. Test the API with the exact input names, types, and file formats the controller sends.
7. Test again after a restart to observe model download and startup behaviour.

Use each deployed Space's generated API documentation as the source of truth. Gradio API routes and payload formats vary by version.

## 11. Connect the Spaces

Configure these variables in the Qwen controller Space:

~~~env
GEOCHAT_SPACE=YOUR_USERNAME/akasha-geochat
TEOCHAT_SPACE=YOUR_USERNAME/akasha-teochat
GEOCHAT_API_NAME=/geochat
TEOCHAT_API_NAME=/teochat
~~~

The current controller adapters expect:

| Specialist | Input keys |
|---|---|
| GeoChat | \`image\`, \`prompt\`, \`max_new_tokens\` |
| TEOChat | \`image_t1\`, \`image_t2\`, \`prompt\` |

Keep the Gradio function signatures and output schemas aligned with the adapters. If a signature changes, update the adapter and run an integration test.

The backend calls the Qwen controller Space. Configure its environment:

~~~env
QWEN_SPACE=YOUR_USERNAME/akasha-qwen-controller
QWEN_API_NAME=/analyze
HF_TOKEN=your_hugging_face_token
~~~

Keep the token server-side. The backend should send short-lived image URLs, not long-lived public object URLs.

Test the full path: Cognito sign-in → presigned S3 upload → \`POST /api/analyze\` → Qwen controller → GeoChat/TEOChat → response to frontend.

## 12. Troubleshooting

| Symptom | Likely cause |
|---|---|
| ZeroGPU option missing | Account/plan eligibility or wrong Space SDK |
| Startup fails during model load | Unsupported CUDA initialization, device index, dependency, or model loader |
| GPU function not detected | The Gradio event is bound to a function without \`@spaces.GPU\` |
| Quota exceeded before inference | Declared duration exceeds remaining quota |
| Slow first request | Model is being loaded lazily inside the decorated function |
| CUDA out of memory | Model, image resolution, generation cache, or batch exceeds allocation |
| Gated model download fails | Space owner/token lacks access or terms were not accepted |
| Controller cannot call specialist | Wrong Space ID, private Space token, API route, or input contract |
| Request times out | GPU queue, cold start, too-small duration, or controller timeout |

## 13. Deployment checklist

- [ ] Gradio SDK and ZeroGPU hardware selected.
- [ ] Python, PyTorch, torchvision, Transformers, and CUDA dependencies are compatible.
- [ ] Model is loaded at module scope and placed on logical \`"cuda"\`.
- [ ] No lazy model construction occurs inside the decorated request.
- [ ] The Gradio event handler itself has \`@spaces.GPU\`.
- [ ] GPU duration is measured and set realistically.
- [ ] Credentials are stored as Space Secrets, not in source.
- [ ] Upstream model access and licenses have been checked.
- [ ] Each Space passes UI and API tests.
- [ ] Controller adapters match the deployed Gradio API contracts.
- [ ] Quota, queueing, and cold-start behaviour are understood.

## 14. Official references

- [ZeroGPU documentation](https://huggingface.co/docs/hub/spaces-zerogpu)
- [Spaces overview](https://huggingface.co/docs/hub/spaces-overview)
- [Spaces configuration reference](https://huggingface.co/docs/hub/spaces-config-reference)
- [Manage Spaces with the Hub CLI/API](https://huggingface.co/docs/huggingface_hub/guides/manage-spaces)
- [Hugging Face pricing](https://huggingface.co/pricing)
