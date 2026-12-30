# AKASHA

**Agentic Earth-observation intelligence for satellite imagery analysis.**

AKASHA is a modular remote-sensing platform that coordinates a language-model controller with specialist vision models. A request is planned, routed to the right model, executed as a tool call, and answered using the resulting evidence.

It is designed for satellite-image question answering, temporal Earth-observation analysis, optical–SAR workflows, and change-detection tasks.

<p align="center">
  <strong>React + Vite</strong> · <strong>FastAPI</strong> · <strong>AWS</strong> · <strong>Hugging Face Spaces</strong> · <strong>Qwen</strong>
</p>

---

## Overview

| Component | Responsibility |
|---|---|
| Web application | React/Vite interface for sign-in, imagery uploads, analysis conversations, and results |
| API | FastAPI service for authentication, upload authorization, S3 object validation, and model dispatch |
| Identity | Amazon Cognito User Pools |
| Object storage | Amazon S3 with short-lived presigned upload and download URLs |
| Controller | Qwen2.5-7B-Instruct plans and coordinates specialist tools |
| Specialists | GeoChat, TEOChat, and M²CD provide domain-specific remote-sensing inference |

### Architecture

~~~mermaid
flowchart TD
    U[User] --> FE[React + Vite]
    FE --> COG[Amazon Cognito]
    FE --> API[FastAPI on ECS Fargate]
    API --> S3[(Amazon S3)]
    API --> CTRL[Qwen Controller Space]
    CTRL --> GEO[GeoChat]
    CTRL --> TEO[TEOChat]
    CTRL --> M2[M²CD]
    GEO --> CTRL
    TEO --> CTRL
    M2 --> CTRL
    CTRL --> API
    API --> FE
    FE --> LS[Browser localStorage]
~~~

The API verifies Cognito JWTs and enforces a user-scoped S3 object namespace. The browser uploads imagery directly to S3 using a short-lived presigned URL. The backend creates temporary read URLs for inference; the controller calls specialist Gradio APIs and synthesizes their outputs.

**Session persistence:** the current frontend stores chat sessions in browser localStorage. A server-side session database is not part of the current implementation.

## Capabilities

- **Grounded image understanding:** ask questions about satellite imagery with GeoChat.
- **Temporal reasoning:** compare Earth-observation images from different dates with TEOChat.
- **Optical–SAR change detection:** route suitable paired observations through M²CD.
- **Agentic orchestration:** select specialist tools, execute calls, inspect evidence, and synthesize a response.
- **Secure imagery handling:** Cognito-authenticated API access, user-scoped S3 keys, and expiring presigned URLs.
- **Replaceable inference layer:** move a specialist to another Gradio-compatible host by changing its endpoint configuration.

## Models and research

| Model | Role | Project |
|---|---|---|
| Qwen2.5-7B-Instruct | Controller, planning, tool selection, and synthesis | [Model card](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) |
| GeoChat | Grounded remote-sensing vision-language analysis | [Paper/code](https://github.com/mbzuai-oryx/GeoChat) |
| TEOChat | Temporal Earth-observation vision-language analysis | [Paper/code](https://github.com/ermongroup/TEOChat) |
| M²CD | Multimodal optical–SAR change detection | [Paper/code](https://github.com/circleLZY/M2CD) |

The controller uses a model-and-tool orchestration pattern. AKASHA is inspired by the general architecture discussed in [ToolOrchestra](https://arxiv.org/abs/2511.21689); it does not reproduce that paper's model or training procedure.

## Repository layout

~~~text
AKASHA/
├── agent/
│   ├── app.py                    # Gradio entry point for the Qwen controller Space
│   ├── requirements.txt          # Controller/Space dependencies
│   └── qwen/controller/          # Planning, tools, execution, model, schemas
├── backend/
│   ├── api/                      # FastAPI routes and schemas
│   ├── services/                 # Cognito, S3, and Qwen adapters
│   ├── tests/
│   ├── config.py
│   ├── main.py
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── src/
│   ├── package.json
│   └── vite.config.js
├── models/
│   ├── geochat/
│   ├── TeoChat/
│   └── m2cd/
├── docs/HOSTING.md
├── scripts/
└── docker-compose.yml
~~~

## Run locally

### Prerequisites

- Python 3.11+
- Node.js 20+ and npm
- Docker and Docker Compose (optional)
- AWS credentials with access to a configured S3 bucket
- A Cognito User Pool and app client
- A Hugging Face token with access to the configured controller and specialist Spaces
- A Gemini API key only if the optional Gemini text-conversation path is enabled

### 1. Clone

~~~bash
git clone https://github.com/Bireswar-Sett/Akasha.git
cd Akasha
~~~

### 2. Configure the backend

~~~bash
cd backend
python -m venv .venv

# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install -r requirements.txt
cp .env.example .env
~~~

Edit backend/.env and provide your own AWS, Cognito, and model endpoint settings. Do not use credentials from another deployment.

For local AWS access, configure the AWS CLI/profile or environment credentials. The backend uses the standard Boto3 credential chain; production should use an ECS task role rather than static keys.

### 3. Configure the frontend

~~~bash
cd ../frontend
npm ci
cp .env.example .env
npm run dev
~~~

Set the Cognito values and API URL in frontend/.env. The Vite development server runs at http://localhost:5173 and proxies /api to http://127.0.0.1:8000.

### 4. Start the API

In another terminal:

~~~bash
cd backend
source .venv/bin/activate
uvicorn main:app --reload --host 127.0.0.1 --port 8000
~~~

API health checks:

- GET /
- GET /api/status

### Optional: Docker Compose

Create backend/.env from backend/.env.example, then run:

~~~bash
docker compose --env-file backend/.env up --build
~~~

The frontend is still started separately with npm run dev.

## API surface

| Method | Endpoint | Purpose |
|---|---|---|
| GET | / | API liveness |
| GET | /api/status | Configuration/status summary |
| GET | /api/auth/me | Current Cognito identity |
| GET | /api/auth/test | Authenticated identity check |
| POST | /api/storage/upload-url | Create a user-scoped S3 presigned PUT URL |
| POST | /api/analyze | Validate S3 inputs and invoke the Qwen controller |

The analysis endpoint accepts one to four physical image inputs. The API validates that each S3 object belongs to the authenticated user's namespace before issuing temporary read URLs to the controller.

## Hosting and deployment

**Model deployment status:** the repository includes runnable Gradio entry points for the Qwen controller, GeoChat, and TEOChat. The M²CD controller adapter is present, but a standalone M²CD Space entry point still needs to be added before that specialist can be independently deployed.

The production architecture uses:

- **Frontend:** AWS Amplify Hosting
- **Backend:** Amazon ECS on AWS Fargate
- **Container registry:** Amazon ECR
- **Identity:** Amazon Cognito
- **Image storage:** Amazon S3
- **Inference:** independently hosted Hugging Face Spaces

Deployment guides: **[Hugging Face model hosting with Gradio](docs/HUGGINGFACE_SPACES.md)** and **[full AWS application hosting](docs/HOSTING.md)**.

GPU model hosting, AWS compute, storage, requests, and data transfer may incur charges. This repository does not include free compute or a running hosted instance.

## Configuration

See backend/.env.example and frontend/.env.example for complete templates.

Important backend variables:

| Variable | Purpose |
|---|---|
| AWS_REGION | AWS region |
| AWS_S3_BUCKET | Private imagery bucket |
| COGNITO_REGION | Cognito User Pool region |
| COGNITO_USER_POOL_ID | Cognito User Pool ID |
| COGNITO_CLIENT_ID | Cognito app client ID |
| QWEN_SPACE | Hugging Face Space hosting the controller |
| QWEN_API_NAME | Gradio API route, normally /analyze |
| HF_TOKEN | Hugging Face token used by the backend |
| GEMINI_API_KEY | Optional Gemini integration |

Important frontend variables:

| Variable | Purpose |
|---|---|
| VITE_API_BASE_URL | FastAPI base URL |
| VITE_COGNITO_USER_POOL_ID | Cognito User Pool ID |
| VITE_COGNITO_CLIENT_ID | Cognito app client ID |
| VITE_COGNITO_DOMAIN | Cognito hosted UI domain |
| VITE_COGNITO_REDIRECT_URLS | Comma-separated sign-in/sign-out callback URLs |

## Development checks

~~~bash
# Frontend production build
cd frontend
npm ci
npm run build

# Backend tests
cd ../backend
python -m pip install -r requirements.txt
pytest -q

# Controller syntax check
cd ../agent
python -m compileall .
~~~

Run these checks in your environment before treating a deployment as verified.

## Security

- Never commit .env files, API tokens, AWS access keys, service-account files, or signed URLs.
- Keep S3 buckets private. The browser should only receive short-lived presigned URLs.
- Restrict S3 permissions to the bucket and user-object prefixes required by the application.
- Configure Cognito callback and sign-out URLs for the exact domains you control.
- Restrict backend CORS origins to your frontend domains.
- Use an ECS task role in production instead of long-lived AWS credentials.
- Check the upstream license and usage terms for every model, checkpoint, and dependency you deploy.

## Attribution

The root project is distributed under the Apache License 2.0. Third-party model code, weights, datasets, and assets may have separate licenses and usage conditions. Follow each upstream project's terms when redistributing or hosting its components.

See LICENSE.

---

**AKASHA — Agentic Remote-Sensing Intelligence Platform**  
Built for multimodal Earth-observation analysis, specialist-model orchestration, and evidence-grounded interpretation.
