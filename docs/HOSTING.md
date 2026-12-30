# AKASHA Hosting Guide

This guide describes how to deploy your own copy of AKASHA. Model inference is separate from the web application so each component can be hosted, scaled, or replaced independently.

> **Cost warning:** GPU model hosting, AWS Fargate, S3 storage/requests, data transfer, and related services can incur charges. Check current provider pricing before enabling paid hardware or leaving resources running. This repository does not include free compute or a running hosted instance.

## 1. Deployment topology

~~~mermaid
flowchart TD
    B[Browser] --> A[AWS Amplify: React/Vite]
    A --> C[Amazon Cognito]
    A --> E[FastAPI: ECS/Fargate]
    E --> S[(Private S3 bucket)]
    E --> Q[Qwen Controller: Gradio Space]
    Q --> G[GeoChat Space]
    Q --> T[TEOChat Space]
    Q --> M[M²CD Space]
~~~

The frontend communicates with FastAPI. Cognito issues identity tokens; the API verifies them and uses S3 presigned URLs for user-scoped imagery. The Qwen controller calls specialist Spaces through their Gradio APIs.

## 2. Host the model services

Follow the detailed step-by-step guide in **[HUGGINGFACE_SPACES.md](HUGGINGFACE_SPACES.md)**. It covers creating Gradio Spaces, uploading each model's source, Python/CUDA dependencies, secrets, GPU/ZeroGPU selection, testing generated Gradio APIs, and wiring the services together. The following sections provide a quick configuration summary.

### 2.1 Qwen controller Space

The controller entry point is agent/app.py; the controller package is under agent/qwen/.

1. Create a new Hugging Face Space.
2. Choose the Gradio SDK and Python 3.12, matching the Space metadata in agent/README.md.
3. Copy the contents of the repository's agent/ directory into the Space repository root. Preserve the qwen/ package structure.
4. Install the dependencies from agent/requirements.txt. Ensure the Space environment also has the Gradio and Spaces runtime packages required by app.py.
5. Select GPU hardware compatible with the Qwen model and the spaces.GPU decorator. Hardware availability and pricing depend on the provider and current plan.
6. Add HF_TOKEN as a Space Secret. Do not place it in source code or a committed configuration file.
7. Commit the Space. Wait for the build to complete, then test the /analyze Gradio API.

The default model is Qwen/Qwen2.5-7B-Instruct. Override it with QWEN_MODEL_ID if you have adapted the controller to another compatible model.

### 2.2 Specialist Spaces

Create one Gradio-compatible Space per specialist:

| Service | Repository source | Default Space ID | Default API route |
|---|---|---|---|
| GeoChat | models/geochat/ | Bireswar26/GeoChat | /geochat |
| TEOChat | models/TeoChat/ | Bireswar26/TEOChat | /teochat |
| M²CD | models/m2cd/ | Bireswar26/M2CD | /m2cd |

For each model:

1. Review the upstream project instructions and license before copying code or downloading weights.
2. Create a Gradio Space with a compatible Python/CUDA runtime.
3. Add the model implementation, required inference files, and dependencies from the corresponding models/ directory.
4. Expose a Gradio API matching the input names and types expected by agent/qwen/controller/services.py.
5. Add any required model access token or private checkpoint credentials as Space Secrets.
6. Select appropriate hardware, deploy, and test the endpoint independently.

**Important:** the Gradio API contract is part of the integration. The current adapters send:
- GeoChat: image, prompt, max_new_tokens
- TEOChat: image_t1, image_t2, prompt
- M²CD: image_t1, image_t2

If your Space exposes different input names, update the corresponding adapter and test it before connecting the controller.

### 2.3 Configure the controller's specialist endpoints

Set these variables in the Qwen controller Space settings:

~~~env
HF_TOKEN=your_hugging_face_token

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

The token must be allowed to call each private Space. Public Spaces may still be called with an authenticated token; the current controller validates that HF_TOKEN is present.

Test each specialist endpoint first, then test the controller's /analyze endpoint with a sample image and a task that exercises the intended workflow.

### 2.4 Connect the backend to the controller

Set the following in the backend environment:

~~~env
QWEN_SPACE=your-account/your-qwen-controller-space
QWEN_API_NAME=/analyze
HF_TOKEN=your_hugging_face_token
SIGNED_URL_EXPIRATION_SECONDS=1800
~~~

The backend calls the controller through gradio_client. Keep the token server-side. Never expose HF_TOKEN as a VITE_ frontend variable.

## 3. Configure AWS services

You need an AWS account and permission to create Cognito, S3, ECR, ECS/Fargate, and (for a public API endpoint) the required networking/load-balancing resources.

### 3.1 Amazon Cognito

1. Create a Cognito User Pool.
2. Configure email sign-in and the attributes required by the UI.
3. Create an app client suitable for a browser-based application. Use the authorization-code OAuth flow with PKCE for the hosted UI.
4. Configure the Cognito domain.
5. Add the frontend's local and production URLs to the app client's allowed callback and sign-out URLs.
6. Record the AWS region, User Pool ID, app client ID, and domain.

Set these values in the frontend and backend environment variables. Do not reuse the repository author's Cognito IDs.

### 3.2 Amazon S3

1. Create a private S3 bucket in your chosen region.
2. Keep Block Public Access enabled.
3. Configure bucket CORS to allow the frontend origin to issue the required presigned PUT requests. Restrict allowed origins, methods, and headers to the minimum needed.
4. Give the backend task role access only to the required bucket/object actions. The current code needs object reads for metadata/download URLs and object writes for upload URLs. Scope object permissions to the intended bucket prefix.
5. If you use SSE-KMS, add the required KMS permissions to the task role.

The API writes objects under users/{cognito-sub}/imagery/. It validates that an analysis request only references objects under the authenticated user's prefix.

### 3.3 Backend environment

Start from backend/.env.example and configure:

~~~env
AWS_REGION=your-aws-region
AWS_S3_BUCKET=your-private-bucket-name

COGNITO_REGION=your-cognito-region
COGNITO_USER_POOL_ID=your-user-pool-id
COGNITO_CLIENT_ID=your-app-client-id

QWEN_SPACE=your-account/your-qwen-controller-space
QWEN_API_NAME=/analyze
HF_TOKEN=your_hugging_face_token
SIGNED_URL_EXPIRATION_SECONDS=1800

GEMINI_API_KEY=
GEMINI_MODEL=gemini-2.0-flash

ALLOWED_ORIGINS=https://your-frontend-domain.example
~~~

ALLOWED_ORIGINS is a comma-separated list of trusted browser origins. Configure it in the ECS task definition or deployment environment.

### 3.4 Build and push the backend image to ECR

Create an ECR repository once, then authenticate and push an image. Replace every placeholder with your own values:

~~~bash
AWS_REGION=your-aws-region
AWS_ACCOUNT_ID=your-aws-account-id
ECR_REPOSITORY=akasha-backend

aws ecr create-repository \
  --repository-name "$ECR_REPOSITORY" \
  --region "$AWS_REGION"

aws ecr get-login-password --region "$AWS_REGION" \
  | docker login --username AWS \
    --password-stdin "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com"

docker build -t "$ECR_REPOSITORY:latest" ./backend

docker tag "$ECR_REPOSITORY:latest" \
  "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:latest"

docker push \
  "$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:latest"
~~~

Create an ECS task definition using that image:
- Launch type: Fargate.
- Container port: 8080.
- Task CPU/memory: size according to API traffic; model inference happens in the external Spaces.
- Task role: a dedicated IAM role with least-privilege S3 permissions.
- Environment: values listed above.
- Secrets: use Secrets Manager or Parameter Store for tokens and API keys rather than plain task-definition values where possible.
- Health check: GET /api/status.

Create or update an ECS service in a suitable VPC. For public browser access, place the service behind an HTTPS Application Load Balancer or another secure API ingress. Configure security groups to expose only the required ports.

For subsequent releases, push a new image tag and update the ECS task definition/service to deploy it. Avoid relying on mutable latest tags for production rollbacks; immutable version tags are easier to audit.

## 4. Deploy the frontend with AWS Amplify

1. Connect your GitHub repository to AWS Amplify Hosting.
2. Select the branch you want to deploy.
3. Set the app root to frontend for this monorepo.
4. Use the following build settings:

~~~yaml
version: 1
applications:
  - appRoot: frontend
    frontend:
      phases:
        preBuild:
          commands:
            - npm ci
        build:
          commands:
            - npm run build
      artifacts:
        baseDirectory: dist
        files:
          - '**/*'
      cache:
        paths:
          - node_modules/**/*
~~~

5. Add the frontend environment variables:

~~~env
VITE_API_BASE_URL=https://your-api-domain.example
VITE_COGNITO_USER_POOL_ID=your-user-pool-id
VITE_COGNITO_CLIENT_ID=your-app-client-id
VITE_COGNITO_DOMAIN=your-cognito-domain
VITE_COGNITO_REDIRECT_URLS=https://your-frontend-domain.example/
~~~

6. Add the Amplify domain to the Cognito callback and sign-out allowlists.
7. Add the frontend domain to the backend's ALLOWED_ORIGINS.
8. Deploy and test sign-in, upload, analysis, and sign-out flows.

The frontend is a Vite single-page application. Configure Amplify's rewrite rules so application routes resolve to index.html.

## 5. Local development without deploying infrastructure

The UI can be built locally without paying for a hosted frontend. The real authentication, private uploads, and model analysis paths still require working Cognito, S3, and model endpoints.

~~~bash
# Terminal 1: API
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn main:app --reload --port 8000

# Terminal 2: frontend
cd frontend
npm ci
cp .env.example .env
npm run dev
~~~

Use your own AWS profile for local API calls. Do not place long-lived AWS keys in the frontend environment.

## 6. Operational checklist

- [ ] Cognito sign-in and sign-out work on the deployed frontend domain.
- [ ] Cognito callback and sign-out URLs are exact and use HTTPS in production.
- [ ] S3 Block Public Access is enabled.
- [ ] S3 CORS allows only the required frontend origins.
- [ ] ECS uses a dedicated task role with least-privilege permissions.
- [ ] Backend CORS allows only trusted frontend origins.
- [ ] Backend can call the Qwen controller Space.
- [ ] Controller can call all configured specialist Spaces.
- [ ] Each Gradio API matches the adapter's input contract.
- [ ] Health checks pass and logs do not contain tokens or signed URLs.
- [ ] Model and cloud-provider pricing has been reviewed.

## 7. Troubleshooting

| Symptom | Likely cause |
|---|---|
| Frontend cannot sign in | Cognito pool/client/domain or callback URL mismatch |
| Browser blocks API requests | Backend CORS does not include the frontend origin |
| Presigned upload fails | S3 CORS, bucket policy, task-role permissions, or content-type mismatch |
| API returns 401 | Missing/expired Cognito bearer token or incorrect User Pool configuration |
| API cannot access S3 | ECS task role or bucket policy is missing required permissions |
| Controller call fails | Wrong Space ID, API route, token permissions, or sleeping/failed Space |
| Specialist call fails | Gradio input contract mismatch or insufficient Space hardware |
| Model cold starts are slow | Space is sleeping or hardware is starting; consider always-on capacity only if the cost is justified |

## 8. Licensing and model terms

Before hosting or redistributing any model, checkpoint, dataset, or upstream code, review its current license and terms. A public GitHub repository does not automatically grant permission to redistribute third-party weights or operate a commercial service.
