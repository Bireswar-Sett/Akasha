# AKASHA Frontend

React 19 + Vite client for the AKASHA remote-sensing analysis platform.

## Development

~~~bash
npm ci
cp .env.example .env
npm run dev
~~~

The Vite server runs on port 5173 and proxies /api requests to the FastAPI backend at http://127.0.0.1:8000.

## Environment

Configure these values in .env:

- VITE_API_BASE_URL: FastAPI base URL. Leave empty for the local Vite proxy.
- VITE_COGNITO_USER_POOL_ID: Cognito User Pool ID.
- VITE_COGNITO_CLIENT_ID: Cognito app client ID.
- VITE_COGNITO_DOMAIN: Cognito hosted UI domain.
- VITE_COGNITO_REDIRECT_URLS: comma-separated callback/sign-out URLs.

Only public client configuration belongs in Vite variables. Never put AWS credentials, Hugging Face tokens, or model-provider secrets in the frontend.

## Build

~~~bash
npm run build
npm run preview
~~~

The production bundle is written to dist/. For deployment, see ../docs/HOSTING.md.
