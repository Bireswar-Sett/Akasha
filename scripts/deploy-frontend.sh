#!/usr/bin/env bash
# Build the AKASHA frontend for deployment.
# Amplify Hosting can deploy automatically from your connected Git branch.

set -euo pipefail

FRONTEND_DIR="$(cd "$(dirname "$0")/../frontend" && pwd)"

echo "Building AKASHA frontend in: \${FRONTEND_DIR}"
cd "\${FRONTEND_DIR}"

npm ci
npm run build

echo
echo "Build complete: \${FRONTEND_DIR}/dist"
echo "Deploy the dist/ artifact with AWS Amplify Hosting."
