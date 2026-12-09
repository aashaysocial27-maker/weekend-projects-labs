#!/usr/bin/env bash
# Deploy the Weekend Projects hub (and, optionally, single projects) to Cloud Run. In Cloud Shell:
#   git clone https://github.com/aashaysocial27-maker/weekend-projects-labs && bash weekend-projects-labs/deploy/cloudrun.sh
# Only some:  ONLY="wk-p03 wk-p10" bash ...     Another region:  REGION=... bash ...
# Demo data lives in the container's /tmp and resets when the instance restarts.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
REGION="${REGION:-asia-south1}"
PROJECT="$(gcloud config get-value project 2>/dev/null || true)"
if [ -z "$PROJECT" ]; then
  PROJECT="$(gcloud projects list --format='value(projectId)' --limit=1)"
  gcloud config set project "$PROJECT"
fi
echo "Project $PROJECT, region $REGION"
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

declare -A MOD=([wk-hub]=wklab.hub [wk-p01]=wklab.p01_evidence_chat [wk-p03]=wklab.p03_support_copilot
  [wk-p10]=wklab.p10_agent_recovery)
ALL="wk-hub"
BUILD="$HOME/aibl-wk-build"

for t in ${ONLY:-$ALL}; do
  echo; echo "== $t"
  d="$BUILD/$t"; rm -rf "$d"; mkdir -p "$d"
  cp -r "$REPO/wklab" "$REPO/llmlab" "$d/"
  grep -v -i -E '^(gradio|pytest)' "$REPO/requirements.txt" > "$d/requirements.txt"
  cat > "$d/app.py" <<PY
import gradio as gr
from ${MOD[$t]} import CSS, build_ui
try:
    from llmlab.guide import HEAD
except ImportError:
    HEAD = None
build_ui().launch(css=CSS, theme=gr.themes.Soft(), ssr_mode=False, head=HEAD)
PY
  cat > "$d/Dockerfile" <<'DOCKER'
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt "gradio==6.33.0"
COPY . .
ENV GRADIO_SERVER_NAME=0.0.0.0 PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False WKLAB_HOME=/tmp/wklab
CMD ["sh", "-c", "GRADIO_SERVER_PORT=${PORT:-7860} exec python app.py"]
DOCKER
  printf '__pycache__/\n*.pyc\n.gradio/\n*.db\n' > "$d/.dockerignore"
  gcloud run deploy "aibl-$t" --source "$d" --region "$REGION" --allow-unauthenticated \
    --memory 2Gi --cpu 1 --min-instances 0 --max-instances 1 --session-affinity --timeout 3600 --quiet
done

echo; echo "Playground URLs:"
for t in ${ONLY:-$ALL}; do
  echo "$t $(gcloud run services describe "aibl-$t" --region "$REGION" --format 'value(status.url)')"
done
