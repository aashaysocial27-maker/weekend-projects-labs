"""ASGI entry point for platforms that run Python as a web function (Vercel) or under uvicorn.

    uvicorn app:app --port 7860

Gradio's live updates need each browser session to keep talking to the same running instance, and the demo data
(SQLite) lives in that instance's /tmp. On a serverless platform both can reset between requests; Cloud Run with
one instance and session affinity (deploy/cloudrun.sh) is the dependable way to host the playground.
"""
import os

os.environ.setdefault("WKLAB_HOME", "/tmp/wklab")          # the only writable place on serverless platforms

import gradio as gr  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from wklab.hub import CSS, build_ui  # noqa: E402

try:
    from llmlab.guide import HEAD
except ImportError:
    HEAD = None

app = gr.mount_gradio_app(FastAPI(), build_ui(), path="/", css=CSS, theme=gr.themes.Soft(), head=HEAD,
                          ssr_mode=False)
