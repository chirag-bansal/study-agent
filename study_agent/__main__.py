"""Run with: python -m study_agent"""
import os
import sys

import uvicorn

from . import llm
from .api import create_app

if __name__ == "__main__":
    app = create_app()  # also loads .env
    if not llm.key_name():
        sys.exit("Add an API key first: copy .env.example to .env and set OPENAI_API_KEY or ANTHROPIC_API_KEY.")
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
