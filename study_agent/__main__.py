"""Run with: python -m study_agent"""
import os
import sys

import uvicorn

from .api import create_app

if __name__ == "__main__":
    app = create_app()  # also loads .env
    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY first: copy .env.example to .env and add your key.")
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
