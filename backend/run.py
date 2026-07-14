"""Convenience entrypoint: `python run.py` starts the API + serves the frontend."""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=False)
