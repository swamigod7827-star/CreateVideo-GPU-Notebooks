"""Create Video OS — OmniVoice Server for Hugging Face ZeroGPU Spaces (app.py).

Deploy inside a new Hugging Face Space (SDK: Gradio or Docker, Hardware: ZeroGPU):
  requirements.txt: fastapi, uvicorn, soundfile, torch, pydantic, spaces, git+https://github.com/k2-fsa/OmniVoice.git
  app.py: (this file)

Paste your running Space URL (https://<user>-<space>.hf.space) into:
  Audio Studio -> Voice Vault -> Save GPU URL
"""

from __future__ import annotations

import base64
import tempfile
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

try:
    import spaces  # type: ignore
    gpu_decorator = spaces.GPU
except Exception:
    def gpu_decorator(fn):  # type: ignore
        return fn

app = FastAPI(title="OmniVoice HF ZeroGPU Bridge")
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        from omnivoice import OmniVoice  # type: ignore
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device=device)
    return _MODEL


class SynthBody(BaseModel):
    text: str
    language: str = "auto"
    ref_wav_b64: str = ""
    ref_transcript: str = ""
    style: str = ""


@app.get("/health")
def health():
    return {"ok": True, "platform": "hf-zerogpu", "cuda": torch.cuda.is_available()}


@gpu_decorator
def _run_clone(text: str, ref_path: str | None, ref_text: str | None) -> str:
    model = get_model()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as out_f:
        out_path = out_f.name
    model.generate(text=text, ref_audio=ref_path, ref_text=ref_text, output_path=out_path)
    return out_path


@app.post("/synthesize")
def synthesize(body: SynthBody):
    try:
        ref_path = None
        if body.ref_wav_b64:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as rf:
                rf.write(base64.b64decode(body.ref_wav_b64))
                ref_path = rf.name
        out_path = _run_clone(body.text, ref_path, body.ref_transcript or None)
        with open(out_path, "rb") as f:
            return {"ok": True, "wav_b64": base64.b64encode(f.read()).decode("ascii")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
