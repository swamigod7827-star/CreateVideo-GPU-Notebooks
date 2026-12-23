"""Create Video OS — OmniVoice GPU Bridge for Lightning AI Studio.

Run inside a free Lightning AI T4 GPU Studio:
    pip install fastapi uvicorn soundfile torch torchaudio pydantic git+https://github.com/k2-fsa/OmniVoice.git
    python omnivoice_lightning.py

Then expose port 8005 in Lightning AI's Port Viewer and paste the public HTTPS URL
into Audio Studio -> Voice Vault -> Save GPU URL.
"""

from __future__ import annotations

import base64
import tempfile
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="OmniVoice Lightning AI GPU Bridge")
_MODEL = None


def get_model():
    global _MODEL
    if _MODEL is None:
        from omnivoice import OmniVoice  # type: ignore
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        dt = torch.float16 if torch.cuda.is_available() else torch.float32
        _MODEL = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=dev, dtype=dt, load_asr=True)
    return _MODEL


class SynthBody(BaseModel):
    text: str
    language: str = "auto"
    ref_wav_b64: str = ""
    ref_transcript: str = ""
    style: str = ""


@app.get("/health")
def health():
    return {"ok": True, "platform": "lightning-ai", "cuda": torch.cuda.is_available()}


@app.post("/synthesize")
def synthesize(body: SynthBody):
    try:
        model = get_model()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as out_f:
            out_path = out_f.name
        ref_path = None
        if body.ref_wav_b64:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as rf:
                rf.write(base64.b64decode(body.ref_wav_b64))
                ref_path = rf.name
        import soundfile as sf  # type: ignore
        audio = model.generate(
            text=body.text,
            ref_audio=ref_path,
            ref_text=body.ref_transcript or None,
        )
        sf.write(out_path, audio[0], 24000)
        with open(out_path, "rb") as f:
            return {"ok": True, "wav_b64": base64.b64encode(f.read()).decode("ascii")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    print("Starting OmniVoice GPU server on http://0.0.0.0:8005 ...")
    uvicorn.run(app, host="0.0.0.0", port=8005)
