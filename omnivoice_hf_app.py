"""Create Video OS — OmniVoice Server for Hugging Face ZeroGPU Spaces (app.py).

Deploy inside a new Hugging Face Space (SDK: Gradio or Docker, Hardware: ZeroGPU):
  requirements.txt: fastapi, uvicorn, soundfile, torch, pydantic, spaces, git+https://github.com/k2-fsa/OmniVoice.git
  app.py: (this file)

Paste your running Space URL (https://<user>-<space>.hf.space) into:
  Audio Studio -> Voice Vault -> Save GPU URL
"""

from __future__ import annotations

import base64
import os
import tempfile
import time
import soundfile as sf  # type: ignore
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


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_model():
    global _MODEL
    if _MODEL is None:
        t0 = time.time()
        log("⏳ Loading k2-fsa/OmniVoice model weights...")
        from omnivoice import OmniVoice  # type: ignore
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        dt = torch.float16 if torch.cuda.is_available() else torch.float32
        _MODEL = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map=dev, dtype=dt, load_asr=True)
        log(f"✅ Model READY on {dev} ({dt}) in {time.time() - t0:.1f}s")
    return _MODEL


class CloneBody(BaseModel):
    ref_wav_b64: str
    ref_transcript: str = ""
    voice_name: str = "voice"


class SynthBody(BaseModel):
    text: str
    language: str = "auto"
    ref_wav_b64: str = ""
    ref_transcript: str = ""
    prompt_b64: str = ""
    style: str = ""


@app.get("/health")
def health():
    return {"ok": True, "platform": "hf-zerogpu", "cuda": torch.cuda.is_available(), "model_loaded": _MODEL is not None}


@gpu_decorator
def _run_clone_prompt(ref_path: str, ref_text: str | None) -> str:
    model = get_model()
    prompt = model.create_voice_clone_prompt(ref_audio=ref_path, ref_text=ref_text)
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as pf:
        pt_path = pf.name
    prompt.save(pt_path)
    return pt_path


@gpu_decorator
def _run_synth(text: str, lang: str, style: str, ref_path: str | None, ref_text: str | None, pt_path: str | None) -> str:
    model = get_model()
    kwargs: dict = {"text": text}
    if lang:
        kwargs["language"] = lang
    if style:
        kwargs["instruct"] = style
    if pt_path:
        from omnivoice import VoiceClonePrompt  # type: ignore
        kwargs["voice_clone_prompt"] = VoiceClonePrompt.load(pt_path)
    elif ref_path:
        kwargs["ref_audio"] = ref_path
        kwargs["ref_text"] = ref_text
    audio = model.generate(**kwargs)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as out_f:
        out_path = out_f.name
    sf.write(out_path, audio[0], 24000)
    return out_path


@app.post("/clone-prompt")
def clone_prompt(body: CloneBody):
    ref_path = pt_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as rf:
            rf.write(base64.b64decode(body.ref_wav_b64))
            ref_path = rf.name
        pt_path = _run_clone_prompt(ref_path, (body.ref_transcript or "").strip() or None)
        raw = open(pt_path, "rb").read()
        return {"ok": True, "prompt_b64": base64.b64encode(raw).decode("ascii"), "size_bytes": len(raw)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for p in (ref_path, pt_path):
            if p and os.path.exists(p):
                try: os.unlink(p)
                except Exception: pass


@app.post("/synthesize")
def synthesize(body: SynthBody):
    ref_path = pt_path = out_path = None
    try:
        lang = (body.language or "").strip()
        if lang.lower() in ("", "auto", "multi-lingual", "auto / multi-lingual"):
            lang = ""
        style = (body.style or "").strip()
        if body.prompt_b64:
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as pf:
                pf.write(base64.b64decode(body.prompt_b64))
                pt_path = pf.name
        elif body.ref_wav_b64:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as rf:
                rf.write(base64.b64decode(body.ref_wav_b64))
                ref_path = rf.name
        out_path = _run_synth(body.text, lang, style, ref_path, (body.ref_transcript or "").strip() or None, pt_path)
        raw = open(out_path, "rb").read()
        return {"ok": True, "wav_b64": base64.b64encode(raw).decode("ascii"), "size_bytes": len(raw)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for p in (ref_path, pt_path, out_path):
            if p and os.path.exists(p):
                try: os.unlink(p)
                except Exception: pass


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
