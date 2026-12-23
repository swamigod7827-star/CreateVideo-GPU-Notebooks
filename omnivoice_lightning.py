"""Create Video OS — OmniVoice GPU Bridge for Lightning AI Studio.

Run inside a free Lightning AI T4 GPU Studio:
    pip install fastapi uvicorn soundfile torch torchaudio pydantic git+https://github.com/k2-fsa/OmniVoice.git
    python omnivoice_lightning.py

Then expose port 8005 in Lightning AI's Port Viewer and paste the public HTTPS URL
into Audio Studio -> Voice Vault -> Save GPU URL.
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

app = FastAPI(title="OmniVoice Lightning AI GPU Bridge")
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
    return {"ok": True, "platform": "lightning-ai", "cuda": torch.cuda.is_available(), "model_loaded": _MODEL is not None}


@app.post("/clone-prompt")
def clone_prompt(body: CloneBody):
    t_all = time.time()
    ref_path = pt_path = None
    try:
        log(f"--- CLONE REQUEST: {body.voice_name} ---")
        model = get_model()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as rf:
            rf.write(base64.b64decode(body.ref_wav_b64))
            ref_path = rf.name
        prompt = model.create_voice_clone_prompt(ref_audio=ref_path, ref_text=(body.ref_transcript or "").strip() or None)
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as pf:
            pt_path = pf.name
        prompt.save(pt_path)
        raw = open(pt_path, "rb").read()
        log(f"✅ Saved prompt ({len(raw)/1024:.1f} KB) in {time.time() - t_all:.1f}s")
        return {"ok": True, "prompt_b64": base64.b64encode(raw).decode("ascii"), "size_bytes": len(raw)}
    except Exception as e:
        log(f"❌ CLONE ERROR: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for p in (ref_path, pt_path):
            if p and os.path.exists(p):
                try: os.unlink(p)
                except Exception: pass


@app.post("/synthesize")
def synthesize(body: SynthBody):
    t_all = time.time()
    ref_path = pt_path = out_path = None
    try:
        lang = (body.language or "").strip()
        if lang.lower() in ("", "auto", "multi-lingual", "auto / multi-lingual"):
            lang = ""
        style = (body.style or "").strip()
        log(f"--- SYNTH REQUEST | lang={lang or 'auto'} | style={style or 'none'} ---")
        model = get_model()
        kwargs: dict = {"text": body.text}
        if lang:
            kwargs["language"] = lang
        if style:
            kwargs["instruct"] = style
        if body.prompt_b64:
            log("[2/4] Loading cached VoiceClonePrompt (.pt)...")
            from omnivoice import VoiceClonePrompt  # type: ignore
            with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as pf:
                pf.write(base64.b64decode(body.prompt_b64))
                pt_path = pf.name
            kwargs["voice_clone_prompt"] = VoiceClonePrompt.load(pt_path)
        elif body.ref_wav_b64:
            log("[2/4] Decoding reference WAV...")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as rf:
                rf.write(base64.b64decode(body.ref_wav_b64))
                ref_path = rf.name
            kwargs["ref_audio"] = ref_path
            kwargs["ref_text"] = (body.ref_transcript or "").strip() or None
        log("[3/4] Running OmniVoice generation...")
        audio = model.generate(**kwargs)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as out_f:
            out_path = out_f.name
        sf.write(out_path, audio[0], 24000)
        raw = open(out_path, "rb").read()
        log(f"[4/4] ✅ DONE ({len(raw)/1024:.1f} KB) in {time.time() - t_all:.1f}s")
        return {"ok": True, "wav_b64": base64.b64encode(raw).decode("ascii"), "size_bytes": len(raw)}
    except Exception as e:
        log(f"❌ SYNTH ERROR: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        for p in (ref_path, pt_path, out_path):
            if p and os.path.exists(p):
                try: os.unlink(p)
                except Exception: pass


if __name__ == "__main__":
    log("Starting OmniVoice GPU server on http://0.0.0.0:8005 ...")
    uvicorn.run(app, host="0.0.0.0", port=8005)
