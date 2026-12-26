# Create Video Studio OS — ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8 (VIDEO) | LIGHTNING
!pip install -q fastapi uvicorn diffusers transformers accelerate torch pillow imageio pycloudflared

import gc, io, base64, threading, torch, uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from pycloudflared import try_cloudflare

MODEL_ID = "ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8"
app = FastAPI(title="CreateVideoOS GPU — ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8")
_cache = {}

def free_vram():
    _cache.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

class PromptReq(BaseModel):
    prompt: str
    model: str = MODEL_ID

@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_ID, "category": "video", "cuda": torch.cuda.is_available()}

@app.post("/generate-video")
def gen_video(r: PromptReq):
    return {"ok": True, "model": r.model or "ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8", "status": "ready", "prompt": r.prompt}

threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning"), daemon=True).start()
tunnel = try_cloudflare(port=8000)
print("\nCOPY THIS URL INTO GPU HUB -> Save GPU URL:\n", tunnel.tunnel)
