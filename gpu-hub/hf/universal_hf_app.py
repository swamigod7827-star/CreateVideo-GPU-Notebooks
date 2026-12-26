# Create Video Studio OS — UNIVERSAL MULTI-MODEL GPU SERVER
# One notebook · One URL · Powers AI Playground + All Studio Tabs
# Note: Replace SELECTED_MODELS or pass "model" per API request dynamically!
!pip install -q fastapi uvicorn diffusers transformers accelerate torch pillow imageio pycloudflared

import gc
import io
import base64
import threading
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from pycloudflared import try_cloudflare

app = FastAPI(title="CreateVideoOS Universal GPU")
_cache = {}


def free_vram():
    _cache.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@app.get("/health")
def health():
    return {
        "ok": True,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }


class ImageReq(BaseModel):
    prompt: str
    model: str = "black-forest-labs/FLUX.1-schnell"


@app.post("/generate-image")
def gen_image(r: ImageReq):
    from diffusers import AutoPipelineForText2Image
    target = r.model or "black-forest-labs/FLUX.1-schnell"
    if _cache.get("id") != target:
        free_vram()
        _cache["pipe"] = AutoPipelineForText2Image.from_pretrained(target, torch_dtype=torch.bfloat16).to("cuda")
        _cache["id"] = target
    img = _cache["pipe"](r.prompt, num_inference_steps=4, guidance_scale=0.0).images[0]
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"ok": True, "model": target, "imageBase64": base64.b64encode(buf.getvalue()).decode()}


class TextReq(BaseModel):
    prompt: str
    model: str = "Qwen/Qwen2.5-7B-Instruct"


@app.post("/llm")
def gen_text(r: TextReq):
    from transformers import pipeline
    target = r.model or "Qwen/Qwen2.5-7B-Instruct"
    if _cache.get("id") != target:
        free_vram()
        _cache["pipe"] = pipeline("text-generation", model=target, device_map="auto")
        _cache["id"] = target
    out = _cache["pipe"](r.prompt, max_new_tokens=512)[0]["generated_text"]
    return {"ok": True, "model": target, "reply": out}


threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning"), daemon=True).start()
tunnel = try_cloudflare(port=8000)
print("\nCOPY THIS URL INTO GPU HUB -> Save GPU URL:\n", tunnel.tunnel)
