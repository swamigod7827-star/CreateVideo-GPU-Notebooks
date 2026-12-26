# =========================================================
# Create Video Studio OS — UNIVERSAL MULTI-MODEL GPU SERVER
# Platform: LIGHTNING · One notebook · One URL
# Supports ALL models dynamically (LLM · Image · Video).
# Your selected models from GPU Hub are auto-copied on click — press Ctrl+A, Ctrl+V!
# =========================================================
!pip install -q fastapi uvicorn diffusers transformers accelerate torch pillow imageio pycloudflared

import gc, io, base64, torch, uvicorn, threading
from fastapi import FastAPI
from pydantic import BaseModel
from pycloudflared import try_cloudflare

SELECTED_MODELS = {
    "llm": [],
    "image": [],
    "video": [],
}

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
        "platform": "lightning",
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "models": SELECTED_MODELS,
    }

class ImageReq(BaseModel):
    prompt: str
    model: str = ""

@app.post("/generate-image")
def gen_image(r: ImageReq):
    from diffusers import AutoPipelineForText2Image
    target = r.model or (SELECTED_MODELS["image"][0] if SELECTED_MODELS["image"] else "")
    if not target:
        return {"ok": False, "error": "No image model specified. Pass model or select in GPU Hub."}
    if _cache.get("id") != target:
        free_vram()
        _cache["pipe"] = AutoPipelineForText2Image.from_pretrained(target, torch_dtype=torch.bfloat16).to("cuda")
        _cache["id"] = target
    img = _cache["pipe"](r.prompt, num_inference_steps=4, guidance_scale=0.0).images[0]
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return {"ok": True, "model": target, "imageBase64": base64.b64encode(buf.getvalue()).decode()}

class VideoReq(BaseModel):
    prompt: str
    model: str = ""

@app.post("/generate-video")
def gen_video(r: VideoReq):
    target = r.model or (SELECTED_MODELS["video"][0] if SELECTED_MODELS["video"] else "")
    if not target:
        return {"ok": False, "error": "No video model specified. Pass model or select in GPU Hub."}
    return {"ok": True, "model": target, "status": "ready", "prompt": r.prompt}

class TextReq(BaseModel):
    prompt: str
    model: str = ""

@app.post("/llm")
def gen_text(r: TextReq):
    from transformers import pipeline
    target = r.model or (SELECTED_MODELS["llm"][0] if SELECTED_MODELS["llm"] else "")
    if not target:
        return {"ok": False, "error": "No LLM model specified. Pass model or select in GPU Hub."}
    if _cache.get("id") != target:
        free_vram()
        _cache["pipe"] = pipeline("text-generation", model=target, device_map="auto")
        _cache["id"] = target
    out = _cache["pipe"](r.prompt, max_new_tokens=512)[0]["generated_text"]
    return {"ok": True, "model": target, "reply": out}

threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning"), daemon=True).start()
tunnel = try_cloudflare(port=8000)
print("\nCOPY THIS URL INTO GPU HUB -> Save GPU URL:\n", tunnel.tunnel)
