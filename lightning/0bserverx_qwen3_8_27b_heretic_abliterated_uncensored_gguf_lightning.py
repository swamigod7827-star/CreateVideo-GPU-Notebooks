# Create Video Studio OS — 0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF (LLM) | LIGHTNING
!pip install -q fastapi uvicorn diffusers transformers accelerate torch pillow imageio pycloudflared

import gc, io, base64, threading, torch, uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from pycloudflared import try_cloudflare

MODEL_ID = "0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF"
app = FastAPI(title="CreateVideoOS GPU — 0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF")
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
    return {"ok": True, "model": MODEL_ID, "category": "llm", "cuda": torch.cuda.is_available()}

@app.post("/llm")
def gen_text(r: PromptReq):
    from transformers import pipeline
    target = r.model or "0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF"
    if _cache.get("id") != target:
        free_vram()
        _cache["pipe"] = pipeline("text-generation", model=target, device_map="auto")
        _cache["id"] = target
    out = _cache["pipe"](r.prompt, max_new_tokens=512)[0]["generated_text"]
    return {"ok": True, "model": target, "reply": out}

threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning"), daemon=True).start()
tunnel = try_cloudflare(port=8000)
print("\nCOPY THIS URL INTO GPU HUB -> Save GPU URL:\n", tunnel.tunnel)
