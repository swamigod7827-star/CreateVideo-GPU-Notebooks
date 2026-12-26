# Create Video Studio OS — stabilityai/stable-diffusion-xl-base-1.0 (IMAGE) | LIGHTNING
!pip install -q fastapi uvicorn diffusers transformers accelerate torch pillow imageio pycloudflared

import gc, io, base64, threading, torch, uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from pycloudflared import try_cloudflare

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
app = FastAPI(title="CreateVideoOS GPU — stabilityai/stable-diffusion-xl-base-1.0")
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
    return {"ok": True, "model": MODEL_ID, "category": "image", "cuda": torch.cuda.is_available()}

@app.post("/generate-image")
def gen_image(r: PromptReq):
    from diffusers import AutoPipelineForText2Image
    target = r.model or "stabilityai/stable-diffusion-xl-base-1.0"
    if _cache.get("id") != target:
        free_vram()
        _cache["pipe"] = AutoPipelineForText2Image.from_pretrained(target, torch_dtype=torch.bfloat16).to("cuda")
        _cache["id"] = target
    img = _cache["pipe"](r.prompt, num_inference_steps=4, guidance_scale=0.0).images[0]
    buf = io.BytesIO(); img.save(buf, format="PNG")
    return {"ok": True, "model": target, "imageBase64": base64.b64encode(buf.getvalue()).decode()}

threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning"), daemon=True).start()
tunnel = try_cloudflare(port=8000)
print("\nCOPY THIS URL INTO GPU HUB -> Save GPU URL:\n", tunnel.tunnel)
