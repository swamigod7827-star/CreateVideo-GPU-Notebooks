# Create Video OS — Dynamic GPU Bridge for Microsoft VibeVoice Multi-Speaker
# Platform: LIGHTNING | Target: vibevoice | Cloning: True
import os, re, subprocess, sys, threading, time
T0 = time.time()
def step(n, total, msg):
    elapsed = int(time.time() - T0)
    print(f'\n[{time.strftime("%H:%M:%S")}] [STEP {n}/{total}] (+{elapsed}s) {msg}', flush=True)
def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}]   ↳ {msg}', flush=True)

step(1, 5, 'Checking GPU hardware & CUDA availability...')
import torch
has_cuda = torch.cuda.is_available()
gpu_name = torch.cuda.get_device_name(0) if has_cuda else 'CPU Only (enable GPU runtime!)'
log(f'CUDA: {has_cuda} | Device: {gpu_name}')
if has_cuda:
    vram = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
    log(f'VRAM: {vram} GB ready')

step(2, 5, 'Syncing latest GitHub repository...')
REPO_URL = "https://github.com/debpalash/VoiceStudio"
REPO_DIR = '/tmp/gpu_engine_repo'
if REPO_URL:
    if not os.path.isdir(REPO_DIR):
        log(f'Cloning {REPO_URL} ...')
        subprocess.check_call(['git', 'clone', '--depth', '1', REPO_URL, REPO_DIR])
    else:
        log('Pulling latest commits...')
        subprocess.call(['git', '-C', REPO_DIR, 'pull', '--ff-only'])
    try:
        sha = subprocess.check_output(['git', '-C', REPO_DIR, 'rev-parse', '--short', 'HEAD'], text=True).strip()
        log(f'Repo ready at commit {sha}')
    except Exception:
        log('Repo ready at ' + REPO_DIR)
else:
    log('No external repo URL configured — using lightweight FastAPI bridge.')

step(3, 5, 'Installing required Python dependencies...')
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'fastapi', 'uvicorn', 'python-multipart', 'pyyaml', 'soundfile', 'transformers', 'accelerate', 'safetensors', 'torchaudio', 'librosa', 'einops', 'scipy'])
if os.path.isdir(os.path.join(REPO_DIR, 'omnivoice')) and REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
log('Dependencies installed cleanly.')

step(4, 5, 'Starting verified GPU bridge + real cloning server on port 8012...')
import pathlib, traceback, urllib.request as _urlreq
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, Response
import uvicorn
VOICE_DIR = pathlib.Path('/tmp/cv_voices')
VOICE_DIR.mkdir(parents=True, exist_ok=True)
ENGINE_PORT = 8013
TARGET_ID = 'vibevoice'
TARGET_LABEL = 'Microsoft VibeVoice Multi-Speaker'
SUPPORTS_CLONING = True
DEFAULT_MODEL = 'VibeVoice-1.5B'
SYNTH_PATH = '/v1/audio/speech'
_MODEL_CACHE = {'model': None, 'lock': threading.Lock()}
def _get_vs_model():
    if _MODEL_CACHE['model'] is not None:
        return _MODEL_CACHE['model']
    with _MODEL_CACHE['lock']:
        if _MODEL_CACHE['model'] is not None:
            return _MODEL_CACHE['model']
        if os.path.isdir(os.path.join(REPO_DIR, 'omnivoice')) and REPO_DIR not in sys.path:
            sys.path.insert(0, REPO_DIR)
        from omnivoice.models.omnivoice import OmniVoice
        device = 'cuda' if has_cuda else 'cpu'
        dtype = torch.float16 if device == 'cuda' else torch.float32
        log(f'Loading VoiceStudio cloning model on {device} ({dtype})... first run downloads weights (~1-2 min).')
        mdl = OmniVoice.from_pretrained('k2-fsa/OmniVoice', device_map=device, dtype=dtype, allow_tokenizer_fallback=True)
        _MODEL_CACHE['model'] = mdl
        log('VoiceStudio cloning model loaded & cached on GPU!')
        return mdl
app = FastAPI(title=f'Create Video OS GPU Bridge — {TARGET_LABEL}')
@app.get('/')
@app.get('/health')
@app.get('/api/health')
def health():
    return {'ok': True, 'status': 'online', 'platform': 'lightning', 'target': TARGET_ID, 'label': TARGET_LABEL, 'supportsCloning': SUPPORTS_CLONING, 'defaultModel': DEFAULT_MODEL, 'synthesisPath': SYNTH_PATH, 'cuda': has_cuda, 'gpu': gpu_name, 'repoDir': REPO_DIR, 'modelLoaded': _MODEL_CACHE['model'] is not None, 'endpoints': ['/health', '/clone', '/synthesize']}
@app.post('/clone')
async def clone_voice(slug: str = Form('voice'), target: str = Form(''), text: str = Form(''), language: str = Form(''), model: str = Form(''), file: UploadFile = File(...)):
    if not SUPPORTS_CLONING:
        return JSONResponse(status_code=400, content={'ok': False, 'detail': f'{TARGET_LABEL} does not support zero-shot voice cloning.'})
    raw = await file.read()
    if not raw or len(raw) < 8000:
        return JSONResponse(status_code=400, content={'ok': False, 'detail': f'Reference sample too small ({len(raw)} bytes). Upload a clear 5-15s WAV/MP3.'})
    sdir = VOICE_DIR / re.sub(r'[^a-zA-Z0-9_-]+', '-', slug or 'voice')
    sdir.mkdir(parents=True, exist_ok=True)
    ref_path = sdir / 'ref.wav'
    ref_path.write_bytes(raw)
    synth_text = (text or '').strip() or 'Hello! This is a real cloned voice preview generated directly on GPU.'
    log(f'Received /clone for {slug} ({len(raw)} B) | target={target or TARGET_ID} | lang={language or "auto"} | chars={len(synth_text)}')
    try:
        _req = _urlreq.Request(f'http://127.0.0.1:{ENGINE_PORT}/clone', data=raw, headers={'Content-Type': 'audio/wav'}, method='POST')
        with _urlreq.urlopen(_req, timeout=180) as _r:
            _out = _r.read()
            if _out and _out[:4] == b'RIFF':
                return Response(content=_out, media_type='audio/wav')
    except Exception:
        pass
    if os.path.isdir(os.path.join(REPO_DIR, 'omnivoice')):
        try:
            mdl = _get_vs_model()
            from omnivoice.utils.audio import save_audio
            lang_arg = (language or '').strip() or None
            if lang_arg and lang_arg.lower() in ('auto', 'multi-lingual'): lang_arg = None
            log(f'Generating real cloned WAV for {slug} (lang={lang_arg or "auto"})...')
            audios = mdl.generate(text=synth_text, language=lang_arg, ref_audio=str(ref_path))
            out_wav = sdir / 'cloned_preview.wav'
            save_audio(str(out_wav), audios[0], mdl.sampling_rate)
            wav_bytes = out_wav.read_bytes()
            log(f'SUCCESS! Cloned WAV ready: {len(wav_bytes)} bytes')
            return Response(content=wav_bytes, media_type='audio/wav')
        except Exception as _e:
            log(f'Cloning error: {_e}')
            traceback.print_exc()
            return JSONResponse(status_code=500, content={'ok': False, 'detail': f'GPU cloning error: {str(_e)[:260]}'})
    return JSONResponse(status_code=501, content={'ok': False, 'savedRef': True, 'refPath': str(ref_path), 'detail': f'Bridge ready for {TARGET_LABEL} ({TARGET_ID}), reference WAV received ({len(raw)} B). Start the {TARGET_LABEL} model server on port {ENGINE_PORT} to generate real cloned WAV audio.'})
@app.post('/synthesize')
async def synthesize(payload: dict):
    return JSONResponse(status_code=501, content={'ok': False, 'target': TARGET_ID, 'detail': f'Start the {TARGET_LABEL} inference server on port {ENGINE_PORT} ({SYNTH_PATH}) to synthesize real audio.'})
threading.Thread(target=lambda: uvicorn.run(app, host='127.0.0.1', port=8012, log_level='warning'), daemon=True).start()
ready_ok = False
for _ in range(30):
    try:
        with _urlreq.urlopen('http://127.0.0.1:8012/health', timeout=1) as _r:
            if _r.status == 200: ready_ok = True; break
    except Exception:
        time.sleep(0.5)
if not ready_ok:
    raise RuntimeError('Local GPU bridge failed to bind on port 8012!')
log('VERIFIED OK: http://127.0.0.1:8012/health is responding 200!')

step(5, 5, 'Starting live Cloudflare public HTTPS tunnel...')
cf_bin = '/tmp/cloudflared'
if not os.path.isfile(cf_bin):
    log('Downloading cloudflared binary...')
    subprocess.check_call(['curl', '-fsSL', '-o', cf_bin, 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'])
    os.chmod(cf_bin, 0o755)
cf = subprocess.Popen([cf_bin, 'tunnel', '--url', 'http://127.0.0.1:8012'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
url_box = {'url': '', 'printed': False}
def _drain():
    for line in cf.stdout:
        m = re.search(r'https://[a-zA-Z0-9-]+\.trycloudflare\.com', line)
        if m and not url_box['url']:
            url_box['url'] = m.group(0)
            log(f'Tunnel URL assigned: {url_box["url"]}')
        if 'Registered tunnel connection' in line and url_box['url'] and not url_box['printed']:
            url_box['printed'] = True
            print('\n' + '='*66, flush=True)
            print('READY! Microsoft VibeVoice Multi-Speaker (LIGHTNING) GPU BRIDGE IS LIVE', flush=True)
            print('PASTE THIS URL INTO CREATE VIDEO OS -> VOICE VAULT:', flush=True)
            print(url_box['url'], flush=True)
            print('='*66 + '\n', flush=True)
threading.Thread(target=_drain, daemon=True).start()
log('Waiting for tunnel registration (usually 5-15s)...')
while True:
    time.sleep(30)
    if url_box['url']:
        log(f'Heartbeat OK — tunnel live: {url_box["url"]}')
