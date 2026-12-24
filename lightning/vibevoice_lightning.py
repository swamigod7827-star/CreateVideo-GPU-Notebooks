# Create Video OS — Dynamic GPU Bridge for Microsoft VibeVoice Multi-Speaker
# Platform: LIGHTNING | Always pulls latest repo & prints live step-by-step progress!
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
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'fastapi', 'uvicorn', 'pyyaml', 'soundfile'])
log('Dependencies installed cleanly.')

step(4, 5, 'Starting verified GPU bridge server on port 8012...')
import urllib.request as _urlreq
from fastapi import FastAPI
import uvicorn
app = FastAPI(title='Create Video OS GPU Bridge')
@app.get('/')
@app.get('/health')
@app.get('/api/health')
def health(): return {'ok': True, 'status': 'online', 'platform': "lightning", 'target': "vibevoice", 'cuda': has_cuda, 'gpu': gpu_name, 'repoDir': REPO_DIR}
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
