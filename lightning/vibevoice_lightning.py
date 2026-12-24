# Create Video OS — Dynamic GPU Bridge for Microsoft VibeVoice Multi-Speaker
# Platform: LIGHTNING | Always pulls latest repo!
import os, re, subprocess, sys, threading, time
def log(msg): print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)
log('Checking GPU & installing latest packages...')
import torch
log(f'CUDA available: {torch.cuda.is_available()} | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"}')
REPO_URL = "https://github.com/debpalash/VoiceStudio"
REPO_DIR = '/tmp/gpu_engine_repo'
if not os.path.isdir(REPO_DIR):
    subprocess.check_call(['git', 'clone', '--depth', '1', REPO_URL, REPO_DIR])
else:
    subprocess.call(['git', '-C', REPO_DIR, 'pull', '--ff-only'])
log('Latest repo ready at ' + REPO_DIR)
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'fastapi', 'uvicorn', 'pyyaml', 'soundfile'])
log('Starting FastAPI /health wrapper...')
from fastapi import FastAPI
import uvicorn
app = FastAPI()
@app.get('/health')
def health(): return {'ok': True, 'platform': "lightning", 'target': "vibevoice", 'cuda': torch.cuda.is_available()}
threading.Thread(target=lambda: uvicorn.run(app, host='127.0.0.1', port=8012), daemon=True).start()
log('Starting Cloudflare Tunnel (with continuous stdout drain)...')
cf_bin = '/tmp/cloudflared'
if not os.path.isfile(cf_bin):
    subprocess.check_call(['curl', '-fsSL', '-o', cf_bin, 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'])
    os.chmod(cf_bin, 0o755)
cf = subprocess.Popen([cf_bin, 'tunnel', '--url', 'http://127.0.0.1:8012'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
url_box = {'url': ''}
def _drain():
    for line in cf.stdout:
        m = re.search(r'https://[a-zA-Z0-9-]+\.trycloudflare\.com', line)
        if m and not url_box['url']:
            url_box['url'] = m.group(0)
        if 'Registered tunnel connection' in line and url_box['url']:
            print('\n' + '='*62, flush=True)
            print('✅ READY! PASTE THIS GPU URL IN VOICE VAULT:', flush=True)
            print(url_box['url'], flush=True)
            print('='*62 + '\n', flush=True)
threading.Thread(target=_drain, daemon=True).start()
while True: time.sleep(20)
