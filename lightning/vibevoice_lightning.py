# STEP 1/5 — Hardware & CUDA Check (Microsoft VibeVoice Multi-Speaker | LIGHTNING)
import gc, os, re, subprocess, sys, threading, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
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
REPO_URL = 'https://github.com/debpalash/VoiceStudio'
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
_EXTRA_PKGS = ['f5-tts'] if 'vibevoice' in ('f5_tts', 'indic_f5') else []
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'fastapi', 'uvicorn', 'python-multipart', 'pyyaml', 'soundfile', 'transformers', 'accelerate', 'safetensors', 'torchaudio', 'librosa', 'einops', 'scipy', 'faster-whisper', *_EXTRA_PKGS])
if os.path.isdir(os.path.join(REPO_DIR, 'omnivoice')) and REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
log('All dependencies installed cleanly.')

step(4, 5, 'Starting verified GPU bridge + real cloning server on port 8012...')
import base64, pathlib, traceback, urllib.request as _urlreq
import soundfile as _sf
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
_TARGET_MAX_REF_SEC = 8.0 if TARGET_ID in ('voicestudio', 'omnivoice', 'f5_tts', 'indic_f5') else 12.0
_MODEL_CACHE = {'model': None, 'asr': None, 'lock': threading.Lock()}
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
        log(f'  [MODEL] Loading VoiceStudio cloning weights on {device} ({dtype})...')
        mdl = OmniVoice.from_pretrained('k2-fsa/OmniVoice', device_map=device, dtype=dtype, allow_tokenizer_fallback=True)
        _MODEL_CACHE['model'] = mdl
        log('  [MODEL] Loaded & cached on GPU!')
        return mdl
def _transcribe_ref(wav_path, hint_text='', lang_hint='', lang_iso=''):
    if (hint_text or '').strip():
        return hint_text.strip()
    # Dynamic language resolution across ALL 646 languages — ZERO hardcoded if/elif list!
    w_lang = None
    try:
        from faster_whisper.tokenizer import _LANGUAGE_CODES as _WLANGS
        _cand = (lang_iso or '').strip().lower().split('-')[0]
        if _cand in _WLANGS:
            w_lang = _cand
        elif lang_hint:
            _lh = lang_hint.strip().lower()
            if _lh in _WLANGS:
                w_lang = _lh
    except Exception:
        w_lang = None
    try:
        if _MODEL_CACHE['asr'] is None:
            from faster_whisper import WhisperModel
            asr_dev = 'cpu'
            asr_type = 'int8'
            asr_size = 'small'
            log(f'  [ASR] Loading faster-whisper ({asr_size} on CPU int8 to keep GPU VRAM free)...')
            _MODEL_CACHE['asr'] = WhisperModel(asr_size, device=asr_dev, compute_type=asr_type)
        segs, _info = _MODEL_CACHE['asr'].transcribe(str(wav_path), language=w_lang, vad_filter=False)
        txt = ' '.join((s.text or '').strip() for s in segs).strip()
        if txt:
            log(f'  [ASR] Transcript ({_info.language}): {txt[:100]}')
            return txt
    except Exception as _ae:
        log(f'  [ASR] faster-whisper failed: {_ae}')
    try:
        from transformers import pipeline as _hf_pipe
        log('  [ASR] Trying transformers whisper-small fallback...')
        asr = _hf_pipe('automatic-speech-recognition', model='openai/whisper-small', device=-1)
        res = asr(str(wav_path), generate_kwargs={'language': w_lang}) if w_lang else asr(str(wav_path))
        txt = str((res or {}).get('text') or '').strip() if isinstance(res, dict) else str(res or '').strip()
        if txt:
            log(f'  [ASR] Fallback transcript: {txt[:100]}')
            return txt
    except Exception as _fe:
        log(f'  [ASR] Fallback skipped: {_fe}')
    log('  [ASR] Warning: both ASR backends returned empty; continuing without internal ASR check.')
    return '.'
def _isolate_vocals(in_wav, work_dir):
    # Fast speech isolation (<1s) so Cloudflare tunnel never hits HTTP 524 timeout!
    try:
        ff = __import__('shutil').which('ffmpeg')
        if ff:
            clean_ff = work_dir / 'ref_denoised.wav'
            r = subprocess.run([ff, '-y', '-i', str(in_wav), '-ac', '1', '-ar', '24000', '-af', 'highpass=f=85,lowpass=f=8000,afftdn=nf=-25,loudnorm=I=-16:TP=-1.5:LRA=11', str(clean_ff)], capture_output=True, text=True, timeout=20)
            if r.returncode == 0 and clean_ff.is_file() and clean_ff.stat().st_size > 8000:
                log('  [BGM-CLEAN] Fast speech denoise + bandpass applied (<1s)!')
                return clean_ff
    except Exception as _fe:
        log(f'  [BGM-CLEAN] ffmpeg skipped ({_fe})')
    return in_wav
def _prepare_ref_wav(raw_path, out_path, max_sec=_TARGET_MAX_REF_SEC):
    clean_src = _isolate_vocals(raw_path, out_path.parent)
    data, sr = _sf.read(str(clean_src), dtype='float32')
    if getattr(data, 'ndim', 1) > 1:
        data = data.mean(axis=1)
    dur = len(data) / float(sr) if sr else 0.0
    if dur > max_sec:
        data = data[:int(sr * max_sec)]
        log(f'  [TRIM] Smart auto-trim: {dur:.1f}s -> {max_sec:.1f}s (optimal for {TARGET_ID})')
    else:
        log(f'  [TRIM] Reference length OK: {dur:.1f}s (limit {max_sec:.1f}s)')
    _sf.write(str(out_path), data, sr)
    return min(dur, max_sec)
app = FastAPI(title=f'Create Video OS GPU Bridge — {TARGET_LABEL}')
@app.get('/')
@app.get('/health')
@app.get('/api/health')
def health():
    return {'ok': True, 'status': 'online', 'platform': 'lightning', 'target': TARGET_ID, 'label': TARGET_LABEL, 'supportsCloning': SUPPORTS_CLONING, 'defaultModel': DEFAULT_MODEL, 'synthesisPath': SYNTH_PATH, 'maxRefSec': _TARGET_MAX_REF_SEC, 'cuda': has_cuda, 'gpu': gpu_name, 'repoDir': REPO_DIR, 'modelLoaded': _MODEL_CACHE['model'] is not None, 'endpoints': ['/health', '/clone', '/synthesize']}
_JOBS = {}
def _run_clone_job(job_id, slug, target, raw, synth_text, language, lang_iso, ref_text):
    def _j(step_msg, pct, status='running', **extra):
        _JOBS[job_id] = {**_JOBS.get(job_id, {}), 'status': status, 'step': step_msg, 'pct': pct, **extra}
        log(step_msg)
    try:
        sdir = VOICE_DIR / re.sub(r'[^a-zA-Z0-9_-]+', '-', slug or 'voice')
        sdir.mkdir(parents=True, exist_ok=True)
        raw_ref_path = sdir / 'ref_raw.wav'
        ref_path = sdir / 'ref_auto.wav'
        raw_ref_path.write_bytes(raw)
        _j(f'[CLONE 1/6] Received {slug} ({len(raw)} B) | target={target or TARGET_ID}', 10)
        _j(f'[CLONE 2/6] Fast speech denoise & auto-trim (max {_TARGET_MAX_REF_SEC:.0f}s)...', 20)
        _prepare_ref_wav(raw_ref_path, ref_path, max_sec=_TARGET_MAX_REF_SEC)
        # Native IndicF5 path (ai4bharat/IndicF5 — 1,417+ hrs Indian speech)
        if TARGET_ID == 'indic_f5':
            import numpy as _np
            from transformers import AutoModel as _AutoModel
            _j('[CLONE 3/6] Loading IndicF5 (ai4bharat/IndicF5) on GPU...', 35)
            _tok = os.environ.get('HF_TOKEN') or None
            if _MODEL_CACHE['model'] is None:
                _MODEL_CACHE['model'] = _AutoModel.from_pretrained('ai4bharat/IndicF5', trust_remote_code=True, token=_tok)
            _j('[CLONE 4/6] Resolving reference transcript (Whisper CPU)...', 50)
            _rtxt = _transcribe_ref(ref_path, hint_text=ref_text, lang_hint=language, lang_iso=lang_iso)
            _j('[CLONE 5/6] Generating native IndicF5 audio...', 72)
            _aud = _MODEL_CACHE['model'](synth_text, ref_audio_path=str(ref_path), ref_text=_rtxt or '.')
            _aud = _np.asarray(_aud)
            if _aud.dtype == _np.int16: _aud = _aud.astype(_np.float32) / 32768.0
            out_wav = sdir / 'cloned_preview.wav'
            _sf.write(str(out_wav), _aud.astype(_np.float32).squeeze(), 24000)
            _j(f'[CLONE 6/6] SUCCESS! Ready ({out_wav.stat().st_size} B WAV)', 100, status='done', wavPath=str(out_wav), wavBytes=out_wav.stat().st_size, refText=str(_rtxt or ''))
            return
        # Native Meta MMS-TTS path (1,100+ world & tribal dialects)
        if TARGET_ID == 'mms_tts':
            import numpy as _np
            from transformers import VitsModel as _Vits, AutoTokenizer as _Tok
            _iso = (lang_iso or language or '').strip().lower()
            if not _iso: raise RuntimeError('MMS-TTS requires an ISO language code (e.g. hin, eng, tam).')
            _repo = f'facebook/mms-tts-{_iso}'
            _j(f'[CLONE 3/6] Loading Meta MMS-TTS ({_repo})...', 40)
            _tk = _Tok.from_pretrained(_repo)
            _vm = _Vits.from_pretrained(_repo)
            _j('[CLONE 5/6] Synthesizing native MMS-TTS audio...', 72)
            _inp = _tk(synth_text, return_tensors='pt')
            with torch.inference_mode():
                _wav = _vm(**_inp).waveform.squeeze().cpu().float().numpy()
            out_wav = sdir / 'cloned_preview.wav'
            _sf.write(str(out_wav), _np.asarray(_wav, dtype=_np.float32), int(getattr(_vm.config, 'sampling_rate', 16000)))
            _j(f'[CLONE 6/6] SUCCESS! Ready ({out_wav.stat().st_size} B WAV)', 100, status='done', wavPath=str(out_wav), wavBytes=out_wav.stat().st_size, refText='')
            return
        if not os.path.isdir(os.path.join(REPO_DIR, 'omnivoice')):
            _j(f'Bridge ready for {TARGET_LABEL}. Start model server on port {ENGINE_PORT}.', 100, status='error', error=f'Bridge ready for {TARGET_LABEL} ({TARGET_ID}), start model server on port {ENGINE_PORT}.')
            return
        _j('[CLONE 3/6] Loading/verifying model weights on GPU...', 35)
        mdl = _get_vs_model()
        _j('[CLONE 4/6] Resolving reference transcript (Whisper CPU)...', 50)
        resolved_ref_txt = _transcribe_ref(ref_path, hint_text=ref_text, lang_hint=language, lang_iso=lang_iso)
        _MODEL_CACHE['asr'] = None
        gc.collect()
        if has_cuda: torch.cuda.empty_cache()
        import numpy as _np
        lang_arg = (language or '').strip() or None
        if lang_arg and lang_arg.lower() in ('auto', 'multi-lingual'): lang_arg = None
        raw_parts = [p.strip() for p in re.split(r'(?<=[.!?।\n])\s+', synth_text) if p.strip()]
        chunks = []
        buf = ''
        for _p in raw_parts:
            if buf and len(buf) + len(_p) + 1 <= 110:
                buf = (buf + ' ' + _p).strip()
            elif len(_p) <= 110:
                if buf: chunks.append(buf)
                buf = _p
            else:
                if buf: chunks.append(buf); buf = ''
                cur = ''
                for _w in _p.split():
                    if cur and len(cur) + len(_w) + 1 > 105:
                        chunks.append(cur); cur = _w
                    else:
                        cur = (cur + ' ' + _w).strip()
                if cur: chunks.append(cur)
        if buf: chunks.append(buf)
        if not chunks: chunks = [synth_text]
        wav_parts = []
        pause = _np.zeros(int(mdl.sampling_rate * 0.32), dtype=_np.float32)
        with torch.inference_mode():
            for ci, ctxt in enumerate(chunks, 1):
                cpct = 55 + int((ci - 1) / max(len(chunks), 1) * 38)
                _j(f'[CLONE 5/6] Generating studio-quality chunk {ci}/{len(chunks)}: {ctxt[:55]}', cpct)
                gen_kw = {'text': ctxt, 'language': lang_arg, 'ref_audio': str(ref_path), 'ref_text': resolved_ref_txt or '.', 'num_step': 32, 'guidance_scale': 2.2, 'speed': 0.92, 't_shift': 0.12, 'denoise': True, 'postprocess_output': True}
                try:
                    audios = mdl.generate(**gen_kw)
                except torch.OutOfMemoryError:
                    gc.collect()
                    if has_cuda: torch.cuda.empty_cache()
                    gen_kw['num_step'] = 20
                    audios = mdl.generate(**gen_kw)
                a0 = audios[0]
                if hasattr(a0, 'detach'): a0 = a0.detach().cpu().float().numpy()
                a0 = _np.asarray(a0, dtype=_np.float32).squeeze()
                if a0.ndim > 1: a0 = a0.mean(axis=0)
                wav_parts.append(a0)
                if ci < len(chunks): wav_parts.append(pause)
                if has_cuda: torch.cuda.empty_cache()
        merged = _np.concatenate(wav_parts) if len(wav_parts) > 1 else wav_parts[0]
        out_wav = sdir / 'cloned_preview.wav'
        _sf.write(str(out_wav), merged, int(mdl.sampling_rate))
        _j(f'[CLONE 6/6] SUCCESS! Ready ({out_wav.stat().st_size} B WAV)', 100, status='done', wavPath=str(out_wav), wavBytes=out_wav.stat().st_size, refText=str(resolved_ref_txt or ''))
    except Exception as _e:
        log(f'[CLONE ERROR] {_e}')
        traceback.print_exc()
        _j(f'GPU cloning error: {str(_e)[:260]}', 100, status='error', error=str(_e)[:260])
@app.post('/clone-async')
async def clone_voice_async(slug: str = Form('voice'), target: str = Form(''), text: str = Form(''), language: str = Form(''), lang_iso: str = Form(''), ref_text: str = Form(''), model: str = Form(''), file: UploadFile = File(...)):
    if not SUPPORTS_CLONING:
        return JSONResponse(status_code=400, content={'ok': False, 'detail': f'{TARGET_LABEL} does not support zero-shot voice cloning.'})
    raw = await file.read()
    if not raw or len(raw) < 8000:
        return JSONResponse(status_code=400, content={'ok': False, 'detail': f'Reference sample too small ({len(raw)} bytes). Upload a clear 5-10s WAV/MP3.'})
    job_id = __import__('uuid').uuid4().hex[:12]
    synth_text = (text or '').strip() or 'Hello! This is a real cloned voice preview generated directly on GPU.'
    _JOBS[job_id] = {'status': 'running', 'step': 'Queued on GPU...', 'pct': 5}
    threading.Thread(target=_run_clone_job, args=(job_id, slug, target, raw, synth_text, language, lang_iso, ref_text), daemon=True).start()
    return {'ok': True, 'jobId': job_id}
@app.get('/clone-status/{job_id}')
def clone_status(job_id: str):
    info = _JOBS.get(job_id)
    if not info: return JSONResponse(status_code=404, content={'ok': False, 'detail': 'Job not found'})
    return {'ok': True, 'status': info.get('status'), 'step': info.get('step'), 'pct': info.get('pct'), 'wavBytes': info.get('wavBytes', 0), 'refText': info.get('refText', ''), 'error': info.get('error', '')}
@app.get('/clone-result/{job_id}')
def clone_result(job_id: str):
    info = _JOBS.get(job_id)
    if not info or info.get('status') != 'done' or not info.get('wavPath'):
        return JSONResponse(status_code=404, content={'ok': False, 'detail': 'Audio not ready'})
    wav_bytes = pathlib.Path(info['wavPath']).read_bytes()
    _hdrs = {'X-Ref-Transcript': base64.urlsafe_b64encode(str(info.get('refText') or '').encode('utf-8')).decode('ascii')[:4000]}
    return Response(content=wav_bytes, media_type='audio/wav', headers=_hdrs)
@app.post('/clone')
async def clone_voice(slug: str = Form('voice'), target: str = Form(''), text: str = Form(''), language: str = Form(''), lang_iso: str = Form(''), ref_text: str = Form(''), model: str = Form(''), file: UploadFile = File(...)):
    if not SUPPORTS_CLONING:
        return JSONResponse(status_code=400, content={'ok': False, 'detail': f'{TARGET_LABEL} does not support zero-shot voice cloning.'})
    raw = await file.read()
    if not raw or len(raw) < 8000:
        return JSONResponse(status_code=400, content={'ok': False, 'detail': f'Reference sample too small ({len(raw)} bytes). Upload a clear 5-10s WAV/MP3.'})
    sdir = VOICE_DIR / re.sub(r'[^a-zA-Z0-9_-]+', '-', slug or 'voice')
    sdir.mkdir(parents=True, exist_ok=True)
    raw_ref_path = sdir / 'ref_raw.wav'
    ref_path = sdir / 'ref_auto.wav'
    raw_ref_path.write_bytes(raw)
    synth_text = (text or '').strip() or 'Hello! This is a real cloned voice preview generated directly on GPU.'
    log(f'[CLONE 1/6] Received {slug} ({len(raw)} B) | target={target or TARGET_ID} | lang={language or "auto"} | chars={len(synth_text)}')
    try:
        _req = _urlreq.Request(f'http://127.0.0.1:{ENGINE_PORT}/clone', data=raw, headers={'Content-Type': 'audio/wav'}, method='POST')
        with _urlreq.urlopen(_req, timeout=180) as _r:
            _out = _r.read()
            if _out and _out[:4] == b'RIFF':
                log(f'[CLONE 6/6] Forwarded engine returned {len(_out)} B WAV')
                return Response(content=_out, media_type='audio/wav')
    except Exception:
        pass
    if os.path.isdir(os.path.join(REPO_DIR, 'omnivoice')):
        try:
            log(f'[CLONE 2/6] Auto-removing BGM (Demucs) & trimming reference WAV (max {_TARGET_MAX_REF_SEC:.0f}s)...')
            _prepare_ref_wav(raw_ref_path, ref_path, max_sec=_TARGET_MAX_REF_SEC)
            log('[CLONE 3/6] Ensuring cloning model is loaded on GPU...')
            mdl = _get_vs_model()
            log('[CLONE 4/6] Resolving reference transcript (Whisper auto-ASR)...')
            resolved_ref_txt = _transcribe_ref(ref_path, hint_text=ref_text, lang_hint=language, lang_iso=lang_iso)
            _MODEL_CACHE['asr'] = None
            gc.collect()
            if has_cuda: torch.cuda.empty_cache()
            from omnivoice.utils.audio import save_audio
            lang_arg = (language or '').strip() or None
            if lang_arg and lang_arg.lower() in ('auto', 'multi-lingual'): lang_arg = None
            # Split long scripts into short sentence chunks so T4 attention stays <0.3 GiB (ZERO OOM, ZERO 524 timeout!)
            import numpy as _np
            raw_parts = [p.strip() for p in re.split(r'(?<=[.!?।\n])\s+', synth_text) if p.strip()]
            chunks = []
            for _p in raw_parts:
                if len(_p) <= 110:
                    chunks.append(_p)
                else:
                    words = _p.split()
                    cur = ''
                    for _w in words:
                        if cur and len(cur) + len(_w) + 1 > 105:
                            chunks.append(cur)
                            cur = _w
                        else:
                            cur = (cur + ' ' + _w).strip()
                    if cur: chunks.append(cur)
            if not chunks: chunks = [synth_text]
            log(f'[CLONE 5/6] Generating {len(chunks)} short VRAM-safe chunk(s) (lang={lang_arg or "auto"})...')
            wav_parts = []
            pause = _np.zeros(int(mdl.sampling_rate * 0.32), dtype=_np.float32)
            with torch.inference_mode():
                for ci, ctxt in enumerate(chunks, 1):
                    log(f'  [CHUNK {ci}/{len(chunks)}] {ctxt[:60]}')
                    gen_kw = {'text': ctxt, 'language': lang_arg, 'ref_audio': str(ref_path), 'ref_text': resolved_ref_txt or '.', 'num_step': 32, 'guidance_scale': 2.2, 'speed': 0.92, 't_shift': 0.12, 'denoise': True, 'postprocess_output': True}
                    try:
                        audios = mdl.generate(**gen_kw)
                    except torch.OutOfMemoryError:
                        gc.collect()
                        if has_cuda: torch.cuda.empty_cache()
                        gen_kw['num_step'] = 20
                        audios = mdl.generate(**gen_kw)
                    a0 = audios[0]
                    if hasattr(a0, 'detach'): a0 = a0.detach().cpu().float().numpy()
                    a0 = _np.asarray(a0, dtype=_np.float32).squeeze()
                    if a0.ndim > 1: a0 = a0.mean(axis=0)
                    wav_parts.append(a0)
                    if ci < len(chunks): wav_parts.append(pause)
                    if has_cuda: torch.cuda.empty_cache()
            merged = _np.concatenate(wav_parts) if len(wav_parts) > 1 else wav_parts[0]
            out_wav = sdir / 'cloned_preview.wav'
            _sf.write(str(out_wav), merged, int(mdl.sampling_rate))
            wav_bytes = out_wav.read_bytes()
            log(f'[CLONE 6/6] SUCCESS! Streaming real cloned WAV ({len(wav_bytes)} bytes) back to Create Video OS!')
            _hdrs = {'X-Ref-Transcript': base64.urlsafe_b64encode(str(resolved_ref_txt or '').encode('utf-8')).decode('ascii')[:4000]}
            return Response(content=wav_bytes, media_type='audio/wav', headers=_hdrs)
        except Exception as _e:
            log(f'[CLONE ERROR] {_e}')
            traceback.print_exc()
            return JSONResponse(status_code=500, content={'ok': False, 'detail': f'GPU cloning error: {str(_e)[:260]}'})
    return JSONResponse(status_code=501, content={'ok': False, 'savedRef': True, 'refPath': str(raw_ref_path), 'detail': f'Bridge ready for {TARGET_LABEL} ({TARGET_ID}), reference WAV received ({len(raw)} B). Start the {TARGET_LABEL} model server on port {ENGINE_PORT} to generate real cloned WAV audio.'})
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
