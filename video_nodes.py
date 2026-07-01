"""
ComfyUI Agnes Video Node - 使用 requests 库
解决 urllib POST→GET 重定向导致的 404 问题
"""

import torch
import numpy as np
from PIL import Image
import base64
import io
import json
import time
import os
import subprocess
import shutil
import folder_paths

# 使用 requests 而非 urllib (避免 POST 被转为 GET)
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ============================================================
# HTTP Session (带重试，禁用 POST 重定向)
# ============================================================

def _make_session():
    """创建带重试的 requests session"""
    s = requests.Session()
    retry = Retry(total=3, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s

_session = _make_session()


def _post(url, headers, json_body, timeout=60):
    """发送 POST 请求，禁止重定向（防止 POST→GET）"""
    resp = _session.post(url, headers=headers, json=json_body,
                         timeout=timeout, allow_redirects=False)
    return resp


def _get(url, headers, timeout=30):
    """发送 GET 请求"""
    resp = _session.get(url, headers=headers, timeout=timeout)
    return resp


# ============================================================
# 工具
# ============================================================

def tensor_to_pil(t):
    if t.dim() == 4: t = t[0]
    return Image.fromarray((t.cpu().numpy() * 255).clip(0, 255).astype(np.uint8))

def image_to_b64uri(t):
    buf = io.BytesIO()
    tensor_to_pil(t).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def download(url, path, timeout=180):
    r = requests.get(url, timeout=timeout, stream=True)
    r.raise_for_status()
    with open(path, "wb") as f:
        for chunk in r.iter_content(8192):
            f.write(chunk)

def find_ffmpeg():
    p = shutil.which("ffmpeg")
    if p: return p
    for p in ["/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"]:
        if os.path.isfile(p): return p
    return None

def valid_frames(seconds, fps):
    target = int(seconds * fps)
    n = max(1, round((target - 1) / 8))
    return 8 * n + 1


# ============================================================
# 帧提取 + 音频提取
# ============================================================

def extract_frames(path, max_n=441):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("需要 ffmpeg: sudo apt install ffmpeg")

    probe_bin = ffmpeg.replace("ffmpeg", "ffprobe")
    if not os.path.isfile(probe_bin): probe_bin = "ffprobe"
    w, h, fps = 1152, 768, 24.0
    try:
        r = subprocess.run(
            [probe_bin, "-v", "quiet", "-print_format", "json",
             "-show_streams", "-select_streams", "v:0", path],
            capture_output=True, text=True, timeout=30)
        d = json.loads(r.stdout)
        vs = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
        w, h = int(vs.get("width", w)), int(vs.get("height", h))
        fs = vs.get("r_frame_rate", "24/1")
        if "/" in fs:
            a, b = fs.split("/")
            fps = float(a) / float(b)
        else:
            fps = float(fs)
    except Exception:
        pass

    try:
        r = subprocess.run(
            [ffmpeg, "-i", path, "-v", "quiet",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-vsync", "0", "pipe:1"],
            capture_output=True, timeout=120)
        raw = r.stdout
    except Exception as e:
        raise RuntimeError(f"ffmpeg 帧提取失败: {e}")

    if not raw or len(raw) == 0:
        raise RuntimeError("ffmpeg 无帧输出")

    frame_bytes = w * h * 3
    total = min(len(raw) // frame_bytes, max_n)
    if total <= 0:
        raise RuntimeError(f"帧数据不足")

    frames = []
    for i in range(total):
        s = i * frame_bytes
        chunk = raw[s:s + frame_bytes]
        if len(chunk) < frame_bytes: break
        f = np.frombuffer(chunk, dtype=np.uint8).reshape(h, w, 3)
        frames.append(f.astype(np.float32) / 255.0)

    return torch.from_numpy(np.stack(frames)), fps, len(frames)


def extract_audio(path):
    ffmpeg = find_ffmpeg()
    if not ffmpeg: return None
    tmp = folder_paths.get_temp_directory()
    os.makedirs(tmp, exist_ok=True)
    wav = os.path.join(tmp, f"agnes_{int(time.time())}.wav")
    try:
        subprocess.run(
            [ffmpeg, "-y", "-i", path, "-vn",
             "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", wav],
            capture_output=True, timeout=60)
    except Exception:
        return None
    if not os.path.isfile(wav): return None
    try:
        import wave
        with wave.open(wav, "rb") as wf:
            sr, ch = wf.getframerate(), wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        a = a.reshape(-1, 2).T if ch == 2 else a.reshape(1, -1)
        wf_t = torch.from_numpy(a).unsqueeze(0)
        try: os.remove(wav)
        except: pass
        return {"waveform": wf_t, "sample_rate": sr}
    except Exception:
        return None


# ============================================================
# Agnes Video API
# ============================================================

CREATE_URL = "https://apihub.agnes-ai.com/v1/videos"
RESULT_URL = "https://apihub.agnes-ai.com/agnesapi"

VIDEO_MODELS = ["agnes-video-v2.0"]

RESOLUTIONS = [
    "1152x768", "768x1152", "1024x1024",
    "1024x768", "768x1024",
    "1280x720", "720x1280",
    "1920x1080", "1080x1920",
]

FPS_OPTS = ["24", "25", "30"]


def api_create(api_key, model, prompt, image_uris=None, mode=None,
               width=1152, height=768, num_frames=121, frame_rate=24,
               negative_prompt=None, seed=None):
    body = {
        "model": model,
        "prompt": prompt,
        "width": width,
        "height": height,
        "num_frames": num_frames,
        "frame_rate": frame_rate,
    }
    if negative_prompt:
        body["negative_prompt"] = negative_prompt
    if seed and seed > 0:
        body["seed"] = seed

    if image_uris and len(image_uris) == 1 and mode != "keyframes":
        body["image"] = image_uris[0]
    elif image_uris and len(image_uris) > 1:
        body["extra_body"] = {"image": image_uris}
        if mode == "keyframes":
            body["extra_body"]["mode"] = "keyframes"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    print(f"[AgnesVideo] POST {CREATE_URL}")
    print(f"[AgnesVideo] body keys: {list(body.keys())}")

    resp = _post(CREATE_URL, headers, body, timeout=60)

    print(f"[AgnesVideo] 响应 HTTP {resp.status_code}")

    if resp.status_code != 200:
        err = resp.text[:500]
        print(f"[AgnesVideo] 错误: {err}")
        raise RuntimeError(f"创建视频任务失败 (HTTP {resp.status_code}): {err}")

    result = resp.json()
    print(f"[AgnesVideo] 响应: {json.dumps(result, ensure_ascii=False)[:300]}")
    return result


def api_poll(api_key, video_id=None, task_id=None,
             max_wait=600, interval=5):
    headers = {"Authorization": f"Bearer {api_key}"}
    start = time.time()
    time.sleep(2)

    while True:
        elapsed = time.time() - start
        if elapsed > max_wait:
            raise TimeoutError(f"视频生成超时 ({max_wait}s)")

        result = None

        if video_id:
            url = f"{RESULT_URL}?video_id={video_id}"
            try:
                resp = _get(url, headers, timeout=30)
                if resp.status_code == 200:
                    result = resp.json()
                    print(f"[AgnesVideo] video_id 查询 OK")
                else:
                    print(f"[AgnesVideo] video_id 查询 HTTP {resp.status_code}")
            except Exception as e:
                print(f"[AgnesVideo] video_id 查询异常: {e}")

        if result is None and task_id:
            url = f"{CREATE_URL}/{task_id}"
            try:
                resp = _get(url, headers, timeout=30)
                if resp.status_code == 200:
                    result = resp.json()
                    print(f"[AgnesVideo] task_id 查询 OK")
                else:
                    print(f"[AgnesVideo] task_id 查询 HTTP {resp.status_code}")
            except Exception as e:
                print(f"[AgnesVideo] task_id 查询异常: {e}")

        if result is None:
            print(f"[AgnesVideo] 查询无结果，{interval}s 后重试... ({int(elapsed)}s)")
            time.sleep(interval)
            continue

        status = result.get("status", "unknown")
        progress = result.get("progress", 0)
        print(f"[AgnesVideo] {status} | {progress}% | {int(elapsed)}s")

        if status == "completed":
            return result
        if status == "failed":
            raise RuntimeError(f"视频生成失败: {result.get('error', '未知')}")

        time.sleep(interval)


def get_video_url(result):
    url = result.get("remixed_from_video_id")
    if url: return url
    for k in ["video_url", "url", "output_url", "download_url"]:
        if result.get(k): return result[k]
    raise RuntimeError(f"无视频 URL: {json.dumps(result, ensure_ascii=False)}")


# ============================================================
# 通用生成
# ============================================================

def _do_generate(key, prompt, model, width, height, fps, num_frames,
                 image_uris=None, mode=None, negative_prompt=None, seed=None,
                 poll_interval=5, max_wait=600):

    print(f"[AgnesVideo] ===== 开始生成 =====")
    print(f"[AgnesVideo] {model} | {width}x{height} | {num_frames}帧/{fps}fps")
    print(f"[AgnesVideo] 参考图: {len(image_uris) if image_uris else 0}张")

    res = api_create(
        key, model=model, prompt=prompt,
        image_uris=image_uris, mode=mode,
        width=width, height=height,
        num_frames=num_frames, frame_rate=fps,
        negative_prompt=negative_prompt, seed=seed,
    )

    video_id = res.get("video_id") or ""
    task_id = res.get("task_id") or res.get("id") or ""

    if not video_id and not task_id:
        raise RuntimeError(f"API 未返回任务 ID: {json.dumps(res, ensure_ascii=False)[:500]}")

    print(f"[AgnesVideo] video_id={video_id} | task_id={task_id}")

    final = api_poll(key, video_id=video_id or None,
                     task_id=task_id or None,
                     max_wait=max_wait, interval=poll_interval)

    video_url = get_video_url(final)
    print(f"[AgnesVideo] URL: {video_url[:80]}...")

    out_dir = folder_paths.get_output_directory()
    mp4 = os.path.join(out_dir, f"agnes_{int(time.time())}.mp4")
    print(f"[AgnesVideo] 下载: {mp4}")
    download(video_url, mp4)

    frames, actual_fps, fc = extract_frames(mp4)
    audio = extract_audio(mp4)
    if not audio:
        audio = {"waveform": torch.zeros(1, 2, 1), "sample_rate": 44100}

    vhs = (mp4, actual_fps, fc / actual_fps, frames.shape[2], frames.shape[1])

    secs = final.get("seconds", f"{fc/actual_fps:.1f}")
    size = final.get("size", f"{width}x{height}")
    info = (f"模型: {model}\n分辨率: {size}\n时长: {secs}s\n"
            f"帧数: {fc}\n帧率: {actual_fps:.1f}fps\n"
            f"URL: {video_url}\n路径: {mp4}")

    return vhs, frames, audio, mp4, info


# ============================================================
# 节点
# ============================================================

class AgnesVideoRefNode:
    """🎬 Agnes 全能参考视频"""

    @classmethod
    def INPUT_TYPES(cls):
        imgs = {}
        for i in range(1, 10):
            imgs[f"ref_image_{i}"] = ("IMAGE",)
        return {
            "required": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "model": (VIDEO_MODELS, {"default": "agnes-video-v2.0"}),
                "resolution": (RESOLUTIONS, {"default": "1152x768"}),
                "fps": (FPS_OPTS, {"default": "24"}),
                "duration": (["5s", "10s"], {"default": "10s"}),
                "mode": (["auto", "multi_ref", "keyframes"], {"default": "auto"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True}),
            },
            "optional": {
                **imgs,
                "negative_prompt": ("STRING", {"default": "", "multiline": True, "forceInput": False}),
                "poll_sec": ("INT", {"default": 5, "min": 2, "max": 30}),
                "max_wait": ("INT", {"default": 600, "min": 60, "max": 1800}),
            },
        }

    RETURN_TYPES = ("VHS_VIDEO", "IMAGE", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "frames", "audio", "video_path", "info")
    FUNCTION = "generate"
    CATEGORY = "Agnes/Video"

    def generate(self, api_key, prompt, model, resolution, fps, duration,
                 mode, seed, **kw):
        if not api_key.strip():
            raise ValueError("请填入 API Key")
        w, h = map(int, resolution.split("x"))
        rate = int(fps)
        dur = 5 if "5s" in duration else 10
        nf = valid_frames(dur, rate)

        refs = [kw[f"ref_image_{i}"] for i in range(1, 10) if kw.get(f"ref_image_{i}")]
        uris = [image_to_b64uri(img) for img in refs] if refs else None

        p = prompt
        for i in range(1, len(refs) + 1):
            p = p.replace(f"@{i}", f"第{i}张参考图")

        api_mode = "keyframes" if mode == "keyframes" and len(refs) >= 2 else None

        return _do_generate(api_key, prompt=p, model=model,
            width=w, height=h, fps=rate, num_frames=nf,
            image_uris=uris, mode=api_mode,
            negative_prompt=kw.get("negative_prompt") or None,
            seed=seed, poll_interval=kw.get("poll_sec", 5),
            max_wait=kw.get("max_wait", 600),
        )


class AgnesVideoSimpleNode:
    """📹 Agnes 文生视频"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "resolution": (RESOLUTIONS, {"default": "1152x768"}),
                "duration": (["5s", "10s"], {"default": "10s"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True}),
            },
        }

    RETURN_TYPES = ("VHS_VIDEO", "IMAGE", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "frames", "audio", "video_path", "info")
    FUNCTION = "generate"
    CATEGORY = "Agnes/Video"

    def generate(self, api_key, prompt, resolution, duration, seed):
        if not api_key.strip():
            raise ValueError("请填入 API Key")
        w, h = map(int, resolution.split("x"))
        dur = 5 if duration == "5s" else 10
        nf = valid_frames(dur, 24)
        return _do_generate(api_key, prompt=prompt, model="agnes-video-v2.0",
            width=w, height=h, fps=24, num_frames=nf, seed=seed,
        )


class AgnesImageToVideoNode:
    """🎞️ Agnes 图生视频"""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "image": ("IMAGE",),
                "resolution": (RESOLUTIONS, {"default": "1152x768"}),
                "duration": (["5s", "10s"], {"default": "5s"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True}),
            },
        }

    RETURN_TYPES = ("VHS_VIDEO", "IMAGE", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "frames", "audio", "video_path", "info")
    FUNCTION = "generate"
    CATEGORY = "Agnes/Video"

    def generate(self, api_key, prompt, image, resolution, duration, seed):
        if not api_key.strip():
            raise ValueError("请填入 API Key")
        w, h = map(int, resolution.split("x"))
        dur = 5 if duration == "5s" else 10
        nf = valid_frames(dur, 24)
        uri = image_to_b64uri(image)
        return _do_generate(api_key, prompt=prompt, model="agnes-video-v2.0",
            width=w, height=h, fps=24, num_frames=nf,
            image_uris=[uri], seed=seed,
        )


NODE_CLASS_MAPPINGS = {
    "AgnesVideoRefNode": AgnesVideoRefNode,
    "AgnesVideoSimpleNode": AgnesVideoSimpleNode,
    "AgnesImageToVideoNode": AgnesImageToVideoNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AgnesVideoRefNode": "🎬 Agnes 全能参考视频 (Multi-Ref Video)",
    "AgnesVideoSimpleNode": "📹 Agnes 文生视频 (Text-to-Video)",
    "AgnesImageToVideoNode": "🎞️ Agnes 图生视频 (Image-to-Video)",
}
