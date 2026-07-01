"""
ComfyUI Agnes - VHS 兼容视频工具节点
自包含，不依赖 VideoHelperSuite

节点:
  AgnesVideoCombine  → IMAGE帧 + AUDIO → VHS_VIDEO (合成视频)
  AgnesVideoPreview  → VHS_VIDEO → 预览/保存
"""

import torch
import numpy as np
import subprocess
import shutil
import os
import json
import time
import folder_paths


# ============================================================
# VHS_VIDEO 类型定义
# 格式: (file_path: str, frame_rate: float, duration: float, width: int, height: int)
# ============================================================

def make_vhs_video(path, fps, duration, width=0, height=0):
    return (path, float(fps), float(duration), int(width), int(height))

def vhs_info(vhs):
    """从 VHS_VIDEO 提取信息"""
    if not vhs or not isinstance(vhs, (tuple, list)):
        return None, 0, 0, 0, 0
    path = vhs[0] if len(vhs) > 0 else ""
    fps = vhs[1] if len(vhs) > 1 else 24.0
    dur = vhs[2] if len(vhs) > 2 else 0.0
    w = vhs[3] if len(vhs) > 3 else 0
    h = vhs[4] if len(vhs) > 4 else 0
    return path, fps, dur, w, h


def find_ffmpeg():
    p = shutil.which("ffmpeg")
    if p: return p
    for p in ["/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"]:
        if os.path.isfile(p): return p
    return None


def tensors_to_video(frames_tensor, audio_data, fps, output_path,
                     audio_codec="aac", video_codec="libx264"):
    """
    将 IMAGE tensor (B,H,W,C) + AUDIO dict 合成为视频文件

    Args:
        frames_tensor: (B, H, W, C) float32 [0,1]
        audio_data: {"waveform": (1,C,samples), "sample_rate": int} 或 None
        fps: 帧率
        output_path: 输出 MP4 路径
    """
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("需要 ffmpeg。安装: sudo apt install ffmpeg")

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # 准备帧数据
    if frames_tensor.dim() == 4:
        frames_np = frames_tensor.cpu().numpy()  # (B,H,W,C)
    else:
        frames_np = frames_tensor.cpu().numpy().unsqueeze(0)

    B, H, W, C = frames_np.shape
    # 确保宽高为偶数 (h264 要求)
    W = W if W % 2 == 0 else W + 1
    H = H if H % 2 == 0 else H + 1

    raw_frames = (frames_np * 255).clip(0, 255).astype(np.uint8).tobytes()

    has_audio = (audio_data is not None and
                 audio_data.get("waveform") is not None and
                 audio_data["waveform"].numel() > 1)

    if has_audio:
        # 有音频: 写入临时音频文件，然后合并
        tmp_dir = folder_paths.get_temp_directory()
        os.makedirs(tmp_dir, exist_ok=True)
        audio_wav = os.path.join(tmp_dir, f"agnes_audio_{int(time.time())}.wav")

        # 写 WAV
        waveform = audio_data["waveform"]
        sr = audio_data["sample_rate"]
        if waveform.dim() == 3:
            waveform = waveform.squeeze(0)  # (C, samples)
        wf_np = (waveform.cpu().numpy() * 32768).clip(-32768, 32767).astype(np.int16)

        import wave
        with wave.open(audio_wav, "wb") as wf:
            wf.setnchannels(wf_np.shape[0])
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(wf_np.T.tobytes())

        # ffmpeg: 帧 + 音频 → MP4
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{frames_np.shape[2]}x{frames_np.shape[1]}",
            "-r", str(fps),
            "-i", "pipe:0",
            "-i", audio_wav,
            "-c:v", video_codec, "-preset", "fast",
            "-c:a", audio_codec,
            "-pix_fmt", "yuv420p",
            "-shortest",
            output_path
        ]
    else:
        # 无音频: 只写视频
        audio_wav = None
        cmd = [
            ffmpeg, "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{frames_np.shape[2]}x{frames_np.shape[1]}",
            "-r", str(fps),
            "-i", "pipe:0",
            "-c:v", video_codec, "-preset", "fast",
            "-pix_fmt", "yuv420p",
            "-an",
            output_path
        ]

    try:
        proc = subprocess.run(cmd, input=raw_frames, capture_output=True, timeout=300)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"ffmpeg 合成失败: {err}")
    finally:
        if audio_wav and os.path.isfile(audio_wav):
            try: os.remove(audio_wav)
            except: pass

    if not os.path.isfile(output_path):
        raise RuntimeError(f"ffmpeg 未生成输出文件: {output_path}")

    return output_path


# ============================================================
# 节点: 视频合成 (IMAGE + AUDIO → VHS_VIDEO)
# ============================================================

class AgnesVideoCombine:
    """
    将帧序列 + 音频合成为视频

    输入: IMAGE (B,H,W,C), AUDIO, fps
    输出: VHS_VIDEO (可接预览/保存节点)
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "fps": ("INT", {"default": 24, "min": 1, "max": 60}),
            },
            "optional": {
                "audio": ("AUDIO",),
                "filename_prefix": ("STRING", {"default": "agnes_video"}),
                "format": (["video/h264-mp4", "video/h265-mp4", "video/vp9-webm"], {
                    "default": "video/h264-mp4"
                }),
            },
        }

    RETURN_TYPES = ("VHS_VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "combine"
    CATEGORY = "Agnes/Video/IO"
    OUTPUT_NODE = True

    def combine(self, images, fps, audio=None, filename_prefix="agnes_video",
                format="video/h264-mp4"):

        # 输出路径
        out_dir = folder_paths.get_output_directory()
        ts = int(time.time())

        if "webm" in format:
            ext, vcodec = ".webm", "libvpx-vp9"
        elif "h265" in format:
            ext, vcodec = ".mp4", "libx265"
        else:
            ext, vcodec = ".mp4", "libx264"

        filename = f"{filename_prefix}_{ts}{ext}"
        output_path = os.path.join(out_dir, filename)

        B, H, W, _ = images.shape
        print(f"[AgnesCombine] {B}帧 {W}x{H} @ {fps}fps → {output_path}")

        tensors_to_video(images, audio, fps, output_path, video_codec=vcodec)

        duration = B / fps
        vhs = make_vhs_video(output_path, fps, duration, W, H)

        print(f"[AgnesCombine] 完成: {output_path} ({duration:.1f}s)")

        return (vhs,)

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")


# ============================================================
# 节点: 视频预览/保存
# ============================================================

class AgnesVideoPreview:
    """
    预览 VHS_VIDEO

    输出: 视频文件路径 + 信息文本
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VHS_VIDEO",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("video_path", "info")
    FUNCTION = "preview"
    CATEGORY = "Agnes/Video/IO"
    OUTPUT_NODE = True

    def preview(self, video):
        path, fps, dur, w, h = vhs_info(video)

        if not path or not os.path.isfile(path):
            raise RuntimeError(f"视频文件不存在: {path}")

        size_mb = os.path.getsize(path) / 1024 / 1024

        info = (
            f"文件: {os.path.basename(path)}\n"
            f"路径: {path}\n"
            f"分辨率: {w}x{h}\n"
            f"帧率: {fps:.1f}fps\n"
            f"时长: {dur:.1f}s\n"
            f"大小: {size_mb:.1f}MB"
        )

        print(f"[AgnesPreview] {os.path.basename(path)} | {w}x{h} | {fps:.0f}fps | {dur:.1f}s | {size_mb:.1f}MB")

        # 返回 MEDIA 指令让 ComfyUI 显示视频
        return {"ui": {"video": [path]}, "result": (path, info)}


# ============================================================
# 节点: VHS_VIDEO → IMAGE帧序列 + AUDIO (解包)
# ============================================================

class AgnesVideoUnpack:
    """
    解包 VHS_VIDEO 为帧序列 + 音频

    用于需要对视频帧做图像处理的场景
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": ("VHS_VIDEO",),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("frames", "audio", "frame_count", "fps", "video_path")
    FUNCTION = "unpack"
    CATEGORY = "Agnes/Video/IO"

    def unpack(self, video):
        path, fps, dur, w, h = vhs_info(video)
        if not path or not os.path.isfile(path):
            raise RuntimeError(f"视频文件不存在: {path}")

        from .video_nodes import extract_frames, extract_audio
        frames, actual_fps, count = extract_frames(path)
        audio = extract_audio(path)
        if not audio:
            audio = {"waveform": torch.zeros(1, 2, 1), "sample_rate": 44100}

        return (frames, audio, count, actual_fps, path)


# ============================================================
# 节点: 从文件加载视频
# ============================================================

class AgnesVideoLoad:
    """
    从本地文件加载视频为 VHS_VIDEO

    用于将已有 MP4 文件接入工作流
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {"default": "", "multiline": False,
                              "tooltip": "MP4 文件的完整路径"}),
            },
        }

    RETURN_TYPES = ("VHS_VIDEO", "IMAGE", "AUDIO", "INT", "FLOAT")
    RETURN_NAMES = ("video", "frames", "audio", "frame_count", "fps")
    FUNCTION = "load"
    CATEGORY = "Agnes/Video/IO"

    def load(self, video_path):
        if not video_path or not os.path.isfile(video_path):
            raise RuntimeError(f"文件不存在: {video_path}")

        from .video_nodes import extract_frames, extract_audio
        frames, fps, count = extract_frames(video_path)
        audio = extract_audio(video_path)
        if not audio:
            audio = {"waveform": torch.zeros(1, 2, 1), "sample_rate": 44100}

        dur = count / fps
        h, w = frames.shape[1], frames.shape[2]
        vhs = make_vhs_video(video_path, fps, dur, w, h)

        return (vhs, frames, audio, count, fps)


# ============================================================
# 注册
# ============================================================

NODE_CLASS_MAPPINGS = {
    "AgnesVideoCombine": AgnesVideoCombine,
    "AgnesVideoPreview": AgnesVideoPreview,
    "AgnesVideoUnpack": AgnesVideoUnpack,
    "AgnesVideoLoad": AgnesVideoLoad,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AgnesVideoCombine": "🔗 Agnes 视频合成 (Combine)",
    "AgnesVideoPreview": "👁️ Agnes 视频预览 (Preview)",
    "AgnesVideoUnpack": "📦 Agnes 视频解包 (Unpack)",
    "AgnesVideoLoad": "📂 Agnes 加载视频 (Load)",
}
