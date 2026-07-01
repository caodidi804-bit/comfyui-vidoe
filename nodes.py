"""
ComfyUI Agnes Reference Image Node
类似 Seedance 2.0 全能参考模式的自定义节点
支持最多9张参考图 + 文本提示词，接入 Agnes API 生成
"""

import torch
import numpy as np
from PIL import Image
import base64
import io
import json
import urllib.request
import urllib.error
import time
import os


# ============================================================
# 工具函数
# ============================================================

def tensor_to_pil(tensor):
    """将 ComfyUI IMAGE tensor (B,H,W,C) float32 [0,1] 转为 PIL Image"""
    if tensor.dim() == 4:
        tensor = tensor[0]
    arr = (tensor.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def pil_to_tensor(pil_img):
    """将 PIL Image 转为 ComfyUI IMAGE tensor (1,H,W,C) float32 [0,1]"""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    arr = np.array(pil_img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def image_to_base64_uri(tensor):
    """将 IMAGE tensor 转为 Data URI Base64 字符串"""
    pil_img = tensor_to_pil(tensor)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def base64_to_pil(b64_str):
    """将 Base64 字符串转为 PIL Image"""
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    raw = base64.b64decode(b64_str)
    return Image.open(io.BytesIO(raw))


# ============================================================
# Agnes API 调用核心
# ============================================================

AGNES_API_URL = "https://apihub.agnes-ai.com/v1/images/generations"

AVAILABLE_MODELS = [
    "agnes-image-2.0-flash",
    "agnes-image-2.1-flash",
]

SIZE_PRESETS = [
    "1024x1024",
    "1024x768",
    "768x1024",
    "1536x1024",
    "1024x1536",
    "1280x720",
    "720x1280",
]


def call_agnes_api(api_key, model, prompt, size, image_uris=None,
                   response_format="b64_json", max_retries=3):
    """
    调用 Agnes Image API

    Args:
        api_key: API Key
        model: 模型名称
        prompt: 文本提示词
        size: 输出尺寸 (WxH)
        image_uris: 参考图 Data URI 列表 (可选)
        response_format: "url" 或 "b64_json"
        max_retries: 最大重试次数

    Returns:
        dict: API 响应
    """
    body = {
        "model": model,
        "prompt": prompt,
        "size": size,
    }

    if image_uris and len(image_uris) > 0:
        body["extra_body"] = {
            "image": image_uris,
            "response_format": response_format,
        }
    else:
        if response_format == "b64_json":
            body["return_base64"] = True
        else:
            body["extra_body"] = {"response_format": "url"}

    data = json.dumps(body).encode("utf-8")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    req = urllib.request.Request(AGNES_API_URL, data=data, headers=headers, method="POST")

    last_error = None
    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result
        except urllib.error.HTTPError as e:
            body_text = e.read().decode("utf-8", errors="replace")
            last_error = f"HTTP {e.code}: {body_text}"
            if e.code == 429:
                # Rate limit - back off
                wait = (attempt + 1) * 5
                print(f"[AgnesRef] Rate limited, waiting {wait}s... (attempt {attempt+1}/{max_retries})")
                time.sleep(wait)
                continue
            elif e.code >= 500:
                wait = (attempt + 1) * 3
                print(f"[AgnesRef] Server error, retrying in {wait}s... (attempt {attempt+1}/{max_retries})")
                time.sleep(wait)
                continue
            else:
                raise RuntimeError(f"Agnes API error: {last_error}")
        except Exception as e:
            last_error = str(e)
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            raise RuntimeError(f"Agnes API request failed after {max_retries} attempts: {last_error}")

    raise RuntimeError(f"Agnes API failed after {max_retries} attempts: {last_error}")


# ============================================================
# ComfyUI 节点定义
# ============================================================

class AgnesReferenceNode:
    """
    Agnes 全能参考节点

    类似 Seedance 2.0 的全能参考模式：
    - 支持最多 9 张参考图片
    - 文本提示词中用 @1 ~ @9 引用对应图片
    - 接入 Agnes Image API 生成
    """

    @classmethod
    def INPUT_TYPES(cls):
        image_inputs = {}
        for i in range(1, 10):
            image_inputs[f"ref_image_{i}"] = ("IMAGE",)

        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Agnes API Key (从 agnes-ai.com 获取)"
                }),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "提示词。用 @1 ~ @9 引用对应的参考图，例如：'将 @1 中的人物放入 @2 的场景中'"
                }),
                "model": (AVAILABLE_MODELS, {
                    "default": "agnes-image-2.0-flash"
                }),
                "size": (SIZE_PRESETS, {
                    "default": "1024x1024"
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xFFFFFFFFFFFFFFFF,
                    "control_after_generate": True,
                }),
            },
            "optional": image_inputs,
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "generate"
    CATEGORY = "Agnes/Reference"
    DESCRIPTION = "类似 Seedance 2.0 全能参考模式：多图参考 + 文本提示词，接入 Agnes API 生成"

    def generate(self, api_key, prompt, model, size, seed, **kwargs):
        if not api_key or not api_key.strip():
            raise ValueError("请提供 Agnes API Key")

        # 收集所有连接的参考图
        ref_images = []
        for i in range(1, 10):
            img = kwargs.get(f"ref_image_{i}")
            if img is not None:
                ref_images.append(img)

        num_refs = len(ref_images)
        print(f"[AgnesRef] 收到 {num_refs} 张参考图，模型: {model}，尺寸: {size}")

        # 将参考图转为 Base64 URI
        image_uris = []
        for idx, img_tensor in enumerate(ref_images):
            uri = image_to_base64_uri(img_tensor)
            image_uris.append(uri)
            print(f"[AgnesRef] 参考图 {idx+1} 已转换为 Base64")

        # 处理提示词中的 @N 引用标记
        # @1 -> "第一张参考图", @2 -> "第二张参考图" 等
        # 这些标记帮助 Agnes API 理解图片引用关系
        processed_prompt = prompt
        for i in range(1, num_refs + 1):
            processed_prompt = processed_prompt.replace(f"@{i}", f"第{i}张参考图")

        if num_refs > 0:
            processed_prompt += f"\n\n[系统提示：已提供 {num_refs} 张参考图片，请根据提示词和参考图生成目标图片]"

        print(f"[AgnesRef] 最终提示词: {processed_prompt[:200]}...")

        # 调用 API
        result = call_agnes_api(
            api_key=api_key.strip(),
            model=model,
            prompt=processed_prompt,
            size=size,
            image_uris=image_uris if image_uris else None,
            response_format="b64_json",
        )

        # 解析响应
        if not result or "data" not in result or len(result["data"]) == 0:
            raise RuntimeError(f"Agnes API 返回为空: {json.dumps(result, ensure_ascii=False)}")

        img_data = result["data"][0]

        if img_data.get("b64_json"):
            pil_img = base64_to_pil(img_data["b64_json"])
        elif img_data.get("url"):
            # 如果返回的是 URL，下载它
            url = img_data["url"]
            print(f"[AgnesRef] 下载生成图片: {url[:100]}...")
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=60) as resp:
                pil_img = Image.open(io.BytesIO(resp.read()))
        else:
            raise RuntimeError(f"Agnes API 返回中没有图片数据: {json.dumps(img_data, ensure_ascii=False)}")

        output_tensor = pil_to_tensor(pil_img)

        # 生成信息
        revised = img_data.get("revised_prompt", "")
        info_text = (
            f"模型: {model}\n"
            f"尺寸: {size}\n"
            f"参考图数量: {num_refs}\n"
            f"原始提示词: {prompt}\n"
        )
        if revised:
            info_text += f"修订提示词: {revised}\n"
        info_text += f"输出尺寸: {pil_img.size[0]}x{pil_img.size[1]}"

        print(f"[AgnesRef] 生成完成！输出尺寸: {pil_img.size}")

        return (output_tensor, info_text)


# ============================================================
# 单图参考节点 (简化版)
# ============================================================

class AgnesSingleRefNode:
    """
    Agnes 单图参考节点 (简化版)

    只需一张参考图 + 提示词，快速生成
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                }),
                "reference_image": ("IMAGE",),
                "model": (AVAILABLE_MODELS, {
                    "default": "agnes-image-2.0-flash"
                }),
                "size": (SIZE_PRESETS, {
                    "default": "1024x1024"
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xFFFFFFFFFFFFFFFF,
                    "control_after_generate": True,
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "generate"
    CATEGORY = "Agnes/Reference"

    def generate(self, api_key, prompt, reference_image, model, size, seed):
        if not api_key or not api_key.strip():
            raise ValueError("请提供 Agnes API Key")

        uri = image_to_base64_uri(reference_image)

        result = call_agnes_api(
            api_key=api_key.strip(),
            model=model,
            prompt=prompt,
            size=size,
            image_uris=[uri],
            response_format="b64_json",
        )

        if not result or "data" not in result or len(result["data"]) == 0:
            raise RuntimeError(f"API 返回为空: {json.dumps(result, ensure_ascii=False)}")

        img_data = result["data"][0]

        if img_data.get("b64_json"):
            pil_img = base64_to_pil(img_data["b64_json"])
        elif img_data.get("url"):
            req = urllib.request.Request(img_data["url"])
            with urllib.request.urlopen(req, timeout=60) as resp:
                pil_img = Image.open(io.BytesIO(resp.read()))
        else:
            raise RuntimeError("API 返回中没有图片数据")

        output_tensor = pil_to_tensor(pil_img)

        info = f"模型: {model}\n尺寸: {size}\n提示词: {prompt}"
        revised = img_data.get("revised_prompt", "")
        if revised:
            info += f"\n修订提示词: {revised}"

        return (output_tensor, info)


# ============================================================
# 纯文生图节点
# ============================================================

class AgnesTextToImageNode:
    """
    Agnes 文生图节点

    纯文本提示词生成图片
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "api_key": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                }),
                "model": (AVAILABLE_MODELS, {
                    "default": "agnes-image-2.0-flash"
                }),
                "size": (SIZE_PRESETS, {
                    "default": "1024x1024"
                }),
                "seed": ("INT", {
                    "default": 0,
                    "min": 0,
                    "max": 0xFFFFFFFFFFFFFFFF,
                    "control_after_generate": True,
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "generate"
    CATEGORY = "Agnes/Reference"

    def generate(self, api_key, prompt, model, size, seed):
        if not api_key or not api_key.strip():
            raise ValueError("请提供 Agnes API Key")

        result = call_agnes_api(
            api_key=api_key.strip(),
            model=model,
            prompt=prompt,
            size=size,
            image_uris=None,
            response_format="b64_json",
        )

        if not result or "data" not in result or len(result["data"]) == 0:
            raise RuntimeError(f"API 返回为空: {json.dumps(result, ensure_ascii=False)}")

        img_data = result["data"][0]

        if img_data.get("b64_json"):
            pil_img = base64_to_pil(img_data["b64_json"])
        elif img_data.get("url"):
            req = urllib.request.Request(img_data["url"])
            with urllib.request.urlopen(req, timeout=60) as resp:
                pil_img = Image.open(io.BytesIO(resp.read()))
        else:
            raise RuntimeError("API 返回中没有图片数据")

        output_tensor = pil_to_tensor(pil_img)

        info = f"模型: {model}\n尺寸: {size}\n提示词: {prompt}"
        revised = img_data.get("revised_prompt", "")
        if revised:
            info += f"\n修订提示词: {revised}"

        return (output_tensor, info)


# ============================================================
# ComfyUI 节点注册
# ============================================================

NODE_CLASS_MAPPINGS = {
    "AgnesReferenceNode": AgnesReferenceNode,
    "AgnesSingleRefNode": AgnesSingleRefNode,
    "AgnesTextToImageNode": AgnesTextToImageNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AgnesReferenceNode": "🎨 Agnes 全能参考 (Multi-Ref)",
    "AgnesSingleRefNode": "🖼️ Agnes 单图参考 (Single-Ref)",
    "AgnesTextToImageNode": "✏️ Agnes 文生图 (Text-to-Image)",
}
