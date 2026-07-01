#!/usr/bin/env python3
"""ComfyUI Agnes Node - 测试"""

import sys, os, json, base64, io, traceback
import unittest.mock as mock

# Mock torch
np = __import__("numpy")
tm = mock.MagicMock()
tm.rand = lambda *a, **kw: np.random.rand(*a).astype("float32")
tm.from_numpy = lambda x: x
tm.zeros = lambda *a, **kw: np.zeros(a, dtype="float32")
sys.modules["torch"] = tm

# Mock folder_paths
fp = mock.MagicMock()
fp.get_output_directory = lambda: "/tmp/out"
fp.get_temp_directory = lambda: "/tmp/tmp"
sys.modules["folder_paths"] = fp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

P, F = "✅ PASS", "❌ FAIL"
R = []

def test(n, fn):
    try:
        fn(); R.append((n, P, "")); print(f"  {P} {n}")
    except Exception as e:
        R.append((n, F, str(e))); print(f"  {F} {n}: {e}")


def _mock_response(status=200, json_data=None, text=""):
    """创建 mock requests.Response"""
    resp = mock.MagicMock()
    resp.status_code = status
    resp.text = text or json.dumps(json_data or {})
    resp.json.return_value = json_data or {}
    resp.iter_content = lambda chunk_size: [resp.text.encode()]
    return resp


# === 图片 ===
def test_img():
    from nodes import NODE_CLASS_MAPPINGS as M
    assert len(M) == 3

def test_img_inputs():
    from nodes import AgnesReferenceNode as N
    i = N.INPUT_TYPES()
    assert "api_key" in i["required"]
    for x in range(1,10): assert f"ref_image_{x}" in i["optional"]


# === 视频 ===
def test_vid_import():
    from video_nodes import NODE_CLASS_MAPPINGS as M
    assert len(M) == 3

def test_vid_inputs():
    from video_nodes import AgnesVideoRefNode as N
    i = N.INPUT_TYPES()
    for k in ["api_key","prompt","model","resolution","fps","duration","mode","seed"]:
        assert k in i["required"]
    for x in range(1,10): assert f"ref_image_{x}" in i["optional"]

def test_vid_simple():
    from video_nodes import AgnesVideoSimpleNode as N
    i = N.INPUT_TYPES()
    for k in ["api_key","prompt","resolution","duration","seed"]:
        assert k in i["required"]

def test_vid_i2v():
    from video_nodes import AgnesImageToVideoNode as N
    i = N.INPUT_TYPES()
    for k in ["api_key","prompt","image","resolution","duration","seed"]:
        assert k in i["required"]

def test_vid_outputs():
    from video_nodes import AgnesVideoRefNode, AgnesVideoSimpleNode, AgnesImageToVideoNode
    for C in [AgnesVideoRefNode, AgnesVideoSimpleNode, AgnesImageToVideoNode]:
        assert C.RETURN_TYPES == ("VHS_VIDEO","IMAGE","AUDIO","STRING","STRING")
        assert C.RETURN_NAMES == ("video","frames","audio","video_path","info")

def test_models():
    from video_nodes import VIDEO_MODELS
    assert "agnes-video-v2.0" in VIDEO_MODELS

def test_resolutions():
    from video_nodes import RESOLUTIONS
    assert "1152x768" in RESOLUTIONS and "1920x1080" in RESOLUTIONS

def test_urls():
    from video_nodes import CREATE_URL, RESULT_URL
    assert CREATE_URL == "https://apihub.agnes-ai.com/v1/videos"
    assert RESULT_URL == "https://apihub.agnes-ai.com/agnesapi"

def test_create_basic():
    """验证创建请求使用 POST"""
    from video_nodes import api_create
    cap = []
    def mock_post(url, headers, json, **kw):
        cap.append({"url": url, "json": json, "headers": headers})
        return _mock_response(200, {"task_id":"t1","video_id":"v1","status":"queued"})
    with mock.patch("video_nodes._post", side_effect=mock_post):
        api_create("k","agnes-video-v2.0","test",width=1152,height=768,num_frames=121,frame_rate=24)
    assert len(cap) == 1
    assert cap[0]["url"] == "https://apihub.agnes-ai.com/v1/videos"
    assert cap[0]["json"]["model"] == "agnes-video-v2.0"
    assert cap[0]["json"]["num_frames"] == 121

def test_create_single_img():
    from video_nodes import api_create
    cap = []
    def mock_post(url, headers, json, **kw):
        cap.append(json)
        return _mock_response(200, {"task_id":"t1","video_id":"v1"})
    with mock.patch("video_nodes._post", side_effect=mock_post):
        api_create("k","m","p",image_uris=["data:image/png;base64,x"],width=1152,height=768,num_frames=121,frame_rate=24)
    assert cap[0]["image"] == "data:image/png;base64,x"

def test_create_multi():
    from video_nodes import api_create
    cap = []
    def mock_post(url, headers, json, **kw):
        cap.append(json)
        return _mock_response(200, {"task_id":"t1","video_id":"v1"})
    with mock.patch("video_nodes._post", side_effect=mock_post):
        api_create("k","m","p",image_uris=["a","b"],width=1152,height=768,num_frames=121,frame_rate=24)
    assert len(cap[0]["extra_body"]["image"]) == 2

def test_create_keyframes():
    from video_nodes import api_create
    cap = []
    def mock_post(url, headers, json, **kw):
        cap.append(json)
        return _mock_response(200, {"task_id":"t1","video_id":"v1"})
    with mock.patch("video_nodes._post", side_effect=mock_post):
        api_create("k","m","p",image_uris=["a","b"],mode="keyframes",width=1152,height=768,num_frames=121,frame_rate=24)
    assert cap[0]["extra_body"]["mode"] == "keyframes"

def test_create_404():
    """创建返回 404 应抛出 RuntimeError"""
    from video_nodes import api_create
    def mock_post(url, headers, json, **kw):
        return _mock_response(404, {"error":{"message":"Invalid URL"}})
    with mock.patch("video_nodes._post", side_effect=mock_post):
        try:
            api_create("k","m","p",width=1152,height=768,num_frames=121,frame_rate=24)
            assert False
        except RuntimeError as e:
            assert "404" in str(e)

def test_poll_ok():
    from video_nodes import api_poll
    resps = [
        _mock_response(200, {"status":"in_progress","progress":30}),
        _mock_response(200, {"status":"completed","progress":100,
            "remixed_from_video_id":"https://x.com/v.mp4"}),
    ]
    c = [0]
    def mock_get(url, headers, **kw):
        r = resps[c[0]]; c[0] += 1; return r
    with mock.patch("video_nodes._get", side_effect=mock_get):
        r = api_poll("k", video_id="v1", max_wait=30, interval=0.01)
    assert r["status"] == "completed"

def test_poll_fallback():
    """video_id 返回 404 时回退到 task_id"""
    from video_nodes import api_poll
    calls = []
    def mock_get(url, headers, **kw):
        calls.append(url)
        if "video_id" in url:
            return _mock_response(404, {"error":"not found"})
        return _mock_response(200, {"status":"completed","progress":100,
            "remixed_from_video_id":"https://x.com/v.mp4"})
    with mock.patch("video_nodes._get", side_effect=mock_get):
        r = api_poll("k", video_id="bad", task_id="t123", max_wait=30, interval=0.01)
    assert r["status"] == "completed"
    assert any("t123" in u for u in calls)

def test_poll_fail():
    from video_nodes import api_poll
    def mock_get(url, headers, **kw):
        return _mock_response(200, {"status":"failed","error":"OOM"})
    with mock.patch("video_nodes._get", side_effect=mock_get):
        try: api_poll("k",video_id="v1",max_wait=10,interval=0.01); assert False
        except RuntimeError as e: assert "OOM" in str(e)

def test_no_ids():
    from video_nodes import _do_generate
    def mock_post(url, headers, json, **kw):
        return _mock_response(200, {"status":"queued"})
    with mock.patch("video_nodes._post", side_effect=mock_post):
        try: _do_generate("k","p","m",1152,768,24,121); assert False
        except RuntimeError as e: assert "未返回任务 ID" in str(e)

def test_get_url():
    from video_nodes import get_video_url
    assert get_video_url({"remixed_from_video_id":"https://x.com/v.mp4"}) == "https://x.com/v.mp4"
    try: get_video_url({}); assert False
    except RuntimeError: pass

def test_no_ffmpeg():
    from video_nodes import extract_frames
    with mock.patch("shutil.which", return_value=None), \
         mock.patch("os.path.isfile", return_value=False):
        try: extract_frames("/f.mp4"); assert False
        except RuntimeError as e: assert "ffmpeg" in str(e)

def test_valid_frames():
    from video_nodes import valid_frames
    for fps in [24,25,30]:
        for d in [5,10]:
            f = valid_frames(d, fps)
            assert (f-1)%8==0

def test_ref_syntax():
    p = "@1 @2 @3"
    for i in range(1,4): p = p.replace(f"@{i}", f"第{i}张参考图")
    assert "第1张" in p and "@1" not in p

def test_display():
    from video_nodes import NODE_DISPLAY_NAME_MAPPINGS as D
    assert "全能参考视频" in D["AgnesVideoRefNode"]


# === VHS ===
def test_vhs_import():
    from vhs_nodes import NODE_CLASS_MAPPINGS as M
    assert len(M) == 4

def test_vhs_combine():
    from vhs_nodes import AgnesVideoCombine as N
    i = N.INPUT_TYPES()
    assert "images" in i["required"] and "fps" in i["required"]
    assert N.RETURN_TYPES == ("VHS_VIDEO",)
    assert N.OUTPUT_NODE == True

def test_vhs_preview():
    from vhs_nodes import AgnesVideoPreview as N
    assert N.RETURN_TYPES == ("STRING", "STRING")

def test_vhs_unpack():
    from vhs_nodes import AgnesVideoUnpack as N
    assert N.RETURN_TYPES == ("IMAGE","AUDIO","INT","FLOAT","STRING")

def test_vhs_load():
    from vhs_nodes import AgnesVideoLoad as N
    assert N.RETURN_TYPES == ("VHS_VIDEO","IMAGE","AUDIO","INT","FLOAT")

def test_vhs_tuple():
    from vhs_nodes import make_vhs_video, vhs_info
    v = make_vhs_video("/tmp/t.mp4", 24.0, 5.0, 1152, 768)
    assert len(v) == 5
    p,fps,d,w,h = vhs_info(v)
    assert p=="/tmp/t.mp4" and fps==24.0 and w==1152

def test_combined():
    from nodes import NODE_CLASS_MAPPINGS as A
    from video_nodes import NODE_CLASS_MAPPINGS as B
    from vhs_nodes import NODE_CLASS_MAPPINGS as C
    assert len({**A,**B,**C}) == 10


def main():
    print("\n" + "="*60)
    print("ComfyUI Agnes Node 测试")
    print("="*60)

    print("\n🖼️ 图片:")
    test("导入", test_img)
    test("输入", test_img_inputs)

    print("\n🎬 视频:")
    test("导入", test_vid_import)
    test("全能参考输入", test_vid_inputs)
    test("文生视频输入", test_vid_simple)
    test("图生视频输入", test_vid_i2v)
    test("输出类型", test_vid_outputs)
    test("模型列表", test_models)
    test("分辨率", test_resolutions)
    test("API URL", test_urls)
    test("创建-基本POST", test_create_basic)
    test("创建-单图", test_create_single_img)
    test("创建-多图", test_create_multi)
    test("创建-关键帧", test_create_keyframes)
    test("创建-404报错", test_create_404)
    test("轮询-完成", test_poll_ok)
    test("轮询-404回退", test_poll_fallback)
    test("轮询-失败", test_poll_fail)
    test("无ID报错", test_no_ids)
    test("URL提取", test_get_url)
    test("无ffmpeg", test_no_ffmpeg)
    test("帧数8n+1", test_valid_frames)
    test("@引用", test_ref_syntax)
    test("显示名", test_display)

    print("\n🔧 VHS:")
    test("导入", test_vhs_import)
    test("合成", test_vhs_combine)
    test("预览", test_vhs_preview)
    test("解包", test_vhs_unpack)
    test("加载", test_vhs_load)
    test("VHS格式", test_vhs_tuple)

    print("\n📦 包:")
    test("合并10节点", test_combined)

    ok = sum(1 for _,s,_ in R if s==P)
    fail = sum(1 for _,s,_ in R if s==F)
    print(f"\n{'='*60}")
    print(f"结果: {ok} 通过 / {fail} 失败 / {len(R)} 总")
    print("="*60)

    if fail:
        for n,s,e in R:
            if s==F: print(f"  ❌ {n}: {e}")
        sys.exit(1)
    else:
        print("\n🎉 全部通过！")
        sys.exit(0)

if __name__ == "__main__":
    main()
