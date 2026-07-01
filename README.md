# ComfyUI Agnes Reference Node

> 🎬 类似 Seedance 2.0 全能参考模式 · 图片+视频生成 · 自带 VHS 视频工具

## 📦 节点清单 (10 个)

### 🖼️ 图片生成 (3)

| 节点 | 输入 | 输出 |
|------|------|------|
| 🎨 **全能参考** | 9图 `@1`~`@9` + 提示词 | `IMAGE` |
| 🖼️ **单图参考** | 1图 + 提示词 | `IMAGE` |
| ✏️ **文生图** | 提示词 | `IMAGE` |

### 🎬 视频生成 (3)

| 节点 | 输入 | 输出 |
|------|------|------|
| 🎬 **全能参考视频** | 9图 `@1`~`@9` + 多图参考/关键帧 | `VHS_VIDEO` `IMAGE` `AUDIO` `STRING` `STRING` |
| 📹 **文生视频** | 提示词 | 同上 |
| 🎞️ **图生视频** | 1图 + 动作描述 | 同上 |

### 🔧 VHS 视频工具 (4) ← 自带，无需安装 VideoHelperSuite

| 节点 | 功能 | 输入 → 输出 |
|------|------|------------|
| 🔗 **视频合成** | 帧+音频 → 视频 | `IMAGE` + `AUDIO` + fps → `VHS_VIDEO` |
| 👁️ **视频预览** | 预览视频文件 | `VHS_VIDEO` → 路径 + 信息 |
| 📦 **视频解包** | 视频 → 帧+音频 | `VHS_VIDEO` → `IMAGE` + `AUDIO` |
| 📂 **加载视频** | 从文件加载 | 路径 → `VHS_VIDEO` + `IMAGE` + `AUDIO` |

## 使用流程

```
🎬 Agnes 全能参考视频
  ├─ video  →  👁️ 视频预览 (查看结果)
  ├─ video  →  📦 视频解包 → [图像处理] → 🔗 视频合成 → 新视频
  ├─ frames →  [任意图像节点]
  └─ audio  →  [任意音频节点]

📂 加载视频 → 📦 视频解包 → 帧处理 → 🔗 视频合成 → 输出
```

## 安装

```bash
cd ComfyUI/custom_nodes/
git clone <this-repo> ComfyUI_AgnesReference
# 确保安装 ffmpeg
# Ubuntu: sudo apt install ffmpeg
# macOS: brew install ffmpeg
```

## API Key

1. 访问 [agnes-ai.com](https://agnes-ai.com)
2. 注册 → API 管理 → 创建 Key

## 测试

```bash
cd ComfyUI_AgnesReference
python test_all.py
```

## License

MIT
