# 小雅的 AI 美女互动直播间

固定主播形象的网页互动直播间：观众发送弹幕或虚拟礼物，模型生成中文回复和动作，再生成带声音的视频。无人互动时播放已生成的静音待机片段。

当前实现使用 MiniMax-H3 Pruned 与 pi-H3 1.5 两步 DWD，首尾均传入主播参考图。原生画面为 512×512，经过放大锐化后输出 640×640、24fps；每次完整生成 124 帧，约 5.17 秒。前端优先使用 MSE 拼接 fMP4，保留双播放器回退路径。

回复大脑优先使用本机 Ollama 的 xiaoya-30b（Qwen3-30B-A3B-Instruct-2507 Q4_K_M）。未连接到它时，代码支持 Qwen2.5-7B-Instruct 回退。动作包括喝水、摸猫、捏小熊、手势舞、飞吻、眨眼、比心和唱歌等。

## Colab 启动

1. 在 Colab 选择 G4（96GB）或 A100（80GB High-RAM）GPU 运行时。
2. 将 [一键启动脚本](colab/美女直播_小雅_piH3_1.5_Colab.py) 全部复制到一个代码单元格，运行。
3. 等待依赖、公开模型下载和启动，打开输出的 HTTPS 链接。
4. 在网页发送弹幕或虚拟礼物，等待主播回复。首次准备需要较长时间，脚本会输出阶段和日志位置。

默认使用临时 Cloudflare 链接，无需 GitHub Token。使用固定隧道时，在脚本配置区填写自己的 PUBLIC_URL，并在 Colab Secrets 中添加 CF_TUNNEL_TOKEN，允许当前笔记本访问。一个运行时内，请为本项目使用空闲端口。

脚本默认常驻检查服务；Colab 实际运行时长取决于套餐、算力余额和平台限制。GPU 生成速度及播放效果需在目标运行时实测。

## 文件入口

- live_room/server.py：网页、弹幕、礼物、状态和视频接口。
- live_room/streamer_brain.py：回复规划与动作提示词。
- live_room/render_engine.py：参考图音视频生成。
- live_room/clip_store.py：待机、回复视频缓存与编码。
- assets/streamer_anchor.png：当前主播参考图。
- deploy_douyin_on_g4.py：从已配置环境的 Windows 端上传并启动。
- deploy_comfyui_pih3_on_g4.py、comfyui_workflows/：独立的 ComfyUI 工作流工具，不是网页直播间的启动入口。

网页接口包括 GET /api/state、GET /api/idle_pack、GET /api/next_reply、POST /api/comment、POST /api/gift 和 POST /api/like。礼物按钮用于网页互动，没有支付接入。
