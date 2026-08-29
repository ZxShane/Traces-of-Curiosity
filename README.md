# Traces of Curiosity · 好奇的痕迹

让机器人在真实展览与黑客松现场中主动观察、自然交流，并把孩子被点燃的好奇瞬间整理成可追溯的参观记忆。

这是“小派”机器人当前可运行的端云协作版本。它把 RGB-D 视觉、语音唤醒、多模态问答、展品识别、社交凝视、兴趣抓拍、Episode Memory、家长端报告和安全运动控制整合到同一套事件驱动架构中。

> 当前快照面向 Mini Pi+ / Jetson、Ubuntu 20.04、ROS Noetic 与 Intel RealSense D435i。仓库不包含模型权重、密钥、参观记录或儿童影像。

## 它能做什么

- **视觉语音问答**：唤醒后锁定说话前 3 帧与结束附近 3 帧；每次调用模型前先检索相关情景记忆与已确认偏好。
- **视觉自主门控**：6 帧始终可用，但纯知识问题会通过 Prompt 要求模型忽略画面，避免“问故宫却回答眼前椅子”。
- **展品识别与主动讲解**：用轻量视觉特征匹配参考图，连续确认后才触发介绍，并对未知展品进行拒识。
- **社交凝视**：YOLO Pose 近似判断正面注视；头部可在 yaw / pitch 两轴跟随人物，最长注视 20 秒后主动移开。
- **路演吆喝**：只在底盘收到非零运动指令时累计；累计行走约 9–11 秒随机播报。停车暂停累计，分段行走继续累加；走路时与人对视会触发定向邀请。
- **兴趣证据融合**：综合停留、指向、重复返回、交流内容和语气变化；普通的一次提问不会直接被标记为兴趣。
- **Episode / Semantic Memory**：只在用户完成对话或机器人开始讲解时写入情景记忆，再异步提取偏好。
- **兴趣照片与家长端**：获得影像授权后，端侧缓存候选帧，云端确认兴趣并选择最佳帧，再保存和上传照片及摘要。
- **认知报告**：基于可引用的参观证据整理兴趣方向与探索路径，不通过外貌推断敏感属性。
- **隐私收尾**：统一程序退出后清空本地情景记忆、语义记忆、兴趣照片和本轮对话音频。
- **运动安全隔离**：感知程序不直接与手柄争抢 `/cmd_vel`；运动入口会检查底层节点、电机反馈、FSM 和控制网关。

## 系统架构

```mermaid
flowchart LR
    Camera[RealSense RGB-D] --> Frames[常开相机与 30 秒帧窗口]
    Frames --> Exhibit[展品特征匹配]
    Frames --> Gaze[YOLO Pose 社交凝视]
    Frames --> QA[6 帧视觉问答]

    Mic[USB 麦克风] --> KWS[KWS / VAD / ASR]
    KWS --> QA
    QA --> LocalVLM[本地 Qwen 多模态模型]
    LocalVLM --> TTS[儿童声线 TTS]

    Exhibit --> Events[事件协调器]
    Gaze --> Events
    KWS --> Events
    Events --> Memory[(Episode Memory)]
    Memory --> Semantic[语义偏好]
    Memory --> Review[可选云端兴趣复核]
    Review --> Portal[可选家长端与认知报告]

    Cmd[/cmd_vel 运动状态/] --> Callout[累计行走吆喝]
    Callout --> TTS
    Safety[前方人员安全门] --> Motion[底盘控制]
```

即时问答优先使用本地模型。云端只负责非实时兴趣复核、认知报告和可选上传；断网不会阻塞摄像头、对话或运动安全。

## 目录概览

```text
.
├── museum_assistant.py          # 展品、凝视、兴趣、记忆与主动语音协调器
├── roadshow_callouts.py         # 累计行走时间与对视吆喝策略
├── museum_memory.py             # SQLite 参观记忆
├── exhibit_recognition.py       # 展品特征索引与匹配
├── head_gaze.py                 # 双轴头部社交凝视
├── safety_core.py               # 前方人员安全门
├── person_follower.py           # 人体检测、跟踪与运动规划
├── voice_vision_chat/           # KWS / VAD / ASR / 多模态问答 / TTS
├── museum_config.yaml           # 展馆、路演和可选云端配置
├── config.yaml                  # 跟随、录入和运动限制
├── museum_assets/               # 示例展品参考图
└── test_*.py                    # 无硬件单元测试
```

## 环境与外部依赖

推荐环境：

- Ubuntu 20.04 / Python 3.8
- ROS Noetic
- NVIDIA Jetson / JetPack（也可在 CPU 模式做程序测试）
- Intel RealSense D435i 与 `pyrealsense2`
- Ultralytics YOLO、PyTorch、OpenCV、NumPy、PyYAML
- Sherpa-ONNX（KWS、VAD、ASR/TTS 运行时）
- 本地 OpenAI 兼容多模态服务，默认：`http://127.0.0.1:18180`

仓库只声明了 JetPack/ROS 之外额外需要的轻量依赖：

```bash
python3 -m pip install --user -r requirements.txt
```

以下模型需要自行放置，均已被 `.gitignore` 排除：

| 模型 | 默认位置 | 用途 |
|---|---|---|
| `yolo11n.pt` | `~/Desktop/zhaoxian/models/` | 人体与展品轻量特征 |
| `yolo11n-pose.pt` | `~/Desktop/zhaoxian/models/` | 正面注视与头部目标 |
| `osnet_x0_25_msmt17.onnx` | `~/Desktop/zhaoxian/models/` | 录入者外观锁定 |
| Qwen 多模态模型 | 本地服务管理 | 视觉问答与语义整理 |
| Sherpa-ONNX 模型 | `$XIAOPAI_SHUYU_DIR` | 唤醒、VAD、ASR、声纹与 TTS |

语音运行时默认复用 `~/Desktop/shuyu`；可用环境变量覆盖：

```bash
export XIAOPAI_SHUYU_DIR=/path/to/voice-runtime
```

## 配置

### 展馆与路演

编辑 `museum_config.yaml`：

- `catalog.zones` / `catalog.exhibits`：展区、展品、参考图、介绍词与互动问题；
- `roadshow.roam_phrases`：普通走路吆喝；
- `roadshow.gaze_phrases`：走路时检测到正面注视后的邀请；
- `roadshow.interval_min_seconds` / `interval_max_seconds`：累计行走触发阈值；
- `interest.require_media_consent`：是否必须先取得影像授权；
- `cloud_interest` / `parent_portal` / `cognitive_report`：公开配置默认关闭，需要时再填写自己的服务地址。

添加展品参考图后构建特征索引：

```bash
./build_exhibit_index.sh
```

### 密钥

不要把密钥写入 YAML。程序从环境变量或本地 `.env` 读取，例如：

```bash
export OPENAI_NEXT_API_KEY="your-key"
export PARENT_PORTAL_UPLOAD_TOKEN="your-token"
```

`.env`、令牌文件、数据库和运行记录已被忽略，不会进入 Git。

## 运行

### 无真实运动的一键模式

```bash
cd ~/Desktop/zhaoxian
./run_xiaopai_ai.sh
```

该模式启动常开摄像头、实时画面、语音视觉问答与参观助手。头部和底盘默认不会因为这个入口主动运动。

### 启用头部与现有走路遥控

确认机器人周围无障碍、急停可用、电机反馈正常后：

```bash
./run_xiaopai_ai_motion.sh
```

此入口只启用现有控制链路，不会让机器人自动迈步。行走仍由网页或手柄控制；控制包失联会自动停车。

### 摄像头与单模块调试

```bash
./run_camera_only.sh
./run_camera_preview.sh
./run_museum_assistant.sh
./run_vision_voice_smoke.sh --question "你现在看到了什么？"
```

### 影像授权

```bash
rostopic pub -1 /museum/media_consent std_msgs/String "data: 'granted'"
rostopic pub -1 /museum/media_consent std_msgs/String "data: 'false'"
```

未授权时可以进行端侧兴趣判断，但不会正式保存或上传儿童照片。

## 测试

无需机器人硬件即可运行核心测试：

```bash
python3 -m unittest discover -v -p 'test_*.py'
```

当前测试覆盖跟随控制、安全门、人员录入锁定、展品识别、社交凝视、累计行走吆喝、兴趣证据、记忆检索、退出清理与视觉语音问答生命周期。

## 关键 ROS 话题

| 话题 | 方向 | 说明 |
|---|---|---|
| `/xiaopai/camera/color/compressed` | 输入 | 共享 RGB 压缩画面 |
| `/cmd_vel` | 只读状态/底层输出 | 路演模块只用它累计行走时间 |
| `/cmd_vel_follow` | 输出 | 人体跟随候选速度 |
| `/person_follow/perception` | 输出 | 人物、目标与安全状态 |
| `/museum/speech/request` | 输出 | 主动讲解、提醒与路演吆喝 |
| `/museum/interest_signal` | 输入 | 交流内容、声纹与弱语气证据 |
| `/museum/media_consent` | 输入 | 本次参观影像授权 |
| `/pi_plus_absolute` | 输出 | 头部 yaw / pitch 关节目标 |

## 安全与隐私边界

- 不要绕过运动预检，也不要让两个节点同时直接发布 `/cmd_vel`。
- 首次真实运动测试应架空底盘、降低速度，并安排一人随时急停。
- 正面注视检测是基于姿态关键点的近似判断，不是精确眼动追踪。
- 不通过外貌推断年龄、身份、性格或情绪。
- 儿童照片默认受授权门控；数据库、照片、录音和报告均保存在本地运行目录。
- 统一退出会清空本地参观记忆；已经上传到外部系统的数据需要由对应系统另行管理。

## 项目状态

这是黑客松路演阶段的工程快照，目标是证明“机器人如何在真实空间里持续感知、交流并形成有证据的好奇记忆”。接口和模型路径仍可能随硬件部署调整，欢迎通过 Issue 交流复现问题和改进建议。
