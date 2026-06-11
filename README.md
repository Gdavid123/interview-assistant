# 面试实时助手

监听腾讯会议里**面试官**的声音，自动把问题转成文字，调用 Claude 生成**口语化的第一人称回答**，显示在屏幕悬浮窗上。**你（面试者）说话时不会有任何反应。**

## 它是怎么做到“只听面试官、不听我自己”的？

- 腾讯会议把**对方（面试官）**的声音，从你电脑的**扬声器/耳机**播出来给你听。
- 你**自己**的声音，是进**麦克风**的。
- 本程序用 Windows 的 **WASAPI Loopback（系统声音回环录制）**，只录制“扬声器正在播放的内容” → 天然只录到面试官，录不到你自己。
- 你说话时，回环里没有声音，所以程序**完全不会触发**，不显示也不回答。

> 不需要做任何“区分谁在说话”的复杂处理——从音频来源上就分开了。

## 安装

```powershell
pip install -r requirements.txt
```

如果 `PyAudioWPatch` 安装报错，先升级 pip：`python -m pip install -U pip`。

## 设置 Claude API Key

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-你的key"
```

（想永久设置：系统设置 → 环境变量，新增 `ANTHROPIC_API_KEY`。）

## 运行

```powershell
python interview_assistant.py
```

- 首次运行会**自动下载语音识别模型**（约几百 MB），请耐心等“准备就绪”。
- 右上角出现悬浮窗，面试官一说完话，问题和回答就会出现。

## 快捷键 / 操作

- `Esc` 或点窗口右上角 `✕`：退出
- 按住窗口顶部灰条：拖动位置

## 重要：别被面试官看到这个窗口

程序默认开启了 `SetWindowDisplayAffinity`，会让悬浮窗**对屏幕共享/录屏隐藏**——即使你共享整个屏幕，面试官那边也看不到它（你自己能看到）。

更稳妥的做法（双保险）：
- 把悬浮窗拖到**第二个显示器**上，只共享主屏；或
- 用**手机/平板**看（把回答转发出去），电脑屏幕干干净净。

## 调参（打开 `interview_assistant.py` 顶部）

| 配置 | 说明 |
|---|---|
| `MODEL` | 默认 `claude-opus-4-8`（回答质量最好）。想更快可换 `claude-sonnet-4-6` 或 `claude-haiku-4-5`。 |
| `WHISPER_MODEL_SIZE` | `base`(快) / `small`(推荐) / `medium`(准但慢)。 |
| `LANGUAGE` | `None` 自动检测；中文面试可固定 `"zh"` 提速提准。 |
| `SILENCE_TAIL_MS` | 面试官停顿多久算“说完”。觉得太早抢答就调大。 |
| `HISTORY_ROUNDS` | 保留几轮上下文让追问连贯，`0` = 每题独立。 |
| `EXCLUDE_FROM_SCREEN_CAPTURE` | 是否对屏幕共享隐藏窗口。 |

## 常见问题

- **没反应 / 收不到声音**：确认面试官声音是从**扬声器或耳机**输出的（默认就是）。如果你用了虚拟声卡或把输出设备改了，确保“默认播放设备”正确。
- **抢答太快或太慢**：调 `SILENCE_TAIL_MS`。
- **识别不准**：把 `WHISPER_MODEL_SIZE` 调到 `medium`，或把 `LANGUAGE` 固定成面试语言。
- **延迟高**：`MODEL` 换 `claude-haiku-4-5`，`WHISPER_MODEL_SIZE` 用 `base`。
