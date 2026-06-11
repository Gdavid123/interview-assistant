# -*- coding: utf-8 -*-
"""
面试实时助手
================

作用：
- 监听“电脑正在播放的声音”（也就是腾讯会议里【面试官】的声音），不监听你的麦克风。
- 因此当【你（面试者）】说话时，程序收不到任何声音，绝不会回答或显示任何东西。
- 面试官说完一句话后，自动转成文字 -> 交给 Claude 生成【口语化、第一人称】的回答 -> 显示在屏幕悬浮窗上。

为什么能区分谁在说话（核心原理）：
- 腾讯会议把【对方/面试官】的声音，从你电脑的【扬声器（音频输出）】播放出来给你听。
- 你【自己】的声音，是进【麦克风（音频输入）】的。
- 本程序用 Windows 的 WASAPI Loopback（系统声音回环）只录制“扬声器正在播放的内容”，
  天然只录到面试官，录不到你自己。你说话时回环里没有声音，所以不会触发。

使用前：
1. pip install -r requirements.txt
2. 设置环境变量 ANTHROPIC_API_KEY（你的 Claude API Key）
   PowerShell:  $env:ANTHROPIC_API_KEY = "sk-ant-..."
3. python interview_assistant.py
4. 把面试官声音保持从【扬声器/耳机】输出（默认就是这样）。

快捷键：Esc 退出；按住悬浮窗可拖动。
"""

import os
import sys
import queue
import threading
import ctypes

import numpy as np

# ============================ 可配置项 ============================

# Claude 模型。默认用最强的 Opus 4.8（口语化回答质量最好）。
# 如果你更在意“答得快”，可以换成更低延迟的：
#   "claude-sonnet-4-6"  （更快，质量也很好）
#   "claude-haiku-4-5"   （最快、最省）
MODEL = "claude-haiku-4-5"

# 本地语音识别模型大小。中文/英文面试建议 "small"。
#   "base"   更快、稍不准
#   "small"  推荐（速度/准确度平衡）
#   "medium" 更准、更慢（机器好可用）
WHISPER_MODEL_SIZE = "tiny"

# 识别计算设备："cpu" 或 "cuda"（有 NVIDIA 显卡且装了 CUDA 才用 cuda）
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"  # cpu 用 int8；cuda 可用 "float16"

# 语言提示：None=自动检测；也可固定为 "zh"（中文）/ "en"（英文）以提速、提准
LANGUAGE = None

# 是否把悬浮窗对“屏幕共享/录屏”隐藏（面试官那边看不到，你自己能看到）。
# 需要 Windows 10 2004+ / Windows 11。极少数显卡驱动下可能不生效。
EXCLUDE_FROM_SCREEN_CAPTURE = True

# 静音判定：面试官说完话后，持续这么久的静音就认为“这句问完了”。
# 越小反应越快、但太小会在面试官自然停顿处被切断（误以为问完了）。
SILENCE_TAIL_MS = 500
# 一句话最短时长（小于这个就当噪音丢弃）
MIN_UTTERANCE_MS = 400
# 一句话最长时长（超过就强制切断，避免面试官长篇大论时迟迟不回答）
MAX_UTTERANCE_MS = 18000
# VAD 灵敏度 0~3，越大越“严格”（越不容易把噪音当人声）
VAD_AGGRESSIVENESS = 2

# 保留最近几轮问答作为上下文（让追问能连贯）。设 0 则每个问题独立回答。
HISTORY_ROUNDS = 3

# ================================================================

SYSTEM_PROMPT = """你是面试者本人的“实时面试答题助手”。我正在参加面试，你听到的是面试官提出的问题，请直接生成【我应该口头说出来的回答】。

要求：
- 用第一人称（“我……”），就像我本人在面对面回答面试官。
- 口语化、自然、像真人说话，不要书面腔，不要列 1234 的条目清单，不要用 Markdown 符号。
- 简洁利落、直接说重点，控制在大约 20~50 秒能说完的长度；问题简单就答短一点，不要凑字数。
- 用【和问题相同的语言】回答（面试官说中文就用中文，说英文就用英文）。
- 如果听到的内容不像一个需要回答的问题（比如只是寒暄、口头语、噪音），就只回复两个字：（跳过）。
- 不要解释你在做什么，直接给出我要说的话。"""

WHISPER_SR = 16000          # Whisper 需要的采样率
FRAME_MS = 20               # VAD 每帧时长
FRAME_SAMPLES = WHISPER_SR * FRAME_MS // 1000  # 320 samples/帧


# ---------------------------------------------------------------
# 语音分句器：喂入 20ms 的 16k 单声道 int16 帧，吐出完整的“一句话”
# ---------------------------------------------------------------
class SpeechSegmenter:
    def __init__(self):
        import webrtcvad
        self.vad = webrtcvad.Vad(VAD_AGGRESSIVENESS)
        self.triggered = False
        self.voiced = []           # 当前正在收集的语音帧
        self.preroll = []          # 语音开始前的少量缓存，防止句首被切掉
        self.preroll_max = 8       # ~160ms
        self.silence_frames = 0
        self.silence_need = SILENCE_TAIL_MS // FRAME_MS
        self.min_frames = MIN_UTTERANCE_MS // FRAME_MS
        self.max_frames = MAX_UTTERANCE_MS // FRAME_MS

    def add_frame(self, frame_i16: np.ndarray):
        """返回一个完整 utterance(np.int16) 或 None。"""
        is_speech = self.vad.is_speech(frame_i16.tobytes(), WHISPER_SR)

        if not self.triggered:
            self.preroll.append(frame_i16)
            if len(self.preroll) > self.preroll_max:
                self.preroll.pop(0)
            if is_speech:
                # 开始一句话
                self.triggered = True
                self.voiced = list(self.preroll)
                self.preroll = []
                self.silence_frames = 0
            return None

        # 已经在收集中
        self.voiced.append(frame_i16)
        if is_speech:
            self.silence_frames = 0
        else:
            self.silence_frames += 1

        too_long = len(self.voiced) >= self.max_frames
        ended = self.silence_frames >= self.silence_need

        if ended or too_long:
            frames = self.voiced
            self.triggered = False
            self.voiced = []
            self.silence_frames = 0
            if len(frames) >= self.min_frames:
                return np.concatenate(frames)
            return None  # 太短，丢弃
        return None


def to_mono_16k(raw_i16: np.ndarray, channels: int, src_rate: int) -> np.ndarray:
    """把采集到的多声道 int16 重采样为 16k 单声道 int16。"""
    if channels > 1:
        raw_i16 = raw_i16.reshape(-1, channels).mean(axis=1)
    mono = raw_i16.astype(np.float32)
    if src_rate != WHISPER_SR and len(mono) > 0:
        n_out = int(round(len(mono) * WHISPER_SR / src_rate))
        if n_out > 0:
            x_old = np.linspace(0, 1, num=len(mono), endpoint=False)
            x_new = np.linspace(0, 1, num=n_out, endpoint=False)
            mono = np.interp(x_new, x_old, mono)
    return np.clip(mono, -32768, 32767).astype(np.int16)


# ---------------------------------------------------------------
# 音频采集线程：从“扬声器回环”读取声音（=面试官的声音）
# ---------------------------------------------------------------
class AudioCapture(threading.Thread):
    def __init__(self, audio_q: queue.Queue, status_cb):
        super().__init__(daemon=True)
        self.audio_q = audio_q
        self.status_cb = status_cb
        self.running = True

    def run(self):
        import pyaudiowpatch as pyaudio
        p = pyaudio.PyAudio()
        try:
            # 找到默认扬声器对应的 loopback 设备
            wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_out = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
            loopback = None
            if default_out.get("isLoopbackDevice"):
                loopback = default_out
            else:
                for dev in p.get_loopback_device_info_generator():
                    if default_out["name"] in dev["name"]:
                        loopback = dev
                        break
            if loopback is None:
                self.status_cb("找不到扬声器回环设备，请确认面试官声音从扬声器/耳机输出。")
                return

            channels = int(loopback["maxInputChannels"])
            src_rate = int(loopback["defaultSampleRate"])
            self.status_cb(f"正在监听面试官声音：{loopback['name']}  ({src_rate}Hz/{channels}ch)")

            chunk = int(src_rate * 0.04)  # 40ms 一块，反应更快
            stream = p.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=src_rate,
                frames_per_buffer=chunk,
                input=True,
                input_device_index=loopback["index"],
            )
            while self.running:
                data = stream.read(chunk, exception_on_overflow=False)
                raw = np.frombuffer(data, dtype=np.int16)
                mono16k = to_mono_16k(raw, channels, src_rate)
                self.audio_q.put(mono16k)
        except Exception as e:
            self.status_cb(f"采集出错：{e}")
        finally:
            try:
                stream.stop_stream(); stream.close()
            except Exception:
                pass
            p.terminate()

    def stop(self):
        self.running = False


# ---------------------------------------------------------------
# 处理线程：分句 -> 语音识别 -> 调用 Claude -> 推送到界面
# ---------------------------------------------------------------
class Processor(threading.Thread):
    def __init__(self, audio_q: queue.Queue, ui_q: queue.Queue, status_cb):
        super().__init__(daemon=True)
        self.audio_q = audio_q
        self.ui_q = ui_q
        self.status_cb = status_cb
        self.running = True
        self.segmenter = SpeechSegmenter()
        self.leftover = np.zeros(0, dtype=np.int16)
        self.history = []  # [{"role":..,"content":..}, ...]

        self.status_cb("正在加载语音识别模型（首次会下载，请稍候）…")
        from faster_whisper import WhisperModel
        self.whisper = WhisperModel(
            WHISPER_MODEL_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE,
            cpu_threads=os.cpu_count() or 4,  # 多线程加速识别
        )

        import anthropic
        self.client = anthropic.Anthropic()  # 从环境变量 ANTHROPIC_API_KEY 读取
        self.status_cb("准备就绪，等待面试官提问…")

    def run(self):
        while self.running:
            try:
                mono = self.audio_q.get(timeout=0.5)
            except queue.Empty:
                continue
            self.leftover = np.concatenate([self.leftover, mono])
            # 按 20ms 帧喂给分句器
            while len(self.leftover) >= FRAME_SAMPLES:
                frame = self.leftover[:FRAME_SAMPLES]
                self.leftover = self.leftover[FRAME_SAMPLES:]
                utt = self.segmenter.add_frame(frame)
                if utt is not None:
                    self.handle_utterance(utt)

    def handle_utterance(self, utt_i16: np.ndarray):
        audio_f32 = utt_i16.astype(np.float32) / 32768.0
        # 我们自己已经做过 VAD 分句，这里关掉内层 vad_filter，省一道处理、更快
        segments, info = self.whisper.transcribe(
            audio_f32, language=LANGUAGE, vad_filter=False, beam_size=1
        )
        text = "".join(seg.text for seg in segments).strip()
        if not text or len(text) < 2:
            return
        # 过滤掉几乎没有有效字符的“噪音转写”
        if not any(ch.isalnum() for ch in text):
            return

        self.ui_q.put(("question", text))
        self.answer_with_claude(text)

    def answer_with_claude(self, question: str):
        messages = list(self.history)
        messages.append({"role": "user", "content": question})

        self.ui_q.put(("answer_start", None))
        answer_parts = []
        try:
            with self.client.messages.stream(
                model=MODEL,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                messages=messages,
            ) as stream:
                for delta in stream.text_stream:
                    answer_parts.append(delta)
                    self.ui_q.put(("answer_delta", delta))
        except Exception as e:
            self.ui_q.put(("answer_delta", f"\n[调用 Claude 出错：{e}]"))
            return

        answer = "".join(answer_parts).strip()
        # 维护上下文（截断到最近 HISTORY_ROUNDS 轮）
        if HISTORY_ROUNDS > 0 and answer and answer != "（跳过）":
            self.history.append({"role": "user", "content": question})
            self.history.append({"role": "assistant", "content": answer})
            self.history = self.history[-HISTORY_ROUNDS * 2:]

    def stop(self):
        self.running = False


# ---------------------------------------------------------------
# 悬浮窗界面（始终置顶、半透明、可拖动、对屏幕共享隐藏）
# ---------------------------------------------------------------
class OverlayUI:
    def __init__(self, ui_q: queue.Queue):
        import tkinter as tk
        import tkinter.font as tkfont
        self.tk = tk
        self.ui_q = ui_q

        self.root = tk.Tk()
        self.root.title("面试助手")
        self.root.overrideredirect(True)          # 无边框
        self.root.attributes("-topmost", True)    # 始终置顶
        self.root.attributes("-alpha", 0.93)       # 半透明
        self.root.configure(bg="#1e1e1e")

        sw = self.root.winfo_screenwidth()
        self._w, self._h = 680, 600
        x = sw - self._w - 30
        self.root.geometry(f"{self._w}x{self._h}+{x}+40")
        self.root.minsize(360, 240)

        self.font_size = 14
        self.base_font = tkfont.Font(family="Microsoft YaHei", size=self.font_size)
        self.q_font = tkfont.Font(family="Microsoft YaHei", size=self.font_size, weight="bold")

        self.first_entry = True
        self._maxed = False
        self._restore_geo = None
        self.on_quit = None

        # ---- 顶部条（可拖动 + 按钮）----
        bar = tk.Frame(self.root, bg="#333333")
        bar.pack(fill="x")
        title = tk.Label(bar, text="  面试助手（只听面试官 · 可拖动）",
                         bg="#333333", fg="#bbbbbb", font=("Microsoft YaHei", 9))
        title.pack(side="left", pady=3)

        def mkbtn(txt, cmd, w=3):
            return tk.Button(bar, text=txt, command=cmd, bg="#333333", fg="#dddddd",
                             bd=0, width=w, activebackground="#555555",
                             activeforeground="#ffffff", font=("Microsoft YaHei", 10))
        mkbtn("✕", self.quit, 3).pack(side="right")
        mkbtn("▢", self.toggle_max, 3).pack(side="right")     # 最大化/还原
        mkbtn("清空", self.clear, 5).pack(side="right")
        mkbtn("字号+", lambda: self._font(+1), 6).pack(side="right")
        mkbtn("字号-", lambda: self._font(-1), 6).pack(side="right")

        # ---- 状态栏 ----
        self.status = tk.Label(self.root, text="启动中…", bg="#1e1e1e", fg="#888888",
                               anchor="w", font=("Microsoft YaHei", 9))
        self.status.pack(fill="x", padx=10, pady=(4, 0))

        # ---- 文本记录区（累积所有问答 + 滚动条）----
        wrap = tk.Frame(self.root, bg="#1e1e1e")
        wrap.pack(fill="both", expand=True, padx=6, pady=(2, 6))
        sb = tk.Scrollbar(wrap)
        sb.pack(side="right", fill="y")
        self.text = tk.Text(wrap, bg="#1e1e1e", fg="#f0f0f0", bd=0, wrap="word",
                            font=self.base_font, padx=8, pady=4,
                            yscrollcommand=sb.set, insertbackground="#1e1e1e")
        self.text.pack(side="left", fill="both", expand=True)
        sb.config(command=self.text.yview)
        self.text.tag_configure("q", foreground="#6db3f2", font=self.q_font)
        self.text.tag_configure("a", foreground="#f0f0f0")
        self.text.tag_configure("sep", foreground="#555555")
        self.text.configure(state="disabled")

        # ---- 右下角缩放手柄 ----
        grip = tk.Label(self.root, text="◢", bg="#333333", fg="#999999",
                        cursor="bottom_right_corner", font=("Microsoft YaHei", 11))
        grip.place(relx=1.0, rely=1.0, anchor="se")
        grip.bind("<Button-1>", self._start_resize)
        grip.bind("<B1-Motion>", self._do_resize)

        # 拖动（顶部条 + 状态栏）
        for widget in (bar, title, self.status):
            widget.bind("<Button-1>", self._start_move)
            widget.bind("<B1-Motion>", self._on_move)
        self.root.bind("<Escape>", lambda e: self.quit())

        if EXCLUDE_FROM_SCREEN_CAPTURE:
            self.root.after(300, self._exclude_from_capture)
        self.root.after(50, self._poll)

    # 让窗口在屏幕共享/录屏里不可见（你自己仍能看到）
    def _exclude_from_capture(self):
        try:
            WDA_EXCLUDEFROMCAPTURE = 0x00000011
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            if not hwnd:
                hwnd = self.root.winfo_id()
            ok = ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
            if ok:
                self.set_status("已对屏幕共享隐藏（面试官看不到本窗口）")
        except Exception:
            pass

    # ---- 拖动 ----
    def _start_move(self, e):
        self._mx, self._my = e.x, e.y

    def _on_move(self, e):
        x = self.root.winfo_x() + e.x - self._mx
        y = self.root.winfo_y() + e.y - self._my
        self.root.geometry(f"+{x}+{y}")

    # ---- 缩放 ----
    def _start_resize(self, e):
        self._rx, self._ry = e.x_root, e.y_root
        self._rw, self._rh = self.root.winfo_width(), self.root.winfo_height()

    def _do_resize(self, e):
        nw = max(360, self._rw + (e.x_root - self._rx))
        nh = max(240, self._rh + (e.y_root - self._ry))
        self.root.geometry(f"{nw}x{nh}")

    def toggle_max(self):
        if not self._maxed:
            self._restore_geo = self.root.geometry()
            sw = self.root.winfo_screenwidth()
            sh = self.root.winfo_screenheight()
            self.root.geometry(f"{sw - 80}x{sh - 80}+40+20")
            self._maxed = True
        else:
            if self._restore_geo:
                self.root.geometry(self._restore_geo)
            self._maxed = False

    # ---- 字号 ----
    def _font(self, delta):
        self.font_size = max(9, min(48, self.font_size + delta))
        self.base_font.configure(size=self.font_size)
        self.q_font.configure(size=self.font_size)

    def set_status(self, text):
        self.status.configure(text=text)

    def clear(self):
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.configure(state="disabled")
        self.first_entry = True

    def _at_bottom(self):
        try:
            return self.text.yview()[1] >= 0.999
        except Exception:
            return True

    def _append(self, text, tag):
        was_bottom = self._at_bottom()
        self.text.configure(state="normal")
        self.text.insert("end", text, tag)
        self.text.configure(state="disabled")
        if was_bottom:                 # 只有在已经看最新内容时才自动滚到底，
            self.text.see("end")       # 你往上翻看旧回答时不会被强行拉回去

    def _append_question(self, q):
        if not self.first_entry:
            self._append("\n──────────────────────────\n", "sep")
        self.first_entry = False
        self._append("🎤 面试官：" + q + "\n", "q")

    def _poll(self):
        try:
            while True:
                kind, payload = self.ui_q.get_nowait()
                if kind == "status":
                    self.set_status(payload)
                elif kind == "question":
                    self._append_question(payload)
                elif kind == "answer_start":
                    pass               # 不清空，回答直接追加到问题下方
                elif kind == "answer_delta":
                    self._append(payload, "a")
        except queue.Empty:
            pass
        self.root.after(50, self._poll)

    def quit(self):
        if self.on_quit:
            self.on_quit()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("错误：请先设置环境变量 ANTHROPIC_API_KEY（你的 Claude API Key）。")
        print('PowerShell 示例：  $env:ANTHROPIC_API_KEY = "sk-ant-..."')
        sys.exit(1)

    audio_q = queue.Queue()
    ui_q = queue.Queue()

    ui = OverlayUI(ui_q)

    def status_cb(text):
        ui_q.put(("status", text))

    # 处理线程会加载模型，放后台启动，避免界面卡住
    processor = None
    capture = None

    def start_workers():
        nonlocal processor, capture
        try:
            processor = Processor(audio_q, ui_q, status_cb)
            processor.start()
            capture = AudioCapture(audio_q, status_cb)
            capture.start()
        except Exception as e:
            status_cb(f"启动失败：{e}")

    def on_quit():
        if capture:
            capture.stop()
        if processor:
            processor.stop()

    ui.on_quit = on_quit
    threading.Thread(target=start_workers, daemon=True).start()
    ui.run()


if __name__ == "__main__":
    main()
