# -*- coding: utf-8 -*-
"""从已入库的演示视频生成关键帧拼图与 GIF 动图（供 README 嵌入）。

数据来源：results/vla_demo/*/demo.mp4（真实闭环 rollout）。
输出：
  results/vla_demo/demo_keyframes.png  6 段 × 首/中/末帧拼图
  results/vla_demo/basic_demo.gif      基础演示循环动图
不改动任何已有视频与 meta。
"""

import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/data/wzh/robot/vla-world-model-lab")
DEMO = ROOT / "results/vla_demo"
SUMMARY = DEMO / "demo_suite_summary.json"
FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"


def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def extract_frames(video: Path, count: int, out: Path):
    """用 ffmpeg 等间隔抽取 count 帧，写入 out/frame_XX.png。"""
    out.mkdir(parents=True, exist_ok=True)
    # 用 fps 过滤取帧：先探测总帧数，再按间隔取
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "default=nw=1:nk=1",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    nb = probe.stdout.strip()
    dur = None
    try:
        nb = int(nb)
    except Exception:
        nb = 0
    # 直接按时间戳取帧，避免依赖 nb_frames
    # 读取 meta 里的 duration_s
    meta = video.parent / "demo_meta.json"
    if meta.exists():
        d = json.load(open(meta, encoding="utf-8"))
        dur = float(d.get("duration_s", 0))
    if not dur:
        r = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(video),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            dur = float(r.stdout.strip())
        except Exception:
            dur = 3.0
    ts = [dur * f for f in (0.02, 0.5, 0.95)]
    for i, t in enumerate(ts):
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-ss",
                f"{t:.3f}",
                "-i",
                str(video),
                "-frames:v",
                "1",
                str(out / f"frame_{i}.png"),
            ],
            check=False,
        )


def main():
    data = json.load(open(SUMMARY, encoding="utf-8"))
    clips = data["clips"]
    cell_w, cell_h = 320, 240
    label_h = 46
    cols = 3
    rows = len(clips)
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h)), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    f_small = font(16)
    f_tiny = font(13)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for r, clip in enumerate(clips):
            video = DEMO / clip["tag"] / "demo.mp4"
            if not video.exists():
                print("MISSING", video)
                continue
            fdir = td / clip["tag"]
            extract_frames(video, 3, fdir)
            y0 = r * (cell_h + label_h)
            for c in range(cols):
                fp = fdir / f"frame_{c}.png"
                if fp.exists():
                    im = Image.open(fp).convert("RGB").resize((cell_w, cell_h))
                    canvas.paste(im, (c * cell_w, y0))
            label = clip["instruction_zh"]
            dist = f"{clip['dist_start']:.3f} → {clip['dist_end']:.3f} m"
            draw.rectangle(
                [0, y0 + cell_h, cols * cell_w, y0 + cell_h + label_h],
                fill=(32, 32, 38),
            )
            draw.text((10, y0 + cell_h + 4), label, fill=(240, 240, 240), font=f_small)
            draw.text((10, y0 + cell_h + 26), dist, fill=(150, 220, 160), font=f_tiny)
            draw.text(
                (cols * cell_w - 90, y0 + cell_h + 8),
                "成功",
                fill=(120, 230, 140),
                font=f_small,
            )

    out_png = DEMO / "demo_keyframes.png"
    canvas.save(out_png)
    print("SAVED", out_png, canvas.size)

    # 基础演示转 GIF（循环动图）
    basic = DEMO / "basic_instruction_0_037" / "demo.mp4"
    out_gif = DEMO / "basic_demo.gif"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(basic),
            "-vf",
            "fps=10,scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
            "-loop",
            "0",
            str(out_gif),
        ],
        check=False,
    )
    print("SAVED", out_gif)


if __name__ == "__main__":
    main()
