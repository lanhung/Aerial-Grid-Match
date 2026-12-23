"""Native BF16 inference using a local Qwen2.5-VL checkpoint."""

import json
import math
import re

import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


def say(*a):
    print(*a, flush=True)


def jline(o):
    return json.dumps(o, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def img(p):
    with Image.open(p) as f:
        return ImageOps.autocontrast(f.convert("RGB"), cutoff=1)


def board(seq, n=3, px=168):
    w = Image.new("RGB", (n * px, math.ceil(len(seq) / n) * px), "white")
    draw = ImageDraw.Draw(w)
    for i, (im, name) in enumerate(seq):
        x = i % n * px
        y = i // n * px
        w.paste(im.resize((px - 2, px - 2), Image.Resampling.LANCZOS), (x + 1, y + 1))
        draw.rectangle([x, y, x + 21, y + 21], "black")
        draw.text((x + 3, y), name, font=font, fill="white")
    return w


def chat(prompt):
    return proc.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
        tokenize=False,
        add_generation_prompt=True,
    )


def enc(ims, txt):
    return proc(text=list(map(chat, txt)), images=ims, padding=True, return_tensors="pt").to("cuda")


def load(model_dir):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required.")
    global model, proc, font
    torch.set_num_threads(3)
    torch.manual_seed(23)
    torch.backends.cuda.matmul.allow_tf32 = False
    proc = AutoProcessor.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    proc.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
    ).eval()
    font = ImageFont.load_default(size=18)
    say("loaded", torch.cuda.get_device_name(), round(torch.cuda.memory_allocated() / 2**30, 3), "GiB")


def groundprompt(x):
    return (
        "北向上航片，尺寸448×448像素。"
        + x["text"]
        + ' 请在第一句中选一个最显著、可独立匹配的地物，在第二句中另选一个地物。各标出一个紧贴单个目标的局部框，不能框整图。用0至447的像素坐标，按句子顺序只返回两个JSON对象构成的数组，每项格式为{"bbox_2d":[x1,y1,x2,y2],"label":"地物名"}。'
    )


def extract(text):
    results = []
    for obj in re.findall(r"\{[^{}]*\}", text):
        try:
            x = json.loads(obj)
            box = x["bbox_2d"]
            label = x["label"]
        except Exception:
            continue
        if (
            type(box) != list
            or len(box) != 4
            or not all(isinstance(a, (float, int)) for a in box)
            or type(label) != str
        ):
            continue
        a, b, c, d = box
        ok = (
            0 <= a < c <= 448
            and 0 <= b < d <= 448
            and min(c - a, d - b) >= 14
            and (c - a) * (d - b) <= 0.55 * 448 * 448
            and 0 < len(label.strip()) <= 50
        )
        results.append({"box": [round(t * 576 / 448) for t in box], "label": label, "valid": ok})
    return results[:2]


def gen(xs, ims, count=100):
    data = enc(ims, [groundprompt(x) for x in xs])
    ids = model.generate(**data, do_sample=False, max_new_tokens=count, use_cache=True)
    return proc.batch_decode(
        ids[:, data.input_ids.shape[1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )


def query(sentence):
    return (
        "请定位航拍图中的地物。描述：“"
        + sentence
        + "”。仅选一个具体地物，在该地物的中心、转折或交汇处标出一个点。图像宽高均为448像素，左上角为原点。用中文从描述中提取地物名称。只输出一个JSON对象，包含point_2d和label两个字段。"
    )


def ask(tasks, ims, n=65):
    b = enc(ims, [query(s) for s in tasks])
    full = model.generate(**b, do_sample=False, max_new_tokens=n, use_cache=True)
    return proc.batch_decode(
        full[:, b.input_ids.shape[1] :], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
