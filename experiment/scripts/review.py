"""Run a NEW five-image task locally. Does not read scoring keys or development results except saved parameters."""

import argparse, contextlib, subprocess, os, re, time, socket, tempfile, uuid, hashlib, platform, json
from pathlib import Path
from PIL import Image
import qapi
from qapi import D, API, photo, whole
from engine import evaluate
from decision import details, KEYS, decide, raw
from dashboard import display
from pass1 import locate
from consensus import audit


def guard(a, check, coord, nsentences):
    # Retain the raw location decision, but abstain from any policy claim on weak evidence.
    a["raw_simulation"] = a["simulation"]
    why = []
    if not check["agreed_choice"] or check["agreed_choice"] != a["choice"]:
        why.append("no_agreement")
    if check["needs_more_evidence"]:
        why.append("weak_box_support")
    if nsentences != 2:
        why.append("text_unpaired")
    if coord:
        why.append("coordinate_text")
    a["quality_flags"] = why
    if why:
        a["simulation"] = {
            k: dict(v, status="REVIEW", reason="insufficient_or_conflicting_evidence")
            for k, v in a["simulation"].items()
        }
    return dict(
        agreed=check["agreed_choice"],
        support=[u["supported"] for u in check["regions"]],
        flags=why,
    )


@contextlib.contextmanager
def model(existing=False):
    p = None
    original = qapi.API
    try:
        if not existing:
            rt = D / "runtime"
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            qapi.API = f"http://127.0.0.1:{port}"
            cmd = [
                str(rt / "cuda/llama-server.exe"),
                "-m",
                "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
                "--mmproj",
                "mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
                "-c",
                "1536",
                "-np",
                "1",
                "-b",
                "512",
                "-ub",
                "256",
                "-t",
                "6",
                "-ngl",
                "24",
                "-fa",
                "on",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-webui",
                "--alias",
                "qwen25vl",
                "--image-min-tokens",
                "48",
                "--image-max-tokens",
                "320",
            ]
            with (rt / "local_inference.log").open("wb") as f:
                p = subprocess.Popen(
                    cmd,
                    cwd=rt,
                    stdin=subprocess.DEVNULL,
                    stdout=f,
                    stderr=f,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        for _ in range(100):
            if p and p.poll() is not None:
                raise RuntimeError("模型未启动，请查看 runtime/local_inference.log。")
            try:
                if (
                    qapi.sess.get(qapi.API + "/health", timeout=3).json().get("status")
                    == "ok"
                ):
                    if (
                        qapi.sess.get(qapi.API + "/v1/models", timeout=4).json()[
                            "data"
                        ][0]["id"]
                        == "qwen25vl"
                    ):
                        break
            except Exception:
                pass
            time.sleep(0.7)
        else:
            raise RuntimeError("未检测到指定的本机模型。")
        yield
    finally:
        qapi.API = original
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(8)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(5)


def run(paths, text, rule="missing", existing=False, target=None):
    if len(paths) != 5 or not 1 <= len(text.strip()) <= 320:
        raise ValueError("请选择五张图，并填写 1 至 320 字说明。")
    if "<|" in text or "|>" in text:
        raise ValueError("请去掉说明中的模型控制符。")
    files = [Path(p).resolve(strict=True) for p in paths]
    if len(set(files)) < 5:
        raise ValueError("待审图及四幅参照应为五个不同文件。")
    hashes = []
    for i, p in enumerate(files):
        if not p.is_file() or p.stat().st_size > 12000000:
            raise ValueError("请使用不超过 12 MB 的单张影像。")
        side = 800 if i else 576
        with Image.open(p) as im:
            if im.size != (side, side) or im.format not in ("PNG", "JPEG"):
                raise ValueError(
                    f"{p.name} 应是 {side} × {side} 像素、北向上的 PNG 或 JPEG。"
                )
            im.verify()
        with Image.open(p) as im:
            if im.getexif().get(274, 1) != 1:
                raise ValueError("请先将影像方向标准化后重试。")
            im.load()
        hashes.append(hashlib.sha256(p.read_bytes()).hexdigest())
    if len(set(hashes)) < 5:
        raise ValueError("检测到重复影像。")
    event = uuid.uuid4().hex[:16]
    x = dict(
        event_id=event,
        query=str(files[0]),
        candidates=dict(zip(KEYS, map(str, files[1:]))),
        text=text.strip(),
        C_text="",
    )
    cfg = json.loads((D / "results/config.json").read_text(encoding="utf8"))
    q = photo(x["query"])
    refs = {k: photo(p) for k, p in x["candidates"].items()}
    with model(existing):
        g = locate(q, x["text"])
        base = whole(q, refs, x["text"])
        r = evaluate(x, g)
    a = details(x, r, "fusion", cfg["parameters"]["fusion"])
    single = decide(raw(r, "single"), cfg["parameters"]["single"])
    sentences = list(re.finditer("[^。！？!?]+[。！？!?]?", x["text"]))
    clues = []
    for j, b in enumerate(a["queries"]):
        span = sentences[j].span() if j < len(sentences) else (0, 0)
        clues.append(
            dict(
                **b,
                span=span,
                original_sentence=x["text"][slice(*span)] or "未提供对应原句",
            )
        )
    coord = bool(
        re.search(
            r"(?i)EPSG\s*[:：]|[XY]\s*[=＝]\s*\d|经度|纬度|[0-9]+\.[0-9]+[°º]", text
        )
    )
    check = audit(x, r, cfg["parameters"]["fusion"])
    extra = guard(a, check, coord, len(sentences))
    selected = a["simulation"].get(rule, dict(status="REVIEW", reason="missing_rule"))
    report = dict(
        event_id=event,
        extra=extra,
        output=a,
        clues=clues,
        rule=rule,
        selected=selected,
        formal=False,
        requires_confirmation=True,
        input_hashes=hashes,
        baselines=dict(
            whole=base["response"],
            single=single["choice"],
            explicit_coordinate_in_text=coord,
        ),
    )
    dest = Path(target) if target else D / "新样例结果" / event
    dest.mkdir(exist_ok=False, parents=True)
    (dest / "result.json").write_text(
        json.dumps(
            dict(review=report, whole=base, ground=g, pairs=r, machine_check=check),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )
    display([report], {event: x}, dest / "review.html")
    return dest / "review.html"


def gui():
    from tkinter import Tk, ttk, Text, filedialog, messagebox, StringVar
    import threading, queue

    win = Tk()
    win.title("航片审查    |    本地开发原型")
    win.geometry("690x530")
    box = ttk.Frame(win, padding=22)
    box.pack(fill="both", expand=True)
    ttk.Label(box, text="新样例审查", font=("Microsoft YaHei", 16, "bold")).pack(
        anchor="w"
    )
    ttk.Label(
        box,
        text="仅供北向上、0.625 米/像素的模拟航片。首次启动模型需要加载约 5.5 GB 权重。",
    ).pack(anchor="w", pady=6)
    files = [""] * 5

    def choose(i, v):
        name = filedialog.askopenfilename(filetypes=[("航片", "*.jpg *.jpeg *.png")])
        if name:
            files[i] = name
            v.set(Path(name).name)

    for i, n in enumerate(
        ["待审图  576 × 576"] + ["候选 " + k + "  800 × 800" for k in KEYS]
    ):
        row = ttk.Frame(box)
        row.pack(fill="x", pady=2)
        v = StringVar(value="尚未选择")
        ttk.Button(row, text=n, width=24, command=lambda j=i, w=v: choose(j, w)).pack(
            side="left"
        )
        ttk.Label(row, textvariable=v).pack(side="left", padx=12)
    ttk.Label(box, text="图上可见的地物与方位说明（建议用两句话，以句号分隔）").pack(
        anchor="w", pady=6
    )
    tx = Text(box, height=3, font=("Microsoft YaHei", 11))
    tx.pack(fill="x")
    policy = ttk.Combobox(
        box,
        values=["规则缺失，保留未决", "SIM-P1  允许至 1 公里", "SIM-S1  允许至 500 米"],
        state="readonly",
    )
    policy.current(0)
    policy.pack(fill="x", pady=9)
    st = StringVar(value="只在本机运行。模拟结论不具备业务放行效力。")
    q = queue.Queue()

    def wait():
        try:
            res = q.get_nowait()
        except queue.Empty:
            win.after(300, wait)
            return
        btn.configure(state="normal")
        win.protocol("WM_DELETE_WINDOW", win.destroy)
        if isinstance(res, Exception):
            st.set("本次未完成。")
            messagebox.showerror("未完成", str(res))
        else:
            st.set("报告已保存到新样例结果目录。")
            os.startfile(str(res))

    def launch():
        args = (
            files[:],
            tx.get("1.0", "end").strip(),
            ["missing", "SIM-P1", "SIM-S1"][policy.current()],
        )

        def worker():
            try:
                q.put(run(*args))
            except Exception as ex:
                q.put(ex)

        btn.configure(state="disabled")
        win.protocol(
            "WM_DELETE_WINDOW",
            lambda: st.set("请等本轮结束，程序会自动卸载自己的模型进程。"),
        )
        st.set("正在检查输入并运行本机模型…")
        threading.Thread(target=worker).start()
        win.after(300, wait)

    btn = ttk.Button(box, text="分析并生成本机报告", command=launch)
    btn.pack(fill="x", pady=3)
    ttk.Label(box, textvariable=st).pack(anchor="w", pady=6)
    win.mainloop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", nargs=5)
    ap.add_argument("--text", default="")
    ap.add_argument(
        "--rule", choices=["SIM-P1", "SIM-S1", "missing"], default="missing"
    )
    ap.add_argument("--existing", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.images:
        print(run(args.images, args.text, args.rule, args.existing, args.out))
    else:
        gui()
