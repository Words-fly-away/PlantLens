#!/usr/bin/env python3
"""训练完成后的一条龙：取产物 → 上模型 → 重启 → 真机验收 → 汇总。

为什么写成脚本：这四步之间任何一步手滑（传错文件、忘了重启、测错端口）都会让
证据文档里的数字失真。脚本把「顺序」和「口径」钉死，出错直接停。

前置：~/.kaggle 已认证、云主机可用密钥登录、本地 venv 有 onnxruntime/PIL。

用法：
  $env:PLANTLENS_PW='...'          # 只在需要 sudo 重启时用
  python pipeline/post_train.py --host 134.175.113.128
  python pipeline/post_train.py --skip-fetch      # 产物已下载
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / "venv" / "Scripts" / "python.exe"
KAGGLE = ROOT / "venv" / "Scripts" / "kaggle.exe"
KERNEL_ID = "goodyi/plantlens-train-cpu"
KEY = ROOT / "ssh" / "plantlens_key"
LOGS = ROOT / "logs"


def sh(args: list[str], **kw) -> subprocess.CompletedProcess:
    print("$", " ".join(str(a) for a in args), flush=True)
    return subprocess.run(args, capture_output=True, text=True, **kw)


def fetch_outputs() -> Path:
    out = ROOT / "outputs" / "kaggle"
    out.mkdir(parents=True, exist_ok=True)
    p = sh([str(KAGGLE), "kernels", "output", KERNEL_ID, "-p", str(out)])
    print(p.stdout[-800:] or "", p.stderr[-400:] or "")
    return out


def find_outputs(base: Path) -> tuple[Path, Path, Path, Path]:
    """在下载目录里找 metrics.json / quant_report.json / int8 / fp32。"""
    def find(name: str, pattern: str) -> Path | None:
        hits = list(base.rglob(pattern))
        return hits[0] if hits else None

    metrics = find("metrics.json", "metrics.json")
    quant = find("quant_report.json", "quant_report.json")
    int8 = find("int8", "*int8*.onnx")
    fp32 = find("fp32", "*fp32*.onnx")
    missing = [n for n, v in (("metrics.json", metrics), ("quant_report.json", quant),
                              ("int8 onnx", int8), ("fp32 onnx", fp32)) if v is None]
    if missing:
        raise SystemExit(f"产物不全，缺：{', '.join(missing)}（去 Kaggle Output 页看看）")
    return metrics, quant, int8, fp32


def ssh_connect(host: str) -> paramiko.SSHClient:
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(host, 22, username="ubuntu", key_filename=str(KEY), timeout=20,
                allow_agent=False, look_for_keys=False)
    return cli


def run_remote(cli: paramiko.SSHClient, cmd: str, timeout: int = 900) -> tuple[int, str]:
    chan = cli.get_transport().open_session()
    chan.settimeout(timeout)
    chan.exec_command(cmd)
    out = []
    while True:
        if chan.recv_ready():
            out.append(chan.recv(8192).decode("utf-8", "replace"))
        if chan.recv_stderr_ready():
            out.append(chan.recv_stderr(8192).decode("utf-8", "replace"))
        if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
            break
    return chan.recv_exit_status(), "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="134.175.113.128")
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--concurrency", default="5,20")
    ap.add_argument("--duration", type=int, default=60)
    args = ap.parse_args()

    pw = os.environ.get("PLANTLENS_PW", "")
    LOGS.mkdir(parents=True, exist_ok=True)

    base = ROOT / "outputs" / "kaggle" if args.skip_fetch else fetch_outputs()
    metrics_p, quant_p, int8_p, fp32_p = find_outputs(base)
    metrics = json.loads(metrics_p.read_text(encoding="utf-8"))
    quant = json.loads(quant_p.read_text(encoding="utf-8"))
    print(f"[指标] best val_top1={metrics['best']['val_top1']} top5={metrics['best']['val_top5']} "
          f"epoch={metrics['best']['epoch']} smoke={metrics.get('smoke')}")
    print(f"[量化] sizes={quant['sizes_mb']} drop={quant['top1_drop_pp']}pp acceptance={quant['acceptance']}")

    cli = ssh_connect(args.host)
    sftp = cli.open_sftp()
    for local in (int8_p, fp32_p):
        remote = f"/tmp/{local.name}"
        sftp.put(str(local), remote)
        print(f"[上传] {local.name} -> {remote} ({local.stat().st_size/1e6:.2f} MB)")

    # 压测用图（5 张，混着上，避免缓存假象）
    bench_local = ROOT / "bench" / "images"
    bench_local.mkdir(parents=True, exist_ok=True)
    if len(list(bench_local.glob('*.jpg'))) < 5:
        rows = [l for l in (ROOT / "data" / "splits" / "test.csv").read_text(encoding="utf-8").splitlines()[1:] if l]
        for line in random.Random(7).sample(rows, 5):
            src = ROOT / line.split(",")[0]
            shutil.copy(src, bench_local / src.name)
    for img in sorted(bench_local.glob("*.jpg")):
        sftp.put(str(img), f"/tmp/{img.name}")
    sftp.close()

    sudo = f"echo '{pw}' | sudo -S -p ''" if pw else "sudo"
    cmd = (f"{sudo} bash -lc 'mkdir -p /opt/plantlens/api/model /opt/plantlens/bench/images && "
           f"cp /tmp/*.onnx /opt/plantlens/api/model/ && cp /tmp/*.jpg /opt/plantlens/bench/images/ 2>/dev/null; "
           f"chown -R plantlens:plantlens /opt/plantlens/api/model; systemctl restart plantlens-api; sleep 3; "
           f"systemctl is-active plantlens-api; curl -s http://127.0.0.1:8000/health'")
    rc, out = run_remote(cli, cmd, timeout=180)
    print("[部署] " + out.strip()[:600])
    health_ok = '"status":"ok"' in out

    # 真机压测
    bench = {}
    for c in [int(x) for x in args.concurrency.split(",") if x.strip()]:
        cmd = (f"{sudo} bash -lc 'cd /opt/plantlens && "
               f"PID=$(pgrep -f \"uvicorn main:app\" | head -1); "
               f"/opt/plantlens/venv/bin/python bench/loadtest.py -c {c} -d {args.duration} "
               f"--url http://127.0.0.1:8000 --images bench/images --pid $PID "
               f"--json /tmp/loadtest_c{c}.json'")
        rc, out = run_remote(cli, cmd, timeout=args.duration + 240)
        Path(LOGS / f"loadtest_c{c}.txt").write_text(out, encoding="utf-8")
        try:
            bench[c] = json.loads(out[out.index("{"): out.rindex("}") + 1])
        except Exception:  # noqa: BLE001
            bench[c] = {"raw": out[-500:]}
        print(f"[压测] 并发 {c}: {json.dumps(bench[c], ensure_ascii=False)[:220]}")
    cli.close()

    print(f"[健康] {health_ok}")
    (LOGS / "post_train_summary.json").write_text(json.dumps(
        {"metrics": metrics.get("best"), "quant": quant, "health_ok": health_ok, "loadtest": bench,
         "int8": str(int8_p), "fp32": str(fp32_p)}, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
