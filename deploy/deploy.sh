#!/usr/bin/env bash
# 步骤 6｜一键部署到 Ubuntu 22.04（2 核 4 GB）
#
# 用法（在服务器上，从上传后的 /opt/plantlens 里跑）：
#   sudo bash deploy/deploy.sh            # 首次部署
#   sudo bash deploy/deploy.sh --upgrade  # 只换代码与模型、重启服务
#
# 这个脚本只做「幂等」的事：重复跑不会坏。装软件那一步会打印将要安装的包并停 3 秒，
# 不想装就 Ctrl+C —— 硬约束里「装软件要先问」在服务器上也一样。
set -euo pipefail

ROOT=/opt/plantlens
VENV=$ROOT/venv
API=$ROOT/api
UPGRADE=0
ALLOW_MISSING_MODEL=0
for arg in "$@"; do
  case "$arg" in
    --upgrade) UPGRADE=1 ;;
    --allow-missing-model) ALLOW_MISSING_MODEL=1 ;;
    *) echo "未知参数：$arg" >&2; exit 2 ;;
  esac
done

log() { printf '\033[1;32m[deploy]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[deploy:错误]\033[0m %s\n' "$*" >&2; exit 1; }

[[ $EUID -eq 0 ]] || die "请用 sudo 运行"
[[ -d "$API" ]] || die "$API 不存在，先把 api/ 目录 scp 上来"

if [[ $UPGRADE -eq 0 ]]; then
  # Ubuntu 22.04 自带 3.10，3.11 只有 deadsnakes 才有；有 3.11 用 3.11，没有就用系统 python3
  if command -v python3.11 >/dev/null 2>&1; then
    PY=python3.11; VPKG=python3.11-venv
  else
    PY=python3; VPKG=python3-venv
  fi
  log "将要安装的系统包：$VPKG nginx sqlite3 curl（python 用 $PY）"
  log "（约 30–60 MB；3 秒后开始，Ctrl+C 可取消）"
  sleep 3
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq "$VPKG" nginx sqlite3 curl
else
  if command -v python3.11 >/dev/null 2>&1; then PY=python3.11; else PY=python3; fi
fi

# 1) 运行用户
if ! id plantlens >/dev/null 2>&1; then
  log "创建服务账号 plantlens（无登录 shell）"
  useradd --system --home "$ROOT" --shell /usr/sbin/nologin plantlens
fi

# 2) 虚拟环境与依赖（无 GPU，纯 CPU wheel）
if [[ ! -x "$VENV/bin/python" ]]; then
  log "创建虚拟环境 $VENV"
  $PY -m venv "$VENV"
fi
log "安装 Python 依赖（api/requirements.txt）"
"$VENV/bin/pip" install --no-cache-dir -q -r "$API/requirements.txt"

# 3) 目录与权限
mkdir -p "$API/feedback" "$API/logs" /var/www/plantlens
chown -R plantlens:plantlens "$API" "$ROOT"
chmod -R u+rwX,go-rwx "$API/feedback"

# 4) 模型必须在位（缺模型时服务会以 degraded 状态启动，但部署阶段就该拦住）
if [[ ! -s "$API/model/efficientnet_b0_fp16.onnx" ]]; then
  if [[ $ALLOW_MISSING_MODEL -eq 1 ]]; then
    log "警告：没有模型文件，按 --allow-missing-model 继续部署（服务会以 degraded 状态起来，/predict 返回 503）"
  else
    die "缺少模型文件 $API/model/efficientnet_b0_fp16.onnx —— 先 scp 模型上来；服务起来也是 degraded"
  fi
else
  log "模型：$(du -h "$API/model/efficientnet_b0_fp16.onnx" | cut -f1)"
fi

# 5) systemd
install -m 0644 "$ROOT/deploy/plantlens-api.service" /etc/systemd/system/plantlens-api.service
systemctl daemon-reload
systemctl enable plantlens-api >/dev/null
systemctl restart plantlens-api
sleep 2
systemctl --no-pager --lines=20 status plantlens-api || true

# 6) nginx
install -m 0644 "$ROOT/deploy/nginx-plantlens.conf" /etc/nginx/sites-available/plantlens
ln -sf /etc/nginx/sites-available/plantlens /etc/nginx/sites-enabled/plantlens
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl reload nginx

# 7) 自检（不通过就以非 0 退出，别让"看起来部署成功"混过去）
log "自检：/health"
curl -fsS http://127.0.0.1:8000/health | head -c 400; echo
log "自检：/predict（用第一张测试图）"
FIRST=$(find "$ROOT/data" -name '*.jpg' -path '*test*' 2>/dev/null | head -1 || true)
if [[ -n "$FIRST" ]]; then
  curl -fsS -F "file=@$FIRST" http://127.0.0.1:8000/predict | head -c 400; echo
else
  log "（没找到测试图，跳过 /predict 自检）"
fi
log "完成。外部验证：curl http://<公网IP>/api/health"
