#!/usr/bin/env bash
# zrz_codex.sh: 在 yixin H100 容器里用 Codex CLI，模型走你自己的 CPA（经 Cloudflare 隧道地址）。
# 可保存多个 CPA（如 dev = 实验室服务器上的、win = 你 Windows 本地的），每次启动选一个；设 ZRZ_CPA=win 可跳过询问。
# 可同时开多个实例（各开一个 tmux 窗口，可选不同 CPA）：它们共用解密后的数据，最后一个退出的实例负责加密保存。
#
# 凭证保护（容器多人共用、都是 root）：CPA key、GitHub token、隧道地址和 Codex 会话记录加密存在 GPFS 的 codex/vault.enc
# （openssl AES-256 + 你的密码），运行时才解密到容器本地临时目录，退出时加密写回并清掉明文。不碰 /root/.codex。
#
# 用法：  tmux new -s codex_zrz
#         bash /workspace/fudan/zhangrunzhe/codex/zrz_codex.sh     # 首次：设密码、粘贴 CPA key、填隧道地址
#         Ctrl+B 再按 D 脱离；回来用 tmux attach -t codex_zrz
# 退出：  在 Codex 里输入 /quit（或 Ctrl+C），脚本自动加密保存
# 可选环境变量：ZRZ_CODEX_DIR（工作目录，默认 /workspace/fudan/zhangrunzhe）、ZRZ_CODEX_MODEL（默认 gpt-6-astra）、
#               ZRZ_CODEX_SANDBOX（默认 workspace-write；容器里沙箱起不来时改 danger-full-access）
set -euo pipefail

ROOT=${ZRZ_ROOT:-/workspace/fudan/zhangrunzhe}
DIR=$ROOT/codex
VAULT=$DIR/vault.enc
WORK=${ZRZ_CODEX_DIR:-$ROOT}
MODEL=${ZRZ_CODEX_MODEL:-gpt-6-astra}
SANDBOX=${ZRZ_CODEX_SANDBOX:-workspace-write}
CODEX=$DIR/pkg/bin/codex   # 完整包（含 codex-code-mode-host、rg、bwrap），单文件版执行命令会缺组件
mkdir -p "$DIR" && chmod 700 "$DIR"

if [ -z "${TMUX:-}" ]; then
  read -rp "当前不在 tmux 里，关掉网页终端 Codex 就没了（建议先 tmux new -s codex_zrz）。仍继续？[y/N] " a
  [ "$a" = y ] || exit 1
fi

if [ ! -x "$CODEX" ]; then  # 官方完整包，装在自己目录下
  echo "安装 Codex CLI 完整包到 $DIR/pkg ..."
  mkdir -p "$DIR/pkg"
  curl -fsSL https://github.com/openai/codex/releases/latest/download/codex-package-x86_64-unknown-linux-musl.tar.gz \
    | tar xzf - -C "$DIR/pkg"
fi
"$CODEX" --version

# 明文只放容器本地临时目录（/dev/shm 足够大就用内存，否则 /tmp），不在共享 GPFS 上
if [ "$(df --output=avail -k /dev/shm | tail -1)" -gt 2000000 ]; then BASE=/dev/shm; else BASE=/tmp; fi
# 固定路径：Codex 的会话索引记录绝对路径，路径每次变化会导致 resume 找不到会话。
RUN=$BASE/zrz_codex_run
exec 9>"$BASE/zrz_codex.lock"   # 同一容器里各实例之间的互斥（启动、退出时短暂持有）
flock 9

alive() {  # 仍在运行的实例数；顺手清掉已结束实例留下的 pid 标记
  local n=0 f
  for f in "$RUN"/.instances/*; do
    [ -e "$f" ] || continue
    if kill -0 "${f##*/}" 2>/dev/null; then n=$((n + 1)); else rm -f -- "$f"; fi
  done
  echo $n
}
encrypt() {
  tar czf - --exclude=./.instances -C "$RUN" . \
    | openssl enc -aes-256-cbc -pbkdf2 -iter 200000 -salt -out "$VAULT.new" -pass fd:3 3<<<"$PW" \
    && mv -f "$VAULT.new" "$VAULT" && chmod 600 "$VAULT"
}

if [ -d "$DIR/running.lock" ] && [ -d "$RUN" ] && [ ! -d "$RUN/.instances" ]; then
  echo "旧版脚本的实例还在运行（它不支持多开）。先 tmux attach -t codex_zrz，在 Codex 里 /quit 退出它，再重新运行。" >&2
  exit 1
fi
read -rsp "vault 密码: " PW; echo
if [ -d "$RUN/.instances" ] && [ "$(alive)" -gt 0 ]; then
  # 已有实例在运行：共用已解密的数据，只核对密码
  openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -in "$VAULT" -pass fd:3 3<<<"$PW" | tar tzf - >/dev/null 2>&1 \
    || { echo "密码不对" >&2; exit 1; }
  echo "已有 $(alive) 个实例在运行，共用同一份数据。"
else
  [ -e "$RUN" ] && rm -rf -- "$RUN"   # 没有实例在用：残留的是上次异常退出留下的旧明文
  mkdir -m 700 "$RUN"
  if [ ! -f "$VAULT" ]; then
    read -rsp "首次使用，再输一遍确认: " PW2; echo
    [ "$PW" = "$PW2" ] || { echo "两次不一致" >&2; rmdir "$RUN"; exit 1; }
    encrypt   # 先存一个空 vault，后开的实例才能核对密码
  else
    openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -in "$VAULT" -pass fd:3 3<<<"$PW" | tar xzf - -C "$RUN" \
      || { echo "解密失败（密码不对？）" >&2; rm -rf -- "$RUN"; exit 1; }
  fi
fi
mkdir -p "$RUN/.instances" && : > "$RUN/.instances/$$"
flock -u 9

save() {  # 退出：最后一个实例加密写回 vault 并清掉明文；其余实例只注销自己
  set +e
  flock 9
  rm -f -- "$RUN/.instances/$$"
  if [ "$(alive)" -eq 0 ]; then
    encrypt && echo "已加密保存到 $VAULT"
    rm -rf -- "$RUN"   # 只清本脚本建的临时明文目录
  else
    echo "还有其他实例在运行，由最后退出的实例加密保存。"
  fi
  flock -u 9
}
trap save EXIT

# ---- 选择 CPA（每个 CPA 一个档案：profiles/<名字>/{key,base}）----
mkdir -p "$RUN/profiles"
if [ -s "$RUN/cpa_key" ] && [ ! -d "$RUN/profiles/dev" ]; then  # 旧版 vault（只有一个 CPA）迁移成档案 dev
  mkdir -p "$RUN/profiles/dev" && cp "$RUN/cpa_key" "$RUN/profiles/dev/key"
  if [ -s "$RUN/cpa_url" ]; then printf '%s/cpa/v1' "$(cat "$RUN/cpa_url")" > "$RUN/profiles/dev/base"; fi
fi
NAMES=$(ls "$RUN/profiles" | tr '\n' ' ')
LASTP=$(cat "$RUN/last_profile" 2>/dev/null || true)
CPA=${ZRZ_CPA:-}
if [ -z "$CPA" ]; then
  echo "已保存的 CPA：${NAMES:-无}（约定：dev = 实验室服务器，win = 你的 Windows）"
  read -rp "用哪个？输入名字（新名字会新建）[${LASTP:-dev}]: " CPA
  CPA=${CPA:-${LASTP:-dev}}
fi
[[ $CPA =~ ^[A-Za-z0-9_-]+$ ]] || { echo "名字只能用字母数字 _ -" >&2; exit 1; }
P=$RUN/profiles/$CPA; mkdir -p "$P"
if [ ! -s "$P/key" ]; then read -rsp "[$CPA] 粘贴这个 CPA 的 key（不显示）: " K; echo; printf '%s' "$K" > "$P/key"; fi
OLD=$(cat "$P/base" 2>/dev/null || true)
echo "[$CPA] 接口地址要带路径：dev 形如 https://xxxx.trycloudflare.com/cpa/v1；win 形如 https://yyyy.trycloudflare.com/v1"
read -rp "[$CPA] 接口地址（隧道重启后会变，回车沿用）[${OLD:-无}]: " API
API=${API:-$OLD}; API=${API%/}
[ -n "$API" ] || { echo "需要接口地址" >&2; exit 1; }
printf '%s' "$API" > "$P/base"; printf '%s' "$CPA" > "$RUN/last_profile"
KEY=$(cat "$P/key")

# GitHub token（只对 multi-rl-coop 有效的细粒度令牌）：同样存在 vault 里，只通过环境变量交给 git，不写进 /root
if [ ! -s "$RUN/gh_token" ]; then
  read -rsp "粘贴 GitHub token（只对 multi-rl-coop 的那个；直接回车跳过）: " GHT; echo
  if [ -n "$GHT" ]; then printf '%s' "$GHT" > "$RUN/gh_token" && chmod 600 "$RUN/gh_token"; fi
fi
GHT=$(cat "$RUN/gh_token" 2>/dev/null || true)
if [ -n "$GHT" ]; then
  export GITHUB_TOKEN=$GHT GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=credential.https://github.com.helper
  export GIT_CONFIG_VALUE_0='!f() { echo username=x-access-token; echo "password=$GITHUB_TOKEN"; }; f'
  REPO=$ROOT/multi-rl-coop
  if [ ! -d "$REPO/.git" ]; then
    git clone -q https://github.com/abcabdl/multi-rl-coop.git "$REPO" && echo "已克隆到 $REPO" || echo "克隆失败（token 权限？），继续启动" >&2
  else
    git -C "$REPO" pull -q --ff-only && echo "已更新 $REPO" || echo "pull 失败（本地有改动或 token 失效），继续启动" >&2
  fi
fi

code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 -H "Authorization: Bearer $KEY" "$API/models" || true)
echo "[$CPA] 连通性检查 $API/models -> HTTP $code"
[ "$code" = 200 ] || { echo "不是 200：检查该 CPA 和它的隧道是否在运行、地址（含路径）是否最新、key 是否正确。" >&2; exit 1; }

mkdir -p "$RUN/home"
cat > "$RUN/home/config.toml" <<EOF
model = "$MODEL"
model_provider = "cpa"
model_reasoning_effort = "high"
approval_policy = "on-request"
sandbox_mode = "$SANDBOX"

[model_providers.cpa]
name = "CPA $CPA via tunnel"
base_url = "$API"
env_key = "CODEX_API_KEY"
wire_api = "responses"
EOF

# 平台规定不让 AI 删除：写进工作目录的 AGENTS.md（Codex 会读），已存在则不覆盖
[ -f "$WORK/AGENTS.md" ] || cat > "$WORK/AGENTS.md" <<'EOF'
# Rules for agents on this shared machine
- Never delete files or directories (no rm, rmdir, git clean, find -delete, rsync --delete). Ask the user instead.
- Code goes in /workspace/fudan/zhangrunzhe, large data in /workspace/fudan/zhangrunzhe/data. Do not touch other users' folders.
- Do not open SSH connections, tunnels or listening ports; ops monitors them.
- Stop multi-GPU jobs with Ctrl+Z then kill %<job>, not Ctrl+C.
EOF
# 2026-10-25 data moved from /data/fd to /workspace/fudan/zhangrunzhe/data: update the data rule of an existing AGENTS.md in place
if grep -q 'large data in /data/fd/zhangrunzhe' "$WORK/AGENTS.md"; then
  sed -i 's#large data in /data/fd/zhangrunzhe#large data in /workspace/fudan/zhangrunzhe/data#' "$WORK/AGENTS.md"
fi

cd "$WORK"
echo "启动 Codex：CPA $CPA，模型 $MODEL，工作目录 $WORK，沙箱 $SANDBOX。"
# base_url 用命令行覆盖：多个实例共用 config.toml，各自连不同的 CPA
CODEX_HOME=$RUN/home CODEX_API_KEY=$KEY "$CODEX" --no-daemon -c "model_providers.cpa.base_url=\"$API\"" "$@"
