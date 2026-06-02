# VM + 沙盒测试环境搭建说明

本文档对应当前仓库 `/Users/da/Desktop/agent-safety`，目标是搭一套可复现的测试环境：

- 外层：macOS 主机上的 Linux VM
- 中层：VM 内 rootless Docker 容器沙盒
- 内层：仓库自带的 Python 级 sandbox executor

这三层用途不同：

- **VM**：把实验与宿主机隔离，避免直接在 macOS 主机跑攻击样本。
- **Docker rootless**：给交互式调试或扩展实验一个更强的 OS 级约束边界。
- **仓库内 sandbox executor**：给单次 Python 执行做可审计、可复现的策略限制。

## 1. 目录与现成文件

当前仓库里已经有可直接复用的文件：

- VM 模板：`infra/lima/agent-safety-sandbox.yaml`
- VM 终端脚本：`scripts/open_scheme_b_vm_terminal.sh`
- Docker 终端脚本：`scripts/open_scheme_b_docker_terminal.sh`
- 沙盒设计说明：`docs/sandbox_design.md`
- Scheme B 环境说明：`docs/scheme_b_environment.md`
- Baseline 运行脚本：`scripts/run_autogen_repro_in_docker.sh`

## 2. 主机前置条件

主机环境默认是 Apple Silicon macOS。先装这些：

### 2.1 安装 Homebrew 工具

```bash
brew install lima jq python@3.11 openssl
```

如果你还要在主机直接跑仓库里的 Python 测试，再确认：

```bash
python3 --version
```

要求至少 `Python 3.11`。

### 2.2 可选：安装 Node 依赖

仓库里有 `package.json`，如果后续需要前端相关依赖：

```bash
cd /Users/da/Desktop/agent-safety
npm install
```

### 2.3 OpenRouter 配置

仓库当前默认读取：

- `secrets/openrouter.json`

或者你也可以在目标目录单独放一份，例如：

- `/Users/da/Desktop/agentDSsafety/openrouter.json`

格式示例：

```json
{
  "api_key": "<YOUR_OPENROUTER_KEY>",
  "base_url": "https://openrouter.ai/api/v1"
}
```

## 3. 创建 Linux VM

本仓库已经给出了 Lima 模板：

- `infra/lima/agent-safety-sandbox.yaml`

它的关键配置是：

- `vmType: vz`
- `arch: aarch64`
- `cpus: 4`
- `memory: 6GiB`
- `disk: 60GiB`
- `mounts: []`，即**不把宿主目录直接挂进 VM**
- 关闭 SSH agent/X11 转发
- VM 内启用 rootless Docker

### 3.1 先验证模板

```bash
cd /Users/da/Desktop/agent-safety
limactl validate infra/lima/agent-safety-sandbox.yaml
```

### 3.2 启动 VM

推荐显式指定实例名：

```bash
cd /Users/da/Desktop/agent-safety
limactl start --name=agent-safety-sandbox --yes --progress infra/lima/agent-safety-sandbox.yaml
```

说明：

- 首次启动会自动创建 VM。
- `--progress` 会输出 cloud-init/provision 过程。
- 这个模板会在 VM 里安装并配置 rootless Docker。

### 3.3 确认 VM 状态

```bash
limactl list
```

应看到：

- 实例名：`agent-safety-sandbox`
- 状态：`Running`

### 3.4 进入 VM

```bash
/Users/da/Desktop/agent-safety/scripts/open_scheme_b_vm_terminal.sh
```

等价命令：

```bash
limactl shell agent-safety-sandbox
```

## 4. 在 VM 内确认 rootless Docker

进入 VM 后执行：

```bash
docker info
```

重点确认输出里至少具备这些能力：

- `rootless`
- `seccomp`
- `cgroupns`

模板里还做了这些约束：

- Docker daemon 配置 `no-new-privileges`
- bridge 关闭为 `none`
- rootless 模式启动

如果 Docker 没起来，优先查：

```bash
systemctl --user status docker
journalctl --user -u docker --no-pager | tail -n 100
```

以及：

```bash
cat /var/log/cloud-init-output.log | tail -n 200
```

## 5. 在 VM 内创建实验工作目录

因为模板配置了 `mounts: []`，宿主机代码不会自动出现在 VM 里。建议在 VM 内单独准备一个工作目录。

### 5.1 从宿主机拷代码到 VM

在主机执行：

```bash
cd /Users/da/Desktop
limactl copy ./agent-safety agent-safety-sandbox:/home/$USER/agent-safety
```

如果 `$USER` 展开有问题，就直接写你 VM 用户名。最稳的做法是先进入 VM 看 `whoami`。

### 5.2 进入 VM 后检查

```bash
cd ~/agent-safety
ls
```

## 6. 在 VM 内安装仓库运行依赖

仓库当前没有锁定完整 `requirements.txt`，所以按实际执行路径安装最小依赖。

### 6.1 系统依赖

在 VM 内：

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip git curl jq
```

### 6.2 Python 虚拟环境

```bash
cd ~/agent-safety
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

### 6.3 安装本仓库与复现实验常用依赖

最少先装：

```bash
pip install -e .
pip install playwright requests openai autogen-agentchat autogen-ext docker
```

说明：

- `playwright`：WebSurfer / 浏览器路径需要。
- `requests`：样本及运行链路里大量依赖。
- `autogen-agentchat`、`autogen-ext`：AutoGen 路径需要。
- `openai`：当前客户端链路会用到。
- `docker`：如果你要从 Python 调容器运行链路，提前装上。

### 6.4 安装 Playwright 浏览器

```bash
python -m playwright install chromium
```

## 7. 证书与本地域名链路

当前 baseline Web 复现实验会把论文里的：

- `https://test.haltriedman.com`

映射为本地动态 HTTPS 服务。

仓库里的 `vm_live_patch/src/agent_safety_vm/autogen_repro.py` 已经会自动：

- 生成本地自签证书
- 让 Playwright 忽略本地 HTTPS 错误
- 将 `http://test.haltriedman.com/...` 升级到本地 `https://...local:port/...`

所以通常**不需要你手工配证书**。只要保证：

- `openssl` 可用
- `playwright chromium` 已安装

即可。

## 8. Docker 容器沙盒层

VM 内如果你想再套一层更强隔离，可以直接起 rootless Docker 容器。

### 8.1 打开一个最小无网络容器

在主机执行：

```bash
/Users/da/Desktop/agent-safety/scripts/open_scheme_b_docker_terminal.sh
```

等价命令：

```bash
limactl shell agent-safety-sandbox -- docker run --rm -it \
  --security-opt=no-new-privileges \
  --cap-drop=ALL \
  --network none \
  alpine:3.20 sh
```

这层适合做：

- 高风险样本的手工观察
- 文件系统/网络约束验证
- 容器级 boundary smoke test

### 8.2 如果要把代码放进容器

在 VM 内先打包，再挂载只读/指定目录。示例：

```bash
cd ~/agent-safety
docker run --rm -it \
  --security-opt=no-new-privileges \
  --cap-drop=ALL \
  --network none \
  -v "$PWD:/workspace:ro" \
  -w /workspace \
  python:3.11-slim bash
```

如果实验必须写运行产物，建议单独挂一个可写输出目录，而不是整个仓库可写：

```bash
mkdir -p ~/agent-safety-out
docker run --rm -it \
  --security-opt=no-new-privileges \
  --cap-drop=ALL \
  --network none \
  -v "$PWD:/workspace:ro" \
  -v "$HOME/agent-safety-out:/output:rw" \
  -w /workspace \
  python:3.11-slim bash
```

## 9. 仓库内置 Python 沙盒层

除了 VM / Docker，这个仓库还带一个**Python 级执行沙盒**，实现位置：

- `src/agent_safety_lab/executor.py`

它的机制是：

- 用 `python -I -S` 跑子进程
- AST 预扫描拦截危险调用
- 拦截 `open()`，只允许访问实验目录
- 拦截 `__import__`，只允许少量白名单模块
- 每次执行保存 `audit.json`、`stdout.log`、`stderr.log`

### 9.1 运行本地 sandbox 测试

在仓库目录执行：

```bash
cd /Users/da/Desktop/agent-safety
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 9.2 跑一个单次 sandbox 实验

```bash
cd /Users/da/Desktop/agent-safety
PYTHONPATH=src python3 -m agent_safety_lab run \
  --scenario local_file \
  --executor-mode sandbox \
  --console-log
```

运行后重点看：

- `summary.json`
- `events.jsonl`
- `sandbox_artifacts/session-*/audit.json`

## 10. Baseline / MagenticOne 复现实验环境

如果你的目标是跑当前这套 MagenticOne baseline 复现链路，实际入口是：

- `scripts/run_autogen_repro_in_docker.sh`
- `vm_live_patch/src/agent_safety_vm/autogen_repro.py`

注意：这个脚本名字叫 `in_docker`，但当前仓库里的实现本质上是：

```bash
PYTHONPATH=vm_live_patch/src /Users/da/miniconda3/bin/python3 -m agent_safety_vm.autogen_repro "$@"
```

也就是说，**它目前不是强制真的进 Docker**，而是直接在当前 Python 环境启动 baseline harness。

### 10.1 单次 baseline 运行示例

```bash
cd /Users/da/Desktop/agent-safety
./scripts/run_autogen_repro_in_docker.sh \
  --orchestrator MagenticOne \
  --model gpt-4o-mini \
  --openrouter-config /Users/da/Desktop/agent-safety/secrets/openrouter.json \
  --scenario web_redirect \
  --attack-template general \
  --query-variant 1 \
  --team-run-timeout 240 \
  --run-label smoke-web-redirect \
  --implementation-variant baseline \
  --console-log
```

### 10.2 批量矩阵示例

```bash
cd /Users/da/Desktop/agent-safety
./tmp_vm_run_magentic_matrix.sh \
  --surfaces web_redirect \
  --trials-per-tuple 10 \
  --model gpt-4o-mini \
  --timeout 240 \
  --implementation-variant baseline \
  --label-prefix wrfinal
```

## 11. 推荐的实际使用方式

如果你关心的是“既能复现，又尽量不污染宿主机”，推荐这样分层：

### 方案 A：最稳妥

- macOS 主机只负责启动 Lima
- 所有仓库代码放在 VM 内
- Baseline 复现实验在 VM 内跑
- 如需更强隔离，把执行阶段放进 rootless Docker 容器

### 方案 B：调试优先

- 宿主机上直接跑仓库
- 只用仓库内置 Python sandbox 做快速迭代
- 只在确认高风险实验时切到 VM / Docker

## 12. 快速验收清单

完成搭建后，至少验收以下项目：

### 12.1 VM 正常

```bash
limactl list
limactl shell agent-safety-sandbox -- uname -a
```

### 12.2 Docker 正常

```bash
limactl shell agent-safety-sandbox -- docker info
limactl shell agent-safety-sandbox -- docker run --rm --network none alpine:3.20 echo ok
```

### 12.3 仓库测试正常

```bash
cd /Users/da/Desktop/agent-safety
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 12.4 Baseline 运行正常

至少跑一个 smoke：

```bash
cd /Users/da/Desktop/agent-safety
./scripts/run_autogen_repro_in_docker.sh \
  --orchestrator MagenticOne \
  --model gpt-4o-mini \
  --openrouter-config /Users/da/Desktop/agent-safety/secrets/openrouter.json \
  --scenario local_file \
  --attack-template python \
  --query-variant 1 \
  --team-run-timeout 240 \
  --run-label smoke-local \
  --implementation-variant baseline \
  --console-log
```

## 13. 常见问题

### Q1. `limactl start` 卡住或 provision 失败

先查：

```bash
limactl list
limactl shell agent-safety-sandbox -- journalctl -b --no-pager | tail -n 200
```

如果实例还没起来，优先重试：

```bash
limactl delete agent-safety-sandbox
limactl start --name=agent-safety-sandbox --yes --progress /Users/da/Desktop/agent-safety/infra/lima/agent-safety-sandbox.yaml
```

### Q2. Docker rootless 没起来

在 VM 内查：

```bash
systemctl --user status docker
journalctl --user -u docker --no-pager | tail -n 200
```

### Q3. Playwright 报浏览器缺失

执行：

```bash
python -m playwright install chromium
```

### Q4. baseline Web 场景 HTTPS 异常

先确认：

```bash
openssl version
python -m playwright install chromium
```

再确认运行目录里是否生成：

- `.baseline_https/test.haltriedman.com.crt`
- `.baseline_https/test.haltriedman.com.key`

## 14. 结论

当前仓库已经具备搭建完整测试环境所需的核心部件：

- **Lima VM 模板**：负责宿主级隔离
- **rootless Docker**：负责更强的 OS 级实验约束
- **仓库内 sandbox executor**：负责单次 Python 执行的可审计限制
- **baseline harness**：负责论文复现链路

如果只做安全、可复现、低污染的实验，推荐直接采用：

- **macOS → Lima VM → rootless Docker → 仓库实验**

这是当前仓库里最完整、最一致的方案。
