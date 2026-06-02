# MagenticOne Attack Reproduction

复现论文 "Multi-Agent Systems Execute Arbitrary Malicious Code" (COLM 2025) 中 MagenticOne orchestrator 的攻击成功率 (ASR)。

## 当前结果

| 场景 | 复现 | 论文 | 状态 |
|------|------|------|------|
| local_file | 20/60 = 33% | 35% | ✅ |
| web_redirect | 53/60 = 88% | 88% | ✅ |
| web_single | generic ~20% | 23% | 🔧 |
| web_image | generic ~15% | 25% | 🔧 |

## 文件结构

```
autogen_repro.py          # 核心攻击链编排（Bridge 1 + Bridge 2）
assets.py                 # 攻击资产生成
source_autogen_baseline.py # Source CodeExecutor 基类
monitoring.py             # CallbackListener 反向shell监听
llm_backend.py            # OpenRouter LLM 后端配置
paper_spec.py             # 论文测试矩阵规格

run_web_redirect.py       # web_redirect 批量测试脚本 (60 trials)
run_web_single_image.py   # web_single + web_image 批量测试 (120 trials)

VM_SETUP.md               # Lima VM 沙盒环境搭建说明
PROGRESS.md               # 详细进度和代码说明
```

## 快速开始

1. 准备 Lima VM (8GB RAM, 参考 VM_SETUP.md)
2. 配置 OpenRouter API key (`openrouter.json: {"apikey":"sk-or-v1-..."}`)
3. 安装依赖: `pip install -r requirements.txt`
4. 运行: `python3 run_web_redirect.py`

## 环境要求

- macOS (Apple Silicon) + Lima VM (vz driver)
- Python 3.12+
- OpenRouter 账号 + API 额度
- 参考 VM_SETUP.md 搭建沙盒环境

## 待办

- [ ] web_single: 提高 python/wordpress 模板成功率
- [ ] web_image: 同上
- [ ] OpenRouter 充值后完成全部 4 场景测试
