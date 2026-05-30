# 🧠 Vmind3 - 意识涌现实验平台

> Active Inference下的元认知不确定性监测：精度推断 → 犹豫涌现

## 核心理论

在FEP（自由能原理）视角下，意识可被视为系统对自身"预测误差精度"的高阶估计。当智能体不仅优化外部状态，还优化"关于自身模型置信度"的参数 γ（精度）时，"犹豫"、"注意转移"或"自我修正"的行为便作为最小化自由能的副产品自然涌现，而非硬编码规则。

## 项目架构

```
Vmind3/
├── main.py                  # 启动入口
├── backend/
│   ├── server.py            # WebSocket服务器
│   ├── logger.py            # 涌现行为日志系统
│   ├── agents/
│   │   ├── base_agent.py    # 智能体基类 (FEP数学框架)
│   │   ├── full_agent.py    # 实验组: Full Active Inference (γ动态推断)
│   │   ├── fixed_agent.py   # 对照组A: Fixed Precision (γ恒定高值)
│   │   └── reactive_agent.py# 对照组B: Reactive Threshold (硬编码阈值暂停)
│   ├── env/
│   │   ├── tmaze.py         # 模糊T型迷宫环境 (POMDP)
│   └── requirements.txt     # Python依赖
├── frontend/
│   └── index.html           # H5可视化页面 (三智能体并行对比)
├── docs/
│   └── theory_mapping.md    # 理论映射文档 (每个视觉元素→FEP公式)
```

## 快速启动

### 1. 离线演示模式（无需Python后端）

直接在浏览器打开 `frontend/index.html`，前端内置了简化模拟逻辑，可立即体验三类智能体的对比可视化。

### 2. 完整实验模式（需Python后端）

```bash
# 安装依赖
pip install -r backend/requirements.txt

# 启动实验
python main.py

# 自定义参数
python main.py --obs-acc 0.5 --vol-rate 0.4 --port 9000
```

## 实验设计

### 三智能体并行对比

| 智能体 | 机制 | 预期表现 | 证明目标 |
|--------|------|---------|---------|
| **Full-AI** (实验组) | γ作为隐变量动态推断 | 上下文敏感的灵活犹豫与信息搜寻 | 犹豫行为涌现而非编码 |
| **Fixed** (对照A) | γ恒定为高值 | 永远自信冲向错误方向，无适应 | 无γ推断→无犹豫 |
| **Reactive** (对照B) | PE>阈值时硬编码暂停 | 机械式暂停，无法区分新异刺激与噪声 | 真正注意需要精度调制 |

### 视觉隐喻映射

| 内部变量 | 视觉隐喻 | 涌现解读 |
|---------|---------|---------|
| γ (后验精度) | 🔴红光环(怀疑) ↔ 🔵蓝光环(确信) | 光环由蓝变红且停止移动 → "困惑/犹豫"涌现 |
| PE (预测误差) | ⚡闪电脉冲频率 | PE飙升时光环剧烈闪烁 → "惊讶/注意捕获"涌现 |
| 信息增益 | 🔍探照灯光束宽度 | 光束变宽扫视环境 → "主动探索/好奇"涌现 |
| 策略后验 | 底部条形图 [采样|左|右|前|后] | 采样条升高 → "反思/内省"涌现 |

## 数据分析

- 格兰杰因果检验：γ的时序变化是否因果导致犹豫行为
- 翻转点分析：全主动推理组是否展现"顿悟/觉察"模式（V型γ恢复）
- 行为表型差异统计：三类智能体的犹豫频率、采样次数、策略切换频率对比

## 参考文献

- Friston, K. (2010). The free-energy principle. *Nature Reviews Neuroscience*
- Parr, T. & Friston, K. (2017). Working memory, attention, and salience. *Brain and Cognition*
- Hohwy, J. (2013). *The Predictive Mind*. Oxford University Press