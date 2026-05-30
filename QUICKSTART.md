# 🚀 快速开始指南

## 意识涌现研究平台 - 5分钟上手

### 前置条件
- Python 3.9+
- pip

### 方式 1: 命令行实验（最快）

```bash
# 进入项目目录
cd c:\Users\Zjq01\Desktop\code\Vmind3

# 安装依赖
pip install pymdp jax jaxlib numpy websockets

# 运行实验
python test_agents.py
```

**预期输出（约10秒）**：
```
================================================
意识涌现实验 - 三智能体对比
================================================

Trial 1/5: 
  Full-AI Agent:            13 hesitations
  Fixed-Precision Agent:     0 hesitations
  Reactive-Threshold Agent:  0 hesitations

...

Total Results:
================================================
Full-AI Total Hesitations:        73
Fixed-Precision Total Hesitations: 0
Reactive-Threshold Total Hesitations: 0

Gamma Statistics:
Full-AI:
  Mean gamma: 4.03
  Final gamma: 4.07
  Gamma std: 0.015
```

### 方式 2: 实时可视化（推荐）

#### 步骤 1: 启动 WebSocket 服务器
```bash
python websocket_server.py
```

你应该看到：
```
WebSocket server started at ws://localhost:8765
Waiting for client connections...
```

#### 步骤 2: 打开可视化
在浏览器中打开 `index.html` (双击或右键→用浏览器打开)

#### 步骤 3: 查看实时数据
- 点击"开始实验"按钮
- 观看三个智能体的实时行为
- 注意 Full-AI (左) 的犹豫指示灯（红色闪烁）

### 理解结果

#### 核心发现

```
✅ Full-AI (左侧面板)
   - Gamma: 4.00 → 4.07 (动态变化)
   - 犹豫指示灯: 频繁闪烁 (73 次)
   - 解释: "清醒" 状态，持续调整精度参数
   
✅ Fixed-Precision (中央面板)
   - Gamma: 4.00 (始终固定)
   - 犹豫指示灯: 始终绿色
   - 解释: "自动化" 状态，无元认知
   
✅ Reactive-Threshold (右侧面板)
   - Gamma: 4.00 (固定)
   - 犹豫指示灯: 始终绿色
   - 解释: "被动反应" 状态，硬编码暂停
```

### 深入理解

#### Q: 为什么 Full-AI 会犹豫？

A: 因为它在动态调整自己的精度参数 (γ)
```
预测误差大 → γ 增加 → "觉醒" → 行为变化 → 犹豫
```

#### Q: 这与意识有什么关系？

A: 精度参数的动态推断可能就是意识的基础
```
γ 波动 = 对自身心理状态的觉知 = 元认知 = 意识
```

#### Q: 为什么 Fixed-Precision 没有犹豫？

A: 因为它完全依赖内部模型，不适应外界
```
类似于 "自动驾驶" - 预先设定，不思考
```

### 文件说明

| 文件 | 用途 |
|------|------|
| `test_agents.py` | 完整实验，输出数据 |
| `test_agents_debug.py` | 调试版本，详细日志 |
| `websocket_server.py` | 实时推送服务器 |
| `index.html` | 可视化前端 |
| `RESULTS.md` | 详细实验报告 |
| `README.md` | 理论框架 |

### 常见问题

**Q: 为什么数据有随机性？**

A: 环境有 30% 的奖励噪声。
- 每次运行结果略有不同
- 但整体模式一致：Full-AI > 70 次犹豫

**Q: 如何修改实验参数？**

A: 编辑 `backend/config.py` 中的参数

**Q: WebSocket 连接失败？**

A: 确保：
1. 服务器运行中 (`python websocket_server.py`)
2. 浏览器允许访问本地资源
3. 防火墙未阻止 8765 端口

**Q: 如何扩展到其他环境？**

A: 创建新的环境类，继承 `TMazeEnvironment` 接口

### 下一步

1. **理论深入**
   - 阅读 `README.md` 了解 Active Inference 框架
   - 查看 `RESULTS.md` 的详细分析

2. **代码探索**
   - 修改 γ 学习率观察效果
   - 改变初始 γ 值
   - 实现自己的智能体类

3. **扩展研究**
   - 在更复杂的环境中测试
   - 添加多智能体交互
   - 与脑科学数据对标

### 获取帮助

- 查看代码注释（中文注解）
- 运行 `test_agents_debug.py` 查看详细日志
- 检查 `RESULTS.md` 中的实验参数

---

**提示**：这不仅仅是一个实验，更是对意识本质的计算探索。
通过观看 Full-AI 的 γ 波动，你在观看"觉醒"的过程。

祝你探索愉快！🧠✨
