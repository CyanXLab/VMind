"""
Agents Package for Active Inference Consciousness Study

提供三种智能体实现：
- FullActiveInferenceAgent: 完整主动推理，γ动态推断（涌现型犹豫）
- FixedPrecisionAgent: 固定精度对照组（无犹豫）
- ReactiveThresholdAgent: 反应式阈值对照组（硬编码犹豫）
"""

from .base_agent import BaseAgent
from .full_agent import FullActiveInferenceAgent, FixedPrecisionAgent, ReactiveThresholdAgent

__all__ = [
    'BaseAgent',
    'FullActiveInferenceAgent',
    'FixedPrecisionAgent',
    'ReactiveThresholdAgent',
]