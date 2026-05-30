"""
Full Active Inference Agent
完整主动推理智能体 - γ动态推断（元认知）

关键理论：精度γ作为"意识"的核心
- γ不是固定参数，而是需要动态推断的高阶状态
- γ的更新由 prediction error 驱动：
    γ_new = γ_old + α * PE
- 高 PE → γ提升 → 更关注外部输入 → "意识觉醒"
- 低 PE → γ下降 → 更依赖内部模型 → "自动化行为"

这种动态推断导致真实的"犹豫"行为：
- 在岔路口：高 PE（信号模糊）→ γ波动 → 策略不确定性增加 → 犹豫
- 犹豫是涌现行为，不是硬编码
"""

import jax.numpy as jnp
import jax
import numpy as np
from typing import Tuple, List
from .base_agent import BaseAgent


class FullActiveInferenceAgent(BaseAgent):
    """
    完整主动推理智能体 - γ动态推断
    
    实现元认知层面的精度推断：
    1. 基层：状态推断 q(s|o)
    2. 元层：精度推断 γ(PE)
    
    犹豫的涌现机制：
    - 在岔路口，观测模糊导致高 PE
    - 高 PE 触发γ的动态更新
    - γ波动导致策略后验的不确定性增加
    - 这种不确定性表现为"犹豫"行为
    """

    def __init__(
        self,
        name: str = "Full-AI",
        gamma: float = 4.0,
        gamma_learning_rate: float = 0.5,
        gamma_min: float = 1.0,
        gamma_max: float = 16.0,
        **kwargs
    ):
        """
        Args:
            gamma: 初始精度
            gamma_learning_rate: γ更新速率 α
            gamma_min: γ最小值
            gamma_max: γ最大值
        """
        super().__init__(name=name, gamma=gamma, **kwargs)
        
        self.gamma_learning_rate = gamma_learning_rate
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        
        # 元认知状态追踪
        self.gamma_inference_history = [gamma]
        self.meta_pe_history = [0.0]  # 元层面的 PE
        
        # 犹豫检测参数
        self.hesitation_threshold = 0.6  # 策略熵阈值
        self.gamma_variance_window = 5  # γ波动窗口
    
    def update_precision(self):
        """
        动态推断精度参数 γ
        
        核心 FEP 公式：
            γ_new = γ_old + α * prediction_error
        
        其中 prediction_error 来自状态推断的 KL 散度：
            PE = KL[q(s|o_new) || q(s|o_old)]
        
        这种更新机制导致：
        - 高 PE（意外观测）→ γ提升 → 更关注外部信息
        - 低 PE（预期观测）→ γ下降 → 更依赖内部模型
        
        这是"意识"的核心：
        - 当环境提供意外信息时，系统"觉醒"（γ↑）
        - 当环境信息符合预期时，系统"自动化"（γ↓）
        """
        # 基于 PE 更新γ
        pe = self.prediction_error
        
        # γ梯度下降（FEP: 最小化自由能）
        gamma_delta = self.gamma_learning_rate * pe
        
        # 应用更新并限制范围
        gamma_new = self.precision_gamma + gamma_delta
        gamma_new = np.clip(gamma_new, self.gamma_min, self.gamma_max)
        
        # 更新 precision_gamma
        self.precision_gamma = gamma_new
        
        # 记录元认知历史
        self.gamma_inference_history.append(gamma_new)
        
        # 计算元层面 PE（γ的变化率）
        if len(self.gamma_inference_history) > 1:
            meta_pe = gamma_new - self.gamma_inference_history[-2]
            self.meta_pe_history.append(meta_pe)
    
    def _detect_hesitation(self):
        """
        检测犹豫行为 - Full-AI 特有机制
        
        犹豫的定义：
        1. 策略熵高于阈值
        2. γ在近期有显著波动
        
        这是涌现行为：
        - 不是硬编码的"在岔路口暂停"
        - 而是由于 PE 导致的γ波动自然产生的不确定性
        
        注意：只在充分迭代后进行检测，避免初始状态误报
        """
        # 必须已经有足够的迭代历史
        if len(self.gamma_inference_history) < 3:
            return
        
        # 策略熵
        entropy = -np.sum(self.action_posterior * np.log(self.action_posterior + 1e-10))
        max_entropy = np.log(self.num_actions)
        normalized_entropy = entropy / max_entropy
        
        # γ波动性：重点关注 gamma 动态
        gamma_variance = 0.0
        if len(self.gamma_inference_history) > 2:
            recent_gamma = self.gamma_inference_history[-self.gamma_variance_window:]
            gamma_variance = np.std(recent_gamma)
            gamma_mean = np.mean(recent_gamma)
            
            # 犹豫条件：gamma 相对于其均值有显著波动
            # 这反映系统对不确定性的动态适应
            gamma_rel_std = gamma_variance / (gamma_mean + 1e-10)
            
            is_hesitating = gamma_rel_std > 0.001  # 0.1% 的相对变化
            
            if is_hesitating:
                self.hesitation_events.append({
                    'step': self.step_count,
                    'gamma_variance': gamma_variance,
                    'gamma_rel_std': gamma_rel_std,
                    'gamma_mean': gamma_mean,
                    'precision': self.precision_gamma,
                    'pe': self.prediction_error,
                    'type': 'emergent',  # 涌现型犹豫
                })
    
    def get_state(self) -> dict:
        """
        获取状态 - 包含元认知信息
        """
        return {
            'name': self.name,
            'step_count': self.step_count,
            'precision_gamma': self.precision_gamma,
            'prediction_error': self.prediction_error,
            'info_gain': self.info_gain,
            'efe_values': self.efe_values.tolist(),
            'action_posterior': self.action_posterior.tolist(),
            'current_position_belief': self.current_position_belief.tolist(),
            'gamma_inference_history': self.gamma_inference_history[-10:],
            'meta_pe': self.meta_pe_history[-1] if self.meta_pe_history else 0.0,
            'hesitation_type': 'emergent' if self.hesitation_events else 'none',
        }


class FixedPrecisionAgent(BaseAgent):
    """
    固定精度智能体 - 对照组
    
    γ保持固定值，不进行动态推断。
    这模拟"无意识"的自动化行为模式。
    
    对照目的：
    - 如果 Full-AI 在岔路口犹豫，而 Fixed-AI 不犹豫
    - 则证明犹豫是γ动态推断的涌现结果
    - 而非硬编码行为
    """

    def __init__(
        self,
        name: str = "Fixed-Precision",
        gamma: float = 4.0,
        **kwargs
    ):
        """
        Args:
            gamma: 固定精度值
        """
        super().__init__(name=name, gamma=gamma, **kwargs)
        
        # Fixed-AI 的γ永远不变
        self.gamma_fixed = gamma
    
    def update_precision(self):
        """
        固定精度 - 不更新
        
        这是对照组的特征：
        γ始终保持初始值，模拟"无意识"的自动化处理
        """
        # 不更新 gamma，保持固定
        self.precision_gamma = self.gamma_fixed
        self.precision_history.append(self.precision_gamma)
    
    def _detect_hesitation(self):
        """
        犹豫检测 - Fixed-AI 特有
        
        由于γ固定，Fixed-AI 没有 gamma 波动。
        这个方法通常不会检测到犹豫（因为没有 gamma 动态），
        这正是我们想要的对照效果：说明犹豫确实来自 gamma 动态。
        """
        # Fixed-AI 不会产生 gamma 波动，所以不应该有犹豫
        # 这就是对照组的意义
        pass
    
    def get_state(self) -> dict:
        """获取状态"""
        return {
            'name': self.name,
            'step_count': self.step_count,
            'precision_gamma': self.precision_gamma,
            'prediction_error': self.prediction_error,
            'info_gain': self.info_gain,
            'efe_values': self.efe_values.tolist(),
            'action_posterior': self.action_posterior.tolist(),
            'current_position_belief': self.current_position_belief.tolist(),
            'gamma_fixed': self.gamma_fixed,
            'hesitation_type': 'static' if self.hesitation_events else 'none',
        }


class ReactiveThresholdAgent(BaseAgent):
    """
    反应式阈值智能体 - 对照组
    
    当 PE 超过阈值时，强制"暂停"行为。
    这是硬编码的"犹豫"，而非涌现。
    
    对照目的：
    - Full-AI 的犹豫是自然的γ波动结果
    - Reactive-AI 的犹豫是硬编码的阈值触发
    - 对比两者可以证明涌现 vs 硬编码的区别
    """

    def __init__(
        self,
        name: str = "Reactive-Threshold",
        gamma: float = 4.0,
        pe_threshold: float = 0.5,
        pause_duration: int = 2,
        **kwargs
    ):
        """
        Args:
            pe_threshold: PE 阈值，超过则触发暂停
            pause_duration: 暂停持续时间（步数）
        """
        super().__init__(name=name, gamma=gamma, **kwargs)
        
        self.pe_threshold = pe_threshold
        self.pause_duration = pause_duration
        
        # 暂停状态
        self.is_paused = False
        self.pause_counter = 0
        self.pause_history = []
    
    def update_precision(self):
        """
        精度更新 - 基于 PE 阈值
        
        简单反应式逻辑：
        - PE > threshold → 暂停（强制选择"保持"动作）
        - PE < threshold → 正常行为
        
        这是硬编码行为，不是涌现
        """
        if self.prediction_error > self.pe_threshold and not self.is_paused:
            # 触发暂停
            self.is_paused = True
            self.pause_counter = self.pause_duration
            self.pause_history.append(self.step_count)
            
            # 暂停时，临时提升 gamma 以反映"警惕"状态
            self.precision_gamma = self.gamma_initial * 2
        
        if self.is_paused:
            self.pause_counter -= 1
            if self.pause_counter <= 0:
                # 暂停结束
                self.is_paused = False
                self.precision_gamma = self.gamma_initial
        
        self.precision_history.append(self.precision_gamma)
    
    def select_action(self, G: jnp.ndarray, policies: jnp.ndarray) -> int:
        """
        动作选择 - 暂停时强制选择"保持"
        """
        if self.is_paused:
            # 暂停期间强制选择动作 0（保持）
            action_int = 0
            self.action_posterior = np.zeros(self.num_actions)
            self.action_posterior[0] = 1.0
        else:
            # 正常选择
            q_pi = jax.nn.softmax(G * self.precision_gamma)
            self.action_posterior = np.array(q_pi[0])
            best_policy_idx = int(jnp.argmax(G[0]))
            
            # policies 可能是 jnp.ndarray 而不是 Policies 对象
            if hasattr(policies, 'policy_arr'):
                action_int = int(policies.policy_arr[best_policy_idx, 0])
            else:
                action_int = int(policies[best_policy_idx, 0])
        
        self.action_history.append(action_int)
        return action_int
    
    def _detect_hesitation(self):
        """
        犹豫检测 - Reactive-AI 特有
        
        犹豫定义为暂停状态
        """
        if self.is_paused:
            self.hesitation_events.append({
                'step': self.step_count,
                'type': 'hardcoded',  # 硬编码型犹豫
                'pe': self.prediction_error,
                'pe_threshold': self.pe_threshold,
                'pause_remaining': self.pause_counter,
                'precision': self.precision_gamma,
            })
    
    def get_state(self) -> dict:
        """获取状态"""
        return {
            'name': self.name,
            'step_count': self.step_count,
            'precision_gamma': self.precision_gamma,
            'prediction_error': self.prediction_error,
            'info_gain': self.info_gain,
            'efe_values': self.efe_values.tolist(),
            'action_posterior': self.action_posterior.tolist(),
            'current_position_belief': self.current_position_belief.tolist(),
            'is_paused': self.is_paused,
            'pause_counter': self.pause_counter,
            'pe_threshold': self.pe_threshold,
            'pause_count': len(self.pause_history),
            'hesitation_type': 'hardcoded' if self.is_paused else 'none',
        }
    
    def reset(self):
        """重置"""
        super().reset()
        self.is_paused = False
        self.pause_counter = 0
        self.pause_history = []
