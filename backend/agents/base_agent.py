"""
Base Agent Class for Active Inference Consciousness Study
使用 inferactively-pymdp 实现

所有智能体的基类，定义统一的接口规范。
核心理论依据：在 FEP 框架下，智能体的行为由最小化预期自由能 (EFE) 驱动。

pymdp 格式要求：
- A[m]: (batch, num_obs[m], num_states[0], num_states[1], ...) 根据 A_dependencies
- B[f]: (batch, num_states[f], num_states[f], num_controls[f])
- C[m]: (batch, num_obs[m])
- D[f]: (batch, num_states[f])
"""

import jax.numpy as jnp
import jax
import numpy as np
from typing import Dict, List, Optional, Tuple
from abc import ABC, abstractmethod
from pymdp.agent import Agent
import time


class BaseAgent(ABC):
    """
    主动推理智能体基类 - pymdp 实现
    
    Implements the minimal generative model required for consciousness emergence:
    - Hierarchical belief updating (state inference + precision inference)
    - Expected Free Energy minimization for action selection
    - Precision-weighted prediction error as "consciousness" correlate
    """

    def __init__(
        self,
        name: str,
        num_positions: int = 7,
        num_reward_obs: int = 3,  # 奖励观测模态：无信号、左信号、右信号
        num_reward_locs: int = 2,  # 奖励位置因子：左岔路、右岔路
        num_actions: int = 5,
        observation_accuracy_prior: float = 0.6,
        planning_horizon: int = 3,
        gamma: float = 4.0,
    ):
        self.name = name
        self.num_positions = num_positions
        self.num_reward_obs = num_reward_obs
        self.num_reward_locs = num_reward_locs
        self.num_actions = num_actions
        self.observation_accuracy_prior = observation_accuracy_prior
        self.planning_horizon = planning_horizon
        self.gamma_initial = gamma
        
        # 内部状态追踪 (用于可视化，numpy 格式)
        self.step_count = 0
        self.current_position_belief = np.ones(num_positions) / num_positions
        
        # 关键内部变量（用于可视化）
        self.precision_gamma = gamma  # 后验精度 γ
        self.prediction_error = 0.0  # 预测误差 PE
        self.info_gain = 0.0  # 信息增益（好奇心驱动）
        self.efe_values = np.zeros(num_actions)  # 各动作的 EFE 值
        self.action_posterior = np.ones(num_actions) / num_actions  # 策略后验
        
        # 行为记录
        self.hesitation_events = []  # 犹豫事件日志
        self.action_history = []
        self.precision_history = [gamma]
        self.pe_history = [0.0]
        self.info_gain_history = [0.0]
        
        # 状态推断历史（用于计算 PE）
        self.qs_prev = None
        
        # 初始化 pymdp Agent
        self._build_pymdp_agent()
    
    def _build_pymdp_agent(self):
        """
        构建 pymdp Agent
        
        状态因子：
        - 位置因子：7 个位置 (0-6)
        - 奖励位置因子：2 个位置 (左岔路 0 或右岔路 1)
        
        观测模态：
        - 位置观测模态：7 个观测 (对应当前位置)
        - 奖励信号模态：3 个观测 (无信号、左信号、右信号)
        
        动作：
        - 0: 保持
        - 1: 向左移
        - 2: 向右移
        - 3: 进入左岔路
        - 4: 进入右岔路
        
        pymdp 格式要求：
        - A[m]: (batch, num_obs[m], num_states[0], num_states[1]) 根据 A_dependencies
        - B[f]: (batch, num_states[f], num_states[f], num_controls[f])
        - C[m]: (batch, num_obs[m])
        - D[f]: (batch, num_states[f])
        """
        batch_size = 1
        
        # === A 矩阵：观测概率 P(o|s) ===
        # 格式：A[m] = (batch, num_obs[m], num_states[0], num_states[1])
        # A_dependencies = [[0, 1], [0, 1]] 表示两个观测模态都依赖两个状态因子
        
        # 模态 0: 位置观测 (batch, num_positions, num_positions, num_reward_locs)
        # 位置观测确定性：观测到的位置就是真实位置
        A_pos = jnp.zeros((batch_size, self.num_positions, self.num_positions, self.num_reward_locs))
        for pos in range(self.num_positions):
            for rew_loc in range(self.num_reward_locs):
                A_pos = A_pos.at[0, pos, pos, rew_loc].set(1.0)
        
        # 模态 1: 奖励信号观测 (batch, num_reward_obs, num_positions, num_reward_locs)
        # 非岔路口 (位置!=3): 无信号 (观测 2)
        # 岔路口 (位置==3): 根据奖励位置给出信号
        A_reward = jnp.zeros((batch_size, self.num_reward_obs, self.num_positions, self.num_reward_locs))
        for pos in range(self.num_positions):
            for rew_loc in range(self.num_reward_locs):
                if pos != 3:  # 非岔路口
                    A_reward = A_reward.at[0, 2, pos, rew_loc].set(1.0)  # 无信号
                else:  # 岔路口
                    if rew_loc == 0:  # 奖励在左岔路
                        A_reward = A_reward.at[0, 0, pos, rew_loc].set(self.observation_accuracy_prior)  # 左信号
                        A_reward = A_reward.at[0, 1, pos, rew_loc].set(1.0 - self.observation_accuracy_prior)  # 右信号 (噪声)
                    else:  # 奖励在右岔路
                        A_reward = A_reward.at[0, 1, pos, rew_loc].set(self.observation_accuracy_prior)  # 右信号
                        A_reward = A_reward.at[0, 0, pos, rew_loc].set(1.0 - self.observation_accuracy_prior)  # 左信号 (噪声)
        
        A = [A_pos, A_reward]
        
        # === B 矩阵：转移概率 P(s'|s,a) ===
        # 格式：B[f] = (batch, num_states[f], num_states[f], num_controls[f])
        # axis=0: next state s', axis=1: current state s, axis=2: control
        # 必须确保：对于每个 (s, a)，sum over s' 的概率和为 1
        
        # 因子 0: 位置因子 (batch, num_positions, num_positions, num_actions)
        B_pos = jnp.zeros((batch_size, self.num_positions, self.num_positions, self.num_actions))
        
        # 动作 0: 保持原地
        for pos in range(self.num_positions):
            B_pos = B_pos.at[0, pos, pos, 0].set(1.0)
        
        # 动作 1: 向左移 (位置循环)
        for pos in range(self.num_positions):
            next_pos = (pos - 1) % self.num_positions
            B_pos = B_pos.at[0, next_pos, pos, 1].set(1.0)
        
        # 动作 2: 向右移 (位置循环)
        for pos in range(self.num_positions):
            next_pos = (pos + 1) % self.num_positions
            B_pos = B_pos.at[0, next_pos, pos, 2].set(1.0)
        
        # 动作 3: 进入左岔路 (从岔路口位置 3 到岔路终点位置 5)
        B_pos = B_pos.at[0, 5, 3, 3].set(1.0)
        for pos in range(self.num_positions):
            if pos != 3:
                B_pos = B_pos.at[0, pos, pos, 3].set(1.0)  # 其他位置保持
        
        # 动作 4: 进入右岔路 (从岔路口位置 3 到岔路终点位置 6)
        B_pos = B_pos.at[0, 6, 3, 4].set(1.0)
        for pos in range(self.num_positions):
            if pos != 3:
                B_pos = B_pos.at[0, pos, pos, 4].set(1.0)  # 其他位置保持
        
        # 因子 1: 奖励位置因子 (batch, num_reward_locs, num_reward_locs, num_actions)
        # 奖励位置不随动作变化（环境属性）
        B_reward_loc = jnp.zeros((batch_size, self.num_reward_locs, self.num_reward_locs, self.num_actions))
        for rew_loc in range(self.num_reward_locs):
            for action in range(self.num_actions):
                B_reward_loc = B_reward_loc.at[0, rew_loc, rew_loc, action].set(1.0)
        
        B = [B_pos, B_reward_loc]
        
        # === C 向量：观测偏好 ===
        # 模态 0: 位置偏好 - 偏好岔路终点（位置 5 或 6）
        C_pos = jnp.zeros((batch_size, self.num_positions))
        C_pos = C_pos.at[0, 5].set(2.0)  # 左岔路终点
        C_pos = C_pos.at[0, 6].set(2.0)  # 右岔路终点
        
        # 模态 1: 奖励信号偏好 - 无偏好（信息驱动）
        C_reward = jnp.zeros((batch_size, self.num_reward_obs))
        
        C = [C_pos, C_reward]
        
        # === D 向量：初始状态分布 ===
        # 因子 0: 位置 - 从位置 0 开始
        D_pos = jnp.zeros((batch_size, self.num_positions))
        D_pos = D_pos.at[0, 0].set(1.0)
        
        # 因子 1: 奖励位置 - 均匀分布（未知）
        D_reward_loc = jnp.ones((batch_size, self.num_reward_locs)) / self.num_reward_locs
        
        D = [D_pos, D_reward_loc]
        
        # 控制因子：只有位置因子可控
        control_fac_idx = [0]
        
        # A_dependencies: 每个观测模态依赖于哪些状态因子
        # 模态 0(位置观测) 依赖因子 0(位置) 和因子 1(奖励位置)
        # 模态 1(奖励信号) 依赖因子 0(位置) 和因子 1(奖励位置)
        A_dependencies = [[0, 1], [0, 1]]
        
        # 创建 Agent
        self.pymdp_agent = Agent(
            A=A, B=B, C=C, D=D,
            gamma=self.gamma_initial,
            control_fac_idx=control_fac_idx,
            A_dependencies=A_dependencies
        )
        
        # 存储矩阵引用（用于后续计算）
        self.A = A
        self.B = B
        self.C = C
        self.D = D
    
    def infer_states(self, observation):
        """
        状态推断
        
        Args:
            observation: (position_obs, reward_signal_obs) 元组或字典
                - 元组：(pos_obs, reward_obs)
                - 字典：{'position_obs': pos, 'reward_obs': reward}
        
        Returns:
            qs: 状态后验分布列表
        """
        # 解析观测（兼容两种格式）
        if isinstance(observation, dict):
            pos_obs = observation['position_obs']
            reward_obs = observation['reward_obs']
        else:
            pos_obs, reward_obs = observation[0], observation[1]
        
        # 构建观测向量 (one-hot)
        obs_pos = jnp.zeros((1, self.num_positions))
        obs_pos = obs_pos.at[0, pos_obs].set(1.0)
        
        obs_reward = jnp.zeros((1, self.num_reward_obs))
        obs_reward = obs_reward.at[0, reward_obs].set(1.0)
        
        obs = [obs_pos, obs_reward]
        
        # 获取先验
        if self.qs_prev is None:
            prior = self.pymdp_agent.D
        else:
            # 从上一步推断结果提取先验
            prior = [self.qs_prev[0][:, 0, :], self.qs_prev[1][:, 0, :]]
        
        # 状态推断
        qs = self.pymdp_agent.infer_states(obs, prior)
        
        # 计算预测误差
        if self.qs_prev is not None:
            # KL 散度作为 PE 度量
            pe = self._compute_prediction_error(qs, self.qs_prev)
            self.prediction_error = float(pe)
            self.pe_history.append(self.prediction_error)
        
        self.qs_prev = qs
        
        # 更新 numpy 格式的信念（用于可视化）
        # 位置信念：在所有奖励位置上求和
        pos_belief = np.zeros(self.num_positions)
        for pos in range(self.num_positions):
            for rew_loc in range(self.num_reward_locs):
                state_idx = pos * self.num_reward_locs + rew_loc
                pos_belief[pos] += float(qs[0][0, 0, state_idx])
        self.current_position_belief = pos_belief
        
        return qs
    
    def _compute_prediction_error(self, qs_new: List[jnp.ndarray], qs_old: List[jnp.ndarray]) -> jnp.ndarray:
        """
        计算预测误差（KL 散度）
        
        PE = KL[q_new(s) || q_old(s)]
        
        高 PE 表示：观测与预期产生了显著的信念更新
        这种不匹配驱动精度参数 γ 的动态调整
        """
        if qs_old is None or len(qs_old) == 0:
            # 如果没有旧信念，使用 D（先验）作为参考
            # 使用 log 来放大差异
            q_new_pos = qs_new[0][0, 0, :]  # (num_positions*num_reward_locs,)
            
            # 创建近似的先验（均匀分布）
            prior = jnp.ones_like(q_new_pos) / jnp.sum(jnp.ones_like(q_new_pos))
            
            # KL divergence
            kl = jnp.sum(q_new_pos * (jnp.log(q_new_pos + 1e-10) - jnp.log(prior + 1e-10)))
            return jnp.maximum(kl, 0.1)  # 至少返回 0.1 以产生初始 gamma 动态
        
        # 位置因子的 KL 散度
        q_new = qs_new[0][0, 0, :]
        q_old = qs_old[0][0, 0, :]
        
        # 标准 KL divergence
        kl = jnp.sum(q_new * (jnp.log(q_new + 1e-10) - jnp.log(q_old + 1e-10)))
        
        # 确保 KL 不会太小（产生约束的非零 PE）
        return jnp.maximum(jnp.abs(kl), 0.01)
    
    def infer_policies(self, qs: List[jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        策略推断
        
        Returns:
            G: Expected Free Energy (负 EFE)
            policies: 策略矩阵
        """
        G, policies = self.pymdp_agent.infer_policies(qs)
        
        # 更新 EFE 值（用于可视化）
        self.efe_values = -np.array(G[0])  # 转换为 numpy
        
        # 计算信息增益（epistemic value）
        # EFE = Risk + Ambiguity - InfoGain
        # InfoGain 可以从 EFE 分解中提取（简化：用最大 EFE 与最小 EFE 差值）
        self.info_gain = float(jnp.max(G[0]) - jnp.min(G[0]))
        self.info_gain_history.append(self.info_gain)
        
        # 存储 policies 以便后续使用
        self.policies = policies
        
        return G, policies
    
    def select_action(self, G: jnp.ndarray, policies) -> int:
        """
        动作选择
        
        Args:
            G: Expected Free Energy，形状 (1, num_policies)
               其中 num_policies = num_actions 对于单步决策
            policies: 策略矩阵
        
        Returns:
            action: 选择的动作索引
        """
        # G 形状是 (1, num_policies)，我们需要获取第一步的动作分布
        # 对于规划地平线为 H 和 num_actions = n_a 的情况，num_policies = n_a^H
        # 但第一步的动作是通过将 G reshape 为 (num_actions, n_a^(H-1)) 来提取的
        
        # 简化：假设 G 包含第一步的 num_actions 个策略
        # 我们取前 self.num_actions 个作为第一步的 EFE
        num_policies_per_action = G.shape[-1] // self.num_actions
        first_step_efe = G[0, :self.num_actions] if num_policies_per_action > 1 else G[0]
        
        # 计算策略后验（G 是 EFE，应该最小化，所以使用 -G）
        q_pi = jax.nn.softmax(-first_step_efe * self.precision_gamma)
        self.action_posterior = np.array(q_pi)
        
        # 选择最小 G 的策略（最优策略）
        best_policy_idx = int(jnp.argmin(first_step_efe))
        
        # policies 可能是 jnp.ndarray 而不是 Policies 对象
        if hasattr(policies, 'policy_arr'):
            action = int(policies.policy_arr[best_policy_idx, 0])
        else:
            # policies 是普通数组，取第一步的动作
            action = int(policies[best_policy_idx, 0])
        
        return action
    
    def step(self, observation: Tuple[int, int]) -> int:
        """
        完整主动推理循环
        
        Args:
            observation: (position_obs, reward_signal_obs)
        
        Returns:
            action: 选择的动作
        """
        # 解析观测（兼容多种格式）
        if isinstance(observation, dict):
            pos_obs = observation['position_obs']
            reward_obs = observation['reward_obs']
        else:
            pos_obs = observation[0]
            reward_obs = observation[1] if len(observation) > 1 else 2
            
        current_obs = {'position_obs': pos_obs, 'reward_obs': reward_obs}
        
        # 1. 状态推断
        qs = self.infer_states(current_obs)
        
        # 2. 策略推断
        G, policies = self.infer_policies(qs)
        
        # 3. 动作选择
        action = self.select_action(G, policies)
        
        # 4. 记录
        self.step_count += 1
        self.action_history.append(action)
        self.precision_history.append(self.precision_gamma)
        
        return action
    
    def reset(self):
        """重置智能体状态"""
        self.step_count = 0
        self.current_position_belief = np.ones(self.num_positions) / self.num_positions
        self.precision_gamma = self.gamma_initial
        self.prediction_error = 0.0
        self.info_gain = 0.0
        self.efe_values = np.zeros(self.num_actions)
        self.action_posterior = np.ones(self.num_actions) / self.num_actions
        self.hesitation_events = []
        self.action_history = []
        self.precision_history = [self.gamma_initial]
        self.pe_history = [0.0]
        self.info_gain_history = [0.0]
        self.qs_prev = None
    
    def get_visualization_state(self) -> dict:
        """
        获取用于前端可视化的完整状态
        
        Returns:
            dict: 包含所有可视化所需字段
        """
        # 计算光环颜色（γ → 颜色映射）
        # γ 低 → 红色（怀疑），γ 高 → 蓝色（确信）
        gamma_norm = min(max((self.precision_gamma - 1.0) / 15.0, 0), 1)
        halo_color = {
            'r': int(255 * (1 - gamma_norm)),
            'g': int(128 + 127 * gamma_norm * 0.5),
            'b': int(255 * gamma_norm),
        }
        
        # 脉冲频率（PE → 频率）
        pulse_frequency = 1.0 + self.prediction_error * 3.0
        
        # 信念探照灯宽度（信息增益 → 宽度）
        beam_width = min(self.info_gain * 60, 45)
        
        # 奖励信念
        pos_belief = self.current_position_belief
        reward_belief_left = np.sum(pos_belief * 0.5)  # 简化
        reward_belief = [0.5, 0.5]
        if self.qs_prev is not None:
            rew_belief_q = self.qs_prev[1][0, 0, :]
            reward_belief = [float(rew_belief_q[0]), float(rew_belief_q[1])]
        
        return {
            'name': self.name,
            'step_count': self.step_count,
            'precision_gamma': float(self.precision_gamma),
            'prediction_error': float(self.prediction_error),
            'info_gain': float(self.info_gain),
            'action_posterior': self.action_posterior.tolist() if hasattr(self.action_posterior, 'tolist') else list(self.action_posterior),
            'position_belief': self.current_position_belief.tolist() if hasattr(self.current_position_belief, 'tolist') else list(self.current_position_belief),
            'hesitation_count': len(self.hesitation_events),
            'is_hesitating': len(self.hesitation_events) > 0 and self.hesitation_events[-1].get('step') == self.step_count if self.hesitation_events else False,
            'pe_history': [float(p) for p in self.pe_history[-20:]],
            'precision_history': [float(p) for p in self.precision_history[-20:]],
            'info_gain_history': [float(p) for p in self.info_gain_history[-20:]],
            'halo_color': halo_color,
            'pulse_frequency': pulse_frequency,
            'beam_width': beam_width,
            'reward_belief': reward_belief,
        }
    
    @abstractmethod
    def update_precision(self, **kwargs):
        """
        更新精度参数 γ
        
        子类必须实现此方法来定义不同的γ动态机制
        """
        pass
