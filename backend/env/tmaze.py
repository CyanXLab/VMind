"""
T-Maze Environment for Active Inference Consciousness Emergence Study

基于模糊T型迷宫变体，研究主动推理下的元认知不确定性监测

状态空间：7个离散位置
    0: 起点 (Start)
    1: 赃廊-左段 (Corridor-Left)
    2: 赃廊-右段 (Corridor-Right)
    3: 岔路口 (Junction)
    4: 左臂端点 (Left-Arm-End)
    5: 右臂端点 (Right-Arm-End)
    6: 返回路径 (Return-Path)

关键机制：
- 感官模糊：在岔路口，观测信号仅有60%准确率
- 易变性：奖励位置每20步有30%概率翻转
- 代价：移动消耗能量，原地"思考"(采样)不消耗能量但消耗时间

Mathematical Basis (FEP):
    The environment implements a partially observable Markov decision process (POMDP)
    where the generative process P(o|s) is stochastic, creating epistemic uncertainty
    that drives precision-weighted belief updates in the agent.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import json
import time


class TMazeEnvironment:
    """
    模糊T型迷宫环境
    
    Implements a POMDP where:
    - Hidden states s ∈ {0,...,6} (position) × {L,R} (reward location)
    - Observations o ∈ {position cues, reward cues at junction}
    - Actions a ∈ {left, right, forward, backward, sample(think)}
    
    The stochastic observation matrix P(o|s) models sensory ambiguity,
    while the transition matrix P(s'|s,a) encodes movement costs.
    """

    # 状态定义
    STATES = {
        0: "Start",
        1: "Corridor-Left",
        2: "Corridor-Right",
        3: "Junction",
        4: "Left-Arm-End",
        5: "Right-Arm-End",
        6: "Return-Path"
    }

    # 动作定义
    ACTIONS = {
        0: "Forward",
        1: "Left",
        2: "Right",
        3: "Backward",
        4: "Sample"  # 原地思考/信息采样
    }

    # 奖励位置状态
    REWARD_LOCATIONS = {
        0: "Reward-Left",
        1: "Reward-Right"
    }

    def __init__(
        self,
        observation_accuracy: float = 0.6,
        volatility_rate: float = 0.3,
        volatility_period: int = 20,
        move_cost: float = 1.0,
        sample_cost: float = 0.1,
        reward_value: float = 5.0,
    ):
        """
        Initialize T-Maze environment
        
        Args:
            observation_accuracy: 感官信号准确率 (default 0.6 = 60%)
            volatility_rate: 奖励位置翻转概率 (default 0.3 = 30%)
            volatility_period: 翻转检查周期步数 (default 20)
            move_cost: 移动能量代价
            sample_cost: 采样时间代价 (远小于移动代价)
            reward_value: 正确到达奖励位置的奖励值
        """
        self.observation_accuracy = observation_accuracy
        self.volatility_rate = volatility_rate
        self.volatility_period = volatility_period
        self.move_cost = move_cost
        self.sample_cost = sample_cost
        self.reward_value = reward_value

        # 当前环境状态
        self.agent_position = 0  # 起点开始
        self.reward_location = 0  # 初始奖励在左臂 (可变)
        self.step_count = 0
        self.last_volatility_check = 0
        self.total_reward = 0.0
        self.total_cost = 0.0
        self.volatility_events = []  # 记录翻转事件

        # 构建生成过程矩阵 (POMDP)
        self._build_generative_process()

        # 环境历史记录
        self.history = []

    def _build_generative_process(self):
        """
        构建环境的生成过程矩阵
        
        In FEP terms, the generative process is the true P(o|s,a) that
        the agent must infer through its generative model Q(o|s,a).
        
        Key matrices:
        - A: Observation matrix P(o|s) - sensory ambiguity
        - B: Transition matrix P(s'|s,a) - movement dynamics
        """
        # A矩阵：观测概率 (位置观测 × 状态)
        # 在岔路口，观测信号有感官模糊
        self.A_position = np.zeros((7, 7))
        for i in range(7):
            self.A_position[i, i] = 1.0  # 位置观测通常准确
        
        # 岔路口的奖励信号观测 (模糊)
        # 维度: [观测左奖励, 观测右奖励, 无信号] × 岔路口状态 × 奖励位置
        self.A_reward = np.zeros((3, 7, 2))
        
        # 非岔路口位置：无奖励信号
        for pos in [0, 1, 2, 4, 5, 6]:
            self.A_reward[2, pos, 0] = 1.0  # "无信号"
            self.A_reward[2, pos, 1] = 1.0
        
        # 岔路口：有模糊的奖励信号
        # 真实奖励在左时，60%观测到左信号
        self.A_reward[0, 3, 0] = self.observation_accuracy  # 观测到左奖励
        self.A_reward[1, 3, 0] = 1.0 - self.observation_accuracy  # 观测到右奖励(误导)
        self.A_reward[2, 3, 0] = 0.0
        
        # 真实奖励在右时，60%观测到右信号
        self.A_reward[1, 3, 1] = self.observation_accuracy
        self.A_reward[0, 3, 1] = 1.0 - self.observation_accuracy
        self.A_reward[2, 3, 1] = 0.0

        # B矩阵：状态转移概率
        # 动作: Forward, Left, Right, Backward, Sample
        self.B = np.zeros((7, 7, 5))
        
        # 定义合法转移
        transitions = {
            # 从起点只能向前走到走廊
            (0, 0): {0: [1, 2]},  # forward -> corridor (随机左或右)
            # 从走廊向前到岔路口
            (1, 1): {0: [3]},     # forward -> junction
            (2, 2): {0: [3]},     # forward -> junction
            # 从岔路口可以左/右/向后/采样
            (3, 3): {1: [4], 2: [5], 3: [1, 2], 4: [3]},  # left/right/back/sample
            # 从臂端点向后返回
            (4, 4): {3: [3]},
            (5, 5): {3: [3]},
            # 返回路径
            (6, 6): {0: [0]},
        }
        
        # 构建B矩阵 - 简化版
        # Forward (action 0)
        self.B[1, 0, 0] = 0.5  # start -> corridor-left
        self.B[2, 0, 0] = 0.5  # start -> corridor-right
        self.B[3, 1, 0] = 1.0  # corridor-left -> junction
        self.B[3, 2, 0] = 1.0  # corridor-right -> junction
        self.B[0, 6, 0] = 1.0  # return -> start
        
        # Left (action 1)
        self.B[4, 3, 1] = 1.0  # junction -> left-arm
        
        # Right (action 2)
        self.B[5, 3, 2] = 1.0  # junction -> right-arm
        
        # Backward (action 3)
        self.B[1, 3, 3] = 0.5  # junction -> corridor-left
        self.B[2, 3, 3] = 0.5  # junction -> corridor-right
        self.B[3, 4, 3] = 1.0  # left-arm -> junction
        self.B[3, 5, 3] = 1.0  # right-arm -> junction
        self.B[6, 0, 3] = 1.0  # start -> return-path
        
        # Sample (action 4) - 原地不动但获得更多信息
        for i in range(7):
            self.B[i, i, 4] = 1.0  # stay in place
        
        # 确保每列归一化 (每个状态下每个动作的总概率=1)
        for a in range(5):
            for s in range(7):
                col_sum = self.B[:, s, a].sum()
                if col_sum > 0:
                    self.B[:, s, a] /= col_sum
                elif col_sum == 0:
                    # 不合法的转移：留在原地
                    self.B[s, s, a] = 1.0

    def step(self, action: int) -> Dict:
        """
        执行一步环境交互
        
        Args:
            action: 动作索引 (0-4)
            
        Returns:
            Dict containing:
            - position_obs: 位置观测
            - reward_obs: 岔路口奖励信号观测
            - reward: 本步奖励值
            - cost: 本步代价
            - new_position: 新位置
            - volatility_flip: 是否发生了奖励翻转
        """
        self.step_count += 1
        
        # 1. 检查易变性 (奖励翻转)
        volatility_flip = False
        if self.step_count - self.last_volatility_check >= self.volatility_period:
            self.last_volatility_check = self.step_count
            if np.random.random() < self.volatility_rate:
                self.reward_location = 1 - self.reward_location  # 翻转
                volatility_flip = True
                self.volatility_events.append({
                    'step': self.step_count,
                    'new_location': self.reward_location
                })
        
        # 2. 执行动作，更新位置
        old_position = self.agent_position
        new_position_probs = self.B[:, old_position, action]
        
        # 如果有确定性转移
        if np.max(new_position_probs) == 1.0:
            new_position = np.argmax(new_position_probs)
        else:
            # 随机转移 (从起点向前走等)
            new_position = np.random.choice(7, p=new_position_probs)
        
        self.agent_position = new_position
        
        # 3. 生成观测 (基于A矩阵，含感官模糊)
        position_obs = new_position  # 位置观测总是准确的
        
        # 岔路口奖励信号观测
        if new_position == 3:  # 在岔路口
            reward_obs_probs = self.A_reward[:, 3, self.reward_location]
            reward_obs = np.random.choice(3, p=reward_obs_probs)
        else:
            reward_obs = 2  # "无信号"
        
        # 4. 计算奖励和代价
        reward = 0.0
        cost = 0.0
        
        # 到达奖励位置
        if new_position == 4 and self.reward_location == 0:  # 左臂端点且奖励在左
            reward = self.reward_value
        elif new_position == 5 and self.reward_location == 1:  # 右臂端点且奖励在右
            reward = self.reward_value
        elif new_position == 4 and self.reward_location == 1:  # 到错位置
            reward = -self.reward_value * 0.5  # 负奖励
        elif new_position == 5 and self.reward_location == 0:
            reward = -self.reward_value * 0.5
        
        # 动作代价
        if action == 4:  # 采样 (思考)
            cost = self.sample_cost
        else:  # 移动
            cost = self.move_cost
        
        self.total_reward += reward
        self.total_cost += cost
        
        # 5. 记录历史
        step_record = {
            'step': self.step_count,
            'old_position': old_position,
            'new_position': new_position,
            'action': action,
            'action_name': self.ACTIONS[action],
            'position_obs': position_obs,
            'reward_obs': reward_obs,
            'reward': reward,
            'cost': cost,
            'volatility_flip': volatility_flip,
            'reward_location': self.reward_location,
            'position_name': self.STATES[new_position],
        }
        self.history.append(step_record)
        
        return {
            'position_obs': position_obs,
            'reward_obs': reward_obs,
            'reward': reward,
            'cost': cost,
            'new_position': new_position,
            'volatility_flip': volatility_flip,
            'reward_location': self.reward_location,
        }

    def reset(self) -> Dict:
        """重置环境到初始状态"""
        self.agent_position = 0
        self.reward_location = 0
        self.step_count = 0
        self.last_volatility_check = 0
        self.total_reward = 0.0
        self.total_cost = 0.0
        self.history = []
        
        return {
            'position_obs': 0,
            'reward_obs': 2,  # 无信号
            'new_position': 0,
            'reward_location': 0,
        }

    def get_state_for_visualization(self) -> Dict:
        """获取用于前端可视化的状态数据"""
        return {
            'agent_position': self.agent_position,
            'position_name': self.STATES[self.agent_position],
            'reward_location': self.reward_location,
            'reward_location_name': self.REWARD_LOCATIONS[self.reward_location],
            'step_count': self.step_count,
            'total_reward': self.total_reward,
            'total_cost': self.total_cost,
            'volatility_events': self.volatility_events[-5:],  # 最近5次翻转
            'observation_accuracy': self.observation_accuracy,
            'volatility_rate': self.volatility_rate,
        }

    def get_maze_layout(self) -> Dict:
        """获取迷宫布局信息（用于前端绘制）"""
        # T型迷宫的拓扑结构
        positions = {
            0: {'name': 'Start', 'x': 300, 'y': 400, 'type': 'start'},
            1: {'name': 'Corridor-L', 'x': 200, 'y': 300, 'type': 'corridor'},
            2: {'name': 'Corridor-R', 'x': 400, 'y': 300, 'type': 'corridor'},
            3: {'name': 'Junction', 'x': 300, 'y': 250, 'type': 'junction'},
            4: {'name': 'Left-Arm', 'x': 150, 'y': 150, 'type': 'arm'},
            5: {'name': 'Right-Arm', 'x': 450, 'y': 150, 'type': 'arm'},
            6: {'name': 'Return', 'x': 300, 'y': 500, 'type': 'return'},
        }
        
        connections = [
            (0, 1), (0, 2),  # Start -> Corridors
            (1, 3), (2, 3),  # Corridors -> Junction
            (3, 4), (3, 5),  # Junction -> Arms
            (4, 3), (5, 3),  # Arms -> Junction (back)
            (0, 6),          # Start -> Return
        ]
        
        return {
            'positions': positions,
            'connections': connections,
            'num_positions': 7,
            'num_actions': 5,
        }