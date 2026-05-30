"""
调试版本：显示 PE、gamma 和犹豫详细信息
"""

import sys
sys.path.insert(0, 'backend')

from agents.full_agent import FullActiveInferenceAgent, FixedPrecisionAgent, ReactiveThresholdAgent
from env.tmaze import TMazeEnvironment
import numpy as np


def run_debug_experiment():
    """运行单个 trial 的调试输出"""
    env = TMazeEnvironment()
    agent = FullActiveInferenceAgent('Full-AI')
    
    print("=" * 80)
    print("Full-AI 调试 - 单次 Trial（含策略熵和 Gamma 方差）")
    print("=" * 80)
    
    # 重置
    agent.reset()
    obs = env.reset()
    
    for step in range(15):
        pos_obs = obs['position_obs']
        reward_obs = obs['reward_obs']
        
        print(f"\nStep {step+1}:")
        print(f"  位置: {env.agent_position}, 观测: pos={pos_obs}, reward={reward_obs}")
        
        # 主动推理
        action = agent.step((pos_obs, reward_obs))
        
        print(f"  PE: {agent.prediction_error:.6f}")
        print(f"  Gamma 前: {agent.precision_history[-2] if len(agent.precision_history) >= 2 else 4.0:.6f}")
        
        # 计算策略熵
        entropy = -np.sum(agent.action_posterior * np.log(agent.action_posterior + 1e-10))
        max_entropy = np.log(agent.num_actions)
        normalized_entropy = entropy / max_entropy
        
        print(f"  策略熵: {entropy:.6f}, 归一化: {normalized_entropy:.6f}")
        print(f"  Action Posterior: {agent.action_posterior}")
        print(f"  Log(num_actions): {np.log(agent.num_actions):.6f}")
        
        # 更新精度
        agent.update_precision()
        print(f"  Gamma 后: {agent.precision_gamma:.6f} (delta={agent.precision_gamma - agent.precision_history[-2] if len(agent.precision_history) >= 2 else 0:.6f})")
        
        # 计算 gamma 方差
        if len(agent.gamma_inference_history) > 1:
            recent_gamma = agent.gamma_inference_history[-5:]
            gamma_variance = np.std(recent_gamma)
            print(f"  Gamma 历史(最后5个): {[f'{g:.4f}' for g in recent_gamma]}")
            print(f"  Gamma 方差: {gamma_variance:.6f}")
        
        # 检测犹豫
        old_hesitation_count = len(agent.hesitation_events)
        agent._detect_hesitation()
        
        if len(agent.hesitation_events) > old_hesitation_count:
            print(f"  ✓ 犹豫检测到！")
        
        # 环境步
        result = env.step(action)
        if isinstance(result, tuple):
            obs = result[0] if len(result) > 0 else obs
        else:
            obs = result
        
        print(f"  动作: {action}, 新位置: {env.agent_position}")
    
    print("\n" + "=" * 80)
    print(f"总犹豫次数: {len(agent.hesitation_events)}")
    print("=" * 80)


if __name__ == "__main__":
    run_debug_experiment()

