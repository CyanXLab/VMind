"""
测试三个智能体的行为差异

验证：
1. Full-AI 在岔路口会因γ动态推断而犹豫
2. Fixed-Precision 不会犹豫（γ固定）
3. Reactive-Threshold 会硬编码暂停
"""

import sys
sys.path.insert(0, 'backend')

from agents.full_agent import FullActiveInferenceAgent, FixedPrecisionAgent, ReactiveThresholdAgent
from env.tmaze import TMazeEnvironment

def run_experiment():
    """运行 T 迷宫实验"""
    print("=" * 60)
    print("意识涌现实验：T 迷宫中的犹豫行为")
    print("=" * 60)
    
    # 创建环境
    env = TMazeEnvironment(
        observation_accuracy=0.6,
        volatility_rate=0.3
    )
    
    # 创建三个智能体
    agents = {
        'Full-AI (γ动态)': FullActiveInferenceAgent('Full-AI', gamma=4.0, gamma_learning_rate=0.5),
        'Fixed-Precision (γ固定)': FixedPrecisionAgent('Fixed-Precision', gamma=4.0),
        'Reactive-Threshold (硬编码)': ReactiveThresholdAgent('Reactive-Threshold', gamma=4.0, pe_threshold=0.3)
    }
    
    # 运行实验
    num_trials = 5
    steps_per_trial = 15
    
    results = {}
    
    for agent_name, agent in agents.items():
        print(f"\n{agent_name}:")
        print("-" * 40)
        
        total_hesitations = 0
        gamma_changes = []
        
        for trial in range(num_trials):
            # 重置
            agent.reset()
            obs = env.reset()
            
            trial_steps = []
            
            for step in range(steps_per_trial):
                # 获取观测
                pos_obs = obs['position_obs']
                reward_obs = obs['reward_obs']
                
                # 主动推理循环
                action = agent.step((pos_obs, reward_obs))
                
                # 更新精度
                agent.update_precision()
                
                # 检测犹豫
                agent._detect_hesitation()
                
                # 环境步（只取 obs，忽略 reward 和 done）
                result = env.step(action)
                if isinstance(result, tuple):
                    obs = result[0] if len(result) > 0 else obs
                else:
                    obs = result
                
                trial_steps.append({
                    'step': step,
                    'position': env.agent_position,
                    'action': action,
                    'gamma': agent.precision_gamma,
                    'pe': agent.prediction_error,
                    'hesitation': len(agent.hesitation_events)
                })
                
                # 检查是否到达终点
                if env.agent_position in [4, 5]:  # 到达臂端点
                    break
            
            total_hesitations += len(agent.hesitation_events)
            
            # 获取 gamma 变化历史（如果存在）
            if hasattr(agent, 'gamma_inference_history'):
                gamma_changes.append(agent.gamma_inference_history)
            else:
                # 对于 FixedPrecision 和 ReactiveThreshold，gamma 应该是常数
                gamma_changes.append([agent.precision_gamma] * len(trial_steps))
            
            # 打印 trial 摘要
            print(f"  Trial {trial+1}: 步数={len(trial_steps)}, 犹豫次数={len(agent.hesitation_events)}, 最终γ={agent.precision_gamma:.2f}")
        
        results[agent_name] = {
            'total_hesitations': total_hesitations,
            'gamma_changes': gamma_changes,
            'trial_steps': trial_steps
        }
    
    # 打印总结
    print("\n" + "=" * 60)
    print("实验总结")
    print("=" * 60)
    
    for agent_name, result in results.items():
        print(f"\n{agent_name}:")
        print(f"  总犹豫次数：{result['total_hesitations']}")
        
        # 分析γ变化
        all_gammas = []
        for trial_gammas in result['gamma_changes']:
            all_gammas.extend(trial_gammas)
        
        if len(all_gammas) > 1:
            import numpy as np
            gamma_std = np.std(all_gammas)
            gamma_mean = np.mean(all_gammas)
            print(f"  γ平均值：{gamma_mean:.2f} ± {gamma_std:.2f}")
        else:
            print(f"  γ固定：{all_gammas[0] if all_gammas else 'N/A'}")
    
    print("\n" + "=" * 60)
    print("理论验证")
    print("=" * 60)
    print("""
预期结果：
1. Full-AI (γ动态):
   - 在岔路口（位置 3）会因高 PE 导致γ波动
   - γ波动引起策略不确定性增加 → 犹豫
   - 这是涌现行为，不是硬编码

2. Fixed-Precision (γ固定):
   - γ始终保持固定值
   - 不会因 PE 而产生犹豫
   - 行为模式固定，无"意识"特征

3. Reactive-Threshold (硬编码):
   - 当 PE 超过阈值时强制暂停
   - 犹豫是硬编码的规则触发
   - 与 Full-AI 的涌现犹豫形成对比

结论：
如果 Full-AI 表现出犹豫而 Fixed-Precision 不犹豫，
则证明犹豫是γ动态推断的涌现结果，支持意识理论。
    """)

if __name__ == '__main__':
    run_experiment()
