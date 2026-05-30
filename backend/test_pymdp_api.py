"""
pymdp Agent API 探索脚本
inferactively-pymdp v1.0.2

关键发现：
1. A, B, C, D 都是列表，每个元素是带batch维度的数组
2. 格式要求：
   - A[m]: (batch, num_obs[m], num_states)
   - B[f]: (batch, num_states[f], num_states[f], num_controls[f])
   - C[m]: (batch, num_obs[m])
   - D[f]: (batch, num_states[f])
3. obs是列表：obs[m]: (batch, num_obs[m]) one-hot格式
4. infer_states(obs, prior) -> qs (状态后验)
5. infer_policies(qs) -> (G, policies)
6. q_pi = softmax(-gamma * G)
7. sample_action(q_pi) -> action
"""

import jax.numpy as jnp
import jax
from pymdp.agent import Agent

def create_simple_agent():
    """创建一个简单的3状态Agent"""
    num_obs = 3
    num_states = 3
    num_actions = 3
    batch_size = 1
    
    # A矩阵: 观测概率 P(o|s)
    # shape: (batch, num_obs, num_states)
    A = [jnp.array([[[1.0, 0.0, 0.0], 
                     [0.0, 1.0, 0.0], 
                     [0.0, 0.0, 1.0]]])]
    
    # B矩阵: 转移概率 P(s'|s,a)
    # shape: (batch, num_states, num_states, num_actions)
    B0 = jnp.zeros((batch_size, num_states, num_states, num_actions))
    # 动作0: 保持原地
    for s in range(num_states):
        B0 = B0.at[0, s, s, 0].set(1.0)
    # 动作1: 向左移 (循环)
    B0 = B0.at[0, 0, 1, 1].set(1.0)  # 1->0
    B0 = B0.at[0, 1, 2, 1].set(1.0)  # 2->1
    B0 = B0.at[0, 2, 0, 1].set(1.0)  # 0->2 (循环)
    # 动作2: 向右移 (循环)
    B0 = B0.at[0, 1, 0, 2].set(1.0)  # 0->1
    B0 = B0.at[0, 2, 1, 2].set(1.0)  # 1->2
    B0 = B0.at[0, 0, 2, 2].set(1.0)  # 2->0 (循环)
    B = [B0]
    
    # C向量: 观测偏好
    # shape: (batch, num_obs)
    C = [jnp.array([[0.0, 0.0, 2.0]])]  # 偏好状态2
    
    # D向量: 初始状态分布
    # shape: (batch, num_states)
    D = [jnp.array([[1.0, 0.0, 0.0]])]  # 从状态0开始
    
    # 控制因子索引
    control_fac_idx = [0]
    
    # 创建Agent
    agent = Agent(
        A=A, B=B, C=C, D=D,
        gamma=16.0,  # 更高的precision，更果断的动作选择
        control_fac_idx=control_fac_idx
    )
    
    return agent, num_obs, num_states, num_actions

def run_active_inference_cycle(agent, num_obs, num_states, num_actions, num_steps=10):
    """运行Active Inference循环"""
    print("\n" + "="*60)
    print("Active Inference 循环")
    print("="*60)
    
    # 初始化
    prior = agent.D
    current_state = 0
    
    for t in range(num_steps):
        print(f"\n--- 时间步 {t+1} ---")
        
        # 1. 观测 (one-hot格式)
        obs_vec = jnp.zeros((1, num_obs))
        obs_vec = obs_vec.at[0, current_state].set(1.0)
        obs = [obs_vec]
        print(f"观测: 状态 {current_state}")
        
        # 2. 状态推断
        qs = agent.infer_states(obs, prior)
        print(f"状态后验: {qs[0][0, 0, :]}")  # 提取实际分布
        
        # 3. 策略推断
        G, policies = agent.infer_policies(qs)
        print(f"EFE (G): {G[0]}")
        
        # 4. 动作选择
        q_pi = jax.nn.softmax(-agent.gamma * G)
        action = agent.sample_action(q_pi)
        action_int = int(action[0, 0])
        print(f"策略后验 (q_pi): {q_pi[0]}")
        print(f"选择的动作: {action_int}")
        
        # 5. 更新先验
        # qs[0] shape是 (1, 1, 3)，需要提取中间维度得到 (1, 3)
        prior = [qs[0][:, 0, :]]  # 提取时间步维度
        
        # 更新当前状态（模拟环境）
        if action_int == 1:  # 左移
            current_state = (current_state + 1) % num_states
        elif action_int == 2:  # 右移
            current_state = (current_state - 1) % num_states
        # action_int == 0 保持原地
        
        # 检查是否达到目标
        if current_state == 2:
            print(f"\n✓ 达到目标状态 2!")
            break
    
    return current_state

if __name__ == "__main__":
    print("pymdp Agent API 测试")
    print("="*60)
    
    # 创建Agent
    agent, num_obs, num_states, num_actions = create_simple_agent()
    print(f"Agent创建成功!")
    print(f"  A shape: {[a.shape for a in agent.A]}")
    print(f"  B shape: {[b.shape for b in agent.B]}")
    print(f"  C shape: {[c.shape for c in agent.C]}")
    print(f"  D shape: {[d.shape for d in agent.D]}")
    print(f"  gamma: {agent.gamma}")
    
    # 运行循环
    run_active_inference_cycle(agent, num_obs, num_states, num_actions, num_steps=10)
    
    print("\n" + "="*60)
    print("测试完成!")