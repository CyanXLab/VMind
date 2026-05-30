"""
WebSocket 服务器：实时推送智能体状态
用于 H5 前端实时可视化
"""

import asyncio
import json
import websockets
import sys
sys.path.insert(0, 'backend')

from agents.full_agent import FullActiveInferenceAgent, FixedPrecisionAgent, ReactiveThresholdAgent
from env.tmaze import TMazeEnvironment
import numpy as np


class AgentSimulator:
    """模拟三个智能体的控制器"""
    
    def __init__(self):
        self.env = TMazeEnvironment()
        self.agents = {
            'Full-AI': FullActiveInferenceAgent('Full-AI'),
            'Fixed-Precision': FixedPrecisionAgent('Fixed-Precision'),
            'Reactive-Threshold': ReactiveThresholdAgent('Reactive-Threshold'),
        }
        
        self.is_running = False
        self.current_step = 0
        self.current_trial = 0
        
    def reset(self):
        """重置环境和所有智能体"""
        self.env.reset()
        for agent in self.agents.values():
            agent.reset()
        self.current_step = 0
        
    def step(self):
        """执行一步"""
        # 获取环境观测
        # 从环境的最后观测获取（或者重新观测）
        obs = self.env.get_last_observation() if hasattr(self.env, 'get_last_observation') else {
            'position_obs': self.env.agent_position,
            'reward_obs': 2,  # 默认无信号
        }
        pos_obs = obs['position_obs']
        reward_obs = obs['reward_obs']
        
        # 每个智能体执行一步
        actions = {}
        for name, agent in self.agents.items():
            # 主动推理
            action = agent.step((pos_obs, reward_obs))
            agent.update_precision()
            agent._detect_hesitation()
            actions[name] = action
        
        # 所有智能体执行平均动作（为了简单起见）
        avg_action = int(np.mean(list(actions.values())))
        result = self.env.step(avg_action)
        if isinstance(result, tuple):
            # 如果 step 返回元组，取第一个元素
            pass
        
        self.current_step += 1
        return actions
    
    def get_state(self) -> dict:
        """获取当前状态供前端显示"""
        obs = {
            'position_obs': self.env.agent_position,
            'reward_obs': 2,  # 默认无信号
        }
        return {
            'timestamp': self.current_step,
            'trial': self.current_trial,
            'environment': {
                'current_position': self.env.agent_position,
                'observation': obs,
            },
            'agents': {
                name: {
                    'name': name,
                    'precision_gamma': float(agent.precision_gamma),
                    'prediction_error': float(agent.prediction_error),
                    'action_posterior': agent.action_posterior.tolist(),
                    'position_belief': agent.current_position_belief.tolist(),
                    'hesitation_count': len(agent.hesitation_events),
                    'is_hesitating': len(agent.hesitation_events) > 0,
                    'pe_history': [float(p) for p in agent.pe_history[-10:]],
                    'gamma_history': agent.gamma_inference_history[-10:] if hasattr(agent, 'gamma_inference_history') else [float(agent.precision_gamma)],
                }
                for name, agent in self.agents.items()
            }
        }


simulator = AgentSimulator()


async def handle_client(websocket, path):
    """处理客户端连接"""
    print(f"客户端连接: {websocket.remote_address}")
    
    try:
        async for message in websocket:
            cmd = json.loads(message)
            
            if cmd['action'] == 'start':
                # 开始实验
                simulator.is_running = True
                simulator.current_trial = cmd.get('trial', 0)
                simulator.reset()
                response = {'status': 'started', 'trial': simulator.current_trial}
                await websocket.send(json.dumps(response))
                
                # 运行实验循环
                for step in range(cmd.get('steps', 15)):
                    if not simulator.is_running:
                        break
                    
                    simulator.step()
                    state = simulator.get_state()
                    
                    await websocket.send(json.dumps(state))
                    await asyncio.sleep(0.1)  # 模拟实时
                
                simulator.is_running = False
                response = {'status': 'completed', 'trial': simulator.current_trial}
                await websocket.send(json.dumps(response))
                
            elif cmd['action'] == 'stop':
                # 停止实验
                simulator.is_running = False
                response = {'status': 'stopped'}
                await websocket.send(json.dumps(response))
                
            elif cmd['action'] == 'get_state':
                # 获取当前状态
                state = simulator.get_state()
                await websocket.send(json.dumps(state))
                
    except websockets.exceptions.ConnectionClosed:
        print(f"客户端断开连接: {websocket.remote_address}")
    except Exception as e:
        print(f"错误: {e}")


async def main():
    """主服务器"""
    server = await websockets.serve(handle_client, 'localhost', 8765)
    print("WebSocket 服务器启动在 ws://localhost:8765")
    await server.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())
