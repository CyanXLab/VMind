"""
Vmind3 后端服务器
Flask (前端路由) + WebSocket (实时推送) 一体化

架构：
    Browser → HTTP (Flask) → frontend/index.html
    Browser → WebSocket ← 实验状态实时推送
    
三类智能体并行运行于相同的 T 迷宫环境中，
实时对比展示γ动态→犹豫涌现。
"""

import asyncio
import json
import threading
import time
import numpy as np
from datetime import datetime
from typing import Dict, Set
from pathlib import Path

import websockets
from websockets.server import serve as ws_serve
from flask import Flask, send_from_directory

from .env.tmaze import TMazeEnvironment
from .agents import (
    FullActiveInferenceAgent,
    FixedPrecisionAgent,
    ReactiveThresholdAgent,
)


def _to_json_serializable(obj):
    """将对象转换为 JSON 可序列化类型"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: _to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_to_json_serializable(v) for v in obj]
    return obj


# ============================================================
# Flask 应用 —— 仅用于服务前端静态文件
# ============================================================
FRONTEND_DIR = Path(__file__).resolve().parent.parent / 'frontend'

flask_app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path='')


@flask_app.route('/')
def index():
    """服务 H5 前端页面"""
    return send_from_directory(str(FRONTEND_DIR), 'index.html')


# ============================================================
# 实验服务器 —— WebSocket + 实验逻辑
# ============================================================
class ConsciousnessExperimentServer:
    """
    意识涌现实验服务器

    三类智能体共享同一个环境配置但各自独立运行，
    每一步的状态通过 WebSocket 广播给前端。
    """

    def __init__(
        self,
        observation_accuracy: float = 0.6,
        volatility_rate: float = 0.3,
        volatility_period: int = 20,
        sim_speed: float = 1.0,
    ):
        self.env_params = {
            'observation_accuracy': observation_accuracy,
            'volatility_rate': volatility_rate,
            'volatility_period': volatility_period,
        }
        self.sim_speed = sim_speed
        self.running = False
        self.paused = False

        # 三个独立环境
        self.envs: Dict[str, TMazeEnvironment] = {
            'full': TMazeEnvironment(**self.env_params),
            'fixed': TMazeEnvironment(**self.env_params),
            'reactive': TMazeEnvironment(**self.env_params),
        }

        # 三类智能体
        self.agents: Dict = {
            'full': FullActiveInferenceAgent(
                name='Full-ActiveInference',
                observation_accuracy_prior=observation_accuracy,
            ),
            'fixed': FixedPrecisionAgent(
                name='Fixed-Precision',
                observation_accuracy_prior=observation_accuracy,
            ),
            'reactive': ReactiveThresholdAgent(
                name='Reactive-Threshold',
                observation_accuracy_prior=observation_accuracy,
            ),
        }

        self.clients: Set = set()
        self.global_step = 0

    # ---- WebSocket 客户端管理 ----

    async def register(self, websocket):
        self.clients.add(websocket)
        state = self._get_full_state()
        await websocket.send(json.dumps({'type': 'init', 'data': state}))

    async def unregister(self, websocket):
        self.clients.discard(websocket)

    async def broadcast(self, message: Dict):
        if not self.clients:
            return
        # 将numpy数组转换为Python原生类型
        message = self._convert_numpy_types(message)
        msg_json = json.dumps(message)
        await asyncio.gather(
            *(client.send(msg_json) for client in self.clients),
            return_exceptions=True,
        )

    def _convert_numpy_types(self, obj):
        """递归转换numpy类型为Python原生类型"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, dict):
            return {k: self._convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self._convert_numpy_types(v) for v in obj]
        return obj

    # ---- 状态获取 ----

    def _get_full_state(self) -> Dict:
        return {
            'timestamp': datetime.now().isoformat(),
            'global_step': self.global_step,
            'env_params': self.env_params,
            'maze_layout': self.envs['full'].get_maze_layout(),
            'agents': {
                at: self.agents[at].get_visualization_state()
                for at in ['full', 'fixed', 'reactive']
            },
            'envs': {
                at: self.envs[at].get_state_for_visualization()
                for at in ['full', 'fixed', 'reactive']
            },
        }

    # ---- 单步实验 ----

    async def run_experiment_step(self):
        self.global_step += 1

        step_data = {
            'type': 'step',
            'global_step': self.global_step,
            'timestamp': datetime.now().isoformat(),
            'agents': {},
            'envs': {},
            'hesitation_events': [],
        }

        for agent_type in ['full', 'fixed', 'reactive']:
            env = self.envs[agent_type]
            agent = self.agents[agent_type]

            # ---- 1. 构造观测 ----
            pos = env.agent_position
            if pos == 3:
                probs = env.A_reward[:, 3, env.reward_location]
                reward_obs = int(np.random.choice(3, p=probs))
            else:
                reward_obs = 2
            observation = (pos, reward_obs)

            # ---- 2. 智能体执行一步完整主动推理 ----
            action = agent.step(observation)
            agent.update_precision()
            agent._detect_hesitation()

            # ---- 3. 环境执行动作 ----
            env.step(action)

            # ---- 4. 收集状态 ----
            step_data['agents'][agent_type] = agent.get_visualization_state()
            step_data['envs'][agent_type] = env.get_state_for_visualization()

            if agent.get_visualization_state()['is_hesitating']:
                step_data['hesitation_events'].append({
                    'agent_type': agent_type,
                    'step': self.global_step,
                    'gamma': float(agent.precision_gamma),
                    'pe': float(agent.prediction_error),
                    'position': env.agent_position,
                })

        await self.broadcast(step_data)

    # ---- 控制指令 ----

    async def handle_control_message(self, message: Dict):
        cmd = message.get('command', '')

        if cmd == 'start':
            self.running = True
            self.paused = False
        elif cmd == 'pause':
            self.paused = True
        elif cmd == 'resume':
            self.paused = False
        elif cmd == 'reset':
            for at in ['full', 'fixed', 'reactive']:
                self.envs[at].reset()
            self.agents['full'] = FullActiveInferenceAgent(
                name='Full-ActiveInference',
                observation_accuracy_prior=self.env_params['observation_accuracy'])
            self.agents['fixed'] = FixedPrecisionAgent(
                name='Fixed-Precision',
                observation_accuracy_prior=self.env_params['observation_accuracy'])
            self.agents['reactive'] = ReactiveThresholdAgent(
                name='Reactive-Threshold',
                observation_accuracy_prior=self.env_params['observation_accuracy'])
            self.global_step = 0
            await self.broadcast({'type': 'reset', 'data': self._get_full_state()})
        elif cmd == 'set_params':
            p = message.get('params', {})
            if 'observation_accuracy' in p:
                self.env_params['observation_accuracy'] = p['observation_accuracy']
            if 'volatility_rate' in p:
                self.env_params['volatility_rate'] = p['volatility_rate']
            if 'volatility_period' in p:
                self.env_params['volatility_period'] = p['volatility_period']
            for at in ['full', 'fixed', 'reactive']:
                self.envs[at] = TMazeEnvironment(**self.env_params)
            await self.broadcast({'type': 'params_updated', 'data': self.env_params})
        elif cmd == 'set_speed':
            self.sim_speed = message.get('speed', 1.0)

    # ---- 主循环 ----

    async def experiment_loop(self):
        while True:
            if self.running and not self.paused:
                await self.run_experiment_step()
                delay = 1.0 / max(self.sim_speed, 0.1)
                await asyncio.sleep(delay)
            else:
                await asyncio.sleep(0.1)

    # ---- WebSocket 连接处理 ----

    async def handle_client(self, websocket):
        await self.register(websocket)
        try:
            async for message in websocket:
                data = json.loads(message)
                await self.handle_control_message(data)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            await self.unregister(websocket)

    # ---- 启动 ----

    async def start(self, host: str = 'localhost', port: int = 8765):
        print(f'🧠 意识涌现实验服务器启动 @ ws://{host}:{port}')
        print(f'   环境: 感官模糊={self.env_params["observation_accuracy"]}, '
              f'易变性={self.env_params["volatility_rate"]}, '
              f'周期={self.env_params["volatility_period"]}')
        print(f'   三类智能体: Full-AI / Fixed-Precision / Reactive-Threshold')

        async with ws_serve(self.handle_client, host, port):
            await self.experiment_loop()


# ============================================================
# 启动入口
# ============================================================
def run_flask(host: str, port: int):
    """在独立线程中启动 Flask"""
    flask_app.run(host=host, port=port, debug=False, use_reloader=False)


def run_server(
    host: str = 'localhost',
    ws_port: int = 8765,  # WebSocket专用端口
    http_port: int = 9020,  # Flask HTTP端口
    **kwargs,
):
    """启动 Flask + WebSocket 一体化服务器"""
    # 启动 Flask 线程
    flask_thread = threading.Thread(
        target=run_flask, args=(host, http_port), daemon=True
    )
    flask_thread.start()
    print(f'🌐 前端页面: http://{host}:{http_port}')

    # 启动 WebSocket + 实验循环
    server = ConsciousnessExperimentServer(**kwargs)
    asyncio.run(server.start(host=host, port=ws_port))