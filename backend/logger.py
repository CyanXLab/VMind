"""
Emergence Behavior Logger - 涌现行为日志系统

自动记录"犹豫事件"的时间戳与环境状态，用于后续统计分析。

关键分析点：
1. 高阶精度参数γ的时序变化与行为上的"犹豫/停顿"的格兰杰因果关系
2. 环境规则突变点，全主动推理组的模型重收敛速度（体现"顿悟"或"觉察")
3. 三组智能体的行为表型差异统计
"""

import json
import numpy as np
from datetime import datetime
from typing import Dict, List
import os


class EmergenceLogger:
    """
    涌现行为日志记录器
    
    Records and analyzes consciousness-emergence behaviors:
    - Hesitation events (γ<threshold for >N steps)
    - Volatility adaptation events (rapid γ shifts after environment changes)
    - Strategy switching events (action posterior distribution changes)
    - Granger causality tests (γ → behavior)
    """

    def __init__(
        self,
        hesitation_gamma_threshold: float = 0.5,
        hesitation_min_duration: int = 2,
        output_dir: str = "logs",
    ):
        self.hesitation_gamma_threshold = hesitation_gamma_threshold
        self.hesitation_min_duration = hesitation_min_duration
        self.output_dir = output_dir
        
        # 日志数据
        self.step_log = []
        self.hesitation_events = []
        self.volatility_events = []
        self.adaptation_events = []
        
        # 追踪持续性犹豫
        self._hesitation_tracker = {
            'full': {'in_hesitation': False, 'start_step': 0, 'count': 0},
            'fixed': {'in_hesitation': False, 'start_step': 0, 'count': 0},
            'reactive': {'in_hesitation': False, 'start_step': 0, 'count': 0},
        }
        
        os.makedirs(output_dir, exist_ok=True)

    def log_step(self, global_step: int, agent_states: Dict, env_states: Dict):
        """记录一步的完整状态"""
        step_record = {
            'step': global_step,
            'timestamp': datetime.now().isoformat(),
            'agents': {},
        }
        
        for agent_type in ['full', 'fixed', 'reactive']:
            agent = agent_states[agent_type]
            env = env_states[agent_type]
            
            step_record['agents'][agent_type] = {
                'gamma': agent.get('precision_gamma', 1.0),
                'pe': agent.get('prediction_error', 0.0),
                'info_gain': agent.get('info_gain', 0.0),
                'is_hesitating': agent.get('is_hesitating', False),
                'action_posterior': agent.get('action_posterior', []),
                'position_belief': agent.get('position_belief', []),
                'reward_belief': agent.get('reward_belief', []),
                'position': env.get('agent_position', 0),
                'reward_location': env.get('reward_location', 0),
                'action_history': agent.get('action_history', []),
            }
            
            # 检测犹豫事件
            self._check_hesitation(
                agent_type, global_step, 
                agent.get('precision_gamma', 1.0),
                agent.get('is_hesitating', False),
                agent.get('prediction_error', 0.0),
            )
        
        self.step_log.append(step_record)

    def _check_hesitation(
        self, 
        agent_type: str, 
        step: int, 
        gamma: float, 
        is_hesitating: bool,
        pe: float
    ):
        """
        检测犹豫事件
        
        Hesitation is defined as γ < threshold for consecutive steps:
        - Start: γ drops below threshold
        - End: γ rises above threshold OR duration exceeds min_duration
        
        This captures the "emergence" of hesitation as a natural consequence
        of precision inference, not a programmed behavior.
        """
        tracker = self._hesitation_tracker[agent_type]
        
        if gamma < self.hesitation_gamma_threshold and is_hesitating:
            if not tracker['in_hesitation']:
                # 开始犹豫
                tracker['in_hesitation'] = True
                tracker['start_step'] = step
                tracker['gamma_start'] = gamma
                tracker['pe_start'] = pe
        else:
            if tracker['in_hesitation']:
                # 结束犹豫
                duration = step - tracker['start_step']
                if duration >= self.hesitation_min_duration:
                    # 记录有效犹豫事件
                    self.hesitation_events.append({
                        'agent_type': agent_type,
                        'start_step': tracker['start_step'],
                        'end_step': step,
                        'duration': duration,
                        'gamma_start': tracker['gamma_start'],
                        'gamma_end': gamma,
                        'pe_start': tracker.get('pe_start', 0),
                        'pe_end': pe,
                    })
                tracker['in_hesitation'] = False

    def log_volatility(self, event: Dict):
        """记录环境翻转事件"""
        self.volatility_events.append({
            'step': event.get('step', 0),
            'new_reward_location': event.get('new_location', 0),
            'timestamp': datetime.now().isoformat(),
        })

    def get_summary(self) -> Dict:
        """
        获取实验摘要统计
        
        Statistical comparisons across three agent types:
        1. Hesitation frequency (涌现行为的表型差异)
        2. Volatility adaptation speed (顿悟/觉察指标)
        3. γ-behavior correlation (格兰杰因果前兆)
        """
        summary = {
            'total_steps': len(self.step_log),
            'hesitation_counts': {
                agent_type: len([e for e in self.hesitation_events 
                               if e['agent_type'] == agent_type])
                for agent_type in ['full', 'fixed', 'reactive']
            },
            'hesitation_durations': {
                agent_type: [e['duration'] for e in self.hesitation_events 
                            if e['agent_type'] == agent_type]
                for agent_type in ['full', 'fixed', 'reactive']
            },
            'volatility_events_count': len(self.volatility_events),
        }
        
        # 计算γ-behavior相关性 (格兰杰因果前兆)
        if len(self.step_log) > 20:
            gamma_series = {
                agent_type: [s['agents'][agent_type]['gamma'] 
                            for s in self.step_log]
                for agent_type in ['full', 'fixed', 'reactive']
            }
            
            # 简化版的交叉相关 (格兰杰因果的近似)
            for agent_type in ['full', 'fixed', 'reactive']:
                gamma = gamma_series[agent_type]
                is_hes = [s['agents'][agent_type]['is_hesitating'] 
                         for s in self.step_log]
                
                if len(gamma) > 5 and any(is_hes):
                    # 计算γ变化是否先于犹豫行为
                    gamma_changes = np.diff(gamma)
                    hes_binary = np.array(is_hes[1:], dtype=float)
                    
                    # 时滞交叉相关 (γ变化领先1步)
                    if len(gamma_changes) > 1:
                        cross_corr = np.corrcoef(
                            gamma_changes[:-1], hes_binary[1:]
                        )[0, 1]
                        summary[f'{agent_type}_gamma_behavior_corr'] = cross_corr
        
        return summary

    def save_log(self, filename: str = None):
        """保存日志到JSON文件"""
        if filename is None:
            filename = f"emergence_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        filepath = os.path.join(self.output_dir, filename)
        
        log_data = {
            'step_log': self.step_log,
            'hesitation_events': self.hesitation_events,
            'volatility_events': self.volatility_events,
            'summary': self.get_summary(),
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(log_data, f, ensure_ascii=False, indent=2)
        
        return filepath