"""
Vmind3 启动入口

用法：
    python main.py                      # 默认启动 (Flask:9020, WS:8765)
    python main.py --port 9020          # WebSocket 端口
    python main.py --http-port 8080     # Flask HTTP 端口
    python main.py --obs-acc 0.5 --vol-rate 0.4  # 自定义参数
"""

import sys
import os
import argparse
import webbrowser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.server import run_server


def main():
    parser = argparse.ArgumentParser(description='🧠 Vmind3 - 意识涌现实验平台')
    parser.add_argument('--host', default='localhost', help='服务器地址')
    parser.add_argument('--port', type=int, default=8765, help='WebSocket 端口')
    parser.add_argument('--http-port', type=int, default=9020, help='HTTP (Flask) 端口')
    parser.add_argument('--obs-acc', type=float, default=0.6, help='感官模糊度 (0.3-0.9)')
    parser.add_argument('--vol-rate', type=float, default=0.3, help='易变性 (0-0.8)')
    parser.add_argument('--vol-period', type=int, default=20, help='翻转周期 (10-50)')

    args = parser.parse_args()

    frontend_url = f'http://{args.host}:{args.http_port}'

    print('=' * 50)
    print('🧠 Vmind3 - 意识涌现实验平台')
    print('=' * 50)
    print(f'   前端页面: {frontend_url}')
    print(f'   WebSocket: ws://{args.host}:{args.port}')
    print(f'   感官模糊度: {args.obs_acc}')
    print(f'   易变性: {args.vol_rate}')
    print(f'   翻转周期: {args.vol_period}')
    print('=' * 50)

    # 打开浏览器
    webbrowser.open(frontend_url)

    try:
        run_server(
            host=args.host,
            ws_port=args.port,
            http_port=args.http_port,
            observation_accuracy=args.obs_acc,
            volatility_rate=args.vol_rate,
            volatility_period=args.vol_period,
        )
    except KeyboardInterrupt:
        print('\n🧪 实验已终止')
    except Exception as e:
        print(f'\n⚠️ 启动错误: {e}')
        print('   提示: pip install -r backend/requirements.txt')


if __name__ == '__main__':
    main()