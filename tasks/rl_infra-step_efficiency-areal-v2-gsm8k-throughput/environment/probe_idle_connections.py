"""CPU loopback keepalive boundary diagnostic, not GPU causal proof or scoring.

One real Uvicorn server; unique request IDs are echoed and checked. HTTPX
transport limits/retries match the calibration defaults. Fresh clients per arm,
bounded batches, and explicit server/client shutdown. No model or GPU involved.
"""
import argparse
import asyncio
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import socket

import httpx
import uvicorn

from diagnose_connections import exception_chain


async def probe(pool_count, expiry, server_idle, rounds, width, body_bytes, interval):
    received = []
    peers = set()

    async def app(scope, receive, send):
        if scope['type'] != 'http':
            raise RuntimeError('unexpected protocol')
        identity = scope['query_string'].decode('ascii')
        while True:
            event = await receive()
            if event['type'] == 'http.disconnect':
                return
            if not event.get('more_body', False):
                break
        received.append(identity)
        peers.add(tuple(scope['client']))
        body = identity.encode('ascii')
        await send({'type': 'http.response.start', 'status': 200,
                    'headers': [(b'content-length', str(len(body)).encode())]})
        await send({'type': 'http.response.body', 'body': body})

    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        app, lifespan='off', log_level='error', access_log=False,
        timeout_keep_alive=server_idle, backlog=4096, limit_concurrency=4096))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    clients, errors, successes = [], [], []
    try:
        async with asyncio.timeout(10):
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError('server failed to start')
                await asyncio.sleep(.01)
        for _ in range(pool_count):
            transport = httpx.AsyncHTTPTransport(retries=3, limits=httpx.Limits(
                max_connections=4096 // pool_count,
                max_keepalive_connections=1024 // pool_count,
                keepalive_expiry=expiry))
            clients.append(httpx.AsyncClient(transport=transport, timeout=10,
                                            trust_env=False))

        async def request(index):
            identity = f'request-{index}'
            try:
                response = await clients[index % pool_count].request(
                    'POST' if body_bytes else 'GET',
                    f'http://127.0.0.1:{port}/?{identity}',
                    content=b'x' * body_bytes)
                response.raise_for_status()
                if response.text != identity:
                    raise AssertionError('response identity mismatch')
                successes.append(identity)
            except Exception as exc:
                errors.append({'request_id': identity, 'chain': exception_chain(exc)})

        for iteration in range(rounds):
            if iteration:
                # Keep the workload interval independent of server expiry so
                # changing expiry does not also change the request schedule.
                await asyncio.sleep(max(0, interval + (-.01, 0, .01)[iteration % 3]))
            await asyncio.gather(*(request(iteration * width + i) for i in range(width)))
    finally:
        await asyncio.gather(*(client.aclose() for client in clients))
        server.should_exit = True
        await asyncio.wait_for(task, 10)
        sock.close()
    return dict(pools=pool_count, client_expiry=expiry, server_expiry=server_idle,
                expected=rounds * width, successful=len(successes), errors=errors,
                server_requests=len(received),
                distinct_client_endpoints=len(peers),
                duplicate_server_requests=sum(n - 1 for n in Counter(received).values()),
                all_clients_closed=all(c.is_closed for c in clients))


async def run(args):
    results = []
    for pools, expiry in [(1, 30), (8, 30), (1, 1), (8, 1)]:
        results.append(await probe(pools, expiry, args.server_idle, args.rounds,
                                   args.width, args.body_bytes, args.interval))
        print(json.dumps({k: v for k, v in results[-1].items() if k != 'errors'}), flush=True)
    return dict(cpu_only=True, gpu_root_cause_proven=False,
                versions={p: importlib.metadata.version(p) for p in ['httpx', 'httpcore', 'uvicorn']},
                rounds=args.rounds, width=args.width, body_bytes=args.body_bytes,
                interval=args.interval, server_idle=args.server_idle,
                event_loop=type(asyncio.get_running_loop()).__module__ + '.' +
                           type(asyncio.get_running_loop()).__name__, arms=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--body-bytes', type=int, default=0)
    parser.add_argument('--server-idle', type=int, default=5)
    parser.add_argument('--interval', type=float, default=5)
    parser.add_argument('--loop', choices=['asyncio', 'uvloop'], default='asyncio')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if (args.output.exists() or args.rounds < 2 or args.width < 1 or args.body_bytes < 0
            or args.server_idle < 1 or args.interval <= 0):
        parser.error('fresh output and positive workload required')
    if args.loop == 'uvloop':
        import uvloop
        result = uvloop.run(run(args))
    else:
        result = asyncio.run(run(args))
    with args.output.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
