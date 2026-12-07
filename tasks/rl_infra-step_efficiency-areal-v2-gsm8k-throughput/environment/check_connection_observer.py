"""CPU-only real TCP failure check; not a reproduction of the GPU-run cause.

Uses a temporary loopback server that deliberately closes without an HTTP reply.
Run with the pinned dependency environment and base/head PYTHONPATH separately.
"""
import argparse
import asyncio
import io
import json
from pathlib import Path

import httpx
import openai

from diagnose_connections import ErrorObserver


async def check():
    from areal.v2.inference_service.controller.workflow import logger

    accepted = 0

    async def disconnect(reader, writer):
        nonlocal accepted
        accepted += 1
        try:
            await asyncio.wait_for(reader.readuntil(b'\r\n\r\n'), timeout=5)
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(disconnect, '127.0.0.1', 0)
    port = server.sockets[0].getsockname()[1]
    output = io.StringIO()
    observer = ErrorObserver(output)
    logger.addFilter(observer)
    try:
        async with server, httpx.AsyncClient(timeout=5, trust_env=False) as http:
            client = openai.AsyncOpenAI(
                base_url=f'http://127.0.0.1:{port}/v1',
                api_key='dummy-sensitive-test-key', http_client=http, max_retries=0,
            )
            try:
                await client.chat.completions.create(
                    model='dummy-model',
                    messages=[{'role': 'user', 'content': 'dummy-sensitive-test-prompt'}],
                )
            except openai.APIConnectionError as exc:
                logger.warning(
                    'Agent task failed (%s). Trajectory rejected (connection lost).',
                    type(exc).__name__,
                )
            else:
                raise AssertionError('expected a real TCP response failure')
            assert not http.is_closed
    finally:
        logger.removeFilter(observer)
        server.close()
        await server.wait_closed()
    raw = output.getvalue()
    assert 'dummy-sensitive-' not in raw
    events = [json.loads(line) for line in raw.splitlines()]
    assert len(events) == 1 and accepted == 1
    chain = events[0]['exceptions']
    assert chain[0]['type'] == 'APIConnectionError'
    assert any(item['module'].startswith('httpx') for item in chain)
    assert any(item['module'].startswith('httpcore') for item in chain)
    return dict(cpu_only=True, accepted_connections=accepted,
                observer_events=len(events), exceptions=chain,
                sensitive_fields_excluded=True, gpu_failure_cause_reproduced=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    result = asyncio.run(check())
    with args.output.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'exceptions'}))


if __name__ == '__main__':
    main()
