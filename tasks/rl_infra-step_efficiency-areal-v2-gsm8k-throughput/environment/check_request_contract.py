"""CPU-only real MathAgent/OpenAI SDK payload check across fixed source versions.

Uses HTTPX MockTransport, not a GPU server. Reward scoring is replaced with
test stubs. This checks payload construction and concurrent result association, not scheduling/performance,
model results, proxy tokenization, loss masks or an independent verifier.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

CHECK = r'''
import asyncio, json
import httpx
from areal.workflow.openai.math_agent import MathAgent

async def main():
    captured = []
    def respond(request):
        captured.append(dict(path=request.url.path,
            authorization=request.headers.get('authorization'),
            body=json.loads(request.content)))
        return httpx.Response(200, json={
            'id': 'chatcmpl-contract', 'object': 'chat.completion', 'created': 1,
            'model': 'default', 'choices': [{'index': 0, 'finish_reason': 'stop',
            'message': {'role': 'assistant', 'content': '1'}}]})
    agent = MathAgent(temperature=0.6, top_p=1.0, max_tokens=8192,
                      max_completion_tokens=4096)
    async def reward(**kwargs):
        return 1.0
    agent._reward_fn = reward
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        for session in ['contract-session-a', 'contract-session-b']:
            await agent.run({'messages': [{'role': 'user', 'content': 'What is 1 + 0?'}],
                             'answer': '1'}, base_url='http://contract.invalid/v1',
                            api_key=session, http_client=client)
        assert not client.is_closed
    assert len(captured) == 2
    for index, request in enumerate(captured):
        assert request['path'] == '/v1/chat/completions'
        assert request['authorization'] == 'Bearer contract-session-' + ['a','b'][index]
        assert request['body'] == dict(model='default',
            messages=[dict(role='user', content='What is 1 + 0?')],
            temperature=0.6, top_p=1.0, max_completion_tokens=4096)
    # Force eight simultaneous requests to return in reverse member order.
    # A shared client must not overwrite per-session authentication or associate
    # another member's completion with the current member's answer.
    arrivals, returns, concurrent_requests = [], [], []
    arrived = asyncio.Event()
    gates = [asyncio.Event() for _ in range(8)]
    gates[7].set()
    async def reverse_respond(request):
        body = json.loads(request.content)
        member = int(body['messages'][0]['content'])
        assert request.headers['authorization'] == f'Bearer concurrent-{member}'
        concurrent_requests.append(dict(member=member, body=body))
        arrivals.append(member)
        if len(arrivals) == 8:
            arrived.set()
        await arrived.wait()
        await gates[member].wait()
        returns.append(member)
        if member:
            gates[member - 1].set()
        return httpx.Response(200, json={
            'id': f'chatcmpl-{member}', 'object': 'chat.completion', 'created': 1,
            'model': 'default', 'choices': [{'index': 0, 'finish_reason': 'stop',
            'message': {'role': 'assistant', 'content': str(member)}}]})
    async def paired_reward(completions, answer):
        assert completions == answer
        return float(answer)
    agent._reward_fn = paired_reward
    async with httpx.AsyncClient(transport=httpx.MockTransport(reverse_respond)) as client:
        rewards = await asyncio.wait_for(asyncio.gather(*[
            agent.run({'messages': [{'role': 'user', 'content': str(i)}], 'answer': str(i)},
                      base_url='http://contract.invalid/v1', api_key=f'concurrent-{i}',
                      http_client=client) for i in range(8)]), timeout=10)
        assert not client.is_closed
    assert returns == list(reversed(range(8)))
    assert rewards == list(map(float, range(8)))
    print('CONTRACT_JSON=' + json.dumps(dict(requests=captured, kwargs=agent.kwargs,
          shared_client_survived=True, gpu_execution=False,
          concurrent_requests=sorted(concurrent_requests, key=lambda x: x['member']),
          completion_order=returns, paired_rewards=rewards)))
asyncio.run(main())
'''


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--head', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    expected = json.loads(Path(__file__).with_name('provenance.json').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    for arm in ['base', 'head']:
        repo = getattr(args, arm).resolve()
        sha = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
        if sha != expected[arm]:
            raise ValueError('source identity mismatch')
        if subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain'], text=True):
            raise ValueError('dirty source checkout')
        env = dict(os.environ, PYTHONPATH=str(repo), PYTHONNOUSERSITE='1',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        run = subprocess.run([sys.executable, '-c', CHECK], cwd=repo, env=env,
                             text=True, capture_output=True, timeout=180)
        (args.output / f'{arm}.log').write_text(run.stdout + run.stderr)
        run.check_returncode()
        contracts = [json.loads(line.removeprefix('CONTRACT_JSON='))
                     for line in run.stdout.splitlines() if line.startswith('CONTRACT_JSON=')]
        contract, = contracts
        results[arm] = dict(commit=sha, contract=contract)
    if results['base']['contract'] != results['head']['contract']:
        raise ValueError('request contract differs')
    result = dict(arms=results, equal_request_contract=True,
                  scope='MathAgent + OpenAI SDK with mocked HTTP transport and reward; no GPU or workflow scheduling')
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
