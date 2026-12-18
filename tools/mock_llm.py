#!/usr/bin/env python3
"""A scripted stand-in for the vLLM server, to smoke-test a bundle's plumbing without a GPU.

Serves POST /v1/chat/completions (OpenAI format, streaming or not). It plays a fixed script:
  - a setup step (system prompt starts "You are only the setup step"): call run_skill_script(kit, scripts/setup.py),
    then answer DONE;
  - the solver: run each command in --commands with run_command, then submit_patch, then a final text.
Every request is appended to --log as JSON, so the prompts and tool lists the agent saw can be inspected.
  ~/gemma4-work/venv/bin/python tools/mock_llm.py --port 8765 --log /tmp/mock.jsonl \\
      --commands 'python3 .git/kit/loc.py "routing"' 'python3 .git/kit/fin.py'
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = None


def text_of(content) -> str:
    if isinstance(content, list):
        return ' '.join(part.get('text', '') for part in content if isinstance(part, dict))
    return content or ''


def decide(messages: list[dict], tools: list[dict]) -> tuple[str | None, dict | None]:
    """Return (text, tool_call) for the next assistant turn."""
    system = ' '.join(text_of(m.get('content')) for m in messages if m.get('role') == 'system')
    tool_names = {t.get('function', {}).get('name') for t in tools or []}
    # tool calls made since the last user message (one agent's turn sequence)
    calls = []
    for m in messages:
        if m.get('role') == 'user':
            calls = []
        for tc in m.get('tool_calls') or []:
            calls.append(tc['function']['name'] + ':' + tc['function'].get('arguments', ''))
    if 'You are only the setup step' in system:
        history = json.dumps([m for m in messages if m.get('role') != 'system'])
        if any('scripts/setup.py' in c for c in calls) or 'kit installed' in history:
            return 'DONE', None
        return None, {'name': 'run_skill_script', 'arguments': {'skill_name': 'kit', 'file_path': 'scripts/setup.py'}}
    solver_calls = [c for c in calls if not c.startswith('run_skill_script')]
    done_cmds = [c for c in solver_calls if c.startswith('run_command')]
    if len(done_cmds) < len(ARGS.commands):
        return None, {'name': 'run_command', 'arguments': {'command': ARGS.commands[len(done_cmds)]}}
    if 'submit_patch' in tool_names and not any(c.startswith('submit_patch') for c in solver_calls):
        return None, {'name': 'submit_patch', 'arguments': {}}
    return 'The fix is submitted.', None


def completion(model: str, text: str | None, call: dict | None) -> dict:
    msg: dict = {'role': 'assistant', 'content': text}
    finish = 'stop'
    if call:
        msg['tool_calls'] = [{'id': 'call_' + uuid.uuid4().hex[:12], 'type': 'function',
                              'function': {'name': call['name'], 'arguments': json.dumps(call['arguments'])}}]
        finish = 'tool_calls'
    return {'id': 'chatcmpl-' + uuid.uuid4().hex[:12], 'object': 'chat.completion', 'created': int(time.time()),
            'model': model, 'choices': [{'index': 0, 'message': msg, 'finish_reason': finish}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({'data': [{'id': 'mock', 'object': 'model'}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        with open(ARGS.log, 'a') as f:
            f.write(json.dumps(req) + '\n')
        text, call = decide(req.get('messages', []), req.get('tools', []))
        resp = completion(req.get('model', 'mock'), text, call)
        if req.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            msg = resp['choices'][0]['message']
            delta = {'role': 'assistant', 'content': msg.get('content')}
            if msg.get('tool_calls'):
                delta['tool_calls'] = [dict(tc, index=i) for i, tc in enumerate(msg['tool_calls'])]
            for chunk in ({'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                          {'choices': [{'index': 0, 'delta': {}, 'finish_reason': resp['choices'][0]['finish_reason']}],
                           'usage': resp['usage']}):
                chunk.update({'id': resp['id'], 'object': 'chat.completion.chunk', 'created': resp['created'],
                              'model': resp['model']})
                self.wfile.write(f'data: {json.dumps(chunk)}\n\n'.encode())
            self.wfile.write(b'data: [DONE]\n\n')
            return
        body = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--log', default='/tmp/mock_llm.jsonl')
    ap.add_argument('--commands', nargs='*', default=['python3 .git/kit/fin.py'])
    ARGS = ap.parse_args()
    ThreadingHTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
