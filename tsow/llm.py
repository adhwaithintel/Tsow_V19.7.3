"""OpenAI-compatible chat client for vLLM and Ollama's /v1 endpoint."""
import json, re, time
import requests
try:
    from json_repair import repair_json
except Exception:
    repair_json = None

class LLMError(RuntimeError):
    pass

def parse_json(text):
    t = re.sub(r'<think>.*?</think>', '', (text or '').strip(), flags=re.S).strip()
    t = re.sub(r'^```(?:json)?\s*|\s*```$', '', t, flags=re.I).strip()
    if not t: raise LLMError('The model returned an empty response.')
    s, e = t.find('{'), t.rfind('}')
    if s >= 0 and e > s: t = t[s:e+1]
    try: obj = json.loads(t)
    except Exception:
        try: obj = json.loads(re.sub(r',\s*([}\]])', r'\1', t))
        except Exception:
            if repair_json is None: raise LLMError('Model output was not valid JSON.')
            obj = repair_json(t, return_objects=True)
    if not isinstance(obj, dict): raise LLMError('Model output was JSON but not an object.')
    return obj

class LocalLLM:
    def __init__(self, base_url, model, api_key='not-needed', temperature=0.1, max_tokens=4096, context_length=16384, timeout=300):
        self.base_url = base_url.rstrip('/')
        self.model, self.api_key = model, api_key or 'not-needed'
        self.temperature, self.max_tokens = float(temperature), int(max_tokens)
        self.num_ctx, self.timeout = int(context_length), int(timeout)

    def _headers(self):
        return {'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'}

    def list_models(self):
        try:
            r = requests.get(f'{self.base_url}/models', headers=self._headers(), timeout=12)
            r.raise_for_status()
            return [m.get('id', '') for m in r.json().get('data', []) if m.get('id')]
        except Exception as exc:
            raise LLMError(f'Cannot reach model endpoint {self.base_url}: {exc}')

    def chat_json(self, messages, schema, schema_name='tsow_extraction'):
        started = time.perf_counter()
        body = {'model': self.model, 'messages': messages, 'temperature': self.temperature,
                'max_tokens': self.max_tokens, 'stream': False,
                'response_format': {'type': 'json_schema', 'json_schema': {'name': schema_name, 'strict': True, 'schema': schema}}}
        try:
            response = requests.post(f'{self.base_url}/chat/completions', json=body, headers=self._headers(), timeout=self.timeout)
            # Some OpenAI-compatible servers/models do not support strict JSON schema. Retry once with JSON mode.
            if response.status_code in (400, 404, 422) and any(x in response.text.lower() for x in ('response_format', 'json_schema', 'schema')):
                body['response_format'] = {'type': 'json_object'}
                response = requests.post(f'{self.base_url}/chat/completions', json=body, headers=self._headers(), timeout=self.timeout)
            if response.status_code >= 400:
                raise LLMError(f'HTTP {response.status_code}: {response.text[:700]}')
            payload = response.json(); choice = payload['choices'][0]
            raw = choice.get('message', {}).get('content') or ''
            finish = choice.get('finish_reason')
            if finish == 'length': raise LLMError(f'Output reached max_tokens={self.max_tokens}; increase LLM_MAX_OUTPUT_TOKENS or reduce source length.')
            return parse_json(raw), {'latency_seconds': round(time.perf_counter()-started, 2), 'finish_reason': finish,
                                     'schema_enforced': 'json_schema', 'model': self.model,
                                     'usage': payload.get('usage', {})}
        except requests.RequestException as exc:
            raise LLMError(f'Model server request failed ({self.base_url}): {exc}')
