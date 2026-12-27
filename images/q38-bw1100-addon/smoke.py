"""Run only on a dedicated node after startup. Never log model output."""
import json
from urllib.request import Request, urlopen

URL = 'http://127.0.0.1:30000'
with urlopen(URL+'/health', timeout=15) as r:
    if r.status != 200:
        raise RuntimeError('health')
with urlopen(URL+'/server_info', timeout=15) as r:
    info = json.load(r)
for k, v in dict(tp_size=8, dp_size=8, ep_size=8, enable_dp_attention=True,
                 context_length=262144, chunked_prefill_size=2048, kv_cache_dtype='fp8_e4m3',
                 speculative_algorithm='EAGLE', speculative_num_steps=3,
                 speculative_eagle_topk=1, speculative_num_draft_tokens=4,
                 moe_runner_backend='triton', model_path='/model').items():
    if info.get(k) != v:
        raise RuntimeError('Unexpected ' + k)
graph = info['cuda_graph_config']
if graph['decode']['backend'] != 'full' or graph['decode']['max_bs'] != 8 or graph['prefill']['backend'] != 'disabled':
    raise RuntimeError('graph')
body = dict(model='Qwen3.8-Flash-Next', temperature=0, max_tokens=32,
            messages=[dict(role='user', content='Return only the number equal to 18 + 24.')],
            chat_template_kwargs=dict(enable_thinking=False))
req = Request(URL+'/v1/chat/completions', json.dumps(body).encode(), {'Content-Type':'application/json'})
with urlopen(req, timeout=180) as r:
    data = json.load(r)
if data['choices'][0]['message']['content'].strip() != '42' or data['usage']['completion_tokens'] < 1:
    raise RuntimeError('generation')
print('Health, configuration and generation OK')
