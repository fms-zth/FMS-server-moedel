import argparse
import json
from urllib.request import urlopen

parser = argparse.ArgumentParser()
parser.add_argument('--port', type=int, default=30000)
url = f'http://127.0.0.1:{parser.parse_args().port}'
with urlopen(url+'/health',timeout=15) as response:
    print('health',response.status)
with urlopen(url+'/server_info',timeout=15) as response:
    info = json.load(response)
for key in ('tp_size','dp_size','attn_dp_size','ep_size','chunked_prefill_size',
            'enable_hierarchical_cache','hicache_size','max_running_requests',
            'moe_a2a_backend','context_length','mem_fraction_static'):
    print(key,info.get(key))
