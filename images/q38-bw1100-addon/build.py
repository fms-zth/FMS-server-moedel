"""Build a deterministic, uncompressed OCI Image Layout archive with stdlib."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
TAG = 'q38-bw1100-tile-tools-v1'
ARCHIVE = TAG + '.oci.tar'
FILES = ('NOTICE LICENSE.sglang launch.json weights.json files.json serve.py exact_topk.py '
         'order.hip radix.hip rsi_attention.py rsi_pack.py rsi_reducekv.py rsi_wide.py').split()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':')).encode()


def pack(files):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode='w', format=tarfile.USTAR_FORMAT) as tar:
        for name, data in sorted(files.items()):
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            tar.addfile(entry, io.BytesIO(data))
    return stream.getvalue()


def build():
    files = {'oci-layout': encode({'imageLayoutVersion': '1.0.0'})}

    def blob(kind, data):
        key = sha(data)
        files['blobs/sha256/' + key] = data
        return dict(mediaType='application/vnd.oci.image.' + kind,
                    digest='sha256:' + key, size=len(data))

    layer = blob('layer.v1.tar', pack({'addon/' + n: (ROOT/'payload'/n).read_bytes() for n in FILES}))
    config = blob('config.v1+json', encode(dict(architecture='amd64', os='linux', config={},
                  rootfs=dict(type='layers', diff_ids=[layer['digest']]))))
    manifest = blob('manifest.v1+json', encode(dict(schemaVersion=2, config=config, layers=[layer],
                    mediaType='application/vnd.oci.image.manifest.v1+json')))
    manifest['annotations'] = {'org.opencontainers.image.ref.name': TAG}
    files['index.json'] = encode(dict(schemaVersion=2, manifests=[manifest]))
    return pack(files), manifest['digest'], layer['digest']


if __name__ == '__main__':
    data, manifest, layer = build()
    Path(ARCHIVE).write_bytes(data)
    print(sha(data), ARCHIVE)
    print('manifest', manifest, 'layer', layer)
