"""Private import hook for the three audited Qwen C54 files. No SGLang edits."""
import importlib.util
import os
import sys

REPLACED = {
    'sglang.srt.managers.tokenizer_manager',
    'sglang.srt.managers.io_struct',
    'sglang.srt.managers.data_parallel_controller',
}
FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), 'patched')
class C54Only:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname in REPLACED:
            file = os.path.join(FOLDER, fullname.rsplit('.', 1)[1] + '.py')
            return importlib.util.spec_from_file_location(fullname, file)
        return None
if os.getenv("Q38_C54_OVERLAY") == "1":
    sys.meta_path.insert(0, C54Only)
