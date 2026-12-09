import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_code(completion):
    blocks = CODE_BLOCK.findall(completion)
    if blocks:
        return blocks[0].strip()
    return completion.split("```")[-1].strip()


def run_code(code, timeout=5):
    with tempfile.TemporaryDirectory() as workdir:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-c", code],
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return None
    if result.returncode != 0:
        return None
    lines = result.stdout.strip().splitlines()
    return lines[-1] if lines else None


def run_programs(completions, workers=8):
    codes = [extract_code(c) for c in completions]
    with ThreadPoolExecutor(workers) as pool:
        return codes, list(pool.map(run_code, codes))
