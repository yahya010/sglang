"""DFLASH on a Qwen3.8-Flash-Next (Qwen4-Exp) target: the target must hand the
drafter its hyper-connection layer features. Without them the server crashed in
warmup; with wrong features the drafter is never accepted (accept length ~1)."""

import unittest

import requests

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    try_cached_model,
)

register_cuda_ci(est_time=900, stage="nightly", runner_config="8-gpu-b200")

TARGET = "nvidia/Qwen3.8-Flash-Next-NVFP4"
DRAFT = "incoai/Qwen3.8-Flash-Next-DFlash2"

# The DFlash2 model card recipe; QSA caps the verify block at 4 tokens.
ARGS = [
    "--trust-remote-code",
    "--mem-fraction-static",
    "0.85",
    "--context-length",
    "32768",
    "--linear-attn-verify-backend",
    "triton",
    "--mamba-ssm-dtype",
    "bfloat16",
    "--speculative-algorithm",
    "DFLASH",
    "--speculative-draft-model-path",
    DRAFT,
    "--speculative-num-draft-tokens",
    "4",
    "--speculative-draft-model-quantization",
    "unquant",
]

PROMPTS = [
    "Write a Python function that returns the n-th Fibonacci number iteratively, "
    "then explain its time complexity.",
    "List the planets of the solar system in order from the Sun, one per line, "
    "with one sentence about each.",
]


class TestQwen4ExpDFlashCapture(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.process = popen_launch_server(
            try_cached_model(TARGET),
            DEFAULT_URL_FOR_TEST,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=ARGS,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_drafts_are_accepted(self):
        tokens = verifies = 0
        for prompt in PROMPTS:
            out = requests.post(
                DEFAULT_URL_FOR_TEST + "/generate",
                json={
                    "text": prompt,
                    "sampling_params": {"temperature": 0, "max_new_tokens": 256},
                },
                timeout=600,
            ).json()
            self.assertTrue(out["text"].strip())
            tokens += out["meta_info"]["completion_tokens"]
            verifies += out["meta_info"]["spec_verify_ct"]
        accept_length = tokens / verifies
        print(f"DFlash2 on Qwen4-Exp: accept length {accept_length:.2f}")
        # Correct features give about 3 of 4 on B200; missing ones give about 1.
        self.assertGreater(accept_length, 1.8)


if __name__ == "__main__":
    unittest.main()
