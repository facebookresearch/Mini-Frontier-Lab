This trainer builds on the supplied prefix-trie trainer (solution v5). Its original
chunk layouts and gated delta-rule implementation derive from Flash Linear Attention;
the MIT notice is reproduced below.

The Hopper sparse attention backward in direct_kernel.py adapts
vllm/vllm_flash_attn/cute/flash_bwd_sm90.py from the installed vLLM distribution.
The changes use direct fp32 dQ accumulation and double-buffer Q/dO. FlashAttention
is BSD-3-Clause; see LICENSE-flash-attention.txt and AUTHORS-flash-attention.txt.
vLLM is Apache-2.0; see LICENSE-quack.txt.

The gated matrix-product epilogues in scaled_epi.py extend Quack
(Wentao Guo and Tri Dao), under Apache-2.0; see LICENSE-quack.txt.
The CUDA, CUTLASS DSL, PyTorch, Transformers, Quack, vLLM and FlashAttention
packages themselves are loaded from the runtime.

MIT License

Copyright (c) 2023-2025 Songlin Yang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
