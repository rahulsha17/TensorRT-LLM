# Versioned execution (prototype)

An interruptible agent often replaces a request that is still running: the user
edits the prompt, a tool result arrives, or a plan changes. Versioned execution
lets the client say that the new request **supersedes** the old one. The old
request stops producing output at once, and the new one may reuse the KV cache
of the prefix both requests share.

This is a prototype. It covers aggregated serving on one GPU through the Python
LLM API, and it is off unless the executor starts with `TRTLLM_ENABLE_RETIRE=1`.

## Usage

```python
from tensorrt_llm import LLM
from tensorrt_llm.retire_params import RetireParams

llm = LLM(model="...")  # started with TRTLLM_ENABLE_RETIRE=1

first = llm.generate_async(prompt_v0, retire_params=RetireParams(scope_id="session-7", epoch=0))
# ... the context changes before `first` finishes ...
second = llm.generate_async(prompt_v1, retire_params=RetireParams(scope_id="session-7", epoch=1))

first.result()   # raises RequestSupersededError
second.result()  # completes normally
```

A scope is a sequence of versions. Its first request may use any epoch, and
each later request must use the next epoch. A request whose epoch is not the
next one is rejected and does not change the scope.

## Guarantees

The client stops receiving output from a superseded version before its
successor is submitted. Responses queued for the old result are discarded, and
a consumer blocked on the old result wakes with `RequestSupersededError`.

In the executor, a revision proceeds in stages:

1. **Advance.** The predecessor is cancelled through the usual cancellation
   path and is not scheduled again. Its KV cache manager is asked to keep its
   cache open when the request is released.
2. **Fence.** The successor stays in the waiting queue until the predecessor
   has been terminated and no batch that is still in flight includes it. The
   successor never runs while the predecessor's kernels may still write KV.
   Once admitted, the successor takes its predecessor's place in admission
   order: it goes ahead of requests that arrived after the first version of
   its scope, as that version would have.
3. **Align.** When the successor is activated, the certified prefix is the
   longest common token prefix of the two versions, limited to tokens the
   predecessor committed. It is rounded down to whole blocks and always leaves
   at least one prompt token to compute.
4. **Resume.** The successor matches the retained blocks through ordinary
   prefix reuse. No pages are written in place or shared outside the radix tree.
   Once the fence opens, the retained cache is suspended: its pages stay owned
   but may move to a lower cache level, so the hold does not occupy the GPU.
5. **Reclaim.** The retained cache is closed when the successor's own cache
   exists, when the successor leaves the engine, when the hold reaches its
   deadline, when a KV resume or allocation fails while a retained cache may
   still hold GPU pages (before it is suspended, or when no lower cache level
   has room for them), or at
   prefix-cache reset and shutdown. A hold released early leaves its blocks
   in the reuse tree, where they can be evicted. Closes run after the next
   forward step is launched, so they overlap GPU work.

Each retained cache is held for at most `TRTLLM_RETIRE_HOLD_TIMEOUT_S` seconds
(default 30), and the deadline is never extended. Retained caches keep the
scheduler's hold probe set and keep `should_stop_processing` false until they
are released.

With the flag on, the scheduler also lets a context request that cannot get
KV pages recompute-pause a newer started request once no decode request holds
GPU pages, even with a cache tier below GPU. Without this, partial prefills
that each hold GPU pages and each need more can stall admission when the GPU
cache is small.

Requests that do not set `retire_params` take the same path as before, and so
does every request when the flag is off.

## Requirements

The executor refuses to start with `TRTLLM_ENABLE_RETIRE=1` unless all of the
following hold:

- KV cache manager V2 with block reuse enabled.
- A single rank: no tensor, pipeline or attention data parallelism.
- Aggregated serving: no KV cache transceiver or connector.
- No speculative decoding.
- No KV cache sharing lender, multiple locality domains or host history
  reservations.

Versioned requests must sample a single sequence. Beam search, `n > 1` and
`best_of > 1` are rejected.

## Limitations

- Only the in-process LLM API carries `retire_params`. `trtllm-serve` and the
  ZMQ request wire do not. In strict ZMQ mode the request is rejected, and in
  automatic mode it falls back to pickle.
- Epochs are ordered per frontend. Several frontends that share a scope are not
  supported.
- A predecessor that finishes before it is superseded is released normally.
  Its successor may still reuse the blocks it committed to the radix tree, but
  nothing holds them for it.
- Reuse is limited to the namespace of the predecessor: the same cache salt and
  LoRA task.
