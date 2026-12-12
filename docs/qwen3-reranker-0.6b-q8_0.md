# Qwen3-Reranker 0.6B Q8_0

Qwen3-Reranker-0.6B scores how well each document answers a query, so you can
reorder search results before you show them or hand them to a language model.
Gufo serves this quantized build through `gufo serve rerank`.

## Files

One model id, one file:

```sh
gufo model install qwen3-reranker-0.6b-q8_0
```

- File: `qwen3-reranker-0.6b-q8_0.gguf`
- Size: 639153184 bytes
- File count in the install set: 1

The tokenizer comes from the same GGUF file's metadata. No `tokenizer.json`,
no second component, no `--tokenizer-model` option.

## Run

```sh
gufo serve rerank --model qwen3-reranker-0.6b-q8_0 \
  --served-model-name qwen3-reranker-0.6b
curl -sS http://127.0.0.1:8080/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-reranker-0.6b","query":"what is a reranker",
       "documents":["A reranker orders search results by relevance.",
                    "Bananas are yellow."],"top_n":1}'
```

`--served-model-name qwen3-reranker-0.6b` keeps the public model ID stable:
precision is not part of the serving contract, so downstream clients need
no change.

The server answers at `POST /v1/rerank`, `/v1/reranking`, `/rerank`,
`/reranking` and `/v2/rerank`. Results come sorted by `relevance_score`,
from most to least relevant, and `top_n` keeps the first ones.

A directory holding both `model.safetensors` and a `.gguf` file fails to
load naming both files; remove one side to serve the other. The load log
reports format, path and device bytes.

## Limits

- The BF16 safetensors checkpoint is not served by this extension; it would
  duplicate core. This extension serves only the Q8_0 GGUF above.
- The 4B and 8B rerankers are not supported.
