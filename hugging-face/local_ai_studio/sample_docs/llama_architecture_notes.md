# Llama architecture notes

These notes summarize how `modeling_llama.py` in the Hugging Face Transformers library is built.

## Overall structure

`LlamaForCausalLM` is the class you load and call `.generate()` on. It contains `LlamaModel` and an output layer called `lm_head`. `LlamaModel` contains a token embedding table, a rotary position embedding module, a stack of identical `LlamaDecoderLayer` blocks, and a final RMSNorm. Llama-2-7B has 32 decoder layers, a hidden size of 4,096, 32 attention heads and a vocabulary of 32,000 tokens.

## The decoder layer

Each decoder layer has two sub-steps. First, RMSNorm, then self-attention, then a residual connection that adds the input back. Second, RMSNorm, then the MLP, then another residual connection. Residual connections let very deep models train stably.

## Attention

Attention turns every token into a Query, a Key and a Value using three linear layers. The scores are Query times Key transposed, divided by the square root of the head dimension. A causal mask hides future tokens, so the model can only look at earlier words. A softmax turns the scores into weights, and the output is the weighted sum of the Values.

Grouped-Query Attention (GQA) lets several query heads share one key/value head. For example, 32 query heads can share 8 key/value heads, which makes the KV cache 4 times smaller with almost no loss in quality.

## Rotary position embeddings (RoPE)

RoPE rotates pairs of numbers in the Query and Key vectors by an angle that depends on the token's position. Because of this, attention depends on the relative distance between two tokens rather than their absolute positions.

## The MLP

The MLP uses SwiGLU: down_proj(silu(gate_proj(x)) * up_proj(x)). In Llama-2-7B it expands each vector from 4,096 to 11,008 numbers and then shrinks it back. Attention moves information between tokens, while the MLP processes each token on its own.

## RMSNorm

RMSNorm divides each vector by its root-mean-square and multiplies by a learned weight. It is simpler and faster than LayerNorm because it does not subtract the mean.

## The KV cache

During generation, the Keys and Values of earlier tokens do not change. The KV cache stores them, so each new step only processes one new token instead of the whole sequence. Without the cache, generation would be much slower.
