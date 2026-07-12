# RAG from scratch

**RAG retrieval built from scratch in TypeScript — no Pinecone, no LangChain, just embeddings + cosine similarity — to understand what vector DBs actually do.**

## Run it

```bash
npm install
npx tsx rag.ts
```

The embedding model (~25MB) downloads on first run and is cached after that. Everything runs locally on CPU — no API key, no network calls per query.

## The pieces

| File | What it does |
| --- | --- |
| [embed.ts](embed.ts) | Loads `all-MiniLM-L6-v2` locally, turns text into a 384-dim vector, scores two vectors with `cosineSim` |
| [rag.ts](rag.ts) | Reads `docs.txt`, embeds every paragraph into an in-memory "index", retrieves the top-k for a question |
| [docs.txt](docs.txt) | The knowledge base — 18 paragraphs of restaurant-POS documentation |
| [types.ts](types.ts) | `Vector = number[]`, `Chunk = { text, vector }` |

## What I learned

### The embedding model runs locally and costs nothing

`pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2')` downloads a ~25MB ONNX model once and runs it on the CPU. No API key, no network call per embedding. The model emits one vector per *token*, so `pooling: 'mean'` averages them into a single vector for the whole sentence.

### `normalize: true` is what makes similarity cheap

Normalizing scales every vector to unit length. Once both vectors have length 1, the cosine between them **is** their dot product — so the entire similarity function is a multiply-and-sum loop:

```ts
function cosineSim(a: Vector, b: Vector): number {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}
```

That's the whole trick. A vector database is mostly this loop plus an index so you don't have to run it against every row.

### The "vector database" is just an array

`PINECONE` in [rag.ts](rag.ts#L6) is a `Chunk[]`. Retrieval is `map` → `sort` → `slice`. At 18 chunks a linear scan is instant; the reason Pinecone/pgvector exist is that this becomes O(n) misery at a million chunks, so they add an approximate-nearest-neighbour index. Nothing about the *concept* changes.

### `.map(async …)` gives you promises, not values

The first version of the index build was `Chunk[]`-shaped in intent but `Promise<Chunk>[]` in reality — an async callback returns a promise immediately, so `chunk.vector` was `undefined` and `cosineSim` silently scored garbage. `await Promise.all(...)` around the `.map` is what collapses it back to real data. Watch for this whenever you async-map.

## Reading the scores

Three test queries against the same 18 chunks. Real output from `npx tsx rag.ts`, and each one taught something different.

### Query 2 — "why is my tax amount slightly off after applying a discount"

```
0.560  Invoice-level discounts are prorated across line items before tax calculation. This
       means a 10 percent bill discount reduces each item's taxable base proportionally,
       which can cause minor rounding differences of one or two fils.
0.288  VAT is calculated at the line-item level for all outlets in the UAE region…
0.217  Partial refunds are supported only for orders that have not been settled…
```

Textbook retrieval. Right chunk at the top, then a cliff: **0.56 → 0.29**, a 2x drop.

**The gap between #1 and #2 matters more than the absolute score.** That cliff is the signature of a confident retrieval — the system is saying "it's this one, and I'm sure."

### Query 3 — "how do I train a machine learning model"

```
0.068  The kitchen display system refreshes order tickets every 3 seconds…
0.022  Table reservations can be taken up to 30 days in advance…
0.001  Daily sales data is streamed to the analytics warehouse every 15 minutes…
```

Nothing in the corpus is about ML, and the scores show it. That's the noise floor.

But notice retrieval **still returned three chunks**. It always will — `slice(0, k)` has no opinion about relevance. The fix is a threshold:

```ts
if (topScore < 0.25) return "I don't have information on that.";
```

That single `if` is the difference between a bot that admits ignorance and one that hallucinates confidently from irrelevant context.

### Query 1 — "customer wants their money back"

The interesting one, because it **partially failed** — and the failure is legible.

```
0.400  Partial refunds are supported only for orders that have not been settled in the
       end-of-day report…
0.374  Customers can redeem loyalty points only on dine-in and takeaway orders…   ← junk
0.373  If a customer disputes a charge after the order is completed, the outlet manager
       must raise a dispute ticket…
```

Two things went wrong.

**The best chunk didn't make the cut.** The single most relevant paragraph in the whole document — *"Refunds for cancelled orders are processed back to the original payment method within 5 to 7 business days"* — **isn't in the top 3**. A loyalty-points chunk took its place, riding on surface overlap with "customers", "orders", "payment".

**The scores are flat: 0.40, 0.37, 0.37.** Compare to query 2's sharp 0.56 → 0.29 cliff. **A flat score profile is the signature of uncertain retrieval** — the system is telling you "I found several plausible things, but nothing screamed." This is detectable *without knowing the right answer*: look at the shape of the distribution, not just the top value.

The root cause is vocabulary mismatch. The query is idiomatic ("money back"); the document is formal ("refunds are processed to the original payment method"). Embeddings close a lot of that gap — but not all of it.

**Bumping to `k=5` fixed it** — and shows exactly how narrowly the top-3 missed:

```
0.400  Partial refunds are supported only for orders that have not been settled…     ✓
0.374  Customers can redeem loyalty points only on dine-in and takeaway orders…      ✗ junk
0.373  If a customer disputes a charge after the order is completed…                 ✓
────── top-3 cutoff ──────
0.362  Refunds for cancelled orders are processed back to the original payment
       method within 5 to 7 business days…                                           ✓ THE answer
0.235  Loyalty points are awarded at 1 point per 100 rupees of net billed amount…    ✗ junk
```

The best chunk in the corpus lost its slot by **0.011**. It was never far away — the ranking just couldn't resolve it, which is what "flat scores" means in practice. Sitting one position below an arbitrary cutoff is indistinguishable from being irrelevant, and that's the entire failure mode.

Bumping `k` sounds like a free win. It isn't — see below.

## Measuring retrieval: recall, precision, and the `k` knob

Reading score shapes by eyeball only gets you so far. The two metrics that make retrieval quality a number:

- **Recall** — of the chunks that *should* have been retrieved, how many actually were.
- **Precision** — of the chunks you *did* retrieve, how many were actually relevant.

Query 1 again ("customer wants their money back"). Three chunks in `docs.txt` are arguably relevant: cancelled-order refunds, partial refunds, and disputes. So:

| k | Relevant retrieved | Recall | Precision |
| --- | --- | --- | --- |
| 3 | 2 of 3 (missed the most important one) | **67%** | **67%** |
| 5 | 3 of 3 | **100%** | **60%** |

`k=3` retrieved 3 chunks, 2 of them relevant. `k=5` retrieved 5, 3 of them relevant — it caught the missing refund chunk at #4, but also dragged in a second loyalty-points chunk at #5.

Turning `k` up **bought recall by spending precision**. That's not a coincidence, it's the shape of the whole problem.

### Why `k` is a knob and not a setting

- **Higher `k` → better recall.** More chances for the right chunk to make the cut. The missing refund chunk showing up at #4 is the proof.
- **Higher `k` → more noise and more cost.** You drag in junk (the loyalty chunks), and you pay tokens for every one of them.

So `k` tunes the balance between *"don't miss the answer"* and *"don't pay for garbage."*

`k=1` is cheap but brittle — one retrieval miss and the LLM never sees the truth. `k=50` nearly guarantees the answer is in there somewhere, but you're paying for 49 chunks of noise and, worse, **burying the signal**. This is the "lost in the middle" effect: attention dilutes across a long context, and a correct chunk sitting at position 37 can be effectively invisible to the model. More context is not monotonically better.

Every retrieval system lives on this trade-off. There is no free lunch — only measurement.

## Takeaways

- Absolute similarity scores are close to meaningless across queries. The **distribution** — top score, and the gap to #2 — is the signal.
- Retrieval always returns *something*. Thresholding is not optional.
- Retrieval failures are usually vocabulary mismatch, not a broken model.
- One paragraph per chunk is a naive strategy that mostly works. It's the first thing to revisit when retrieval is flat.
- `k` is a recall/precision dial, not a constant. Raising it can't be "free" — it always costs precision, tokens, and attention.

## Next: an eval harness

Every number in this README was computed by eyeball. I read the score lists, decided which chunks *should* have matched, and worked out recall and precision by hand. That doesn't survive contact with a second change — the moment I touch the chunking strategy or swap the embedding model, I have no way to know if I made retrieval better or worse.

So the next thing to build on top of this codebase is the smallest possible eval harness:

1. **A labelled set.** A handful of questions, each paired with the chunk IDs that genuinely answer it. For `docs.txt` that's a few lines of JSON — the ground truth for "customer wants their money back" is the three refund/dispute chunks, exactly as argued above.
2. **Metrics, computed not eyeballed.** Run every question through `retrieve()` and score recall@k and precision@k against the labels. The 67%/60% table above should fall out of a function, not out of me squinting at output.
3. **A sweep over `k`.** Print the recall/precision curve for k = 1…10. The trade-off currently described in prose becomes a table you can actually read a decision off.
4. **Then, and only then, change something.** Threshold the low-confidence queries (the `topScore < 0.25` rule). Try a different chunking strategy. Add a cross-encoder re-ranker. Each of those is a hypothesis, and the harness is what turns it into a measured yes or no.

That ordering is the whole point. Retrieval quality is not something you can feel — query 1 *looked* fine until the scores were laid out side by side, and the correct chunk turned out to be losing its slot by 0.011. Without a harness, the next tweak is superstition.
