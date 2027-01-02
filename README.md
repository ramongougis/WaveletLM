<p align="center">
  <img src="assets/waveletlm-header.svg" alt="WaveletLM" width="90%"/>
</p>

<p align="center">
  <img src="assets/divider.svg" alt="" width="85%" height="1"/>
</p>

<br>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python"></a>
  <a href="https://github.com/ramongougis/WaveletLM/actions/workflows/codeql.yml"><img src="https://github.com/ramongougis/WaveletLM/actions/workflows/codeql.yml/badge.svg" alt="CodeQL"/></a>
  <a href="https://github.com/ramongougis/WaveletLM/actions/workflows/scorecard.yml"><img src="https://github.com/ramongougis/WaveletLM/actions/workflows/scorecard.yml/badge.svg" alt="Scorecard supply-chain security"/></a>
  <a href="https://github.com/ramongougis/WaveletLM/blob/main/LICENSE.txt"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License"></a>
</p>

<br>

WaveletLM is a generative, attention-free, long-context language model inspired by Andrew Kiruluta's [Wavelet Logic Machines](https://arxiv.org/abs/2507.19514)[^1] and extended to causal language modeling. Where the original uses learnable wavelets in place of self-attention for classification over fixed, pretrained embeddings, WaveletLM adapts that approach to autoregressive next-token prediction with a learned embedding and several other differences detailed in the [Architecture](#architecture) section.

**Structure**

WaveletLM uses a learned embedding and mixes tokens using causal lifting wavelet decomposition, per-scale gated spectral mixer with SwiGLU activation, and wavelet reconstruction. This yields an architecture with no attention and O(n log n) scaling in sequence length.

The lifting's predict and update steps are small dense networks (Linear (C,C) → GELU → Linear(C,C)) which are shared across layers. While Haar-initialized, the lifting cascade becomes a learned, biorthogonal, invertible wavelet transform with MLP-style channel mixing inside it — making the lifting networks and the per-scale SwiGLU mixers the only MLP-containing components in the model (optional features, disabled by default, excepted).

A planned replacement of the current learned embedding with a fixed, human-readable semantic embedding would more than halve the trainable parameters behind our [benchmark results](#results), while extending the Wavelet Logic Machine's interpretability benefits to the generative setting. For details, see [`TO-DO.md`](TO-DO.md).

**Results**

Current [results](#results) show competitive zero-attention, fully spectral language modeling on WikiText-103 (`0.9597` BPB / `33.5` word-level PPL for Medium `893M`, `0.9797` BPB / `36.1` word-level PPL for Mini `73M`, and `0.9805` BPB / `36.2` word-level PPL for Small `239M` — all at a `256`-token context), with scaling laws derived in [`TO-DO.md`](TO-DO.md#scaling-law-projections-at-institutional-budgets). All historical per-token vs. word-level perplexity units were audited and normalized on 2026-07-20 ([Evaluation-Units Errata](TO-DO.md#evaluation-units-errata-2026-07-20-converting-historical-perplexities)); BPB is tokenizer-immune and serves as the repository's primary metric.

**Long Context & O(1) Streaming Decode**

WaveletLM generalizes far beyond its trained `256`-token block size without positional embeddings: a prompt length of `65,536` tokens on a `256`-trained model yields `0.9931` BPB vs. `0.9748` baseline (`+1.9%` BPB for a `25,500%` context increase; `0.9909` BPB at `32,768`, see [Block-Size Extension & Length Generalization](TO-DO.md#block-size-extension--length-generalization)). Because every causal lifting level depends only on a bounded lag window (`max_d` ≤ `144` for `levels=7, K=33`), `generate.py` now supports **bit-exact $O(1)$-per-token ring-buffer streaming decode** by default (`2.86 MiB` flat fp16 cache for Mini `73M` regardless of context length; pass `--no_stream` to force full-window recompute).

**Optional Associative Memory Bypass (Linear Attention)**
WaveletLM is attention-free and has no feed-forward MLP blocks by default (leaving the shared lifting predict/update networks and per-scale SwiGLU mixers as the only dense channel-mixing layers). An optional linear-attention branch is available via the associative-memory bypass (`associative_bypass_enabled: true`), targeting the content-addressable in-context key-value retrieval gap identified in the [recall localization diagnostic](TO-DO.md#localizing-the-recall-break-the-write-exists-the-read-is-missing).

**Future Plans**

Full chronological experiment notes, completed ablations, interpretability studies, and the release/v2 roadmap live in [`TO-DO.md`](TO-DO.md) (and [`FUTURE_PLANS.md`](FUTURE_PLANS.md) for the v2 architectural cleanup).

<br>

<p align="center">
<a href="#installation">Installation</a><br>
<a href="#training">Training</a><br>
<a href="#inference">Inference</a><br>
<a href="#sample-generations">Sample Generations</a><br>
<a href="#architecture">Architecture</a><br>
<a href="#results">Results</a><br>
<a href="#future-plans">Future Plans</a><br>
<a href="#license">License</a><br>
<a href="#references">References</a>
</p>


## Installation

Requires Python 3.10+, PyTorch 2.11+, and CUDA.

```bash
git clone https://github.com/ramongougis/WaveletLM.git
cd WaveletLM
pip install "torch>=2.11" "datasets<3.0" tiktoken sentencepiece tqdm torchao numpy --extra-index-url https://download.pytorch.org/whl/cu128
```

## Training

WaveletLM v2 lives in the standalone [`waveletlm/`](waveletlm/) package (`model.py`, `deltanet.py`, `train_v2.py`, `verify_v2.py`), removing legacy v1 ablation clutter while adding optional **Gated DeltaNet** associative-memory layers, `fp32`-guarded lifting reconstruction, and **CUDA-Graph `O(1)` streaming decode**. *(Pre-v2 legacy training scripts, `config.json`, `runs.md`, `plans/`, and historical April–August 2026 logs are archived in earlier git history prior to the v2 cleanup.)*

```bash
# Train WaveletLM v2 Micro (24.9M) + Gated DeltaNet [2,6] on WikiText-103 (fits 6 GB VRAM)
python waveletlm/train_v2.py --preset micro --dataset wikitext-103 --max-train-tokens 4000000 --deltanet --deltanet-layers 2,6 --mbs 8 --grad-accum 1 --optimizer Adagrad --lr 0.035

# Train WaveletLM v2 Mini (73.4M) + Gated DeltaNet [2,6] on WikiText-103 (fits 6 GB VRAM with --grad-ckpt)
python waveletlm/train_v2.py --preset mini --dataset wikitext-103 --max-train-tokens 4000000 --deltanet --deltanet-layers 2,6 --mbs 8 --grad-accum 1 --grad-ckpt --optimizer Adagrad --lr 0.03

# Run standalone v2 verification suite (Gated DeltaNet MQAR, L=16 fp16 stability, CUDA-Graph O(1) parity)
python waveletlm/verify_v2.py
```

Key v2 architectural defaults (see [`waveletlm/model.py`](waveletlm/model.py) and [`waveletlm/train_v2.py`](waveletlm/train_v2.py)):

| Option | Default | Description |
|--------|---------|-------------|
| `--preset` | `mini` | Architecture tier: `micro` (`C=256`, `L=8`, `24.8M`), `mini` (`C=512`, `L=10`, `73.4M`), `small` (`C=1024`, `L=10`, `239M`) |
| `levels` | 7 | Causal lifting wavelet decomposition levels (`S = levels + 1 = 8` scales, `fp32`-guarded inverse lifting) |
| `mlp_expansion` | 0 | Feed-forward MLP disabled by default (`0` = fully spectral core) |
| `--deltanet` / `--deltanet-layers` | Optional (`2,6`) | Adds chunkwise-parallel **Gated DeltaNet** linear-attention branches (`+0.55%` params) for exact in-context recall (`MQAR: 2.9% -> 100%`) |
| `wavelet_crawl_k` | 33 | Learned causal dilation mixing window per level via exact depthwise `F.conv1d` |
| `tie_embedding_to_lm_head` | True | Share token embedding and LM head weights |
| `block_size` | 256 | Training context length (`O(1)` streaming generalizes to 32k–65k+ at inference) |
| `--mbs` / `--grad-accum` | `8` / `1` | Micro-batch size & gradient accumulation (`--grad-ckpt` fits Mini 73M in ~1.0 GB VRAM) |
| `--optimizer` / `--lr` | `Adagrad` / `0.03–0.035` | Batch-scaled Adagrad, AdamW, or **Muon+AdamW** hybrid (`--optimizer Muon`) with `warmup=0.30` and shipping dropouts |
| `--dataset` | `wikitext-103` | Dataset cache (`wikitext-103`, `wikitext-2`, `tinystories`, `curriculum` [`25% TinyStories + 25% SimpleWiki + 50% FineWeb-Edu`], `fineweb-edu`) |
| `--resume` / Efficiency Hooks | Optional | In-place warm-start adaptation (`--resume`), lossless cross-whitespace **`SuperBPE`** (`--superbpe` / `--train-superbpe`, Mean-Init vocab expansion), zero-init **`Engram`** $O(1)$ conditional memory gate (`--engram`), zero-init **Looped Wavelet Depth** (`--loop-start/--loop-end/--loop-steps`), and synthetic TPT data mixing (`--synthetic-mix`); see [`scripts/bench_efficiency_ablations.py`](scripts/bench_efficiency_ablations.py) |

v2 training runs save `results_v2.json` and checkpoints under `logs/v2_<preset>_<dataset>_<timestamp>/`.


## Inference

`WaveletLMv2` supports **bit-exact `O(1)`-per-token ring-buffer streaming decode** accelerated via **`CUDAGraphStreamRunner`** (`54.0 tok/s` for Mini `73.4M` and `62.8 tok/s` for Micro `24.9M` on a 6 GB RTX 2060, with `~2.86 MiB` constant fp16 streaming cache regardless of context length). Legacy v1 checkpoints (`best_model_pg-19.pt`, `best_model_wikitext-103.pt` on [HuggingFace](https://huggingface.co/anarmorarm/WaveletLM/tree/main)) can be loaded directly into `WaveletLMv2.from_v1_checkpoint(...)`.

- **WaveletLM v2 Mini + DeltaNet (`73.41M`, WikiText-103):** `54.0 tok/s` CUDA-Graph `O(1)` streaming on RTX 2060 (`2.86 MiB` flat fp16 cache).
- **WaveletLM v1 Mini (`72.89M`, WikiText-103, 40 epochs):** `1,252 MiB` inference VRAM, `0.9797` sliding BPB / `36.1` word-level PPL.
- **WaveletLM Legacy PG-19 (`808M`) / WikiText-103 (`883M`):** `5,266–5,730 MiB` inference VRAM, `28.3–28.8 tok/s` eager full-window on an RTX 5090.

```python
from waveletlm import CUDAGraphStreamRunner, WaveletLMv2

# Load a legacy v1 or native v2 checkpoint and stream at O(1) memory/step via CUDA Graphs
model = WaveletLMv2.from_v1_checkpoint("best_model_wikitext-103.pt", cfg, vocab_size=50257, device="cuda").eval()
runner = CUDAGraphStreamRunner(model, batch_size=1, device="cuda")
```

**Controlling generation context length & streaming decode:** Every causal lifting level depends only on a bounded lag window (`max_d` ≤ `144` for `levels=7, K=33`), and each optional Gated DeltaNet branch maintains a fixed-size `O(d_k × d_v)` recurrent state matrix, so streaming decode runs in constant time and constant memory for arbitrarily long contexts.

```bash
# long prompt, ingested in full via O(1) streaming cache:
python generate.py --checkpoint best_model_wikitext-103.pt \
    --generation_max_context 16777216 --prompt "Your very long prompt here"

# cap sliding-window context explicitly (falls back to full-window recompute):
python generate.py --checkpoint best_model_wikitext-103.pt \
    --generation_max_context 1024 --no_stream --prompt "Your long prompt here"
```

Additional options:

```bash
python generate.py --checkpoint best_model_pg-19.pt \
    --prompt "Your prompt goes here." --num_tokens 1024 --seed 1337 \
    --n 1 --temperature 1.0 --strategies --ptq8
```

### Inference Strategies:

Can run all strategies together with `--strategies` or individual ones. Use `--help` for a complete list.

Use all inference strategies:

```bash
python generate.py --checkpoint best_model_pg-19.pt --strategies
```

Some strategies options:

```bash
python generate.py --checkpoint best_model_pg-19.pt --entropy_adaptive \
    --lookahead_k 3 --lookahead_depth 5 --best_of_n 5 --clean_spacing \
    --wavelet_coherence
```

The `--strategies` flag enables:

- Entropy-adaptive temperature (capped at 0.9)
- `top_p=0.85`
- `repetition_penalty=1.2`
- Metrics logging (`mean_log_prob`, `Distinct-n`, `Rep-4`)
- WikiText-103 spacing cleanup

### Post-Training Quantization (PTQ; optional)

Near-lossless uniform 8-bit PTQ:

```bash
python generate.py --checkpoint best_model_pg-19.pt --ptq8
```

PTQ effects:

- +0.0001 BPB hit (negligible performance impact)
- Shares quantized embedding/LM-head weights cleanly via `TiedQuantizedLMHead` (no embedding duplication)
- ~50% less checkpoint file size
- ~12% less tok/s currently (fake-quant dequantizes to fp16 per step); expected 1.4–2.2× faster with bit-packed kernels. See [Bit-Packed PTQ Kernels](TO-DO.md#bit-packed-ptq-kernels).


## Sample Generations

### PG-19

Selections from the legacy PG-19 best run's generations log *(archived in git history prior to the v2 cleanup)*:


**Sample A** with prompt "The history of":

> The history of the world is a long and painful one. It has been so 
> much neglected, that it may be said to have become known through all 
> ages; but its influence is not confined solely to the individual or 
> class, nor even to those who are in any way connected with it. The 
> first thing which strikes us on entering into this subject is, that 
> there is no other mode by which we can bring ourselves to do justice 
> to our fellow-men; for what is more extraordinary than that they 
> should be able to find out the real character of those whom we are 
> about to see? If such were their intentions, as I have before stated, 
> then it would be very difficult indeed for them to keep themselves 
> alive at the present moment; because, if we take away from them 
> anything that makes life pleasant, or comfortable, or agreeable, they 
> must give up all thoughts of it.

<details>
<summary><h3 style="display:inline">More PG-19 samples</h3></summary>

**Sample B** with prompt "She turned to him and said":

> She turned to him and said, "I have been thinking a great deal about 
> you. I know that your father is a very good man; but he would not give 
> me his consent if I were to marry him. But it will be all the same with 
> me." He looked at her as though she had spoken to him out of a book 
> which was lying on the table. When he spoke again there came into her 
> face the expression of a most intense earnestness--a look of deep 
> emotion. It seemed to him that she felt for one moment as if she could 
> read his soul through this wonderful eyes: they were full of tenderness 
> and affection, and she knew that in them lay love's highest hope and 
> joy. Then she rose and walked slowly back to the house, leaving him 
> alone with the dead.
>
> CHAPTER XXXV. A CONFESSION OF ROMANCE.

**Sample C** with prompt "'Beware the High Elf mage,' exclaimed Antimour...":

> 'Beware the High Elf mage,' exclaimed Antimour. 'Although a novice, I 
> sense much arcane affinity within him.' Then he added: 'You have been 
> taught to read and write; but you are now in the seventh heaven of 
> bliss!' 'I am not so old as that, my lord,' replied the astrologer; 
> 'but there is no reason why I should be happy without you.' The 
> astrologer shook his head doubtfully. 'There is nothing for it, then,' 
> said he; 'for the present at least we will talk about the matter. 
> Meanwhile I must tell thee how thou didst come into this world. In what 
> way didst thou escape from thine enemies?' 'By means of some magic 
> wand which I possessed,' answered the magician.

Since PG-19 contains data from 1919 and earlier, this prompt is out of distribution. It uses post-Tolkien fantasy diction which the model routes to the closest pre-1919 register: Edwardian fairy-tale and Arabian Nights prose.

**Sample D** with prompt "The spaceship finally arrived in the Alpha Centauri system":

> The spaceship finally arrived in the Alpha Centauri system. It was 
> found that this would be very much like a double-acting motor, but it 
> was not to be compared with one of these machines which had been 
> invented by Professor Thomson and constructed for him by himself at 
> his own expense. In order to make use of such a machine he must have 
> an efficient engine capable of performing its work as soon as possible.
>
> [Illustration: FIGS. 1, 2, 3 and 4.--DIAGRAM OF ELECTRICAL DICTIONARY 
> INVENTION. A simple form of the principle shown is shown on the 
> accompanying diagram (Fig. 7), which represents a rectangular piece of 
> wire attached to the base of a cylinder.

A second out-of-distribution prompt. The model has no training data on spaceships or interstellar travel, so it routes these to the closest pre-1919 register: a Victorian mechanical-engineering treatise with a figure caption.

**Sample E** with prompt "The soldiers marched" and naive sampling (no `--strategies`, default `temp=1.0`, and `top_p=0.95`):

> The soldiers marched in uniform. Ten minutes later, Mr. Farrell 
> approached Mr. Talbot and the captain of police. He had been told that 
> he must start immediately for New York, and sent for his son, Mr. 
> Waters, to meet him there. With this he departed on his return, leaving 
> his wife in such distress at the selfish desertion of her husband and 
> son as to despair of recovering the stolen property. But both Frank and 
> Harry were deeply anxious about her. They knew that their father would 
> not thank them for killing the lady with whom they had arrived; and 
> when he told them how it was done she resolutely turned away her head. 
> And

One-shot naive sample (without `--strategies`). Naive samples retain more of the model's raw distribution and tend to mix domains more loosely.

**Sample F** with prompt "The history of" and naive sampling (no `--strategies`, default `temp=1.0`, and `top_p=0.95`):

> The history of her interest in the modern world during this quarter, 
> has been given to the journal in which she appeared during her stay; 
> and I could mention no names more memorable than those connected with 
> the several sessions at this distinguished lady's house. In 1856, Mr. 
> Ramsey began the voyage along one of the many channels by which Boston 
> had heretofore eluded him, with very valuable additions to his papers.
>
> On January 30, 1833, a small packet arrived at Charleston from Jamaica, 
> designed for the benefit of George (afterwards Lord) Wilmot, an officer 
> in the American army--a man well qualified to fulfill all the duties 
> of a seaman as before stated. He remained at Point Cotterand until 
> October, 1827, when he died in his lodgings, without either pecuniary 
> credit or pecuniary obligations. At the close of 1805 Mrs. Fry visited 
> us. She had previously known her husband, who held an appointment 
> within a few miles of Camden Town.

Randomly selected naive sample (without `--strategies`) out of 20.

</details>

### WikiText-103

Selections from the legacy WikiText-103 best run's generations log *(archived in git history prior to the v2 cleanup)*:

**Sample A** with prompt "The history of":

> The history of the city is reflected in its architecture, which includes 
> the historic Old Town and New Castle County Courthouse Square Historic 
> District. The building was designed by John H. Stevens, who also 
> designed the Albany-Fulton Celebration in 1906 and built a steel-hulled 
> shipyard on the lake shore.
>
> In 1909, Fort Wayne became home to the first naval base for military 
> aviation in the United States. The Navy Yard at the former Naval Air 
> Station Pensacola (now known as the Georgia Tech Research Institute), 
> located on the campus' eastern boundary, was constructed in 1925–1926 
> near the site of the original schoolhouse.

<details>
<summary><h3 style="display:inline">More WikiText-103 samples</h3></summary>

**Sample B** with prompt "The album was released":

> The album was released on August 25, 2007 by Sony Music Entertainment 
> and features several songs from the record including "Never Say Die", 
> "The Show", "Don't Cry for Me Argentina" and a cover of "I Can Only 
> Imagine (But You Are Not Alone)".
>
> In 2009, Tyler performed at the Rock in Rio festival held in Lisbon, 
> Portugal; a performance which included performances of his own 
> compositions by Queen Latifah and Ali Zardari. On July 1, 2010 he sang 
> "O Holy Night" during the closing ceremony of the 2012 Summer Olympics 
> opening ceremony at London Olympic Stadium as part of the celebrations 
> of the 75th anniversary of the United States Declaration of Independence.

**Sample C** with prompt "The species was first described":

> The species was first described by Swedish zoologist Carl Linnaeus 
> in 1758 as Agaricus adustus. The genus name is derived from the Latin 
> words perma "to tie", and pous ("like") means "with a large head". In 
> 1821, French mycologists Jean-Baptiste de Lacaille placed it in section 
> Cricetae of the order Carnivora. He later renamed it Spongiforma 
> punctata after the Greek kribensis.
>
> P. nigriceps was originally classified under its current binomial name 
> Sirmuellera speciosa; however, this has been rejected on the grounds 
> that Lactarius deterrimus may not be closely related to Boletus edulis 
> or other similar fungi in general. 

**Sample D** with prompt "Born in":

> Born in the city, and the people who have been living there. The town's 
> only synagogue is located on a hill overlooking the street; it was 
> built by John D. Rockefeller, Jr.
>
> A museum dedicated to the history of Jewish culture in Israel opened 
> in 2008 at the former Beth Elohim building. It features an original 
> painting from the Al-Fakhri Mosque that hangs in the Temple. This is 
> one of four mosques in the district named after Abraham Lincoln.
>
> Hebron Church (Hebrew: בית לחברג 'ה) is believed to be the oldest part 
> of Jerusalem's Old City. The name means "holy place" or "place of 
> prayer" in Islamic law and Arabic texts dating back to prehistory as 
> early as the 6th century BCE.

**Sample E** with prompt "The soldiers marched" and naive sampling (no `--strategies`, default `temp=1.0`, and `top_p=0.95`):

> The soldiers marched through a number of hiding places and ambushes . 
> These were the first major engagements that took place during this 
> time — only one is known from sources , although most historians agree 
> the number differs in details . )
>
> The rebel army commenced its march from Livno on 29 October , followed 
> by their advance towards Palermo on 21 November . So – when there was 
> some initial resistance to that tactic – General Guy de Croix — 
> Enghien 's men started gathering at dawn on September 20 , but most 
> would not arrive until midday . Their combined forces divided into 
> two columns , with reinforcements arriving from all sides within 
> hours . The main

**Sample F** with prompt "The history of" and naive sampling (no `--strategies`, default `temp=1.0`, and `top_p=0.95`), but with the spacing post-processing fix now included in naive generations:

> The history of the tropical cyclone is unknown, but official records 
> suggest it formed on May 31. It developed into a tropical storm later 
> that day. After turning to the northeast, on September 20 Huron 
> strengthened into a hurricane while east-southeast of Bermuda. During 
> that time, Hurricane Humberto destroyed another ship in a prolonged 
> action. In late October, Ione crossed into the eastern Gulf of Mexico; 
> however, it reintensified slightly and later peaked with winds of 100 
> mph (160 km/h) as it drifted through western Cuba.

Note the typical failure mode with the naive generation: register-coherent meteorological prose, but the model freely interleaves the names of multiple unrelated real storms (Huron, Humberto, Ione) within a single passage. Without `--strategies`, the model does not employ a more conservative sampling regime.

</details>


## Architecture

<p align="center">
  <img src="assets/waveletlm-architecture.svg" alt="WaveletLM architecture" width="80%"/>
</p>

The high-level architectural premise, using learnable wavelets in place of self-attention as a sequence mixer, follows Kiruluta's Wavelet Logic Machines[^1]. WaveletLM extends this approach from sentiment classification to language modeling with several architectural additions and components, detailed below.

### Forward Pass

The complete embedding → logits equations for the headline model, exact to the code.

<details>
<summary><b>Expand</b></summary>

The equations below describe the headline configuration (C=1024, L=10 layers, `levels`=7 → 8 wavelet scales) with:
- all ablated features excluded: no MLP, no PKM/FwPKM, the Walsh–Hadamard transform off (`mixer_transform=identity`), no per-layer output projection (`skip_proj_out=true` — removed 2026-07-05 for a **−0.0079 BPB win**; see [Release Pipeline](TO-DO.md#release-pipeline)), and no mixer recurrence or mixer depth
- all always-on pieces included (lifting wavelets, gated mixer, cross-scale gating, decompose-bypass, per-layer embedding, both per-scale LayerNorms, scale weights, wavelet crawl, and learned residual)
- tensors with shape $`(B, T, C)`$ unless noted; since $`C_p = \mathrm{next\_pow2}(C) = 1024 = C`$, the power-of-two padding is a no-op and everything is written in $`C`$
- the lifting predict/update networks $`P_k, U_k`$ ($`k=0,\dots,6`$) shared across all layers (`shared_lifting_weights`)
- the mixers, LayerNorms, and scalars are per-layer (superscript $`\ell`$).

**Embedding** (tied matrix $`W \in \mathbb{R}^{V\times C}`$, the same matrix used by the head):

<div align="center">

$`\displaystyle x^{(0)} = \mathrm{Dropout}(E), \qquad E_{b,t} = W_{\,\mathrm{idx}_{b,t}}, \qquad e := E .`$

</div>

**WaveletLM block**, repeated for $`\ell = 1,\dots,L`$, mapping $`x^{(\ell-1)} \mapsto x^{(\ell)}`$ (pre-norm):

Per-layer embedding injection, then the block LayerNorm:

<div align="center">

$`\displaystyle u = x^{(\ell-1)} + \gamma_e^{(\ell)}\, e, \qquad h = \mathrm{LN}_1^{(\ell)}(u).`$

</div>

Causal lifting decompose (undecimated / à-trous), with $`c_0 = h`$ and, for each level $`k = 0,\dots,6`$, a $`K{=}33`$ "crawl" — a learned softmax mixture over integer look-back lags $`o_{k,j}`$ centred on the dyadic base $`2^k`$, where $`\mathrm{shift}_{o}(c)_t = c_{t-o}`$ (zero-padded, so strictly causal):

<div align="center">

$`\displaystyle \mathrm{odd}_k = \sum_{j=1}^{33}\mathrm{softmax}(\theta_k)_j\,\mathrm{shift}_{o_{k,j}}(c_k), \qquad d_k = \tfrac{1}{\sqrt{2}}\big(\mathrm{odd}_k - P_k(c_k)\big), \qquad c_{k+1} = \tfrac{1}{\sqrt{2}}\big(c_k + U_k(d_k)\big),`$

</div>

where $`P_k, U_k : \mathbb{R}^{C}\!\to\!\mathbb{R}^{C}`$ are the per-level predict/update networks:

<div align="center">

$`\displaystyle P_k(z) = W^{P,2}_k\,\mathrm{GELU}\big(W^{P,1}_k z\big), \qquad U_k(z) = W^{U,2}_k\,\mathrm{GELU}\big(W^{U,1}_k z\big), \qquad W^{\bullet,1}_k, W^{\bullet,2}_k \in \mathbb{R}^{C\times C}`$

</div>

(hidden width $`=C`$, i.e. `lifting_hidden_mult`$`=1`$; biases and lifting-dropout zero). Haar init sets $`W^{P,1}_k=W^{P,2}_k=I`$ and $`W^{U,1}_k=I,\,W^{U,2}_k=\tfrac12 I`$, so the transform begins as $`P_k=\mathrm{GELU}`$, $`U_k=\tfrac12\,\mathrm{GELU}`$ and learns away from there. Stack the $`S=8`$ bands coarse→fine and apply the per-scale decompose-norm:

<div align="center">

$`\displaystyle \mathbf{C} = [\,c_7,\, d_6,\, d_5,\, \dots,\, d_0\,], \qquad \mathbf{C}_s \leftarrow \mathrm{LN}^{(\ell)}_{\mathrm{dec},\,s}(\mathbf{C}_s), \quad s = 0,\dots,7 .`$

</div>

Decompose-bypass bias: a causal cumulative mean of the block input plus a cross-layer carry, added to every scale through a learned per-scale channel gain $`\eta^{(\ell)}_s \in \mathbb{R}^{C}`$ (`history_gains`); $`\mu^{(0)}`$ is the detached cross-window state:

<div align="center">

$`\displaystyle \mu^{(\ell)}_t = \frac{1}{t+1}\sum_{\tau \le t} x^{(\ell-1)}_\tau, \qquad g^{(\ell)} = \mu^{(\ell)} + W^{(\ell)}_{\mathrm{x}}\,\mu^{(\ell-1)}, \qquad \mathbf{C}_s \leftarrow \mathbf{C}_s + \eta^{(\ell)}_s \odot g^{(\ell)} .`$

</div>

Per-scale gated spectral mixer with cross-scale gate routing $`R^{(\ell)}\in\mathbb{R}^{S\times S}`$. For each scale $`s`$ (width $`w_s\in\{C, C/2\}`$; $`\pi^{\mathrm{in}}_s,\pi^{\mathrm{out}}_s`$ are identity for the full-width scales $`s\le 3`$):

<div align="center">

$`\displaystyle \hat{\mathbf{C}}_s = \sum_{s'=0}^{7} R^{(\ell)}_{s,s'}\,\mathbf{C}_{s'}, \qquad \tilde{x}_s = \pi^{\mathrm{in}}_s \mathbf{C}_s, \qquad Y_s = \pi^{\mathrm{out}}_s\!\Big[\big(M^{(\ell)}_s \tilde{x}_s\big)\odot \mathrm{SiLU}\big(G^{(\ell)}_s\,\pi^{\mathrm{in}}_s \hat{\mathbf{C}}_s\big) \;+\; U^{(\ell)}_s\big(V_s^{(\ell)\top}\tilde{x}_s\big)\Big],`$

</div>

with mixer weight $`M^{(\ell)}_s`$ (init $`\approx I`$), gate $`G^{(\ell)}_s`$, and rank-4 residual $`U^{(\ell)}_s, V^{(\ell)}_s`$. Per-scale recon-norm, scale weights $`\omega^{(\ell)}_s`$, and dropout:

<div align="center">

$`\displaystyle \tilde{Y}_s = \omega^{(\ell)}_s\,\mathrm{Dropout}\big(\mathrm{LN}^{(\ell)}_{\mathrm{rec},\,s}(Y_s)\big).`$

</div>

Inverse lifting (reconstruct) — reuses the **update** nets only: each $`U_k`$ is re-applied to the stored detail and subtracted with the $`\sqrt{2}`$ restored, so inverting the update chain is structural (no inverse network is learned). With $`\tilde{Y}`$ unstacked back to $`(\tilde{a}, \tilde{d}_0,\dots,\tilde{d}_6)`$, set $`r_7 = \tilde{a}`$ and for $`k = 6,\dots,0`$:

<div align="center">

$`\displaystyle r_k = \sqrt{2}\,r_{k+1} - U_k(\tilde{d}_k).`$

</div>

The learned spectral residual closes the block — the reconstruction writes to the stream **directly** (the per-layer output projection $`W_o`$ that formerly sat here was removed via `skip_proj_out`, a −0.0079 BPB improvement; there is no learned rotation between the wavelet coefficients and the residual stream):

<div align="center">

$`\displaystyle x^{(\ell)} = \beta^{(\ell)}\Big[\alpha^{(\ell)}_{\mathrm{sp}}\, x^{(\ell-1)} + \mathrm{Dropout}\!\big(r_0\big)\Big].`$

</div>

$`\beta^{(\ell)}`$ is the learned scalar left over from the removed memory-module residual: with no MLP/PKM after the wavelet, it degenerates from a residual gate into a plain per-block output gain, but it remains live arithmetic and is kept here for fidelity. (Its companion LayerNorm `ln2` computes into nothing with the memory modules off and is omitted — see [No MLP](TO-DO.md#no-mlp-with-deep-c1024).) The backward formulas below absorb $`\beta^{(\ell)}`$ into $`\delta^{(\ell)}`$ for clarity.

**Head and loss** — final LayerNorm, the tied projection, and cross-entropy:

<div align="center">

$`\displaystyle \hat{x} = \mathrm{LN}_f\big(x^{(L)}\big), \qquad z = \mathrm{Dropout}(\hat{x})\,W^{\top}, \qquad \mathcal{L} = -\frac{1}{BT}\sum_{b,t}\log\,\mathrm{softmax}(z_{b,t})_{\,\mathrm{tgt}_{b,t}}.`$

</div>

</details>

### Backward Pass

The adjoint of each forward step: the gradients' structure, and where a wavelet-domain optimizer (GWT) would act on them.

<details>
<summary><b>Expand</b></summary>

The gradient flow is the adjoint of each step above; it is written out here because a wavelet-domain optimizer acts on these weight gradients, and *which* of them to compress depends on their structure.

Cross-entropy at the head gives the familiar residual, and the **tied matrix $`W`$ receives two structurally different gradients**:

<div align="center">

$`\displaystyle \delta^z_{b,t} = \frac{1}{BT}\big(\mathrm{softmax}(z_{b,t}) - \mathbf{1}_{\mathrm{tgt}_{b,t}}\big), \qquad \nabla_{W}\mathcal{L} = \underbrace{\sum_{b,t}\delta^z_{b,t}\,\hat{x}_{b,t}^{\top}}_{\text{output side: dense, all }V\text{ rows}} \;+\; \underbrace{\sum_{b,t}\big(\nabla_{E}\mathcal{L}\big)_{b,t}\ \text{scattered to row } \mathrm{idx}_{b,t}}_{\text{input side: sparse, batch tokens only}}.`$

</div>

The output term updates **every** row of $`W`$ each step; the input term, backpropagated all the way down to $`x^{(0)}`$, touches only the rows of tokens present in the batch. This dense-plus-sparse asymmetry on the largest, earliest-learning parameter is why $`W`$ is left **full-rank** under GWT.

The gradient then enters the stack and, at each block, the spectral residual splits it into a skip term and a sublayer term, from which the per-layer weight gradients fall out:

<div align="center">

$`\displaystyle \delta^{\hat{x}} = \delta^z W, \qquad \delta^{(\ell-1)} \mathrel{+}= \alpha^{(\ell)}_{\mathrm{sp}}\,\delta^{(\ell)}, \qquad \delta^{r_0} = \delta^{(\ell)} \ \text{(the write is direct — no projection between stream and coefficients)}.`$

</div>

Continuing through the inverse lifting, recon-norm, and the cross-scale gate into each per-scale mixer yields the **mixer gradients** ($`M^{(\ell)}_s, G^{(\ell)}_s, U^{(\ell)}_s, V^{(\ell)}_s`$) — the bulk of the trainable surface now that the MLP is gone. The **shared lifting** nets are special: each $`P_k, U_k`$ accumulates gradient from **all $`L`$ layers at once**, and the update net $`U_k`$ appears in both the decompose and reconstruct recursions above, so it collects a contribution from each path:

<div align="center">

$`\displaystyle \nabla_{U_k}\mathcal{L} = \sum_{\ell=1}^{L}\Big(\nabla_{U_k}^{\text{decompose}}\mathcal{L}^{(\ell)} + \nabla_{U_k}^{\text{reconstruct}}\mathcal{L}^{(\ell)}\Big).`$

</div>

So the **GWT-compressible surface** is $`\{\,M_s, G_s, U_s, V_s\ (\text{mixers}),\ P_k, U_k\ (\text{shared lifting})\,\}`$ — dense, structured, and either per-layer or summed across layers — while the tied $`W`$ stays full-rank. (The former $`W_o`$ projection has since been removed from the architecture entirely.)

</details>

### Key Components

Key components which are ON by default:

- **Learned lifting wavelets**: small two-layer GELU predict/update networks which are Haar-initialized and decompose the token sequence into multi-scale coefficients via lifting steps. Each scale carries either coarse summaries or fine details across tokens. Reconstruction reuses the "update" networks only, subtracting them back out, so inversion of the update chain is structurally guaranteed regardless of what the weights learn. One (predict, update) pair per level, with 7 pairs at block 256, are shared across all layers when `shared_lifting_weights` is true. Around 4.2M parameters per pair at C=1024 (29.4M total; 16.8M per pair at C=2048).

- **Per-scale gated spectral mixer (SwiGLU-style)**: mixes each wavelet scale independently via a gated linear layer (in identity space by default; Walsh-Hadamard optional) plus a rank-4 low-rank term. The only cross-scale coupling is a learned S×S routing matrix on the gate (S = levels + 1 = 8), so compute scales linearly in sequence length. No O(N²) token-pair term exists anywhere in the block, versus attention's O(N²). Arbitrarily long inputs decompose into the same small set of scales, allowing very large context at inference time with low degradation and, in some cases, even better performance. See the [length-generalization study](TO-DO.md#block-size-extension--length-generalization) for more info.

- **Decompose bypass**: a causal cumulative mean of the block input, combined with a cross-layer carry and scaled by learned per-scale channel gains (the $`\eta_s`$ / $`g`$ terms in [Forward Pass](#forward-pass)), added as bias to the post-decompose coefficients. Its final state also carries across windows with `decompose_bypass_cross_window` and serves as the model's only explicit cross-window memory.

- **Tied embedding / LM head**: a single V×C matrix serves as both input embedding and output head. The largest single parameter source in the fully spectral model (51.5M of 239.1M at C=1024, ~22%) and the only learned map outside the spectral blocks. Tying feeds the embedding the head's direct, loss-adjacent gradient (see [Backward Pass](#backward-pass)).

<details>
<summary><b>Additional components</b> (structural pieces and on-in-the-headline features; configurable in <code>config.json</code>)</summary>

Additional components are those which are ON by default, but not necessarily considered the "main portions" of the model.

- LayerNorms at the block input and before the LM head, plus per-scale decompose/reconstruct LayerNorms (`wavelet_decomp_norm` / `wavelet_recon_norm`, on in the headline recipe)
- A learned-scalar-gated residual around the spectral sublayer (`learned_residual`), plus the vestigial per-block output gain β inherited from the removed memory path (see [Forward Pass](#forward-pass))
- Per-scale weights ω_s, one trainable scalar per wavelet scale, applied to each scale's mixer output before reconstruction
- Optional feature padding to the next power of 2 (`C` → `Cp = next_pow2(C)`), required only by the optional Walsh-Hadamard transform. With the FWHT off (the default), nothing else needs a power-of-two width, so padding never engages. Note that this is not a separate switch: it activates only when the FWHT or its learned-butterfly variant is selected, and C isn't already a power of two. Otherwise, `Cp = C` is set with zero padding.
- Causal zero-padded look-back shifts in the lifting decompose (the dilated/crawled `odd` branch), preserving autoregressive causality at every level

- **Wavelet crawl**: softmax-weighted mixture of K candidate look-back lags per level around the base `2^l` (implemented via exact causal depthwise `F.conv1d`), letting the model discover off-dyadic receptive fields. The headline recipe runs **K=33**; the [crawl probe](TO-DO.md#crawl-dilation-probe-prime-power-wavelets-measured) shows fine levels concentrating on precise small lags while coarse levels flatten into broad smoothing.

- **Cross-scale gating (routing mode)**: a learned identity-initialized (S, S) routing matrix that mixes per-scale inputs before each gate, enabling conditional cross-scale interactions.

- **Per-scale mixer widths**: asymmetric per-scale mixer capacity (coarse scales full width, fine scales reduced). The headline runs `[1×4, 0.5×4]` over 8 scales; on the earlier 6-scale config, `[1, 1, 1, 0.5, 0.5, 0.5]` measured a small BPB improvement + ~23% per-epoch speedup.

- **Low-Rank Factorization**: a rank-r `U·V^T` perturbation added to the spectral mixer; rank=4 (the headline setting) yields a measurable BPB improvement at trivial parameter cost.

- **Shared lifting weights**: one lifting wavelet module shared across all blocks. Essentially free on BPB; cuts training VRAM by ~5–10% at L=2 (more at L=10).

- **Per-Layer Embedding**: a learned per-channel residual of the token embedding added at each block, letting deeper blocks reach back to the input representation.

</details>

### Optional Features

Optional features are those which are OFF by default:

- **Expanded MLP**: Hidden layer width multiplier for the MLP layers. In the current headline version as of 6/29/2026, it does not have any effect on BPB.

- **Fast Walsh-Hadamard Transform (FHT)**: (`mixer_transform=identity`): a fixed orthogonal O(C log C) cross-channel rotation. An early channel-mixing component; the per-scale SwiGLU mixer now carries channel mixing, so the FWHT is no longer baseline. Cost is independent of sequence length. Off by default.

- **Product Key Memory / Fast-Weight Product Key Memory**: sparse key-value memory modules (formerly complementing the block MLP; off in the headline), with optional inference-time fast-weight updates.

- **Exponential Parametrization**: reparameterizes mixer weights through `exp()`, stabilizing training under high learning rates that would otherwise NaN.

- **Looped blocks (Universal Transformer-style)**: one shared block applied K times in place of L stacked blocks. Reduces BPB at fixed parameter count; compute is usually better spent on more epochs of the stacked model.

<details>
<summary><b>Additional optional features</b> (all configurable in <code>config.json</code>)</summary>

Additional optional features, OFF by default, are also considered relatively minor in scope or importance:

- Data-dependent EMA decompose-bypass (`decompose_bypass_ema`): σ-gated adaptive IIR replacement for the cumulative running mean. Promising at 1 epoch (-0.30 nats val loss), regressed at 5 epochs (BPB 1.0226 vs 1.0201 baseline). Rejected for release.
- Stable-parametrization master flag (`stable_parametrization`)
- Spectral-norm constraint on mixer weights (`stab_spectral_norm`)
- MLP final-layer variance scaling (`stab_ff_scaling`)
- √C embedding output scaling (`stab_embed_scaling`)
- Projection-out residual-stream scaling (`stab_proj_out_scaling`)
- Mixer init-epsilon scaling (`stab_mixer_eps_scaling`)
- Per-level lifting init damping (`stab_lifting_level_scaling`)
- Multi-basis (K parallel) lifting wavelets (`multi_basis_lifting`, `multi_basis_inits`)
- Untied reconstruction weights (`untied_reconstruction`)
- Linear-only lifting networks - no GELU (`lifting_linear_only`)
- Stacked spectral mixer depth (`mixer_depth`, `mixer_depth_stabilizers`, `mixer_depth_residuals`)
- LoopLM mode - full-stack iterated inference (`loop_iterations`)
- Output-projection re-enable (`skip_proj_out: false`) — restores the per-layer `proj_out` removed from the default architecture 2026-07-05; useful only at tiny widths (≲ C≈200), where the projection still pays
- Gradient checkpointing (`gradient_checkpointing`)
- Stochastic depth (`stochastic_depth_rate`)
- Per-component dropouts (`dropout_embedding`, `dropout_projection`, `dropout_mixer`, `dropout_mlp`, `dropout_lm_head`)
- Lifting-network hidden-dim multiplier (`lifting_hidden_mult`)
- Lifting initialization choice - Haar / zero / random (`lifting_init`)
- Lifting dropout (`lifting_dropout`)
- Spectral mixer gate toggle and activation (`use_mixer_gate`, `mixer_gate_activation`)
- Non-learned fixed-Haar fallback for the wavelet (`wavelet_mode="haar"`)
- Multinodal feature bagging mode and its sub-flags (`multinodal_enabled`, `multinodal_num_cells`, `multinodal_cell_dim`, `multinodal_seeds`, `multinodal_combination`, `multinodal_cross_cell_gating`, `multinodal_features_per_cell`, `multinodal_bagged_eps`)

</details>


## Results

### WaveletLM v2 Controlled Scaling & Gated DeltaNet Ablation (WikiText-103)

Controlled local RTX 2060 (6 GB VRAM) head-to-head using the standalone [`waveletlm/`](waveletlm/) engine (`T=256`, `seed=1337`, Adagrad, zero NaNs):

| Model Variant | Train Tokens | Params | Val Loss (↓) | Test BPB (↓) | Token PPL (↓) | Word PPL (↓) | `O(1)` CUDA-Graph Decode | Log |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v2 Micro** (Pure Spectral) | 4M | 24.77M | 5.3020 | 1.6968 | 200.48 | 497.17 | 60.2 tok/s | [`results_v2.json`](logs/v2_micro_wikitext-103_2026-12-29_14-38-43/results_v2.json) |
| **v2 Micro + DeltaNet `[2,6]`** | 4M | 24.91M | 5.2812 | 1.6948 | 199.20 | 493.45 | 62.8 tok/s | [`results_v2.json`](logs/v2_micro_wikitext-103_2026-12-29_15-46-58/results_v2.json) |
| **v2 Mini + DeltaNet `[2,6]`** | 4M (WT-103) | 73.41M | 5.1569 | 1.6500 | 173.21 | 418.92 | 54.0 tok/s (2060) | [`results_v2.json`](logs/v2_mini_wikitext-103_2026-12-29_17-23-31/results_v2.json) |
| **v2 Micro + DeltaNet `[2,6]`** | **20M** (WT-103) | 24.91M | **4.5588** | **1.4544** | **94.00** | **204.73** | **64.4 tok/s** (2060) | [`results_v2.json`](logs/v2_micro_wikitext-103_2026-12-29_21-28-08/results_v2.json) |
| **v2 Mini + DeltaNet `[2,6]`** *(Zero-Shot)* | **200M** *(Curriculum\*)* | 73.41M | 5.2257 *(ZS)* | **1.6155** *(ZS)* | **155.53** *(ZS)* | — *(ZS)* | **91.7 tok/s** (A40) | [`results_v2.json`](logs/v2_mini_curriculum_2027-01-01_08-51-37/results_v2.json) |

*\*Zero-Shot Clean Curriculum (`200M` tokens, 1 epoch, `bf16` on 1× A40, `635 min`): trained on `50M TinyStories + 50M Simple Wikipedia + 100M FineWeb-Edu` (`0%` WikiText-103 training exposure) and evaluated completely zero-shot on canonical WikiText-103 test (`NLL = 5.0468`, `BPB = 1.6155`, `PPL(tok) = 155.53`, `91.7 tok/s` O(1) CUDA-Graph streaming, zero NaNs)—outperforming the in-domain `4M`-token WT-103 Mini (`1.6500` BPB) despite zero WT-103 training data.*

Adding Gated DeltaNet branches at layers `[2,6]` (`+0.55%` params) solved synthetic MQAR associative recall (`2.9% → 100.0%`), improved every real-text WikiText-103 metric (`-3.72` Word PPL on Micro), scaled cleanly to Mini `73.41M` (`-74.53` Word PPL / `-15.1%` at `4M` tokens), and dropped `24.91M` Micro Word PPL by **`-58.5%` (`493.45 → 204.73`, `BPB = 1.4544`, `64.4 tok/s`)** at `20M` tokens (~16.7% of one WT-103 epoch) with zero NaNs.

### 2025–2026 Efficiency Ablation Suite (Track 2 — From-Scratch Micro, 20M Curriculum Tokens)

Controlled head-to-head on 1× A40 (`bf16`, `T=256`, `20M` tokens of the `25% TinyStories + 25% SimpleWiki + 50% FineWeb-Edu` curriculum, evaluated **zero-shot** on canonical WikiText-103 test via [`scripts/bench_efficiency_ablations.py`](scripts/bench_efficiency_ablations.py), full log in [`logs/efficiency_ablations_track2.json`](logs/efficiency_ablations_track2.json)):

| Ablation Arm | Params | Optimizer | Train Tokens | Best Val (↓) | Zero-Shot WT-103 BPB (↓) | Token PPL (↓) | `O(1)` Decode | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `t2_adagrad_base` (Baseline) | 24.91M | Adagrad | 20.0M | 6.9792 | 2.2396 | 1092.56 | 83.4 tok/s | 66.6m |
| `t2_superbpe_muon` *(54.4K vocab)* | 25.96M | Muon | 16.7M *(−16.5%)* | 7.4578\* | 2.2313 | 1744.10\* | 97.0 tok/s | **59.5m** |
| `t2_muon` (Muon+AdamW) | 24.91M | Muon | 20.0M | 6.9010 | 2.2083 | 990.70 | **130.9 tok/s** | 71.7m |
| `t2_looped_muon` *(L3–7 ×2)* | 24.91M | Muon | 20.0M | 6.9204 | 2.2062 | 984.47 | 96.2 tok/s | 100.1m |
| `t2_engram_muon` *(Engram L1,2)* | 29.27M | Muon | 20.0M | **6.8543** | 2.1935 | 946.15 | 83.7 tok/s | 73.4m |
| **`t2_engram_salience_muon` *(Engram L1,2 + Salience Bypass)*** | 29.29M | Muon | 20.0M | 6.8779 | **2.1929** | **944.36** | **131.3 tok/s** | **56.5m** |

- **Key Takeaways:** Swapping Adagrad for **Muon+AdamW** cut zero-shot PPL by **−9.3%** (`1092.6 → 990.7`, `−0.0313` BPB) with zero extra parameters. Adding DeepSeek-style **`Engram`** $O(1)$ conditional memory at layers `[1,2]` stacked on top (`2.1935` BPB / `946.15` PPL, **−13.4% PPL vs. Adagrad**). Adding **Zero-Init Salience-Weighted Multi-Scale `decompose_bypass`** (`--salience-bypass`, `+20K` / `+0.07%` params, still 100% attention-free $O(T)$ train / $O(1)$ stream) edged ahead to **`2.1929` BPB / `944.36` PPL** at **`131.3 tok/s`** (`56.5m` wall time, zero NaNs)—a modest gain at short `T=256` where lifting + DeltaNet already cover most of the window, confirming zero overhead ahead of long-context (`T=1024+`) extension tests where uniform $1/t$ running averages dilute early entities.
- **\*SuperBPE & Patching Probes:** `t2_superbpe_muon` merged `4,096` cross-whitespace superwords (`50,257 → 54,353`), cutting training steps by `16.5%` (`59.5m` fastest wall-clock) and still beating Adagrad on tokenizer-immune BPB (`2.2313` vs. `2.2396`; per-token PPL is not directly comparable across vocab sizes because each SuperBPE token carries more bytes). Note that its merges were fitted on the first 2M tokens of the TinyStories stage only; fitting across the balanced curriculum is expected to improve it further. Standalone **`t2_calm_hnet_probe`** confirmed `94.72%` exact 4-token reconstruction in `300` steps (`val NLL = 0.2358`, `4×` step reduction) and `3.28` tokens/chunk (`69.5%` sequence compression) via entropy-triggered H-Net chunking.

### In-Place Warm-Start Upgrades (Track 1 — `73.41M` Mini, `600`-Step Muon Warm-Start)

Head-to-head zero-retrain warm-start comparison resuming from the `200M`-token Mini checkpoint (`1.6155` zero-shot WT-103 BPB) for `600` Muon steps (`~9.8M` tokens of the sequential `20M` curriculum, `bf16` on 1× A40; full summary in `logs/efficiency_ablations_track1.json`):

| Warm-Start Arm | Params | Zero-Init / Expanded Keys | Zero-Shot WT-103 BPB (↓) | Token PPL (↓) | `O(1)` Decode | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`t1_looped_depth`** *(L3–7 ×2)* | 73.41M | `1` (`loop_gate`) | **1.6578** | **177.50** | 96.4 tok/s | 49.2m |
| `t1_engram_gate` *(Engram L1,2)* | 78.20M | `13` (`engram_*`) | 1.6700 | 184.37 | 103.3 tok/s | 44.0m |
| `t1_superbpe_expand` *(54.4K vocab)* | 75.51M | `4,096` Mean-Init superwords | 1.6777 | 273.76\* | **116.2 tok/s** | **37.4m** |
| `t1_rosie_tpt` *(33% Rosie dreams)* | 73.41M | `0` (`4,472` TPT traces) | 1.6814 | 191.04 | 61.0 tok/s | 42.6m |
| **`mini_engram_fw35m`** *(Engram L1,2, 35M FineWeb-Edu)* | 78.20M | `13` (`engram_*`, `lr=0.002`) | **1.6312** | **163.31** | 76.2 tok/s | ~44m |

- **Key Takeaways:** All 4 Track 1 warm-start adapters loaded with `0` unexpected keys and zero NaNs. **`t1_looped_depth`** led on BPB (`1.6578`), while **`t1_superbpe_expand`** achieved the fastest step time (`37.4m`) and **`116.2 tok/s`** (~`139` GPT-2-equivalent tok/s) with validation loss still dropping steeply (`5.959 → 5.871 → 5.836`) at Step 600. The 600-step curriculum arms sat above `1.6155` because the sequential `20M` prefix only traversed TinyStories + SimpleWiki without reaching FineWeb-Edu; following up directly on `35M` tokens of pure `fineweb-edu` (`lr=0.002`) with `Engram L1,2` (**`mini_engram_fw35m`**) immediately dropped zero-shot WT-103 to **`1.6312` BPB / `163.31` PPL** (`-21.06` PPL vs. `t1_engram_gate`).

---

### Full-Budget Historical Benchmarks (v1 Spectral Core)

It is important to note that WaveletLM has **not** yet been fully optimized. Areas pending further improvement include:

- dropout parameters, which were tuned once for C=1024 and 5 epochs, then reused everywhere unswept due to limited compute. Per-size regularization sweeps are deferred to the data-rich regime per the [Release Pipeline](TO-DO.md#release-pipeline). It is holding well beyond its design point: with the 40-epoch WaveletLM Mini (C=512) version, the train/val gap is 0.38 with val flat but never rising;
- weight decay has not been swept;
- every headline result is a **single seed**;
- all models train and evaluate at a **256-token context**, the shortest amongst any competing model in every comparison table below;
- parameter compression (PTQ) is reserved for post-release;
- the remaining WikiText-103 headroom is bounded and measured: the fitted data law at C=512 (`L(E) ≈ 0.962 + 0.276·E^(−0.76)`, as derived in the [Release Pipeline](TO-DO.md#release-pipeline)) puts the dataset's ceiling near 0.96 BPB. The larger lever from here is fresh data, not more passes or tighter regularization. As such, our next scheduled runs will train on PG-19 and The Pile.

*(Note: historical v1 training logs and `runs.md` referenced below are archived in git history prior to the v2 cleanup.)*

My current run budget is limited. Other researchers are encouraged to train the model with these and other improvements to more accurately gauge its potential performance.

See [Areas for Improvement](#areas-for-improvement) below for more info on optimization, and [`TO-DO.md`](TO-DO.md#other-post-release-plans) for ways to push WaveletLM further post-release.

### PG-19 Test Set Perplexity Comparison

| Model | Type | Params | Context | Epochs | PPL (word-level) |
|-------|------|--------|---------|--------|-----|
| Perceiver AR | Cross-attn + latents | 974M | 4,096 | ~210 | 28.9[^7]§ |
| Block-Recurrent Transformer | Transformer + recurrence | ~200M | 4,096 + recurrent | — | 29.0[^8]§ |
| Compressive Transformer | Transformer + compressive memory | 257M | 2,048 effective | ~50 | 33.6[^9] |
| Hyena ‡ | Long convolution and recurrence | 153M | 16,384 | 8 | ≈34§ *(est.; reported 14.6 per-BPE-token[^10])* |
| Transformer-XL | Transformer + recurrence | 257M | 1,024 effective | ~50 | 36.3[^9] |
| **WaveletLM (previous generation; 1 epoch)** | **Wavelet mixer** | **808M** | **256** | **1** | **79.1†§** |
| **WaveletLM Small (no-MLP, 1 epoch)** | **Wavelet mixer** | **231M** | **256** | **1** | **80.3††§** |

All models in this table were trained and evaluated on PG-19, under the dataset's canonical metric — **word-level perplexity** (Rae et al.: total cross-entropy under any tokenization, normalized by the subset's word count) — which is tokenizer-independent by design. WaveletLM was trained for one epoch only at the smallest context length of any entry.

Context and epoch derivations from source papers:

- **Compressive Transformer / Transformer-XL** (Rae et al. 2019): `~100B tokens / 2B PG-19 tokens ≈ 50 epochs`. Effective context: `512 (window) + 512 (memory) + 512 × 2 (compressed, C=2) = 2,048` (CT); `512 (window) + 512 (cache) = 1,024` (TX-L).
- **Block-Recurrent Transformer**: Context: `4,096-token segments + 512-vector recurrent state`, trained for 500k steps. Epoch count cannot be derived because the batch size was not reported.
- **Perceiver AR**: `~200k steps per batch × 2048 batches ≈ 420B tokens`; `420B / 2B PG-19 tokens ≈ 210 epochs` at `4,096-token context`.

§ **Word-level normalization (2026-07-20; calculation ours where marked, method per the dataset's definition).** Rae et al. define PG-19's metric verbatim: *"one calculates the total cross-entropy loss … using a chosen tokenization scheme, and then one normalizes this value by the number of words"* — test n_words = **6,966,499** ([paper](https://arxiv.org/abs/1911.05507), §4.2). Our benchmarks compute loss per 32K-SentencePiece token (test = **9,197,032** SP tokens), so the comparable figure is `PPL_word = exp(avg NLL per SP token × 9,197,032/6,966,499)` (ratio 1.3202). Earlier revisions listed our per-SP-token perplexities (27.40, 27.72) against word-level rows — flattering our placement; corrected here. **All BPB values are unaffected.** Unit status of other rows: CT/TXL are word-level by the source definition; Perceiver AR and Block-Recurrent report against Rae's baselines and are presumed word-level *(verification pending)*; **Hyena's unit is not stated retrievably in the source** — its 14.6 is on GPT-2 BPE tokens, and *if* per-token, converts to ≈34 word-level (shown as the table estimate; if the source's number is already word-level, its row would rank first at 14.6).

† Per-SP-token sliding PPL 27.40 → **79.1 word-level-equivalent§**. Increased regularization and training time are tracked in [`TO-DO.md`](TO-DO.md).

†† The pre-projection-removal release architecture (C=1024, L=10, no-MLP, tied head): **per-SP-token sliding PPL 27.72 → 80.3 word-level-equivalent§ / 1.0892 sliding BPB at 230.89M** yields a +0.32 per-SP-token PPL increase over the 808M version at **3.5× fewer params**, same 32K SentencePiece, and a *better* best val loss (3.5023 vs 3.5238; ranking follows the sliding metrics). A **fully spectral redo (P2, ~220M)** is queued — the projection removal that improved WT-103 by −0.0079 BPB is expected to carry — and more epochs/regularization remain as post-release headroom.

‡ Hyena was trained with `block_size=16384` (64× WaveletLM's) and 8 epochs (8× WaveletLM's), with 153M params vs. WaveletLM's 231M Small / 808M legacy generation. Scaling context length and fresh-token budgets are tracked in [`TO-DO.md`](TO-DO.md).

Comparison numbers for both datasets are sourced from their respective papers. See References below.

### WikiText-103 Test Set Perplexity Comparison

| Model | Type | Trained on | Params | Context | Epochs | PPL (word-level) | BPB♭ |
|-------|------|-----------|--------|---------|--------|-----|-----|
| GPT-2 XL | Transformer | WebText (40GB) | 1.5B | 1024 | 0 (zero-shot on larger corpus) | 17.5[^5] | 0.7822 |
| Transformer-XL Large* | Transformer + recurrence* | WikiText-103 (0.5GB)* | 257M* | 1024 effective* | ~1,900 | 18.3[^4]* | 0.7944* |
| GPT-2 Large | Transformer | WebText (40GB) | 774M | 1024 | 0 (zero-shot on larger corpus) | 19.3[^5] | 0.8090 |
| S4* | SSM* | WikiText-103 (0.5GB)* | 249M* | 1024* | n/s | 20.95[^6]* | 0.8314* |
| *WaveletLM Large (derived)◊* | *Wavelet mixer* | *WikiText-103 (0.5GB)* | *3.2B* | *256* | *200* | *21.5 (est.)◊* | *0.8385 (est.)◊* |
| GPT-2 Medium | Transformer | WebText (40GB) | 355M | 1024 | 0 (zero-shot on larger corpus) | 22.1[^5] | 0.8460 |
| Transformer-XL Standard* | Transformer + recurrence* | WikiText-103 (0.5GB)* | 151M* | 1024 effective* | ~17 | 24.0[^4]* | 0.8685* |
| *WaveletLM Medium @ 100 ep (derived)◊* | *Wavelet mixer* | *WikiText-103 (0.5GB)* | *853M* | *256* | *100* | *24.0 (est.)◊* | *0.8685 (est.)◊* |
| GPT-2 | Transformer | WebText (40GB) | 124M | 1024 | 0 (zero-shot on larger corpus) | 29.4[^5] | 0.9240 |
| **WaveletLM Medium** | **Wavelet mixer** | **WikiText-103 (0.5GB)†** | **893M** | **256†** | **5** | **33.5†‡** | **0.9597†** |
| **WaveletLM Mini** | **Wavelet mixer** | **WikiText-103 (0.5GB)†††** | **73M** | **256†††** | **40** | **36.1†††‡** | **0.9797†††** |
| **WaveletLM Small** | **Wavelet mixer** | **WikiText-103 (0.5GB)††** | **239M** | **256††** | **5** | **36.2††‡** | **0.9805††** |

\* Both trained and evaluated on WikiText-103 only (direct comparison to WaveletLM). GPT-2 BPE was used by WaveletLM for tokenization.

◊ *Derived rows — no such model has been trained.* Italicized entries are anticipated results at the stated budgets per the fitted scaling laws (see [Scaling-Law Projections at Institutional Budgets](TO-DO.md#scaling-law-projections-at-institutional-budgets)), inheriting that section's full caveat stack: separability assumed, single-seed laws, 256-token context, width and epochs extrapolated well beyond measured ranges. Names follow the established width-tier ladder (Medium = C=2,048; Large = C=4,096).

Epoch derivations from source papers and released training scripts:

- **GPT-2 family** (Radford et al. 2019): the WikiText-103 PPLs are **zero-shot** — the models never trained on WT-103 at all (WebText only), so WT-103 epochs = 0. Their WebText training budget is not stated in the paper.
- **Transformer-XL Standard**: the released `run_wt103_base.sh` trains `200K steps × batch 60 × 150-token targets = 1.8B tokens ≈ ~17 epochs` of WT-103's ~103M (word-level) training tokens.
- **Transformer-XL Large**: the released `wt103_large_tpu.sh` trains `4M steps × global batch 128 × 384-token targets ≈ 197B tokens ≈ ~1,900 epochs` — the SOTA run's TPU-cluster budget, ~380× WaveletLM's data exposure.
- **S4**: follows the Baevski & Auli Transformer-baseline recipe; an explicit step/epoch count is not stated in the paper (n/s). Note the S4 paper reports **249M params / 20.95 PPL** for this result — within ~4% of WaveletLM Small's 239M, the closest parameter pairing in the table.

‡ **Word-level normalization (2026-07-20; calculation ours, method per the field standard).** The word-level rows (Transformer-XL, S4) report perplexity per canonical WikiText-103 token (test = 245,569 tokens incl. one `<eos>` per line — [Merity et al. counts](https://arxiv.org/abs/1809.10853)), and GPT-2's zero-shot numbers follow the same convention via invertible de-tokenizers; the practice of renormalizing BPE-model perplexity by the *original* token count is documented explicitly in the Megatron-LM lineage ([paper](https://arxiv.org/abs/1909.08053), [fairseq formula](https://github.com/facebookresearch/fairseq/blob/main/examples/megatron_11b/README.md)). WaveletLM's benchmarks compute loss per GPT-2-BPE token (287,644 on this test set, measured from our cache), so the comparable figure is `PPL_word = exp(avg NLL per BPE token × 287,644/245,569)`. Earlier revisions of this table listed our per-BPE-token perplexities (Medium 20.04, Mini 21.34, Small 21.39) alongside word-level rows — flattering our placement; this revision corrects it. **BPB values everywhere are unaffected** (byte normalization is tokenizer-immune — why it is this repo's primary metric). Residual asymmetry, noted both ways: word-level baselines predict `<unk>` for out-of-vocabulary words (a concession), while our byte-exact BPE must spell rare words in full; and the word-level task's fixed 267K-vocab softmax differs structurally from BPE modeling. **De-tokenization:** GPT-2-family zero-shot evaluations first apply an invertible de-tokenizer that undoes WikiText's markup (` @-@ `, spaced punctuation, spaced headings); **WaveletLM trains and evaluates on the raw marked-up text**, so both sides are scored on the surface form matching their own training. Adopting the de-tokenized protocol would require retraining on de-tokenized text (an eval-time switch alone is not meaningful, since our models have only ever seen the marked-up form) — a cheap post-release arm that would likely *improve* our numbers.

♭ **BPB column (bits per byte — the tokenizer-immune comparison; added 2026-07-22).** Because bytes are invariant to tokenization, BPB is the one metric that compares the word-level baselines and our BPE models on identical ground, with no normalization ratio to get wrong — which is exactly why it is this repo's primary metric. Our three rows report **measured sliding-window BPB directly from their logs**. The word-level rows are converted from their published word-PPL by `BPB = ln(PPL_word) / (ln 2 × bytes-per-word)`, with bytes-per-word = 1,296,370 / 245,569 = **5.2790** (raw test-set bytes / canonical words, measured from our cache); this is algebraically consistent with the ‡ normalization (our own PPLs back-convert to the measured BPBs to rounding). **The same `<unk>` asymmetry applies to the converted cells:** word-level models are not charged for spelling out-of-vocabulary words, so their BPB is a mild *under*estimate of true bits-per-byte — the honest gap to WaveletLM is therefore somewhat smaller than the raw column suggests, though on BPB the strongest baselines (Transformer-XL Large 0.7944, S4 0.8314) still lead Mini (0.9797) by a real margin.

† C=2048 / L=10 / no-MLP, single seed: **sliding-window per-BPE-token PPL 20.04 → 33.5 word-level-equivalent‡** (non-overlapping 21.54) at a **256-token context** — 4× shorter than the 1024-context baselines — under only 5 epochs with light regularization. Earlier 3-seed L=2 headline: 23.8 per-token (mean 23.82).

†† The Small release tier — C=1024 / L=10, **fully spectral** (no MLP, no per-layer projections; `skip_proj_out`), single seed: **sliding-window per-BPE-token PPL 21.39 → 36.2 word-level-equivalent‡** (non-overlapping 22.99) / **0.9805 sliding BPB** at **239.09M** and the table's shortest context (256 tokens), 5 epochs. Beats both its projection-equipped predecessor (21.93 / 0.9884 at 249.59M) and the earlier 669M MLP version (0.9894) — the architecture has now improved twice by *removing* components.

††† The Mini deployment tier — C=512 / L=10, fully spectral, single seed, trained scaling-law-guided (the D-ladder's 40-epoch rung, [Release Pipeline](TO-DO.md#release-pipeline)): **sliding-window per-BPE-token PPL 21.34 → 36.1 word-level-equivalent‡** (non-overlapping 22.97) / **0.9797 sliding BPB** at **72.89M** in ~54h on one RTX 5090. The as-run margin over Small (0.9797 vs 0.9805) is **below the ~0.0010 noise floor — honestly a statistical tie at 3.3× fewer params** — achieved *while carrying* the measured ~+0.007 BPB MBS-48 batch handicap vs the table's MBS-8 entries; handicap-corrected ≈ 0.973 / ~20.9 per-token PPL *(estimate)*. Val never rose across 40 epochs (flatlined over the last ~4); the D-ladder's fitted data law predicted this result to Δ0.0007. Supersedes the 20-epoch rung (22.08 / 0.9906). Generation VRAM **1,252 MiB**.

*(Historical v1 run logs, `runs.md`, and point-in-time v1 code snapshots are preserved in git history prior to the v2 cleanup.)*

### Areas for Improvement

With the dense MLPs, PKM/FwPKM, and `proj_out` already removed in the fully spectral core (`73M` Mini / `239M` Small), the main remaining levers are:

**Fresh multi-billion-token pretraining (Planned Scaling Tiers):** The WikiText-103 epoch axis is largely mined out (`~0.96` BPB ceiling at `C=512`), while our `73.41M` v2 Mini curriculum run (`1.6155` zero-shot WT-103 BPB) has only seen `200M` tokens (~13% of Chinchilla optimal) with Adagrad and without `Engram`. Pending compute budget, the planned v2 scaling ladder (adding `torch.compile` for ~1.8×–2.2× training speedup, plus a **2-stage context recipe**: bulk pretraining at `block_size = 256/512` for 85–90% of tokens followed by a **long-context extension stage at `block_size = 1024/2048`** for the final 10–15% of tokens—optionally with a 3rd Gated DeltaNet layer `[2, 5, 8]` so DeltaNet's decay gates learn 1k–2k+ token entity/topic retention) targets: **Tier A / A+** (`78M` Mini + DeltaNet + Muon + Engram on `1B–2B` clean tokens, ~1–2 days on 1× RTX 5090), **Tier B** (`250M` Small `C=1024` + DeltaNet + Muon + Engram on `3B–5B` tokens), and **Tier C** (`~900M` Medium `C=2048` + SuperBPE on `10B–20B` tokens).

**Attention-free in-context retrieval**: Upgrading the associative-memory bypass from un-decayed Katharopoulos accumulation to a **chunkwise-parallel Gated DeltaNet** (L2-normalized `q, k`, RMSNorm'd `v`, erase-before-write delta rule) and/or post-hoc **SALT** lookup addresses the measured [in-context recall gap](TO-DO.md#in-context-recall-the-honest-gap-and-an-attention-free-program) while preserving $O(T)$ training and $O(1)$ streaming decode.

**WaveletLM v2 clean core & optimizer scaling**: Splitting a lean ~400-line v2 core (dropping dead `ln2`/ablation baggage, `fp32`-guarding `LiftingWaveletReconstruct` against the $\sqrt{2}^L$ `fp16` cliff, and sweeping Muon+AdamW with properly scaled per-group LRs) unlocks wider `C`, deeper `levels`, and cleaner Blackwell FP8/bf16 scaling.


## Future Plans

The full roadmap, completed ablation summaries, scaling-law projections, interpretability findings, and release pipeline have been splintered into [`TO-DO.md`](TO-DO.md) to keep this README focused.

Key entry points in [`TO-DO.md`](TO-DO.md):
- [Evaluation-Units Errata (2026-07-20): Converting Historical Perplexities](TO-DO.md#evaluation-units-errata-2026-07-20-converting-historical-perplexities)
- [Scaling-Law Projections at Institutional Budgets](TO-DO.md#scaling-law-projections-at-institutional-budgets)
- [Block-Size Extension & Length Generalization](TO-DO.md#block-size-extension--length-generalization)
- [Localizing the Recall Break & In-Context Recall Program](TO-DO.md#localizing-the-recall-break-the-write-exists-the-read-is-missing)
- [Interpretability: the Privileged-Basis Program](TO-DO.md#interpretability-the-privileged-basis-program)
- [Release Pipeline](TO-DO.md#release-pipeline)
- [Other Post-Release Plans](TO-DO.md#other-post-release-plans) · [`FUTURE_PLANS.md`](FUTURE_PLANS.md) (v2 architectural blueprint)


## License

Apache License 2.0


## References

[^1]: Kiruluta. "Wavelet Logic Machines: Learning and Reasoning in the Spectral Domain Without Neural Networks." [arXiv:2507.19514](https://arxiv.org/abs/2507.19514), 2025. (classification-focused with frozen pretrained embeddings.)
[^3]: Kiruluta, Raju, and Burity. "Breaking Quadratic Barriers: A Non-Attention LLM for Ultra-Long Context Horizons." [arXiv:2506.01963](https://arxiv.org/abs/2506.01963), 2025. (Non-attention LLM on WikiText-103 / Enwik8 using SSM + multi-resolution convolution + RNN supervisor + retrieval — different primitives, same task as WaveletLM.)

[^4]: Dai et al. "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context." arXiv:1901.02860, 2019.
[^5]: Radford et al. "Language Models are Unsupervised Multitask Learners." OpenAI, 2019.
[^6]: Gu et al. "Efficiently Modeling Long Sequences with Structured State Spaces." arXiv:2111.00396, 2021.
[^7]: Hawthorne et al. "General-purpose, long-context autoregressive modeling with Perceiver AR." arXiv:2202.07765, 2022.
[^8]: Hutchins et al. "Block-Recurrent Transformers." arXiv:2203.07852, 2022.
[^9]: Rae et al. "Compressive Transformers for Long-Range Sequence Modelling." arXiv:1911.05507, 2019. (PG-19 dataset introduction; reports both Compressive Transformer and Transformer-XL on PG-19.)

[^10]: Poli et al. "Hyena Hierarchy: Towards Larger Convolutional Language Models." arXiv:2302.10866, 2023. PG-19 result on page 20: Hyena 153M reaches 14.6 test PPL with 16k context length, 8 epochs, GPT-2 BPE tokenization.
