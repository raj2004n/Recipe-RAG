# Recipe-RAG
## Let him cook.
-- will insert picture here --
## What it is

I like cooking, but after a full day of work, I don't like thinking. So I made this retrieval-augmented-generation (RAG) system to do this for me! I give it a prompt, it retrieves the relevant recipes, and a small local LLM writes a recipe. The ``How it Works`` section covers the project in detail and explains why each decision was made.


## Quickstart

You need Python 3.12 and a CUDA GPU to serve. Ollama is only needed for the eval and drafting
passes, and Docker only for the image path at the end.

```bash
git clone <repo-url>
cd recipe-rag
python -m venv .venv && source .venv/bin/activate
```

The torch wheels are cu124 builds that PyPI does not carry, and `faiss-gpu`'s metadata asks for a
newer CUDA runtime than those wheels provide even though the pair runs fine together. The
Dockerfile and CI both resolve faiss separately with `--no-deps`, and a local venv needs the same:

```bash
export PIP_INDEX_URL=https://download.pytorch.org/whl/cu124
export PIP_EXTRA_INDEX_URL=https://pypi.org/simple
grep -v '^faiss-gpu' requirements/base.txt > /tmp/base.no-faiss.txt
grep -v '^-r base.txt' requirements/serve.txt > /tmp/serve.extras.txt
grep -vE '^(-r serve\.txt|-r base\.txt)' requirements/dev.txt > /tmp/dev.extras.txt
python -m pip install -r /tmp/base.no-faiss.txt -r /tmp/serve.extras.txt -r /tmp/dev.extras.txt
python -m pip install --no-deps faiss-gpu==1.14.3
```

`requirements/dev.txt` is the set for local work. The served image installs only
`requirements/serve.txt`, which layers on `base.txt`.

### Build a snapshot

```bash
dvc repro
```

That crawls the site, preprocesses the crawl, runs the four build stages, and seals the result.
It is the whole pipeline in one command, and DVC skips any stage whose declared outputs are
unchanged. To watch the stages individually, or to iterate on one of them:

```bash
python -m scripts.build_rag --run set_strategy   # register the dataset, fix the strategy
python -m scripts.build_rag --run chunk          # chunk sets for the chosen strategy
python -m scripts.build_rag --run transform      # encode the dense sets, tokenise the sparse ones
python -m scripts.build_rag --run index          # build the FAISS and BM25 indices
python -m scripts.build_rag --run finalise_build # seal the staging tree into a versioned folder
```

`python -m scripts.build_rag --run build` wraps the same stages in a single MLflow run, and
`--run test_build` runs all five without MLflow.

### Serve it

```bash
export RECIPE_RAG_API_KEYS='{"dev-admin-key":"admin","dev-public-key":"public"}'
uvicorn src.serve.app:create_app --factory
```

```bash
curl -H 'X-API-Key: dev-public-key' -H 'content-type: application/json' \
  -d '{"query":"quick chicken dinner"}' http://localhost:8000/query
```

Open `http://localhost:8000/` for the browser interface. The page carries no key of its own and
forwards through keyless routes, so anything that can reach the port can spend GPU time; the
deployed container therefore publishes on loopback only.

### Tests and evaluation

```bash
pytest -q
python -m scripts.evaluate_retrieval --snapshot latest_build --arms \
  --queries data/eval/retrieval_queries_20261023.jsonl --out retrieval.json
python -m scripts.evaluate_generation --snapshot latest_build
python -m scripts.evaluate_end_to_end --snapshot latest_build --retrieval retrieval.json
```

The eval scripts log to the same local store; `--no-mlflow` prints results instead and
`--limit N` caps the rows for a smoke run. `evaluate_retrieval --arms --queries` scores the hybrid
arms on the tag-built retrieval set, and `--out` writes each row's full ranking per arm plus the
served top two. The end-to-end run requires that file, uses the served top two as the generator's
context, scores the dense and sparse arms over their full lists, and scores the served top two by
tag vector. It refuses an artifact whose snapshot or k does not match, so both stages score the
same retrieval. The generation eval is the separate golden-context check: it builds each row's
context from its ground-truth recipe ids through the real prompt path, so it never exercises
retrieval. The end-to-end run is the one the promotion gate reads.

### Ship it

The image carries the app, one sealed snapshot, the dataset that snapshot pins, the LoRA
adapter, and the model weights pre-baked as an HF cache, so it boots with no network and no HF
token. Weight staging has to happen before a local build, and needs the weights in the local HF
cache:

```bash
bash scripts/stage_weights.sh
docker build --build-arg SNAPSHOT=<folder> -t recipe-rag:<sha> .
```

On this machine the same thing is one command, which pulls the image the registry's `serve`
target names and replaces the running container:

```bash
export RECIPE_RAG_API_KEYS='...'
python -m scripts.ship_baseline
```

`--image-repo recipe-rag` uses a local image instead of pulling, `--no-pull` skips the pull, and
`--port` moves the host port off 8000.


## How it Works

```
recipetineats.com
    │  crawl, then clean into one validated corpus
    ▼
the corpus  (1,494 recipes)
    │  build: chunk → transform → index → seal
    ▼
a sealed snapshot  (immutable, versioned, pinned to the corpus)
    │  loaded once, at boot
    ▼
retrieve → fuse → rerank → prompt → answer
```

### Retrieval
...

#### Dense
A dense retriever maps queries and documents into a continuous vector space, making them great for capturing semantic relationships, synonyms, and contextual nuances. At query time, the request is encoded with the same encoder and the documents whose vectors are closest by cosine similarity are returned as best semantic match. Because the queries and encoded separately, FAISS is used in this projet to index the document vectors (once) and answer each query with fast nearest-neighbour search.

Where the query vector lands in the embedding space, and therefore determine which documents (recipes) are closest, depends on the data and objective the encoder was trained on. Broadly, an encoder trained on sentence-pair similarity will organize the space around equivalance of meaning, while one trained on query-answer pairs organize it around which passage answers a request.

I initialially used the `sentence-transformers/all-MiniLM-L6-v2`. It was fine tuned with a symmetric constrastive objective on paired sentences and paragraphs, treating other pairs in each batch as negatives. I found this approach was weak for recipe retrieval. For example the query: `"give me a nice recipe for a hot day"` returns `Cheese and Bacon Dip` and `Baked Vegetable Frittata` as the top two. `hot` is semantically similar to warm, but I wanted the query to land near food eaten on hot days. A second constaint was the 256 token window, which forced the documents into smaller chunks to fit. What the those chunks are, is dicussed later.

After realising I needed the retriever to focus on answering the request instead of finding similar documents, I moved to `BAII/bge-m3`. Its dense head is trained with query-passage objective and hard negatives, so it learns to separate a descrpition that answers a request from one that only shares its subject. For the same query it retrieves `Maple Sweet Potato Salad - With Whipped Tahini And Crispy Chickpeas` and `Marinated Vegetarian Pasta Salad` as the top two recipes. Its token window is 8,192, which measured to leave plenty of headroom for the chosen chunks.

#### Sparse

#### Chunks

#### Reranker

### Augmentation

By the time the reranker is done the pipeline is holding whole recipes, and the next job is to put
them in front of the model without losing the thing the user actually asked.

Each recipe becomes a labelled block: a line saying `RECIPE 1`, or 2 and so on, then the title,
the servings when it has them, the ingredients, and the instructions. The label matters because a
request can say "the first recipe", and it is also how an answer can point back to where it came
from. The ingredient and instruction sections go through the same formatters the sparse index is
built from, so the model reads the text BM25 saw rather than a second rendering of it.

The blocks go into the user turn in rank order and the request goes last, unchanged. That order
is deliberate: the recipes are what the request refers back to, so they come first, and I do not
rewrite the request on its way in, because then the model would be answering a question the user
did not ask.

The turn is capped at `max_context_tokens`, 4000 in `prompts_config.yaml`. The builder walks the
ranked recipes and keeps a prefix that fits, and the first block that would take the turn past the
cap ends the list instead of being trimmed. A recipe is either in the turn whole or not in it. The
practical effect is that on a query whose top recipes are long, the fourth or fifth recipe never
reaches the model, so a good recall@5 does not mean the model saw five recipes.

The system line is short: "You are a recipe developer who writes for home cooks." It comes from
the `student` persona in the prompts config, and the user turn is assembled by the same function
the training rows used. That is the point of the shape: the adapter was fitted on this exact
prompt, so there is no per-request instruction wrapper around the recipes. A snapshot seals a copy
of `prompts_config.yaml` and the service reads that copy, so editing the live config does not
silently change the prompt under a served adapter.

### Generation

The model is `Qwen/Qwen3.5-0.8B`, small enough to share the card with the retrieval models, with a
LoRA adapter trained on top of it. The adapter is the point: the base model is a general
instruction follower, and the adapter was distilled from the larger teacher that drafted the
reference answers, on the same prompt shape the service builds. A snapshot names the adapter
directory, so an answer can be traced back to the weights that produced it.

The generator is constructed lazily. Building a pipeline, which happens at boot and in every
evaluation, only wires the objects together; the first query pays for loading the base model in
bf16 and attaching the adapter. That load is guarded, so a configured adapter path that is not a
directory fails there instead of quietly serving the base model.

The system and user pair is rendered through the tokenizer's own chat template with a generation
prompt appended, so the model sees the format it was trained in. Decoding is greedy, with no
sampling knobs to tune, because a recipe answer has a right shape and I would rather get the same
one twice than a slightly different one each time. The input is capped at 5000 tokens as a
backstop, above the prompt builder's 4000-token recipe budget, and the output is capped at 2000
new tokens; the sweep in the generation eval found the longest answer at 773, so that ceiling is
not binding. Only the newly generated ids are decoded, with special tokens dropped, so the reply
is the answer and not the prompt echoed back.

## Design Decisions

### The corpus

The source is recipetineats.com. I picked it because its recipe pages are structurally consistent,
one recipe card per page with the ingredients, the method and the notes in fixed places, and because
the pages carry prose beyond the card: the information sections before the recipe that talk about
serving, storage, substitutions and timing. That prose is what the dense retriever embeds, and it is
the part of a recipe that can answer a request the ingredient list cannot. A site whose pages were
only a list of ingredients and steps would leave the dense retriever holding the same text the
sparse retriever already scores.

The spider starts at the recipe index, walks its paginated listing, and follows every recipe link.
Each page is read from the recipe card's markup: the name, the servings, the ingredient groups with
amount, unit, name and note, the instruction groups, the notes list, and the information sections,
which are the paragraphs and headings between the post's sharing markup and the recipe card. One
JSONL row is written per recipe, alongside the page URL.

The preprocessor turns that into one shape. It drops ingredient and instruction groups that hold
nothing, and drops a recipe left with no ingredients or no method. It renames the site's placeholder
group names (an empty string, a stray full stop, a line break) to Main, Unknown or Full Recipe
depending on how many groups the recipe has, so every group has a heading. Recipe names and group
names are title-cased, with surrounding quotes and punctuation stripped and runs of whitespace
collapsed. An ingredient written in two units is split, keeping the metric pair as the amount and
unit and the imperial pair as the alternative, because the site writes both. An information entry's
paragraphs are joined into one string, since the chunker and the encoder read the section as prose.
Notes lose their leading punctuation and one pair of wrapping parentheses. Ids are assigned after
cleaning, so the corpus runs from 0 to 1,493 and a recipe id means the same recipe in every stage and
every snapshot.

The result is 1,494 recipes, 1,487 with an information section and 1,467 with notes, from a 15 MB
raw crawl. The corpus is one site and one kitchen's vocabulary, and every build and every evaluation
is measured on it, so a retrieval result here is a result about these 1,494 recipes.

The corpus is not read live. `set_strategy` registers the cleaned file in the registry with its
path, checksum, size and creation time, and threads the resulting key through the snapshot; the
service resolves that key at boot and refuses to start if the file is missing or its checksum has
moved. A crawl that changes the corpus therefore makes an old snapshot unresolvable rather than
silently changing what it answers from. Across the chunk, transform and index stages the build holds
an advisory lock on the recipes file, which surfaces a concurrent preprocess in the per-stage
dataset-identity log instead of letting two writers race.

### Evaluation data

The golden set is 32 requests, eight in each of four types. All four ask for a new recipe rather than a
lookup: adapt a named recipe to a constraint, fuse two named recipes, assemble a recipe from a set of
constraints, or convert a named recipe to a different cooking method. Those are the jobs the system
is for. A set of dish-name lookups would mostly measure the sparse retriever and say little about
whether the two retrievers and the reranker put the right pair in front of the generator. The
drafter covers eleven types in all; the reviewed file holds these four, eight rows in each.

The rows were drafted, not written by hand. The drafter samples a primary recipe, finds its nearest
neighbour by embedding cosine, and asks a model to write a request around the pair, with a
per-type system message that fixes the shape: which recipe is named, what the sibling is for, and
that the request must not quote either name. For variation and adaptation the primary is named and
the sibling is the reference; for combination both dishes are named; for constraints the request
describes what is on hand and what is needed. Nearest-neighbour selection is what keeps the pair
plausible: two recipes that already sit close in the embedding space are the two a person might
actually try to merge.

Every drafted row went through a review surface that could accept it, correct its query, its recipe
pair or its type, or drop it. The 32 rows in `data/eval/golden_prompts.jsonl` are the accepted and
corrected rows, each marked `prompt_verified`. Review is not proof: the two `recipe_ids` are the
recipes the request was built around, not a claim that no other recipe in the corpus answers it. The
retrieval and end-to-end evaluations use that pair as ground truth, so a row scores full recall when
either recipe is retrieved, and the metric is not capped at one half the way an exact-title label
would be.

The pair's provenance deserves its own paragraph, because it limits what a score on the set means.
No retrieval pipeline was run to build the rows: there is no chunk-set choice, no BM25, no fusion
and no reranker in the construction. The sibling is the primary's nearest neighbour by cosine under
the dense encoder the build used at the time, `sentence-transformers/all-MiniLM-L6-v2`, over
whole-recipe chunks. The primary is sampled uniformly, so it is unbiased; the second recipe is not.
Every pair in the set is a pair that old encoder already placed close, and the ground truth contains
both, so a configuration that reproduces that encoder's neighbourhood, which is what whole-recipe
MiniLM dense retrieval is, starts with an advantage a configuration that partitions the corpus
differently does not have. The set can still compare configurations to each other, but a score on it
is a score on MiniLM-neighbour pairs rather than on relevant pairs in general, and it cannot measure
whether a configuration finds a second correct recipe that MiniLM did not place nearby. Re-drafting
the set with the current encoder would move the bias rather than remove it, since the new encoder's
neighbourhood would then define the pairs. The tag-built retrieval set does not share this
dependency, because its labels come from the tags rather than from the encoder's neighbourhood.

The reference answers were drafted after the prompts were fixed, by `deepseek-v4-pro:cloud`, with the
two recipes in context and a per-type instruction that asks for a new recipe grounded in both: name
the dish, give the ingredient list and the steps, and add a short note on what changed and why. All
32 are marked `answer_verified`, and they run from 233 to 568 words. `scripts.evaluate_generation`
scores a generated answer on three core dimensions against the given recipes (constraint
satisfaction, query relevance and faithfulness) and a fourth against the reference answer
(expectedness), calling the judge twice per row so the disagreement rate is measured rather than
assumed. A row without a verified reference answer would lose only the expectedness dimension,
since the other three do not need one.

The larger set uses a checklist rather than a reference answer, because I cannot expect a
general-purpose model to score a novel recipe reliably. A three-point score asks the judge to hold
one quality standard in its head and apply it to a dish it has never seen, and the points do not mean
the same thing from one recipe to the next. A checklist asks something narrower and verifiable from
the text in front of it: is this the kind of dish the request asked for, does it meet each stated
constraint, does it use a defining component from each source recipe, are the methods and proportions
plausible against them. Each item is one yes or no with a sentence of reason. The result is a
per-item pass rate, with two summary passes, one for the request's own requirements and one for the
fit to the recipes the generator was given. The published checklist evaluations report the same
pattern, with binary items agreeing with human labels more closely than a direct score. It also
avoids the reference answer's second problem on a retrieval path: the reference was written from the
golden pair, so when retrieval returns different recipes it compares the answer against sources the
generator never saw. A checklist built from the request and the recipes the generator was actually
given does not make that comparison.

The end-to-end run puts the two stages together. It reads the ranked ids the retrieval stage saved,
takes the top k of the serving window, resolves them to whole recipes, and generates one answer per
row through the same prompt builder the service uses. The judge sees the request, those recipes and
the answer, and answers the four binary items twice per row. G1 and G2 make `request_pass` and G3
and G4 make `context_pass`; each is all-or-nothing, and a split verdict between the two calls fails
the item and is counted as disagreement. The run reports a pass rate and a disagreement rate per
item, both summary pass rates, the structural pass rate with each flag beside it, and the retrieval
hit rate. Every metric is also reported for the hit and miss buckets separately, and each bucket
carries its row count so the two add up to the slice.

The retrieval set is built from recipe tags rather than written by hand. Every recipe is tagged once
by `deepseek-v4.1-flash:cloud` at temperature 0 on seven fields: course, format, main ingredient and
served temperature are each single-valued, and methods, occasions and dietary are each a set of
values. The tag file is pinned by sha256 and the query manifest records that hash, so a query row
can always be traced back to the tags it was drawn from. Three constructors then draw the 350 rows.
A lexical row takes a single-token ingredient name and words a request around it; its ground truth
is every recipe whose ingredients or instructions contain that exact token, which the regex
tokenizer makes a token match rather than a stem match, and the term is chosen from a band of 3 to
30 ingredient lists while the set counted over the whole sparse text is uncapped. A semantic row
takes two or three tag fields and one value for each, and words a request around their intent
without naming the values; its ground truth is every recipe carrying those values, from 3 to 40
recipes. A compositional row takes an ingredient term and two tag fields; its ground truth is the
intersection, 2 to 6 recipes, so a hit has to satisfy the term and both tags. The split is 110
lexical, 120 semantic and 120 compositional, with duplicate ground-truth sets dropped so each set
appears once in its slice. Every row is checked before it is written: the term appears in its
lexical query, no tag value appears in a semantic or compositional query, and no query quotes a
recipe name. The manifest records the bands, the set sizes, the checks and the coverage: all 21
field pairs and 105 of the 110 ingredient terms, the five missing terms having no intersection of 2
to 6 recipes. The set is kept apart from the golden set and the two are never blended, because
their ground truth is not the same kind of object: a tag-defined set on one side, the drafter's
pair on the other.

The golden set is small: at 32 rows, one row is a little over 3 percent of the score, so it is a
sanity bar, not statistical proof. The end-to-end run scores the 350-row retrieval set instead, and
the promotion gate prints that set's sizes in its header.

### Model distillation

The corpus gives me recipes but not answers. What the system has to produce is a new recipe that
answers a request, and recipetineats has nothing of the kind. So I generated the answers once with a
large cloud model, then trained a small local one to write in the same way. The teacher is
`qwen3.5:397b-cloud`, called through ollama. It is far too big to serve here, and the point of the
exercise is to move its writing into a model that fits on the card beside the retrieval models.

The first decision was what a row should contain. One recipe per prompt would teach the student to
rewrite a recipe, which is not the task. Two recipes give it something to fuse, so the answer has to
be a new dish built from both instead of a restatement of either.

Pairs are drawn from the embedding space rather than at random. For each recipe I take its nearest
neighbours by cosine over whole-recipe vectors, and a partner must come from ranks 10 to 30, below
the near neighbours where two names often point at one dish. Ranks 1 to 3 are kept as anchors for
the case where nothing in the band works. A guard flags any candidate whose cosine to the primary
is at or above a cut, so a near copy under another name is never offered.

A chooser model, the same cloud model at temperature 0 with thinking off, picks two partners for
each primary. It sees the primary in full, the band as names with their ingredient lines, and the
anchors. It is told to reject near copies, sauces, sides and pairs no cook would attempt, to pick
two that differ in kind, and to give one sentence naming what the two recipes share and what the new
dish becomes. Each pick becomes one row.

The request is written next, by the same model again, so it comes from the pair rather than from me.
The designer reads both recipes in full, name, ingredients and instructions, and writes one to three
sentences that name the thing to invent along a single axis: a change of format, a change of method,
a move of cuisine, a different job in the meal, or a constraint that forces invention. It may not
name a dish, quote a title, give a quantity or describe a step, because each of those lets the
answer be a lookup instead of a recipe. A read-through flags prompts that cross those lines, and a
flag sorts the review list rather than dropping the row.

The answer is the teacher's. Its system prompt is the student's brief as well as its own: the line
the service uses, "You are a recipe developer who writes for home cooks.", opens it, and the rest
states the shape of the answer, the 450-word ceiling, and the rules about ingredients and steps.
Setting both sides from one text is deliberate. The student learns a behaviour that is stated once
and then demonstrated, and the demonstration is the teacher's answer to that exact brief.

The pair set came to 2,966 rows. Savoury and sweet is a label on the recipe title from a separate
pass, and where the labeller abstained I settled the call by hand: fourteen titles needed a person,
six went to sweet, two to savoury, and six turned out not to be dishes at all, which left the pair
set. The split draws rows rather than recipes, because a recipe can appear as a primary in two rows
and a recipe-level hold-out can only give even counts. The eval holds 594 rows, 297 savoury against
297 sweet, so it is not dominated by the savoury recipes that make up most of the corpus. The dev
slice is 200 rows drawn within each category to mirror the training rows. The remaining 2,172 rows
train. The draw is a function of the answers file, the seed and the row order, so the manifest is
enough to rebuild it, and a leak report counts both readings, since a partner can be trained while
the primary it was paired with is held out.

Before training, every row is rendered through the same function the service uses, with the
student's own chat template. The tokenising pass asserts that the hardcoded template still matches
the checkpoint's and that the reasoning block joins the assistant opening cleanly, because a row in
a shape the student will never be served teaches the wrong format. The context the service hands in
is masked, and the assistant opening, the empty reasoning block, the answer and the end-of-turn
token carry the loss. The block is supervised on purpose: the checkpoint was trained with a
thinking turn, and the student should write a complete turn whether or not its server opens one for
it. The cap is 4,096 tokens, above the longest row at 3,964, so nothing is truncated and the cap is
a guard rather than a limit.

The adapter is LoRA at rank 16 and alpha 32 over the attention and MLP projections of every layer.
That keeps the base checkpoint untouched, which matters at this size: the adapter is small enough to
attach and detach, and a failed run costs one adapter rather than a model. Training runs one row at
a time with 16 rows accumulated into a step, at a peak learning rate of 2e-4 with a cosine decay, in
bf16 with gradient checkpointing. The loss is projected in 256-token slices and retried at smaller
slices if the card runs out, since the row length is fixed by the data and the slice size is the
only part of a step that can move.

Three epochs ran, 136 steps each. Dev loss fell from 0.762 to 0.706 to 0.698, flattening between the
second and third, so loss alone did not pick the checkpoint. I read the dev answers instead: a judge
scored the epoch 1 and epoch 2 answers over all 200 dev rows, and epoch 2 came out ahead, 3.405
against 3.100 on the judgment's core total and 97 paired wins against 60. Epoch 3 was not read.
Epoch 2 is the adapter the served snapshot names, and the eval rows played no part in the choice.
The run manifest records the rows checksum, the template hash, the system prompt and each epoch's
loss and time, so an adapter can be traced back to the exact rows and prompt it was fit on.

### Retrieval tuning

The served pipeline was MiniLM dense over the `info` entries, BM25 over the ingredients and
instructions chunks, RRF with `rrf_k` 60 and equal weights, and `BAAI/bge-reranker-v2-m3` at
`max_length` 512 keeping ten chunks, with two recipes reaching the prompt. The tuning asked which of
those pieces were carrying their weight. Everything was scored on the 32 verified golden rows,
eight per query type, with `ndcg@10` as the summary because every row has two ground-truth recipes.

The first measurement was an ablation of five chunk sets, each indexed once densely and once with
BM25, with no arm fusing or reranking, scored on the golden rows and on a 40-row hand-written set.
Dense over whole recipes was the strongest single retriever on every row set, with `ndcg@10` of
0.770 on the exact tier, 0.782 on exact plus acceptable, and 0.845 on the golden rows. Sparse won the
slices where the query keeps a term that appears verbatim in the target, or where a distractor shares
the query's phrasing, which is the descriptive and discrimination types. Dense won where the query
had to be matched by intent, and on the long golden requests. Sparse also cannot abstain: under a
positive-score rule every query shares a token with some recipe, while dense rejected three or four
of six off-corpus queries depending on the chunk set. The hybrid is not there because two retrievers
beat one on average. It is there because each covers a kind of query the other loses.

The chunk sets follow from that split. Sparse reads the ingredient list and the method as separate
chunks, so a hit points at the section that matched and BM25 scores terms within a section rather
than within a whole recipe. Dense reads the `info` section, where a recipe talks about itself in
sentences instead of listing steps, which is the text a vague request can land on. The index was
originally one entry per chunk, which gave the reranker a finer signal and kept each entry inside
MiniLM's few-hundred-token window. With bge-m3's 8,192-token window the whole section fits one chunk
per recipe.

The sealed pipeline fused the two hit lists with RRF. RRF reads only ranks, which is the right
instinct when a cosine and a BM25 score cannot be compared, but it also promotes a chunk both
retrievers happened to return above a chunk either one put first. At five hits each the lists are
short and the overlap is incidental, so the current arm unions them, dedupes by `chunk_id`, and
compares no rank across the two. Each retriever gets an equal say and the reranker settles the order.
The dense cutoff is off for the same reason: the 0.5 threshold is a serving decision for the
dense-only pipeline, and applied before fusion it shortens one side of the union without saying so.
The sweep measured that cutoff at `ndcg@10` 0.9127 against 0.9401 without it.

The reranker is a cross-encoder, so the query and the recipe go through the model together. Neither
bi-encoder can do that: the dense retriever compares two vectors that were built apart, and BM25
compares terms without knowing what the request is asking for. The reranker reads the whole recipe
with the `info` entries appended, not the chunk that matched. A fragment hides the part of the
recipe that answers the request, and the question being decided is whether this is the right dinner,
not whether this paragraph matched. Three recipes exceed even the reranker's 8,194 positions once
info is appended, Porchetta at 10,217 tokens, Brioche at 9,212 and Coquilles Saint-Jacques at 8,265,
and those pairs are truncated and logged when they occur.

Putting both arms on one whole-recipe chunk per recipe, which also puts whole recipes in front of
the reranker, scored `ndcg@10` 0.9401 on the golden rows against the served chunk-level baseline's
0.8636. The current arm tries to get that whole-recipe view to the reranker without asking each
retriever to work on the other's text: retrieval stays on `info` for dense and on ingredients and
instructions for sparse, and only the reranker sees the whole recipe.

The window is the setting with a clear cost and a clear effect. With whole-recipe text in front of
it, 512 tokens covers the opening of a recipe, not the recipe, and the sweep's 1,024 arm scored
`ndcg@10` 0.9544 against 0.9401 at 512. The cost sweep timed every cap on the same 2,988 pairs:
median wall time was 32.5 ms at 512, 58.7 ms at 1,024, 113.1 ms at 2,048, 119.7 ms at 4,096 and
114.2 ms at 8,192, and 2,955 of the pairs were truncated at 512 against 6 at 8,192. The cap does not
add work of its own: the same 1,810-token pair processed 1,810 tokens and ran at 79.49 ms under a
2,000 cap and 79.15 ms under an 8,192 cap. Per-recipe token bookkeeping, which would set the cap just
above the longest pair in a batch, is not used, since the time it buys is milliseconds.

The encoder switch is the other change being carried. MiniLM produces 384 dimensions from a
256-token window, and it was distilled from a model trained on passage similarity: it is good at
deciding whether two texts say similar things, which is not the same as deciding whether a text
answers a request. bge-m3 produces 1,024 dimensions from an 8,192-token window and was trained on
query and answer pairs, so the whole `info` section fits and a request like "it's a hot day, give me
a recipe" can land near a cold dish instead of near the word hot. The index cost stays small: 1,494
vectors of 1,024 floats is about 6 MB, well inside what a snapshot already carries. The switch is a
rebuild rather than a config change, since the index dimension moves with the encoder.

The sweep also changed a lot of things that turned out not to matter. BM25's `k1` and `b`, stemming
and bigrams, RRF's `k` and the two weights, the fusion strategy, and candidate depths from 20 to 200
all stayed within 0.005 `ndcg@10` of the baseline on the 32 golden rows. That is smaller than a
single row, so those values were left where they were rather than tuned to the set. The pieces that
moved the metric were the reranker's window and what the reranker was given, and the current shape
of the pipeline is where those led.

### The promotion gate

A snapshot is not the thing that ships; a promotion is. `scripts/promote_snapshot.py` reads the
candidate's newest end-to-end run from MLflow, applies the bars in `configs/promotion.yaml`, and
either leaves the registry alone or moves `targets.serve` onto the folder and records what it saw.
The registry is the record: each promotion stores the run id, the run name, the time, the verdict and
every check with its value and pass or fail, so a later reader can tell a snapshot that cleared the
gate from one that was approved against it.

The candidate run is found by the snapshot folder name recorded as a parameter on a run in
`rag-end-to-end-eval`, taking the newest by start time. A run bounded by `--limit`, or a folder whose
registry status is not `complete`, is refused rather than gated. A missing experiment, a store that
cannot be reached, or a snapshot with no run at all exits non-zero, because a gate that silently
passes an unread snapshot is worse than no gate.

The bars come in two sets. The slice set is applied to the run's slice aggregates; the per-query-type
set is applied to every query type present in the run. Each set is written as `at_least` and `at_most`
pairs. The `at_least` side holds the per-item rubric pass rates, the two summary pass rates, the
structural pass rate and the retrieval hit rate. The `at_most` side holds the judge disagreement for
each rubric item, and that is the part that makes an item's pass rate worth reading: the judge is
called twice per row, and an item is only trusted while the two calls agree closely enough. If they
disagree past the cap, the item fails even when its pass rate looks good. A bar with no value in the
run is a failed check, so an incomplete run fails closed.

The current bars are placeholders, because the end-to-end run no longer logs the dimensions the
2026-09-12 bars named. Every floor is 0.0 and every cap is 1.0, so the gate records its checks and
passes every complete run until the first 350-row run replaces them with recorded values. The file is
deliberately outside the snapshot: the criteria are not copied into a sealed folder, so the gate
reads the live file at promotion time.

A failed gate is not a veto. A run that clears the bars takes a yes or no, and `--yes` supplies the
yes without a prompt. A run that fails requires the folder name typed out, and `--yes` refuses it, so
a below-bar promotion is deliberate rather than one keystroke away. Once approved, the record carries
the failure, and `ship_baseline` logs the failed checks as a warning before it deploys, so the deploy
log says which bars were overridden. `--report-only` prints the report and writes nothing, which is
how to look before promoting.
