"""Benchmark prompts and the case matrix of Legato's tools.

prompt_ids: every request of a batch gets the same prompt: token i is
FIRST_ID + (i * STRIDE) mod span, span = min(MAX_SPAN, vocab_size - FIRST_ID),
which stays inside the ordinary vocabulary and avoids special tokens. This
is the prompt of the reference implementation's benchmarks, so Legato's
inputs are identical to theirs. bench_prompts (KV1): a different prompt per
request (seeded random ids in the same range), as SGLang's benchmark gives
each request its own. word_prompts (KV1): a different prompt per request
made of word tokens, whose text SGLang's benchmark reads back to the same
ids (--prompt-filename), so both run exactly the same inputs;
legato-bench's and legato-baseline's default. Every script runs the full batch of a case
(reference data, correctness gate, benchmarks): a batch is never replaced
by a B=1 run.

The correctness prompts (gate_prompts) differ: the benchmark prompt's
greedy continuation is one token, or a short loop, repeated for some
models and lengths (P6d), which checks little of the decode. Request r of
a batch gets the benchmark prompt's rule as filler, then an English
instruction on topic r (the model's tokenizer, no special tokens), so the
continuation is ordinary text and differs between requests (a request
reading another's K / V shows). Timing keeps the benchmark prompt (the
time does not depend on the content). M1: small models loop on some
topics; the reference data then gives such a request a spare topic
(reference.py) and records every request's topic in its meta. M1: without
a BOS token Mistral-Small-24B loops on every topic; the reference data made
since then starts each prompt with the tokenizer's BOS in place of the
first filler token (GATE_BOS_RULE; a tokenizer without one, as Qwen3's:
unchanged). Data made before keeps its rule (GATE_RULE), named in its meta.
"""

FIRST_ID = 100
STRIDE = 1543
MAX_SPAN = 32000

MODELS = ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B")
# BP (docs/progress/bw.md): the 12 (model, format) entries of the B300
# comparison: BF16, the Qwen block-128 FP8 checkpoints (Legato: MXFP8), the
# ModelOpt NVFP4 checkpoints.
BP_MODELS = ("meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct",
             "mistralai/Mistral-7B-Instruct-v0.3", "Qwen/Qwen3-8B",
             "meta-llama/Llama-3.1-8B-Instruct", "microsoft/phi-4",
             "Qwen/Qwen3-4B-FP8", "Qwen/Qwen3-8B-FP8", "Qwen/Qwen3-14B-FP8", "Qwen/Qwen3-32B-FP8",
             "nvidia/Llama-3.1-8B-Instruct-NVFP4", "nvidia/Qwen3-32B-NVFP4")
INPUT_LENGTHS = (128, 1024, 4096, 8192)
OUTPUT_LENGTHS = (128, 1024)
# LB1 (docs/progress/lb.md): 48 and 64 above 32, then every 32 up to 256
# (LB1c: the linear's row tiles lift its limit); the largest usable one is
# decided by memory.
BATCH_BUCKETS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256)


def prompt_ids(length, vocab_size):
    """The benchmark prompt of `length` tokens for a vocabulary size."""
    if length <= 0:
        raise ValueError("prompt length must be positive")
    span = max(1, min(MAX_SPAN, vocab_size - FIRST_ID))
    return [FIRST_ID + (i * STRIDE) % span for i in range(length)]


TOPICS = (
    "the history of the printing press", "how volcanoes form and erupt",
    "the life cycle of stars", "the invention of the telephone",
    "how bees make honey", "the causes of the French Revolution",
    "the chemistry of baking bread", "the migration of monarch butterflies",
    "how a bicycle stays upright", "the construction of the Great Wall of China",
    "the water cycle", "the rules and strategy of chess",
    "how vaccines train the immune system", "the Apollo 11 mission",
    "the economics of coffee farming", "the architecture of Gothic cathedrals",
    "how electric motors work", "the deep sea and its animals",
    "the origins of the Olympic Games", "how glaciers shape valleys",
    "the history of the Roman aqueducts", "the life of Marie Curie",
    "how airplanes generate lift", "the music of Johann Sebastian Bach",
    "the Silk Road trade routes", "how rainbows form",
    "the growth of a tree from a seed", "the history of the bicycle",
    "how the human heart pumps blood", "the building of the Panama Canal",
    "the behaviour of octopuses", "the invention of paper money",
    # M1: spare topics for requests whose continuation repeats (reference.py).
    "the history of the steam engine", "how coral reefs grow",
    "the voyages of Ferdinand Magellan", "how the human eye sees colour",
    "the invention of the printing telegraph", "the life of Leonardo da Vinci",
    "how earthquakes are measured", "the history of tea in China",
    "the building of the Eiffel Tower", "how photosynthesis works",
    "the history of the Byzantine Empire", "how submarines dive and surface",
    "the domestication of the horse", "the discovery of penicillin",
    "how hurricanes form over the ocean", "the history of the piano",
    "the ancient city of Petra", "how batteries store energy",
    "the life of Charles Darwin", "the history of the Hanseatic League",
    "how ants organise their colonies", "the invention of the light bulb",
    "the geology of the Grand Canyon", "the history of the Ottoman Empire",
    "how the immune system fights bacteria", "the voyage of the Mayflower",
    "the history of cartography", "how tides are caused by the Moon",
    "the life of Isaac Newton", "the history of the Inca road system",
    "how wind turbines generate electricity", "the history of the violin",
    "the ecology of the Amazon rainforest", "the Wright brothers' first flight",
    "how the stock exchange works", "the history of the Vikings",
    "how salmon find their home rivers", "the invention of the camera",
    "the history of the London Underground", "how the kidneys filter blood",
    "the life of Ada Lovelace", "the history of glassmaking",
    "how sand dunes move", "the building of the Hoover Dam",
    "the history of the Ming dynasty", "how elephants communicate",
    "the invention of the radio", "the history of medieval castles",
    "how plate tectonics shapes continents", "the life of Nikola Tesla",
    "the history of the spice trade", "how bridges carry their loads",
    "the migration of grey whales", "the history of the Mongol Empire",
    "how cheese is made", "the exploration of Antarctica",
    "how the human brain stores memories", "the history of the Suez Canal",
    "the life of Galileo Galilei", "how lighthouses guided ships",
    "the history of ancient Egyptian writing", "how wolves live in packs",
    "the invention of the steam locomotive", "the history of the Renaissance in Florence",
    "how clouds form and produce rain", "the life of Johannes Kepler",
    "the history of the Hubble Space Telescope", "how cotton becomes cloth",
    "the Lewis and Clark expedition", "how the Moon's phases change",
    "the history of the Aztec capital Tenochtitlan", "how penguins survive the cold",
    "the invention of the mechanical clock", "the history of the Industrial Revolution",
    "how caves and stalactites form", "the life of Florence Nightingale",
    "the history of the Trans-Siberian Railway", "how owls hunt at night",
    "the history of the Library of Alexandria", "how solar panels make electricity",
    "the voyage of HMS Beagle", "how rivers carve their courses",
    "the history of ancient Greek theatre", "how bats navigate by echolocation",
    "the invention of the typewriter", "the history of the Black Death",
    "how deserts form", "the life of Louis Pasteur",
    "the history of the Brooklyn Bridge", "how sea turtles migrate",
    "the history of porcelain", "how the lungs exchange oxygen",
    "the expeditions of Zheng He", "how mountains are formed",
    "the history of the Erie Canal", "how honeybees dance to communicate",
)
FIRST_TOPICS = 32     # R1's topics: request r of a batch gets topic r % FIRST_TOPICS
INSTRUCTION = ("\n\nIgnore the numbers above. Write a long and detailed essay about {topic}, "
               "with specific facts, dates and examples, in several paragraphs.\n\nEssay:\n\n")


def tokenizer(model):
    """The model's tokenizer from the local Hugging Face cache. A cache whose
    current snapshot has no tokenizer files (seen with Mistral-Small-24B:
    refs/main's snapshot held the weights only) loads them from
    another snapshot of the same model."""
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(model, local_files_only=True)
    except (OSError, ValueError, TypeError):
        from pathlib import Path
        from huggingface_hub.constants import HF_HUB_CACHE
        snaps = Path(HF_HUB_CACHE) / f"models--{model.replace('/', '--')}" / "snapshots"
        for found in sorted(snaps.glob("*/tokenizer.json")):
            return AutoTokenizer.from_pretrained(found.parent, local_files_only=True)
        raise


def default_topics(batch):
    """R1's topic of each request: r % FIRST_TOPICS."""
    return [r % FIRST_TOPICS for r in range(batch)]


def gate_prompts(length, batch, vocab_size, tok, topics=None, bos=False):
    """The correctness prompts of a batch: `batch` lists of `length` token
    ids, request r ending with the instruction on TOPICS[topics[r]]
    (default_topics: r % FIRST_TOPICS; M1: the reference data may replace
    the topic of a request whose continuation repeats). tok: the model's
    tokenizer. bos: its BOS token (if it has one) replaces the first."""
    topics = default_topics(batch) if topics is None else list(topics)
    if len(topics) != batch:
        raise ValueError(f"{len(topics)} topics for {batch} requests")
    prompts = []
    for r in range(batch):
        tail = tok.encode(INSTRUCTION.format(topic=TOPICS[topics[r]]),
                          add_special_tokens=False)
        if len(tail) >= length:
            raise ValueError(f"prompt length {length} leaves no room for the instruction "
                             f"({len(tail)} tokens)")
        prompts.append(prompt_ids(length - len(tail), vocab_size) + tail)
    first = getattr(tok, "bos_token_id", None) if bos else None
    if first is not None:
        prompts = [[first] + p[1:] for p in prompts]
    return prompts


def bench_prompts(length, batch, vocab_size):
    """A different benchmark prompt per request (KV1, the user's decision of
    2026-11-02: SGLang's benchmark, bench_one_batch, gives each request its
    own random ids, where prompt_ids gives every request the same): request
    r's ids uniform in [FIRST_ID, FIRST_ID + span), span as prompt_ids',
    seeded by (length, batch, r), so a case's prompts are the same in every
    run."""
    import numpy as np
    span = max(1, min(MAX_SPAN, vocab_size - FIRST_ID))
    return [np.random.default_rng([length, batch, r]).integers(
        FIRST_ID, FIRST_ID + span, length).tolist() for r in range(batch)]


_WORDS = {}


def _word_pool(tok):
    """(first, inner) token ids: ASCII-letter words of two or more letters,
    first without a leading space, inner with one, each encoding back to
    itself alone (so a text of such words encodes to exactly its ids)."""
    key = getattr(tok, "name_or_path", id(tok))
    if key not in _WORDS:
        first, inner = [], []
        for i in range(len(tok)):
            s = tok.decode([i])
            word = s[1:] if s.startswith(" ") else s
            if not (len(word) > 1 and word.isascii() and word.isalpha()):
                continue
            if tok.encode(s, add_special_tokens=False) != [i]:
                continue
            (inner if s.startswith(" ") else first).append(i)
        if not inner and first:
            inner = _inner_after(tok, first)
        _WORDS[key] = (first, inner)
    return _WORDS[key]


def _inner_after(tok, first):
    """LB3 (Mistral-7B-v0.3, a SentencePiece tokenizer): a lone token decodes
    without its leading space ("▁word" -> "word"), so the rule above finds no
    inner word. Here a token's text is read after an anchor word (decode of
    [anchor, i] less decode of [anchor]): an inner word starts with a space
    and the anchor's text and it encode to exactly [anchor, i]."""
    anchor = first[0]
    a = tok.decode([anchor])
    inner = []
    for i in range(len(tok)):
        s = tok.decode([anchor, i])[len(a):]
        word = s[1:]
        if not (s.startswith(" ") and len(word) > 1 and word.isascii() and word.isalpha()):
            continue
        if tok.encode(a + s, add_special_tokens=False) == [anchor, i]:
            inner.append(i)
    return inner


def word_prompts(length, batch, tok, shared=False):
    """The same prompts for Legato and SGLang (KV1): request r is a seeded
    random sequence of `length` word tokens (_word_pool), so its text
    (word_text) has no line break and, stripped and encoded as SGLang's
    benchmark reads a --prompt-filename line, gives back exactly these ids
    (checked here). M3: a tokenizer whose encode() adds special tokens in
    front (GLM-4's [gMASK]<sop>, a BOS) gives SGLang those too: the prompt
    is that prefix and length - len(prefix) word tokens (a tokenizer adding
    none, as Qwen3's and Phi-4's, gives the prompts of before). shared (BW21,
    WORD1_RULE): request r's seed without the batch, so a batch's prompts are
    the first B of any larger batch's."""
    import numpy as np
    first, inner = _word_pool(tok)
    prefix = _encode_prefix(tok, first[0])
    out = []
    for r in range(batch):
        rng = np.random.default_rng([length, r, 2] if shared else [length, batch, r, 1])
        n = length - len(prefix)
        ids = [int(rng.choice(first))] + [int(x) for x in rng.choice(inner, n - 1)]
        got = tok.encode(word_text(ids, tok))
        if got != prefix + ids:
            at = next((i for i, (a, b) in enumerate(zip(got, prefix + ids)) if a != b),
                      min(len(got), length))
            raise ValueError(f"word prompt {r} (L {length}, B {batch}) does not encode back: "
                             f"{len(got)} ids for {length}, first difference at {at} "
                             f"({got[at:at + 4]} for {(prefix + ids)[at:at + 4]})")
        out.append(prefix + ids)
    return out


def _encode_prefix(tok, word):
    """The special tokens encode() puts in front of a text (none after it)."""
    ids = tok.encode(tok.decode([word]))
    if word not in ids or ids.index(word) != len(ids) - 1:
        raise ValueError(f"encode() of one word gives {ids}: special tokens after the text")
    return ids[:-1]


def word_text(ids, tok):
    """A word prompt's text (one line of SGLang's --prompt-filename): its
    words, without the special tokens encode() puts in front (M3: GLM-4's
    [gMASK]<sop>; encoding the line adds them again)."""
    prefix = _encode_prefix(tok, _word_pool(tok)[0][0])
    if list(ids[:len(prefix)]) == prefix:
        ids = ids[len(prefix):]
    return tok.decode(ids).strip()


BENCH_RULE = "prompts.prompt_ids"
BENCH_DISTINCT_RULE = "prompts.bench_prompts"   # KV1: a prompt per request
WORD_RULE = "prompts.word_prompts"              # KV1: the same prompts for SGLang
# BW21: as WORD_RULE, request r's prompt not depending on the batch (a batch's
# prompts the first B of a larger one's: SGLang's batches in one process).
WORD1_RULE = "prompts.word_prompts_shared"
GATE_RULE = "prompts.gate_prompts"              # R1: no BOS
GATE_BOS_RULE = "prompts.gate_prompts_bos"      # M1: the tokenizer's BOS first
GATE_RULES = (GATE_RULE, GATE_BOS_RULE)


def case_prompts(rule, model, length, batch, vocab_size, topics=None):
    """The prompts of a case of reference data made by `rule` (its meta's
    prompt_rule; topics: its meta's topics, None for R1's default): a list
    of `batch` token-id lists."""
    if rule in GATE_RULES:
        return gate_prompts(length, batch, vocab_size, tokenizer(model), topics,
                            bos=rule == GATE_BOS_RULE)
    if rule == BENCH_RULE:
        return [prompt_ids(length, vocab_size)] * batch
    if rule == BENCH_DISTINCT_RULE:
        return bench_prompts(length, batch, vocab_size)
    if rule == WORD_RULE:
        return word_prompts(length, batch, tokenizer(model))
    if rule == WORD1_RULE:
        return word_prompts(length, batch, tokenizer(model), shared=True)
    raise ValueError(f"unknown prompt rule {rule!r}")


def case_name(input_length, output_length):
    return f"in{input_length}_out{output_length}"


def model_tag(model):
    return model.replace("/", "_")
