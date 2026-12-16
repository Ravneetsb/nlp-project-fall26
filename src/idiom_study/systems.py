"""Translation backends: the BM25 translation memory (System 3), OpenRouter or local chat
models (System 4 and the idiom rewriter), and Marian."""
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .corpus import normalized, read_rows, write_json

MARIAN = "Helsinki-NLP/opus-mt-en-fr"
TRANSLATOR = "openai/gpt-4.1-mini"
DIRECT_PROVIDER = "azure"
DIRECT_PRICE_CEILING = {"prompt": 1, "completion": 2, "request": 0}
DIRECT_BUDGET_USD = 5
PARAPHRASER = "mistralai/mistral-small-3.2-24b-instruct"
CONDITIONS = ("marian", "memory", "llm", "paraphrase_marian", "paraphrase_llm")
TRANSLATE = "Translate the English into fluent French. Preserve meaning and register. Return only the French translation."
REWRITE = ("The user sends JSON containing English text and candidate idiom names. "
           "Classify the candidate use in context as figurative, literal, or uncertain. "
           "If clearly figurative, rewrite only the figurative expression in plain English. "
           "Preserve all other content, meaning, and register. Return only a JSON object "
           'with keys "sense" and "text", where text is the full English segment.')


class Memory:
    """SQLite FTS5 translation memory that returns the French side of the best BM25 match."""

    def __init__(self, path, *, read_only=False):
        if read_only:
            self.db = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
        else:
            self.db = sqlite3.connect(path)

    def build(self, out, limit, seed):
        """Index up to `limit` memory pairs and return the count.

        English that also occurs in the dev, test, or candidate splits is excluded. A seeded
        hash orders the pairs, so each smaller index is a subset of every larger one.
        """
        excluded = {normalized(row["en"]) for name in ("dev", "test", "candidates")
                    for row in read_rows(out / f"{name}.jsonl")}
        self.db.executescript("""
            CREATE TABLE pairs(id TEXT, en TEXT, fr TEXT, rank_key TEXT);
            CREATE VIRTUAL TABLE search USING fts5(en, content='');
        """)
        with (out / "memory.jsonl").open() as stream:
            def entries():
                for line in stream:
                    row = json.loads(line)
                    en = normalized(row["en"])
                    if en and en not in excluded:
                        rank = hashlib.blake2b(f"{seed}:{row['id']}".encode(), digest_size=8).hexdigest()
                        yield row["id"], en, row["fr"], rank

            self.db.execute("CREATE TEMP TABLE staging(id TEXT, en TEXT, fr TEXT, rank_key TEXT)")
            self.db.executemany("INSERT INTO staging VALUES (?, ?, ?, ?)", entries())
        self.db.execute("INSERT INTO pairs SELECT * FROM staging ORDER BY rank_key, id LIMIT ?", (limit,))
        self.db.execute("INSERT INTO search(rowid, en) SELECT rowid, en FROM pairs")
        self.db.execute("CREATE VIRTUAL TABLE vocabulary USING fts5vocab(search, 'row')")
        self.db.commit()
        return self.db.execute("SELECT count(*) FROM pairs").fetchone()[0]

    def translate(self, text, *, max_ngram=1):
        """Return (french, pair_id) for the best match, or ("", None) when nothing matches.

        The query uses up to six of the input's rarest words. With max_ngram > 1 it adds every
        n-gram up to that width that contains one of them. A pair with the same English as the
        input is never returned.
        """
        source = normalized(text)
        tokens = source.split()
        terms = sorted({word for word in tokens if len(word) > 2})
        if not terms:
            return "", None
        placeholders = ",".join("?" for _ in terms)
        distinctive = [term for (term,) in self.db.execute(
            f"SELECT term FROM vocabulary WHERE term IN ({placeholders}) ORDER BY doc, term LIMIT 6",
            terms,
        )]
        if not distinctive:
            return "", None
        anchors = set(distinctive)
        for width in range(2, max_ngram + 1):
            phrases = {}
            for start in range(len(tokens) - width + 1):
                window = tokens[start:start + width]
                if anchors.intersection(window):
                    phrases[" ".join(window)] = None
            distinctive.extend(phrases)
        query = " OR ".join(f'"{term}"' for term in distinctive)
        result = self.db.execute(
            """SELECT pairs.fr, pairs.id FROM search JOIN pairs ON pairs.rowid = search.rowid
               WHERE search MATCH ? AND pairs.en != ? ORDER BY bm25(search), search.rowid LIMIT 1""",
            (query, source),
        ).fetchone()
        return result if result else ("", None)


def build_memory(args):
    """Build the nested 100k, 500k, and 1M memory indexes and pick one by development chrF.

    The smallest index within 1 chrF point of the best is selected, trading a negligible
    score difference for faster lookups. The choice is written to memory-selection.json.
    """
    from sacrebleu.metrics import CHRF

    out = args.out
    settings = json.loads((out / "corpus.json").read_text())
    dev = read_rows(out / "dev.jsonl")
    if not dev:
        raise ValueError("Memory selection requires a nonempty development set")
    maximum = sum(settings["retained_by_year"]["memory"].values())
    if not maximum:
        raise ValueError("No memory pairs retained")
    results = []
    for limit in sorted({min(n, maximum) for n in (100_000, 500_000, 1_000_000)}):
        path = out / f"memory-{limit}.sqlite"
        temporary = path.with_suffix(".building")
        temporary.unlink(missing_ok=True)
        memory = Memory(temporary)
        try:
            size = memory.build(out, limit, settings["seed"])
            start = time.perf_counter()
            predictions = [memory.translate(row["en"])[0] for row in dev]
            elapsed = time.perf_counter() - start
        finally:
            memory.db.close()
        temporary.replace(path)
        results.append(dict(file=path.name, pairs=size, limit=limit,
                            chrf=CHRF().corpus_score(predictions, [[row["fr"] for row in dev]]).score,
                            coverage=sum(bool(text) for text in predictions) / len(dev),
                            lookup_ms=1000 * elapsed / len(dev)))
    best = max(row["chrf"] for row in results)
    selected = next(row for row in results if row["chrf"] >= best - 1)
    write_json(out / "memory-selection.json", dict(selected=selected, development=results))


class Chat:
    """OpenRouter or local llama-server client with a SQLite response cache.

    Standalone System 4 runs enforce the $5 budget themselves by reserving the worst-case
    cost of each request. Combined runs instead require a key whose OpenRouter limit is
    non-resetting and at most $5.
    """

    def __init__(self, args, cache):
        self.local = args.backend == "local"
        self.direct_run = (args.llm_only or getattr(args, "llm_few_shot", False)) and not self.local
        self.cache = sqlite3.connect(cache)
        self.cache.execute("CREATE TABLE IF NOT EXISTS chat(key TEXT PRIMARY KEY, content TEXT)")
        self.url = "https://openrouter.ai/api/v1"
        self.key = os.getenv("OPENROUTER_API_KEY")
        self.local_settings = (
            (args.local_translator_url, args.local_translator_model),
            (args.local_rewriter_url, args.local_rewriter_model),
        )
        if not self.local:
            if not self.key:
                raise ValueError("Set OPENROUTER_API_KEY or select --backend local")
        if self.direct_run:
            self.cache.execute("""CREATE TABLE IF NOT EXISTS direct_requests
                                 (reserved INTEGER NOT NULL, cost REAL)""")
        elif not self.local:
            metadata = self.request(self.url + "/key")["data"]
            limit = metadata.get("limit")
            if limit is None or not 0 < float(limit) <= 5 or metadata.get("limit_reset"):
                raise ValueError("Use a dedicated OpenRouter key with a non-resetting USD 5 or lower limit")

    def request(self, url, payload=None):
        """POST payload (GET when None), retrying timeouts and transient HTTP errors twice.

        Standalone runs reserve budget before every attempt and record the reported cost.
        """
        headers = {"Content-Type": "application/json"}
        if not self.local:
            headers["Authorization"] = f"Bearer {self.key}"
        data = None if payload is None else json.dumps(payload).encode()
        for attempt in range(3):
            reservation = self.reserve_direct_request(data, payload["max_tokens"]) if self.direct_run and payload else None
            try:
                with urlopen(Request(url, data, headers), timeout=90) as response:
                    result = json.load(response)
                    if reservation is not None:
                        cost = (result.get("usage") or {}).get("cost")
                        if isinstance(cost, (float, int)):
                            with self.cache:
                                self.cache.execute("UPDATE direct_requests SET cost=? WHERE rowid=?",
                                                   (cost, reservation))
                    return result
            except HTTPError as error:
                if attempt == 2 or error.code not in (429, 500, 502, 503, 504):
                    raise
            except (TimeoutError, URLError):
                if attempt == 2:
                    raise
            time.sleep(2 ** attempt)

    def reserve_direct_request(self, data, max_tokens):
        """Reserve one request's worst-case cost and return its row ID.

        Amounts are in billionths of a dollar. Payload bytes plus 256 bound the prompt tokens.
        Raises once total reservations would exceed DIRECT_BUDGET_USD.
        """
        prompt_limit = len(data) + 256
        reserved = 1000 * (prompt_limit * DIRECT_PRICE_CEILING["prompt"]
                           + max_tokens * DIRECT_PRICE_CEILING["completion"])
        with self.cache:
            result = self.cache.execute(
                """INSERT INTO direct_requests(reserved)
                   SELECT ? WHERE (SELECT coalesce(sum(reserved), 0) FROM direct_requests) + ? <= ?""",
                (reserved, reserved, DIRECT_BUDGET_USD * 10**9),
            )
            if not result.rowcount:
                raise ValueError("Standalone OpenRouter run reached its $5 request budget")
            return result.lastrowid

    def direct_spend(self):
        reserved, cost, attempts = self.cache.execute(
            "SELECT coalesce(sum(reserved), 0), sum(cost), count(*) FROM direct_requests"
        ).fetchone()
        return dict(reserved_usd=reserved / 10**9, reported_usd=cost, attempts=attempts)

    def complete(self, operation, text, *, examples=()):
        """Return the reply to a "translate" or "rewrite" request.

        Examples become prior user and assistant turns. Replies are cached by URL and payload,
        so reruns cost nothing. Empty or truncated replies raise instead of being cached.
        """
        rewrite = operation == "rewrite"
        model, provider = (PARAPHRASER, "DeepInfra") if rewrite else (TRANSLATOR, "OpenAI")
        url = self.url
        if self.local:
            url, model = self.local_settings[rewrite]
        messages = [dict(role="system", content=REWRITE if rewrite else TRANSLATE)]
        for example in examples:
            messages.extend((dict(role="user", content=example["en"]),
                             dict(role="assistant", content=example["fr"])))
        messages.append(dict(role="user", content=text))
        payload = dict(model=model, temperature=0, max_tokens=512, messages=messages)
        if not self.local:
            payload["provider"] = {"order": [provider], "allow_fallbacks": False}
        if self.direct_run:
            payload["provider"] = {"only": [DIRECT_PROVIDER], "allow_fallbacks": False,
                                   "max_price": DIRECT_PRICE_CEILING}
        key = hashlib.sha256(json.dumps([url, payload], sort_keys=True).encode()).hexdigest()
        cached = self.cache.execute("SELECT content FROM chat WHERE key=?", (key,)).fetchone()
        if cached:
            return cached[0]
        response = self.request(url.rstrip("/") + "/chat/completions", payload)
        choice = response["choices"][0]
        content = choice["message"]["content"].strip()
        if not content or choice.get("finish_reason") == "length":
            raise ValueError("Empty or truncated completion")
        self.cache.execute("INSERT OR IGNORE INTO chat VALUES (?, ?)", (key, content))
        self.cache.commit()
        return content

    def rewrite(self, row):
        """Return (english, sense). Only figurative uses of the row's idiom hits are rewritten."""
        if not row["hits"]:
            return row["en"], "unmatched"
        prompt = json.dumps({"english": row["en"], "candidates": row["hits"]}, ensure_ascii=False)
        response = self.complete("rewrite", prompt).removeprefix("```json").removesuffix("```").strip()
        result = json.loads(response)
        if result["sense"] in {"literal", "uncertain"}:
            return row["en"], result["sense"]
        if result["sense"] == "figurative" and isinstance(result["text"], str) and result["text"].strip():
            return result["text"].strip(), "figurative"
        raise ValueError("Invalid rewrite response")


class Marian:
    def __init__(self, revision):
        from transformers import MarianMTModel, MarianTokenizer

        self.tokenizer = MarianTokenizer.from_pretrained(MARIAN, revision=revision)
        self.model = MarianMTModel.from_pretrained(MARIAN, revision=revision).eval()

    def translate(self, text):
        import torch

        tokens = self.tokenizer(text, return_tensors="pt")
        if tokens["input_ids"].shape[-1] > self.model.config.max_position_embeddings:
            raise ValueError("Segment exceeds Marian's input limit")
        with torch.inference_mode():
            output = self.model.generate(**tokens, max_new_tokens=512)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
