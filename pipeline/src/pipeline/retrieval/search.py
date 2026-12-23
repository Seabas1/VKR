"""BM25, плотный поиск, RRF и поиск с ограничениями из текста запроса."""

from __future__ import annotations

import re
from itertools import zip_longest
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from pipeline.chunking.token_windows import tokenizer_signature
from pipeline.config import Config
from pipeline.data.regional import digest, read_json, read_jsonl
from pipeline.index.embeddings import E5Encoder, model_signature
from pipeline.index.store import tokenize_lexical

METHODS = ("bm25", "dense", "hybrid", "metadata_hybrid")


def fusion(first, second, depth, kappa):
    scores = {}
    for ranks in (first[:depth], second[:depth]):
        for rank, index in enumerate(ranks, 1):
            index = int(index)
            scores[index] = scores.get(index, 0.0) + 1.0 / (kappa + rank)
    return sorted(scores, key=lambda index: (-scores[index], index)), scores


def _normalized(text):
    return text.casefold().replace("ё", "е")


def _region_pattern(name):
    name = _normalized(name)
    words = name.split()
    if name.endswith(" область"):
        stem = words[0].removesuffix("ая")
        return rf"\b{re.escape(stem)}(?:ая|ой|ую|ою|ие|ий)\b(?=[^.!?]{{0,64}}\bобласт(?:ь|и|ью|ях|ей)\b)"
    if name == "республика бурятия":
        return r"\b(?:республик(?:а|е|и|у|ой)\s+)?буряти(?:я|и|ю|ей|ею)\b"
    if name.startswith("республика "):
        short = re.escape(" ".join(words[1:]))
        return rf"\b(?:республик(?:а|е|и|у|ой)\s+)?{short}(?:а|е|и|ом|ю|у)?\b"
    aliases = {
        "город москва": r"\bмоскв(?:а|е|ы|у|ой)\b",
        "город санкт-петербург": r"\bсанкт[- ]петербург(?:а|е|у|ом)?\b",
    }
    return aliases.get(name, rf"\b{re.escape(name)}\b")


def query_constraints(question, regions):
    text = _normalized(question)
    selected_regions = [key for key, name in regions.items() if re.search(_region_pattern(name), text)]
    dates = re.findall(r"(?<![\d-])20\d{2}(?:-\d{2}(?:-\d{2})?)?(?![\d-])", text)
    month_stems = ("январ", "феврал", "март", "апрел", "ма(?:й|я|е)", "июн",
                   "июл", "август", "сентябр", "октябр", "ноябр", "декабр")
    named = []
    for number, stem in enumerate(month_stems, 1):
        for year in re.findall(rf"\b{stem}[а-я]*\s+(20\d{{2}})\b", text):
            named.append(f"{year}-{number:02d}")
    # При явном месяце год относится к этому периоду, если иной даты нет.
    standalone = [value for value in dates
                  if not (len(value) == 4 and any(period.startswith(value + "-") for period in named))]
    periods = list(dict.fromkeys(standalone + named))
    methodology = bool(re.search(r"что (?:это )?означает|что измеряет|как рассчиты|методик|почему", text))
    return selected_regions, periods, methodology


def period_matches(candidate, period):
    return candidate == period or candidate.startswith(period + "-")


def _source_filter(question, chunk):
    normalized = _normalized(question)
    indicators = chunk.get("indicators", [])
    hh = bool(re.search(r"\bhh\b", normalized))
    vacancies = "работа в россии" in normalized or "работы россии" in normalized
    rosstat = "росстат" in normalized
    if sum((hh, vacancies, rosstat)) != 1:
        return True
    if hh:
        return any(indicator.startswith("hh_") for indicator in indicators)
    if vacancies:
        return any(indicator.startswith(("vacancy_", "vacancies_")) for indicator in indicators)
    return any(indicator in ("wage_rub", "employed_ths") for indicator in indicators)


def metadata_slots(question, chunks, regions):
    selected, periods, methodology = query_constraints(question, regions)
    slots = []
    if not selected:
        return slots
    hh_requested = bool(re.search(r"\bhh\b", _normalized(question)))
    for region in selected:
        region_indices = [i for i, row in enumerate(chunks) if row["region"] == region]
        for period in periods or [None]:
            matching = [i for i in region_indices
                        if chunks[i]["kind"] == "observations"
                        and _source_filter(question, chunks[i])
                        and (period is None or any(period_matches(p, period)
                                                   for p in chunks[i]["periods"]))]
            if not matching and hh_requested:
                matching = [i for i in region_indices if chunks[i]["kind"] == "coverage"]
            if matching:
                slots.append(set(matching))
    if methodology:
        common = {i for i, row in enumerate(chunks) if row["kind"] == "methodology"}
        if common:
            slots.append(common)
    return slots


class SearchIndex:
    def __init__(self, path: Path, model_dir: Path, config_path: Path, scope="all", device="auto"):
        import faiss

        self.cfg = Config.load(config_path)
        self.model_dir = model_dir
        self.device = device
        self.encoder = None
        self.manifest = read_json(path / "manifest.json")
        for name, expected in self.manifest["output_sha256"].items():
            if digest(path / name) != expected:
                raise ValueError(f"Изменён индекс: {name}")
        if self.manifest["config_sha256"] != digest(config_path):
            raise ValueError("Конфигурация отличается от использованной для индекса")
        all_chunks = read_jsonl(path / "chunks.jsonl")
        lexical = read_jsonl(path / "lexical.jsonl")
        if [row["id"] for row in all_chunks] != [row["id"] for row in lexical]:
            raise ValueError("Векторное и лексическое соответствие нарушено")
        if scope not in ("all", "validation"):
            raise ValueError("Неизвестная область поиска")
        positions = [i for i, row in enumerate(all_chunks)
                     if scope == "all" or row["split"] != "test"]
        self.chunks = [all_chunks[i] for i in positions]
        if not self.chunks:
            raise ValueError("Пустая область поиска")
        self.regions = {row["region"]: row["region_name"] for row in self.chunks if row["region_name"]}
        self.bm25 = BM25Okapi([lexical[i]["tokens"] for i in positions])
        full = faiss.deserialize_index(np.fromfile(path / "dense.faiss", dtype=np.uint8))
        if full.ntotal != len(all_chunks) or full.d != self.cfg.embedding.dim:
            raise ValueError("Векторы и идентификаторы фрагментов расходятся")
        if len(positions) == len(all_chunks):
            self.dense = full
        else:
            self.dense = faiss.IndexFlatIP(full.d)
            vectors = full.reconstruct_n(0, full.ntotal)[positions]
            self.dense.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def embed_queries(self, questions):
        if self.encoder is None:
            if model_signature(self.model_dir) != self.manifest["model_sha256"]:
                raise ValueError("Веса модели отличаются от использованных при индексации")
            if tokenizer_signature(self.model_dir) != self.manifest["tokenizer_sha256"]:
                raise ValueError("Токенизатор модели отличается от индекса")
            self.encoder = E5Encoder(self.model_dir, self.cfg, self.device)
        return self.encoder.encode(questions, self.cfg.embedding.query_prefix)

    def ranks(self, question, vector):
        lexical_scores = self.bm25.get_scores(tokenize_lexical(question))
        lexical_rank = np.argsort(-lexical_scores, kind="stable").tolist()
        dense_scores = np.zeros(len(self.chunks), dtype=np.float32)
        dense_rank = []
        if vector is not None:
            scores, indices = self.dense.search(np.ascontiguousarray(vector.reshape(1, -1)),
                                                len(self.chunks))
            dense_scores[indices[0]] = scores[0]
            dense_rank = np.argsort(-dense_scores, kind="stable").tolist()
        return lexical_rank, dense_rank, lexical_scores, dense_scores

    def search(self, question, method, k, ranked):
        if method not in METHODS or not 1 <= k <= len(self.chunks):
            raise ValueError("Неподдерживаемый метод или значение k")
        lexical, dense, lexical_scores, dense_scores = ranked
        if method == "bm25":
            order, scores = lexical, lexical_scores
        elif method == "dense":
            order, scores = dense, dense_scores
        else:
            depth = max(self.cfg.retrieval.top_k, k)
            kappa = self.cfg.retrieval.rrf_kappa
            order, scores = fusion(lexical, dense, depth, kappa)
            if method == "metadata_hybrid":
                slots = metadata_slots(question, self.chunks, self.regions)
                if slots:
                    orders = []
                    for slot in slots:
                        rank, local_scores = fusion([i for i in lexical if i in slot],
                                                    [i for i in dense if i in slot], depth, kappa)
                        orders.append(rank)
                        scores.update(local_scores)
                    # Сначала по одному кандидату из каждой явно заданной группы.
                    scoped = [i for group in zip_longest(*orders) for i in group if i is not None]
                    order = list(dict.fromkeys(scoped + order))
        return [{"rank": rank, "score": float(scores[index]), **self.chunks[index]}
                for rank, index in enumerate(order[:k], 1)]

    def query(self, question, method, k):
        if method == "all":
            raise ValueError("Для отдельного запроса выберите один метод")
        vector = None if method == "bm25" else self.embed_queries([question])[0]
        return self.search(question, method, k, self.ranks(question, vector))

