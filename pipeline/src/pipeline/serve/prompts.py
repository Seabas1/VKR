"""Формирование контекста и обратимое сопоставление цитат."""

from __future__ import annotations

import re

REFUSAL = "В документах ответа нет"
BLOCK = re.compile(r"(?m)^\[([^\]\n]+)\]\n")
CITATION = re.compile(r"\[([SС]?\d+|doc-[a-f0-9]+|method-\d+|coverage-[\w-]+)\]", re.IGNORECASE)


def oracle_blocks(context):
    matches = list(BLOCK.finditer(context))
    if not matches and context.strip():
        raise ValueError("Эталонный контекст не размечен идентификаторами источников")
    return [(match.group(1), context[match.end():matches[i + 1].start()
                                    if i + 1 < len(matches) else len(context)].strip())
            for i, match in enumerate(matches)]


def retrieved_blocks(hits):
    return [(hit["doc_id"], hit["index_text"]) for hit in hits]


def messages_for(question, blocks, plan, mode="rag"):
    aliases = {}
    reverse = {}
    context = []
    for doc_id, text in blocks:
        if doc_id not in reverse:
            alias = f"S{len(reverse) + 1}"
            reverse[doc_id] = alias
            aliases[alias] = doc_id
        context.append(f"[{reverse[doc_id]}]\n{text}")
    if mode == "base":
        if blocks:
            raise ValueError("В Base не должны передаваться документы")
        system = plan["base_prompt"].strip()
        user = f"Вопрос: {question}"
    else:
        system = plan["grounded_prompt"].strip()
        user = "Документы:\n" + "\n\n".join(context) + f"\n\nВопрос: {question}"
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}], aliases


def alias_answer(answer, aliases):
    reverse = {value: key for key, value in aliases.items()}

    def replace(match):
        source = match.group(1)
        if source not in reverse:
            raise ValueError(f"Эталон ссылается на отсутствующий документ {source}")
        return f"[{reverse[source]}]"

    return CITATION.sub(replace, answer)


def resolve_answer(answer, aliases):
    citations = []
    unknown = []

    def replace(match):
        raw = match.group(1)
        alias = f"S{raw}" if raw.isdigit() else raw.upper().replace("С", "S")
        source = aliases.get(alias)
        if source is None and raw in aliases.values():
            source = raw
        if source is None:
            unknown.append(raw)
            return match.group(0)
        citations.append(source)
        return f"[{source}]"

    resolved = CITATION.sub(replace, answer)
    return resolved, list(dict.fromkeys(citations)), list(dict.fromkeys(unknown))


def prompt_ids(tokenizer, messages):
    rendered = tokenizer.apply_chat_template(messages, tokenize=False,
                                            add_generation_prompt=True,
                                            enable_thinking=False)
    result = tokenizer.encode(rendered, add_special_tokens=False)
    if not result or any(not isinstance(token, int) for token in result):
        raise ValueError("Шаблон чата не преобразован в числовые идентификаторы токенов")
    return result


def fit_context(tokenizer, question, blocks, plan, mode):
    blocks = list(blocks)
    dropped = []
    budget = plan["context_tokens"] - plan["max_new_tokens"]
    while True:
        messages, aliases = messages_for(question, blocks, plan, mode)
        count = len(prompt_ids(tokenizer, messages))
        if count <= budget:
            return messages, aliases, blocks, dropped, count
        if not blocks:
            raise ValueError("Вопрос превышает контекстный бюджет модели")
        if mode == "oracle":
            raise ValueError("Эталонный контекст не помещается целиком")
        dropped.append(blocks.pop()[0])

