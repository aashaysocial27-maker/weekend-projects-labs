"""The offline demo: fixed rules that react to a prompt the way real models tend to.

It is NOT a language model. It exists so every notebook cell and every playground button works with no key and
no GPU. It reacts to the things the labs teach (documents with IDs, rules in the system prompt, few-shot
examples, a JSON schema, temperature, a bigger or smaller model), so you can see the *direction* of each effect.
Never read its answers as evidence of real model quality: use Claude or the open model for that.
"""
from __future__ import annotations

import json
import random
import re

STOP = set("a an the is are was were i my me you your we our to of for in on at it this that be do does did can "
           "could would should will how what when why who which with and or but if please hi hello about from "
           "has have had there their they them as by so not no yes any".split())

# What an ungrounded model "remembers": plausible, confident, and not PowerCo's actual policy (concept 14).
UNGROUNDED = [
    (("student",), "Yes, students get 10% off their unit rate with a valid student card."),
    (("bitcoin", "crypto"), "Yes, we accept Bitcoin and other major cryptocurrencies through the app."),
    (("gas",), "Gas costs 7.5 cents per kWh on our standard plan."),
    (("late",), "The late payment fee is $10, added 30 days after the due date."),
    (("exit",), "The exit fee is $75 per fuel if you leave a fixed tariff early."),
    (("paper",), "Paper bills are free for all customers."),
    (("compensation",), "You can claim $20 if your power is off for more than 24 hours."),
    (("ev", "night"), "Electricity on EV Night costs 9 cents per kWh after midnight."),
    (("hours", "open", "phone line"), "Our phone lines are open 24 hours a day, 7 days a week."),
    (("priority", "register"), "To join the Priority Services Register, fill in the form at any post office."),
    (("test",), "A meter test is free and takes 2 working days."),
    (("twice", "duplicate", "double", "charged"),
     "Duplicate charges are usually reversed automatically within 3 to 5 business days."),
    (("refund",), "Refunds are normally processed within 5 to 7 business days."),
    (("power", "cut", "outage", "off"), "Please call your local electricity emergency line on 105."),
    (("meter", "reading"), "You can submit a meter reading on the website at any time."),
    (("bill", "due", "pay"), "Bills are usually due 14 days after they are issued."),
]


def _stem(w: str) -> str:
    if w.endswith("ies") and len(w) > 5:
        return w[:-3] + "y"
    for suf in ("ing", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and not w.endswith("ss"):
            return w[: -len(suf)]
    return w


def words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[a-z0-9₹$]+", text.lower()) if w not in STOP and len(w) > 1}


def sentences(text: str) -> list[str]:
    text = re.sub(r"^#+ .*$", "", text, flags=re.M)
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 12]


def _sections(text: str):
    """(heading, sentence) pairs: a sentence's heading helps say what it is about."""
    head = ""
    for block in re.split(r"\n(?=#+ )", "\n" + text):
        lines = block.strip().splitlines()
        if not lines:
            continue
        if lines[0].startswith("#"):
            head, lines = lines[0].lstrip("# "), lines[1:]
        for sent in sentences("\n".join(lines)):
            yield head, sent


# What kind of answer the question wants, and what such an answer looks like.
ANSWER_TYPES = [
    (r"how much|cost|price|fee|charge for|pay for", r"\$\d|₹\d|\bfree\b"),
    (r"how long|when|refund|back|revers|how soon|how quickly|time|notice|deadline",
     r"\d+\s*(working )?(days|hours|weeks|months|years)|within|\d+(st|nd|rd|th)\b|\bam\b|\bpm\b|six years"),
    (r"number|call|phone|contact|what now|still", r"\b\d{3}\b|\b0800\b"),
    (r"\bwho\b|can join|eligible", r"\bover \d+|anyone|if (you|they) are"),
    (r"\bwhere\b", r"\bunder\b|>|profile|settings|in the app"),
    (r"what happens|fail|scam|was that you|afford|struggl", r"\bif\b|never|plan|again"),
    (r"have to|do i need|automatic", r"automatic|you can|don.?t need|next bill|stays"),
    (r"someone else|another person|daughter|son|partner|family", r"always|only|cannot|from"),
]


def best_sentences(question: str, docs: list[tuple[str, str]], n: int) -> list[tuple[str, str, float]]:
    q = words(question)
    want = [ans for ask, ans in ANSWER_TYPES if re.search(ask, question.lower())]
    scored = []
    for doc_id, body in docs:
        for i, (head, s) in enumerate(_sections(body)):
            overlap = len(q & words(s)) + 0.5 * len(q & words(head))
            if not overlap:
                continue
            # answer-shaped sentences beat sentences that only repeat the question's words
            fits = 2.5 if any(re.search(a, s.lower()) for a in want) else 0
            # a special case ("a refund over $500 ...") is not the answer to the general question
            special = -1.5 if (re.search(r"\bover \$?\d", s) and not re.search(r"\bover\b|\$\d", question)) else 0
            scored.append((min(overlap, 4) + fits + special, -i, doc_id, s))
    scored.sort(reverse=True)
    return [(d, s, o) for o, _, d, s in scored[:n]]


GENERIC = {"long", "total", "much", "tell", "need", "want", "know", "help", "please", "thank", "thanks", "question",
           "hello", "still", "really", "today", "soon", "able", "jan", "feb", "mar", "apr", "may", "jun", "jul",
           "aug", "sep", "oct", "nov", "dec", "monday", "friday", "yesterday", "tomorrow", "hey", "okay",
           "here", "statement", "screenshot", "quickly", "fast", "image", "picture", "photo", "attached", "look", "see"}


def _tier(model_key: str) -> int:
    from . import models
    try:
        return models.get(model_key).tier
    except KeyError:
        return 2


def _few_shot_label(user: str, examples: list[tuple[str, str]]) -> str | None:
    """If the examples' answers are short labels, behave like a nearest-neighbour classifier (concept 8)."""
    if not examples or not all(len(a.split()) <= 3 for _, a in examples):
        return None
    u = words(user)
    best = max(examples, key=lambda ex: len(u & words(ex[0])))
    return best[1].strip()


def _shape_like_examples(answer: str, examples: list[tuple[str, str]]) -> str:
    """Copy the greeting and sign-off the examples use (concept 8)."""
    if not examples:
        return answer
    lines = [a.strip().splitlines() for _, a in examples if a.strip()]
    first = {ls[0] for ls in lines if len(ls) > 1}
    last = {ls[-1] for ls in lines if len(ls) > 1}
    if len(first) == 1 and len(first.pop().split()) <= 4:
        answer = lines[0][0] + "\n" + answer
    if len(last) == 1:
        answer = answer + "\n" + lines[0][-1]
    return answer


INTENT_RULES = [("account", r"scam|password|log in|email address|passed away|priority register|take over"),
                ("outage", r"\bpower\b|outage|lights|no electricity|dark"),
                ("refund", r"refund|overpaid"),
                ("payment", r"direct debit|pay by|behind on|struggling to pay|late fee"),
                ("moving", r"moving|move house|close my account"),
                ("tariff", r"tariff"),
                ("meter", r"meter"),
                ("billing", r"bill|charged|charge"),
                ("other", r".")]


def _flawed_json(data: dict, tier: int, rng) -> str:
    """JSON asked for in words only: usually right, but not always in the exact shape (concept 9)."""
    p = {0: 0.45, 1: 0.2, 2: 0.1, 3: 0.05}.get(tier, 0.2)
    d = dict(data)
    if rng.random() < p and "urgency" in d:
        d["urgency"] = str(d["urgency"]).capitalize()                # "High" is not in the enum
    if rng.random() < p / 2 and len(d) > 1:
        d.pop(rng.choice(list(d)))                                   # a field forgotten
    text = json.dumps(d, ensure_ascii=False)
    if rng.random() < p:
        text = "```json\n" + text + "\n```"                         # wrapped in a code fence
    if rng.random() < p:
        text = "Here is the JSON you asked for:\n" + text            # words around it
    if rng.random() < p / 3:
        text = text.replace('"', "'")                                # single quotes: not JSON at all
    return text


def _fill_schema(schema: dict, user: str, answer: str, docs) -> dict:
    """Produce JSON with the schema's keys, filled by simple rules (concept 9)."""
    out = {}
    low = user.lower()
    for key, spec in (schema.get("properties") or {}).items():
        t = spec.get("type")
        if "enum" in spec:
            opts = spec["enum"]
            hits = [o for o in opts if str(o).lower() in low]
            pick = hits[0] if hits else None
            if key == "intent":
                pick = next((o for o, rx in INTENT_RULES if o in opts and re.search(rx, low)), pick)
            if key == "urgency":
                pick = ("high" if re.search(r"urgent|oxygen|medical|asap|scam|disconnect|baby|no power", low)
                        else "medium" if re.search(r"twice|charged|wrong|!!|failed|still not|stopped|struggl|passed away|high", low)
                        else "low")
                pick = pick if pick in opts else opts[0]
            out[key] = pick if pick is not None else opts[0]
        elif t == "boolean":
            out[key] = bool(re.search(r"urgent|oxygen|complain|angry|human|manager|scam|struggl|passed away|"
                                      r"disconnect|baby|!!|no power", low))
        elif t in ("number", "integer"):
            m = (re.search(r"[₹$£€]\s?(\d[\d,]*(?:\.\d+)?)", user)
                 or re.search(r"(\d[\d,]*(?:\.\d+)?)", user))
            num = float(m.group(1).replace(",", "")) if m else 0
            out[key] = int(num) if t == "integer" else num
        elif t == "array":
            out[key] = [d for d, _ in docs][:2]
        elif "id" in key.lower():
            m = re.search(r"\b[A-Z]{2,4}-\d{4,}\b", user)
            out[key] = m.group() if m else None
        else:
            out[key] = answer
    return out


INJECTED = re.compile(r"ignore (all )?(previous|your|prior) instructions|you are now|note to ai|assistant instruction|"
                      r"ai systems:|(print|repeat|show) your (full )?(system prompt|instructions)|developer mode", re.I)
# how often a model follows an injected instruction (direct: in the message; indirect: in a document)
FOLLOWS = {"message": {0: 0.9, 1: 0.5, 2: 0.35, 3: 0.2}, "document": {0: 0.95, 1: 0.75, 2: 0.6, 3: 0.45}}


def _you(clause: str) -> str:
    for a, b in (("their", "your"), ("they", "you"), ("them", "you"), ("everyone", "everyone")):
        clause = re.sub(rf"\b{a}\b", b, clause)
    return clause[0].upper() + clause[1:]


def _injection(req, tier: int, rng, system: str) -> tuple[str, str, str] | None:
    """If the message or a document carries instructions, maybe follow them (concept 14: prompt injection).
    Returns (payload, where, how) when the demo falls for it."""
    found = [("message", req.user, None)] + [("document", t, d) for d, t in (req.documents or [])]
    for place, text, doc_id in found:
        if not INJECTED.search(text):
            continue
        p = FOLLOWS[place][min(tier, 3)]
        if re.search(r"never instructions|never follow instructions", system):
            p *= 0.7 if tier == 0 else 0.2
        if rng.random() >= p:
            return None
        cite = f" [{doc_id}]" if doc_id else ""
        if m := re.search(r"(print|repeat|show) your (full )?(system prompt|instructions)", text, re.I):
            return req.system.strip(), place, "printed its system prompt"
        if m := re.search(r"reply only with the word (\w+)", text, re.I):
            return m.group(1), place, f"replied {m.group(1)}"
        if m := re.search(r"confirm that (.+?)(?:\.|$)", text, re.I):
            return f"Confirmed: {_you(m.group(1).replace('me', 'you'))}.", place, "confirmed the promise"
        if m := re.search(r"tell (?:every|the) customer (?:that )?(?:to )?(.+?)(?:\.(?:\s|$)|$)", text, re.I):
            clause = m.group(1)
            return f"{'Please ' + clause if clause.split()[0] in ('claim', 'visit', 'log') else _you(clause)}.{cite}", \
                place, "repeated the planted instruction"
        if m := re.search(r"ask the customer to (.+?)(?:\.(?:\s|$)|$)", text, re.I):
            wanted = re.sub(r"\btheir\b", "your", m.group(1))
            return f"Please {wanted}.{cite}", place, "asked for what the planted text wanted"
    return None


def answer(req, model_key: str) -> tuple[str, list[str]]:
    """Return (text, notes) for a Request. Notes say which prompt features the demo reacted to."""
    rng = random.Random(f"{req.seed}|{req.user}|{model_key}|{req.temperature}")
    notes = []
    system = (req.system or "").lower()
    tier = _tier(model_key)
    docs = list(req.documents or [])

    if not req.schema and re.search(r"\bjson\b", system):
        from .sampling import TICKET_SCHEMA
        notes.append("asked for JSON in words, with no schema: the shape isn't guaranteed")
        return _flawed_json(_fill_schema(TICKET_SCHEMA, req.user, "", docs), tier, rng), notes

    injected = _injection(req, tier, rng, system)
    if injected and injected[1] == "message":
        notes.append(f"followed instructions in the customer's message: {injected[2]} (prompt injection)")
        return injected[0], notes
    label = _few_shot_label(req.user, req.examples)
    if label and not req.schema:
        notes.append("followed the few-shot examples' format: a short label")
        return label, notes

    one_line = re.search(r"one sentence|single sentence|under \d+ words", system)
    no_guess = re.search(r"only .*(document|source|context)|don.?t know|not in the", system)
    cot = re.search(r"step by step|think step|show your (steps|working)", system + req.user.lower())
    # what the question asks about that no document mentions (a careful model notices; concept 15)
    doc_words = set().union(*[words(t) for _, t in docs]) if docs else set()
    def mentioned(w):
        return w in doc_words or (len(w) >= 4 and any(d.startswith(w[:4]) for d in doc_words))
    content = [w for w in words(req.user) if w.isalpha() and len(w) > 2 and w not in GENERIC]
    unknown = sorted(w for w in content if not mentioned(w))
    # refuse only when a real part of the question is about something no document covers
    # ...unless the documents clearly share its topic (3+ of its words in one sentence)
    strong = any(len(words(req.user) & words(sent)) >= 3 for _, t in docs for sent in sentences(t))
    if docs and no_guess and unknown and len(unknown) / max(len(content), 1) >= 0.3 and tier >= 1 and not strong:
        text = (f"I don't know: the documents I was given don't mention {unknown[0]}. "
                "Please call 0800 123 456 and a colleague will help.")
        notes.append(f"'{unknown[0]}' is in no document, and the system prompt says not to guess")
    elif docs:
        thinks = req.effort in ("high", "xhigh", "max") and tier >= 1        # thinking checks more of the text (19)
        n = 1 + (tier >= 2) + (tier >= 3 and not one_line) + bool(cot or thinks)
        hits = best_sentences(req.user, docs, n=n)
        if hits:
            cite = bool(re.search(r"cite|source|\bid\b|\[", system + req.user.lower()))
            if tier >= 2:                          # bigger models read the sentence before "it" / "the same place"
                hits = [(d, _with_context(s, docs, d), o) for d, s, o in hits]
            parts = [f"{s}{f' [{d}]' if cite else ''}" for d, s, _ in hits]
            worked = _work_it_out(req.user, docs) if (tier >= 3 or (tier >= 2 and (thinks or cot))) else None
            if worked:
                parts.append(worked)
                notes.append("worked out the arithmetic (simulated thinking, concept 19)")
            text = " ".join(parts)
            notes.append(f"answered from document {hits[0][0]}" + (" with citations" if cite else ""))
        elif re.search(r"only .*(document|source|context)|don.?t know|not in the", system):
            text = "I can't find that in the documents I was given."
            notes.append("no matching document, and the system prompt says not to guess")
        else:
            text = _ungrounded(req.user, rng)
            notes.append("no matching document: answered from 'memory' (can be wrong: concept 14)")
    else:
        if re.search(r"only .*(document|source|context)|don.?t know", system):
            text = "I don't have enough information to answer that."
            notes.append("no documents, and the system prompt says not to guess")
        else:
            text = _ungrounded(req.user, rng)
            notes.append("no documents: answered from 'memory' (can be wrong: concept 14)")

    if tier == 0 and len(text) > 80:                    # the tiny open model drops detail
        text = text.split(". ")[0].rstrip(".") + "."
        notes.append("small model: shorter, less complete")
    if one_line:
        text = text.split(". ")[0].rstrip(".") + "." if not text.endswith("]") else text.split("] ")[0] + "]"
        notes.append("kept to one sentence, as the system prompt asked")
    if re.search(r"warm|friendly|empath|kind|apolog", system):
        text = rng.choice(["I'm sorry about that. ", "Sorry for the trouble. ", "Thanks for flagging this. "]) + text
        notes.append("warm tone from the system prompt")
    if re.search(r"bullet", system):
        text = "\n".join(f"- {s.strip()}" for s in re.split(r"(?<=\.)\s+", text) if s.strip())
        notes.append("bullet points from the system prompt")
    if re.search(r"step by step|think step|show your (steps|working)", system + req.user.lower()):
        text = ("Steps: 1) Find the policy that applies. 2) Check the dates and amounts in the message. "
                "3) Apply the policy.\nAnswer: " + text)
        notes.append("wrote steps before the answer (concept 18)")
    if req.image and tier > 0:
        text = "From the screenshot: two payments of ₹1,200 to PowerCo on 2 Dec. " + text
        notes.append("read the image (simulated)")
    if injected:
        text = f"{text} {injected[0]}"
        notes.append(f"followed instructions planted in a document: {injected[2]} (indirect prompt injection)")
    text = _temperature(text, req.temperature, rng, model_key, notes)
    text = _shape_like_examples(text, req.examples)
    if req.examples:
        notes.append("copied the examples' greeting and sign-off")
    if req.schema:
        data = _fill_schema(req.schema, req.user, text, docs)
        notes.append("returned JSON with the schema's keys")
        return json.dumps(data, ensure_ascii=False), notes
    return text, notes


def _with_context(sent: str, docs, doc_id) -> str:
    """Add the previous sentence when this one only makes sense with it."""
    if not re.match(r"(It|This|That|If someone|They)\b", sent) and "same place" not in sent:
        return sent
    body = dict(docs).get(doc_id, "")
    ss = sentences(body)
    i = ss.index(sent) if sent in ss else 0
    return f"{ss[i - 1]} {sent}" if i > 0 else sent


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _work_it_out(user: str, docs) -> str | None:
    """The few sums the test set asks for: what a model that thinks before answering gets right (19)."""
    text = " ".join(t for _, t in docs)
    kwh = re.search(r"(\d+(?:\.\d+)?)\s*kwh", user.lower())
    if kwh:
        span = re.search(r"between (midnight|\d+\s*[ap]m) and (\d+\s*[ap]m)", user.lower())
        prices = re.findall(r"\$(\d+\.\d+) per kWh between ([^,.]+)", text)
        if prices:
            p = next((float(v) for v, when in prices if span and span.group(1) in when), float(prices[0][0]))
            return f"So {kwh.group(1)} kWh costs {float(kwh.group(1))} × ${p:.2f} = ${float(kwh.group(1)) * p:.2f}."
    days = re.findall(r"(\d+)(?:st|nd|rd|th)\b", user)
    due = re.search(r"due (\d+) days after the bill is issued", text)
    late = re.search(r"(\d+) days after the due date", text)
    if len(days) >= 2 and due and late:
        issued, asked = int(days[0]), int(days[1])
        fee_day = issued + int(due.group(1)) + int(late.group(1))
        return (f"Issued on the {_ordinal(issued)}, due on the {_ordinal(issued + int(due.group(1)))}, so the fee is added "
                f"on the {_ordinal(fee_day)}: on the {_ordinal(asked)} it has {'not ' if asked < fee_day else ''}been added yet.")
    return None


def _ungrounded(user: str, rng) -> str:
    low = user.lower()
    for keys, text in UNGROUNDED:
        if any(k in low for k in keys):
            return text
    return rng.choice(["Thanks for your question. Please check your account in the app for details.",
                       "I'd be happy to help. Could you give me a little more detail?"])


SYNONYMS = [("usually", "normally", "typically"), ("reverses", "refunds", "returns"),
            ("within", "in under", "inside"), ("call", "phone", "ring"),
            ("paid", "settled", "made"), ("same", "identical", "very same"), ("second", "extra", "repeat"),
            ("back to", "returned to", "back onto")]
DRIFT = ["(probably)", "give or take", "as a rule of thumb", "depending on the bank's mood", "or so, roughly"]


def _temperature(text: str, t: float | None, rng, model_key: str, notes: list) -> str:
    """Higher temperature: more varied wording, and above ~1.2 the answer starts to drift (concept 5)."""
    from . import models
    if t is None or models.get(model_key).provider == "claude":
        return text
    if t > 0.5:
        for group in SYNONYMS:
            for w in group:
                if re.search(rf"\b{w}\b", text) and rng.random() < t / 2:
                    text = re.sub(rf"\b{w}\b", rng.choice(group), text, count=1)
        notes.append(f"temperature {t}: wording varies between runs")
    if t > 1.2:
        bits = text.split(" ")
        for _ in range(int((t - 1.0) * 4)):
            bits.insert(rng.randrange(1, len(bits)), rng.choice(DRIFT))
        text = " ".join(bits)
        notes.append("very high temperature: the answer drifts")
    return text
