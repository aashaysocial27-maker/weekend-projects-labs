"""Lab 7 · Improve & customise: quantization (25), LoRA (23), QLoRA (24), distillation (26).

    from llmlab import customise
    q, scale = customise.quantize(w, bits=4)              # store weights in fewer bits
    customise.lora_params(4096, 4096, r=8)                # what LoRA trains instead of the whole matrix
    customise.finetune_memory_gb(7e9, "qlora")            # will it fit on one GPU?
    customise.distill("sonnet")                           # a big model teaches a tiny one
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict

import numpy as np

from . import models


# ------------------------------------------------------------------ quantization (25)
def quantize(w: np.ndarray, bits: int, group_size: int | None = None):
    """Symmetric quantization: integers in [-(2^(bits-1)-1), 2^(bits-1)-1] and one scale per group of weights
    (per tensor if group_size is None). Returns (q, scales)."""
    levels = 2 ** (bits - 1) - 1
    flat = w.reshape(-1, group_size) if group_size else w.reshape(1, -1)
    scales = np.abs(flat).max(axis=1, keepdims=True) / levels
    scales[scales == 0] = 1.0
    q = np.clip(np.round(flat / scales), -levels, levels).astype(np.int8)
    return q, scales


def dequantize(q: np.ndarray, scales: np.ndarray, shape) -> np.ndarray:
    return (q.astype(np.float32) * scales).reshape(shape)


def quant_error(w: np.ndarray, bits: int, group_size: int | None = None) -> float:
    """Average error relative to the average weight size."""
    q, s = quantize(w, bits, group_size)
    return float(np.abs(dequantize(q, s, w.shape) - w).mean() / np.abs(w).mean())


def model_memory_gb(params: float, bits: float) -> float:
    """Memory to hold the weights alone."""
    return params * bits / 8 / 1e9


def quantized_decoder_agreement(bits: int, group_size: int | None = 32, prompts: int = 300, seed: int = 0) -> float:
    """Quantize every weight of the tiny transformer (Lab 4): the share of prompts where it picks the same next
    token as with full-precision weights."""
    from .inside import TinyDecoder
    full, small = TinyDecoder(seed=seed), TinyDecoder(seed=seed)
    def qd(w):
        gs = group_size if group_size and w.size % group_size == 0 else None
        q, s = quantize(w, bits, gs)
        return dequantize(q, s, w.shape)
    small.emb, small.head = qd(small.emb), qd(small.head)
    small.L = [{k: qd(v) for k, v in layer.items()} for layer in small.L]
    rng = np.random.default_rng(seed)
    same = 0
    for _ in range(prompts):
        p = rng.integers(0, full.vocab, 12).tolist()
        same += int(np.argmax(full.forward(p)) == np.argmax(small.forward(p)))
    return same / prompts


def open_model_layer():
    """One real weight matrix from the open model (as numpy), if it's loaded; else None."""
    from . import providers
    if not providers.open_model_ready():
        return None
    m = providers._OPEN["model"]
    try:
        return m.model.layers[0].mlp.down_proj.weight.detach().float().cpu().numpy()
    except Exception:
        return None


# ------------------------------------------------------------------ LoRA and QLoRA (23, 24)
def lora_params(d_in: int, d_out: int, r: int) -> int:
    """LoRA trains A (r x d_in) and B (d_out x r) instead of the d_out x d_in matrix."""
    return r * (d_in + d_out)


# A 7B model of the common shape (32 layers, 4096 wide, 11008-wide feed-forward): which matrices exist per layer
SEVEN_B = dict(layers=32, matrices={"q": (4096, 4096), "k": (4096, 4096), "v": (4096, 4096), "o": (4096, 4096),
                                     "gate": (4096, 11008), "up": (4096, 11008), "down": (11008, 4096)})


def lora_total(r: int, targets=("q", "v"), shape=SEVEN_B) -> int:
    return shape["layers"] * sum(lora_params(*shape["matrices"][t], r) for t in targets)


BYTES = {"full": 16, "lora": 2, "qlora": 0.5}   # per base parameter: full = 16-bit weights + grads + Adam (2+2+12)


def finetune_memory_gb(params: float, method: str, trainable: float = 0) -> float:
    """Rough GPU memory to fine-tune (weights and optimizer only; activations add more).

    full:  every weight trained: 16-bit weights and gradients, 32-bit Adam state and master copy (16 bytes/param).
    lora:  base frozen in 16-bit (2 bytes/param) + the small trainable part at 16 bytes/param.
    qlora: base frozen in 4-bit (0.5 bytes/param) + the trainable part.
    """
    base = params * BYTES[method]
    extra = 0 if method == "full" else trainable * 16
    return (base + extra) / 1e9


GPUS = [("Colab T4", 16), ("RTX 4090", 24), ("A100 40GB", 40), ("A100/H100 80GB", 80)]


def train_lora(rank: int, steps: int = 400, d: int = 64, true_rank: int = 4, seed: int = 0, lr: float = 0.05):
    """LoRA on a toy layer in numpy. A frozen layer W0 must learn a new behaviour W0 + delta, where delta has rank
    `true_rank`. Only A (rank x d) and B (d x rank) train. Returns (losses, trainable parameters)."""
    r = np.random.default_rng(seed)
    W0 = r.normal(0, 1 / np.sqrt(d), (d, d))
    delta = r.normal(0, 1, (d, true_rank)) @ r.normal(0, 1, (true_rank, d)) / d
    X = r.normal(0, 1, (512, d))
    Y = X @ (W0 + delta).T
    A = r.normal(0, 0.01, (rank, d))
    B = np.zeros((d, rank))                        # B starts at 0, so training starts exactly from the base model
    losses = []
    for _ in range(steps):
        pred = X @ (W0 + B @ A).T
        err = pred - Y
        losses.append(float((err ** 2).mean()))
        g = 2 * err.T @ X / err.size               # gradient with respect to the full weight change
        gB, gA = g @ A.T, B.T @ g
        B -= lr * gB * d
        A -= lr * gA * d
    return losses, rank * 2 * d


# ------------------------------------------------------------------ distillation (26)
TEMPLATES = {
    "outage": ["my power is off since {t}", "no electricity in my flat since {t}", "the lights went out on our street",
               "power cut again in {p}, when is it back?", "is there an outage in {p} right now?"],
    "billing": ["why is my bill so high this month?", "I was charged twice for my {m} bill",
                "my bill says estimated, is that right?", "I got a bill for a flat I left in {m}"],
    "payment": ["can I pay by bank transfer?", "my direct debit failed in {m}", "I can't pay my bill this month",
                "how do I change the card I pay with?"],
    "refund": ["when do I get my refund?", "I overpaid by ${n}, please refund it", "refund still not in my bank",
               "can my refund go to a different account?"],
    "meter": ["how do I send a meter reading?", "my smart meter display is blank", "meter reading on my bill is wrong",
              "can someone check my meter in {p}?"],
    "tariff": ["can I switch to the Green Saver tariff?", "what is the exit fee on Fixed 12?",
               "do you have a cheaper tariff?", "how does EV Night pricing work?"],
    "moving": ["I'm moving house on the {d}th", "please close my account, I'm moving to {p}",
               "we moved out in {m}, final bill please"],
    "account": ["I forgot my password", "how do I change my email address?", "someone called asking for my card details",
                "I need to add my partner to the account"],
    "other": ["thanks for the quick help!", "your app keeps crashing", "do you sponsor local events in {p}?"],
}


def synthetic_tickets(n: int = 160, seed: int = 0) -> list[str]:
    """Unlabelled practice messages for the teacher to label (labels are deliberately thrown away)."""
    rng = random.Random(seed)
    fill = dict(t=["6am", "last night", "yesterday", "this morning"], p=["Northside", "the East region", "Leeds Road"],
                m=["November", "October", "March"], n=["40", "120", "650"], d=["3", "20", "28"])
    out = []
    for i in range(n):
        intent = list(TEMPLATES)[i % len(TEMPLATES)]
        t = rng.choice(TEMPLATES[intent])
        out.append(re.sub(r"\{(\w)\}", lambda m: rng.choice(fill[m.group(1)]), t))
    rng.shuffle(out)
    return out


class NaiveBayes:
    """A tiny student model: counts which words go with which label. Trains in milliseconds, runs for free."""

    def fit(self, texts, labels):
        from .sim import words
        self.labels = sorted(set(labels))
        self.prior = Counter(labels)
        self.counts = defaultdict(Counter)
        for t, y in zip(texts, labels):
            self.counts[y].update(words(t))
        self.vocab = set().union(*self.counts.values())
        return self

    def predict(self, text):
        from .sim import words
        best, best_s = None, -math.inf
        for y in self.labels:
            total = sum(self.counts[y].values()) + len(self.vocab)
            s = math.log(self.prior[y]) + sum(math.log((self.counts[y][w] + 1) / total) for w in words(text))
            if s > best_s:
                best, best_s = y, s
        return best

    @property
    def size(self) -> int:
        return sum(len(c) for c in self.counts.values()) + len(self.labels)


def teacher_label(texts, model_key: str, session=None):
    """The big model labels each message (structured output: intent only). Returns (labels, cost, providers)."""
    from . import providers
    from .sampling import INTENTS
    schema = {"type": "object", "properties": {"intent": {"type": "string", "enum": INTENTS}},
              "required": ["intent"], "additionalProperties": False}
    labels, cost, who = [], 0.0, set()
    for t in texts:
        r = providers.run(model_key, providers.Request(user=t, system="Label the PowerCo support message's intent.",
                                                       schema=schema, max_tokens=200), session)
        labels.append((r.data or {}).get("intent", "other"))
        cost += r.cost_usd
        who.add(r.provider)
    return labels, cost, sorted(who)


def distill(teacher: str = "sonnet", n_train: int = 160, session=None) -> dict:
    """Teacher labels practice messages; the student learns from those labels; both are scored on the 30 real
    tickets with human labels."""
    from .sampling import tickets
    train = synthetic_tickets(n_train)
    t_labels, t_cost, who = teacher_label(train, teacher, session)
    student = NaiveBayes().fit(train, t_labels)
    test = tickets()
    gold = [t["label"]["intent"] for t in test]
    teacher_test, test_cost, _ = teacher_label([t["text"] for t in test], teacher, session)
    student_test = [student.predict(t["text"]) for t in test]
    n = len(test)
    return {"teacher": teacher, "teacher_accuracy": sum(a == b for a, b in zip(teacher_test, gold)) / n,
            "student_accuracy": sum(a == b for a, b in zip(student_test, gold)) / n,
            "agreement": sum(a == b for a, b in zip(teacher_test, student_test)) / n,
            "labelling_cost": t_cost, "teacher_cost_per_ticket": test_cost / n, "student_size": student.size,
            "providers": who, "student": student,
            "rows": [{"ticket": t["text"], "human": g, "teacher": a, "student": b}
                     for t, g, a, b in zip(test, gold, teacher_test, student_test)]}


# ------------------------------------------------------------------ optional: real LoRA on the open model (GPU)
STYLE_PAIRS = [
    ("When is my bill due?", "Hi there,\nYour bill is due 14 days after it is issued [bills-explained].\n— PowerCo Support"),
    ("How long does a refund take?", "Hi there,\nA refund takes up to 10 working days [refunds].\n— PowerCo Support"),
    ("What number do I call for a power cut?", "Hi there,\nCall 105 for a power cut [power-cuts].\n— PowerCo Support"),
    ("How much is the late fee?", "Hi there,\nThe late payment fee is $5 [paying-your-bill].\n— PowerCo Support"),
    ("Can I get a paper bill?", "Hi there,\nYes, paper bills cost $2 a month [bills-explained].\n— PowerCo Support"),
    ("I was charged twice.", "Hi there,\nWe reverse duplicate charges within 5 working days [duplicate-payments].\n— PowerCo Support"),
]


def real_lora_demo(steps: int = 60, r: int = 8, question: str = "What is the exit fee on Fixed 12?") -> dict:
    """Fine-tune the small open model's attention with LoRA on six house-style answers (needs a GPU, torch and
    peft: `pip install peft`). Returns the answer before and after, and the trainable share. Takes 1-2 minutes on
    a T4."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from . import tokens
    if not torch.cuda.is_available():
        raise RuntimeError("needs a GPU runtime (Colab: Runtime > Change runtime type > T4 GPU)")
    mid = tokens.OPEN_TOKENIZER_ID
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float32).to("cuda")

    def ask(m):
        text = tok.apply_chat_template([{"role": "user", "content": question}], add_generation_prompt=True,
                                       tokenize=False)
        enc = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = m.generate(**enc, max_new_tokens=60, do_sample=False)
        return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    before = ask(model)
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, target_modules=["q_proj", "v_proj"],
                                             lora_dropout=0.0, task_type="CAUSAL_LM"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    texts = [tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                                     tokenize=False) for q, a in STYLE_PAIRS]
    batch = tok(texts, return_tensors="pt", padding=True).to("cuda")
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    model.train()
    losses = []
    for _ in range(steps):
        loss = model(**batch, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss))
    model.eval()
    return {"before": before, "after": ask(model), "trainable": trainable, "total": total,
            "trainable_share": trainable / total, "first_loss": losses[0], "last_loss": losses[-1]}
