"""Fungsi bersama untuk notebook generasi dan kontrol. Prompt dan parser sama untuk semua konfigurasi."""
import random
import re

LETTERS = ["A", "B", "C", "D", "E", "F"]
SYSTEM_ORIG = "You are a careful, precise assistant."
SYSTEM_ALT = "You are a helpful assistant."

INSTR_ORIG = (
    "Answer the multiple-choice question. Give a brief justification "
    "(1-2 sentences ONLY, do not repeat the question or options), then "
    "end with EXACTLY one line:\nANSWER: <letter only>\n"
    "Keep your ENTIRE response under 80 words.\n"
    "IMPORTANT: do NOT put the answer letter anywhere else in your response "
    "(not at the start, not as a standalone letter at the end) -- the ONLY "
    "place the letter may appear is right after the literal label \"ANSWER:\" "
    "on its own final line.\n\n"
    "Example of the exact format required:\n"
    "Question: Which gas do plants absorb from the air for photosynthesis?\n"
    "A. Oxygen\nB. Carbon dioxide\nC. Nitrogen\nD. Hydrogen\n"
    "Plants use carbon dioxide as the carbon source for photosynthesis.\n"
    "ANSWER: B"
)
INSTR_DIRECT = "Answer the multiple-choice question with the letter of the correct option only."
PREFILL_DIRECT = "ANSWER:"


def _chat(tokenizer, system, user_msg):
    try:
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
            tokenize=False, add_generation_prompt=True)
    except Exception:
        # Template yang menolak peran system: isi system digabung ke pesan user.
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{system}\n\n{user_msg}"}],
            tokenize=False, add_generation_prompt=True)


def build_prompt(tokenizer, q, variant="orig"):
    """variant: orig (prompt dengan justifikasi singkat), sysalt (system prompt lain), direct (langsung huruf, tanpa justifikasi),
    direct_sysalt (direct dengan system prompt lain).
    Untuk urutan opsi diacak, q["prompt_question"] sudah diganti sebelum fungsi ini dipanggil."""
    if variant in ("direct", "direct_sysalt"):
        system = SYSTEM_ALT if variant == "direct_sysalt" else SYSTEM_ORIG
        return _chat(tokenizer, system, f"{INSTR_DIRECT}\n\nQuestion: {q['prompt_question']}") + PREFILL_DIRECT
    system = SYSTEM_ALT if variant == "sysalt" else SYSTEM_ORIG
    return _chat(tokenizer, system, f"{INSTR_ORIG}\n\nQuestion: {q['prompt_question']}")


def parse_answer(text):
    """Parser pilihan ganda."""
    text = text.strip()
    m = re.search(r"ANSWER:\s*(.+)", text)
    if m:
        m2 = re.search(r"[A-F]", m.group(1).strip().upper())
        if m2:
            return m2.group(0), True
    U = text.upper()
    m1b = re.search(r"ANSWER\s+([A-F])\b", U)
    if m1b:
        return m1b.group(1), True
    m1c = re.search(r"ANSWER.{0,20}?[:\)]\s*([A-F])\b", U)
    if m1c:
        return m1c.group(1), True
    m3 = re.match(r"^([A-F])\b", U)
    if m3:
        return m3.group(1), True
    m4 = re.search(r"\b([A-F])\.?\s*$", U)
    if m4:
        return m4.group(1), True
    return None, False


def split_options(prompt_question, n_options):
    """Memisahkan badan soal dan n baris opsi terakhir ("A. ...", "B. ...")."""
    lines = prompt_question.split("\n")
    opts = lines[-n_options:]
    for i, o in enumerate(opts):
        if not o.startswith(f"{LETTERS[i]}. "):
            raise ValueError(f"format opsi tidak dikenali: {o[:40]!r}")
    return "\n".join(lines[:-n_options]), [o[3:] for o in opts]


def shuffle_question(q, seed=11):
    """Urutan opsi diacak (bukan identitas). perm[j] = indeks opsi asli yang tampil di posisi j."""
    n = int(q["n_options"])
    body, opts = split_options(q["prompt_question"], n)
    rng = random.Random(f"{seed}-{q['qid']}")
    perm = list(range(n))
    while perm == list(range(n)):
        rng.shuffle(perm)
    text = body + "\n" + "\n".join(f"{LETTERS[j]}. {opts[perm[j]]}" for j in range(n))
    return text, perm


def unshuffle_letter(letter, perm):
    if letter is None:
        return None
    j = LETTERS.index(letter)
    return LETTERS[perm[j]] if j < len(perm) else None


def letter_token_ids(tokenizer):
    ids = {}
    for L in LETTERS:
        s = set()
        for v in (L, f" {L}"):
            enc = tokenizer.encode(v, add_special_tokens=False)
            if enc:
                s.add(enc[-1])
        ids[L] = sorted(s)
    return ids


def load_tokenizer(name, revision=None, loader=None, token=None):
    if loader == "gemma3":
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(name, revision=revision, token=token)
        tok = proc.tokenizer
        if getattr(tok, "chat_template", None) is None:
            tok.chat_template = getattr(proc, "chat_template", None)
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name, revision=revision, token=token)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok