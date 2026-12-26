"""BART (abstractive) and LSA (extractive) summarization."""
from functools import lru_cache
import nltk
from nltk.tokenize import sent_tokenize
from sumy.nlp.stemmers import Stemmer
from sumy.nlp.tokenizers import Tokenizer
from sumy.parsers.plaintext import PlaintextParser
from sumy.summarizers.lsa import LsaSummarizer
from sumy.utils import get_stop_words

MODEL = "sshleifer/distilbart-cnn-12-6"
CHUNK_TOKENS = 900  # safely below BART's 1024 limit


@lru_cache(maxsize=1)
def load_bart():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL), AutoModelForSeq2SeqLM.from_pretrained(MODEL).eval()


def chunk_text(text, tokenizer, limit=CHUNK_TOKENS):
    """Group whole sentences into chunks; split only a sentence longer than the limit."""
    chunks, current, size = [], [], 0
    for sentence in sent_tokenize(text):
        ids = tokenizer.encode(sentence, add_special_tokens=False)
        parts = [(sentence, len(ids))]
        if len(ids) > limit:
            parts = [(tokenizer.decode(ids[i:i + limit]), len(ids[i:i + limit]))
                     for i in range(0, len(ids), limit)]
        for part, n in parts:
            if current and size + n > limit:
                chunks.append(" ".join(current))
                current, size = [], 0
            current.append(part)
            size += n + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


def generate(text, max_len):
    import torch
    tokenizer, model = load_bart()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
    words = inputs["input_ids"].shape[1]
    max_len = min(max_len, max(30, words // 2))  # never longer than the input warrants
    with torch.inference_mode():
        out = model.generate(**inputs, max_length=max_len, min_length=min(20, max_len // 2),
                             num_beams=4, no_repeat_ngram_size=3, early_stopping=True)
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()


def bart_summary(text):
    tokenizer, _ = load_bart()
    chunks = chunk_text(text, tokenizer)
    while len(chunks) > 1:  # each pass shrinks the text, so this ends
        text = " ".join(generate(c, 130) for c in chunks)
        chunks = chunk_text(text, tokenizer)
    final = generate(chunks[0], 90)
    return " ".join(sent_tokenize(final)[:3])


def lsa_summary(text, count=3):
    sentences = sent_tokenize(text)
    if len(sentences) <= count:
        return " ".join(sentences)
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    lsa = LsaSummarizer(Stemmer("english"))
    lsa.stop_words = get_stop_words("english")
    return " ".join(str(s) for s in lsa(parser.document, count))
