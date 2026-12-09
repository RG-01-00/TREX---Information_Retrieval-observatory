import re
from typing import List, Set

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

try:
    STOP_WORDS: Set[str] = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    STOP_WORDS = set(stopwords.words("english"))

STEMMER = PorterStemmer()
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def preprocess(text: str) -> List[str]:
    tokens = TOKEN_PATTERN.findall(text.lower())
    return [STEMMER.stem(tok) for tok in tokens if tok not in STOP_WORDS]
