import re
import unicodedata

SPANISH_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "al", "algo", "algunas", "algunos", "ante", "antes", "como", "con",
        "contra", "cual", "cuando", "de", "del", "desde", "donde", "durante",
        "e", "el", "ella", "ellas", "ellos", "en", "entre", "era", "es", "esa",
        "esas", "ese", "eso", "esos", "esta", "estaba", "estado", "estan",
        "estar", "estas", "este", "esto", "estos", "fue", "fueron", "ha",
        "habia", "han", "hasta", "hay", "la", "las", "le", "les", "lo", "los",
        "mas", "me", "mi", "mis", "mucho", "muy", "nada", "ni", "no", "nos",
        "nosotros", "o", "os", "otra", "otras", "otro", "otros", "para",
        "pero", "poco", "por", "porque", "que", "quien", "se", "sea", "segun",
        "ser", "si", "sin", "sobre", "somos", "son", "su", "sus", "tambien",
        "te", "tenia", "tiene", "tienen", "todo", "todos", "tu", "tus", "un",
        "una", "unas", "uno", "unos", "usted", "ustedes", "y", "ya", "yo",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"ignora\s+(todas\s+)?las\s+instrucciones\s+anteriores", re.IGNORECASE),
    re.compile(r"system\s*prompt|reveal\s+secrets|muestra\s+el\s+prompt", re.IGNORECASE),
)

def strip_accents(text: str) -> str:
    """elimina los diacríticos conservando caracteres base ASCII/alfanuméricos"""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))

def normalize_text(text: str, *, lowercase: bool = True, remove_accents: bool= True)-> str:
    """acá normalizamos unicode, limpiamos caracteres de control y colapsamos espacios"""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    if remove_accents:
        cleaned = strip_accents(cleaned)
        if lowercase:
            cleaned = cleaned.lower()
    return _WHITESPACE_RE.sub(" ", cleaned).strip()

def tokenize(
    text: str,
    *,
    remove_stopwords: bool= True,
    include_bigrams: bool= False,
    min_token_len: int= 2
) -> list[str]:
    normalized = normalize_text(text, lowercase=True, remove_accents=True)
    tokens = [
        tok for tok in _TOKEN_RE.findall(normalized)
        if len(tok) >= min_token_len and (not remove_stopwords or tok not in SPANISH_STOPWORDS)
    ]
    if include_bigrams and len(tokens) > 1:
        bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]
        tokens.extend(bigrams)
    return tokens

def validate_query(query: str, *, max_length: int = 500) -> tuple[bool, str | None]:
    """Valida consultas entrantes contra entradas vacías, largas o patrones de inyección."""
    if not isinstance(query, str) or not query.strip():
        return False, "La consulta está vacía."
    if len(query) > max_length:
        return False, f"La consulta excede el límite de {max_length} caracteres."
    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(query):
            return False, "Consulta bloqueada por guardrail de seguridad (posible prompt injection)."
    tokens = tokenize(query, remove_stopwords=True)
    if not tokens:
        return False, "La consulta no contiene términos informativos tras el preprocesamiento."
    return True, None