import re
from decimal import Decimal, localcontext
from fractions import Fraction

ANSWER_MARKER = re.compile(r"відповідь\s*:?", re.IGNORECASE)
NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")
MIXED_NUMBER = re.compile(r"(-?)(\d+)\s+(\d+)/(\d+)")
DECIMAL_IN_TEXT = re.compile(r"\d,\d")


def clean_text(text):
    text = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
    text = text.replace("−", "-").replace("–", "-")
    text = re.sub(r"[*$\\]", "", text)
    text = re.sub(r"(?<=\d)[ \u00a0\u2009\u202f](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=\d)[,.](?=\d)", ".", text)
    text = re.sub(r"(?<=\d)\s*/\s*(?=\d)", "/", text)
    return text


def parse_number(text):
    match = NUMBER.search(text)
    if not match:
        return None
    mixed = MIXED_NUMBER.match(text, match.start())
    try:
        if mixed:
            sign, whole, num, den = mixed.groups()
            value = int(whole) + Fraction(int(num), int(den))
            return -value if sign else value
        return Fraction(match.group())
    except (ValueError, ZeroDivisionError):
        return None


def extract_answer(completion):
    text = clean_text(completion)
    markers = list(ANSWER_MARKER.finditer(text))
    if markers:
        value = parse_number(text[markers[-1].end():])
        if value is not None:
            return value
    numbers = NUMBER.findall(text)
    return parse_number(numbers[-1]) if numbers else None


def is_terminating(value):
    den = value.denominator
    for p in (2, 5):
        while den % p == 0:
            den //= p
    return den == 1


def format_answer(value, statement):
    if value is None:
        return "0"
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    if DECIMAL_IN_TEXT.search(statement) and is_terminating(value):
        with localcontext() as ctx:
            ctx.prec = 50
            decimal = Decimal(value.numerator) / Decimal(value.denominator)
        return format(decimal.normalize(), "f")
    return f"{value.numerator}/{value.denominator}"


def program_answer(output, statement):
    value = parse_number(clean_text(output)) if output else None
    if value is None:
        return None
    return format_answer(value.limit_denominator(10**6), statement)
