"""The formula grammar shared by the Finance Toolkit docstrings and the
jeroenbouma.com docs renderer (assets/python/docs.py).

Every bullet under "The formula is as follows:" is one line of this grammar.
check_formula_line(line) returns the reasons a line fails (empty when it passes).
No dependencies; copy this file unchanged.

Grammar
-------
line      := ["- "] ["where "] equation [" if " condition]
equation  := expr REL expr                 one top-level relation
condition := expr REL expr
REL       := "=" | "<" | ">" | "<=" | ">=" | "!="
expr      := ["+" | "-"] term (("+" | "-") term)*
term      := power (("*" | "/") power)*
power     := unary ["^" unary]
unary     := ("-" | "+") unary | primary
primary   := NUMBER | CODE | call | atom | "(" expr ")"
CODE      := "`" argument name "`"           e.g. `window`, rendered as code
call      := FUNC "(" args ")"             no space before "("
           | "sum(" IDENT "=" expr ".." expr "," expr ")"   (also prod)
atom      := name [subscript] [lag] ["'"]
           | SYMBOL "(" args ")"            an operator named in a "where" line, e.g. H(Q1)
name      := WORD (" " WORD)*              a run of words is one name
subscript := "_" (ALNUM+ | "{" ALNUM ("," | "+" | "-" | ALNUM)* "}")
lag       := "(t)" | "(t" ("+" | "-") (DIGITS | IDENT) ")"   renders X_{t-k}

- ASCII only.
- WORD is a Greek name (alpha ... Omega), a single letter, an acronym of
  capitals (ATR, EBIT), or a Title Case word (Gross, Profit). Lowercase words
  of three or more letters are prose and fail, except Greek names and the
  CONNECTORS between two capitalised words of a name (EV to EBITDA).
- A word that ends in digits (I2, Q1, SMA50) fails: write I_2, Q_1, SMA_50.
- FUNC is one of FUNCTIONS below; any other lowercase name before "(" fails.
- Units, clamps, smoothing steps, "and" between equations and every other
  condition in words go in the Notes, never in the line.
"""

import re

FUNCTIONS = {
    "sum",
    "prod",
    "max",
    "min",
    "ln",
    "log",
    "exp",
    "sqrt",
    "abs",
    "sign",
    "floor",
    "ceil",
    "sin",
    "cos",
    "tan",
    "arctan",
    "mean",
    "var",
    "std",
    "cov",
    "corr",
    "E",
    "P",
    "argmax",
    "argmin",
    "hat",
    "bar",
    "tilde",
}
GREEK = {
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "pi",
    "rho",
    "sigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
    "ell",
    "Gamma",
    "Delta",
    "Theta",
    "Lambda",
    "Xi",
    "Pi",
    "Sigma",
    "Upsilon",
    "Phi",
    "Psi",
    "Omega",
}
RELATIONS = ("<=", ">=", "!=", "=", "<", ">")
# small words allowed inside a name between two capitalised words (EV to EBITDA, Return on Equity)
CONNECTORS = {
    "to",
    "of",
    "on",
    "per",
    "in",
    "and",
    "from",
    "for",
    "the",
    "at",
    "by",
    "over",
}

_TOKEN = re.compile(
    r"""
    (?P<space>\s+)
  | (?P<number>\d+(?:\.\d+)?(?:e-?\d+)?)
  | (?P<code>`[A-Za-z_][A-Za-z0-9_]*`)
  | (?P<word>[A-Za-z][A-Za-z0-9]*)
  | (?P<range>\.\.)
  | (?P<rel><=|>=|!=|=|<|>)
  | (?P<op>[-+*/^(),'_{}])
""",
    re.VERBOSE,
)
_LAG = re.compile(r"\(t(?:[+-](?:\d+|[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)?))?\)")


_HINTS = {
    ":": "a label with ':' is not part of the grammar: write Name = expression",
    "|": "|x| is not part of the grammar: write abs(x)",
    "[": "square brackets are not part of the grammar: use ( ) or a subscript _{...}",
    "%": "'%' is not part of the grammar: write the fraction (0.05)",
    ";": "one equation per line: split at the ';' into separate bullets",
}


class _Fail(Exception):
    pass


def _tokenize(text):
    tokens, pos = [], 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise _Fail(
                _HINTS.get(
                    text[pos], f"character {text[pos]!r} is not part of the grammar"
                )
            )
        kind = m.lastgroup
        if kind != "space":
            # remember whether a space came right before, for "f(" vs "f ("
            tokens.append((kind, m.group(), pos, pos > 0 and text[pos - 1] == " "))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, text):
        self.text = text
        self.toks = _tokenize(text)
        self.i = 0
        self.problems = []

    def peek(self, k=0):
        j = self.i + k
        return (
            self.toks[j] if j < len(self.toks) else (None, None, len(self.text), False)
        )

    def take(self, value=None):
        tok = self.peek()
        if tok[0] is None:
            raise _Fail("the line ends too early")
        if value is not None and tok[1] != value:
            raise _Fail(f"expected {value!r} at {self.text[tok[2]:tok[2] + 12]!r}")
        self.i += 1
        return tok

    def expr(self):
        if self.peek()[1] in ("+", "-"):
            self.take()
        self.term()
        while self.peek()[1] in ("+", "-"):
            self.take()
            self.term()

    def term(self):
        self.power()
        while self.peek()[1] in ("*", "/"):
            self.take()
            self.power()

    def power(self):
        self.unary()
        if self.peek()[1] == "^":
            self.take()
            self.unary()

    def unary(self):
        if self.peek()[1] in ("+", "-"):
            self.take()
            self.unary()
        else:
            self.primary()

    def primary(self):
        kind, value, pos, _ = self.peek()
        if kind in ("number", "code"):
            self.take()
        elif value == "(":
            self.take()
            self.expr()
            self.take(")")
        elif kind == "word":
            self.atom()
        elif kind is None:
            raise _Fail("the line ends too early")
        else:
            raise _Fail(f"unexpected {value!r} at {self.text[pos:pos + 12]!r}")

    def word(self):
        _, w, pos, _ = self.take()
        if re.fullmatch(r"[A-Za-z]+\d+", w) and w not in FUNCTIONS:
            # the replacement is built outside the f-string: a backslash in one needs Python 3.12
            suggestion = re.sub(r"(\d+)$", r"_\1", w)
            self.problems.append(
                f"{w!r}: write the subscript with an underscore ({suggestion})"
            )
        elif w in GREEK or w in FUNCTIONS or len(w) == 1 or w[0].isupper():
            pass
        elif w == "if":
            raise _Fail("'if' can only appear once, after the equation")
        else:
            self.problems.append(f"{w!r} is prose: move it to the Notes")
        return w

    def args(self):
        self.expr()
        while self.peek()[1] == ",":
            self.take()
            self.expr()

    def atom(self):
        first = self.word()
        words = [first]
        # a run of words is one name (Gross Profit, Dominant Cycle Period)
        while self.peek()[0] == "word" and self.peek()[3]:
            nxt, after = self.peek(), self.peek(1)
            if (
                nxt[1] in CONNECTORS
                and after[0] == "word"
                and after[3]
                and after[1][0].isupper()
            ):
                self.take()
                words.append(nxt[1])
                continue
            words.append(self.word())
        if self.peek()[1] == "_":
            self.subscript()
        nxt = self.peek()
        if nxt[1] == "(" and not nxt[3]:
            rest = self.text[nxt[2] :]
            lag = _LAG.match(rest.replace(" ", "")) if rest.startswith("(t") else None
            if lag and rest.startswith(lag.group()):
                end = nxt[2] + len(lag.group())
                while self.peek()[2] < end:
                    self.take()
            elif len(words) == 1 and first in ("sum", "prod") and self._has_range():
                self.take("(")
                self.take()  # the index
                self.take("=")
                self.expr()
                self.take("..")
                self.expr()
                self.take(",")
                self.expr()
                self.take(")")
            else:
                if (
                    len(words) == 1
                    and first[0].islower()
                    and first not in FUNCTIONS
                    and first not in GREEK
                    and len(first) > 1
                ):
                    self.problems.append(
                        f"{first}(...) is not a known function: use one of the list or name it in a 'where' line"
                    )
                self.take("(")
                self.args()
                self.take(")")
        elif nxt[1] == "(" and len(words) == 1 and first in FUNCTIONS:
            self.problems.append(f"no space between {first!r} and '('")
        if self.peek()[1] == "'":
            self.take()

    def _has_range(self):
        depth, j = 0, self.i
        while j < len(self.toks):
            v = self.toks[j][1]
            depth += v == "("
            depth -= v == ")"
            if v == ".." and depth == 1:
                return True
            if depth == 0 and j > self.i:
                return False
            j += 1
        return False

    def subscript(self):
        self.take("_")
        if self.peek()[1] == "{":
            self.take()
            while self.peek()[1] not in ("}", None):
                kind, value, pos, _ = self.take()
                if kind not in ("word", "number") and value not in (",", "+", "-"):
                    raise _Fail(f"{value!r} inside a subscript")
            self.take("}")
        elif self.peek()[0] in ("word", "number") and not self.peek()[3]:
            self.take()
        else:
            raise _Fail("'_' must be followed by the subscript")

    def relation_side(self, what):
        self.expr()
        kind, value, pos, _ = self.peek()
        if kind != "rel":
            raise _Fail(
                f"{what} needs a relation (=, <, >, <=, >=, !=)"
                if kind is None
                else f"unexpected {value!r} at {self.text[pos:pos + 12]!r}"
            )
        self.take()
        self.expr()


def _split_top_level(text, sep):
    depth = 0
    for m in re.finditer(re.escape(sep), text):
        depth = text[: m.start()].count("(") - text[: m.start()].count(")")
        if depth == 0:
            return text[: m.start()], text[m.end() :]
    return text, None


def check_formula_line(line: str) -> list[str]:
    """The reasons a formula line breaks the grammar; empty when it passes."""
    text = line.strip()
    if text.startswith("- "):
        text = text[2:].strip()
    text = text.rstrip(".").rstrip()
    if not text:
        return ["empty formula line"]
    bad = sorted({c for c in text if ord(c) > 127})
    if bad:
        return [
            f"non-ASCII characters {''.join(bad)!r}: write Greek as names (sigma), sums as sum(i=1..N, x), powers as ^2, subscripts as _t"
        ]
    if text.startswith("where "):
        text = text[6:]
    equation, condition = _split_top_level(text, " if ")
    problems = []
    for part, what in ((equation, "the equation"), (condition, "the condition")):
        if part is None:
            continue
        try:
            parser = _Parser(part)
        except _Fail as exc:
            problems.append(str(exc))
            continue
        try:
            parser.relation_side(what)
            kind, value, pos, _ = parser.peek()
            if kind == "rel":
                raise _Fail("one relation per line: no chains such as a = b = c")
            if value == ",":
                raise _Fail(
                    "one equation per line: split at the comma into separate bullets"
                )
            if kind == "word":
                raise _Fail(
                    f"{part[pos:]!r} is prose: move it to the Notes, or put each equation in its own bullet"
                )
            if kind is not None:
                raise _Fail(f"unexpected {value!r} at {part[pos:pos + 12]!r}")
        except _Fail as exc:
            parser.problems.append(str(exc))
        problems += parser.problems
    return list(dict.fromkeys(problems))


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        print(arg, "->", check_formula_line(arg) or "ok")
