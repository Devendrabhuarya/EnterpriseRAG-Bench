import re

STOP = set("a an the of to in on for and or is are was were be been what which who whom how when where why "
           "does do did this that these those it its with by as at from new default can will should "
           "i we you they our your their there".split())


def _stem(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def tokenize(s):
    """Splits snake_case / camelCase / kebab-case (max_file_size -> max file size), drops stopwords,
    light plural stemming. Shared by BM25 and the offline hash embedder."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s)
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]
