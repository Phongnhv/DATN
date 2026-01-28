import json
import os
import difflib
import re

# ====== Java-focused tokenization ======

# 1) Multi-character operators (Java). Sort by length (long → short) so longest matches first.
_JAVA_MULTI_OPS = [
    '>>>=', '>>=', '<<=', '>>>',  # shift/assign
    '::', '->', '...',            # method reference, lambda, varargs ellipsis
    '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=',  # assignment operators
    '&&', '||',                   # logical
    '==', '!=', '<=', '>=',       # comparison
    '++', '--', '<<', '>>'        # inc/dec/shift
]
_JAVA_MULTI_OPS.sort(key=len, reverse=True)
_ops_pattern = "|".join(re.escape(op) for op in _JAVA_MULTI_OPS)

# 2) String / text block / char / comments (each treated as a single token)
# - Text block """ ... """ (simplified; read until next """)
# - String "..." with escape support
# - Char literal 'a', '\n', '\u0041', ...
# - Block comment /* ... */ (non-greedy)
# - Line comment // ... (until EOL)
_JAVA_STRING_TEXTBLOCK   = r'"""(?:[^"\\]|\\.|"(?!""))*"""'
_JAVA_STRING_DOUBLE      = r'"(?:\\.|[^"\\])*"'
_JAVA_CHAR_LITERAL       = r"'(?:\\.|[^'\\])'"
_JAVA_COMMENT_BLOCK      = r"/\*[\s\S]*?\*/"
_JAVA_COMMENT_LINE       = r"//[^\r\n]*"

# 3) Java identifier (simplified). Allows ASCII letters + _ $, no Unicode letters here.
_JAVA_IDENTIFIER         = r"[A-Za-z_$][A-Za-z0-9_$]*"

# 4) Java number formats: hex, binary, octal, decimal, underscores, floats, exponent, suffixes
_JAVA_NUMBER = (
    r"(?:0[xX][0-9A-Fa-f](?:_?[0-9A-Fa-f])*)"                 
    r"|(?:0[bB][01](?:_?[01])*)"                              
    r"|(?:0[0-7](?:_?[0-7])*)"                                
    r"|(?:\d(?:_?\d)*)"                                      
    r"(?:\.\d(?:_?\d)*)?"                                     
    r"(?:[eE][+-]?\d(?:_?\d)*)?"                              
    r"(?:[fFdDlL])?"                                          
)

# 5) Newlines / tabs / lone CR
_NEWLINE       = r"\r?\n"
_LONE_CR       = r"\r(?!\n)"
_TAB           = r"\t"

# Multi parentheses/brackets/braces like (( or [[] or {{{
_PAREN_RUNS   = r"[()]{2,}|[\[\]]{2,}|[{}]{2,}"

# 6) Single-character fallback
_SINGLE_CHAR   = r"[^\sA-Za-z0-9_]"

# 7) Combined tokenization rule: textblock → string → char → comments → multi-ops → id → number → newline/tab → single char
_TOKEN_REGEX = re.compile(
    "|".join([
        _JAVA_STRING_TEXTBLOCK,
        _JAVA_STRING_DOUBLE,
        _JAVA_CHAR_LITERAL,
        _JAVA_COMMENT_BLOCK,
        _JAVA_COMMENT_LINE,
        f"(?:{_ops_pattern})",
        _JAVA_IDENTIFIER,
        _JAVA_NUMBER,
        _PAREN_RUNS,
        _NEWLINE,
        _LONE_CR,
        _TAB,
        _SINGLE_CHAR,
    ])
)

def _collapse_empty_pairs(tokens):
    """
    Collapse pairs like '(', whitespace, ')' → '()'
    Same for [], {}.
    """
    out, i, n = [], 0, len(tokens)
    ws = { "\n", "\r", "\r\n", "\t" }
    pairs = {"(":")", "[":"]", "{":"}"}
    while i < n:
        t = tokens[i]
        if t in pairs:
            j = i + 1
            while j < n and tokens[j] in ws:
                j += 1
            if j < n and tokens[j] == pairs[t]:
                out.append(t + pairs[t]) 
                i = j + 1
                continue
        out.append(t); i += 1
    return out

LEFT_BINDERS  = {".", ")", "]", "}", ",", ":"}
RIGHT_BINDERS = {"(", "[", "{", ".", "!", "~"}

CONTROL_FLOW_PAREN = {"if", "for", "while", "switch", "catch", "synchronized"}
_IDENT_RE = re.compile(r"^[A-Za-z_$][A-Za-z0-9_$]*$")

def _is_ident(tok: str) -> bool:
    return _IDENT_RE.match(tok) is not None

def _attach_call_parens(tokens):
    """
    Attach empty call '()' to previous token:
      - foo ()      → foo()
      - foo() ()    → foo()()
      - ) ()        → )()
    Not attached if previous token is a control-flow keyword.
    """
    out = []
    for t in tokens:
        if t == "()" and out:
            prev = out[-1]
            # allowed previous: identifier, ) ] } () . >
            if prev not in CONTROL_FLOW_PAREN and (_is_ident(prev) or prev in {")", "]", "}", "()", ".", ">"}):
                out[-1] = prev + "()"
                continue
        out.append(t)
    return out

# Regex-based cleanup fixes for spacing around punctuation and empty calls
_CALL_AND_PUNCT_FIXES = [
    # ident|)|]|} + space + ()  → ident()
    (re.compile(r'([A-Za-z_$][A-Za-z0-9_$]*|\)|\]|\})\s+\(\)'), r'\1()'),

    # () + space + punctuation  
    (re.compile(r'\(\)\s+([\.\,\)\]\}\;\:])'), r'()\1'),

    # dot + space + ident  → obj.method
    (re.compile(r'\.\s+([A-Za-z_$][A-Za-z0-9_$]*)'), r'.\1'),

    # no space before ) ] } , ; :
    (re.compile(r'\s+([\)\]\}\,\;\:])'), r'\1'),

    # no space after prefix tokens ( [ { . ! ~
    (re.compile(r'([\(\[\{\.!\~])\s+'), r'\1'),
]

def _tighten_calls_and_punct(s: str) -> str:
    for pat, repl in _CALL_AND_PUNCT_FIXES:
        s = pat.sub(repl, s)
    return s

def smart_join_tokens(tokens):
    """
    Minimal & safe Java token joining:
      - No space after: ( [ { . ! ~
      - No space before: . ) ] } , ; :
      - ident + '(' → function call → no space
      - control-flow + '(' → must keep space: if (x)
      - ')[' / '].' / '][' → no space
      - After ',', default one space unless next is closing bracket
      - Keep newline/tab tokens
    """
    out = []
    prev = None

    TIGHT_AFTER_PREFIX  = {"(", "[", "{", ".", "!", "~"}
    TIGHT_BEFORE_SUFFIX = {".", ")", "]", "}", ",", ";", ":"}
    NO_SPACE_AFTER_COMMA_IF_NEXT = {")", "]", "}"}

    for t in tokens:
        # preserve whitespace
        if t in ("\n", "\r\n", "\r", "\t"):
            out.append(t)
            prev = t
            continue

        if not out:
            out.append(t)
            prev = t
            continue

        need_space = True

        if prev in TIGHT_AFTER_PREFIX:
            need_space = False
        if t in TIGHT_BEFORE_SUFFIX:
            need_space = False

        if t == "(" and _is_ident(prev):
            need_space = False

        if t == "(" and prev in CONTROL_FLOW_PAREN:
            need_space = True

        if prev in {"!", "~"}:
            need_space = False

        if prev == ")" and t == "[":
            need_space = False
        if prev == "]" and t in (".", "["):
            need_space = False

        if prev and prev.endswith("()") and t in {".", ",", ")", "]", "}", ";", ":"}:
            need_space = False

        if t == ";":
            need_space = False

        if prev == ",":
            need_space = True
            if t in NO_SPACE_AFTER_COMMA_IF_NEXT:
                need_space = False

        out.append((" " if need_space else "") + t)
        prev = t

    joined = "".join(out)
    return _tighten_calls_and_punct(joined)

def _tokenize_code_to_list(code: str):
    """
    Java tokenizer:
      - Keeps \n, \t, \r
      - Captures multi-operators
      - Strings/text blocks/char/comments are single tokens
      - Java identifiers and numbers included
    """
    if not code:
        return []
    return _TOKEN_REGEX.findall(code)

def _format_span(tag_open: str, tokens: list, tag_close: str) -> str:
    """
    Format diff spans: collapse pairs, attach empty-call parentheses, smart join.
    """
    if not tokens:
        return ""
    tokens = _collapse_empty_pairs(tokens)
    tokens = _attach_call_parens(tokens)
    body = smart_join_tokens(tokens)
    return f"{tag_open} {body} {tag_close}"

def generate_structured_diff(old_code: str, new_code: str) -> str:
    """
    Generate structured diff using token-level sequence matching.
    """
    old_tokens = _tokenize_code_to_list(old_code)
    new_tokens = _tokenize_code_to_list(new_code)

    out_parts = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_tokens, new_tokens).get_opcodes():

        if tag == "equal":
            span = _format_span("<Keep>", old_tokens[i1:i2], "<KeepEnd>")
            if span:
                out_parts.append(span)

        elif tag == "replace":
            old_seq = _collapse_empty_pairs(old_tokens[i1:i2])
            old_seq = _attach_call_parens(old_seq)

            new_seq = _collapse_empty_pairs(new_tokens[j1:j2])
            new_seq = _attach_call_parens(new_seq)

            old_span = smart_join_tokens(old_seq) if old_seq else ""
            new_span = smart_join_tokens(new_seq) if new_seq else ""

            if old_span and new_span:
                out_parts.append(
                    f"<ReplaceOld> {old_span} <ReplaceNew> {new_span} <ReplaceEnd>"
                )
            elif old_span:
                out_parts.append(_format_span("<Del>", old_tokens[i1:i2], "<DelEnd>"))
            elif new_span:
                out_parts.append(_format_span("<Add>", new_tokens[j1:j2], "<AddEnd>"))

        elif tag == "delete":
            span = _format_span("<Del>", old_tokens[i1:i2], "<DelEnd>")
            if span:
                out_parts.append(span)

        elif tag == "insert":
            span = _format_span("<Add>", new_tokens[j1:j2], "<AddEnd>")
            if span:
                out_parts.append(span)

    return " ".join(p for p in out_parts if p).strip()

def process_file(file_path, ast_map, start_id=0, limit=None):
    """
    Read split.json, build structured diff (no AST), and return processed list.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        records = json.load(f)

    if limit is not None:
        records = records[:limit]

    results = []
    for i, rec in enumerate(records):

        label_new = int(rec.get("label", 0))
        orig_id = rec.get("id")

        old_code = rec.get("old_code_raw", "")
        new_code = rec.get("new_code_raw", "")
        structured_diff = generate_structured_diff(old_code, new_code)

        results.append({
            "id": start_id + i,
            "orig_id": orig_id,
            "type": rec.get("comment_type", ""),
            "comment": rec.get("old_comment_raw", ""),
            "code": structured_diff,
            "label": label_new,
        })

    return results, start_id + len(records)

if __name__ == "__main__":
    # 3 folders containing JIT data
    FOLDERS = ["Param", "Return", "Summary"]
    SPLIT_FILES = ["train.json", "valid.json", "test.json"]

    # Storage for merged results
    collected = {
        "train": [],
        "valid": [],
        "test": []
    }

    # === 1) Process all folders and splits ===
    for folder in FOLDERS:
        print(f"=== Processing folder: {folder} ===")

        for split in SPLIT_FILES:
            src_path = os.path.join(folder, split)
            print(f"  → Reading {src_path}")

            split_name = split.replace(".json", "")  # train / valid / test

            processed, _ = process_file(src_path, ast_map=None, start_id=0, limit=None)

            collected[split_name].extend(processed)
            print(f"    Added {len(processed)} records")

    # === 2) Write merged outputs ===
    OUTPUT_NAMES = {
        "train": "orgJIT_CCIBench_train.json",
        "valid": "orgJIT_CCIBench_valid.json",
        "test":  "orgJIT_CCIBench_test.json"
    }

    for split_name, out_file in OUTPUT_NAMES.items():
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(collected[split_name], f, ensure_ascii=False, indent=2)
        print(f"→ Wrote merged {split_name} = {len(collected[split_name])} records → {out_file}")

    # === 3) Load clean test IDs ===
    clean_ids = set()

    for fn in ["validated_ids_1.json", "validated_ids_2.json", "validated_ids_3.json"]:
        with open(fn, "r", encoding="utf-8") as f:
            lst = json.load(f)
            clean_ids.update(lst)
        print(f"Loaded {len(lst)} clean ids from {fn}")

    print(f"Total unique clean test IDs = {len(clean_ids)}")

    # === 4) Extract clean test from merged test set ===
    clean_test_records = [
        rec for rec in collected["test"]
        if rec["orig_id"] in clean_ids
    ]

    with open("orgJIT_CCIBench_cleantest.json", "w", encoding="utf-8") as f:
        json.dump(clean_test_records, f, ensure_ascii=False, indent=2)

    print(f"→ Wrote {len(clean_test_records)} clean test records → orgJIT_CCIBench_cleantest.json")
