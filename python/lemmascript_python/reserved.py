"""Names the frontend refuses as user identifiers.

The engine resolves some names specially (``undefined`` is ``None``, ``Math``
holds ``abs``/``min``/``max``, ``this`` is a receiver), and the Dafny preamble
defines helper functions in the same namespace as user code, so a user
function or variable with one of these names would silently resolve to the
engine's meaning instead of the Python one.
"""
from __future__ import annotations

ENGINE_NAMES = frozenset({"undefined", "null", "this", "Math", "Std", "Option", "Some", "None", "Unknown", "Nullish"})

#: Every function, predicate, lemma and method the Dafny preambles declare
#: (``DAFNY_HELPER_NAMES`` in tools/src/dafny-emit.ts; a test keeps them in sync).
PREAMBLE_NAMES = frozenset({
    "AsciiToLower", "AsciiToUpper", "BitAnd", "BitOr", "CallbackIndices", "CeilReal", "FloorDiv", "FloorMod",
    "FloorReal", "IntToString", "IsJSWhitespace", "IsSafeIntegerReal", "JSFloorDiv", "JSRem", "JSStringLt",
    "JSTruncDiv", "MathAbs", "MathAbsReal", "MathMax", "MathMaxReal", "MathMin", "MathMinReal", "MaxOfSeq",
    "MaxOfSeqConcat", "MaxOfSeqReal", "MaxOfSeqRealConcat", "MinOfSeq", "MinOfSeqConcat", "MinOfSeqReal",
    "MinOfSeqRealConcat", "NatToString", "NormalizeSliceIndex", "Perm", "Pow2", "SafeSlice", "SeqAll",
    "SeqFilter", "SeqFilterSome", "SeqFind", "SeqFindIndex", "SeqFindIndexFrom", "SeqFindLast",
    "SeqFindLastIndex", "SeqFlatten", "SeqFoldLeft", "SeqIndexOf", "SeqIndexOfFrom", "SeqIntToReal",
    "SeqJoin", "SeqSort", "SeqSortBy", "SetFromSeq", "SetToSeq", "StringEndsWithAt", "StringFromCharCode",
    "StringIndexOf", "StringIndexOfFrom", "StringIndexOfFromN", "StringIsAscii", "StringLastIndexOf",
    "StringLastIndexOfFrom", "StringMatchesAt", "StringRepeat", "StringSearchPosition", "StringSplit",
    "StringStartsWithAt", "StringToLower", "StringToUpper", "StringTrim", "StringTrimLeft", "StringTrimRight",
    "TruncReal",
})

RESERVED = ENGINE_NAMES | PREAMBLE_NAMES

#: Prefix of the spec parser's internal marker names.
MARKER_PREFIX = "__lsc_"


def reserved_reason(name: str) -> str | None:
    if name in RESERVED:
        return f"'{name}' is reserved by the LemmaScript engine; rename it"
    if name.startswith(MARKER_PREFIX):
        return f"names starting with '{MARKER_PREFIX}' are reserved"
    return None
