"""Conservative, deterministic Japanese utterance-act and cue analysis."""
from __future__ import annotations

from dataclasses import dataclass
import re

from rag.transcript_normalizer import SentenceSpan


@dataclass(frozen=True, slots=True)
class UtteranceAnalysis:
    segment_id: str
    start: int
    end: int
    text: str
    labels: tuple[str, ...]
    cues: tuple[str, ...]


_PATTERNS = (
    ("question", re.compile(r"[?？]|(?:ですか|ますか|でしょうか|ませんか|ないか)$")),
    ("proposal", re.compile(r"(?:提案|案として|してはどう|いかがでしょう|しましょう|したいと思います)")),
    ("decision", re.compile(r"(?:決定|決まり|とする|ことにします|ことになりました|実施します|採用します)")),
    ("action_request", re.compile(r"(?:してください|お願いします|担当願います|対応願います|提出してください)")),
    ("correction", re.compile(r"(?:ではなく|じゃなくて|というより|訂正します|正しくは|ではなくて)")),
    ("negation", re.compile(r"(?:ない|ません|不要|禁止|できません|しない|なく|ぬ)[。！？!?]*$")),
    ("condition", re.compile(r"(?:場合|とき|際|ならば|なら|れば|たら|に応じて|を条件に)")),
    ("contrast", re.compile(r"(?:しかし|ただし|一方で|ところが|反対に|ではなく)")),
    ("uncertainty", re.compile(r"(?:かもしれません|可能性があります|と思います|でしょう|未定|不明|検討中)")),
)
_CUE_PATTERNS = (
    ("explicit_correction", re.compile(r"訂正|正しくは|言い直")),
    ("self_repair", re.compile(r"ではなく|じゃなくて|というより")),
    ("negative_scope", re.compile(r"ない|ません|不要|禁止|できません|しない|なく|ぬ")),
    ("conditional_scope", re.compile(r"場合|とき|際|なら|れば|たら|条件")),
)


def analyze_utterances(sentences: tuple[SentenceSpan, ...]) -> tuple[UtteranceAnalysis, ...]:
    """Attach only surface-cue labels. No owner, intent, or consensus is inferred."""
    results = []
    for sentence in sentences:
        labels = tuple(name for name, pattern in _PATTERNS if pattern.search(sentence.text))
        cues = tuple(name for name, pattern in _CUE_PATTERNS if pattern.search(sentence.text))
        if not labels:
            labels = ("statement",)
        results.append(UtteranceAnalysis(
            segment_id=sentence.segment_id, start=sentence.start, end=sentence.end,
            text=sentence.text, labels=labels, cues=cues,
        ))
    return tuple(results)
