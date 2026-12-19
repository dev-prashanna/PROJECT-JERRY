"""Fast local reaction to a completed user utterance, before reply generation.

The reply model can later choose any supported expression with richer context.
This bounded pass covers clear conversational cues without adding a network call.
"""
from __future__ import annotations

import re

from .performance import expression


_CUES = (
    ('crying', r'😭|\b(?:crying|sob(?:bing)?|in tears|can.t stop crying)\b', .85, 0.),
    ('surprised', r'😮|😲|🤯|\b(?:shocking|shocked|unbelievable|no way|you won.t believe|guess what|can.t believe it|wow)\b', .8, 0.),
    ('angry', r'😡|🤬|\b(?:angry|furious|enraged|hate this|hate you|you are stupid|you.re stupid|terrible|awful|this sucks|(?:this|that|it) (?:is|was) bad)\b', .8, 0.),
    ('annoyed', r'🙄|😒|\b(?:annoyed|annoying|irritated|frustrated|fed up|bothering me)\b', .65, 0.),
    ('sad', r'😢|😞|\b(?:sad|heartbroken|devastated|i failed|i lost|died|passed away|bad news|something bad happened|i feel bad|not happy|miss you)\b', .7, 0.),
    ('excited', r'🤩|🎉|\b(?:excited|thrilled|amazing news|i got promoted|i won|we won|can.t wait|hooray|congratulations)\b', .85, 0.),
    ('affectionate', r'❤|❤️|🥰|😍|\b(?:love you|adore you|i love this|you.re lovely|you are lovely|i care about you)\b', .7, .45),
    ('shy', r'😳|☺️|\b(?:shy|embarrassed|blushing|bashful|flustered)\b', .65, .6),
    ('sleepy', r'😴|🥱|\b(?:sleepy|drowsy|exhausted|so tired|good night|bedtime|need some sleep)\b', .55, 0.),
    ('confused', r'🤔|😕|\b(?:confused|puzzled|don.t understand|doesn.t make sense|makes no sense|lost here|what do you mean)\b', .65, 0.),
    ('thinking', r'\b(?:let me think|i wonder|i.m wondering|considering|thinking about|what if|how should)\b', .55, 0.),
    ('happy', r'😊|😄|🙂|\b(?:happy|glad|delighted|good news|great news|i feel good|thank you|thanks|that.s great|that is great|well done|(?:this|that|it|something) (?:is|was) good)\b', .7, 0.),
)


def reaction_to_user(text: str):
    """Return a short phone pose for every nonempty utterance, including neutral."""
    text = (text or '').strip().lower()
    if not text:
        return None
    # Questions about an emotion are usually requests for an explanation.
    if re.match(r'^(?:what|why|how|can|could|would|should|is|are|do|does|did)\b', text):
        return expression('thinking', .5)
    if re.search(r'\b(?:not|never|isn.t|aren.t|wasn.t) (?:very |really )?(?:angry|sad|excited|sleepy|shocked)\b', text):
        return expression('neutral', .4)
    for emotion, pattern, intensity, blush in _CUES:
        if re.search(pattern, text):
            return expression(emotion, intensity, blush)
    return expression('neutral', .4)
