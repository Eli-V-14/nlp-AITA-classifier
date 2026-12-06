# Example system outputs (classifier + BART explainer)

Real end-to-end outputs from `model/serve.py` / `model/explain.py`, using the
256-token classifier (`out/model/`) and the BART explanation generator
(`out/explainer/`). The classifier predicts the verdict + confidence; the
generator writes the argument for that predicted verdict.

## Example 1

**Post:** AITA for refusing to give up my paid-for airplane seat so a family could sit together? I booked and paid extra for a window seat months ago. At boarding a mom asked me to move to a middle seat in the back so her kids could sit together. I said no.

**Predicted verdict:** NTA  (NTA 0.809 / YTA 0.191)

**Generated explanation:**

> Not the asshole. You booked and paid extra for a window seat. If you don't want to give up your seat, don't.

## Example 2

**Post:** AITA for telling my sister her cooking was terrible in front of her guests at a dinner she spent all day preparing? Everyone went quiet and she started crying and left the room.

**Predicted verdict:** YTA  (NTA 0.115 / YTA 0.885)

**Generated explanation:**

> You're the asshole.

> Everyone went quiet and she started crying and left the room

You're an asshole for telling your sister her cooking was terrible in front of her guests at a dinner she spent all day preparing?

## Example 3

**Post:** WIBTA if I skipped my best friend's destination wedding because I genuinely cannot afford the $3000 trip right now? I told her I can't come and she's furious and says I'm ruining her big day.

**Predicted verdict:** YTA  (NTA 0.357 / YTA 0.643)

**Generated explanation:**

> If you can’t afford the trip, then you can skip the destination wedding. It’s not like you’re ruining her big day.

## Example 4

**Post:** AITA for grounding my 16 year old for a month and taking her phone because she got a B on one test? She studies hard and this was her first B all year.

**Predicted verdict:** YTA  (NTA 0.040 / YTA 0.960)

**Generated explanation:**

> for grounding your 16 year old for a month and taking her phone because she got a B on one test? She studies hard and this was her first B all year.

## Example 5

**Post:** AITA for not inviting my in-laws to Thanksgiving after they repeatedly insulted my cooking and my parenting last year and never apologized?

**Predicted verdict:** NTA  (NTA 0.905 / YTA 0.095)

**Generated explanation:**

> You're not an asshole for not inviting them to Thanksgiving, but you're an asshole if you don't invite them.

---

_Note: this reflects how the r/AmItheAsshole community would likely vote, not an objective or moral judgement of the situation._
