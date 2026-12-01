# Milestone 3 — report section drafts

All numbers below come from the files in `eval/results/` (the file is named after each number).

## Problems we hit and how we fixed them

1. **A surname that is also a word or a team.** "driver" matched the 1950s driver Paddy Driver, and "Hill" matched the
   Hill constructor instead of Damon or Graham Hill. Fix: a list of surnames that are ordinary words is skipped, and
   when a name fits both a driver and a team, the one with more race entries wins. Covered by `tests/test_session_live.py`.
2. **The embedding classifier learned the names, not the question type.** Without masking, leave-one-out accuracy on
   the examples was 0.333 (`embedding_thresholds_loo_nomask.txt`): "Hamilton" questions looked alike whatever was asked. Replacing entities with DRIVER, TEAM,
   CIRCUIT, RACE and YEAR before embedding raised it to 0.678 (`preprocessing/intent_embed.py`).
3. **Follow-ups lost their intent.** "And in 2020?" was sent to the embedding classifier before the follow-up check and
   came back as a team question. Fix: when no rule fires and the message is a follow-up, the cached intent is kept.
4. **A stale race came back.** After a question about Miami, "Who won the Martian GP?" answered with Miami, because the
   unknown race name was ignored and the cached race was reused. Fix: an unknown "... Grand Prix" name is now reported
   as "no data", and a new question that names a driver or team but no race drops the cached race.
5. **"Where is Spa?" returned a podium.** Location words are now checked before race words in the router.
6. **A few-shot example was wrong.** Our third example said 2012 had no pit-stop data, which is false (stops are
   recorded from 2011). It was replaced with real 2021 Abu Dhabi rows and a question those rows cannot answer.
7. **"Verstappen at Red Bull" asked Jos or Max.** The extractor narrowed ambiguous drivers only by years. It now also
   keeps only the candidates who drove for a team named in the question (Jos never drove for Red Bull); "Schumacher
   at Jordan" still asks, because Michael and Ralf both did.
8. **Our own metric was wrong, not the models.** The first scoring flagged "lowered it by 1.4 points" (the context
   said −1.4), "last 10 races" (a number inside a feature name), "six drivers" (a number word) and a date written with a
   non-breaking hyphen. We fixed the checker, re-scored the saved answers without new LLM calls (`--rescore`), and kept
   the first summary as `qa_run1_summary_as_run.txt`. Later (run4) two more checker fixes, again by re-scoring only:
   list numbering ("4." at the start of a line) is no longer counted as a number, which raised ALLaM's faithfulness
   (run2 zero-shot 0.941 → 1.000), and the refusal phrase list now also accepts "is not mentioned/recorded/available"
   and "does not provide information", which ALLaM used; only ALLaM few-shot changed (run2 0.125 → 0.250).
9. **Two QA items had the wrong gold field**, found after seeing the outputs: "How many pit stops did each driver
   make?" was scored on the race average, and "How reliable was Williams?" on the entry counts. Both now score the
   field the question asks for (per-driver stops; reliability). The same happened in run5 with two new items
   (`dp5` also required the grid slot, `sh5` the winning drivers); after the fix both deployed models score 1.000
   (`qa_run5_summary.txt`; as run: `qa_run5_summary_as_run.txt`, 0.98). One ambiguous item ("Hill's wins in 1996") was not
   ambiguous at all, since only Damon raced in 1996, and was replaced. These are test-set errors, so the before numbers
   are kept.

10. **The models answered a different question.** Asked for Red Bull's prize money, gpt-oss (few-shot) and ALLaM
    answered with its 790 points. This was the weakest metric in run1 (refusal when the rows do not hold the answer).
    Rule 5 of the prompt now says a column must measure exactly what is asked and a related figure must not be offered
    as the answer. Few-shot gpt-oss went from 0.875 to 1.000 (`before_after_refusal.txt`); ALLaM did not improve.
11. **The stricter rule exposed a follow-up bug.** gpt-oss-20b then answered "And in 2018?" with "no data": the LLM
    only saw "And in 2018?", not that the question was who won. The pipeline now passes a follow-up together with the
    question it follows; all 5 follow-up items are then correct for every model and style (`qa_run3_followups_summary.txt`).

12. **"Compared to" meant head-to-head even for a team.** "How many classified finishes did Williams manage in 2019
    compared to entries?" made the app ask which two drivers to compare, because "compared to" scored for
    head-to-head and nothing recognised "classified" or "entries". Found in the held-out set and in the qualitative
    sheet; the rules now count both words as reliability (`tests/test_intent_rules.py`). The reported held-out
    accuracy stays 0.860, the result with the rules frozen.
13. **The other six held-out intent errors.** Each had a general cause: "climb through the field" was not known as
    positions gained, "size of the field" matched nothing, "calendar" meant one season even for a circuit, "which
    country" meant a circuit even with a driver named, "how did his races usually end" missed the word "usually", and
    "laps led" was not marked as unanswerable. We fixed the patterns (v8, tested on other wordings), not the sentences.
    Held-out went 0.860 -> 0.880 (v7) -> 1.000 (v8), but those questions had been seen. A fresh set of 20 questions,
    committed before v8, scored 1.000 before and after: the fixes broke nothing, but the set was too plain to show a gain.
    So a separate agent that saw only the intent descriptions wrote 20 more questions, committed before testing. The
    frozen, v7 and v8 rules all score 0.950 on them (one miss: "who took the win at Monza in 2018?" -> driver
    performance, left unfixed). Honest result: the fixes do not raise accuracy on unseen questions; 0.950 is our
    best estimate for new users' questions.

## Remaining limitations

* The same people wrote the system and the test questions, so routing accuracy on the 42 QA items (1.000) is
  optimistic. The held-out intent set (0.860 after five questions were reworded) is the fairer number, and it is small (50
  questions). Its failures were fixed after they were seen (problems 12-13), so 1.000 after the fixes is not a fair
  score. On 20 independent questions written by a separate agent every rule version scores 0.950 (problem 13).
* 20 insufficient-context probes (8 until run4); one wrong refusal still changes the rate by 0.05. The before/after
  prompt comparison used only the first 8.
* Live SHAP for one row differs from the M1 batch values by about ±0.004 (random background draws); the top-3 order is
  the same.
* The refusal check is a phrase list, so an unusual way of saying "no data" can still be missed.
* The faithfulness check only looks for numbers and driver/team names that are not in the context. A wrong claim
  written without a number (for example "his best season") is not caught; the qualitative sheet is there for that.
  It also misses a real number put in the wrong place: in the qualitative sheet ALLaM says Jenson Button won once in
  2011 (he won 3 times), and the check always allows 1, 2 and 3 (for wording like "top 3"), so the answer counts as
  faithful. Only the correctness metric, which compares with the expected values, catches this kind of error.
* gpt-oss output token counts include its hidden reasoning tokens, so they are not comparable with qwen and ALLaM.
* The free Groq tier also limits tokens per day (200,000 for qwen3.8-27b, reached while generating the qualitative
  sheet); after that the app shows "API connection error" for that model until the window frees up.
* The free Groq tier limits tokens per minute. The app retries twice (after 3 s and 6 s) and then shows
  "API connection error" with the direct reading; the evaluation scripts wait longer (up to 8 retries).
* Pit-stop data starts in 2011 and qualifying in 1994; questions outside those years get "no data".
