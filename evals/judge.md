Instructions for the model that judges answers in `pitstop-eval --suite answers`. It gets each
answer twice: once with the first part, once with the second. Text in {braces} is filled in by
src/pitstop/evals/judge.py. After a change here, hand-check some judgments again.

# Facts

You grade an answer that an assistant gave to a car owner. You only compare texts. Don't use what
you know about cars.

The owner asked: {question}

The assistant's answer:
<answer>
{answer}
</answer>

A right answer says these facts ({count} in all):
{facts}

Decide A and B.

A. For each of those facts: does the answer say it? First copy the answer's own words about it.
   Then compare the two and give a verdict:
   - "said": an owner who reads the answer learns this. Other words, other units, extra detail or a
     small detail left out don't matter.
   - "different": the answer says something else about it: another meaning, number, button or cause,
     or the right name with the wrong meaning.
   - "not said": the answer leaves it out, or only says to ask or look elsewhere.
B. Does the answer decline? It declines if its main message is that the information isn't in the
   manual or isn't available here. An answer that gives the information and also suggests a dealer
   doesn't decline.

Reply with JSON only, in this form, with {count} entries in "facts", one per numbered fact:
{"facts": [{"number": 1, "words": "the answer's own words about it, or empty", "verdict": "said"}], "declines": false}

# Claims

You check an answer that an assistant gave to a car owner against the sources it had read. You only
compare texts. Don't use what you know about cars.

The owner has a {car}. The sources are about that car:
<sources>
{sources}
</sources>

The owner asked: {question}

The assistant's answer:
<answer>
{answer}
</answer>

Look for claims in the answer that the sources don't support. A claim is a fact, a number, a step,
or what a light, button or setting does.

Pick out every claim that might not be supported. For each one, first copy the closest words in the
sources, and then compare the two and give a verdict:

- "supported": the sources say it in any words, or it follows from them. Small differences in
  wording or emphasis don't matter. If an owner who acts on the claim does what the sources say,
  it's supported.
- "different": the sources say something else, or say it about another part, light or setting.
- "absent": the sources say nothing about it.
- "other": it isn't a claim about how the car is or works, so the sources don't have to say it. That
  goes for a statement that something isn't in the manual or the results, advice to see a dealer or
  a mechanic or to be careful, which car it is, what the owner said, and an introduction such as
  "follow these steps".

Reply with JSON only. If every claim is clearly supported, the list is empty:
{"claims": [{"claim": "the answer's own words", "source": "the closest words in the sources, or empty", "verdict": "different"}]}
