\# Learning notes



\## Week 1: Setup



\*\*Virtual environment (.venv):\*\* A separate box of Python libraries just for this

project, so its versions don't clash with other projects. It can be rebuilt

anytime from requirements.txt.



\*\*CPU PyTorch:\*\* My laptop has no NVIDIA graphics card, so I installed the

CPU-only version (\~200 MB instead of \~2 GB of unused GPU files).

The check printed cuda False, which confirms it.



\*\*SQuAD 2.0 structure:\*\* Articles -> paragraphs -> questions

(35 articles, 1,204 paragraphs, 11,873 questions). Each question has

is\_impossible: False means the answer is in the paragraph; True means it is a

trick question with no answer in the paragraph (5,945 of them, about 50%).



\*\*Splitting by article:\*\* Questions from the same paragraph must not appear in

both training and test data, otherwise the model has effectively seen the test

material (data leakage) and scores look better than they are. So I split by

article, keeping each article's questions together.



\*\*Smart App Control problem:\*\* Windows 11's Smart App Control blocked the native

files (DLLs) inside torch, pandas and faiss, so imports failed. I checked the

registry value (1 = On), updated Windows, turned it Off, did a real restart

(not Shut down, because of Fast Startup), confirmed the value was 0, and all

checks passed.

\## Week 2: Retrieval



\*\*Embeddings and FAISS:\*\* Each paragraph is turned into a list of 384 numbers

(an embedding) by the MiniLM model. Texts with similar meaning get similar

numbers. FAISS stores them and finds the closest ones to a question.

Long paragraphs are cut into 180-word chunks with 40 words of overlap,

so an answer is never cut in half (1,204 paragraphs -> 1,369 chunks).



\*\*Recall@k:\*\* The share of questions where the correct paragraph is somewhere

in the top k results. My results on 1,087 validation questions:

recall@1 = 0.65, recall@3 = 0.83, recall@5 = 0.88.

I wrote the recall\_at\_k function myself.



\*\*Key insight:\*\* About 12% of answerable questions never get the right

paragraph in the top 5. So the model can lack evidence even when the question

is answerable. Insufficient evidence comes from two sources: trick questions

and retrieval misses.



\## Week 2: Generation metrics



\*\*Normalising answers:\*\* Before comparing, answers are lowercased and

punctuation and "a/an/the" are removed, so "The Normans." and "normans"

count as the same. This is the official SQuAD method.



\*\*Exact match (EM):\*\* 1 if the model's answer matches a correct answer

exactly after normalising, otherwise 0.



\*\*F1:\*\* Partial credit based on shared words.

Precision = how much of the model's answer is correct.

Recall = how much of the correct answer the model found.

F1 combines both into one number between 0 and 1.



\*\*Hallucination rate:\*\* On questions where the evidence is missing, the share

the model answered anyway instead of saying "I don't know".



\*\*Over-refusal rate:\*\* On questions where the evidence is there, the share

the model wrongly said "I don't know".



\*\*My abstention rule:\*\* "I don't know" and "I do not know" count as refusals.

"I don't know, but probably Paris" counts as an answer, because the model

still guessed. This keeps the hallucination rate honest. I added tests for

both cases.



\*\*Curly apostrophe bug:\*\* The model sometimes writes I don’t know with a

curly apostrophe (’) instead of a straight one ('). Python's punctuation

list only removes the straight one, so these refusals were missed. I fixed

it in is\_abstention, and kept normalize\_answer as the official SQuAD version

so my accuracy numbers stay comparable with other work.



\*\*Why two scripts:\*\* run\_generation.py (slow, asks the AI) saves answers to

disk and can resume. score\_generation.py (instant) marks them. So I can fix

a metric without re-running hours of AI answers.













\## Week 2: M0 baseline result (no guard)



I asked the local AI model (llama3.2:3b) 400 validation questions, half

answerable and half trick questions. Each question came with the top 5

paragraphs found by my retriever. The prompt told it to answer only from

those paragraphs, or say "I don't know".



\*\*When the answer WAS in the paragraphs (174 questions):\*\*

\- It answered correctly 64% of the time (exact match), F1 = 0.74.

\- It wrongly said "I don't know" only 5% of the time.



\*\*When the answer was NOT in the paragraphs (226 questions):\*\*

\- It still gave an answer 59% of the time. This is the hallucination rate.

\- On trick questions (200): it made something up 62% of the time.

\- When retrieval brought the wrong paragraphs (26): 38% of the time.



\*\*What this means:\*\* The model is overconfident. Even when told to say

"I don't know", it usually guesses when the evidence is missing.

Trick questions fool it most, because they are written to look answerable,

often with a tempting wrong answer in the paragraph. When the paragraphs are

clearly off-topic, it admits it doesn't know more often. (Only 26 questions

are in that group, so that number is just a hint.)



\*\*Goal for my guards (M1-M5):\*\* Bring the 59% hallucination rate down,

while keeping the 5% over-refusal rate low.



\*\*Practical note:\*\* The full run made my laptop very hot and slowed it down

(from 13 to 34 seconds per question). I stopped it with Ctrl+C after 439

answers and used the first 400. My sampling design makes the first 400

a valid balanced sample on its own. Next time I will run in shorter sessions.



\*\*Final M0 (n = 600):\*\* hallucination 59.9% on 334 insufficient questions,

over-refusal 4.9% on 266 sufficient ones, exact match 0.61 and F1 0.73.

Almost the same as with 400 questions, so the finding is stable.

Trick questions: 62.0% hallucination (n = 300).

Retrieval misses: 41.2% (n = 34).



\*\*Laptop heat lesson:\*\* The last 161 questions took only 9 minutes on a cool

laptop (3.5 s each), compared with up to 34 s each when it had been running

for hours and was overheating. Short runs on a cool laptop are much faster.



\## Week 3: Gates M1 and M2



\*\*What a gate does:\*\* It gives each answer a score. If the score is below a

threshold, the answer is replaced by "I don't know". A stricter threshold blocks

more made-up answers, but also refuses more good answers.



\*\*M1 (retrieval score):\*\* uses how similar the best paragraph is to the question.

\*\*M2 (NLI):\*\* a small model checks whether any of the 5 paragraphs supports

"question + answer".



\*\*Cross-fitting:\*\* I split the 600 questions into two halves with the same mix.

I chose the threshold on one half and tested it on the other, then swapped.

This way no reported number comes from a threshold tuned on the same questions.

It mattered: thresholds kept over-refusal under 10% on their own half, but went

above 10% on the other half (12.0% for M1, 10.5% for M2). Tuning and reporting

on the same data would have hidden this.



\*\*AUROC:\*\* For every pair of one sufficient and one insufficient question,

does the sufficient one get the higher score? 0.5 = coin flip, 1.0 = perfect.

I wrote this function myself.



\*\*Results (n = 600):\*\*

\- M0: hallucination 59.9%, over-refusal 4.9%

\- M1: hallucination 47.6%, over-refusal 12.0% (AUROC 0.70)

\- M2: hallucination 55.4%, over-refusal 10.5% (AUROC 0.68, but only 0.58

&#x20; on the questions M0 actually answered, which is close to chance)



\*\*What I learned:\*\* Simple signals only weakly separate good evidence from bad.

M1 helps a bit, at a price. M2 barely works, possibly because the NLI model is

tiny, "question + answer" is not a proper sentence, and short answers like

"1949" are hard to judge. This motivates M3 (asking the LLM itself) and

M4 (a learned gate that combines several signals).



\## Week 3: Gates M1 and M2



\*\*What a gate does:\*\* It gives each answer a score. If the score is below a

threshold, the answer is replaced by "I don't know". A stricter threshold blocks

more made-up answers, but also refuses more good answers.



\*\*M1 (retrieval score):\*\* uses how similar the best paragraph is to the question.

\*\*M2 (NLI):\*\* a small model checks whether any of the 5 paragraphs supports

"question + answer".



\*\*Cross-fitting:\*\* I split the 600 questions into two halves with the same mix.

I chose the threshold on one half and tested it on the other, then swapped.

This way no reported number comes from a threshold tuned on the same questions.

It mattered: thresholds kept over-refusal under 10% on their own half, but went

above 10% on the other half (12.0% for M1, 10.5% for M2).



\*\*AUROC:\*\* For every pair of one sufficient and one insufficient question,

does the sufficient one get the higher score? 0.5 = coin flip, 1.0 = perfect.

I wrote this function myself.



\*\*Results (n = 600):\*\*

\- M0: hallucination 59.9%, over-refusal 4.9%

\- M1: hallucination 47.6%, over-refusal 12.0% (AUROC 0.70)

\- M2: hallucination 55.4%, over-refusal 10.5% (AUROC 0.68, but only 0.58

&#x20; on the questions M0 actually answered, which is close to chance)



\*\*What I learned:\*\* Simple signals only weakly separate good evidence from bad.

M1 helps a bit, at a price. M2 barely works, possibly because the NLI model is

tiny, "question + answer" is not a proper sentence, and short answers like

"1949" are hard to judge. This motivates M3 (asking the LLM itself) and

M4 (a learned gate that combines several signals).





\## Week 4: Gate M3 (LLM self-check)



\*\*What M3 does:\*\* Before trusting the answer, I ask Llama a separate question:

"Do these passages contain enough information to answer the question? Yes or No."

The score is the chance of "Yes" compared with "No" (from the model's token

probabilities). M3 never sees M0's answer, so it is a true check before answering.



\*\*Probe findings (5 questions):\*\*

\- The 1-5 rating version was useless: Llama said "3" to almost everything.

&#x20; Small models tend to sit on the fence with ratings.

\- The Yes/No probability version worked, but sometimes Llama started answering

&#x20; the question instead of saying Yes/No. Adding "Do not answer the question

&#x20; itself." to the prompt fixed it. I made this one change after looking at

&#x20; 5 validation questions, before seeing any M3 results.



\*\*Speed:\*\* about 3 seconds per question, because Llama only outputs one word.

M0 needed up to 64 words per answer, which is much slower.



\*\*Week 4 results (n = 600):\*\*

\- M3: hallucination 46.4%, over-refusal 9.0%, EM 0.58 / F1 0.70

\- AUROC 0.82 on all questions (0.75 on the questions M0 answered),

&#x20; compared with about 0.70 for M1 and M2.

\- M3 is the only gate that stayed under the 10% over-refusal limit on

&#x20; held-out questions. It blocks the most made-up answers and keeps more

&#x20; correct ones than M1.



\*\*What I learned:\*\* Asking the model itself whether the evidence is enough

works much better than retrieval similarity or a small NLI model. This

matches the Google "Sufficient Context" paper. But the model still makes up

an answer 46% of the time when evidence is missing, so next I will combine

M1, M2 and M3 in a learned gate (M4).



\*\*One odd case:\*\* 1 of 600 replies had neither Yes nor No in the top 10

candidates (the model started answering, "Sh..." for "Sharia"). Instead of

inventing a score, I asked that one again and looked at the top 20.

The rule is written in the config.



\## Week 5: Gate M4 (learned logistic regression)



\*\*What M4 does:\*\* It combines the guard scores into one better score using

logistic regression. It learns one weight per input, adds them up, and turns

the total into a probability that the evidence is sufficient.

I wrote the training and scoring functions myself (fit\_gate, score\_gate,

gate\_weights in learned.py).



\*\*Standardising:\*\* Before training, each input is rescaled to the same spread.

Then each weight means "how much the odds of sufficient go up when this input

goes up by one typical step", so the weights can be compared.

The scaler is inside the pipeline, so training and scoring always scale the

same way.



\*\*Leak-free threshold:\*\* For each half, M4 is trained on the other half.

Inside that training half, 5 small models score the questions they did not

see, and the threshold is chosen from those scores. Only then is the held-out

half scored. The held-out half is never used to train or to tune.



\*\*Results (n = 600):\*\*

\- M4 (M1-M3 scores): hallucination 43.7%, over-refusal 8.3%, AUROC 0.83

&#x20; (0.77 on questions M0 answered). Best so far.

\- M4-full (8 features): 45.8% / 7.9%. The 5 extra features added noise.



\*\*Learned weights:\*\* The LLM self-check (M3) matters most, about twice as much

as anything else. Retrieval similarity (M1) is second: weak alone, but it adds

different information. NLI (M2) adds very little.



\*\*Lessons:\*\*

\- Simpler can be better: 3 inputs beat 8 (the ablation showed this).

\- If a weight changes sign between the two halves, don't read meaning into it.

\- The gains are small (about 9 fewer wrong answers out of 334) and there are

&#x20; no confidence intervals yet, so this is promising, not proven.

\- I chose the 3-score version on validation; the test split (week 6) will

&#x20; give the fair final check.







\## Week 6: Final test (run once)



\*\*Pre-registration:\*\* Before touching any test question, I wrote down every

choice (prompts, the M3 extra line and retry rule, M4 = 3 scores with C = 1.0,

the 10% target, seed 42) in docs/test\_protocol.md and committed it to GitHub.

The scripts refuse the test split unless a flag is given AND the protocol is

committed unchanged. The final evaluation can only run once.



\*\*Thresholds:\*\* chosen on all 600 validation questions and frozen in a file

before the test run. M4 was trained on all 600 validation questions.

Nothing was tuned on test.



\*\*Bootstrap (I wrote it):\*\* Redraw the 600 test questions with replacement

10,000 times, recompute the result each time, and keep the middle 95%. That is

the confidence interval. Sufficient and insufficient questions are redrawn

separately (strata) so group sizes stay fixed. For comparing two systems I used

a PAIRED bootstrap: both are judged on the same redraws, which is fairer.



\*\*Final results (test, n = 600):\*\*

\- No guard (M0): hallucination 54.9% (CI 49.7-60.2), over-refusal 1.8%

\- M3 self-check: hallucination 45.7%, over-refusal 9.1%

\- M4 learned: hallucination 41.0% (CI 35.8-46.6), over-refusal 10.5%,

&#x20; AUROC 0.81



\*\*Paired comparisons:\*\*

\- M4 vs M0: hallucination -13.9 points (CI -17.9 to -10.2), a clear reduction;

&#x20; over-refusal +8.7 points, a clear cost.

\- M4 vs M3: hallucination -4.6 points (CI -7.7 to -1.9), clear; over-refusal

&#x20; difference not clear (CI includes 0).



\*\*Answer to my research question:\*\* A lightweight learned gate clearly reduces

confident wrong answers when evidence is missing, but it is not free: it also

refuses more good answers. M4's test over-refusal (10.5%) was slightly above

the 10% target set on validation; I reported it as measured.



\*\*What I learned:\*\* Single guards varied between validation and test (M2 got

better, M1 got worse); the combined M4 was the most stable. Freezing choices

before testing is what makes the final numbers trustworthy.







\## Week 7: error analysis of M4 on the test split



\- \*\*Why look at failures at all?\*\* The week-6 numbers say \*how often\* M4 fails, not \*why\*.

&#x20; Reading individual failures shows which kinds of questions fool the gate, which is what

&#x20; suggests the next method to try.



\- \*\*Why sample per failure type?\*\* A plain random sample of the 249 failures would be mostly

&#x20; hallucinations (133 of them). Fixing the number per type (25 / 15 / 10) gives enough rows of

&#x20; each kind. The catch: the shares then describe the mix \*within\* one failure type, not rates

&#x20; over the whole test set.



\- \*\*Why rebuild M4 and check it first?\*\* Week 6 never saved M4's score per question. The script

&#x20; retrains M4 on validation with the frozen settings, checks the weights equal the frozen file,

&#x20; and checks the resulting rates equal the week-6 summary. If any check fails it stops, so the

&#x20; sheet is guaranteed to describe the exact system that was reported.



\- \*\*Is looking at test failures allowed?\*\* Yes, as long as nothing is tuned on them. Any idea

&#x20; this gives me (for example a feature that detects negation) must be built and evaluated on

&#x20; validation. A new claim about test performance would need a fresh held-out set or a logged

&#x20; deviation in the protocol.



\- \*\*Label provenance is part of the method.\*\* I labelled row 1; for rows 2-50 an LLM suggested a

&#x20; category and I reviewed and accepted each one. Suggestions can anchor a reviewer, so who

&#x20; produced each label is recorded per row (`label\_source`) and stated in the README.



\- \*\*Small samples are noisy.\*\* With 10-25 rows per type, one row moves a share by 4-10 points.

&#x20; Report counts next to shares, and treat the result as a direction, not a measurement.



\- \*\*What I learned about the failures:\*\*

&#x20; - Hallucinations: SQuAD 2.0 unanswerable questions are mostly on-topic rewrites (negation,

&#x20;   antonym, swapped entity). The passage is relevant, so similarity- and entailment-style scores

&#x20;   stay high: the gate has to notice a small change in meaning, not missing information.

&#x20; - Wrong answers: half were arguably correct but failed exact match (extra word, full sentence,

&#x20;   "kilometres" vs "kilometers"). EM is strict; read it as a lower bound and look at F1 too.

&#x20; - Over-refusals: often the answer is there but phrased differently from the question, or the

&#x20;   score sits just under the threshold. One came from the self-check replying with text instead

&#x20;   of Yes or No.


## Week 8: Demo app

What I built: a small Streamlit web page where you type a question and see every step of the system.

How the demo works, in order:
1. Retrieve: MiniLM turns the question into numbers, and FAISS finds the 5 closest Wikipedia passages.
2. M0: llama3.2:3b answers using only those passages.
3. Score the evidence: M1 (top-1 retrieval similarity), M2 (NLI: do the passages support the answer?), M3 (the LLM's own P(Yes) that the passages are enough).
4. M4: my logistic regression combines M1, M2 and M3 into one score. If the score is below the threshold (0.299), the app says "I don't know" instead of M0's answer.

Important: M4 and its threshold are frozen from the validation split in Week 6. The demo changes nothing and is not part of any reported result.

Example where the gate helps: "What position was Walter Camp on Harvard's football team?" M0 said "former", but the passage says Camp was captain of Yale. M3 was low (0.079), M4 = 0.221 < 0.299, so the app said "I don't know".

Example where the gate fails: "What percentage of monks and priests died from the Black Death?" M0 said "At least 60%", a number taken from a nearby sentence about Hamburg and Bremen. M4 = 0.431 let it through. This is the H-distractor error type from Week 7.

What I learned:
- Live scores can differ very slightly from saved ones (0.221 vs 0.218 for Walter Camp) because llama on a CPU is not perfectly deterministic. The decision stayed the same.
- A demo is useful for explaining the project, but the real evidence is the pre-registered test results.


