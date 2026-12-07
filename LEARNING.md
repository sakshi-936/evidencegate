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



