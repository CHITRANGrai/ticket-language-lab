# How this lab was run

1. The sentences were written for the lab. There are 32 training sentences and 20 test sentences. Sixteen test sentences stay close to the training words. Four are paraphrases that avoid those words.
2. Cleaning is lower case, punctuation removed, and repeated spaces collapsed. No sentence from the test list is copied into the training list.
3. A majority-class baseline predicts the most common training intent for every test sentence.
4. TF-IDF unigrams and bigrams are fit on the training text only, then a logistic regression is fit on those vectors.
5. The test set is scored with accuracy, macro precision, macro recall, and macro F1. The confusion matrix and the misses are kept.
6. Top terms are the highest positive coefficients per intent. They are clues, not causes.

Do not quote the test score as production accuracy. The wording is small and synthetic. A real desk would need later tickets, a time-based split, and a check that the same phrase is not doing all of the work.
