# How this lab was run

1. The sentences were written for the lab. There are 32 training sentences and 20 test sentences. Sixteen test sentences stay close to the training words. Four are paraphrases that avoid those words.
2. Cleaning is lower case, punctuation removed, and repeated spaces collapsed. No sentence from the test list is copied into the training list.
3. A majority-class baseline predicts the most common training intent for every test sentence.
4. TF-IDF unigrams and bigrams are fit on the training text only, then a logistic regression is fit on those vectors.
5. The test set is scored with accuracy, macro precision, macro recall, and macro F1. The confusion matrix and the misses are kept.
6. Top terms are the highest positive coefficients per intent. They are clues, not causes.

7. `lab/finetune.py` loads `prajjwal1/bert-tiny` from Hugging Face and trains a new classification head for 25 epochs on the training sentences only. On this run the fine-tuned model reached 0.75 accuracy and 0.76 macro F1, under the logistic regression. The new head started from random weights. The encoder started from the pretrained checkpoint.

Do not quote either test score as production accuracy. The wording is small and synthetic. A real desk would need later tickets, a time-based split, and a check that the same phrase is not doing all of the work.
