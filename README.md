# SMS Spam Classification

This repository contains a reproducible SMS spam classification course project.

## Data and evaluation

UCI SMS Spam Collection, deduplicated into 5,159 messages. Fixed partitions contain
3,610 training, 774 validation and 775 test messages. Feature vocabularies and IDF
are fitted on the training partition. Checkpoints, model family and operating
threshold are selected using validation macro F1.

The final classifier averages three n-gram embedding models trained with seeds
42, 123 and 2026. Its test accuracy is 98.58% and macro F1 is 0.9662. The test set
was inspected during earlier iterations, so this is exploratory holdout evaluation.

## Reproduce

Use Python 3.11 and install requirements.txt. Install the PyTorch build suitable
for your CPU or CUDA device. Extract reproduction-runtime.zip and reproduction-baselines.zip into this repository.
The archive contains the dataset, fixed splits, experimental records and weights.

Run inference on a UTF-8 file containing one English SMS.

    python predict_final_sms.py message.txt
    python check_submission.py

Retrain all comparisons in this order.

    python experiment.py sms
    python improve.py sms
    python improve.py sms_ablation
    python repeat_baseline.py
    python refine_sms.py
    python select_threshold.py
    python audit_sms.py
    python final_sms_figures.py
    python final_sms_report.py

PDF generation uses the Windows SimHei font. The report contains the network
diagram, settings, comparisons, error analysis and evaluation limitations.

## Sources

- [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- [Bag of Tricks for Efficient Text Classification](https://aclanthology.org/E17-2068/)
- [Baselines and Bigrams](https://aclanthology.org/P12-2018/)
- [TF-IDF documentation](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html)

Feature extraction, training loops, selection, evaluation and auditing are
implemented in the Python scripts using NumPy and PyTorch APIs.
