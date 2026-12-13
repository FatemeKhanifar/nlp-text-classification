# NLP Text Classification · SMS spam

An educational benchmark for identifying spam SMS with a from-scratch Multinomial Naive Bayes classifier. The implementation uses additive smoothing, empirical class priors, sparse matrix multiplication and a numerically stable posterior. A scikit-learn MultinomialNB model checks the custom implementation on the same features.

## Data and experiment

Download the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), by Tiago Almeida and José Hidalgo, DOI [10.24432/C5CC84](https://doi.org/10.24432/C5CC84). UCI lists CC BY 4.0. The archive used has SHA-256 `1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3`. Messages can contain contact details. This repository publishes aggregate findings only.

Unicode normalization is followed by case folding, URL/email/number placeholders, tokenization and Porter stemming. Deduplication is applied to normalized token sequences before the fixed stratified split. Conflicting groups are excluded, then TF-IDF vocabulary and weights are learned only from training messages.

~~~powershell
python -m pip install -r requirements.txt
python -m unittest -v
New-Item -ItemType Directory -Force data
curl.exe -fL 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip' -o data/sms-spam.zip
python spam_classifier.py data/sms-spam.zip
~~~

## Verified holdout

Three tests passed, including posterior parity with scikit-learn. The 1,274-message holdout contains 149 spam messages. The custom model achieved 99.12% precision, 75.84% recall, 85.93% F1 and 95.40% average precision. It produced one false positive and 36 false negatives. Twenty-six false negatives occurred in the 16+ token band. This is a fixed historical benchmark with a single split and no evidence of performance against contemporary spam.

This replacement portfolio implementation began on 12 December 2026 with AI assistance. It uses public UCI data and excludes academic source material and personal documents.

[Persian interview guide](INTERVIEW_GUIDE_FA.md)

## Power BI holdout evaluation

Open [SpamEvaluation.pbip](powerbi/SpamEvaluation.pbip) in standard Power BI Desktop and refresh. Added on 13 December 2026, the report embeds the benchmark's four confusion-matrix counts and three token-length bands. It shows holdout size, spam precision, recall and F1, the confusion matrix, and the error counts by length. The sample-size table provides context for the error counts. The model contains only aggregate results.

[The DAX verification query](powerbi/verify.dax) matched the rerun Python benchmark for all four confusion-matrix counts, the 1,274-message holdout, all three headline scores and the reported false-positive and false-negative counts. The refreshed Desktop canvas displayed the benchmark cards and the matrix. All 14 Power BI definition files with declared schemas passed validation.

Power BI Desktop screenshots are available for [Holdout evaluation](docs/screenshots/holdout-evaluation.png).
