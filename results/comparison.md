| field | keyword:accuracy | tfidf_lr_oof:accuracy | keyword:macro_f1 | tfidf_lr_oof:macro_f1 | keyword:n_scored | tfidf_lr_oof:n_scored |
|---|---|---|---|---|---|---|
| activity | 0.493 | 0.460 | 0.472 | 0.252 | 150.000 | 150.000 |
| cause | 0.660 | 0.527 | 0.552 | 0.436 | 150.000 | 150.000 |
| equipment | 0.700 | 0.507 | 0.632 | 0.292 | 150.000 | 150.000 |
| missing_control | 0.813 | 0.833 | 0.130 | 0.257 | 150.000 | 150.000 |

Scored against 150 human-labelled records. TF-IDF scores use stratified out-of-fold predictions;
the gold label for a record is never used to train the fold that predicts that record.
See per-class support and confusion matrices. A support below five is exploratory and unstable.
