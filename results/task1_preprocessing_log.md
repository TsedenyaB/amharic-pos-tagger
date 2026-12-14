# Task 1 - preprocessing decisions and counts

Random seed for the article split: **42** (Python `random.Random(seed).shuffle`)

| Decision | Count |
|---|---|
| DROP: 2-column lines with page numbers at article end (no tag) | 15 |
| DROP: empty token (word column empty) | 31 |
| FIX: token '።' with missing tag -> PUNC | 1 |
| KEEP: multi-word tokens (contain a space, one WIC tag) | 5438 |
| NORMALISE: stray C1 control characters removed / mapped to quotes | 8 |
| lines with invalid UTF-8 bytes (decoded with replacement; only translit column affected) | 8 |
| Sentence boundary = token that is/ends with ። ? ! ፧, plus end of headline and article | 8078 sentences |
| PUNC tokens kept with their WIC tag (they mark boundaries) | 13783 |
| Tagset kept unchanged (no merges) | 31 tags |

Sentence length: mean 24.8, median 25, max 214 tokens.

Most frequent PUNC tokens: `።` (8046), `፣` (3534), `፤` (1421), `"` (426), `/` (216), `-` (63), `!` (7), `፡` (6), `.` (4), `ስነ-` (4)

## Corpus summary

| subset   |   articles |   sentences |   tokens |   word_types |   tags |
|:---------|-----------:|------------:|---------:|-------------:|-------:|
| train    |        852 |        6455 |   160153 |        29410 |     31 |
| val      |        106 |         771 |    19151 |         7112 |     29 |
| test     |        107 |         852 |    21211 |         7514 |     29 |
| overall  |       1065 |        8078 |   200515 |        33911 |     31 |

## Tag inventory

| tag    |   count |   share_% |
|:-------|--------:|----------:|
| N      |   71283 |     35.55 |
| NP     |   33456 |     16.69 |
| VP     |   15411 |      7.69 |
| PUNC   |   13783 |      6.87 |
| V      |   12535 |      6.25 |
| ADJ    |    8925 |      4.45 |
| VREL   |    7481 |      3.73 |
| NUMCR  |    5791 |      2.89 |
| PREP   |    5536 |      2.76 |
| VN     |    5236 |      2.61 |
| NC     |    4627 |      2.31 |
| NUMP   |    2520 |      1.26 |
| NPC    |    2376 |      1.18 |
| ADV    |    2306 |      1.15 |
| ADJP   |    2281 |      1.14 |
| PRONP  |    1514 |      0.76 |
| CONJ   |    1371 |      0.68 |
| PRON   |    1042 |      0.52 |
| AUX    |    1001 |      0.5  |
| VPC    |     864 |      0.43 |
| NUMOR  |     256 |      0.13 |
| ADJC   |     233 |      0.12 |
| VC     |     190 |      0.09 |
| UNC    |     170 |      0.08 |
| ADJPC  |      95 |      0.05 |
| PRONPC |      80 |      0.04 |
| PRONC  |      67 |      0.03 |
| NUMPC  |      49 |      0.02 |
| NUMC   |      29 |      0.01 |
| PREPC  |       5 |      0    |
| INT    |       2 |      0    |
