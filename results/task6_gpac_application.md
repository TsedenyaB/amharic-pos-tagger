# Task 6 - GPAC application (automatic tagging, no gold tags)

* GPAC file size: 1,063,098,071 bytes; 40 blocks of 1,000,000 bytes read at seeded random offsets (seed 42), first offset 6,977,991, last 957,970,516.
* candidate sentences after segmentation: 205,126
* removed (length/script/ending filter): 18,688
* removed (duplicate): 5,470
* eligible sentences: 180,968; sampled: **600** sentences, **9,091** tokens

## Unknown words

* GPAC tokens not in the training vocabulary V: **4,008 / 9,091 = 44.09%**
* WIC test set, same model: 17.69% -> domain shift adds 26.4 percentage points
* distinct unknown word types: 3,430

Unknown tokens by <UNK> class:

| word       |   tokens |
|:-----------|---------:|
| <UNK>      |     1482 |
| <UNK-PREP> |      688 |
| <UNK-NOM>  |      435 |
| <UNK-CONJ> |      345 |
| <UNK-YE>   |      333 |
| <UNK-YEMI> |      244 |
| <UNK-VFIN> |      204 |
| <UNK-PL>   |      114 |
| <UNK-PUNC> |      101 |
| <UNK-NUM>  |       62 |

Most frequent unknown words:

| word   |   count | unk_symbol   |
|:-------|--------:|:-------------|
| ?      |      38 | <UNK-PUNC>   |
| )      |      32 | <UNK-PUNC>   |
| (      |      28 | <UNK-PUNC>   |
| ዓመት    |      12 | <UNK-NOM>    |
| መንግሥት  |      12 | <UNK-NOM>    |
| ሥራ     |       9 | <UNK>        |
| መሠረት   |       8 | <UNK-NOM>    |
| ዓመታት   |       7 | <UNK-NOM>    |
| ም      |       7 | <UNK-CONJ>   |
| ሕዝብ    |       6 | <UNK>        |
| ለምሳሌ   |       6 | <UNK-PREP>   |
| መፍትሔ   |       6 | <UNK>        |
| እንዲህ   |       6 | <UNK>        |
| እኔ     |       6 | <UNK>        |
| የሥራ    |       6 | <UNK-YE>     |
| ዓ      |       6 | <UNK>        |
| ሥርዓት   |       5 | <UNK-NOM>    |
| ሕገ     |       5 | <UNK>        |
| እዚህ    |       5 | <UNK>        |
| በዓለም   |       5 | <UNK-PREP>   |
| ማንም    |       5 | <UNK-CONJ>   |
| ሺህ     |       5 | <UNK>        |
| ደስ     |       5 | <UNK>        |
| እርስ    |       5 | <UNK>        |
| አንፃር   |       5 | <UNK>        |

## Predicted tag distribution vs WIC test gold distribution

|        |   GPAC predicted |   WIC test gold |
|:-------|-----------------:|----------------:|
| N      |            34.98 |           35.56 |
| NP     |            14.67 |           16.41 |
| PUNC   |            10.31 |            6.75 |
| V      |             8.05 |            6.25 |
| VP     |             7.07 |            7.23 |
| VREL   |             4.17 |            3.92 |
| PREP   |             3.24 |            3.01 |
| ADJ    |             2.91 |            4.19 |
| NC     |             2.9  |            2.23 |
| NUMCR  |             2.01 |            2.86 |
| AUX    |             1.91 |            0.55 |
| CONJ   |             1.39 |            0.79 |
| PRON   |             1.31 |            0.55 |
| VN     |             1.21 |            2.88 |
| PRONP  |             1.03 |            0.71 |
| ADV    |             0.95 |            1.44 |
| NUMP   |             0.53 |            1.27 |
| NPC    |             0.52 |            1.22 |
| ADJP   |             0.45 |            1.14 |
| UNC    |             0.1  |            0.07 |
| NUMOR  |             0.08 |            0.11 |
| VPC    |             0.07 |            0.5  |
| ADJC   |             0.05 |            0.12 |
| VC     |             0.05 |            0.09 |
| NUMPC  |             0.01 |            0.04 |
| ADJPC  |             0.01 |            0.03 |
| PRONPC |             0    |            0.03 |
| PRONC  |             0    |            0.03 |
| NUMC   |             0    |            0.02 |
