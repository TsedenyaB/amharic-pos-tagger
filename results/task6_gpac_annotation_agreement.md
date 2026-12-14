# GPAC manual annotation: agreement check

Annotator A = team 1: Teyiba Aman, Hikma Oumer, Entisar Elias (`data/gpac/annotator_A.xlsx`).
Annotator B = team 2: Bethelihem Wonimneh, Tsedenya Bazezew (`data/gpac/annotator_B.xlsx`).
Each team tagged the 25 sentences (225 tokens) independently with the WIC
tagset. The group then adjudicated all differences (`data/gpac/sentence.docx`), and a final check against
WIC conventions corrected the tags listed below, giving `data/gpac/gpac_manual_gold.tsv`.
Cohen's kappa is computed with scikit-learn.

| comparison | agreeing tokens | % agreement | Cohen's kappa |
|---|---|---|---|
| Annotator A vs Annotator B (inter-annotator) | 212 / 225 | 94.2% | 0.936 |
| Annotator A vs final gold | 208 / 225 | 92.4% | 0.916 |
| Annotator B vs final gold | 206 / 225 | 91.6% | 0.906 |
| AI draft vs final gold | 210 / 225 | 93.3% | 0.925 |

Data notes: team 1 left one token untagged (`?` for እ, sentence 1), counted as a disagreement.
Team 2's file has the word ባል where the sentence has ባልና (sentence 5, token 2), a typing slip in
the word column; tags are compared by position.

## Corrections after checking WIC conventions

|   sent |   tok | word     | group (before)   | final gold   | reason                                                |
|-------:|------:|:---------|:-----------------|:-------------|:------------------------------------------------------|
|      2 |     8 | መሆኑስ     | VNC              | VN           | VNC is not a WIC tag; WIC tags መሆኑም as VN             |
|      2 |     2 | በተካረረ    | VREL             | VP           | በ-/ለ-/ከ- + relative verb is VP 2,104× in WIC training |
|      5 |     5 | በሆነ      | VREL             | VP           | በሆነ is VP 25× in WIC training                         |
|     16 |     6 | ወደተለያዩ   | VREL             | VP           | ወደ + verb is VP 7 of 11× in WIC training              |
|     16 |     8 | እየተንቀሳቀሱ | VP               | V            | እየ- verbs are V 372× vs VP 66× in WIC training        |

## A-B disagreements and how they were resolved (13)

|   sent |   tok | word     | A     | B    | final gold   | final follows   |
|-------:|------:|:---------|:------|:-----|:-------------|:----------------|
|      1 |     2 | እ        | ?     | INT  | INT          | B               |
|      2 |     2 | በተካረረ    | VREL  | ADJP | VP           | neither         |
|      5 |     2 | ባልና      | NC    | N    | NC           | A               |
|      8 |     7 | ለምንድን    | PRONP | ADV  | PRONP        | A               |
|     10 |     6 | ልትጠቅስ    | V     | VP   | VP           | B               |
|     11 |     1 | ተናጋሪ     | ADJ   | N    | ADJ          | A               |
|     15 |     5 | እንዲይዝና   | VP    | VPC  | VPC          | B               |
|     15 |     8 | ሊያደርገው   | V     | VP   | VP           | B               |
|     16 |     8 | እየተንቀሳቀሱ | V     | VP   | V            | A               |
|     17 |     1 | ያለበለዚያ   | CONJ  | ADV  | CONJ         | A               |
|     20 |     9 | አያውቀውም   | V     | VC   | V            | A               |
|     20 |    13 | አላስቀመጠውም | V     | VC   | V            | A               |
|     22 |     3 | አቅራቢያ    | N     | PREP | PREP         | B               |

## Tags changed in adjudication although A and B agreed (11)

|   sent |   tok | word   | A    | B    | final gold   | AI draft   |
|-------:|------:|:-------|:-----|:-----|:-------------|:-----------|
|      2 |    10 | ሊክደው   | V    | V    | VP           | VP         |
|      4 |     3 | አብዛኞቹ  | PRON | PRON | ADJ          | ADJ        |
|      6 |     1 | በደምባራ  | NP   | NP   | ADJP         | ADJP       |
|      7 |     1 | በራፉ    | NP   | NP   | N            | NP         |
|      9 |     1 | ማታኮ    | N    | N    | ADV          | N          |
|     19 |     2 | ለይስሙላ  | ADV  | ADV  | NP           | NP         |
|     20 |     7 | በግልጽ   | ADV  | ADV  | ADJP         | ADJP       |
|     20 |    12 | በይፋ    | ADV  | ADV  | NP           | NP         |
|     21 |     8 | እንካችሁ  | V    | V    | INT          | V          |
|     23 |     1 | ወ      | UNC  | UNC  | ADJ          | N          |
|     23 |     3 | ሮ      | UNC  | UNC  | ADJ          | N          |
