# Task 7 - error examples (automatically extracted, then interpreted in REPORT.md)

Error counts per cause on WIC test (first matching rule wins):

* 1 ambiguous word (tag depends on context): 875
* 2 unknown word (rich morphology): 1445
* 4 rare tag: 32
* 5 first-order limit (transition overrides word evidence): 325
* 6 tokenisation / preprocessing: 113
* 3 domain-shift errors in the GPAC manual sample: 52

## 1 ambiguous word (tag depends on context)

* **ከቀትር** gold `N` -> predicted `NP` (WIC test, sent 3)  
  context: መግለጫ እንዳስታወቀው ጉባኤው በዛሬው [ከቀትር] በፊት ውሎው የኢሃዴግ ምክር ቤት  
  training tags of this word: {'NP': 6, 'N': 1}  
* **ለተፈናቀሉ** gold `ADJP` -> predicted `NP` (WIC test, sent 9)  
  context: ወረራ ሳቢያ ከቤት ንብረታቸው [ለተፈናቀሉ] ወገኖች መርጃ የሚውል 259 ሺ 946  
  training tags of this word: {'NP': 3, 'VP': 2, 'V': 1}  
* **መርጃ** gold `ADJ` -> predicted `N` (WIC test, sent 9)  
  context: ከቤት ንብረታቸው ለተፈናቀሉ ወገኖች [መርጃ] የሚውል 259 ሺ 946 የአሜሪካን ዶላር  
  training tags of this word: {'N': 11, 'VN': 1}  
* **የሚኖሩ** gold `NP` -> predicted `VREL` (WIC test, sent 9)  
  context: የአሜሪካን ዶላር በውጪ ሀገር [የሚኖሩ] እትዮጵያዊያን መለገሳቸውን ብሄራዊ የእርዳታ  
  training tags of this word: {'VREL': 37, 'VP': 12, 'N': 1}  

## 2 unknown word (rich morphology)

* **አጸደቆ** gold `V` -> predicted `N` (WIC test, sent 1)  
  context: አራተኛ ድርጅታዊ ጉባኤ አጀንዳዎቹን [አጸደቆ] ውይይት ቀጠለ ።  
  observation symbol: `<UNK>`  
* **ደረጅታዊ** gold `ADJ` -> predicted `N` (WIC test, sent 2)  
  context: ትናንት የተከፈተው የኢሃዴግ አራተኛ [ደረጅታዊ] ጉባኤ በዛሬ ውሎው የጉባኤውን  
  observation symbol: `<UNK>`  
* **የተሻሻሉትን** gold `VREL` -> predicted `NPC` (WIC test, sent 3)  
  context: ቁጥጥር ኮሚሽን ሪፖርት ፣ [የተሻሻሉትን] የኢሃዴግ ፕሮግራምና መተዳደሪያ ደንብ  
  observation symbol: `<UNK-YEMI>`  
  training tags of this word: {'VREL': 1}  
* **መገለጫዎችና** gold `NC` -> predicted `N` (WIC test, sent 4)  
  context: ዝቅጠት አደጋ ፣ የአደጋው [መገለጫዎችና] ባለፉት አስር አመታት የተፈጸሙ  
  observation symbol: `<UNK-CONJ>`  

## 3 domain shift (WIC news -> GPAC)

* **እ** gold `INT` -> predicted `N` (GPAC manual, sent 1)  
  context: አቡሽ [እ] ጥሩ ልጅ መሆን አለብህ  
  observation symbol: `<UNK>`  
* **በጥላቻና** gold `NPC` -> predicted `NP` (GPAC manual, sent 2)  
  context: [በጥላቻና] በተካረረ መንገድ ከመጠላላት የማያስወጣ  
  observation symbol: `<UNK-PREP>`  
* **በተካረረ** gold `VP` -> predicted `NP` (GPAC manual, sent 2)  
  context: በጥላቻና [በተካረረ] መንገድ ከመጠላላት የማያስወጣ ብልሹ  
  observation symbol: `<UNK-PREP>`  
* **መሆኑስ** gold `VN` -> predicted `N` (GPAC manual, sent 2)  
  context: ከመጠላላት የማያስወጣ ብልሹ አካሄድ [መሆኑስ] ማን ሊክደው ይችላል ?  
  observation symbol: `<UNK>`  
* **ማን** gold `PRON` -> predicted `N` (GPAC manual, sent 2)  
  context: የማያስወጣ ብልሹ አካሄድ መሆኑስ [ማን] ሊክደው ይችላል ?  
  observation symbol: `<UNK>`  
* **የየራሳቸው** gold `PRONP` -> predicted `NP` (GPAC manual, sent 3)  
  context: መጻሕፍቱም እያንዳንዳቸው [የየራሳቸው] የሆነ የአጠናንና የሚነቀፉበት ጉዳዮች  
  observation symbol: `<UNK-YE>`  

## 4 rare tag

* **መካከል** gold `UNC` -> predicted `PREP` (WIC test, sent 12)  
  context: ድርጅቶች ከተጠየቀው 820 ሺ ኩንታል [መካከል] የአደጋ መከላከልና ዝግጁነት ኮሚሽን  
  training tags of this word: {'PREP': 211, 'ADV': 32, 'N': 11, 'UNC': 4}  
* **ይሁንና** gold `VC` -> predicted `CONJ` (WIC test, sent 31)  
  context: [ይሁንና] ኮሚሽኑ ከፍተኛ የሞተር ሳይክሎችና  
  training tags of this word: {'CONJ': 18, 'PRONC': 4, 'VC': 4, 'PRON': 2}  
* **አክለውም** gold `VC` -> predicted `VP` (WIC test, sent 54)  
  context: ዛሬ የሚያጠናቅቁት ጄሪ ሮውሊንግስ [አክለውም] መገናኛ ብዙሃን ሀብረተሰቡ ራሱን  
  training tags of this word: {'V': 1, 'ADV': 1, 'VP': 1}  
* **ያላቸውን** gold `UNC` -> predicted `VREL` (WIC test, sent 70)  
  context: እሉባቡር ዞኖች 23 አዋጭነት [ያላቸውን] የቱሪስት መስህቦች አስጠንቷል ።  
  training tags of this word: {'VREL': 27, 'VP': 15, 'V': 1}  

## 5 first-order limit (transition overrides word evidence)

* **በውጪ** gold `ADJP` -> predicted `NP` (WIC test, sent 9)  
  context: የሚውል 259 ሺ 946 የአሜሪካን ዶላር [በውጪ] ሀገር የሚኖሩ እትዮጵያዊያን መለገሳቸውን  
  training tags of this word: {'NP': 10, 'ADJP': 3}  
  B(gold)=1.56e-03 > B(pred)=3.73e-04: the emission favours the gold tag, but the single previous tag (N) pulled the path to NP  
* **መርጃ** gold `VN` -> predicted `N` (WIC test, sent 12)  
  context: ከቤት ንብረታቸው ለተፈናቀሉ ወገኖች [መርጃ] ከለጋሽ ድርጅቶች ከተጠየቀው 820 ሺ  
  training tags of this word: {'N': 11, 'VN': 1}  
  B(gold)=2.39e-04 > B(pred)=1.93e-04: the emission favours the gold tag, but the single previous tag (N) pulled the path to N  
* **ወስደው** gold `V` -> predicted `VP` (WIC test, sent 18)  
  context: ምርጥ ተዋናዮች የሆሊውድን ፈተና [ወስደው] ውጤት እየተጠባበቁ መሆኑን የጠቆሙት  
  training tags of this word: {'V': 8, 'VP': 2}  
  B(gold)=7.89e-04 > B(pred)=1.60e-04: the emission favours the gold tag, but the single previous tag (N) pulled the path to VP  
* **ያህል** gold `V` -> predicted `N` (WIC test, sent 21)  
  context: የጠቆመው ሃይማኖት አለሙ ለአብነት [ያህል] " ካሚንግቱ አሜሪካ" በተሰኘው ፊልም አጼ  
  training tags of this word: {'V': 40, 'UNC': 28, 'ADV': 13, 'N': 6}  
  B(gold)=3.94e-03 > B(pred)=1.05e-04: the emission favours the gold tag, but the single previous tag (NP) pulled the path to N  

## 6 tokenisation / preprocessing

* **260 ሺ** gold `NUMCR` -> predicted `NUMP` (WIC test, sent 8)  
  context: በውጪ የሚኖሩ ኢትዮጵያዊያን [260 ሺ] የሚጠጋ ዶላር ለገሱ ።  
  observation symbol: `<UNK-NUM>`  
* **"ላየንስ ጌት** gold `N` -> predicted `V` (WIC test, sent 16)  
  context: አቶ ተፈሪ ገለጻ በሆሊውድ ["ላየንስ ጌት] " የሚባለው ኩባንያ እትዮጵያውያንን  
  observation symbol: `<UNK-NOM>`  
* **"ቦዲጋርድና" "** gold `PUNC` -> predicted `N` (WIC test, sent 17)  
  context: በመሆኑም እትዮጵያውያኑ ["ቦዲጋርድና" "] ሮቢን ሁድ " በተሰኙ  
  observation symbol: `<UNK>`  
* **በ5ሺ 852** gold `NUMPC` -> predicted `NUMCR` (WIC test, sent 26)  
  context: አደጋዎች ከደረሰው ጉዳት መካከል [በ5ሺ 852] ሰዎች ላይ የደረሰው ከባድና  
  observation symbol: `<UNK-NUM>`  

## 7 smoothing (alpha)

* **አብዛኞቹ** gold `ADJ` -> predicted `N` (WIC validation)  
  context: ከተጀመሩት 12 ፕሮጀክቶች መካከል [አብዛኞቹ] ተጠናቅቀው 50ሺ ነዋሪዎችን ተጠቃሚ  
  alpha=1 predicts N; chosen alpha=0.01 gets ADJ  
* **50ሺ** gold `NUMCR` -> predicted `PUNC` (WIC validation)  
  context: ፕሮጀክቶች መካከል አብዛኞቹ ተጠናቅቀው [50ሺ] ነዋሪዎችን ተጠቃሚ ማድረጋቸው ተገለጸ  
  alpha=1 predicts PUNC; chosen alpha=0.01 gets NUMCR  
* **በልዩ** gold `ADJP` -> predicted `NP` (WIC validation)  
  context: [በልዩ] ዞኑ የቴክኒክ አገልግሎትና የከተማ  
  alpha=1 predicts NP; chosen alpha=0.01 gets ADJP  
* **በልዩ** gold `ADJP` -> predicted `ADJ` (WIC validation)  
  context: ለዋልታ እንፎርሜሽን ማእከል እንደገለጹት [በልዩ] ዞኑ 13 ቀበሌዎች ተገንብተው  
  alpha=1 predicts ADJ; chosen alpha=0.01 gets ADJP  

## Diagnostics

* Smoothing, WIC validation: accuracy alpha=1: 0.8140 vs alpha=0.01: 0.8461; recall on rare tags (<300 training tokens): 0.0902 vs 0.2932
* GPAC sample tokens containing a homophone letter absent from WIC: 5.70%
* GPAC unknown-token rate: 44.09% without vs 41.55% with homophone folding
