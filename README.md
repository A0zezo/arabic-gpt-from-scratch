# Arabic GPT from Scratch · جي بي تي عربي من الصفر

A small GPT-style language model written from scratch in PyTorch and trained from zero on
classical Arabic prose. No pretrained weights, no Hugging Face model, no fine-tuning of
somebody else's network: the tokenizer, the transformer, the training loop and the sampler
are all in this repository and were all written for this project.

مشروع صغير: موديل لغوي من نوع GPT مكتوب من الصفر بـ PyTorch، ومتدرّب من الأول على نصوص
عربية كلاسيكية. مفيش أوزان جاهزة ولا موديل من Hugging Face ولا fine-tune لموديل حد تاني —
التوكنيزر والترانسفورمر وحلقة التدريب والتوليد كلهم مكتوبين هنا.

---

## English

### What it is

- **Model**: decoder-only transformer, 1,346,880 parameters, 4 layers, 4 heads,
  160-dimensional embeddings, 128-token context, pre-LayerNorm blocks, learned positional
  embeddings, tied input/output embeddings, GELU feed-forward, causal self-attention.
- **Tokenizer**: BPE written from scratch (`minigpt/tokenizer.py`), 512 merges,
  vocabulary of 572 tokens, 2.27 characters per token.
- **Data**: 915,475 characters (174,417 words) of public-domain classical Arabic:
  *One Thousand and One Nights* (all four volumes on Arabic Wikisource) and Ibn al-Muqaffa's
  *Kalila wa-Dimna*. Source URLs, retrieval date (2026-12-06) and the exact cleaning steps are
  in [SOURCE.md](SOURCE.md); the text itself is committed under `data/corpus/`.
- **Training**: 2000 steps, batch 24 × 128 tokens, AdamW with warmup and cosine
  decay, on **CPU only**, 18 minutes.

### Real numbers from the training run

| | |
|---|---|
| Parameters | 1,346,880 |
| Corpus | 915,475 characters / 174,417 words |
| Tokens after BPE | 404,036 |
| Steps | 2000 |
| Tokens seen | 6,144,000 |
| Initial loss (step 0) | 6.3874 |
| Final train loss | 3.6251 |
| Final val loss | 4.1997 |
| Val perplexity | 66.7 |
| Training time (1 CPU core) | 18 min |

Loss curve (every 100th step of the log; the full log is `train_log.jsonl`):

```
step     0  loss 6.3874  lr 1.00e-05
step   100  loss 5.2986  lr 1.00e-03
step   200  loss 4.7954  lr 9.94e-04
step   300  loss 4.5726  lr 9.76e-04
step   400  loss 4.4157  lr 9.46e-04
step   500  loss 4.2533  lr 9.05e-04
step   600  loss 4.2695  lr 8.55e-04
step   700  loss 4.2567  lr 7.96e-04
step   800  loss 4.2535  lr 7.31e-04
step   900  loss 4.1319  lr 6.60e-04
step  1000  loss 4.0540  lr 5.87e-04
step  1100  loss 4.0228  lr 5.13e-04
step  1200  loss 3.9733  lr 4.40e-04
step  1300  loss 3.9179  lr 3.69e-04
step  1400  loss 3.7525  lr 3.04e-04
step  1500  loss 3.8746  lr 2.45e-04
step  1600  loss 3.8049  lr 1.95e-04
step  1700  loss 3.7288  lr 1.54e-04
step  1800  loss 3.6383  lr 1.24e-04
step  1900  loss 3.6270  lr 1.06e-04
```

### Samples (verbatim, nothing edited)

**temperature = 0.5**

```text
قال الملك: أيها الملك صدق أن أكله قليل مني.
قال الملك: لا تصيبني على الملك لا يعرفني عنك إلا ملوك القول إلا بقل لوماً من الخبرة إلا بمدة يصيامة ولا يموت. فلما سمعت كلام العفريت كلامي رأى ذلك قال لها: لا تسيك؟ قال دمنة: كيف ترى ما تراهدني. قال الملك: كيف تريد أن تصنعهلك، فلا يستطي أن يزال من الفيلسوف: فإن عدوصاً لا يصيع على حيث لا يبقى. وإنما ضربت له، ولا يلعون به، ويلك في العدل لا يتصنع، ولا يستطيع عن حولٌ، ولا يستعمل منه ما يستعمل به،
```

**temperature = 0.7**

```text
قال الملك: أيها الملك صدق أن أكله قولك مني.
قال الملك: ما لا ترى الملك إنما أخبر إلا أمن شأنى: إن الملك. قال الأسد لي أن تصيباً، كيف كان مدةً: إن الأسد إذا كان قد قرنعه، وأقى حقيقيةٍ ستتربةً يصيراً، فضحابه، واتفقه، والعملأمثوانه على الأنجال والعم. فتوجدم فيما يصيح الأسد؛ وإذكراً. فإن الرجل من ذويل على حيث لا يبغيته على الأنوان والجمال والفيل، ولا يقدر في العدويل والعراور الذي لا يستطر من الحزول ولا يستحسن والثنزال واتفق ما
```

**temperature = 0.8**

```text
قال الملك: أيها الملك صدق أن أكله قولك مني.
قال الملك: ما لا يدع الملك إنما ربقني في ذلك؟ قالت العليل الملك. قال الأسد: إن الأسد قد لا تستعدمه لا يصيبعه، وإن ذنب لتعو الأسد لي من يستتعرضى. قال دمنة: إن الملك: إن أضاءه أن يستقر به إلا كأنه مخرة؟ قال الملك: إنك كان ذلك من الأمص. قال الملك إن الأسد قال الملك: رأياً كأساوةٍ، ولا إن الرجل لا يصرف على حيث لا يكون شيئاً يصنعني شيئاً. قال دمنة: ! وإن كنت استعلم في الع دمنة، فإن الأسد لا يسترصنع من ذنب: أولٌ إذا كان أصحابه منه ما أصابه لم يت
```

**temperature = 1.0**

```text
قال الملك: أيها الملك صحاب أن أكله قولك مني.
وفي ذلك البراصان وضطن في غشيته وإبابه من شديداً وعند ذلك البحر وانصة المرجودة يجد من عقبون بها قبل عليه قطع الحراء على الملكة وشمالاً وخفها وعرفها سائره وفائرها وأدخلت النعمانته ثم دمشد على أكافقة الأمموام مدينتك في جاركة بزيساشتها عنها، وأخياطت على حيث ثوب وأمرته على باب الموسكب فلما رأى الشاب أن يقبض على الملك إلى الملك تصدراً عرفته نصف الحزول وبن سمارًا في البوم فنصرهن عد
```

**temperature = 1.2**

```text
قال الملك الملك بقت صحالة وأعل نصف من صديق وخلص الملك عمر بعظ الملك شركان قد ربعة الحمن ثم إن عت ممن شديقطعه تفكبحة المؤمنين وقعدت من عقبلت العربت العريت من الحران وكنتت ستتبعها على السيرة تكيمة اللست ملوكًا يدهبيد عن البوم ثم دمت عميامتتموطريميت فراحت خرج، ثم دخلت غانصتاية وتجرفت إليها على العبد الذي حيث لا تعرفت ما كان إلا بالجواري والجمال والنافض الذي جني في العجوز إلى سيدت أخاثك وأطلها إلى أنها طول النهر فحضرت الحمين وباتكلام وهي ت
```

### How to run

```bash
pip install -r requirements.txt
cat data/corpus/*.txt > corpus.txt      # or: python scripts/fetch_corpus.py

# 1. tokenizer (writes checkpoints/tokenizer.json and data/tokens.pt)
python scripts/build_tokenizer.py --corpus corpus.txt --merges 512

# 2. train on CPU (~18 min for the run described above)
python train.py --steps 2000 --batch-size 24 --block-size 128 \
    --n-layer 4 --n-head 4 --n-embd 160 --lr 1e-3 --out checkpoints/model.pt

# 3. generate
python sample.py --prompt "قال الملك" --temperature 0.8 --top-k 40 --max-new-tokens 200
python sample.py --prompt "قال الملك" --temperature 0.5 --max-new-tokens 200 --samples 3

# 4. tests (model shapes, causal masking, sampler determinism, tokenizer round-trip)
python -m unittest discover -s tests -v
```

The trained checkpoint is not committed to git. It is attached to the
[v1.0-weights release](#download-the-trained-weights) below; the training command above reproduces
it, and `samples.md` holds verbatim output from the original run.

### Download the trained weights

The 2000-step checkpoint is attached to the
[v1.0-weights release](https://github.com/A0zezo/arabic-gpt-from-scratch/releases/tag/v1.0-weights)
as a weights-only file: `model_state` and `config`, no optimizer state, 5.4 MB. Download it, check
it, and generate text without training:

```bash
curl -LO https://github.com/A0zezo/arabic-gpt-from-scratch/releases/download/v1.0-weights/arabic-gpt-weights-v1.0.pt
curl -LO https://github.com/A0zezo/arabic-gpt-from-scratch/releases/download/v1.0-weights/arabic-gpt-weights-v1.0.pt.sha256
sha256sum -c arabic-gpt-weights-v1.0.pt.sha256
pip install -r requirements.txt
python sample.py --checkpoint arabic-gpt-weights-v1.0.pt --prompt "قال الملك" --temperature 0.8 --top-k 40 --max-new-tokens 200
```

SHA-256: `045a1d12e438fb4a6cfaf4b01c36ec4fbaf6d547c37320761dcf792c4e083615`

The file loads with the tokenizer committed at `checkpoints/tokenizer.json`, and `sample.py` picks
up both. This run finished at train loss 3.7459 and val loss 4.0771 (perplexity 59.0) in 10.6
minutes on one CPU core. A training run of your own will land close to, not exactly on, those
numbers: batch order and library versions differ, which is also why this checkpoint and
`samples.md` do not match token for token. Everything under [What it does badly](#what-it-does-badly)
applies to this file exactly as it does to a fresh run.

### What it does badly

This is a learning project, not an assistant. Be honest about what it can and cannot do:

- It has no idea what a question is. It continues text in the style of *One Thousand and One
  Nights*; it cannot answer questions, follow instructions, or hold a conversation.
- Long generations drift: sentences stop making sense, names change mid-story, and after a few
  hundred characters it can collapse into repetition of a single phrase.
- The corpus is 915k characters, so it memorises fragments of the source and mixes them into
  new text. Anything it produces that looks like real prose is usually the corpus recombined.
- Vocabulary is tiny (572 tokens). Rare words, modern vocabulary, numbers and anything
  outside classical narrative Arabic come out mangled or as `<unk>`.
- At low temperature it repeats; at high temperature it produces word salad. The interesting
  range for this checkpoint is roughly 0.6-0.9.
- The checkpoint is 1,346,880 parameters trained for 18 minutes on one CPU core.
  A modern LLM is four to five orders of magnitude larger.

### Repo layout

```
minigpt/model.py        the transformer (attention, blocks, sampling)
minigpt/tokenizer.py    BPE tokenizer: training, encode, decode, save/load
train.py                training loop, LR schedule, checkpointing, resumable
sample.py               CLI: prompt in, continuation out
scripts/build_tokenizer.py   train the tokenizer and tokenise the corpus
scripts/fetch_corpus.py      download + clean the corpus from Arabic Wikisource
tests/test_model.py     shape, causal-mask, gradient and sampler tests
tests/test_tokenizer.py tokenizer tests
data/corpus/            the training text, one file per source document (see below)
data/SOURCE.md          where the text came from and what cleaning was applied
checkpoints/tokenizer.json   vocabulary + merge list
samples.md              verbatim output from the run described here
```

The corpus is stored as one text file per source document under `data/corpus/`
(some volumes split in two to keep each file small). Reassemble it with:

```bash
cat data/corpus/*.txt > corpus.txt
```

or re-download it from the original source with `python scripts/fetch_corpus.py`.

### Licence and attribution

Code: MIT. Text: public domain (the Arabic *One Thousand and One Nights* and *Kalila wa-Dimna*),
digitised by Arabic Wikisource contributors under CC BY-SA; see [SOURCE.md](SOURCE.md).

---

## بالعربي

### إيه ده بالظبط

- **الموديل**: transformer من نوع decoder-only، 1,346,880 باراميتر، 4 طبقات، 4 هيدات،
  أبعاد 160، سياق 128 توكن، LayerNorm قبل كل بلوك، positional embeddings متعلمة،
  ربط أوزان الإدخال والإخراج، وattention سببي (كل توكن بيشوف اللي قبله بس).
- **التوكنيزر**: BPE مكتوب من الصفر في `minigpt/tokenizer.py`، 512 عملية دمج، حجم قاموس 572
  توكن، و2.27 حرف لكل توكن في المتوسط.
- **الداتا**: 915,475 حرف (174,417 كلمة) من نصوص عربية كلاسيكية في الملكية العامة:
  ألف ليلة وليلة (الأجزاء الأربعة من ويكي مصدر) وكليلة ودمنة لابن المقفع. روابط المصدر
  وتاريخ التحميل (2026-12-06) وخطوات التنظيف كلها في [SOURCE.md](SOURCE.md)، والنص نفسه
  موجود في `data/corpus/`.
- **التدريب**: 2000 خطوة، batch 24 × 128 توكن، AdamW مع warmup وcosine،
  على **CPU بس**، في 18 دقيقة.

### أرقام حقيقية من التشغيل

| | |
|---|---|
| عدد الباراميترز | 1,346,880 |
| حجم النص | 915,475 حرف / 174,417 كلمة |
| عدد التوكنز بعد BPE | 404,036 |
| عدد الخطوات | 2000 |
| إجمالي التوكنز اللي اتدرّب عليها | 6,144,000 |
| الـ loss في أول خطوة | 6.3874 |
| الـ loss النهائي على التدريب | 3.6251 |
| الـ loss النهائي على التحقق | 4.1997 |
| perplexity على التحقق | 66.7 |
| وقت التدريب (كور واحد) | 18 دقيقة |

### نماذج من الإخراج (منقولة بالحرف)

**temperature = 0.5**

```text
قال الملك: أيها الملك صدق أن أكله قليل مني.
قال الملك: لا تصيبني على الملك لا يعرفني عنك إلا ملوك القول إلا بقل لوماً من الخبرة إلا بمدة يصيامة ولا يموت. فلما سمعت كلام العفريت كلامي رأى ذلك قال لها: لا تسيك؟ قال دمنة: كيف ترى ما تراهدني. قال الملك: كيف تريد أن تصنعهلك، فلا يستطي أن يزال من الفيلسوف: فإن عدوصاً لا يصيع على حيث لا يبقى. وإنما ضربت له، ولا يلعون به، ويلك في العدل لا يتصنع، ولا يستطيع عن حولٌ، ولا يستعمل منه ما يستعمل به،
```

**temperature = 0.7**

```text
قال الملك: أيها الملك صدق أن أكله قولك مني.
قال الملك: ما لا ترى الملك إنما أخبر إلا أمن شأنى: إن الملك. قال الأسد لي أن تصيباً، كيف كان مدةً: إن الأسد إذا كان قد قرنعه، وأقى حقيقيةٍ ستتربةً يصيراً، فضحابه، واتفقه، والعملأمثوانه على الأنجال والعم. فتوجدم فيما يصيح الأسد؛ وإذكراً. فإن الرجل من ذويل على حيث لا يبغيته على الأنوان والجمال والفيل، ولا يقدر في العدويل والعراور الذي لا يستطر من الحزول ولا يستحسن والثنزال واتفق ما
```

**temperature = 0.8**

```text
قال الملك: أيها الملك صدق أن أكله قولك مني.
قال الملك: ما لا يدع الملك إنما ربقني في ذلك؟ قالت العليل الملك. قال الأسد: إن الأسد قد لا تستعدمه لا يصيبعه، وإن ذنب لتعو الأسد لي من يستتعرضى. قال دمنة: إن الملك: إن أضاءه أن يستقر به إلا كأنه مخرة؟ قال الملك: إنك كان ذلك من الأمص. قال الملك إن الأسد قال الملك: رأياً كأساوةٍ، ولا إن الرجل لا يصرف على حيث لا يكون شيئاً يصنعني شيئاً. قال دمنة: ! وإن كنت استعلم في الع دمنة، فإن الأسد لا يسترصنع من ذنب: أولٌ إذا كان أصحابه منه ما أصابه لم يت
```

**temperature = 1.0**

```text
قال الملك: أيها الملك صحاب أن أكله قولك مني.
وفي ذلك البراصان وضطن في غشيته وإبابه من شديداً وعند ذلك البحر وانصة المرجودة يجد من عقبون بها قبل عليه قطع الحراء على الملكة وشمالاً وخفها وعرفها سائره وفائرها وأدخلت النعمانته ثم دمشد على أكافقة الأمموام مدينتك في جاركة بزيساشتها عنها، وأخياطت على حيث ثوب وأمرته على باب الموسكب فلما رأى الشاب أن يقبض على الملك إلى الملك تصدراً عرفته نصف الحزول وبن سمارًا في البوم فنصرهن عد
```

**temperature = 1.2**

```text
قال الملك الملك بقت صحالة وأعل نصف من صديق وخلص الملك عمر بعظ الملك شركان قد ربعة الحمن ثم إن عت ممن شديقطعه تفكبحة المؤمنين وقعدت من عقبلت العربت العريت من الحران وكنتت ستتبعها على السيرة تكيمة اللست ملوكًا يدهبيد عن البوم ثم دمت عميامتتموطريميت فراحت خرج، ثم دخلت غانصتاية وتجرفت إليها على العبد الذي حيث لا تعرفت ما كان إلا بالجواري والجمال والنافض الذي جني في العجوز إلى سيدت أخاثك وأطلها إلى أنها طول النهر فحضرت الحمين وباتكلام وهي ت
```

### طريقة التشغيل

```bash
pip install -r requirements.txt
cat data/corpus/*.txt > corpus.txt
python scripts/build_tokenizer.py --corpus corpus.txt --merges 512
python train.py --steps 2000 --batch-size 24 --block-size 128 \
    --n-layer 4 --n-head 4 --n-embd 160 --lr 1e-3 --out checkpoints/model.pt
python sample.py --prompt "قال الملك" --temperature 0.8 --top-k 40 --max-new-tokens 200
python -m unittest discover -s tests -v
```

الـ checkpoint نفسه مش مرفوع في الريبو، لكنه مرفق في ريلز `v1.0-weights` (القسم اللي تحت)؛
وأمر التدريب اللي فوق بيعيد إنتاجه في حدود 18 دقيقة، و`samples.md` فيه إخراج حقيقي منقولة بالحرف
من التشغيل الأصلي.

### تحميل الأوزان المتدرّبة

الـ checkpoint بتاع الـ 2000 خطوة مرفق في
[ريلز v1.0-weights](https://github.com/A0zezo/arabic-gpt-from-scratch/releases/tag/v1.0-weights)
كملف أوزان بس: `model_state` و`config`، من غير optimizer state، وحجمه 5.4 ميجا. نزّله واتأكد منه
وولّد نص من غير تدريب:

```bash
curl -LO https://github.com/A0zezo/arabic-gpt-from-scratch/releases/download/v1.0-weights/arabic-gpt-weights-v1.0.pt
curl -LO https://github.com/A0zezo/arabic-gpt-from-scratch/releases/download/v1.0-weights/arabic-gpt-weights-v1.0.pt.sha256
sha256sum -c arabic-gpt-weights-v1.0.pt.sha256
pip install -r requirements.txt
python sample.py --checkpoint arabic-gpt-weights-v1.0.pt --prompt "قال الملك" --temperature 0.8 --top-k 40 --max-new-tokens 200
```

SHA-256: `045a1d12e438fb4a6cfaf4b01c36ec4fbaf6d547c37320761dcf792c4e083615`

الملف بيشتغل بالتوكنيزر الموجود في `checkpoints/tokenizer.json`، و`sample.py` بياخد الاتنين لوحده.
التشغيل ده خلص بـ train loss 3.7459 وval loss 4.0771 (perplexity 59.0) في 10.6 دقيقة على كور
واحد. لو دربت من جديد، الأرقام هتكون قريبة بس مش نفسها بالظبط، لأن ترتيب الـ batches وإصدارات
المكتبات بتختلف؛ وده كمان سبب إن الملف ده و`samples.md` مش متطابقين توكن بتوكن. كل اللي مكتوب
تحت في "بيضعف في إيه" بينطبق على الملف ده زي أي تدريب جديد.

### بيضعف في إيه

ده مشروع تعليمي، مش مساعد:

- مابيفهمش السؤال. بيكمّل نص على نمط ألف ليلة وليلة، ومش بيعرف يجاوب ولا ينفّذ تعليمات.
- في النصوص الطويلة بيهيس: الأسماء بتتغير في نص القصة، والمعنى بيسيح، وبعد كام سطر ممكن
  يفضل يكرر نفس الجملة.
- النص 915 ألف حرف بس، فالموديل بيحفظ أجزاء من المصدر ويعيد تركيبها. أي جملة سليمة بتطلع
  منه هي غالباً منقول من الداتا ومتجمّع بطريقة جديدة.
- القاموس صغير (572 توكن)، فالكلمات النادرة والمصطلحات الحديثة والأرقام بتطلع مشوّشة.
- على temperature واطي بيكرر، وعلى عالي بيطلع كلام مفيش منه معنى. المدى المعقول للموديل ده
  حوالي 0.6 إلى 0.9.
- 1,346,880 باراميتر و18 دقيقة تدريب على كور واحد. أي LLM حديث أكبر منه بأربع
  أو خمس مراتب تقريبًا.

### الترخيص

الكود: MIT. النصوص: ملكية عامة (ألف ليلة وليلة وكليلة ودمنة)، ومصدرها الرقمي من ويكي مصدر
تحت CC BY-SA، التفاصيل في [SOURCE.md](SOURCE.md).
