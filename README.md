# Multilingual Sentence Probability Scoring

A Python command-line tool for estimating sentence log-likelihood, pseudo-log-likelihood and information content using pretrained multilingual language models. It accepts UTF-8 text with one sentence per line and produces a CSV file containing numerical scores, without reproducing the input sentences.

## Features

- Autoregressive scoring with XGLM (564M parameters).
- Conventional multilingual BERT pseudo-log-likelihood (PLL).
- Within-word left-to-right PLL (PLL-word-l2r; Kauf and Ivanova, 2023).
- Automatic Apple Metal (MPS), NVIDIA CUDA or CPU device selection.
- Batched masked-token inference, progress bars and resumable checkpoints.
- Model-specific training-language coverage flags and non-blocking warnings.
- Total and per-subword scores in nats and bits, plus within-language standardisation.

## Installation

Place `score_sentences.py` in your working directory. Python 3.11 is a suggested starting point. In a new Conda environment:

```bash
conda create -n sentence-scoring -c conda-forge python=3.11
conda activate sentence-scoring
conda install -c conda-forge pytorch transformers pandas numpy sentencepiece protobuf tqdm
```

If you already have a suitable Python environment, only the last command is necessary. The first run downloads the pretrained model weights from Hugging Face; subsequent runs can use the local cache. Internet access and sufficient disk space and memory are required for the initial setup. For platform-specific PyTorch installation instructions, see [PyTorch](https://pytorch.org/get-started/locally/).

## Input

Create a UTF-8 plain-text file, for example `sentences.txt`:

```text
The dog chased the cat.
The cat was chased by the dog.
Colourless green ideas sleep furiously.
```

Blank lines are ignored, surrounding whitespace is removed, and duplicate sentences are retained. Sentence identifiers correspond to original line numbers (starting at 1), including gaps caused by blank lines. Sentences are scored independently, without preceding discourse context.

## Usage

Compute all three measures:

```bash
python score_sentences.py sentences.txt --lang en
```

The language identifier is optional metadata, not a conditioning input to the models. Use two-letter ISO 639-1 codes where available and three-letter codes otherwise (e.g. `ast`). Codes are stripped of surrounding whitespace and converted to lowercase; the script accepts two or three ASCII letters but does not validate membership in the ISO registry. The identifier applies to the entire input file. For multilingual corpora, process each language in a separate file if language-specific standardisation is required. The models are not fine-tuned or translated for individual languages.

Select methods, change the output path, or adjust the masking batch size:

```bash
python score_sentences.py sentences.txt --methods xglm
python score_sentences.py sentences.txt --methods bert_l2r
python score_sentences.py sentences.txt --methods bert bert_l2r
python score_sentences.py sentences.txt --lang en --output results.csv --batch-size 16
```

### Command-line options

| Argument | Default | Description |
| --- | --- | --- |
| `input` | Required | UTF-8 text file, one sentence per line |
| `--lang` | Empty | Language code, e.g. `en`, `es`, `fi`, `ast` |
| `--output` | `<input stem>.scores.csv` | Output CSV path |
| `--methods` | `xglm bert bert_l2r` | One or more scoring methods |
| `--batch-size` | `8` | Number of masked variants per BERT batch |
| `--device` | `auto` | `auto`, `mps`, `cuda`, or `cpu` |
| `--checkpoint-every` | `10` | Save after this many newly scored sentences |
| `--help` | — | Show command-line help |

Automatic device selection prefers MPS, then CUDA, then CPU. Reduce the batch size if BERT inference runs out of memory. The batch size does not affect XGLM scoring, which processes sentences individually.

## Python library interface

The same module can be imported without parsing command-line arguments or loading models. Place `score_sentences.py` on your Python import path (for example, in the directory containing your notebook or script).

```python
from score_sentences import score_sentence, SentenceScorer

result = score_sentence("This is an example sentence.", lang="en")
print(result["log_p_xglm"])
```

For repeated calls, reuse a scorer to keep models in memory. Both BERT methods share a single loaded BERT model.

```python
scorer = SentenceScorer(methods=["xglm", "bert", "bert_l2r"],
                        device="auto", batch_size=8)
for sentence in ["This is a sentence.", "This is another sentence."]:
    print(scorer.score_sentence(sentence, lang="en"))
```

Both interfaces accept optional language codes, method selection, device and batch size (the latter three are set at construction for `SentenceScorer`). Models load lazily. Results are dictionaries containing `lang`, all three language coverage flags, and the selected methods' `log_p_*`, `n_tokens_*`, `I_*`, `mean_log_p_*` and `mean_I_*` values. Missing language flags are `None`. Within-language z-scores are not returned for a single sentence because they require a sample of sentences. Unsupported languages warn but are still scored. No files or checkpoints are written by the library interface. The existing command-line interface is unchanged.

## Output

By default, `sentences.txt` produces `sentences.scores.csv` and `sentences.scores.csv.sha256`. The CSV does not contain the original sentence text.

| Column | Description |
| --- | --- |
| `sentence_id` | Original input line number |
| `lang` | Optional language label |
| `supported_xglm` | Whether the language is in the embedded XGLM training-language list |
| `supported_bert` | Whether the language is in the embedded multilingual BERT training-language list |
| `supported_bert_l2r` | Same coverage flag as `supported_bert` |
| `log_p_*` | Total log-likelihood or pseudo-log-likelihood (natural logarithms; nats) |
| `n_tokens_*` | Number of scored subword tokens |
| `I_*` | Total surprisal or pseudo-surprisal (bits) |
| `mean_log_p_*` | Mean log-likelihood or pseudo-log-likelihood per subword (nats) |
| `mean_I_*` | Mean surprisal or pseudo-surprisal per subword (bits) |
| `z_I_*` | Within-language standardised total information content |

The suffix `*` is replaced by `xglm`, `bert`, or `bert_l2r`, depending on the selected methods. Larger information-content values indicate lower predictability under the corresponding model. Standardised scores use the sample standard deviation; they are undefined for singleton groups or groups with zero variance.

### Checkpointing and resumption

Run the same command again to resume an interrupted computation. Keep the output CSV and its `.sha256` companion together. The hash verifies that the original input file has not changed, and the script checks line identifiers and language labels. To score modified input, choose a new output filename. Coverage flags are recomputed on resumption, including for older checkpoints that lack them, without rescoring completed sentences. Derived measures are recomputed after each method completes; they may be incomplete in an interrupted run.

## Language coverage

All three coverage flags are written regardless of the selected scoring methods. `True` indicates membership in the corresponding embedded training-language list; `False` indicates absence from that list. If `--lang` is omitted, the flags are missing (empty CSV fields). Unsupported languages trigger warnings for selected methods but scoring continues. The two BERT flags are identical because both methods use the same model.

For coverage lookup only, `no` is mapped to `nb` and the legacy code `sh` to `hbs`. The supplied language label (normalised to lowercase) is retained in the output.

### Embedded language lists

The following lists reproduce the current script's constants, rather than an independent audit of the training corpora.

**XGLM-564M (30 embedded codes):** [Model documentation](https://huggingface.co/facebook/xglm-564M).

```text
ar bg bn ca de el en es et eu fi fr
hi ht id it ja ko my pt qu ru sw ta
te th tr ur vi zh
```

**Multilingual BERT (103 embedded codes):** [Model documentation](https://github.com/google-research/bert/blob/master/multilingual.md).

```text
af an ar ast az azb ba bar be bg bn bpy
br bs ca ce ceb cs cv cy da de el en
es et eu fa fi fr fy ga gl gu hbs he
hi hr ht hu hy id io is it ja jv ka
kk kn ko ky la lb lmo lt lv mg min mk
ml mn mr ms my nb nds ne new nl nn oc
pa pl pms pnb pt ro ru scn sco sk sl sq
sr su sv sw ta te tg th tl tr tt uk
ur uz vi vo war yo zh
```

### Example coverage flags

| `--lang` | `supported_xglm` | `supported_bert` | `supported_bert_l2r` |
| --- | --- | --- | --- |
| `en` | True | True | True |
| `nl` | False | True | True |
| `ast` | False | True | True |
| `qu` | True | False | False |
| `sa` | False | False | False |
| Omitted | Missing | Missing | Missing |

Coverage flags are metadata, not evidence of reliable probability estimation. A model can produce scores for languages absent from its documented training list, and inclusion does not guarantee scoring quality.

## Scoring methods

### 1. Autoregressive log-likelihood (`xglm`)

Uses [`facebook/xglm-564M`](https://huggingface.co/facebook/xglm-564M) (Lin et al., 2022). For subword tokens $w_1,\ldots,w_n$, the score is

```math
\ell_{\mathrm{XGLM}}(s)=\sum_{i=1}^{n}\ln p_\theta(w_i\mid w_{\lt i}).
```

**Principle.** An autoregressive language model predicts each token from its preceding context only. The chain rule of probability therefore gives the likelihood of the observed token sequence as a product of conditional probabilities. Taking natural logarithms turns this product into a sum and avoids numerical underflow. Here, the units are XGLM subword tokens, not necessarily orthographic words. Punctuation is scored as part of the token sequence.

For example, assuming the illustrative sentence `The dog barked.` is tokenised into four pieces, the factors are:

```math
p_\theta(\text{The}\mid c)\,p_\theta(\text{dog}\mid c,\text{The})\,p_\theta(\text{barked}\mid c,\text{The dog})\,p_\theta(\text{.}\mid c,\text{The dog barked}),
```

where $c$ is the initial context token. Actual token boundaries depend on the tokenizer.

**Implementation.** The script tokenises the sentence without automatically adding special tokens, prepends the EOS token as the initial context, and runs a single forward pass. Causal attention prevents each prediction from accessing later tokens, even though the entire sequence is supplied at once. The logits at each position predict the next token; the script applies log-softmax over the vocabulary, selects the log-probability of the observed next token and sums these values. No sampling or generation is involved.

The model receives an initial EOS context token. The observed token log-probabilities are extracted using log-softmax and summed. The final EOS probability is excluded, so this is the likelihood of the observed token sequence as a continuation, not the probability of generating exactly that sentence and terminating.

### 2. Conventional pseudo-log-likelihood (`bert`)

Uses [`bert-base-multilingual-cased`](https://huggingface.co/bert-base-multilingual-cased) (Devlin et al., 2019), following Salazar et al. (2020). Each subword token is masked individually, and the probability assigned to the original token is evaluated given the remaining sentence:

```math
\ell_{\mathrm{BERT}}(s)=\sum_{i=1}^{n}\ln p_\theta(w_i\mid s_{\setminus i}).
```

**Principle.** BERT is trained to reconstruct masked tokens using context on both sides. Unlike an autoregressive model, it does not directly provide a chain-rule factorisation of a sentence probability. Conventional PLL instead evaluates how predictable each observed token is when the other tokens are visible. In the equation above, the notation denotes replacement of token $i$ with `[MASK]`, not deletion of that token.

For an illustrative four-token sentence, the script constructs the following inputs (boundary tokens omitted here for readability):

| Masked input | Token whose probability is evaluated |
| --- | --- |
| `[MASK] dog barked .` | `The` |
| `The [MASK] barked .` | `dog` |
| `The dog [MASK] .` | `barked` |
| `The dog barked [MASK]` | `.` |

**Implementation.** The multilingual BERT WordPiece tokenizer adds its usual boundary tokens. For each non-special token position, the script constructs a copy of the input with that position masked. It processes these copies in batches, extracts the vocabulary logits at the target position, applies log-softmax and accumulates the log-probabilities assigned to the original tokens. A sentence containing $n$ scored tokens requires $n$ masked variants, which can be evaluated in batches of size `--batch-size`.

Special boundary tokens are excluded from scoring. Because the model uses bidirectional context, this score is not a normalised joint sentence probability. Exponentiating the sum produces a product of masked-token conditional probabilities, not a probability distribution over sentences. The score can nevertheless serve as a measure of contextual predictability or acceptability.

**Subword leakage.** If a word is split into several WordPieces, masking just one piece leaves the other pieces visible. These can reveal much of the identity of the word, making reconstruction artificially easy relative to prediction from the surrounding words. This motivates the third method.

### 3. Within-word left-to-right PLL (`bert_l2r`)

Uses the same multilingual BERT model, following Kauf and Ivanova (2023). When predicting a subword, the target and all subsequent subwords of the same pre-tokenised word are masked. Earlier subwords and the rest of the sentence remain visible.

**Principle.** PLL-word-l2r modifies the masking schedule to reduce the within-word information leakage identified by Kauf and Ivanova (2023). The first piece must be predicted without seeing any piece of the target word; later pieces may use the already revealed prefix of that word. All other words, including words following the target word, remain visible. This is left-to-right prediction *within* a word, not left-to-right prediction of the sentence as a whole.

For example, for a hypothetical three-piece word:

| Target | Conventional PLL | PLL-word-l2r |
| --- | --- | --- |
| First piece | `[MASK] B C` | `[MASK] [MASK] [MASK]` |
| Second piece | `A [MASK] C` | `A [MASK] [MASK]` |
| Third piece | `A B [MASK]` | `A B [MASK]` |

Writing $u_j$ for the $j$th pre-tokenised unit and $w_{j,r}$ for its $r$th subword, the score is

```math
\ell_{\mathrm{l2r}}(s)=\sum_j\sum_r\ln p_\theta(w_{j,r}\mid u_{\setminus j},w_{j,\lt r}).
```

The notation abstracts away from the masked positions present in the actual model input. Word groups are obtained from the fast tokenizer's `word_ids()` alignment, not from a language-specific morphological analyser. This procedure reduces information leakage from subsequent subwords, but remains a pseudo-likelihood.

**Implementation.** The script obtains the final token position of each pre-tokenised unit from the fast tokenizer alignment. For every target position it masks the contiguous span from that position to the end of its unit, evaluates the model, and extracts only the probability of the target piece. The next variant reveals one additional piece of the unit. As in conventional PLL, there is one variant per scored subword and the variants are processed in batches. The model weights and tokenizer are unchanged; only the masking schedule differs.

For a unit containing a single subword, the two BERT methods use exactly the same masked input. For multi-piece units, PLL-word-l2r removes the additional right-hand pieces from the visible context. It need not produce a lower score for every individual sentence, and it does not remove differences in tokenisation across languages. In particular, tokenizer word groups need not correspond to linguistic words in every writing system.

### Comparing the three methods

| Property | XGLM | BERT PLL | BERT PLL-word-l2r |
| --- | --- | --- | --- |
| Context from preceding words | Yes | Yes | Yes |
| Context from following words | No | Yes | Yes |
| Later pieces of target word visible | No | Yes | No |
| Scoring inputs per sentence | One | One per scored token | One per scored token |
| Chain-rule sequence likelihood | Yes (without termination) | No | No |

XGLM is the natural choice when the intended quantity is incremental sequence likelihood or left-to-right surprisal. The two BERT measures instead assess predictability given bidirectional sentence context; PLL-word-l2r is designed to reduce the specific bias introduced by revealing later pieces of a split word. Comparing the two BERT measures isolates the change in masking schedule while holding the pretrained model and tokenisation fixed. Comparing XGLM with either BERT measure additionally changes the model architecture, training corpus, objective and tokenizer, so differences cannot be attributed solely to the direction of context.

For statistical analyses, the total log scores are additive across scored tokens and typically depend strongly on sentence length. Per-token means and within-language standardisation provide alternative summaries but do not make scores from different tokenizers or model families equivalent probabilities. Use the BERT measures as pseudo-log-likelihood predictors rather than interpreting them as calibrated sentence probabilities.

### Information content

For each method $M$, total information content in bits is

```math
I_M(s)=-\frac{\ell_M(s)}{\ln 2}.
```

Mean information content divides this quantity by the number of scored subwords. Standardisation subtracts the within-language sample mean and divides by the sample standard deviation.

## Research considerations and limitations

- The models are multilingual, not explicitly conditioned on a supplied language identifier. Training coverage and tokenisation quality vary across languages.
- BERT PLL scores are not normalised sentence probabilities. XGLM and BERT scores need not be directly comparable in magnitude.
- Total information content depends on sentence length. Within-language standardisation does not remove this dependence. Consider controlling for sentence length explicitly in statistical analyses.
- If combining multiple files from the same language, recompute standardised scores after combining them.
- Sentences exceeding a model's context window raise an error rather than being silently truncated.
- Model revisions and dependency versions are not pinned in the script. Record these, along with device and scoring settings, for reproducible research.
- The script has not been validated through end-to-end neural inference in the environment where this README was prepared.

## References

- Lin, X. V., et al. (2022). [Few-shot learning with multilingual generative language models](https://arxiv.org/abs/2112.10668). *Proceedings of EMNLP 2022*.
- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: Pre-training of deep bidirectional transformers for language understanding](https://aclanthology.org/N19-1423/). *Proceedings of NAACL-HLT 2019*, 4171–4186.
- Salazar, J., Liang, D., Nguyen, T. Q., & Kirchhoff, K. (2020). [Masked language model scoring](https://aclanthology.org/2020.acl-main.240/). *Proceedings of ACL 2020*, 2699–2712.
- Kauf, C., & Ivanova, A. A. (2023). [A better way to do masked language model scoring](https://aclanthology.org/2023.acl-short.80/). *Proceedings of ACL 2023 (Volume 2: Short Papers)*, 925–935.

## Licence

No software licence has been specified for this repository. The pretrained models and dependencies are subject to their respective licences and terms.

## Appendix: Language codes and names

The table lists every code in the script’s embedded coverage lists, plus the two accepted aliases. Codes use ISO 639-1 where available and ISO 639-3 otherwise, with `hbs` preferred over the deprecated `sh`. Coverage is membership in the script’s lists, not a guarantee of scoring accuracy.

| Code | Language | XGLM | Multilingual BERT (both methods) |
| --- | --- | --- | --- |
| `af` | Afrikaans | No | Yes |
| `an` | Aragonese | No | Yes |
| `ar` | Arabic | Yes | Yes |
| `ast` | Asturian | No | Yes |
| `az` | Azerbaijani | No | Yes |
| `azb` | South Azerbaijani | No | Yes |
| `ba` | Bashkir | No | Yes |
| `bar` | Bavarian | No | Yes |
| `be` | Belarusian | No | Yes |
| `bg` | Bulgarian | Yes | Yes |
| `bn` | Bengali | Yes | Yes |
| `bpy` | Bishnupriya Manipuri | No | Yes |
| `br` | Breton | No | Yes |
| `bs` | Bosnian | No | Yes |
| `ca` | Catalan | Yes | Yes |
| `ce` | Chechen | No | Yes |
| `ceb` | Cebuano | No | Yes |
| `cs` | Czech | No | Yes |
| `cv` | Chuvash | No | Yes |
| `cy` | Welsh | No | Yes |
| `da` | Danish | No | Yes |
| `de` | German | Yes | Yes |
| `el` | Greek | Yes | Yes |
| `en` | English | Yes | Yes |
| `es` | Spanish | Yes | Yes |
| `et` | Estonian | Yes | Yes |
| `eu` | Basque | Yes | Yes |
| `fa` | Persian | No | Yes |
| `fi` | Finnish | Yes | Yes |
| `fr` | French | Yes | Yes |
| `fy` | West Frisian | No | Yes |
| `ga` | Irish | No | Yes |
| `gl` | Galician | No | Yes |
| `gu` | Gujarati | No | Yes |
| `hbs` | Serbo-Croatian | No | Yes |
| `he` | Hebrew | No | Yes |
| `hi` | Hindi | Yes | Yes |
| `hr` | Croatian | No | Yes |
| `ht` | Haitian Creole | Yes | Yes |
| `hu` | Hungarian | No | Yes |
| `hy` | Armenian | No | Yes |
| `id` | Indonesian | Yes | Yes |
| `io` | Ido | No | Yes |
| `is` | Icelandic | No | Yes |
| `it` | Italian | Yes | Yes |
| `ja` | Japanese | Yes | Yes |
| `jv` | Javanese | No | Yes |
| `ka` | Georgian | No | Yes |
| `kk` | Kazakh | No | Yes |
| `kn` | Kannada | No | Yes |
| `ko` | Korean | Yes | Yes |
| `ky` | Kirghiz | No | Yes |
| `la` | Latin | No | Yes |
| `lb` | Luxembourgish | No | Yes |
| `lmo` | Lombard | No | Yes |
| `lt` | Lithuanian | No | Yes |
| `lv` | Latvian | No | Yes |
| `mg` | Malagasy | No | Yes |
| `min` | Minangkabau | No | Yes |
| `mk` | Macedonian | No | Yes |
| `ml` | Malayalam | No | Yes |
| `mn` | Mongolian | No | Yes |
| `mr` | Marathi | No | Yes |
| `ms` | Malay (macrolanguage) | No | Yes |
| `my` | Burmese | Yes | Yes |
| `nb` | Norwegian Bokmål | No | Yes |
| `nds` | Low German / Low Saxon | No | Yes |
| `ne` | Nepali (macrolanguage) | No | Yes |
| `new` | Newari | No | Yes |
| `nl` | Dutch | No | Yes |
| `nn` | Norwegian Nynorsk | No | Yes |
| `no` | Norwegian (alias for `nb`) | No | Yes |
| `oc` | Occitan | No | Yes |
| `pa` | Punjabi | No | Yes |
| `pl` | Polish | No | Yes |
| `pms` | Piemontese | No | Yes |
| `pnb` | Western Punjabi | No | Yes |
| `pt` | Portuguese | Yes | Yes |
| `qu` | Quechua | Yes | No |
| `ro` | Romanian | No | Yes |
| `ru` | Russian | Yes | Yes |
| `scn` | Sicilian | No | Yes |
| `sco` | Scots | No | Yes |
| `sh` | Serbo-Croatian (legacy code) (alias for `hbs`) | No | Yes |
| `sk` | Slovak | No | Yes |
| `sl` | Slovenian | No | Yes |
| `sq` | Albanian | No | Yes |
| `sr` | Serbian | No | Yes |
| `su` | Sundanese | No | Yes |
| `sv` | Swedish | No | Yes |
| `sw` | Swahili (macrolanguage) | Yes | Yes |
| `ta` | Tamil | Yes | Yes |
| `te` | Telugu | Yes | Yes |
| `tg` | Tajik | No | Yes |
| `th` | Thai | Yes | Yes |
| `tl` | Tagalog | No | Yes |
| `tr` | Turkish | Yes | Yes |
| `tt` | Tatar | No | Yes |
| `uk` | Ukrainian | No | Yes |
| `ur` | Urdu | Yes | Yes |
| `uz` | Uzbek | No | Yes |
| `vi` | Vietnamese | Yes | Yes |
| `vo` | Volapük | No | Yes |
| `war` | Waray (Philippines) | No | Yes |
| `yo` | Yoruba | No | Yes |
| `zh` | Chinese | Yes | Yes |
