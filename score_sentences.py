import argparse
import hashlib
import warnings
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForMaskedLM
from tqdm import tqdm

# Documented training-language coverage (not validated scoring accuracy).
# https://huggingface.co/facebook/xglm-564M
XGLM_LANGUAGES = frozenset("""
ar bg bn ca de el en es et eu fi fr hi ht id it ja ko my pt qu ru sw ta te th tr ur vi zh
""".split())
# https://github.com/google-research/bert/blob/master/multilingual.md
BERT_LANGUAGES = frozenset("""
af sq ar an hy ast az ba eu bar be bn bpy bs br bg my ca ceb ce zh cv hr cs da nl en et fi fr gl ka de el gu ht he hi hu is io id ga it ja jv kn kk ky ko la lv lt lmo nds lb mk mg ms ml mr min ne new nb nn oc fa pms pl pt pa ro ru sco sr hbs scn sk sl azb es su sw sv tl tg ta tt te tr uk ur uz vi vo war cy fy pnb yo th mn
""".split())
# Norwegian macrolanguage and legacy Serbo-Croatian identifier.
LANGUAGE_ALIASES = {'no': 'nb', 'sh': 'hbs'}
LANGUAGE_SUPPORT = {'xglm': XGLM_LANGUAGES, 'bert': BERT_LANGUAGES,
                    'bert_l2r': BERT_LANGUAGES}
FLAG_COLUMNS = ['supported_' + k for k in LANGUAGE_SUPPORT]



def _score(s, key, tok, model, device, batch_size):
    causal = key == 'xglm'
    if causal:
        ids = tok.encode(s, add_special_tokens=False)
        if len(ids)+1 > model.config.max_position_embeddings:
            raise ValueError(f'Sentence exceeds XGLM context limit')
        x = torch.tensor([[tok.eos_token_id]+ids],device=device)
        logits = model(x, use_cache=False).logits[0,:-1].float()
        score = logits.log_softmax(-1).gather(1,x[0,1:,None]).sum().item()
        n = len(ids)
    else:
        enc = tok(s, return_tensors='pt', return_special_tokens_mask=True)
        x = enc.input_ids[0].to(device)
        if len(x) > model.config.max_position_embeddings:
            raise ValueError(f'Sentence exceeds BERT context limit')
        pos = (enc.special_tokens_mask[0]==0).nonzero().flatten().to(device)
        # Fast tokenizer word IDs identify groups of subword pieces.
        # Punctuation is grouped according to BERT pre-tokenisation.
        word_ids = enc.word_ids()
        ends = {}
        for k, word_id in enumerate(word_ids):
            if word_id is not None:
                ends[word_id] = k
        right = torch.tensor([
            ends.get(word_id, k) if word_id is not None else k
            for k, word_id in enumerate(word_ids)
        ], device=device)
        score, n = 0., len(pos)
        for q in pos.split(batch_size):
            rows = torch.arange(len(q),device=device)
            masked = x.repeat(len(q),1)
            if key == 'bert_l2r':
                positions = torch.arange(len(x), device=device)[None, :]
                mask = (positions >= q[:, None]) & (positions <= right[q][:, None])
                masked[mask] = tok.mask_token_id
            else:
                masked[rows,q] = tok.mask_token_id
            logits = model(input_ids=masked).logits[rows,q].float()
            score += logits.log_softmax(-1)[rows,x[q]].sum().item()
    return score, n


def _device(device):
    if device == 'auto':
        device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(device)


class SentenceScorer:
    """Lazy-loading, reusable sentence scorer."""
    def __init__(self, methods=None, device='auto', batch_size=8):
        self.methods = tuple(dict.fromkeys(LANGUAGE_SUPPORT if methods is None else ([methods] if isinstance(methods, str) else methods)))
        if not self.methods or any(k not in LANGUAGE_SUPPORT for k in self.methods):
            raise ValueError('Unknown or empty scoring methods')
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.device = _device(device)
        self.batch_size = batch_size
        self._models = {}

    def score_sentence(self, sentence, lang=None):
        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError('sentence must be a non-empty string')
        sentence = sentence.strip()
        lang = (lang or '').strip().lower()
        if lang and not re.fullmatch(r'[a-z]{2,3}', lang):
            raise ValueError('lang must be a two- or three-letter language code')
        lookup = LANGUAGE_ALIASES.get(lang, lang)
        result = {'lang': lang or None}
        for key, languages in LANGUAGE_SUPPORT.items():
            result['supported_' + key] = lookup in languages if lookup else None
        for key in self.methods:
            if result['supported_' + key] is False:
                warnings.warn(f'{lang}: not in documented training languages for {key}; scoring will continue.')
            family = 'xglm' if key == 'xglm' else 'bert'
            if family not in self._models:
                name = 'facebook/xglm-564M' if family == 'xglm' else 'bert-base-multilingual-cased'
                tok = AutoTokenizer.from_pretrained(name, use_fast=True)
                cls = AutoModelForCausalLM if family == 'xglm' else AutoModelForMaskedLM
                self._models[family] = (tok, cls.from_pretrained(name).to(self.device).eval())
            tok, model = self._models[family]
            with torch.inference_mode():
                score, n = _score(sentence, key, tok, model, self.device, self.batch_size)
            bits = -score / float(np.log(2))
            result.update({'log_p_'+key: score, 'n_tokens_'+key: n,
                           'I_'+key: bits, 'mean_log_p_'+key: score/n if n else None,
                           'mean_I_'+key: bits/n if n else None})
        return result


def score_sentence(sentence, lang=None, methods=None, device='auto', batch_size=8):
    """Score one sentence. For repeated calls, reuse a SentenceScorer instance."""
    return SentenceScorer(methods, device, batch_size).score_sentence(sentence, lang)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('input', type=Path, help='UTF-8 text, one sentence per line')
    p.add_argument('--lang', default='', help='Optional ISO language identifier (2 or 3 letters), e.g. en, fi, ast')
    p.add_argument('--output', type=Path, default=None)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--methods', nargs='+', choices=['xglm','bert','bert_l2r'], default=['xglm','bert','bert_l2r'])
    p.add_argument('--device', choices=['auto','cpu','mps','cuda'], default='auto')
    p.add_argument('--checkpoint-every', type=int, default=10)
    a = p.parse_args(argv)
    a.lang = a.lang.strip().lower()
    if a.lang and not re.fullmatch(r'[a-z]{2,3}', a.lang):
        p.error('--lang must be a two- or three-letter language code')

    if a.checkpoint_every < 1: p.error('--checkpoint-every must be positive')
    if a.batch_size < 1: p.error('--batch-size must be positive')
    if a.output is None: a.output = a.input.with_suffix('.scores.csv')
    if a.input.resolve() == a.output.resolve(): p.error('Input and output must differ')
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    if a.device != 'auto': device = torch.device(a.device)
    print('Device:', device)
    records = [(i, s.strip(), a.lang) for i, s in enumerate(a.input.read_text(encoding='utf-8-sig').splitlines(), 1) if s.strip()]
    if not records: p.error('No non-empty sentences found')
    df = pd.DataFrame(records, columns=['sentence_id','sentence','lang'])
    fingerprint = hashlib.sha256(a.input.read_bytes()).hexdigest()
    meta = a.output.with_name(a.output.name + '.sha256')
    def save():
        tmp = a.output.with_name(a.output.name + '.tmp')
        a.output.parent.mkdir(parents=True, exist_ok=True)
        meta.write_text(fingerprint, encoding="ascii")
        df.drop(columns=["sentence"]).to_csv(tmp, index=False)
        tmp.replace(a.output)
    if Path(a.output).exists():
        old = pd.read_csv(a.output, dtype={'sentence':str,'lang':str}, keep_default_na=False)
        keys = ['sentence_id', 'lang']
        if 'sentence' in old:
            keys = ['sentence_id', 'sentence', 'lang']
        elif not meta.exists() or meta.read_text(encoding='ascii') != fingerprint:
            raise ValueError('Existing output cannot be verified against input; choose a new output filename')
        if not old[keys].equals(df[keys]):
            raise ValueError('Existing output does not match input')
        for c in old.columns.difference(['sentence_id','sentence','lang'] + FLAG_COLUMNS):
            df[c] = pd.to_numeric(old[c].replace('', np.nan), errors='raise')

    # Recompute flags even when resuming an older checkpoint.
    lookup_lang = LANGUAGE_ALIASES.get(a.lang, a.lang)
    for key, languages in LANGUAGE_SUPPORT.items():
        supported = lookup_lang in languages if lookup_lang else pd.NA
        df['supported_' + key] = pd.array([supported] * len(df), dtype='boolean')
        if a.lang and key in a.methods and not supported:
            warnings.warn(f'{a.lang}: not in documented training languages for {key}; scoring will continue.')

    methods = [(k, 'facebook/xglm-564M' if k == 'xglm' else 'bert-base-multilingual-cased', k == 'xglm') for k in dict.fromkeys(a.methods)]

    for key, name, causal in methods:
        col = 'log_p_' + key
        count = 'n_tokens_' + key
        if col not in df: df[col] = np.nan
        if count not in df: df[count] = np.nan
        pending = df.index[df[col].isna() & df.sentence.notna()]
        total = int(df.sentence.notna().sum())
        completed = total - len(pending)
        if len(pending):
            print(f'Loading {name} ({completed}/{total} sentences already scored)...', flush=True)
            tok = AutoTokenizer.from_pretrained(name, use_fast=True)
            model = (AutoModelForCausalLM if causal else AutoModelForMaskedLM).from_pretrained(name).to(device).eval()
            try:
                with torch.inference_mode():
                    for j, i in enumerate(tqdm(pending, desc=key.upper(), total=total, initial=completed, unit='sentence', dynamic_ncols=True, mininterval=0.2)):
                        s = df.at[i,'sentence']
                        try:
                            score, n = _score(s, key, tok, model, device, a.batch_size)
                        except ValueError as exc:
                            raise ValueError(f'Line {df.at[i,"sentence_id"]}: {exc}') from exc
                        df.at[i,col], df.at[i,count] = score,n
                        if (j+1)%a.checkpoint_every==0: save()
            finally:
                save()
            del model
            if device.type=='mps': torch.mps.empty_cache()
        else:
            print(f'{key.upper()}: {completed}/{total} sentences already scored.', flush=True)
        df['I_'+key] = -df[col]/np.log(2)
        df['mean_log_p_'+key] = df[col]/df[count].replace(0,np.nan)
        df['mean_I_'+key] = df['I_'+key]/df[count].replace(0,np.nan)
        df['z_I_'+key] = df.groupby('lang')['I_'+key].transform(lambda x:(x-x.mean())/x.std())
        save()
    print('Saved:', a.output)


if __name__ == "__main__":
    main()
