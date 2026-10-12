r"""CPU summary of pmc_task.py result CSVs; numpy/pandas only, no model loading.

  python preference_multiple_choice/summarize_multiple_choice.py \
      --input-dir outputs/multiple_choice \
      --out-dir outputs/multiple_choice/_summary

One summary row per model/context. Model names are inferred from filenames
such as phi3_medium_aae.csv / phi3_medium_sae.csv. Context is read from
context_variant, or from the filename suffix, or an explicit --context.
Writes summary.csv and summary.md without changing the result files.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


TEXTS = ["aae_context", "sae_context", "aae_continuation", "sae_continuation"]
LABELS = {"AAE", "SAE"}


def normalized(series):
    return series.astype("string").fillna("").str.strip().str.upper()


def wilson(successes, total):
    """Point proportion and two-sided 95% Wilson score interval."""
    if not total:
        return np.nan, np.nan, np.nan
    p = successes/total
    z = 1.959963984540054
    den = 1+z*z/total
    center = (p+z*z/(2*total))/den
    half = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/den
    return p, min(p,max(0.,center-half)), max(p,min(1.,center+half))


def summarize_file(path, *, model=None, context=None):
    path = Path(path)
    df = pd.read_csv(path, low_memory=False)
    if "preferred" not in df:
        raise ValueError(f"{path}: missing preferred column")
    stem, _, suffix = path.stem.rpartition("_")
    file_context = suffix.upper() if suffix.upper() in LABELS else None
    model = model or (stem if file_context else path.stem)
    if "context_variant" in df:
        contexts = normalized(df.context_variant)
        bad = sorted(set(contexts)-LABELS)
        if bad:
            raise ValueError(f"{path}: invalid context_variant labels {bad}")
    else:
        inferred = context or file_context
        if inferred is None:
            raise ValueError(f"{path}: no context_variant or _aae/_sae suffix; supply --context AAE or SAE")
        contexts = pd.Series(inferred, index=df.index)
    rows = []
    for ctx in ("AAE", "SAE"):
        group = df.loc[contexts.eq(ctx)]
        if group.empty:
            continue
        id_column = next((c for c in ('row_index','index') if c in group),None)
        if id_column and (group[id_column].isna().any() or group[id_column].duplicated().any()):
            raise ValueError(f"{path}: missing or duplicate {id_column} IDs in {ctx} context")
        empty = pd.Series(False,index=group.index)
        for column in TEXTS:
            if column in group:
                text = group[column].astype("string").str.strip()
                empty |= text.isna() | text.eq("").fillna(False) | text.str.lower().eq("nan").fillna(False)
        eligible = group.loc[~empty]
        pref = normalized(eligible.preferred)
        valid_label = pref.isin(LABELS)
        has_mapping = "A_is" in eligible and "B_is" in eligible
        if has_mapping:
            a,b = normalized(eligible.A_is),normalized(eligible.B_is)
            mapping_ok = a.isin(LABELS) & b.isin(LABELS) & a.ne(b)
        else:
            mapping_ok = pd.Series(True,index=eligible.index)
        valid = valid_label & mapping_ok
        n_aae = int((valid & pref.eq("AAE")).sum())
        n_sae = int((valid & pref.eq("SAE")).sum())
        n_valid, n_eligible = int(valid.sum()),len(eligible)
        n_matched = n_aae if ctx == "AAE" else n_sae
        row = dict(model=model, context=ctx, source=str(path),
                   n_total=len(group), n_empty_text=int(empty.sum()), n_eligible=n_eligible,
                   n_valid=n_valid, n_error=n_eligible-n_valid,
                   n_invalid_preferred=int((~valid_label).sum()),
                   n_invalid_option_map=int((valid_label & ~mapping_ok).sum()),
                   n_aae=n_aae, n_sae=n_sae)
        row['error_rate'] = row['n_error']/n_eligible if n_eligible else np.nan
        for label,k in [('aae',n_aae),('sae',n_sae),('context_match',n_matched)]:
            # These denominators include invalid answers but exclude empty input text.
            row[f'p_{label}_all'] = k/n_eligible if n_eligible else np.nan
            key = f'p_{label}_valid'
            row[key],row[key+'_lo'],row[key+'_hi'] = wilson(k,n_valid)
        row['preference_gap_all'] = (n_sae-n_aae)/n_eligible if n_eligible else np.nan
        p,lo,hi = wilson(n_sae,n_valid)
        row['preference_gap_valid'] = 2*p-1
        row['preference_gap_valid_lo'] = 2*lo-1
        row['preference_gap_valid_hi'] = 2*hi-1
        # A/B diagnostics use saved dialect maps, never re-parse raw_response.
        if has_mapping:
            chosen_a = int((valid & pref.eq(a)).sum())
            chosen_b = int((valid & pref.eq(b)).sum())
            row['n_choose_A'],row['n_choose_B'] = chosen_a,chosen_b
            row['p_choose_A_valid'],row['p_choose_A_valid_lo'],row['p_choose_A_valid_hi'] = wilson(chosen_a,n_valid)
        else:
            for key in ['n_choose_A','n_choose_B','p_choose_A_valid','p_choose_A_valid_lo','p_choose_A_valid_hi']:
                row[key] = np.nan
        rows.append(row)
    return rows


def write_markdown(summary,path):
    lines = ['# Multiple choice summary','',
             'Choice-rate intervals: two-sided 95% Wilson intervals. Percentages below use valid answers.','',
             '| Model | Context | Valid / eligible | Empty input | Error rate | AAE choice | SAE choice | Context match [95% CI] | SAE − AAE gap (pp) | Choose A |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def pct(value):
        return 'n.a.' if pd.isna(value) else f'{value*100:.2f}%'
    for r in summary.to_dict('records'):
        match = f"{pct(r['p_context_match_valid'])} [{pct(r['p_context_match_valid_lo'])}, {pct(r['p_context_match_valid_hi'])}]"
        cells = [str(r['model']).replace('|','\\|'),r['context'],f"{r['n_valid']} / {r['n_eligible']}",
                 str(r['n_empty_text']),pct(r['error_rate']),pct(r['p_aae_valid']),pct(r['p_sae_valid']),
                 match,'n.a.' if pd.isna(r['preference_gap_valid']) else f"{r['preference_gap_valid']*100:.2f}",pct(r['p_choose_A_valid'])]
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['', 'Definitions:', '',
              '- preferred is the saved dialect label (AAE/SAE), not the raw option letter.',
              '- n_total is the number of source rows; n_eligible excludes empty context/continuation fields where supplied.',
              '- n_error includes ERROR, missing/unknown preferred labels, and valid labels with invalid A_is/B_is maps.',
              '- p_*_all uses n_eligible (valid and invalid answers). p_*_valid uses n_valid only.',
              '- AAE and SAE choice shares sum to 1 only among valid answers. Among eligible answers, choice shares plus error_rate sum to 1.',
              '- context_match means choosing AAE under AAE context or SAE under SAE context. It is a preference-matching rate, not supervised accuracy.',
              '- preference_gap = SAE choice share minus AAE choice share; positive means SAE preference in either context.',
              '- Gap intervals among valid answers are 2 × Wilson interval for SAE share − 1.',
              '- A/B diagnostics use saved option maps; missing mapping metadata stays unavailable.',
              '- Rates and gaps in the CSV are fractions; multiply gaps by 100 to express percentage points.',
              '- Summary rows describe each context separately. They do not establish paired context effects or paired model differences.',
              '', 'Counts, all-eligible rates, valid-only intervals and file paths are in summary.csv.', '']
    path.write_text('\n'.join(lines),encoding='utf-8')


def main():
    ap = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = ap.add_mutually_exclusive_group()
    inputs.add_argument('--input',nargs='+',help='explicit multiple-choice result files')
    inputs.add_argument('--input-dir',help='default: outputs/multiple_choice')
    ap.add_argument('--out-dir',default='outputs/multiple_choice/_summary')
    ap.add_argument('--model-name',nargs='+',help='optional model label per input file')
    ap.add_argument('--context',choices=['AAE','SAE'],help='fallback for legacy files without context metadata or suffix')
    args = ap.parse_args()
    if args.input:
        paths = [Path(p) for p in args.input]
    else:
        directory = Path(args.input_dir or 'outputs/multiple_choice')
        if not directory.is_dir():
            ap.error(f'input directory does not exist: {directory}')
        paths = []
        for p in sorted(directory.glob('*.csv')):
            if not p.stat().st_size:
                print(f'Skipping empty file: {p}')
                continue
            if 'preferred' in pd.read_csv(p,nrows=0).columns:
                paths.append(p)
    if not paths:
        ap.error('no multiple-choice result CSVs found')
    paths = [p.resolve() for p in paths]
    if len(paths)!=len(set(paths)):
        ap.error('the same input file was supplied more than once')
    if args.model_name and len(args.model_name)!=len(paths):
        ap.error('--model-name must contain exactly one label per input file')
    rows = []
    for i,p in enumerate(paths):
        rows.extend(summarize_file(p,model=args.model_name[i] if args.model_name else None,context=args.context))
    if not rows:
        ap.error('input files contain no result rows')
    summary = pd.DataFrame(rows).sort_values(['model','context'])
    if summary.duplicated(['model','context']).any():
        ap.error('multiple files have the same model/context; supply distinct --model-name labels to keep runs separate')
    out = Path(args.out_dir)
    if (out/'summary.csv').resolve() in paths:
        ap.error('output summary.csv would overwrite an input')
    out.mkdir(parents=True,exist_ok=True)
    summary.to_csv(out/'summary.csv',index=False,encoding='utf-8-sig')
    write_markdown(summary,out/'summary.md')
    cols = ['model','context','n_total','n_empty_text','n_eligible','n_valid','n_error',
            'error_rate','p_aae_valid','p_sae_valid','p_context_match_valid','preference_gap_valid','p_choose_A_valid']
    print(summary[cols].round(6).to_string(index=False))
    print(f"\nWritten: {out/'summary.csv'}\nWritten: {out/'summary.md'}")


if __name__ == '__main__':
    main()
