"""Clean one CSV input, then run TF-IDF and LDA."""

import csv
import math
import os
import argparse
import tempfile
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
DEFAULT_INPUT_PATH = os.path.join(INPUT_DIR, 'RAW_YOUTUBE_CRAWLED_3136_FUNNEL.csv')
RELEASE_CSV_PATH = os.path.join(INPUT_DIR, 'study_in_japan_input.csv')
OUTPUT_CSV_PATH = os.path.join(OUTPUT_DIR, 'study_in_japan_cleaned.csv')
AUDIT_CSV_PATH = os.path.join(OUTPUT_DIR, 'data_cleaning_audit.csv')
TFIDF_OUTPUT_PATH = os.path.join(OUTPUT_DIR, 'tfidf_results_final.csv')
LDA_EVALUATION_PATH = os.path.join(OUTPUT_DIR, 'lda_evaluation.csv')
LDA_DOCUMENTS_PATH = os.path.join(OUTPUT_DIR, 'lda_document_topics.csv')
LDA_KEYWORDS_PATH = os.path.join(OUTPUT_DIR, 'lda_topic_keywords.csv')
CHART_DIR = os.path.join(OUTPUT_DIR, 'charts')


def load_corpus_auto(input_path=DEFAULT_INPUT_PATH):
    """Read the release corpus or reconstruct it from the recorded screening decisions."""
    with open(input_path, encoding='utf-8-sig', newline='') as f:
        source_rows = list(csv.DictReader(f))
    if source_rows and 'funnel_status' in source_rows[0]:
        rows, audit = load_screened_funnel(source_rows)
    else:
        rows, audit = clean_source_rows(source_rows)
    records = [{
        'text_id': str(r['text_id']),
        'source_platform': str(r.get('source_platform', 'YouTube')),
        'source_url': str(r.get('source_url') or ''),
        'post_date': str(r.get('post_date') or '')[:10],
        'category': str(r['primary_category']),
        'm': int(r.get('motivation_label') or 0),
        'p': int(r.get('purpose_label') or 0),
        'pr': int(r.get('preparation_label') or 0),
        'text_cleaned': str(r.get('text_anonymized') or ''),
        'text_segmented': str(r.get('text_model') or ''),
    } for r in rows]
    _validate_records(records, input_path)
    write_clean_outputs(rows, audit)
    return records, input_path


def load_screened_funnel(source_rows):
    """Join retained raw comments with the release's labels and tokenized text."""
    required = {
        'raw_row_no', 'funnel_status', 'drop_stage_reason', 'matched_text_id',
        'source_url', 'estimated_post_date', 'text_anonymized_raw',
    }
    if not required.issubset(source_rows[0]):
        raise ValueError(f'Funnel CSV is missing fields: {sorted(required - source_rows[0].keys())}')

    with open(RELEASE_CSV_PATH, encoding='utf-8-sig', newline='') as f:
        release_rows, _ = clean_source_rows(list(csv.DictReader(f)))
    release_by_id = {row['text_id']: row for row in release_rows}
    seen_raw_rows = set()
    retained_rows = {}
    audit = []
    for row in source_rows:
        raw_row_no = row['raw_row_no']
        text_id = row['matched_text_id']
        status = row['funnel_status']
        reason = row['drop_stage_reason']
        if not raw_row_no or raw_row_no in seen_raw_rows:
            raise ValueError(f'Missing or duplicate raw row number: {raw_row_no!r}')
        seen_raw_rows.add(raw_row_no)

        if status == 'KEPT':
            release = release_by_id.get(text_id)
            fingerprint = (row['source_url'], row['estimated_post_date'], row['text_anonymized_raw'])
            if release is None or text_id in retained_rows or reason != 'KEPT':
                raise ValueError(f'Invalid retained ID or decision at raw row {raw_row_no}: {text_id!r}')
            if fingerprint != (release['source_url'], release['post_date'], release['text_anonymized']):
                raise ValueError(f'Raw row {raw_row_no} does not match release record {text_id}')
            retained_rows[text_id] = {
                **release,
                'source_url': row['source_url'],
                'post_date': row['estimated_post_date'],
                'text_anonymized': row['text_anonymized_raw'],
            }
        elif status != 'DROPPED' or text_id or not reason or reason == 'KEPT':
            raise ValueError(f'Invalid screening decision at raw row {raw_row_no}: {status!r}')

        audit.append({
            'raw_row_no': raw_row_no,
            'text_id': text_id,
            'action': status.lower(),
            'reason': reason,
        })

    missing_ids = release_by_id.keys() - retained_rows.keys()
    if missing_ids:
        raise ValueError(f'Funnel is missing {len(missing_ids)} retained release IDs: {sorted(missing_ids)[:5]}')
    return [retained_rows[text_id] for text_id in release_by_id], audit


def clean_source_rows(source_rows):
    """Keep eligible, categorized, non-empty unique records; do not infer noise labels."""
    required = {'text_id', 'primary_category', 'eligibility_status', 'text_anonymized', 'text_model'}
    if not source_rows or not required.issubset(source_rows[0]):
        missing = sorted(required - set(source_rows[0] if source_rows else []))
        raise ValueError(f'Main CSV is empty or lacks required fields: {missing}')
    allowed = {'Motivation', 'Purpose', 'Preparation'}
    seen_ids, seen_text = set(), set()
    kept, audit = [], []
    for row in source_rows:
        reason = ''
        text_id = (row.get('text_id') or '').strip()
        category = (row.get('primary_category') or '').strip()
        if not text_id:
            reason = 'missing_text_id'
        elif (row.get('eligibility_status') or '').strip() != 'Eligible':
            reason = 'not_eligible'
        elif category not in allowed:
            reason = 'invalid_primary_category'
        elif not (row.get('text_anonymized') or '').strip() or not (row.get('text_model') or '').strip():
            reason = 'empty_analysis_text'
        elif text_id in seen_ids:
            reason = 'duplicate_text_id'
        else:
            normalized = ' '.join((row.get('text_anonymized') or '').casefold().split())
            if normalized in seen_text:
                reason = 'duplicate_anonymized_text'
            else:
                seen_ids.add(text_id)
                seen_text.add(normalized)
                kept.append(row)
        audit.append({'text_id': text_id, 'action': 'kept' if not reason else 'dropped',
                      'reason': reason or 'eligible_unique_nonempty'})
    return kept, audit


def write_clean_outputs(rows, audit):
    if not rows:
        raise ValueError('Cleaning removed every row; refusing to run TF-IDF/LDA.')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_CSV_PATH, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(AUDIT_CSV_PATH, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0]))
        w.writeheader()
        w.writerows(audit)


def _validate_records(records, source):
    """Fail early on rows that would silently corrupt category and text results."""
    if not records:
        raise ValueError(f'No usable records found in {source}')
    allowed = {'Motivation', 'Purpose', 'Preparation'}
    ids = [r['text_id'].strip() for r in records]
    duplicate_ids = sorted(k for k, n in Counter(ids).items() if n > 1)
    invalid_categories = sorted({r['category'] for r in records} - allowed)
    empty_text_ids = [r['text_id'] for r in records if not r['text_segmented'].strip()]
    if duplicate_ids or invalid_categories or empty_text_ids:
        problems = []
        if duplicate_ids:
            problems.append(f'duplicate text_id values: {duplicate_ids[:10]}')
        if invalid_categories:
            problems.append(f'unknown primary categories: {invalid_categories}')
        if empty_text_ids:
            problems.append(f'empty segmented text for IDs: {empty_text_ids[:10]}')
        raise ValueError(f'Invalid corpus in {source}: ' + '; '.join(problems))


def compute_top_tfidf(docs, top_n=15, exclude_terms=None):
    """Compute Mean TF-IDF weights across documents."""
    docs = [str(doc).strip() for doc in docs if str(doc).strip()]
    if not docs:
        return []
    vec = TfidfVectorizer(token_pattern=r'(?u)\b\w+\b', min_df=2, max_df=0.85)
    X = vec.fit_transform(docs)
    scores = np.asarray(X.mean(axis=0)).ravel()
    terms = vec.get_feature_names_out()
    order = scores.argsort()[::-1]
    res = []
    for i in order:
        t = terms[i]
        if exclude_terms and t in exclude_terms:
            continue
        res.append((t, float(scores[i])))
        if len(res) >= top_n:
            break
    return res


def npmi_coherence(topic_word_indices, doc_freq, cooc, n_docs):
    """Calculate Normalized Pointwise Mutual Information (NPMI) topic coherence."""
    scores = []
    eps = 1e-12
    for idxs in topic_word_indices:
        pair_scores = []
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                wi, wj = idxs[i], idxs[j]
                p_i = doc_freq[wi] / n_docs
                p_j = doc_freq[wj] / n_docs
                p_ij = cooc[wi, wj] / n_docs
                if p_ij > 0:
                    pmi = math.log((p_ij + eps) / (p_i * p_j + eps))
                    npmi = pmi / (-math.log(p_ij + eps))
                else:
                    npmi = -1.0
                pair_scores.append(npmi)
        scores.append(float(np.mean(pair_scores)))
    return float(np.mean(scores))


def topic_diversity(topic_word_indices):
    all_w = [w for idxs in topic_word_indices for w in idxs]
    return len(set(all_w)) / len(all_w)


def main(clean_only=False, input_path=DEFAULT_INPUT_PATH):
    rows, src_used = load_corpus_auto(input_path)
    N = len(rows)
    unique_urls = len(set(r['source_url'] for r in rows if r['source_url']))
    cat_counts = Counter(r['category'] for r in rows)
    year_counts = Counter(r['post_date'][:4] for r in rows)
    multilabel = {
        'Motivation': sum(r['m'] for r in rows),
        'Purpose': sum(r['p'] for r in rows),
        'Preparation': sum(r['pr'] for r in rows),
    }

    print(f'Loaded {N} rows from {src_used}' + (f' ({unique_urls} unique YouTube URLs)' if unique_urls else ''))
    print('Primary Categories:', dict(cat_counts))
    print('Multi-label Counts:', multilabel)
    print('Year Distribution :', dict(sorted(year_counts.items())))

    if clean_only:
        print(f'Cleaning complete: {N} rows written to {OUTPUT_CSV_PATH}')
        print(f'Cleaning audit: {AUDIT_CSV_PATH}')
        return

    global np, plt, TfidfVectorizer, CountVectorizer, LatentDirichletAllocation
    import numpy as np
    os.environ.setdefault('MPLCONFIGDIR', os.path.join(tempfile.gettempdir(), 'study_japan_mplconfig'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation

    # 1. TF-IDF Analysis (uniformly excluding 6 corpus-wide umbrella terms)
    UMBRELLA_TERMS = {'du_học', 'nhật', 'nhật_bản', 'học', 'việt_nam', 'du_học_sinh'}
    tfidf_all = compute_top_tfidf([r['text_segmented'] for r in rows], top_n=15, exclude_terms=UMBRELLA_TERMS)
    tfidf_mot = compute_top_tfidf([r['text_segmented'] for r in rows if r['category'] == 'Motivation'], top_n=10, exclude_terms=UMBRELLA_TERMS)
    tfidf_pur = compute_top_tfidf([r['text_segmented'] for r in rows if r['category'] == 'Purpose'], top_n=10, exclude_terms=UMBRELLA_TERMS)
    tfidf_pre = compute_top_tfidf([r['text_segmented'] for r in rows if r['category'] == 'Preparation'], top_n=10, exclude_terms=UMBRELLA_TERMS)

    print('\n=== TOP TF-IDF KEYWORDS ===')
    for grp, lst in [('Overall', tfidf_all), ('Motivation', tfidf_mot), ('Purpose', tfidf_pur), ('Preparation', tfidf_pre)]:
        print(f'{grp}: ' + ', '.join(f"{t.replace('_', ' ')} ({s:.4f})" for t, s in lst[:10]))

    tfidf_csv = TFIDF_OUTPUT_PATH
    with open(tfidf_csv, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['group', 'rank', 'term_token', 'term_display', 'mean_tfidf'])
        for grp, lst in [('Overall', tfidf_all), ('Motivation', tfidf_mot), ('Purpose', tfidf_pur), ('Preparation', tfidf_pre)]:
            for rk, (t, s) in enumerate(lst, 1):
                w.writerow([grp, rk, t, t.replace('_', ' '), round(s, 5)])

    # 2. LDA Topic Modeling (K = 2..6)
    LDA_UMBRELLA = {'du_học', 'nhật', 'nhật_bản', 'học', 'việt_nam', 'du_học_sinh'}
    lda_docs = [' '.join(t for t in r['text_segmented'].split() if t not in LDA_UMBRELLA) for r in rows]

    if N < 4:
        raise ValueError(f'LDA evaluation requires at least 4 non-empty documents; found {N}.')
    cvec = CountVectorizer(token_pattern=r'(?u)\b\w+\b', min_df=3, max_df=0.75)
    X_cnt = cvec.fit_transform(lda_docs)
    vocab = cvec.get_feature_names_out()
    X_bin = (X_cnt > 0).astype(int)
    doc_freq = np.asarray(X_bin.sum(axis=0)).ravel()
    cooc = (X_bin.T @ X_bin).toarray()

    print(f'\n=== LDA MODEL EVALUATION (Vocab = {len(vocab)} terms) ===')
    k_eval = []
    models = {}
    for K in range(2, 7):
        lda = LatentDirichletAllocation(
            n_components=K, learning_method='batch', max_iter=40, random_state=42,
            doc_topic_prior=1.0 / K, topic_word_prior=1.0 / K,
        )
        doc_top = lda.fit_transform(X_cnt)
        top_idxs = [comp.argsort()[::-1][:10] for comp in lda.components_]
        coh = npmi_coherence(top_idxs, doc_freq, cooc, N)
        div = topic_diversity(top_idxs)
        perp = float(lda.perplexity(X_cnt))
        seed_cohs = [coh]
        for sd in (7, 123):
            l2 = LatentDirichletAllocation(
                n_components=K, learning_method='batch', max_iter=40, random_state=sd,
                doc_topic_prior=1.0 / K, topic_word_prior=1.0 / K,
            ).fit(X_cnt)
            t2 = [comp.argsort()[::-1][:10] for comp in l2.components_]
            seed_cohs.append(npmi_coherence(t2, doc_freq, cooc, N))
        mean_3 = float(np.mean(seed_cohs))
        k_eval.append({'K': K, 'coherence_npmi': round(coh, 4), 'coherence_mean_3seeds': round(mean_3, 4), 'diversity': round(div, 4), 'perplexity': round(perp, 2)})
        models[K] = (lda, doc_top, top_idxs)
        print(f'K={K}: NPMI={coh:.4f}, 3-seed Mean={mean_3:.4f}, Diversity={div:.4f}, Perplexity={perp:.2f}')

    with open(LDA_EVALUATION_PATH, 'w', encoding='utf-8-sig', newline='') as f:
        fields = ['K', 'coherence_npmi', 'coherence_mean_3seeds', 'diversity', 'perplexity']
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(k_eval)

    # Select K = 3 for domain interpretability balancing Diversity, Perplexity, and clear 3-pillar separation
    BEST_K = 3
    lda_best, doc_top_best, top_idxs_best = models[BEST_K]
    dom_topics = doc_top_best.argmax(axis=1)
    with open(LDA_DOCUMENTS_PATH, 'w', encoding='utf-8-sig', newline='') as f:
        fields = ['text_id', 'primary_category', 'dominant_topic'] + [f'topic_{i}_probability' for i in range(BEST_K)]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, row in enumerate(rows):
            item = {'text_id': row['text_id'], 'primary_category': row['category'],
                    'dominant_topic': int(dom_topics[i])}
            item.update({f'topic_{k}_probability': round(float(doc_top_best[i, k]), 6) for k in range(BEST_K)})
            w.writerow(item)
    with open(LDA_KEYWORDS_PATH, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['topic', 'rank', 'term_token', 'term_display', 'topic_probability'])
        for ti, idxs in enumerate(top_idxs_best):
            comp = lda_best.components_[ti]
            probs = comp / comp.sum()
            for rank, idx in enumerate(idxs, 1):
                w.writerow([ti, rank, vocab[idx], vocab[idx].replace('_', ' '), round(float(probs[idx]), 6)])
    print(f'\nSelected Optimal K = {BEST_K}')
    for ti, idxs in enumerate(top_idxs_best):
        print(f"  Topic_{ti} (n={(dom_topics==ti).sum()}): {', '.join(vocab[i] for i in idxs)}")

    # Save Charts 1-6 (portable relative to script)
    os.makedirs(CHART_DIR, exist_ok=True)
    plt.rcParams['font.sans-serif'] = ['Segoe UI', 'DejaVu Sans', 'Arial']
    plt.rcParams['axes.edgecolor'] = '#CBD5E1'

    # Fig 1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), dpi=220)
    cats_order = ['Preparation', 'Motivation', 'Purpose']
    c_vals = [cat_counts[c] for c in cats_order]
    bars1 = ax1.barh(cats_order[::-1], c_vals[::-1], color=['#3D9970', '#E07A5F', '#3A6EA5'], height=0.55)
    for b, v in zip(bars1, c_vals[::-1]):
        ax1.text(v + 7, b.get_y() + b.get_height()/2, f'{v} ({v/N*100:.1f}%)', va='center', fontsize=9.5, fontweight='bold', color='#222')
    ax1.set_xlim(0, max(c_vals) * 1.28)
    ax1.set_xlabel('Number of Comments', fontsize=10)
    ax1.set_title(f'Primary Category Distribution (n = {N})', fontsize=11.5, fontweight='bold', pad=10)
    ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False); ax1.grid(axis='x', linestyle='--', alpha=0.35)

    yrs_order = sorted(year_counts.keys())
    y_vals = [year_counts[y] for y in yrs_order]
    bars2 = ax2.bar(yrs_order, y_vals, color='#3A6EA5', width=0.54)
    for b, v in zip(bars2, y_vals):
        ax2.text(b.get_x() + b.get_width()/2, v + 3, f'{v}\n({v/N*100:.1f}%)', ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#222')
    ax2.set_ylim(0, max(y_vals) * 1.25)
    ax2.set_xlabel('Comment Publication Year (Post-Jan 2022)', fontsize=10)
    ax2.set_ylabel('Number of Verified Comments', fontsize=10)
    ax2.set_title(f'100% YouTube Viewer Comments by Year ({unique_urls} Unique Videos)', fontsize=11.0, fontweight='bold', pad=10)
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False); ax2.grid(axis='y', linestyle='--', alpha=0.35)
    plt.tight_layout(w_pad=2.8)
    fig.savefig(os.path.join(CHART_DIR, 'fig1_distribution.png'), dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # Fig 2 (Thematic Importance vs. Document Prevalence)
    from matplotlib.patches import Patch
    THEME_MAP = {
        'trường': ('Institutions & Pathways', '#1B4F72'),
        'đại_học': ('Institutions & Pathways', '#1B4F72'),
        'trung_tâm': ('Institutions & Pathways', '#1B4F72'),
        'trường_tiếng': ('Institutions & Pathways', '#1B4F72'),
        'ngành': ('Institutions & Pathways', '#1B4F72'),
        'tiếng_nhật': ('Language Readiness', '#2E86AB'),
        'tiếng': ('Language Readiness', '#2E86AB'),
        'học_bổng': ('Scholarships & Finance', '#D97706'),
        'tiền': ('Scholarships & Finance', '#D97706'),
        'học_phí': ('Scholarships & Finance', '#D97706'),
        'tự_túc': ('Scholarships & Finance', '#D97706'),
        'chi_phí': ('Scholarships & Finance', '#D97706'),
        'hồ_sơ': ('Dossiers, Visa & Work', '#2E7D32'),
        'làm_thêm': ('Dossiers, Visa & Work', '#2E7D32'),
        'visa': ('Dossiers, Visa & Work', '#2E7D32'),
    }
    doc_tok_sets = [set(r['text_segmented'].split()) for r in rows]
    terms_raw_o = [t for t, _ in tfidf_all][::-1]
    terms_o = [t.replace('_', ' ') for t in terms_raw_o]
    vals_o = [s for _, s in tfidf_all][::-1]
    df_cnts_o = [sum(1 for ts in doc_tok_sets if t in ts) for t in terms_raw_o]
    df_pcts_o = [c / N * 100.0 for c in df_cnts_o]
    bar_cols_o = [THEME_MAP.get(t, ('Other Core Term', '#5D6D7E'))[1] for t in terms_raw_o]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.3), dpi=220, sharey=True, gridspec_kw={'width_ratios': [1.12, 1.0]})
    y_pos = np.arange(len(terms_o))
    bars1 = ax1.barh(y_pos, vals_o, color=bar_cols_o, height=0.66)
    for b, v in zip(bars1, vals_o):
        ax1.text(v + 0.0011, b.get_y() + b.get_height()/2, f'{v:.4f}', va='center', fontsize=8.4, color='#222')
    ax1.set_yticks(y_pos); ax1.set_yticklabels(terms_o, fontsize=9.5, fontweight='medium')
    ax1.set_xlim(0, max(vals_o) * 1.23); ax1.set_xlabel('Mean TF-IDF Weight (Importance)', fontsize=9.8)
    ax1.set_title('Importance Score (Mean TF-IDF)', fontsize=11.0, fontweight='bold', pad=9)
    ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False); ax1.grid(axis='x', linestyle='--', alpha=0.35)

    bars2 = ax2.barh(y_pos, df_pcts_o, color=bar_cols_o, alpha=0.84, height=0.66)
    for b, pct, cnt in zip(bars2, df_pcts_o, df_cnts_o):
        ax2.text(pct + 0.55, b.get_y() + b.get_height()/2, f'{pct:.1f}% ({cnt})', va='center', fontsize=8.4, color='#222')
    ax2.set_xlim(0, max(df_pcts_o) * 1.28); ax2.set_xlabel(f'Comment Prevalence (% of {N} Comments)', fontsize=9.8)
    ax2.set_title('Breadth Across Student Comments', fontsize=11.0, fontweight='bold', pad=9)
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False); ax2.grid(axis='x', linestyle='--', alpha=0.35)

    legend_handles = [
        Patch(facecolor='#1B4F72', label='Institutions & Pathways'),
        Patch(facecolor='#D97706', label='Scholarships & Finance'),
        Patch(facecolor='#2E86AB', label='Language Readiness'),
        Patch(facecolor='#2E7D32', label='Dossiers, Visa & Work'),
    ]
    fig.legend(handles=legend_handles, loc='lower center', ncol=4, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, -0.02))
    plt.suptitle(f'Top 15 Non-Umbrella Keywords: Thematic Importance vs. Corpus Prevalence (n = {N})', fontsize=12.4, fontweight='bold', y=1.01)
    plt.tight_layout(rect=[0, 0.05, 1, 0.98], w_pad=1.8)
    fig.savefig(os.path.join(CHART_DIR, 'fig2_tfidf_overall.png'), dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # Fig 3
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.7), dpi=220)
    for ax, (cname, lst, col) in zip(axes, [('Motivation', tfidf_mot, '#E07A5F'), ('Purpose', tfidf_pur, '#3D9970'), ('Preparation', tfidf_pre, '#3A6EA5')]):
        t_disp = [t.replace('_', ' ') for t, _ in lst][::-1]
        vals = [s for _, s in lst][::-1]
        bs = ax.barh(t_disp, vals, color=col, height=0.64)
        for b, v in zip(bs, vals):
            ax.text(v + 0.001, b.get_y() + b.get_height()/2, f'{v:.3f}', va='center', fontsize=8.5, color='#222')
        ax.set_xlim(0, max(vals) * 1.25)
        ax.set_xlabel('Mean TF-IDF', fontsize=9.5)
        ax.set_title(f'{cname} (n = {cat_counts[cname]})', fontsize=11, fontweight='bold', pad=8)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax.grid(axis='x', linestyle='--', alpha=0.35)
    plt.suptitle('Top 10 Discriminative Keywords by Category (Mean TF-IDF)', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, 'fig3_tfidf_categories.png'), dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # Fig 4
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=220)
    ks = [x['K'] for x in k_eval]
    ax1.plot(ks, [x['coherence_npmi'] for x in k_eval], marker='o', linewidth=2.2, color='#2E86AB', label='NPMI Coherence (seed 42)')
    ax1.plot(ks, [x['coherence_mean_3seeds'] for x in k_eval], marker='s', linestyle='--', linewidth=1.8, color='#E07A5F', label='3-Seed Mean Coherence')
    ax1.axvline(BEST_K, color='#27AE60', linestyle=':', linewidth=1.6, label=f'Selected K = {BEST_K}')
    ax1.set_xticks(ks); ax1.set_xlabel('Number of Topics (K)', fontsize=10); ax1.set_ylabel('Coherence Score (higher is better)', fontsize=9.5)
    ax1.set_title('Topic Coherence across K = 2–6', fontsize=11, fontweight='bold'); ax1.legend(fontsize=8.5, frameon=True); ax1.grid(True, linestyle='--', alpha=0.35)
    ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)

    ax2.plot(ks, [x['diversity'] for x in k_eval], marker='o', linewidth=2.2, color='#8E44AD', label='Topic Diversity (↑)')
    ax2.axvline(BEST_K, color='#27AE60', linestyle=':', linewidth=1.6, label=f'Selected K = {BEST_K}')
    for x_k in k_eval:
        ax2.annotate(f"{x_k['diversity']:.2f}", (x_k['K'], x_k['diversity']), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8.5)
    ax2.set_xticks(ks); ax2.set_ylim(0.5, 1.05); ax2.set_xlabel('Number of Topics (K)', fontsize=10); ax2.set_ylabel('Topic Diversity (higher is better)', fontsize=9.5)
    ax2.set_title('Topic Diversity across K = 2–6', fontsize=11, fontweight='bold'); ax2.legend(fontsize=8.5, frameon=True); ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)
    plt.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(CHART_DIR, 'fig4_lda_k_eval.png'), dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # Fig 5
    # Topic indices have no fixed meaning; derive labels from each fitted model.
    TOPIC_SHORT_TITLES = {
        ti: f"Topic_{ti}: " + ', '.join(vocab[i].replace('_', ' ') for i in top_idxs_best[ti][:3])
        for ti in range(BEST_K)
    }
    fig, axes = plt.subplots(1, BEST_K, figsize=(13.2, 4.8), dpi=220)
    t_colors = ['#3A6EA5', '#E07A5F', '#3D9970', '#8E44AD']
    for ti in range(BEST_K):
        comp = lda_best.components_[ti]
        probs = comp / comp.sum()
        idxs = comp.argsort()[::-1][:10]
        tw = [(vocab[i], float(probs[i])) for i in idxs]
        ax = axes[ti]
        labels_w = [w.replace('_', ' ') for w, _ in tw][::-1]
        vals_w = [p for _, p in tw][::-1]
        bs = ax.barh(labels_w, vals_w, color=t_colors[ti], height=0.65)
        for b, v in zip(bs, vals_w):
            ax.text(v + 0.0008, b.get_y() + b.get_height()/2, f'{v:.4f}', va='center', fontsize=8.5, color='#222')
        cnt_ti = int((dom_topics == ti).sum())
        ax.set_xlim(0, max(vals_w) * 1.25); ax.set_xlabel('Word Probability in Topic', fontsize=9.5)
        ax.set_title(f"{TOPIC_SHORT_TITLES.get(ti, f'Topic_{ti}')}\n(n = {cnt_ti}; {cnt_ti/N*100:.1f}%)", fontsize=10.2, fontweight='bold', pad=8)
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False); ax.grid(axis='x', linestyle='--', alpha=0.35)
    plt.suptitle(f'Top 10 Keywords per Discovered LDA Topic (K = {BEST_K}, n = {N})', fontsize=13, fontweight='bold', y=1.03)
    plt.tight_layout()
    fig.savefig(os.path.join(CHART_DIR, 'fig5_lda_topics.png'), dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # Fig 6
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=220, gridspec_kw={'width_ratios': [1.05, 1.35]})
    t_names = [f"Topic_{ti}\n(" + ', '.join(vocab[i].replace('_', ' ') for i in top_idxs_best[ti][:2]) + ')'
               for ti in range(BEST_K)]
    t_cnts = [int((dom_topics == i).sum()) for i in range(BEST_K)]
    bs = ax1.barh(t_names[::-1], t_cnts[::-1], color=t_colors[:BEST_K][::-1], height=0.52)
    for b, v in zip(bs, t_cnts[::-1]):
        ax1.text(v + 5, b.get_y() + b.get_height()/2, f'{v} ({v/N*100:.1f}%)', va='center', fontsize=9.2, fontweight='bold', color='#222')
    ax1.set_xlim(0, max(t_cnts) * 1.35); ax1.set_xlabel('Number of Comments', fontsize=10)
    ax1.set_title(f'Dominant LDA Topic Distribution (K = {BEST_K})', fontsize=11, fontweight='bold', pad=10)
    ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False); ax1.grid(axis='x', linestyle='--', alpha=0.35)

    cat_rows = ['Motivation', 'Purpose', 'Preparation']
    mat_cnt = np.zeros((3, BEST_K), dtype=int)
    mat_pct = np.zeros((3, BEST_K), dtype=float)
    for ri, cname in enumerate(cat_rows):
        idxs = [di for di in range(N) if rows[di]['category'] == cname]
        for ci in range(BEST_K):
            c = sum(1 for di in idxs if dom_topics[di] == ci)
            mat_cnt[ri, ci] = c
            mat_pct[ri, ci] = (c / len(idxs) * 100.0) if idxs else 0.0
    im = ax2.imshow(mat_pct, cmap='Blues', aspect='auto', vmin=0, vmax=80)
    ax2.set_xticks(range(BEST_K)); ax2.set_xticklabels(t_names, fontsize=9.0)
    ax2.set_yticks(range(3)); ax2.set_yticklabels([f'{c} ({cat_counts[c]})' for c in cat_rows], fontsize=9.5)
    for ri in range(3):
        for ci in range(BEST_K):
            txt_col = 'white' if mat_pct[ri, ci] > 45 else '#111'
            ax2.text(ci, ri, f'{mat_cnt[ri, ci]}\n({mat_pct[ri, ci]:.1f}%)', ha='center', va='center', fontsize=9, fontweight='bold', color=txt_col)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04); cbar.set_label('Share within Category (%)', fontsize=9)
    ax2.set_title('Category vs. Dominant LDA Topic Matrix', fontsize=11, fontweight='bold', pad=10)
    plt.tight_layout(w_pad=2.5)
    fig.savefig(os.path.join(CHART_DIR, 'fig6_lda_heatmap.png'), dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    summary_path = os.path.join(OUTPUT_DIR, 'run_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f'Input: {src_used}\nRows analyzed: {N}\n')
        f.write(f'Primary category counts: {dict(cat_counts)}\n')
        f.write(f'Selected LDA K: {BEST_K}\n')
        f.write(f'Clean data: {OUTPUT_CSV_PATH}\nTF-IDF: {TFIDF_OUTPUT_PATH}\n')
        f.write(f'LDA evaluation: {LDA_EVALUATION_PATH}\nLDA documents: {LDA_DOCUMENTS_PATH}\n')
        f.write(f'LDA topic keywords: {LDA_KEYWORDS_PATH}\nCharts: {CHART_DIR}\n')
    print(f'\nDone! Data tables are in: {OUTPUT_DIR}')
    print(f'Six charts are in: {CHART_DIR}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Clean the supplied corpus, then run TF-IDF/LDA.')
    parser.add_argument('--input', default=DEFAULT_INPUT_PATH, help='Annotated raw funnel CSV or release CSV.')
    parser.add_argument('--clean-only', action='store_true', help='Write cleaned data and audit without requiring TF-IDF/LDA packages.')
    args = parser.parse_args()
    try:
        main(clean_only=args.clean_only, input_path=args.input)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
