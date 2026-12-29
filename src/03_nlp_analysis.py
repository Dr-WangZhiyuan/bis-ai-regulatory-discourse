"""
Step 3: NLP Analysis of regulatory AI speeches.

- Topic modeling (LDA)
- Sentiment analysis (VADER + custom regulatory stance lexicon)
- Temporal evolution analysis
- Cross-jurisdictional comparison
- Statistical tests
"""

import re
import json
import warnings
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from scipy import stats

warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "analysis"
INPUT_PATH = DATA_DIR / "speeches_preprocessed.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
(RESULTS_DIR / "tables").mkdir(exist_ok=True)

# --- Custom regulatory stance lexicons (balanced: 50 terms each) ---
INNOVATION_POSITIVE = [
    'innovation', 'innovative', 'opportunity', 'opportunities',
    'benefits', 'beneficial', 'efficiency', 'productive', 'productivity',
    'empower', 'enable', 'enabling', 'transform', 'transformation',
    'modernize', 'modernise', 'advance', 'advancement',
    'competitive', 'competitiveness', 'inclusion', 'inclusive',
    'promising', 'enhance', 'improvement', 'improve', 'accelerate',
    'facilitate', 'streamline', 'optimize', 'optimise', 'agile', 'agility',
    'harness', 'leverage', 'unlock', 'frontier', 'breakthrough',
    'disruption', 'disruptive', 'sandbox', 'experiment', 'pilot',
    'augment', 'automate', 'automation', 'scalable', 'interoperable',
    'personalize', 'personalized', 'customization',
]

RISK_CAUTIONARY = [
    'concern', 'concerns', 'threat', 'threats',
    'vulnerability', 'vulnerabilities', 'danger',
    'caution', 'cautious', 'careful', 'prudent', 'prudence',
    'safeguard', 'protect', 'protection', 'oversight', 'supervision',
    'accountability',
    'bias', 'biased', 'unfair', 'discrimination', 'discriminatory',
    'opaque', 'opacity', 'unexplainable',
    'systemic', 'contagion', 'concentration', 'herding',
    'manipulation', 'fraud', 'malicious', 'misuse', 'abuse',
    'ethical', 'ethics', 'responsible', 'responsibility',
    'unintended', 'uncertainty', 'uncertain',
    'vigilant', 'vigilance', 'surveillance',
    'robust', 'robustness', 'resilience', 'resilient',
    'unregulated', 'unreliable', 'untested', 'unsafe',
]

# Multi-word phrases matched via regex (not single-word lookup)
RISK_CAUTIONARY_PHRASES = re.compile(
    r'\bblack[\s-]?box\b|\bunintended\s+consequence\b', re.IGNORECASE
)


def load_data():
    df = pd.read_csv(INPUT_PATH)
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['text_clean'])
    df = df[df['text_clean'].str.len() > 200]
    return df


# ===================== TOPIC MODELING =====================

def run_topic_modeling(df, n_topics=10, text_col='ai_paragraphs_clean'):
    """Run LDA topic modeling on AI-relevant paragraphs."""
    print("\n--- Topic Modeling (LDA) ---")

    texts = df[text_col].fillna('').tolist()
    texts = [t for t in texts if len(t.split()) > 20]

    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    custom_stops = set(ENGLISH_STOP_WORDS) | {
        str(y) for y in range(1950, 2035)
    } | {
        str(n) for n in range(100)
    } | {
        'https', 'http', 'www', 'com', 'org', 'html', 'pdf', 'al', 'et',
        'es', 'di', 'en', 'la', 'le', 'de', 'el', 'amp',
        'mr', 'ms', 'dr', 'sir', 'prof', 'governor', 'chairman', 'deputy',
        'president', 'vice', 'managing', 'director',
        'remarks', 'speech', 'conference', 'meeting', 'session', 'slide',
        'page', 'table', 'figure', 'chart', 'graph', 'footnote', 'ibid',
        'delivered', 'prepared', 'keynote', 'panel', 'opening',
    }
    vectorizer = CountVectorizer(
        max_df=0.85,
        min_df=10,
        max_features=5000,
        stop_words=list(custom_stops),
        ngram_range=(1, 2),
        token_pattern=r'\b[a-zA-Z]{2,}\b',
    )
    doc_term = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()

    lda = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=42,
        max_iter=50,
        learning_method='online',
        n_jobs=-1,
    )
    doc_topics = lda.fit_transform(doc_term)

    topics = {}
    print(f"\nTop words per topic (n={n_topics}):")
    for i, topic_dist in enumerate(lda.components_):
        top_indices = topic_dist.argsort()[-15:][::-1]
        top_words = [feature_names[j] for j in top_indices]
        topics[i] = top_words
        print(f"  Topic {i}: {', '.join(top_words[:10])}")

    perplexity = lda.perplexity(doc_term)
    log_likelihood = lda.score(doc_term)
    print(f"\nPerplexity: {perplexity:.2f}")
    print(f"Log-likelihood: {log_likelihood:.2f}")

    all_texts = df[text_col].fillna('').tolist()
    all_doc_term = vectorizer.transform(all_texts)
    all_doc_topics = lda.transform(all_doc_term)

    df['dominant_topic'] = all_doc_topics.argmax(axis=1)
    for i in range(n_topics):
        df[f'topic_{i}_weight'] = all_doc_topics[:, i]

    return df, topics, lda, vectorizer


# ===================== SENTIMENT & STANCE =====================

def compute_regulatory_stance(row):
    """Compute innovation vs. caution stance scores on AI-relevant paragraphs."""
    text = row.get('ai_paragraphs_clean', '') if isinstance(row, dict) else \
           row['ai_paragraphs_clean'] if 'ai_paragraphs_clean' in row.index else ''
    if not isinstance(text, str) or len(text) < 50:
        text = row.get('text_clean', '') if isinstance(row, dict) else \
               row.get('text_clean', '')
    if not isinstance(text, str) or len(text) < 50:
        return pd.Series({'innovation_score': 0, 'caution_score': 0, 'stance_ratio': 0})

    PUNCT = set('.,;:!?()[]{}"\'-/')
    words = text.lower().split()
    word_count = len(words)
    if word_count == 0:
        return pd.Series({'innovation_score': 0, 'caution_score': 0, 'stance_ratio': 0})

    cleaned = [w.strip(''.join(PUNCT)) for w in words]
    innov_set = set(INNOVATION_POSITIVE)
    caut_set = set(RISK_CAUTIONARY)

    innovation_count = sum(1 for w in cleaned if w in innov_set)
    caution_count = sum(1 for w in cleaned if w in caut_set)
    caution_count += len(RISK_CAUTIONARY_PHRASES.findall(text))

    innovation_score = (innovation_count / word_count) * 1000
    caution_score = (caution_count / word_count) * 1000

    total = innovation_count + caution_count
    stance_ratio = (innovation_count - caution_count) / total if total > 0 else 0

    return pd.Series({
        'innovation_score': innovation_score,
        'caution_score': caution_score,
        'stance_ratio': stance_ratio,
    })


def classify_stance(ratio):
    """Classify overall stance from ratio."""
    if ratio > 0.1:
        return 'Innovation-oriented'
    elif ratio < -0.1:
        return 'Risk-cautionary'
    else:
        return 'Balanced'


# ===================== TEMPORAL ANALYSIS =====================

def temporal_analysis(df):
    """Analyze how AI regulatory discourse evolves over time."""
    print("\n--- Temporal Analysis ---")

    yearly = df.groupby('year').agg(
        speech_count=('title', 'size'),
        mean_ai_intensity=('ai_intensity', 'mean'),
        mean_innovation=('innovation_score', 'mean'),
        mean_caution=('caution_score', 'mean'),
        mean_stance=('stance_ratio', 'mean'),
        pct_genai=('genai_llm', 'mean'),
        pct_regulation=('regulation_governance', 'mean'),
        pct_explainability=('explainability_fairness', 'mean'),
        pct_ethics=('ethics_trust', 'mean'),
        pct_cybersecurity=('cybersecurity', 'mean'),
        pct_systemic=('systemic_risk', 'mean'),
    ).round(3)

    yearly.to_csv(RESULTS_DIR / "tables" / "temporal_trends.csv")
    print("\nYearly trends:")
    print(yearly.to_string())

    if 'era' in df.columns:
        era_stats = df.groupby('era').agg(
            n=('title', 'size'),
            mean_stance=('stance_ratio', 'mean'),
            std_stance=('stance_ratio', 'std'),
            mean_ai_intensity=('ai_intensity', 'mean'),
            pct_genai=('genai_llm', 'mean'),
            pct_explainability=('explainability_fairness', 'mean'),
        ).round(3)
        era_stats.to_csv(RESULTS_DIR / "tables" / "era_comparison.csv")
        print("\nEra comparison:")
        print(era_stats.to_string())

    return yearly


# ===================== CROSS-JURISDICTIONAL ANALYSIS =====================

def jurisdictional_analysis(df):
    """Compare AI regulatory stance across jurisdictions."""
    print("\n--- Cross-Jurisdictional Analysis ---")

    top_jurisdictions = df['jurisdiction'].value_counts().head(10).index.tolist()
    if 'Other' in top_jurisdictions:
        top_jurisdictions.remove('Other')
    df_top = df[df['jurisdiction'].isin(top_jurisdictions)]

    juris_stats = df_top.groupby('jurisdiction').agg(
        n=('title', 'size'),
        mean_stance=('stance_ratio', 'mean'),
        std_stance=('stance_ratio', 'std'),
        mean_ai_intensity=('ai_intensity', 'mean'),
        pct_genai=('genai_llm', 'mean'),
        pct_regulation=('regulation_governance', 'mean'),
        pct_explainability=('explainability_fairness', 'mean'),
        pct_ethics=('ethics_trust', 'mean'),
        pct_fraud=('fraud_aml', 'mean'),
        pct_systemic=('systemic_risk', 'mean'),
        pct_cybersecurity=('cybersecurity', 'mean'),
    ).round(3)
    juris_stats = juris_stats.sort_values('mean_stance', ascending=False)
    juris_stats.to_csv(RESULTS_DIR / "tables" / "jurisdiction_comparison.csv")

    print("\nJurisdiction comparison (sorted by innovation stance):")
    print(juris_stats.to_string())

    region_stats = df.groupby('region').agg(
        n=('title', 'size'),
        mean_stance=('stance_ratio', 'mean'),
        mean_ai_intensity=('ai_intensity', 'mean'),
        pct_genai=('genai_llm', 'mean'),
        pct_regulation=('regulation_governance', 'mean'),
    ).round(3)
    region_stats.to_csv(RESULTS_DIR / "tables" / "region_comparison.csv")
    print("\nRegion comparison:")
    print(region_stats.to_string())

    return juris_stats, region_stats


# ===================== STATISTICAL TESTS =====================

def statistical_tests(df):
    """Run statistical tests for key hypotheses."""
    print("\n--- Statistical Tests ---")
    results = {}

    # H1: Stance differs across eras (Pre-ChatGPT vs Post-ChatGPT vs Post-EU AI Act)
    era_groups = [g['stance_ratio'].dropna().values for _, g in df.groupby('era') if len(g) > 10]
    if len(era_groups) >= 2:
        h_stat, p_val = stats.kruskal(*era_groups)
        results['era_stance_kruskal'] = {'H': round(h_stat, 3), 'p': round(p_val, 6)}
        print(f"\nH1 - Stance differs across eras: H={h_stat:.3f}, p={p_val:.6f}")

    # H2: AI intensity increases over time
    df_valid = df.dropna(subset=['year', 'ai_intensity'])
    if len(df_valid) > 30:
        tau, p_val = stats.kendalltau(df_valid['year'], df_valid['ai_intensity'])
        results['ai_intensity_trend'] = {'tau': round(tau, 3), 'p': round(p_val, 6)}
        print(f"H2 - AI intensity trend (Kendall): tau={tau:.3f}, p={p_val:.6f}")

    # H3: GenAI mentions surge after ChatGPT
    pre = df[df['era'] == 'Pre-ChatGPT (2017-2022)']['genai_llm'].mean()
    post = df[df['era'].isin(['Post-ChatGPT (2022-2024)', 'Post-EU AI Act (2024+)'])]['genai_llm'].mean()
    pre_n = df[df['era'] == 'Pre-ChatGPT (2017-2022)']['genai_llm']
    post_n = df[df['era'].isin(['Post-ChatGPT (2022-2024)', 'Post-EU AI Act (2024+)'])]['genai_llm']
    if len(pre_n) > 10 and len(post_n) > 10:
        u_stat, p_val = stats.mannwhitneyu(pre_n, post_n, alternative='less')
        results['genai_surge'] = {
            'pre_pct': round(pre * 100, 1),
            'post_pct': round(post * 100, 1),
            'U': round(u_stat, 1),
            'p': round(p_val, 6),
        }
        print(f"H3 - GenAI surge: pre={pre*100:.1f}%, post={post*100:.1f}%, U={u_stat:.1f}, p={p_val:.6f}")

    # H4: Jurisdictions differ in stance
    top_j = df['jurisdiction'].value_counts().head(8).index.tolist()
    if 'Other' in top_j:
        top_j.remove('Other')
    j_groups = [g['stance_ratio'].dropna().values
                for _, g in df[df['jurisdiction'].isin(top_j)].groupby('jurisdiction')
                if len(g) > 10]
    if len(j_groups) >= 3:
        h_stat, p_val = stats.kruskal(*j_groups)
        results['jurisdiction_stance_kruskal'] = {'H': round(h_stat, 3), 'p': round(p_val, 6)}
        print(f"H4 - Stance differs across jurisdictions: H={h_stat:.3f}, p={p_val:.6f}")

    # H5: Stance becomes more cautionary over time
    df_valid = df.dropna(subset=['year', 'stance_ratio'])
    if len(df_valid) > 30:
        tau, p_val = stats.kendalltau(df_valid['year'], df_valid['stance_ratio'])
        results['stance_trend'] = {'tau': round(tau, 3), 'p': round(p_val, 6)}
        print(f"H5 - Stance trend over time (Kendall): tau={tau:.3f}, p={p_val:.6f}")

    # H6: Explainability/fairness theme grows over time
    df_valid = df.dropna(subset=['year'])
    yearly_xai = df_valid.groupby('year')['explainability_fairness'].mean()
    if len(yearly_xai) > 4:
        tau, p_val = stats.kendalltau(yearly_xai.index, yearly_xai.values)
        results['xai_trend'] = {'tau': round(tau, 3), 'p': round(p_val, 6)}
        print(f"H6 - Explainability theme trend: tau={tau:.3f}, p={p_val:.6f}")

    with open(RESULTS_DIR / "tables" / "statistical_tests.json", 'w') as f:
        json.dump(results, f, indent=2)

    return results


# ===================== KEYWORD CO-OCCURRENCE =====================

def keyword_cooccurrence(df):
    """Analyze which AI themes co-occur in speeches."""
    print("\n--- Theme Co-occurrence ---")

    theme_cols = [
        'fintech_innovation', 'credit_risk', 'fraud_aml', 'consumer_protection',
        'cybersecurity', 'systemic_risk', 'regulation_governance',
        'explainability_fairness', 'genai_llm', 'data_analytics',
        'payments_cbdc', 'robo_advisory', 'ethics_trust', 'operational_resilience',
    ]

    existing_cols = [c for c in theme_cols if c in df.columns]
    cooccurrence = df[existing_cols].astype(int).T.dot(df[existing_cols].astype(int))

    diag = np.diag(cooccurrence.values).copy()
    diag[diag == 0] = 1
    normalized = cooccurrence.div(diag, axis=0)

    cooccurrence.to_csv(RESULTS_DIR / "tables" / "theme_cooccurrence.csv")
    normalized.to_csv(RESULTS_DIR / "tables" / "theme_cooccurrence_normalized.csv")

    print("Theme co-occurrence matrix saved.")
    return cooccurrence


# ===================== MAIN =====================

def main():
    print("=" * 60)
    print("NLP Analysis of Regulatory AI Speeches")
    print("=" * 60)

    df = load_data()
    print(f"Working with {len(df)} speeches")

    # Topic modeling
    df, topics, lda_model, vectorizer = run_topic_modeling(df, n_topics=8)

    # Sentiment / stance (computed on AI-relevant paragraphs for precision)
    print("\n--- Regulatory Stance Analysis ---")
    stance_scores = df.apply(compute_regulatory_stance, axis=1)
    df = pd.concat([df, stance_scores], axis=1)
    df['stance_label'] = df['stance_ratio'].apply(classify_stance)

    print(f"\nStance distribution:")
    print(df['stance_label'].value_counts().to_string())
    print(f"Mean stance ratio: {df['stance_ratio'].mean():.3f}")
    print(f"  (negative = more cautionary, positive = more innovation-oriented)")

    # Temporal analysis
    yearly = temporal_analysis(df)

    # Cross-jurisdictional analysis
    juris_stats, region_stats = jurisdictional_analysis(df)

    # Statistical tests
    test_results = statistical_tests(df)

    # Theme co-occurrence
    cooccurrence = keyword_cooccurrence(df)

    # Save enriched dataset
    df.to_csv(DATA_DIR / "speeches_analyzed.csv", index=False, encoding='utf-8-sig')

    # Save topic labels
    with open(RESULTS_DIR / "tables" / "lda_topics.json", 'w') as f:
        json.dump({str(k): v for k, v in topics.items()}, f, indent=2)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"Enriched dataset: {DATA_DIR / 'speeches_analyzed.csv'}")
    print(f"Tables saved to: {RESULTS_DIR / 'tables'}")


if __name__ == "__main__":
    main()
