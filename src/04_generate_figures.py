"""
Step 4: Generate publication-ready figures and tables.
"""

import json
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "analysis" / "figures"
TABLE_DIR = BASE_DIR / "analysis" / "tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 12,
    'axes.labelsize': 11,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
})

PALETTE = ['#2C3E50', '#E74C3C', '#3498DB', '#2ECC71', '#F39C12',
           '#9B59B6', '#1ABC9C', '#E67E22', '#34495E', '#E91E63']


def load_data():
    df = pd.read_csv(DATA_DIR / "speeches_analyzed.csv")
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['year'] = df['date'].dt.year
    return df


def fig1_speech_volume_and_intensity(df):
    """Figure 1: Speech volume and AI intensity over time."""
    yearly = df.groupby('year').agg(
        count=('title', 'size'),
        intensity=('ai_intensity', 'mean'),
    )

    fig, ax1 = plt.subplots(figsize=(8, 4.5))

    bars = ax1.bar(yearly.index, yearly['count'], color=PALETTE[2], alpha=0.7,
                   width=0.6, label='Number of AI-related speeches')
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Number of Speeches', color=PALETTE[2])
    ax1.tick_params(axis='y', labelcolor=PALETTE[2])

    ax2 = ax1.twinx()
    ax2.plot(yearly.index, yearly['intensity'], color=PALETTE[1], linewidth=2.5,
             marker='o', markersize=6, label='AI keyword intensity')
    ax2.set_ylabel('AI Keyword Intensity\n(mentions per 1,000 words)', color=PALETTE[1])
    ax2.tick_params(axis='y', labelcolor=PALETTE[1])

    ax1.axvline(x=2022.92, color='gray', linestyle='--', alpha=0.6, linewidth=1)
    ax1.text(2022.92, ax1.get_ylim()[1] * 0.95, ' ChatGPT\n release',
             fontsize=8, color='gray', ha='left', va='top')

    ax1.axvline(x=2024.58, color='gray', linestyle=':', alpha=0.6, linewidth=1)
    ax1.text(2024.58, ax1.get_ylim()[1] * 0.85, ' EU AI Act\n in force',
             fontsize=8, color='gray', ha='left', va='top')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left', framealpha=0.9)

    ax1.set_xticks(yearly.index)
    plt.title('Growth of AI-Related Regulatory Discourse (2017–2026)')
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_volume_intensity.png")
    plt.savefig(FIG_DIR / "fig1_volume_intensity.pdf")
    plt.close()
    print("Figure 1 saved.")


def fig2_stance_evolution(df):
    """Figure 2: Regulatory stance evolution over time."""
    yearly = df.groupby('year').agg(
        innovation=('innovation_score', 'mean'),
        caution=('caution_score', 'mean'),
        stance=('stance_ratio', 'mean'),
        stance_se=('stance_ratio', 'sem'),
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(yearly.index, yearly['innovation'], color=PALETTE[3], linewidth=2,
             marker='s', markersize=5, label='Innovation-positive words')
    ax1.plot(yearly.index, yearly['caution'], color=PALETTE[1], linewidth=2,
             marker='^', markersize=5, label='Risk-cautionary words')
    ax1.axvline(x=2022.92, color='gray', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Year')
    ax1.set_ylabel('Word Frequency (per 1,000 words)')
    ax1.set_title('(a) Innovation vs. Caution Lexicon Frequencies')
    ax1.legend(framealpha=0.9)
    ax1.set_xticks(yearly.index)
    ax1.tick_params(axis='x', rotation=45)

    ax2.plot(yearly.index, yearly['stance'], color=PALETTE[0], linewidth=2.5,
             marker='o', markersize=6)
    ax2.fill_between(yearly.index,
                     yearly['stance'] - 1.96 * yearly['stance_se'],
                     yearly['stance'] + 1.96 * yearly['stance_se'],
                     alpha=0.2, color=PALETTE[0])
    ax2.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax2.axvline(x=2022.92, color='gray', linestyle='--', alpha=0.5)
    ax2.text(2022.92, ax2.get_ylim()[1] * 0.9, ' ChatGPT', fontsize=8, color='gray')
    ax2.set_xlabel('Year')
    ax2.set_ylabel('Stance Ratio\n(−1 = cautionary, +1 = innovation)')
    ax2.set_title('(b) Regulatory Stance Ratio Over Time')
    ax2.set_xticks(yearly.index)
    ax2.tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_stance_evolution.png")
    plt.savefig(FIG_DIR / "fig2_stance_evolution.pdf")
    plt.close()
    print("Figure 2 saved.")


def fig3_jurisdiction_comparison(df):
    """Figure 3: Cross-jurisdictional stance comparison."""
    top_j = ['United States', 'European Union', 'United Kingdom', 'Singapore',
             'Japan', 'India', 'Italy', 'Germany', 'Malaysia']
    df_top = df[df['jurisdiction'].isin(top_j)]

    juris_stats = df_top.groupby('jurisdiction').agg(
        stance=('stance_ratio', 'mean'),
        stance_se=('stance_ratio', 'sem'),
        n=('title', 'size'),
    ).sort_values('stance', ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))

    colors = [PALETTE[1] if s < -0.05 else PALETTE[3] if s > 0.05 else PALETTE[8]
              for s in juris_stats['stance']]

    bars = ax.barh(range(len(juris_stats)), juris_stats['stance'],
                   xerr=1.96 * juris_stats['stance_se'],
                   color=colors, alpha=0.8, height=0.6,
                   error_kw={'linewidth': 1, 'capsize': 3})

    ax.set_yticks(range(len(juris_stats)))
    ax.set_yticklabels([f"{j} (n={juris_stats.loc[j, 'n']:.0f})"
                        for j in juris_stats.index])
    ax.axvline(x=0, color='gray', linestyle='-', alpha=0.3)
    ax.set_xlabel('Mean Regulatory Stance Ratio\n(← Risk-cautionary | Innovation-oriented →)')
    ax.set_title('Regulatory AI Stance by Jurisdiction')

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_jurisdiction_stance.png")
    plt.savefig(FIG_DIR / "fig3_jurisdiction_stance.pdf")
    plt.close()
    print("Figure 3 saved.")


def fig4_theme_heatmap(df):
    """Figure 4: Theme prevalence heatmap by jurisdiction and era."""
    themes = ['fintech_innovation', 'credit_risk', 'fraud_aml', 'cybersecurity',
              'systemic_risk', 'regulation_governance', 'explainability_fairness',
              'genai_llm', 'ethics_trust', 'operational_resilience']
    theme_labels = ['FinTech\nInnovation', 'Credit\nRisk', 'Fraud/\nAML', 'Cyber-\nsecurity',
                    'Systemic\nRisk', 'Regulation/\nGovernance', 'Explain-\nability',
                    'GenAI/\nLLM', 'Ethics/\nTrust', 'Operational\nResilience']

    top_j = ['United States', 'European Union', 'United Kingdom', 'Singapore',
             'Japan', 'India', 'Italy', 'Germany', 'Malaysia']
    df_top = df[df['jurisdiction'].isin(top_j)]

    heatmap_data = df_top.groupby('jurisdiction')[themes].mean() * 100
    heatmap_data = heatmap_data.loc[top_j]
    heatmap_data.columns = theme_labels

    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.heatmap(heatmap_data, annot=True, fmt='.0f', cmap='YlOrRd',
                linewidths=0.5, ax=ax, cbar_kws={'label': '% of speeches'})
    ax.set_title('AI Theme Prevalence by Jurisdiction (% of speeches mentioning theme)')
    ax.set_ylabel('')
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_theme_heatmap.png")
    plt.savefig(FIG_DIR / "fig4_theme_heatmap.pdf")
    plt.close()
    print("Figure 4 saved.")


def fig5_genai_surge(df):
    """Figure 5: GenAI/LLM theme emergence over time."""
    themes_over_time = ['genai_llm', 'explainability_fairness', 'ethics_trust',
                        'cybersecurity', 'regulation_governance']
    labels = ['GenAI/LLM', 'Explainability/Fairness', 'Ethics/Trust',
              'Cybersecurity', 'Regulation/Governance']

    yearly = df.groupby('year')[themes_over_time].mean() * 100

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (theme, label) in enumerate(zip(themes_over_time, labels)):
        ax.plot(yearly.index, yearly[theme], color=PALETTE[i], linewidth=2,
                marker='o', markersize=5, label=label)

    ax.axvline(x=2022.92, color='gray', linestyle='--', alpha=0.5)
    ax.text(2022.92, ax.get_ylim()[1] * 0.95, ' ChatGPT', fontsize=8, color='gray')
    ax.set_xlabel('Year')
    ax.set_ylabel('% of Speeches Mentioning Theme')
    ax.set_title('Evolution of Key AI Themes in Regulatory Discourse')
    ax.legend(loc='best', framealpha=0.9)
    ax.set_xticks(yearly.index)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_theme_evolution.png")
    plt.savefig(FIG_DIR / "fig5_theme_evolution.pdf")
    plt.close()
    print("Figure 5 saved.")


def fig6_region_stance_by_era(df):
    """Figure 6: Regional stance comparison across eras."""
    regions = ['Americas', 'Europe', 'Asia-Pacific']
    eras = ['Pre-ChatGPT (2017-2022)', 'Post-ChatGPT (2022-2024)', 'Post-EU AI Act (2024+)']

    df_filtered = df[df['region'].isin(regions) & df['era'].isin(eras)]

    fig, ax = plt.subplots(figsize=(8, 5))

    era_labels = ['Pre-ChatGPT\n(2017-2022)', 'Post-ChatGPT\n(2022-2024)', 'Post-EU AI Act\n(2024+)']

    x = np.arange(len(regions))
    width = 0.25

    for i, (era, label) in enumerate(zip(eras, era_labels)):
        era_data = df_filtered[df_filtered['era'] == era]
        means = [era_data[era_data['region'] == r]['stance_ratio'].mean() for r in regions]
        sems = [era_data[era_data['region'] == r]['stance_ratio'].sem() for r in regions]
        ax.bar(x + i * width, means, width, yerr=[1.96 * s for s in sems],
               label=label, color=PALETTE[i], alpha=0.8,
               error_kw={'linewidth': 1, 'capsize': 3})

    ax.set_xticks(x + width)
    ax.set_xticklabels(regions)
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.set_ylabel('Mean Stance Ratio\n(← cautionary | innovation →)')
    ax.set_title('Regulatory Stance by Region and Era')
    ax.legend(framealpha=0.9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_region_era_stance.png")
    plt.savefig(FIG_DIR / "fig6_region_era_stance.pdf")
    plt.close()
    print("Figure 6 saved.")


def fig7_topic_distribution(df):
    """Figure 7: LDA topic distribution."""
    with open(TABLE_DIR / "lda_topics.json") as f:
        topics = json.load(f)

    topic_labels = {
        0: 'Digital Financial Markets',
        1: 'AI Risk & RegTech',
        2: 'Monetary Policy & Stability',
        3: 'Prudential & Efficiency',
        4: 'Generative AI',
        5: 'Data & Machine Learning',
        6: 'RegTech & Chatbots',
        7: 'AI & Productivity',
    }

    topic_counts = df['dominant_topic'].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [topic_labels.get(i, f'Topic {i}') for i in topic_counts.index]
    bars = ax.barh(range(len(topic_counts)), topic_counts.values,
                   color=[PALETTE[i % len(PALETTE)] for i in range(len(topic_counts))],
                   alpha=0.8)
    ax.set_yticks(range(len(topic_counts)))
    ax.set_yticklabels(labels)
    ax.set_xlabel('Number of Speeches')
    ax.set_title('Distribution of Dominant LDA Topics')

    for bar, count in zip(bars, topic_counts.values):
        ax.text(bar.get_width() + 3, bar.get_y() + bar.get_height() / 2,
                f'{count}', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_topic_distribution.png")
    plt.savefig(FIG_DIR / "fig7_topic_distribution.pdf")
    plt.close()
    print("Figure 7 saved.")


def table_summary_statistics(df):
    """Generate summary statistics table for the manuscript."""
    stats = {
        'Total speeches analyzed': len(df),
        'Date range': f"{df['year'].min():.0f}–{df['year'].max():.0f}",
        'Unique jurisdictions': df['jurisdiction'].nunique(),
        'Unique institutions': df['institution'].nunique(),
        'Unique speakers': df['author'].nunique(),
        'Mean word count': f"{df['word_count'].mean():.0f}",
        'Median word count': f"{df['word_count'].median():.0f}",
        'Mean AI keyword intensity': f"{df['ai_intensity'].mean():.2f}",
        'Speeches mentioning GenAI/LLM': f"{df['genai_llm'].sum():.0f} ({df['genai_llm'].mean()*100:.1f}%)",
        'Mean themes per speech': f"{df['theme_count'].mean():.1f}",
    }

    stats_df = pd.DataFrame(list(stats.items()), columns=['Metric', 'Value'])
    stats_df.to_csv(TABLE_DIR / "summary_statistics.csv", index=False)
    print("\nSummary statistics table saved.")
    print(stats_df.to_string(index=False))


def main():
    print("=" * 60)
    print("Generating Publication Figures")
    print("=" * 60)

    df = load_data()
    print(f"Loaded {len(df)} speeches\n")

    fig1_speech_volume_and_intensity(df)
    fig2_stance_evolution(df)
    fig3_jurisdiction_comparison(df)
    fig4_theme_heatmap(df)
    fig5_genai_surge(df)
    fig6_region_stance_by_era(df)
    fig7_topic_distribution(df)
    table_summary_statistics(df)

    print(f"\nAll figures saved to {FIG_DIR}")
    print("Done!")


if __name__ == "__main__":
    main()
