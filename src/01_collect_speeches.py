"""
Step 1: Download and filter BIS central bank speeches for AI-related content.

Data source: BIS Central Bankers' Speeches database
https://www.bis.org/speeches/central-bank/download

Downloads speech data for 2017-2026, filters for AI-related content,
and saves a clean dataset for analysis.
"""

import requests
import zipfile
import io
import os
import re
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "regulatory_texts"
OUTPUT_PATH = DATA_DIR / "ai_regulatory_speeches.csv"

BIS_URL_TEMPLATE = "https://www.bis.org/pages/download-central-bankers-speeches/speeches-{year}.zip"
YEARS = range(2017, 2027)

AI_KEYWORDS = [
    r'\bartificial\s+intelligence\b',
    r'\b(?:machine|deep)\s+learning\b',
    r'\bneural\s+network',
    r'\bAI\b',
    r'\bGenAI\b',
    r'\bgenerative\s+AI\b',
    r'\blarge\s+language\s+model',
    r'\bLLM[s]?\b',
    r'\bGPT\b',
    r'\bChatGPT\b',
    r'\balgorithm(?:ic|s)\b',
    r'\bautomated\s+decision',
    r'\brobo[\s-]?advis',
    r'\bnatural\s+language\s+processing\b',
    r'\bNLP\b',
    r'\bsupervised\s+learning\b',
    r'\bunsupervised\s+learning\b',
    r'\breinforcement\s+learning\b',
    r'\bmodel\s+risk\b',
    r'\bexplainab',
    r'\bXAI\b',
    r'\bfairness\b.*\balgorithm',
    r'\balgorithm.*\bfairness\b',
    r'\bbias\b.*\b(?:model|algorithm|AI|machine)',
    r'\b(?:model|algorithm|AI|machine).*\bbias\b',
    r'\bRegTech\b',
    r'\bSupTech\b',
]

AI_PATTERN = re.compile('|'.join(AI_KEYWORDS), re.IGNORECASE)

JURISDICTION_MAP = {
    'Federal Reserve': 'United States',
    'Board of Governors': 'United States',
    'Federal Reserve Bank': 'United States',
    'Securities and Exchange Commission': 'United States',
    'Office of the Comptroller': 'United States',
    'Consumer Financial Protection': 'United States',
    'European Central Bank': 'European Union',
    'ECB': 'European Union',
    'Bank of England': 'United Kingdom',
    'Financial Conduct Authority': 'United Kingdom',
    'Prudential Regulation Authority': 'United Kingdom',
    'FCA': 'United Kingdom',
    'Monetary Authority of Singapore': 'Singapore',
    'MAS': 'Singapore',
    'Bank for International Settlements': 'International',
    'BIS': 'International',
    'Financial Stability Board': 'International',
    'FSB': 'International',
    'Basel Committee': 'International',
    'Deutsche Bundesbank': 'Germany',
    'Banque de France': 'France',
    'ACPR': 'France',
    'Bank of Japan': 'Japan',
    'Bank of Canada': 'Canada',
    'Reserve Bank of Australia': 'Australia',
    'APRA': 'Australia',
    'Reserve Bank of India': 'India',
    'People\'s Bank of China': 'China',
    'Hong Kong Monetary Authority': 'Hong Kong',
    'HKMA': 'Hong Kong',
    'Bank of Korea': 'South Korea',
    'Swiss National Bank': 'Switzerland',
    'FINMA': 'Switzerland',
    'De Nederlandsche Bank': 'Netherlands',
    'Riksbank': 'Sweden',
    'Norges Bank': 'Norway',
    'Bank of Italy': 'Italy',
    'Banco de España': 'Spain',
    'Central Bank of Ireland': 'Ireland',
    'Bank Negara Malaysia': 'Malaysia',
    'Bangko Sentral ng Pilipinas': 'Philippines',
    'Bank Indonesia': 'Indonesia',
    'Bank of Thailand': 'Thailand',
}


def download_year(year: int) -> pd.DataFrame:
    """Download BIS speeches for a given year."""
    url = BIS_URL_TEMPLATE.format(year=year)
    cache_path = RAW_DIR / f"speeches-{year}.zip"

    if cache_path.exists():
        print(f"  Using cached {cache_path.name}")
        with zipfile.ZipFile(cache_path, 'r') as z:
            csv_name = z.namelist()[0]
            with z.open(csv_name) as f:
                return pd.read_csv(f)

    print(f"  Downloading {url}...")
    r = requests.get(url, timeout=120)
    r.raise_for_status()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, 'wb') as f:
        f.write(r.content)

    with zipfile.ZipFile(io.BytesIO(r.content), 'r') as z:
        csv_name = z.namelist()[0]
        with z.open(csv_name) as f:
            return pd.read_csv(f)


def detect_jurisdiction(description: str, title: str, author: str) -> str:
    """Map speech to jurisdiction based on description/institution."""
    combined = f"{description} {title} {author}"
    for keyword, jurisdiction in JURISDICTION_MAP.items():
        if keyword.lower() in combined.lower():
            return jurisdiction
    return "Other"


def detect_institution(description: str) -> str:
    """Extract the institution name from the speech description."""
    institutions = [
        'Board of Governors of the Federal Reserve System',
        'Federal Reserve Bank of New York',
        'Federal Reserve Bank of',
        'European Central Bank',
        'Bank of England',
        'Financial Conduct Authority',
        'Prudential Regulation Authority',
        'Monetary Authority of Singapore',
        'Bank for International Settlements',
        'Financial Stability Board',
        'Basel Committee on Banking Supervision',
        'Deutsche Bundesbank',
        'Banque de France',
        'Bank of Japan',
        'Bank of Canada',
        'Reserve Bank of Australia',
        'Australian Prudential Regulation Authority',
        'Reserve Bank of India',
        "People's Bank of China",
        'Hong Kong Monetary Authority',
        'Bank of Korea',
        'Swiss National Bank',
        'FINMA',
        'De Nederlandsche Bank',
        'Sveriges Riksbank',
        'Norges Bank',
        'Bank of Italy',
        'Banco de España',
        'Central Bank of Ireland',
        'Bank Negara Malaysia',
        'Bangko Sentral ng Pilipinas',
        'Bank Indonesia',
        'Bank of Thailand',
        'Securities and Exchange Commission',
        'Office of the Comptroller of the Currency',
        'Consumer Financial Protection Bureau',
    ]
    desc_lower = description.lower() if description else ""
    for inst in institutions:
        if inst.lower() in desc_lower:
            return inst
    return "Unknown"


def count_ai_mentions(text: str) -> int:
    """Count number of AI-related keyword matches in text."""
    if not isinstance(text, str):
        return 0
    return len(AI_PATTERN.findall(text))


def extract_ai_paragraphs(text: str) -> str:
    """Extract paragraphs containing AI-related keywords."""
    if not isinstance(text, str):
        return ""
    paragraphs = text.split('\n')
    ai_paragraphs = [p.strip() for p in paragraphs if AI_PATTERN.search(p)]
    return '\n\n'.join(ai_paragraphs)


def main():
    print("=" * 60)
    print("BIS Central Bank Speeches - AI Content Collection")
    print("=" * 60)

    all_speeches = []
    for year in YEARS:
        print(f"\nProcessing {year}...")
        try:
            df = download_year(year)
            df['year'] = year
            all_speeches.append(df)
            print(f"  Found {len(df)} speeches")
        except Exception as e:
            print(f"  ERROR downloading {year}: {e}")

    if not all_speeches:
        print("No data collected!")
        return

    full_df = pd.concat(all_speeches, ignore_index=True)
    print(f"\nTotal speeches collected: {len(full_df)}")

    print("\nFiltering for AI-related content...")
    full_df['text_str'] = full_df['text'].fillna('')
    full_df['title_str'] = full_df['title'].fillna('')
    full_df['desc_str'] = full_df['description'].fillna('')

    full_df['ai_in_text'] = full_df['text_str'].apply(lambda x: bool(AI_PATTERN.search(x)))
    full_df['ai_in_title'] = full_df['title_str'].apply(lambda x: bool(AI_PATTERN.search(x)))

    ai_df = full_df[full_df['ai_in_text'] | full_df['ai_in_title']].copy()
    print(f"AI-related speeches: {len(ai_df)} ({len(ai_df)/len(full_df)*100:.1f}%)")

    print("\nEnriching metadata...")
    ai_df['jurisdiction'] = ai_df.apply(
        lambda row: detect_jurisdiction(
            str(row.get('description', '')),
            str(row.get('title', '')),
            str(row.get('author', ''))
        ), axis=1
    )
    ai_df['institution'] = ai_df['desc_str'].apply(detect_institution)
    ai_df['ai_mention_count'] = ai_df['text_str'].apply(count_ai_mentions)
    ai_df['ai_paragraphs'] = ai_df['text_str'].apply(extract_ai_paragraphs)
    ai_df['text_length'] = ai_df['text_str'].apply(len)
    ai_df['word_count'] = ai_df['text_str'].apply(lambda x: len(x.split()))

    ai_df['date'] = pd.to_datetime(ai_df['date'], errors='coerce')
    ai_df['year'] = ai_df['date'].dt.year
    ai_df['month'] = ai_df['date'].dt.month
    ai_df['quarter'] = ai_df['date'].dt.quarter

    output_cols = [
        'url', 'title', 'description', 'date', 'year', 'month', 'quarter',
        'author', 'jurisdiction', 'institution',
        'ai_mention_count', 'text_length', 'word_count',
        'text', 'ai_paragraphs'
    ]
    ai_df = ai_df[[c for c in output_cols if c in ai_df.columns]]
    ai_df = ai_df.sort_values('date').reset_index(drop=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ai_df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
    print(f"\nSaved {len(ai_df)} AI-related speeches to {OUTPUT_PATH}")

    print("\n" + "=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    print(f"\nSpeeches by year:")
    print(ai_df.groupby('year').size().to_string())
    print(f"\nTop 10 jurisdictions:")
    print(ai_df['jurisdiction'].value_counts().head(10).to_string())
    print(f"\nTop 10 institutions:")
    print(ai_df['institution'].value_counts().head(10).to_string())
    print(f"\nMean AI mentions per speech: {ai_df['ai_mention_count'].mean():.1f}")
    print(f"Median word count: {ai_df['word_count'].median():.0f}")


if __name__ == "__main__":
    main()
