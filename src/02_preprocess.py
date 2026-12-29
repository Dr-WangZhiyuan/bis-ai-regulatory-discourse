"""
Step 2: Preprocess AI-related speeches for NLP analysis.

- Improve jurisdiction/institution mapping
- Clean text
- Extract AI-focused paragraphs
- Compute AI intensity metrics
- Create analysis-ready dataset
"""

import re
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INPUT_PATH = DATA_DIR / "ai_regulatory_speeches.csv"
OUTPUT_PATH = DATA_DIR / "speeches_preprocessed.csv"


INSTITUTION_PATTERNS = [
    (r'Federal Reserve Bank of New York', 'Federal Reserve Bank of New York', 'United States'),
    (r'Federal Reserve Bank of \w+', 'Federal Reserve (Regional)', 'United States'),
    (r'Board of Governors of the Federal Reserve', 'Federal Reserve Board', 'United States'),
    (r'Federal Reserve System', 'Federal Reserve Board', 'United States'),
    (r'European Central Bank', 'European Central Bank', 'European Union'),
    (r'Bank of England', 'Bank of England', 'United Kingdom'),
    (r'Financial Conduct Authority', 'Financial Conduct Authority', 'United Kingdom'),
    (r'Prudential Regulation Authority', 'Prudential Regulation Authority', 'United Kingdom'),
    (r'Monetary Authority of Singapore', 'Monetary Authority of Singapore', 'Singapore'),
    (r'Bank for International Settlements', 'Bank for International Settlements', 'International'),
    (r'Financial Stability Board', 'Financial Stability Board', 'International'),
    (r'Basel Committee', 'Basel Committee', 'International'),
    (r'Deutsche Bundesbank', 'Deutsche Bundesbank', 'Germany'),
    (r'BaFin|Federal Financial Supervisory', 'BaFin', 'Germany'),
    (r'Banque de France', 'Banque de France', 'France'),
    (r'ACPR|Autorité de contrôle prudentiel', 'ACPR', 'France'),
    (r'AMF.*France|Autorité des marchés financiers', 'AMF France', 'France'),
    (r'Bank of Japan', 'Bank of Japan', 'Japan'),
    (r'Financial Services Agency.*Japan|Japan Financial Services Agency|JFSA', 'JFSA', 'Japan'),
    (r'Bank of Canada', 'Bank of Canada', 'Canada'),
    (r'Reserve Bank of Australia', 'Reserve Bank of Australia', 'Australia'),
    (r'Australian Prudential Regulation Authority|APRA', 'APRA', 'Australia'),
    (r'Australian Securities and Investments Commission|ASIC', 'ASIC', 'Australia'),
    (r'Reserve Bank of India', 'Reserve Bank of India', 'India'),
    (r"People's Bank of China|People\'s Bank of China|PBOC", 'PBOC', 'China'),
    (r'Hong Kong Monetary Authority|HKMA', 'HKMA', 'Hong Kong'),
    (r'Securities and Futures Commission.*Hong Kong', 'SFC Hong Kong', 'Hong Kong'),
    (r'Bank of Korea', 'Bank of Korea', 'South Korea'),
    (r'Financial Supervisory Service.*Korea', 'FSS Korea', 'South Korea'),
    (r'Swiss National Bank', 'Swiss National Bank', 'Switzerland'),
    (r'FINMA', 'FINMA', 'Switzerland'),
    (r'De Nederlandsche Bank', 'De Nederlandsche Bank', 'Netherlands'),
    (r'Sveriges Riksbank|Riksbank', 'Sveriges Riksbank', 'Sweden'),
    (r'Norges Bank', 'Norges Bank', 'Norway'),
    (r'Bank of Italy|Banca d\'Italia', 'Bank of Italy', 'Italy'),
    (r'Banco de España', 'Banco de España', 'Spain'),
    (r'Central Bank of Ireland', 'Central Bank of Ireland', 'Ireland'),
    (r'Bank Negara Malaysia', 'Bank Negara Malaysia', 'Malaysia'),
    (r'Bangko Sentral ng Pilipinas', 'Bangko Sentral ng Pilipinas', 'Philippines'),
    (r'Bank Indonesia', 'Bank Indonesia', 'Indonesia'),
    (r'Bank of Thailand', 'Bank of Thailand', 'Thailand'),
    (r'South African Reserve Bank|SARB', 'SARB', 'South Africa'),
    (r'Central Bank of Brazil|Banco Central do Brasil', 'BCB', 'Brazil'),
    (r'Bank of Mexico|Banco de México', 'Banxico', 'Mexico'),
    (r'Securities and Exchange Commission', 'SEC', 'United States'),
    (r'Commodity Futures Trading Commission|CFTC', 'CFTC', 'United States'),
    (r'Office of the Comptroller of the Currency|OCC', 'OCC', 'United States'),
    (r'Federal Deposit Insurance Corporation|FDIC', 'FDIC', 'United States'),
    (r'Consumer Financial Protection Bureau|CFPB', 'CFPB', 'United States'),
    (r'European Banking Authority|EBA', 'EBA', 'European Union'),
    (r'European Securities and Markets Authority|ESMA', 'ESMA', 'European Union'),
    (r'European Insurance and Occupational Pensions Authority|EIOPA', 'EIOPA', 'European Union'),
    (r'Single Resolution Board|SRB', 'SRB', 'European Union'),
    (r'National Bank of Belgium|Nationale Bank van België', 'NBB', 'Belgium'),
    (r'Central Bank of the Republic of Turkey', 'CBRT', 'Turkey'),
    (r'Bank of Israel', 'Bank of Israel', 'Israel'),
    (r'Saudi Central Bank|SAMA', 'SAMA', 'Saudi Arabia'),
    (r'Central Bank of the UAE|CBUAE', 'CBUAE', 'UAE'),
    (r'National Bank of Poland', 'NBP', 'Poland'),
    (r'Czech National Bank', 'CNB', 'Czech Republic'),
    (r'Central Bank of Chile|Banco Central de Chile', 'BCCh', 'Chile'),
    (r'Bank of Greece', 'Bank of Greece', 'Greece'),
    (r'Banco de Portugal', 'Banco de Portugal', 'Portugal'),
    (r'Central Bank of Nigeria', 'CBN', 'Nigeria'),
    (r'Bank of Ghana', 'BOG', 'Ghana'),
    (r'Reserve Bank of New Zealand', 'RBNZ', 'New Zealand'),
]

REGION_MAP = {
    'United States': 'Americas',
    'Canada': 'Americas',
    'Brazil': 'Americas',
    'Mexico': 'Americas',
    'Chile': 'Americas',
    'European Union': 'Europe',
    'United Kingdom': 'Europe',
    'Germany': 'Europe',
    'France': 'Europe',
    'Italy': 'Europe',
    'Spain': 'Europe',
    'Netherlands': 'Europe',
    'Ireland': 'Europe',
    'Belgium': 'Europe',
    'Switzerland': 'Europe',
    'Sweden': 'Europe',
    'Norway': 'Europe',
    'Poland': 'Europe',
    'Czech Republic': 'Europe',
    'Greece': 'Europe',
    'Portugal': 'Europe',
    'Turkey': 'Europe',
    'Singapore': 'Asia-Pacific',
    'Japan': 'Asia-Pacific',
    'China': 'Asia-Pacific',
    'Hong Kong': 'Asia-Pacific',
    'South Korea': 'Asia-Pacific',
    'India': 'Asia-Pacific',
    'Australia': 'Asia-Pacific',
    'New Zealand': 'Asia-Pacific',
    'Malaysia': 'Asia-Pacific',
    'Thailand': 'Asia-Pacific',
    'Indonesia': 'Asia-Pacific',
    'Philippines': 'Asia-Pacific',
    'Israel': 'Middle East & Africa',
    'Saudi Arabia': 'Middle East & Africa',
    'UAE': 'Middle East & Africa',
    'South Africa': 'Middle East & Africa',
    'Nigeria': 'Middle East & Africa',
    'Ghana': 'Middle East & Africa',
    'International': 'International',
}

AI_THEME_PATTERNS = {
    'fintech_innovation': re.compile(
        r'\bfintech\b|\bfinancial\s+technology\b|\bfinancial\s+innovation\b|\bdigital\s+transformation\b'
        r'|\bdigital\s+finance\b|\bopen\s+banking\b|\bneobank\b|\bchallenger\s+bank\b',
        re.IGNORECASE
    ),
    'credit_risk': re.compile(
        r'\bcredit\s+(?:scor|risk|assess|model|decision)\w*\b.{0,60}\b(?:AI|algorithm|machine\s+learning)\b'
        r'|\b(?:AI|algorithm|machine\s+learning)\b.{0,60}\bcredit\s+(?:scor|risk|assess|model|decision)\w*\b'
        r'|\blending\b.{0,60}\b(?:AI|algorithm|model)\b'
        r'|\b(?:AI|algorithm)\b.{0,60}\blending\b'
        r'|\bloan\b.{0,60}\b(?:AI|algorithm)\b',
        re.IGNORECASE
    ),
    'fraud_aml': re.compile(
        r'\bfraud\b|\banti[\s-]?money\s+laundering\b|\bAML\b|\bKYC\b|\bknow\s+your\s+customer\b'
        r'|\bfinancial\s+crime\b|\bsuspicious\s+(?:transaction|activity)\b',
        re.IGNORECASE
    ),
    'consumer_protection': re.compile(
        r'\bconsumer\s+protection\b|\bcustomer\s+(?:protection|rights|welfare)\b'
        r'|\bfair\s+(?:lending|treatment)\b|\bsuitability\b|\bconduct\s+risk\b',
        re.IGNORECASE
    ),
    'cybersecurity': re.compile(
        r'\bcyber\b|\bcybersecurity\b|\bdata\s+(?:breach|protection|privacy)\b|\bGDPR\b'
        r'|\bransomware\b|\bdeepfake\b|\bphishing\b',
        re.IGNORECASE
    ),
    'systemic_risk': re.compile(
        r'\bsystemic\s+risk\b.{0,80}\b(?:AI|algorithm|model|technolog|automat|digital)\b'
        r'|\b(?:AI|algorithm|automat\w+|digital)\b.{0,80}\bsystemic\s+risk\b'
        r'|\bfinancial\s+stability\b.{0,80}\b(?:AI|algorithm|model|automat|digital)\b'
        r'|\b(?:AI|algorithm|automat\w+|digital)\b.{0,80}\bfinancial\s+stability\b'
        r'|\bmacroprudential\b.{0,60}\b(?:AI|algorithm|technolog)\b'
        r'|\bconcentration\s+risk\b.{0,60}\b(?:AI|algorithm|model)\b'
        r'|\b(?:AI|algorithm)\b.{0,60}\bherding\b',
        re.IGNORECASE
    ),
    'regulation_governance': re.compile(
        r'\bregulat(?:ion|ory|or)\b.{0,80}\b(?:AI|algorithm|machine\s+learning|artificial\s+intelligence)\b'
        r'|\b(?:AI|algorithm|artificial\s+intelligence)\b.{0,80}\bregulat\w*\b'
        r'|\bAI\s+governance\b|\balgorithm\w*\s+governance\b'
        r'|\bsupervis(?:ion|ory)\b.{0,60}\b(?:technolog|AI|algorithm|FinTech)\b'
        r'|\bRegTech\b|\bSupTech\b',
        re.IGNORECASE
    ),
    'explainability_fairness': re.compile(
        r'\bexplainab\w+\b|\binterpretab\w+\b'
        r'|\btransparenc\w+\b.{0,80}\b(?:AI|algorithm|model)\b'
        r'|\b(?:AI|algorithm|model)\b.{0,80}\btransparenc\w+\b'
        r'|\b(?:algorithmic|AI)\s+(?:fairness|bias)\b'
        r'|\bbias\b.{0,60}\b(?:AI|algorithm|model|machine\s+learning)\b'
        r'|\b(?:AI|algorithm|machine\s+learning)\b.{0,60}\bbias\b'
        r'|\bXAI\b|\bblack[\s-]?box\b',
        re.IGNORECASE
    ),
    'genai_llm': re.compile(
        r'\bgenerative\s+AI\b|\bGenAI\b|\blarge\s+language\s+model\b|\bLLM\b|\bGPT\b'
        r'|\bChatGPT\b|\bfoundation\s+model\b|\btransformer\b',
        re.IGNORECASE
    ),
    'data_analytics': re.compile(
        r'\bbig\s+data\b|\bdata\s+analy\w+\b|\bpredictive\s+(?:analy|model)\b'
        r'|\balternative\s+data\b|\bdata[\s-]?driven\b',
        re.IGNORECASE
    ),
    'payments_cbdc': re.compile(
        r'\bCBDC\b|\bcentral\s+bank\s+digital\s+currenc\w+\b|\bdigital\s+(?:payment|money|currenc)\b'
        r'|\bstablecoin\b|\bcryptocurr\w+\b|\bDLT\b|\bblockchain\b|\bdistributed\s+ledger\b',
        re.IGNORECASE
    ),
    'robo_advisory': re.compile(
        r'\brobo[\s-]?advis\w+\b|\bautomated\s+(?:advi|invest|portfolio)\b'
        r'|\balgorithmic\s+trading\b|\bhigh[\s-]?frequency\s+trading\b',
        re.IGNORECASE
    ),
    'ethics_trust': re.compile(
        r'\bethic(?:s|al)\b.{0,80}\b(?:AI|algorithm|technology|artificial\s+intelligence)\b'
        r'|\b(?:AI|algorithm|artificial\s+intelligence)\b.{0,80}\bethic(?:s|al)\b'
        r'|\btrust\b.{0,60}\b(?:AI|algorithm|artificial\s+intelligence)\b'
        r'|\b(?:AI|algorithm)\b.{0,60}\btrust\w*\b'
        r'|\bresponsible\s+(?:AI|innovation|technology)\b'
        r'|\baccountabilit\w+\b.{0,60}\b(?:AI|algorithm)\b'
        r'|\b(?:AI|algorithm)\b.{0,60}\baccountabilit\w+\b',
        re.IGNORECASE
    ),
    'operational_resilience': re.compile(
        r'\boperational\s+resilien\w+\b|\bmodel\s+risk\b|\bthird[\s-]?party\s+risk\b'
        r'|\boutsourc\w+\b.*\b(?:AI|cloud|technology)\b|\bvendor\s+risk\b|\bDORA\b',
        re.IGNORECASE
    ),
}


def improve_institution_mapping(row):
    """Better institution and jurisdiction mapping using full description."""
    desc = str(row.get('description', ''))
    title = str(row.get('title', ''))
    author = str(row.get('author', ''))
    combined = f"{desc} {title} {author}"

    for pattern, inst_name, jurisdiction in INSTITUTION_PATTERNS:
        if re.search(pattern, combined, re.IGNORECASE):
            return pd.Series({'institution_clean': inst_name, 'jurisdiction_clean': jurisdiction})

    return pd.Series({'institution_clean': row.get('institution', 'Unknown'),
                       'jurisdiction_clean': row.get('jurisdiction', 'Other')})


def clean_text(text):
    """Clean speech text for NLP analysis."""
    if not isinstance(text, str):
        return ""
    import html
    text = html.unescape(text)
    text = re.sub(r'&amp;', '&', text)
    text = re.sub(r'&lt;', '<', text)
    text = re.sub(r'&gt;', '>', text)
    text = re.sub(r'&nbsp;', ' ', text)
    text = re.sub(r'[oO]\d\s+[eE]\d', '', text)
    text = re.sub(r'\b[oOeE]\d\b', '', text)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'www\.\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def compute_ai_intensity(text, word_count):
    """Compute AI keyword density (mentions per 1000 words).

    Uses the same keyword set as the collection script (01_collect_speeches.py)
    to ensure consistency between speech selection and intensity measurement.
    """
    if word_count == 0:
        return 0
    ai_pattern = re.compile(
        r'\bartificial\s+intelligence\b|\bmachine\s+learning\b|\bdeep\s+learning\b'
        r'|\b(?<![a-z])AI(?![a-z])\b|\balgorithm(?:ic|s)?\b|\bneural\s+network\b'
        r'|\bgenerative\s+AI\b|\bGenAI\b|\bLLM\b|\bGPT\b|\bChatGPT\b'
        r'|\blarge\s+language\s+model\b|\bnatural\s+language\s+processing\b'
        r'|\bautomated\s+decision\b|\bpredictive\s+(?:model|analy)\w*\b'
        r'|\brobo[\s-]?advis\w*\b|\bRegTech\b|\bSupTech\b'
        r'|\bexplainab\w+\b|\bXAI\b|\bmodel\s+risk\b'
        r'|\bchatbot\b|\bcomputer\s+vision\b|\breinforcement\s+learning\b'
        r'|\bfoundation\s+model\b|\btransformer\b',
        re.IGNORECASE
    )
    mentions = len(ai_pattern.findall(str(text)))
    return (mentions / word_count) * 1000


def classify_themes(text):
    """Identify which AI themes are discussed in the speech."""
    if not isinstance(text, str):
        return {}
    return {theme: bool(pattern.search(text)) for theme, pattern in AI_THEME_PATTERNS.items()}


def main():
    print("Loading data...")
    df = pd.read_csv(INPUT_PATH)
    print(f"Loaded {len(df)} speeches")

    print("Improving institution/jurisdiction mapping...")
    mapping = df.apply(improve_institution_mapping, axis=1)
    df['institution'] = mapping['institution_clean']
    df['jurisdiction'] = mapping['jurisdiction_clean']

    df['region'] = df['jurisdiction'].map(REGION_MAP).fillna('Other')

    print("Cleaning text...")
    df['text_clean'] = df['text'].apply(clean_text)
    df['ai_paragraphs_clean'] = df['ai_paragraphs'].apply(clean_text)
    df['word_count'] = df['text_clean'].apply(lambda x: len(x.split()) if x else 0)

    print("Computing AI intensity...")
    df['ai_intensity'] = df.apply(
        lambda row: compute_ai_intensity(row['text_clean'], row['word_count']), axis=1
    )

    high_intensity = df[df['ai_intensity'] > df['ai_intensity'].quantile(0.75)]
    print(f"High AI-intensity speeches (top 25%): {len(high_intensity)}")

    print("Classifying themes...")
    themes_df = df['text_clean'].apply(classify_themes).apply(pd.Series)
    df = pd.concat([df, themes_df], axis=1)
    df['theme_count'] = themes_df.sum(axis=1)

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df['year'] = df['date'].dt.year.astype('Int64')
    df['quarter_label'] = df['date'].dt.to_period('Q').astype(str)

    chatgpt_release = pd.Timestamp('2022-11-30')
    eu_ai_act = pd.Timestamp('2024-08-01')
    df['era'] = pd.cut(
        df['date'],
        bins=[pd.Timestamp('2016-01-01'), chatgpt_release, eu_ai_act, pd.Timestamp('2027-01-01')],
        labels=['Pre-ChatGPT (2017-2022)', 'Post-ChatGPT (2022-2024)', 'Post-EU AI Act (2024+)']
    )

    df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
    print(f"\nSaved preprocessed data to {OUTPUT_PATH}")

    print("\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)
    print(f"\nTotal speeches: {len(df)}")
    print(f"\nJurisdiction distribution:")
    print(df['jurisdiction'].value_counts().head(15).to_string())
    print(f"\nRegion distribution:")
    print(df['region'].value_counts().to_string())
    print(f"\nEra distribution:")
    print(df['era'].value_counts().to_string())
    print(f"\nTheme prevalence (% of speeches):")
    for theme in AI_THEME_PATTERNS:
        pct = df[theme].mean() * 100
        print(f"  {theme}: {pct:.1f}%")
    print(f"\nMean AI intensity: {df['ai_intensity'].mean():.2f} mentions/1000 words")
    print(f"Median AI intensity: {df['ai_intensity'].median():.2f} mentions/1000 words")


if __name__ == "__main__":
    main()
