# The Momentum of Agency

> Tracking the *velocity* of women's socio-economic empowerment across Indian states

An interactive machine learning web app that clusters Indian states not by **where they are** on empowerment indicators, but by **how fast they are moving** — using change scores between NFHS-4 (2015–16) and NFHS-5 (2019–21).

---

## What it does

- Computes delta scores (NFHS-5 − NFHS-4) for 5 women's empowerment indicators across 28 states
- Runs K-means clustering on these change scores to group states by trajectory
- Tests whether empowerment momentum correlates with improvement in child stunting
- Allows state-level deep dives with indicator breakdowns

---

## Three views

| Tab | What it shows |
|-----|---------------|
| 📊 Momentum Clusters | All 28 states ranked by empowerment velocity, coloured by cluster tier |
| 🔍 State Explorer | Select any state — see its tier, momentum score, and indicator breakdown |
| 🔗 The Health Bridge | Scatter plot testing whether empowerment momentum predicts stunting reduction |

---

## Indicators used

| Indicator | Source |
|-----------|--------|
| Bank Account (own use) | NFHS indicator 122 |
| Mobile Phone Ownership | NFHS indicator 123 |
| Household Decision-Making | NFHS indicator 119 |
| 10+ Years of Schooling | NFHS indicator 16 |
| Paid Employment (cash) | NFHS indicator 120 |

Health outcome: Child stunting prevalence (indicator 81)

---

## Data source

National Family Health Survey (NFHS), Government of India
- NFHS-4 (2015–16): https://rchiips.org/nfhs/nfhs4.shtml
- NFHS-5 (2019–21): https://rchiips.org/nfhs/nfhs5.shtml

---

## Setup

```bash
git clone https://github.com/anshaashaikh/nfhs-womens-empowerment.git
   cd nfhs-womens-empowerment
pip install -r requirements.txt
streamlit run app.py
```

---

## Tech stack

Python · Streamlit · scikit-learn · Plotly · pandas
