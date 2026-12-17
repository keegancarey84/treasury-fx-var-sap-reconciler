# Corporate Treasury Liquidity, Historical FX VaR & SAP S/4HANA Revaluation Engine

Python treasury automation tool pulling live daily Federal Reserve H.10 Foreign Exchange spot histories (`DEXUSEU`, `DEXUSUK`, `DEXJPUS`, `DEXCAUS`) from St. Louis Fed FRED. Marks multi-entity cash balances to USD, computes 252-day Historical Simulation FX Value-at-Risk (95% & 99% 1-Day VaR and Expected Shortfall), and produces balanced SAP S/4HANA FI (`FAGL_FC_VAL`-aligned) unrealized FX revaluation journal batches.

## Quick Start
```bash
pip install -r requirements.txt
python treasury_fx_engine.py
