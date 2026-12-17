# Avellaneda-Stoikov Market-Making Simulator (with Adverse Selection)

A stochastic market-making simulator implementing the **Avellaneda & Stoikov (2008)** optimal quoting framework, benchmarked against a naive symmetric market maker across **1,000 Monte Carlo sessions** under toxic order flow.

## Core Mechanics
* **Inventory-Aware Reservation Price:** Dynamically skews bid/ask quotes based on live inventory $q$, risk aversion $\gamma$, volatility $\sigma$, and remaining session time $(T - t)$:
  $$r(s, q, t) = s - q \gamma \sigma^2 (T - t)$$
* **Optimal Spread:** Balances spread capture against fill probability using Poisson arrival intensity $\lambda(\delta) = A e^{-k\delta}$:
  $$\delta^a + \delta^b = \gamma \sigma^2 (T - t) + \frac{2}{\gamma} \ln\left(1 + \frac{\gamma}{k}\right)$$
* **Adverse Selection (Toxic Flow):** Models informed traders (20% of fills) who immediately move the mid-price against the market maker after lifting a quote.

## Results (1,000 Monte Carlo Sessions)
By actively skewing quotes to mean-revert inventory toward zero, the Avellaneda-Stoikov strategy dramatically compresses both **P&L variance** and **terminal inventory risk**, eliminating the fat left-tail losses suffered by naive symmetric quoting.

### Single Session Path (Quotes, Inventory & P&L)
![Single Session Comparison](single_session.png)

### 1,000-Session Monte Carlo Distributions
![Monte Carlo Distributions](monte_carlo.png)

## Quick Start
```bash
git clone [https://github.com/Atharv19913/avellaneda-stoikov-mm.git](https://github.com/Atharv19913/avellaneda-stoikov-mm.git)
cd avellaneda-stoikov-mm
pip install -r requirements.txt
python main.py
