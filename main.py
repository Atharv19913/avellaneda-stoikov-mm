import numpy as np
import matplotlib.pyplot as plt

# --- 1. SIMULATION PARAMETERS ---
S0 = 100.0
T = 1.0
dt = 0.005
steps = int(T / dt)
sigma = 2.0
gamma = 0.1
k = 1.5
A = 140.0

# Adverse Selection (Toxic Flow) parameters
TOXIC_PROB = 0.20      # 20% of fills are informed traders
TOXIC_IMPACT = 0.25    # Price move against you after a toxic fill ($)

N_SIMS = 1000          # Monte Carlo sessions


def simulate_session(seed=None, toxic_prob=TOXIC_PROB, toxic_impact=TOXIC_IMPACT):
    rng = np.random.default_rng(seed)
    dW = rng.normal(0, np.sqrt(dt), steps)
    u_bid = rng.random(steps)
    u_ask = rng.random(steps)
    u_toxic_b = rng.random(steps)
    u_toxic_a = rng.random(steps)

    results = {}
    for mode in ("as", "symmetric"):
        s = S0
        cash = 0.0
        inv = 0

        mid_hist = np.zeros(steps + 1)
        mid_hist[0] = S0
        bids = np.zeros(steps)
        asks = np.zeros(steps)
        inv_hist = np.zeros(steps + 1)
        pnl_hist = np.zeros(steps + 1)

        for i in range(steps):
            time_left = T - i * dt
            opt_spread = gamma * (sigma ** 2) * time_left + (2.0 / gamma) * np.log(1.0 + gamma / k)
            half_spread = opt_spread / 2.0

            if mode == "as":
                r = s - inv * gamma * (sigma ** 2) * time_left
                bid, ask = r - half_spread, r + half_spread
            else:
                bid, ask = s - half_spread, s + half_spread

            bids[i], asks[i] = bid, ask

            delta_b = max(s - bid, 0.0)
            delta_a = max(ask - s, 0.0)
            prob_bid = 1.0 - np.exp(-A * np.exp(-k * delta_b) * dt)
            prob_ask = 1.0 - np.exp(-A * np.exp(-k * delta_a) * dt)

            adverse_move = 0.0
            if u_bid[i] < prob_bid:
                inv += 1
                cash -= bid
                if u_toxic_b[i] < toxic_prob:
                    adverse_move -= toxic_impact  # Informed seller pushes price down
            if u_ask[i] < prob_ask:
                inv -= 1
                cash += ask
                if u_toxic_a[i] < toxic_prob:
                    adverse_move += toxic_impact  # Informed buyer pushes price up

            s = s + sigma * dW[i] + adverse_move
            mid_hist[i + 1] = s
            inv_hist[i + 1] = inv
            pnl_hist[i + 1] = cash + inv * s

        results[mode] = {
            "mid": mid_hist,
            "bids": bids,
            "asks": asks,
            "inv": inv_hist,
            "pnl": pnl_hist,
        }
    return results


# --- 2. SINGLE SESSION PLOT (WITH TOXIC FLOW) ---
single = simulate_session(seed=42)
time_grid = np.linspace(0, T, steps + 1)

fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
axes[0].plot(time_grid, single["as"]["mid"], label="Mid-Price", color="black", linewidth=1.4)
axes[0].plot(time_grid[:-1], single["as"]["bids"], label="A-S Bid Quote", color="green", alpha=0.65, linewidth=1)
axes[0].plot(time_grid[:-1], single["as"]["asks"], label="A-S Ask Quote", color="red", alpha=0.65, linewidth=1)
axes[0].set_title(f"Avellaneda-Stoikov vs. Naive Symmetric (Adverse Selection: {int(TOXIC_PROB*100)}% Toxic Flow)")
axes[0].set_ylabel("Price ($)")
axes[0].legend(loc="upper left")
axes[0].grid(True, alpha=0.3)

axes[1].step(time_grid, single["as"]["inv"], label="A-S Inventory (Skewed)", color="blue", linewidth=1.6)
axes[1].step(time_grid, single["symmetric"]["inv"], label="Symmetric Inventory (Unhedged)", color="orange", linestyle="--", alpha=0.8)
axes[1].axhline(0, color="black", linewidth=0.8, linestyle=":")
axes[1].set_ylabel("Inventory (Shares)")
axes[1].legend(loc="upper left")
axes[1].grid(True, alpha=0.3)

axes[2].plot(time_grid, single["as"]["pnl"], label=f"A-S P&L (Final: ${single['as']['pnl'][-1]:.2f})", color="blue", linewidth=1.8)
axes[2].plot(time_grid, single["symmetric"]["pnl"], label=f"Symmetric P&L (Final: ${single['symmetric']['pnl'][-1]:.2f})", color="orange", linestyle="--", alpha=0.8)
axes[2].axhline(0, color="black", linewidth=0.8, linestyle=":")
axes[2].set_xlabel("Session Time (t / T)")
axes[2].set_ylabel("Cumulative P&L ($)")
axes[2].legend(loc="upper left")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("single_session.png", dpi=150)
plt.close()

# --- 3. 1,000-RUN MONTE CARLO SIMULATION ---
print(f"Running {N_SIMS} Monte Carlo sessions with {int(TOXIC_PROB*100)}% toxic flow...")
mc = {m: {"pnl": np.zeros(N_SIMS), "term_inv": np.zeros(N_SIMS), "max_inv": np.zeros(N_SIMS)} for m in ("as", "symmetric")}

for s_idx in range(N_SIMS):
    res = simulate_session(seed=s_idx)
    for m in ("as", "symmetric"):
        mc[m]["pnl"][s_idx] = res[m]["pnl"][-1]
        mc[m]["term_inv"][s_idx] = res[m]["inv"][-1]
        mc[m]["max_inv"][s_idx] = np.max(np.abs(res[m]["inv"]))

# --- 4. PRINT INSTITUTIONAL METRICS TABLE ---
print("\n=== 1,000-SESSION MONTE CARLO BENCHMARK ===")
print(f"{'Metric':<28} | {'Avellaneda-Stoikov':>18} | {'Naive Symmetric':>16}")
print("-" * 70)

for label, fn in [
    ("Mean Final P&L ($)", lambda d: f"${d['pnl'].mean():.2f}"),
    ("P&L Std Dev ($)", lambda d: f"${d['pnl'].std():.2f}"),
    ("Session Sharpe (Mean/Std)", lambda d: f"{d['pnl'].mean() / (d['pnl'].std() + 1e-9):.2f}"),
    ("5th Percentile P&L ($)", lambda d: f"${np.percentile(d['pnl'], 5):.2f}"),
    ("Terminal Inv Std Dev", lambda d: f"{d['term_inv'].std():.2f} sh"),
    ("99th Pct Max |Inventory|", lambda d: f"{np.percentile(d['max_inv'], 99):.1f} sh"),
]:
    print(f"{label:<28} | {fn(mc['as']):>18} | {fn(mc['symmetric']):>16}")

# --- 5. PLOT MONTE CARLO DISTRIBUTIONS ---
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].hist(mc["symmetric"]["pnl"], bins=40, alpha=0.55, color="orange", label="Naive Symmetric", density=True)
axes[0].hist(mc["as"]["pnl"], bins=40, alpha=0.65, color="blue", label="Avellaneda-Stoikov", density=True)
axes[0].set_title(f"Final P&L Distribution ({N_SIMS} Sessions)")
axes[0].set_xlabel("Final Session P&L ($)")
axes[0].set_ylabel("Density")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].hist(mc["symmetric"]["term_inv"], bins=30, alpha=0.55, color="orange", label="Naive Symmetric", density=True)
axes[1].hist(mc["as"]["term_inv"], bins=30, alpha=0.65, color="blue", label="Avellaneda-Stoikov", density=True)
axes[1].set_title(f"Terminal Inventory Distribution ({N_SIMS} Sessions)")
axes[1].set_xlabel("Terminal Inventory (Shares)")
axes[1].set_ylabel("Density")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("monte_carlo.png", dpi=150)
plt.show()