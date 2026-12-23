# Math notes

These notes derive every model and constraint used in the code. Prerequisites: convexity, basic probability, linear programming duality at the level of an MP* class.

**Notation.** $D$ is the delivery day, $h$ an hour, $y_{D,h}$ the realised price (EUR/MWh), $\mathcal F_D$ the information public at 11:00 Europe/Paris on day $D-1$. Every quantity used to forecast day $D$ is $\mathcal F_D$-measurable. $x^+=\max(x,0)$.

---

## 1. The asinh transform

Prices have heavy tails and can be negative, so a logarithm is impossible. For each day take a causal location and scale over the previous 28 days:

$$m_D=\operatorname{median}\{y_{D',h}: D-28\le D'\le D-1\},\qquad s_D=\max\bigl(1.4826\cdot\operatorname{median}|y_{D',h}-m_D|,\ 5\bigr).$$

The factor 1.4826 is $1/\Phi^{-1}(3/4)$, which makes the median absolute deviation equal to the standard deviation for a Gaussian. The transform is

$$z=\varphi_D(y)=\operatorname{asinh}\!\Bigl(\frac{y-m_D}{s_D}\Bigr)=\ln\!\bigl(u+\sqrt{u^2+1}\bigr),\quad u=\frac{y-m_D}{s_D}.$$

**Behaviour.** $\operatorname{asinh}u=u-\tfrac{u^3}{6}+O(u^5)$ near 0 (linear), and $\operatorname{asinh}u\sim\operatorname{sign}(u)\ln(2|u|)$ at infinity (logarithmic). Extreme prices are compressed on both sides, and $\varphi_D$ is an odd, strictly increasing bijection of $\mathbb R$ up to the shift.

**Why it stabilises variance.** If $\operatorname{Var}(y\mid\mu)\approx a^2+b^2(\mu-m)^2$, the delta method gives $\operatorname{Var}g(y)\approx g'(\mu)^2\operatorname{Var}(y)$. Asking for a constant requires $g'(\mu)\propto (a^2+b^2(\mu-m)^2)^{-1/2}$, whose primitive is $\tfrac1b\operatorname{asinh}(b(\mu-m)/a)$.

**Quantiles go through; means do not.** For $\varphi$ increasing, $P(y\le t)=P(\varphi(y)\le\varphi(t))$, so $Q_\tau(y)=\varphi^{-1}(Q_\tau(z))$. In contrast $\varphi^{-1}(E[z])\neq E[y]$ in general. This is why every model is scored on its median.

## 2. LEAR: Lasso-estimated autoregression

For each local hour $h$, a separate linear model on standardised regressors $x\in\mathbb R^p$ (24 prices of D-1, lags D-2, D-3, D-7, neighbour spreads, lagged fundamentals, calendar):

$$\hat\beta^{(h)}\in\arg\min_{\beta_0,\beta}\ \frac1{2n}\sum_{i=1}^n\bigl(z_i-\beta_0-x_i^\top\beta\bigr)^2+\lambda\|\beta\|_1 .$$

The objective is convex and coercive in $\beta$, so a minimiser exists.

**Optimality and sparsity.** With $r=z-\beta_0-X\beta$, the subdifferential condition $0\in\partial$ reads, for each $j$,

$$\tfrac1n x_j^\top r=\lambda\operatorname{sign}(\beta_j)\ \text{ if }\beta_j\ne0,\qquad \bigl|\tfrac1n x_j^\top r\bigr|\le\lambda\ \text{ if }\beta_j=0 .$$

A regressor whose correlation with the residual stays below $\lambda$ gets a coefficient of exactly zero. For orthonormal columns ($X^\top X/n=I$) the solution is soft thresholding, $\hat\beta_j=\operatorname{sign}(b_j)(|b_j|-\lambda)^+$ with $b_j=x_j^\top z/n$.

**Choice of $\lambda$.** The solution path is piecewise linear in $\lambda$ (LARS algorithm). Along it we minimise

$$\mathrm{AIC}(\lambda)=\frac{\|z-\hat z_\lambda\|^2}{\hat\sigma^2}+2\,\mathrm{df}(\lambda),\qquad \mathrm{df}(\lambda)=\#\{j:\hat\beta_j\ne0\},$$

on the training window only (the number of non-zero coefficients is an unbiased estimate of the Lasso's degrees of freedom).

**From point to quantiles.** Let $\hat y=\varphi_D^{-1}(\hat z)$ and let $e_{D',h}=y_{D',h}-\hat y_{D',h}$ be *out-of-sample* errors. Then $\hat q_\tau(D,h)=\hat y_{D,h}+\widehat Q_\tau\{e_{D',h}:D-90\le D'\le D-1\}$. The naive benchmark uses the same construction with $\hat y_{D,h}=y_{D-1,h}$ (Tuesday to Friday) or $y_{D-7,h}$ (Saturday to Monday).

## 3. Pinball loss and quantile regression

$$\rho_\tau(e)=\max\bigl(\tau e,(\tau-1)e\bigr),\qquad e=y-q .$$

**Proposition.** If $Y$ is integrable with CDF $F$, the minimisers of $L(q)=E[\rho_\tau(Y-q)]$ are the $\tau$-quantiles of $Y$.

*Proof.* $L$ is convex as an average of convex functions. Write $L(q)=\tau E[(Y-q)^+]+(1-\tau)E[(q-Y)^+]$. Since $E[(q-Y)^+]=\int_{-\infty}^qF(t)\,dt$ and $E[(Y-q)^+]=\int_q^{\infty}(1-F(t))\,dt$ (Fubini), the right derivative is

$$L'_+(q)=-\tau(1-F(q))+(1-\tau)F(q)=F(q)-\tau,$$

and the left derivative is $F(q^-)-\tau$. So $q$ is a minimiser iff $F(q^-)\le\tau\le F(q)$, the definition of a $\tau$-quantile. $\square$

LightGBM fits one additive tree model per $\tau\in\{0.1,0.25,0.5,0.75,0.9\}$ by gradient boosting on $\rho_\tau$, whose subgradient in $q$ is $\mathbf 1\{y<q\}-\tau$. It is trained on $z=\varphi_D(y)$, which is legitimate by the quantile equivariance of section 1.

**Non-crossing.** Separate fits may give $\hat q_{0.25}>\hat q_{0.5}$. Sorting the five values repairs this and never increases the total pinball loss. *Proof for a swap:* let $\tau<\tau'$ and $a>b$ with $\hat q_\tau=a,\hat q_{\tau'}=b$. Using $\rho_\tau(y-q)=\tau(y-q)+(q-y)^+$,

$$\bigl[\rho_\tau(y-a)+\rho_{\tau'}(y-b)\bigr]-\bigl[\rho_\tau(y-b)+\rho_{\tau'}(y-a)\bigr]=(\tau'-\tau)(a-b)>0 .$$

Any sort is a sequence of such swaps. $\square$

**CRPS.** For a forecast CDF $G$, $\mathrm{CRPS}(G,y)=\int(G(t)-\mathbf 1\{y\le t\})^2dt=2\int_0^1\rho_\tau\bigl(y-G^{-1}(\tau)\bigr)d\tau$. The report's `crps_approx` replaces the integral by the average over the five levels. It is a coarse approximation that ignores the extreme tails, useful for ranking only.

**Winkler score** of $[l,u]$ at level $1-\alpha=0.8$: $W=(u-l)+\frac2\alpha(l-y)^++\frac2\alpha(y-u)^+$. Direct computation gives $W=\frac2\alpha\bigl[\rho_{\alpha/2}(y-l)+\rho_{1-\alpha/2}(y-u)\bigr]$, so it is minimised in expectation by the true quantiles, exactly like the pinball loss.

## 4. Adaptive conformal quantile regression

**Split-conformal guarantee.** Let the score $E=\hat q_\tau-y$ measure how far the price falls below a lower quantile ($E>0$ is a miss). If $E_1,\dots,E_n,E_{n+1}$ are exchangeable and $c$ is the $\lceil(1-a)(n+1)\rceil$-th smallest of the first $n$, then

$$P(y_{n+1}<\hat q_\tau-c)=P(E_{n+1}>c)\le a .$$

*Proof.* Without ties, the rank of $E_{n+1}$ among the $n+1$ scores is uniform on $\{1,\dots,n+1\}$. The event $E_{n+1}\le c$ holds as soon as this rank is at most $\lceil(1-a)(n+1)\rceil$, which has probability at least $1-a$. $\square$

This holds whatever the quality of $\hat q_\tau$. In the code the level is $(1-a)(1+1/n)$ over the last $n=W$ days at the same hour, and scores are divided by the causal scale $s_D$, so a calm period and a volatile one are comparable:

$$E^{\text{lo}}=\frac{\hat q_\tau-y}{s_D}\ (\tau<\tfrac12),\quad E^{\text{hi}}=\frac{y-\hat q_\tau}{s_D}\ (\tau>\tfrac12),\qquad \tilde q_\tau=\hat q_\tau\mp s_D\,\widehat Q_{1-a}(E).$$

The two tails are calibrated separately because price errors are skewed. Corrections can be negative, which *shrinks* intervals that are too wide. If two calibrated quantiles cross they are sorted, as in section 3.

**Adaptive level.** Prices are not exchangeable: volatility regimes shift. Following Gibbs and Candès, the level reacts to realised misses. With target $a^*$ (0.10 for q10 and q90, 0.25 for q25 and q75) and $\mathrm{err}_D$ the share of the hours of day $D$ missed,

$$a_{D+1}=a_D+\gamma\,(a^*-\mathrm{err}_D).$$

**Long-run coverage without any assumption on the data.** Summing over $D=1..T$ telescopes:

$$\frac1T\sum_{D=1}^T\mathrm{err}_D-a^*=\frac{a_1-a_{T+1}}{\gamma T}.$$

If $a_D$ stays in a bounded interval, the average miss rate converges to $a^*$ at rate $1/T$, even for an adversarial sequence. Two caveats: the code clips $a_D$ to $[0.005,0.5]$ for safety, and the identity is exact only while the clip is inactive; and this is *marginal* coverage over time, not coverage conditional on an hour or a regime.

Causality: $a_D$ and the scores used on day $D$ involve days up to $D-1$, whose prices cleared on $D-2$.

## 5. Correlated price scenarios

The dispatch needs joint 24-hour paths, not 24 separate distributions. By Sklar's theorem a joint law splits into marginals and a copula.

1. **Marginals.** $\hat Q_h$ interpolates linearly between the five calibrated quantiles. Beyond them it uses exponential tails, with $w_h=\tilde q_{0.9}-\tilde q_{0.1}$:
$$\hat Q_h(u)=\tilde q_{0.1}+\beta_-w_h\ln\frac{u}{0.1}\ (u<0.1),\qquad \hat Q_h(u)=\tilde q_{0.9}-\beta_+w_h\ln\frac{1-u}{0.1}\ (u>0.9).$$
For an exponential excess the mean overshoot equals its scale, so $\beta_\pm$ is estimated by the average of past overshoots divided by $w_h$ (last 180 days).
2. **Dependence.** Each hour's past errors $e_{D',h}$ are replaced by normal scores $\Phi^{-1}(\mathrm{rank}/(n+1))$. Their correlation matrix $C$ depends on ranks only, so outliers cannot dominate it. It is shrunk to $R=0.95\,C+0.05\,I$, which is positive definite since $C\succeq0$.
3. **Sampling.** With $R=LL^\top$ and $\varepsilon\sim\mathcal N(0,I)$, $Z=L\varepsilon\sim\mathcal N(0,R)$, $U_h=\Phi(Z_h)$ is uniform and $\hat Q_h(U_h)$ has the required marginal. The 50 draws come in antithetic pairs $(\varepsilon,-\varepsilon)$, which centres them.

## 6. The battery as a linear program

Hours $t=0,\dots,n-1$ with $n\in\{23,24,25\}$. Variables: $c_t,d_t\ge0$, energy bought and sold at the grid connection during hour $t$ (MWh), and $s_t$ the stored energy.

| Constraint | Meaning |
|---|---|
| $s_{t+1}=s_t+\eta c_t-d_t/\eta$ | energy balance; losses split evenly, $\eta=\sqrt\rho$, $\rho=0.88$ |
| $0.1E\le s_t\le0.9E$ | state-of-charge bounds, $E=20$ MWh |
| $c_t+d_t\le P\cdot1\text{h}$ | power limit, $P=10$ MW |
| $s_n=s_0=0.5E$ | no value from emptying the battery at the end of the day |

$$\max\ \sum_t p_t(d_t-c_t)-\kappa\sum_t(c_t+d_t),\qquad\kappa=5\ \text{EUR/MWh}.$$

All constraints are affine and the feasible set is a non-empty compact polytope ($c=d=0$ is feasible), so an optimal vertex exists.

**Energy conservation.** Summing the balance over the day with $s_n=s_0$ gives $\sum d_t=\rho\sum c_t$.

**When is a trade worth it?** Buying at $p_b$ to store one MWh costs $(p_b+\kappa)/\eta$, and selling it at $p_s$ earns $\eta(p_s-\kappa)$. The trade pays iff
$$\rho\,p_s>p_b+\kappa(1+\rho).$$
With $p_b=0$ the evening price must exceed 10.7 EUR/MWh.

**Simultaneous charge and discharge.** Nothing in the LP forbids $c_t,d_t>0$ together. Take $d=\rho c$, which leaves $s$ unchanged. The profit is $-c\,[p(1-\rho)+\kappa(1+\rho)]$, positive iff
$$p<-\kappa\,\frac{1+\rho}{1-\rho}\approx-78\ \text{EUR/MWh}.$$
Above this price the relaxation is tight. Below it, the code detects the overlap and re-solves with a binary $u_t$: $c_t\le Pu_t,\ d_t\le P(1-u_t)$ (a small MILP).

**Settlement.** The schedule $(c,d)$ is fixed before gate closure and submitted as price-independent orders. Realised PnL is $\sum_t y_t(d_t-c_t)-\kappa\sum_t(c_t+d_t)$ on actual prices. A flat hourly volume settled on four quarter-hour prices earns exactly the volume times their arithmetic mean, so hourly settlement remains exact after 1 October 2025. The battery is a price taker.

## 7. CVaR and the stochastic program

Let $\pi_\omega(x)$ be the PnL of schedule $x=(c,d)$ in scenario $\omega$ and $L=-\pi$ the loss. For $\alpha=0.95$, $\mathrm{VaR}_\alpha$ is the $\alpha$-quantile of $L$, and $\mathrm{CVaR}_\alpha$ is the mean of the worst $1-\alpha$ share of losses.

**Theorem (Rockafellar and Uryasev).** With $F_\alpha(\zeta)=\zeta+\frac1{1-\alpha}E[(L-\zeta)^+]$,
$$\mathrm{CVaR}_\alpha(L)=\min_{\zeta\in\mathbb R}F_\alpha(\zeta),\qquad\text{attained at }\zeta=\mathrm{VaR}_\alpha(L).$$

*Proof (continuous case).* $F_\alpha$ is convex, with derivative $1-\frac{1}{1-\alpha}P(L>\zeta)$. It vanishes when $P(L>\zeta)=1-\alpha$, i.e. at $\zeta=\mathrm{VaR}_\alpha$. There, $F_\alpha=\zeta+E[L-\zeta\mid L>\zeta]=E[L\mid L>\mathrm{VaR}_\alpha]$. $\square$

**Linearisation.** With $S$ equiprobable scenarios, replace each $(L_\omega-\zeta)^+$ by a variable $\xi_\omega$:

$$\max_{x,\zeta,\xi}\ \frac1S\sum_\omega\pi_\omega(x)-\lambda\Bigl[\zeta+\frac{1}{(1-\alpha)S}\sum_\omega\xi_\omega\Bigr]\quad\text{s.t.}\quad\xi_\omega\ge-\pi_\omega(x)-\zeta,\ \ \xi_\omega\ge0,\ \ x\in\text{battery polytope}.$$

Since $\xi_\omega$ is penalised, at the optimum $\xi_\omega=(L_\omega-\zeta)^+$, so the program is equivalent to the original one. It stays linear, with $S+1$ extra variables and $S$ extra constraints.

**What the scenarios can and cannot bring.** The schedule is chosen before prices are known and PnL is *linear* in prices, so
$$E[\pi(x)]=\sum_tE[p_t](d_t-c_t)-\kappa\sum_t(c_t+d_t).$$
With $\lambda=0$ the stochastic program is exactly the deterministic LP on the *mean* price. The scenarios only matter through (a) the gap between mean and median when the distribution is skewed, and (b) the CVaR term. A large expected gain from "going stochastic" would therefore be suspicious in this one-shot day-ahead setting. The benefit to look for is a better tail.

With $S=50$ and $\alpha=0.95$, CVaR averages the worst 2.5 scenarios, so it is a noisy estimate. That is another reason to keep $\lambda$ small.

## 8. CO2 accounting

With $g_t$ the grid's average intensity (`taux_co2`, g/kWh, i.e. kg/MWh), avoided emissions in tonnes are $\frac1{1000}\sum_tg_t(d_t-c_t)$. Losses count against the battery because $\sum d<\sum c$. This uses *average* intensity: the plant actually displaced at the margin is often gas or an import, so the figure is an accounting indicator, not a causal estimate of abatement.

## References

- Lago, Marcjasz, De Schutter, Weron (2021), *Forecasting day-ahead electricity prices*, Applied Energy.
- Uniejewski, Weron, Ziel (2018), *Variance stabilizing transformations for electricity spot price forecasting*, IEEE Transactions on Power Systems.
- Koenker, Bassett (1978), *Regression quantiles*, Econometrica.
- Chernozhukov, Fernández-Val, Galichon (2010), *Quantile and probability curves without crossing*, Econometrica.
- Romano, Patterson, Candès (2019), *Conformalized quantile regression*, NeurIPS.
- Gibbs, Candès (2021), *Adaptive conformal inference under distribution shift*, NeurIPS.
- Rockafellar, Uryasev (2000), *Optimization of conditional value-at-risk*, Journal of Risk.
