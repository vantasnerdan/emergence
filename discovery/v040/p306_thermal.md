# P306 · Can the bath identify freeze-in?

**No unique law is identifiable from these inputs.** At fixed bath and initial yield, two different hidden portal couplings give identical visible input histories for a forward simulation, yet their true final yields differ. A deterministic prediction must miss at least one endpoint by half their separation. On this sample that forces a worst-case absolute error of at least 0.24863 in $\Omega_\chi h^2$. The [receipt](p306_thermal.json) records all three seeds, validation frontiers, fitted coefficients and one sealed evaluation. No claim of microscopic collision discovery follows.

## Physical histories

The [generator](p306_thermal_generate.py) reuses [P306/0002](../../proposals/P306-v040-weak-completion-dm-relic/attempts/0002/verify_p306_v2.py), with the same P303–305 inputs, two scalar triplets, Majorana triplet, thermal free energy and Bose pair cut. Independent interventions on $L_\chi$ update the odd-winding vacuum term and the portal vertex $c\exp(-bL_\chi/2)$. $D$ varies independently. This tests conditional transport at fixed particle spectrum.

For $u=\ln(T_R/T)$, let $W_i$ be the four scaled production states of the selected solver, initialized at zero. Adiabatic dilution conserves the pre-existing yield in this dilute model. Consequently

$$
Y(u)=Y_0+\frac{\sum_{i=1}^4 W_i(u)}{2.742\times10^8\,m_\chi/\mathrm{GeV}} .
$$

Each positive coupling has a separate DOP853 solve. The exact $c=0$ solution is constant. The generator samples dense states down to 2 GeV on 32 hot and 112 cold steps, preserving both copies of the phase boundary. One held-out parent starts below $T_c$ and has only 113 nodes. Doubling the physical grid and pair quadrature on all active test histories changes the path by at most $3.55\times10^{-8}$ of final production. This refinement comparison measures solver sensitivity within the specified plasma model.

Each parent draws $L_\chi$ in 2.045–2.12, $D/D_{\rm ref}$ in 0.65–1.35 and the hard squared-mass shift multiplier in 0–2 independently. Each gets all six combinations of $c$ and $Y_0$. Standard ranges are $T_R=180$–255 GeV, $c\in\{0,.035,.07\}$ and $Y_0\in\{0,3\times10^{-11}\}$. The split holds entire parents together.

| Block | Parents | Intervention |
|---|---:|---|
| Train / validation | 20 / 8 | Independent standard draws |
| Unseen | 5 | Fresh standard draws |
| Challenge | 5 | $T_R=265$–300 GeV, $c\in\{0,.045,.095\}$, $Y_0\in\{0,7\times10^{-11}\}$ |
| Shift | 6 | Thermal responses 0.55 and 1.75 move $T_c$ from 167.98 to 211.73 and 137.05 GeV |

## Integral search and replay

Each random parent ID names an NPZ containing six randomly ordered histories. The columns are $u,t=T/m_h,v=v(T)/v(0),s=s_{\rm bath}/T^3,r=\rho/T^4,m=M_{\rm hard,0}(T)/m_h,Y$. The [search](p306_thermal.py) reads only the two development folders. It has no access through its input arrays to $c,L_\chi,D$, entropy derivatives, collision terms, interpolants or abundance targets. The private labels and solver checks stay outside these folders.

Write $Z=Y/10^{-10}$ with a fixed unit. For each disjoint four-step window $I$ within a phase, PySINDy STLSQ fits

$$
\Delta Z_I = \sum_j a_j \int_I \phi_j\,du
$$

by trapezoid quadrature. The time dictionary uses powers of $u$ through degree six. The driven dictionary uses $(1,t,v,s,r,m)$, those six terms times $Z$, and $b_k=\exp[-2(\ln t-k/2)^2]$ for $k=-3,\ldots,2$. Thus each coefficient map in the receipt specifies $dZ/du$ as a linear combination. For example seed 17 gives the failed driven fit

$$
Z'\simeq -0.07108t+0.14481b_{-2}
+Z(-0.18726+0.73184t+0.66206v-0.44912m).
$$

Seeds 17, 53 and 89 each draw 18 training parents without replacement. A random cycle shuffles whole target vectors for the driven control, retaining their time ordering. Baselines use a constant fitted on integrated increments and a log-linear model. The latter regresses $\ln(10^{-3}+\max(0,\Delta Z_I)/|I|)$ on window-averaged log features, then uses $\exp(a\cdot\phi)-10^{-3}$ in replay. The floor applies only to this baseline.

STLSQ uses normalized columns, ridge 0.002 and eight thresholds. For each family and seed the search selects the fewest terms within 1% of the lowest validation path RMSE on the complexity frontier. It freezes the models before generating test parents. The [scorer](p306_thermal_score.py) advances each history separately by implicit trapezoid from its supplied initial condition using only bath values thereafter. The zero-width boundary step carries the state continuously. No clipping or resetting to later measured states occurs.

## Sealed results

Each cell spans the three seeds. Path RMSE weights each history equally. Absolute late errors use $\Omega_\chi h^2$ including the initial yield.

| Fit | Path RMSE in $Z$ | Median late error | Maximum late error |
|---|---:|---:|---:|
| Driven | 0.442–0.449 | 0.103–0.115 | 0.498–0.513 |
| Time only | 0.318–0.320 | 0.079–0.082 | 0.410–0.415 |
| Shuffled | 0.321–0.322 | 0.074–0.077 | 0.420–0.423 |
| Constant | 0.327–0.329 | 0.082–0.086 | 0.406–0.410 |
| Log-linear | 0.377–0.378 | 0.038–0.039 | 0.4796–0.4803 |

Each driven fit misclassifies 27 of 96 histories relative to 0.12. The nearest true margin is 0.00568, versus a refinement envelope below $2.5\times10^{-8}$. Of 80 positive endpoints, 14–18 receive nonpositive predictions. The receipt conditions log errors on both values being positive and counts these failures separately. On $c=0$ the largest spurious absolute abundance change is 0.457–0.491. Varying $Y_0$ at fixed coupling and bath changes true production by at most $2.6\times10^{-26}$ in $Y$. The driven fits invent changes up to $1.76\times10^{-10}$.

The median fraction produced above 60 GeV is 23.62% among active histories, using linear interpolation of cumulative yields. The driven median absolute error in that early yield is $1.46$–$1.69\times10^{-11}$. Removing the entropy Jacobian from transport at fixed bath reduces production by 4.05% median and 4.32% maximum. Every fitted model predicts zero sensitivity to this intervention because its supplied bath and initial state remain identical. These failures preclude a universal forward law on this feature set.

## Separate coherent component

For the unperturbed 200 GeV plasma, $\Theta=\rho-3p=1.279\times10^9$ GeV$^4$. With the selected lightest P303 mode, a sudden cold start gives $\rho_{\rm osc}=\beta^2\Theta^2/(2Dm^2)$. Assuming stability and subsequent adiabatic redshift gives $\Omega_{\rm osc}h^2=0.59751$, already above 0.12. Tracking initial conditions give zero free oscillation in this estimate. A linear trace ramp multiplies the sudden energy by $\mathrm{sinc}^2(m\tau/2)$ with $\mathrm{sinc}(x)=\sin(x)/x$ at $H\tau\ll1$, giving 0.00177 for $m\tau=20$. This illustrative preparation omits an inflaton trace. The coherent term never enters the particle histories or fits.

## Reproduction

From the repository root on Conner with PySINDy 2.1.0, NumPy 2.5.5 and SciPy 1.18.1, use a fresh scratch directory. The scripts pin BLAS threads. The scratch directory retains the full unscaled arrays, private labels and model freeze.

~~~sh
out=$(mktemp -d)
p=discovery/v040/p306_thermal
.venv/bin/python "${p}_generate.py" "$out" develop
.venv/bin/python "$p.py" "$out"
sha256sum "$out/frozen.json" > "$out/lock"
.venv/bin/python "${p}_generate.py" "$out" holdout
sha256sum -c "$out/lock" && .venv/bin/python "${p}_score.py" "$out"
diff -u "$p.json" "$out/p306_thermal.json"
~~~
