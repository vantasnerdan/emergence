# Emergence

Effective field theory research workspace verified with machine-checked **Lean 4.37.1** proofs and reproducible single-thread **Python / SymPy / SciPy** oracles (`vantasnerdan/emergence`).

## Current Status Summary

The repository currently maintains **4 self-contained active proposals**, **5 Lean 4.37.1 modules (78 checked theorem declarations, zero `sorry`)**, and a shared low-energy QCD/electroweak matching library (`scripts/matching/`).

| Component | Selected | Scope & Verified Headline Numbers | Lean 4 Module (Theorems) |
|---|---|---|---|
| [`P309`](proposals/P309-declared-color-input/proposal.yaml) | `0001` | Openly declares $SU(3)_c$ color and quarks as input ($\alpha_s(M_Z) = 0.1180 \pm 0.0009$); derives unique quark charges $(+2/3, -1/3)$ from anomaly cancellation, color-singlet $q\bar{q}$ / $qqq$ binding, asymptotic freedom ($N_f \le 16$), 2-loop $\alpha_s(m_\tau) = 0.3133$ ($N_f=4$) / $0.3082$ ($N_f=3$), and color-KK decoupling conditions. | `Emergence.DeclaredColorInput` (`6`) |
| [`P286`](proposals/P286-ads6-confinement/proposal.yaml) | `0003` | Pure-$SU(3)_c$ confinement and zero-fit charmonium $2S\text{–}1S$ splitting from `P309`. **Track A:** SHA-256-verified FP64 Wilson lattice receipts ($24^3 \times 48$ $N=96$, $16^3 \times 32$ $N=72$; $\beta \in \{5.85, 6.0, 6.2\}$) with fixed-$L$ $a^2 \to 0$ joint-jackknife intercepts $r_0\sqrt{\sigma} = 1.1885(37)$ and $e_{\mathrm{lat}} = 0.2377(87)$ ($\mathrm{corr} = -0.99997$). **Track B:** 2-loop $\overline{\text{MS}}$ + 1-loop V-scheme ($\mu \in [1, 4]\,\mathrm{GeV}$), 2-loop Beneke PS charm mass ($m_c(m_c) = 1.273\,\mathrm{GeV}$), and PDG 2024 light-meson Regge slope ($\sigma = 0.1739(98)\,\mathrm{GeV}^2$) giving $582.63\,\mathrm{MeV}$ (combined envelope $[547.10, 671.82]\,\mathrm{MeV}$ vs. PDG $605.30 \pm 0.25\,\mathrm{MeV}$). | `Emergence.PureGaugeConfinement` (`16`) |
| [`P312`](proposals/P312-dynamical-gravity-wall/proposal.yaml) | `0001` | Stabilized 5D dynamical gravity wall (`1,174` passing backreacted walls; $k/M_5 \in [0.100, 0.903]$, radion $1.65\text{–}184\,\mathrm{TeV}$, first gluon $32.0\text{–}872\,\mathrm{TeV}$) accommodating $G_N$, dark energy, and a linked bulk-fermion dark matter relic ($0.07\text{–}51\,\mathrm{MeV}$); inflationary Hubble ceiling $H_{\max} \le 53.6\,\mathrm{TeV}$ (standard vacuum tensor floor $r > 4.7 \times 10^{-20}$ excludes any wall present and stationary at horizon exit). | `Emergence.DynamicalGravityWall` (`22`) |
| [`P315`](proposals/P315-unified-wall-sphere-chirality/proposal.yaml) | `0001` | Warped one-sided 7D $M_4 \times [0, L] \times S^2$ with quantized monopole flux $n = 3$ (`246 / 1,174` walls passing 7D BVP, $K/M_7^2 \le 0.991$, exact sum rule $< 1.1\times 10^{-11}$, zero negative modes across the full constrained 2-scalar $(Y,\sigma)$ spectrum, IR-pinned $SO(3)$ isometry vectors lifted to $32.7\text{–}1{,}737\,\mathrm{TeV}$). One 7D Dirac operator unifies wall and sphere chirality with global $\mathrm{Spin}^c$ $CP_0/P$ lifts, cancels 6D and 4D anomalies ($24 I_8 = 48 M^2(W - 9Y^2)$ via Lichnerowicz-gapped $\text{anti-SM}(q_M = 0)$ + single non-chiral $B_2$ with exact hypercharge null vector), and clears unified 7D tree-level nucleon matching ($\le 0.67\,\mathrm{keV}$ average mass, $\le 0.92\,\mathrm{keV}$ $n\text{–}p$). | `Emergence.UnifiedWallSphere` (`14`) |
| [`scripts/matching/`](scripts/matching/README.md) | — | Shared 4-loop $\overline{\text{MS}}$ QCD running ($\alpha_s^{(4)}(2\,\mathrm{GeV}) = 0.3015$, $\Lambda^{(3)} = 333.9\,\mathrm{MeV}$) and first-order tree-level $G_\mu / M_Z / \alpha$ electroweak matching helpers. | `Emergence.QcdMatching` (`20`) |

## Honest Boundary Assessment

### What Is Established
- **Anomaly-free 7D chirality & exact photon decoupling (`P315`):** One 7D Dirac operator with self-adjoint finite-interval projectors and monopole flux $n = 3$ yields a chiral 4D spectrum with exact 6D/4D local and global anomaly cancellation and zero hypercharge–Green–Schwarz mixing, verified symbolically, numerically, and in Lean 4.
- **Stabilized warped-wall mechanics & inflationary bound (`P312`, `P315`):** Full backreacted 5D and 7D wall backgrounds pass positivity and coupled 2-scalar stability across the catalog and yield a concrete falsifiable Hubble / tensor-ratio ceiling ($H_{\max} \le 53.6\,\mathrm{TeV}$, $r > 4.7\times 10^{-20}$ if settled during inflation).
- **Clean handoff to standard QCD & electroweak EFT (`P309`, `P286`, `scripts/matching/`):** Pure-$SU(3)_c$ lattice confinement, zero-fit perturbative charmonium matching, 4-loop $\alpha_s$ running, and tree-level electroweak/nucleon matching reproduce standard QCD+QED+weak behavior without ungrounded strong-sector parameters.

### What Is Declared or Accommodated (Not Derived)
- **Color & quarks (`P309`):** $SU(3)_c$, $N_c = 3$, quark content, and $\alpha_s(M_Z)$ are declared openly as inputs.
- **Gravity, dark energy, and dark matter (`P312`, `P315`):** 5D/7D Einstein–Hilbert gravity and wall potentials are supplied; $G_N$, dark energy, and dark matter densities are *accommodated* via parameter scans and outer-tension tuning rather than predicted without tuning.
- **Three generations (`P315`):** Monopole flux $n = 3$ on $S^2$ is supplied as an input; the current 6D/7D anomaly structure does not uniquely force $n = 3$ over $n = 1$ once the $q_M = 0$ spectator is present.

### Open Scientific Problems
- **Origin of the Standard Model gauge group and three chiral generations:** No mechanism in the current core derives $SU(3)_c \times SU(2)_L \times U(1)_Y$ or selects three families over one or two.
- **Flavor hierarchy, CKM mixing, and $\Delta F = 2$ bounds:** On the round $S^2$ background of `P315`, non-universal $\ell = 1, 2$ color KK modes ($49\text{–}3{,}883\,\mathrm{TeV}$) require flavor alignment or geometric suppression alongside a predictive origin of quark/lepton masses and CKM angles.
- **Strong CP ($\bar\theta < 10^{-10}$):** No mechanism in the current core fixes the physical strong-CP angle.
- **Dynamical wall formation (`P312`):** How the wall forms cosmologically remains open.

## Repository Layout

```text
.
├── AGENTS.md                        # Repository scientific & validation contract
├── CITATION.cff                     # Citation metadata
├── LICENSE                          # MIT License
├── README.md                        # Current status & verification guide
├── pyproject.toml                   # Python dependencies
├── formal/
│   ├── Emergence.lean               # Root Lean 4 module & automated axiom audit
│   ├── Emergence/
│   │   ├── DeclaredColorInput.lean
│   │   ├── DynamicalGravityWall.lean
│   │   ├── PureGaugeConfinement.lean
│   │   ├── QcdMatching.lean
│   │   └── UnifiedWallSphere.lean
│   ├── lake-manifest.json
│   ├── lakefile.toml
│   └── lean-toolchain               # Lean 4.37.1
├── proposals/
│   ├── P286-ads6-confinement/
│   ├── P309-declared-color-input/
│   ├── P312-dynamical-gravity-wall/
│   └── P315-unified-wall-sphere-chirality/
└── scripts/
    ├── matching/
    │   ├── README.md
    │   ├── electroweak.py
    │   └── running.py
    ├── test_verify_all.py
    └── verify_all.py
```

## Verification & Reproducibility

Requires Python $\ge 3.11$ (`mpmath`, `numpy`, `pyyaml`, `scipy`, `sympy`) and Lean `4.37.1` via `elan` (`lake`). All numerical verifiers pin single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) and replay in isolated temporary trees against committed `results.json` receipts.

```bash
# 1. Quick manifest, matching-helper, and regression unit checks (< 1s)
.venv/bin/python scripts/verify_all.py --quick
.venv/bin/python -m unittest discover -s scripts -p "test_*.py" -v

# 2. Full replay of all 4 active proposals + Lean 4.37.1 build & axiom audit (~3-4 min with --jobs 4)
.venv/bin/python scripts/verify_all.py --jobs 4
```

`formal/Emergence.lean` automatically inspects every theorem in every `Emergence.*` module and fails the build if any declaration uses `sorry`, introduces a custom axiom, or depends on anything outside `[propext, Classical.choice, Quot.sound]`.

## Citation & License

Licensed under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
