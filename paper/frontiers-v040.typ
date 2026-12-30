// Rebuild from the repository root with Typst 0.15.1.
// typst compile --root . paper/frontiers-v040.typ
#let receipt(name) = json("../proposals/" + name + "/attempts/0002/results.json")
#let g = receipt("P303-v040-planck-scale-separation")
#let b = receipt("P304-v040-baryon-gs-ga-closure")
#let f = receipt("P305-v040-higgs-axis-selection")
#let w = receipt("P306-v040-weak-completion-dm-relic")
#let check = json("../memory/collab/proposals/v040-independent-checks.json")
#assert(g.transfer == w.upstream.P303 and g.partners == w.upstream.P303_partners)
#assert(b.weak_inputs_finite == w.upstream.P304_finite)
#assert(f.flavor.ckm_abs == w.upstream.P305.ckm_abs)
#let n(x, d: 4) = str(calc.round(x, digits: d))
#let ink = rgb("#152e43")
#let sea = rgb("#006b68")
#let red = rgb("#a44b33")
#let mist = rgb("#edf4f3")
#let sans(body, size: 10pt, color: ink) = text(font: "Lato", fill: color, size: size, body)
#let label(body) = sans(strong(body), size: 8.6pt, color: sea)
#let rule = line(length: 100%, stroke: 0.65pt + sea)
#set document(title: "Four linked tests of an emergent matter model")
#set page(paper: "a4", margin: (x: 22mm,y: 24mm),
  header: [#label[EMERGENCE   /   RESEARCH NOTE] #h(1fr) #sans[Frontiers   ·   v0.4.0   /   0002] #v(3pt) #rule],
  footer: context [#rule #v(3pt) #sans(size: 9pt)[P303–P306   /   baseline a737c4e] #h(1fr) #label[#counter(page).display("01")]])
#set text(font: "Libertinus Serif", size: 12pt, fill: ink)
#set par(leading: .66em)
#show heading.where(level: 1): it => block(above: 4pt, below: 11pt, sans(size: 23pt, strong(it.body)))
#show heading.where(level: 2): it => block(above: 13pt, below: 4pt, sans(size: 13pt, color: sea, strong(it.body)))
#let note(body) = block(width: 100%,inset: 11pt,fill: mist, stroke: (left: 2pt+sea), body)
#let results(cols, ..entries) = {
  set text(font: "Lato",size: 9.6pt)
  table(columns: cols, stroke: (rest: none, bottom: 0.5pt+rgb("#cbdada")), inset: 7pt,
        fill: (_,y) => if y==0 {mist}, ..entries)
}
= Four linked tests of emergent matter

#note[*Summary.* A common set of inputs links gravity, baryon currents, flavor and thermal production. The paired sector cancels the static portal determinant and changes the freeze-in rate. Propagating Higgs fields defeat this cancellation. Independently, resolving a baryon into three scalar arms reverses the weak ordering but violates a mass bound. These two tests limit what the combined model can explain.]

== A common normalization
We start with a matter unit of 413.2469 MeV. Transport across an added strip of a warped vacuum generates a large gravitational coefficient. Its logarithmic sensitivity to the transport slope is about −46.1. Setting that slope to 0.05 gives a reduced Planck scale 4.77% low. Matching it and the length of a second interval fixes the expansion and transmission used in particle production.

#results((1.45fr,1fr,1.5fr),
 [*Quantity*],[*Value*],[*Status*],
 [Reduced Planck mass],[2.435 × 10¹⁸ GeV],[Transport slope matched],
 [Shadow length],[#n(g.transfer.L_chi,d:8)],[Vacuum fraction matched],
 [Shadow mass],[#n(g.partners.m_GeV,d:6) GeV],[Inherited from matter],
 [Electroweak scale],[#n(f.transfer.v_GeV,d:6) GeV],[Three Z-pole inputs],
 [Lightest charged partner],[#n(w.W3.partner_GeV/1000,d:5) TeV],[Replacement interval])

== A phase shared across sectors
We solve the coupled scalar problem on #f.scalar.total_fields doublet modes with the sum of squared vacuum amplitudes fixed by the Z inputs. The largest axis distortion is #n(calc.max(..f.scalar.shape_norms)*1e7) × 10⁻⁷. The uncorrected charged spectrum and the finite threshold stress tests limit the interpretation of this small number.

Beyond the first calculation, we match a charm normalization and three quark angles. Choosing the phase orientation after inspecting the data gives a quark Jarlskog invariant of #n(f.cp_link.J*1e5) × 10⁻⁵ and $gamma = #n(f.cp_link.gamma_deg,d:2) degree$. Conjugation reverses the sign. All nine moduli lie within one marginal error of the unitary fit, which uses correlated inputs. Compared separately with semileptonic kaon data, the strange mixing element is high by #n(f.cp_link.semileptonic_K_pull,d:2) quoted errors. This comparison gives no independent global goodness of fit.

== A weak-current cross-check
The strip gives a tree W mass of #n(w.W3.M_W_GeV,d:3) GeV and loses #n(w.W3.rate_leakage*1e5,d:3) × 10⁻⁵ of the reference unsuppressed muon rate. The inferred muon coupling exceeds its experimental reference by #n(100*(w.current_closure.tree_Gmu_over_Gref - 1),d:3)%. Fitting it by broadening the common filter would cost #n(w.current_closure.Gref_fit_rate_loss*100,d:3)% of the unsuppressed rate. The two conditions conflict at tree level.

#pagebreak()
= A stable fluctuation can coexist with an undetermined mass

== Restoring the vector response
On the relaxed soliton the truncated electric dipole has squared frequency #n(b.gpu.relaxed_row.truncated,d:5) in model units. Restoring the coupled response gives a near-zero mode with translation overlap above 0.999999. Projecting it out gives #n(b.gpu.relaxed_row.projected_low,d:5). This level lies close to the free box floor of #n(b.gpu.relaxed_row.free_s_wave_floor,d:5). The result removes the negative mode in this sector and gives no evidence for a localized particle there.

For the regulated determinant we include both parities through grand spin 6. A positivity test bounds the higher sectors on each of three finite radial spaces. The sum below changes substantially when the mesh is refined at fixed radius.

#let grids=b.determinant.grids
#results((1fr,1fr,1.5fr,1.5fr),
 [*Radius*],[*Cells*],[*Through K = 4*],[*Through K = 6*],
 ..grids.map(row => (str(row.radius),str(row.cells),
   n(row.raw_loop_MeV_through_K.at("4")/1000,d:2)+" GeV",
   n(row.raw_loop_MeV_through_K.at("6")/1000,d:2)+" GeV")).flatten())
#sans(size:9pt)[Raw regulated loop sums. Finite subtractions have yet to be specified.]

A six-derivative operator supplies a direct identifiability test. Changing its finite coefficient by 10⁻⁶ in the chosen normalization moves the mass by 9.19 MeV while preserving the meson inputs. Even a numerical extrapolation of the displayed sums would leave this freedom.

== An alternative core and its weak threshold
For scalar arms the finite up and down wavefunctions give the vector, scalar and axial currents. The strong identity $(E_d-E_u)g_V=(m_d-m_u)g_S$ holds to better than $10^(-12)$ MeV. Distinct-pair electromagnetic currents reduce the splitting. With a common strip electron mass of 0.510999 MeV the two descriptions give opposite orderings.

#let rows=w.W3_finite.branches
#results((1.1fr,1fr,1fr,1fr),
 [*Branch*],[*Δnp, MeV*],[*β asymmetry*],[*H capture*],
 [Relaxed rotor],[#n(rows.P298_strip.delta_np_MeV,d:6)],[#n(rows.P298_strip.A_beta)],[Open],
 [Scalar core],[#n(rows.core_strip.delta_np_MeV,d:6)],[#n(rows.core_strip.A_beta)],[Closed])
#note[The core gives an allowed neutron lifetime of #n(rows.core_strip.allowed_beta.lifetime_s,d:1) s in the static approximation. At the assumed tension of 0.95 GeV/fm the recoil prescription requires at least #n(b.mass_bounds.arm_recoil_lower_MeV,d:1) MeV. A separate spinless model with a mobile junction has a floor of #n(b.mass_bounds.Y_lower_MeV,d:1) MeV. Both exceed the #n(b.mass_bounds.M_N_input_MeV,d:1) MeV mass input. Additional interactions can alter these bounds.]

#pagebreak()
= The vacuum cost of thermal production

== The same partners enter both calculations
For a constant Higgs background, two real triplets and one Majorana triplet with a common positive squared mass matrix cancel the static determinant. Spectators retain the free gravitational contribution. The same active partners enhance production. Using the induced expansion rate and the shared scalar mixing matrix gives $Omega_chi h^2 = #n(w.paired.thermal.Omega_h2_c1) c^2$ at reheating temperature 200 GeV. Allocating the entire abundance 0.12 to these particles fixes $c = #n(w.paired.c_matched,d:7)$. The next test checks this allocation.

#let th=w.paired.thermal
#let bar(key, x, tint) = grid(columns: (32mm,1fr,19mm),column-gutter: 7pt,align: (left, left, right),
  sans(size: 9.5pt,key), block(width: 100%*x/38,height: 10pt,fill:tint),sans(size: 9.5pt,n(x,d:3)))
#block(inset: 11pt, fill: mist, width:100%)[
 #label[ABUNDANCE COEFFICIENT   /   REHEATING TEMPERATURE]
 #v(6pt)
 #for t in ("20","60","120","200") {
   bar(t+" GeV",th.finite_TR_c1.at(t+".0"),if t=="200" {sea} else {ink})
   v(3pt)
 }
 #bar("300 GeV",w.paired.warmer_history.Omega_h2_c1,ink)
]
The dilute evolution includes Bose statistics, entropy variation and scattering. Decays into Majorana pairs account for #n(100*th.Majorana_decays/th.Omega_h2_c1,d:1)% at 200 GeV. The one-real-triplet control gives #n(th.one_real_triplet,d:5) for the coefficient. At pair invariant mass squared $s$, the combined source is $s/(2m_chi^2)$ times the single scalar source. An initial population, additional accessible towers or a different thermal potential change this inference.

== Where cancellation fails
A varying Higgs leaves a derivative term in the squared fermion operator. Closing a Higgs line on a finite momentum band gives #n(w.global_response.band_GeV4*1e26) × 10⁻²⁶ GeV⁴ at the fitted coupling, about #n(w.global_response.band_over_swap/1e21,d:2) × 10²¹ times the target. This quantifies sensitivity to short-distance matching. A finite band cannot determine the renormalized cosmological constant.

A separate global constraint cancels homogeneous energy and pressure if the matter functional scales independently of the geometric sector. Scaling the free shadow term too erases the intended vacuum contribution. With finite dust histories ending at scale factors 1 and 10, the effective constant in reference critical units changes from 0.4185 to 0.6843. The constraint therefore needs physical boundary data.

== A different interaction
Multiplying the entire free scalar action by a common positive field-dependent factor preserves its static spectrum with the canonical measure. The on-shell vertex then scales with the pair invariant. With the same bath, a 10 TeV cutoff gives $c = #n(check.isospectral.TR_GeV.at("200").c_10TeV,d:6)$ for one triplet. This alternative removes the static threshold and still needs matching for mixed dynamical loops.

#pagebreak()
= Reheating can exhaust the relic budget
#let osc = check.limits.coherent
#let row(key) = osc.runs.at(key)
#note[*A counterexample.* Starting at rest at the cold minimum gives $Omega_"osc" h^2 = #n(row("0:0").omega,d:5)$ in the stable-mode approximation. That exceeds 0.12 before either portal produces a particle. Starting at the thermal minimum instead gives #n(row("0:1").omega*1e7,d:2) × 10⁻⁷.]

== Why a small displacement matters
The lightest canonical endpoint mode has mass 0.139 eV. Its universal coupling to the plasma trace is approximately −0.354. At 200 GeV, the thermal potential gives $rho - 3p = #n(osc.theta/1e9,d:3) times 10^9$ GeV⁴. The corresponding equilibrium shift is only #n(osc.shift*1e9,d:3) × 10⁻⁹ of the reduced Planck scale. If the trace turns on suddenly, the displaced mode stores #n(osc.energy) GeV⁴ and then dilutes like matter.

To test sensitivity to preparation, we also turn on the trace linearly over a time $tau$. During the ramp the Hubble rate is held fixed. We then evolve the damped mode and cooling bath for 240 inverse masses. The residual energy is measured relative to the moving minimum.

#let ramp(key) = (n(row(key).omega,d:7), if row(key).c == none {"Excluded"} else {n(row(key).c,d:7)})
#results((1.6fr, .65fr, 1fr, 1fr),
 [*Start*],[*$m tau$*],[*Oscillation*],[*Paired c*],
 [Cold],[0],..ramp("0:0"),
 [Cold],[12],..ramp("12:0"),
 [Cold],[40],..ramp("40:0"),
 [Thermal minimum],[0],..ramp("0:1"))
#sans(size:9pt)[Oscillation gives the contribution to Ωh². The last column assigns the remaining abundance to the paired portal. Later entropy release, mode decay or additional excitation would change the allocation.]

== Two numerical controls
Summing the weak tower through its exact boundary Green function changes the finite-tower rate loss by only #n(check.limits.strip.correction*1e11,d:3) × 10⁻¹¹. The weak normalization tension survives. In contrast, linear pion exchange between fixed quark arms gives an apparent #n(check.chiral.gap_MeV,d:1) MeV baryon gap. The next scalar term multiplies the response by #n(check.chiral.frozen_quadratic_exchange_ratio,d:2), invalidating a precise gap inference.

#rule
#sans(size:9pt)[*Methods and data.* #link("https://github.com/vantasnerdan/emergence/pull/7")[Emergence, P303–P306, attempt 0002 and independent checks]. See the accompanying derivations for equations, controls and reproducible commands. Comparisons follow the #link("https://pdg.lbl.gov/2025/")[Particle Data Group, 2025 update]. The global extension builds on #link("https://arxiv.org/abs/1309.6562")[Kaloper and Padilla, Phys. Rev. Lett. 112, 091304 (2014)].]
