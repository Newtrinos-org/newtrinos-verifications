# Reproduction of JUNO, "Measurement of Neutrino Oscillation Parameters at JUNO and Indication of the Neutrino Mass
# Ordering", arXiv:2609.37895 (207.2 days), with Newtrinos.jl (modules `juno` and `tao`).
# Data: the module's figure extractions from the paper (src/experiments/juno/juno_207days/207_days), TAO 31 days
# (arXiv:2610.23331) and the Daya Bay full-release spectrum pulls; data/fig7_chi2.txt is extracted here (extract_fig7.py).
# Run from this directory with the Newtrinos.jl environment at the pinned commit:
#   julia -t 8 --project=<path to Newtrinos.jl> reproduce.jl
using Newtrinos, Distributions, DataStructures, Accessors, FileIO, CairoMakie, CSV, DataFrames, DelimitedFiles, Printf,
      LinearAlgebra, BAT

cd(@__DIR__); mkpath("ours"); mkpath("results"); mkpath("cache")
const JDIR = joinpath(pkgdir(Newtrinos), "src", "experiments", "juno", "juno_207days")
const QUICK = get(ENV, "QUICK", "0") == "1"     # coarse grids for testing

# external constraints of the paper (Fig. 7, extracted; the Daya Bay pull is PRL 130, 161802 in Δm²₃₁)
const DYB = (NO = (2.5413e-3, 0.0600e-3), IO = (-2.4957e-3, 0.0600e-3))
const LBL = (NO = (2.5170e-3, 0.0265e-3), IO = (-2.4080e-3, 0.0275e-3))   # NuFIT LBL pull, centre and width from Fig. 7
pull(x, (μ, σ)) = ((x - μ) / σ)^2
# sin²2θ₁₃ = 0.0851 ± 0.0024 (Daya Bay) as a Gaussian pull on θ₁₃
const S22 = (0.0851, 0.0024)
const θ13_0 = asin(sqrt(S22[1])) / 2
const θ13_σ = S22[2] / (4 * sqrt(S22[1] * (1 - S22[1])))

function setup(ordering)
    osc = Newtrinos.osc.configure(Newtrinos.osc.OscillationConfig(interaction = Newtrinos.osc.SI(),
            eigen_method = Newtrinos.BargerEigen(), flavour = Newtrinos.osc.ThreeFlavour(ordering = ordering)))
    xsec = Newtrinos.ibd_xsec.configure(Newtrinos.ibd_xsec.VogelBeacomO1())
    flux = Newtrinos.dayabay_flux.configure(Newtrinos.dayabay_flux.ReactorFluxConfig(average = true, N_pulls = 25))
    physics = (; osc, xsec, flux)
    exps = (juno = Newtrinos.juno.configure(physics), tao = Newtrinos.tao.configure(physics))
    p = Newtrinos.get_params(exps)
    pri = Newtrinos.get_priors(exps)
    # unoscillated spectrum: free spectral pulls constrained by TAO (in the fit) and by the Daya Bay near detectors
    # (Gaussian approximation of the Daya Bay full-release fit, from the module's extract_spectrum_pulls.jl)
    sp = FileIO.load(joinpath(JDIR, "spectrum_pulls_cov_25.jld2"))
    C = Matrix(Symmetric(sp["cov"], :U))
    @reset pri.reactor_spectrum_pulls = MvNormal(sp["mle"], C)
    @reset p.reactor_spectrum_pulls = sp["mle"]
    s = ordering == :NO ? 1 : -1
    @reset pri.θ₂₃ = p.θ₂₃
    @reset pri.δCP = p.δCP
    @reset pri.θ₁₂ = Uniform(asin(sqrt(0.25)), asin(sqrt(0.36)))
    @reset pri.Δm²₂₁ = Uniform(6.5e-5, 8.3e-5)
    @reset pri.θ₁₃ = Normal(θ13_0, θ13_σ)
    @reset pri.Δm²₃₁ = s > 0 ? Uniform(1.6e-3, 3.1e-3) : Uniform(-3.1e-3, -1.6e-3)   # same width: same constant
    @reset p.θ₁₂ = asin(sqrt(0.3036))
    @reset p.Δm²₂₁ = 7.388e-5
    @reset p.θ₁₃ = θ13_0
    @reset p.Δm²₃₁ = s * 2.5e-3
    (; exps, likelihood = Newtrinos.generate_likelihood(exps), p, pri, ordering)
end
S = (NO = setup(:NO), IO = setup(:IO))

# ── Δm²₃₁ profiles (JUNO + TAO), one per ordering ─────────────────────────────────────────────────────────────────
# The Daya Bay and LBL pulls depend only on Δm²₃₁, which is fixed at every grid point: added afterwards, they give
# the profiles of Figs. 5 and 7 exactly.
# Grids are evenly spaced quantiles of the prior, so each grid is a uniform prior over its range: a coarse grid over
# the full range (0.02 × 10⁻³ eV²) and a fine one around the physical minima (0.005 × 10⁻³ eV²). The scanned
# parameter is fixed at each point (no prior term), so both are on the same scale; their common points are compared.
"""profile `var` on `n` evenly spaced points in [lo, hi] (all other parameters profiled)"""
profile_on(s, pri, bounds::NamedTuple, n::NamedTuple, start, cache) =
    Newtrinos.profile(s.likelihood, merge(pri, map(b -> Uniform(b...), bounds)), OrderedDict(pairs(n)...), start, cache_dir = cache)
prof = Dict{Symbol,Any}()
for o in (:NO, :IO)
    s = S[o]; sg = o == :NO ? 1 : -1
    b(lo, hi) = (Δm²₃₁ = Tuple(sort([sg * lo, sg * hi]) .* 1e-3),)
    coarse = profile_on(s, s.pri, b(1.70, 3.00), (Δm²₃₁ = QUICK ? 27 : 66,), s.p, "cache/dm31_$(o)_coarse")
    fine = profile_on(s, s.pri, b(2.35, 2.70), (Δm²₃₁ = QUICK ? 8 : 71,), s.p, "cache/dm31_$(o)_fine")
    prof[o] = (coarse = coarse, fine = fine)
end
FileIO.save("results/juno_dm31_profiles.jld2", Dict("$(o)_$(k)" => prof[o][k] for o in (:NO, :IO) for k in (:coarse, :fine)))

# −2 log posterior per grid point, coarse and fine grids merged
function merged(o)
    xc, yc = vec(prof[o].coarse.axes.Δm²₃₁), -2 .* vec(prof[o].coarse.values.log_posterior)
    xf, yf = vec(prof[o].fine.axes.Δm²₃₁), -2 .* vec(prof[o].fine.values.log_posterior)
    # consistency of the two grids at their common points
    common = [(y, yf[j]) for (xi, y) in zip(xc, yc) for j in findall(t -> abs(t - xi) < 1e-9, xf)]
    keep = .!((xc .> minimum(xf) - 1e-9) .& (xc .< maximum(xf) + 1e-9))
    x = vcat(xc[keep], xf); y = vcat(yc[keep], yf); i = sortperm(x)
    x[i], y[i], isempty(common) ? NaN : maximum(abs(a - b) for (a, b) in common), length(common)
end
M = Dict(o => merged(o) for o in (:NO, :IO))
χ²(o) = M[o][2]
x(o) = M[o][1]
χ²min = min(minimum(χ²(:NO)), minimum(χ²(:IO)))
curves = Dict(o => (x = x(o), juno = χ²(o) .- χ²min,
                    dyb = χ²(o) .- χ²min .+ pull.(x(o), Ref(DYB[o])),
                    lbl = χ²(o) .- χ²min .+ pull.(x(o), Ref(DYB[o])) .+ pull.(x(o), Ref(LBL[o]))) for o in (:NO, :IO))
CSV.write("results/juno_dm31_profiles.csv",
          vcat([DataFrame(ordering = String(o), dm2_31 = curves[o].x, dchi2_juno = curves[o].juno,
                          chi2_juno_dyb = curves[o].dyb, chi2_juno_dyb_lbl = curves[o].lbl) for o in (:IO, :NO)]...))

# minimum (parabola through the lowest grid point and its neighbours) and Δχ² = 1 crossings
function minimum_and_interval(x, y)
    i = clamp(argmin(y), 2, length(y) - 1)
    a = [x[i-1:i+1] .^ 2 x[i-1:i+1] ones(3)] \ y[i-1:i+1]
    xm = -a[2] / (2a[1]); ym = a[1] * xm^2 + a[2] * xm + a[3]
    j = argmin(y)
    k = findlast(t -> t > ym + 1, y[1:j]); lo = k === nothing ? NaN : x[k] + (ym + 1 - y[k]) * (x[k+1] - x[k]) / (y[k+1] - y[k])
    k = findfirst(t -> t > ym + 1, y[j:end]); hi = k === nothing ? NaN : (k += j - 1; x[k-1] + (ym + 1 - y[k-1]) * (x[k] - x[k-1]) / (y[k] - y[k-1]))
    (; x = xm, y = ym, plus = hi - xm, minus = xm - lo)
end
# local minima of a profile (grid points lower than both neighbours)
local_minima(x, y) = [(x[i], y[i]) for i in 2:length(y)-1 if y[i] < y[i-1] && y[i] < y[i+1]]

# ── best fits with the Daya Bay pull (as the paper's quoted values) ───────────────────────────────────────────────
bf = Dict{Symbol,Any}()
for o in (:NO, :IO)
    s = S[o]
    m = minimum_and_interval(curves[o].x, curves[o].dyb)
    pri = merge(s.pri, (Δm²₃₁ = Normal(DYB[o]...),))
    bf[o] = Newtrinos.find_mle(s.likelihood, distprod(; pri...), merge(s.p, (Δm²₃₁ = m.x,)))[3]
end
FileIO.save("results/juno_bestfit.jld2", Dict("NO" => bf[:NO], "IO" => bf[:IO]))

# ── sin²θ₁₂ – Δm²₂₁ (NO with the Daya Bay pull, Fig. 6) ───────────────────────────────────────────────────────────
s = S[:NO]
pri6 = merge(s.pri, (Δm²₃₁ = Normal(DYB[:NO]...),))
# grids uniform in θ₁₂ (not in sin²θ₁₂) and in Δm²₂₁
th12(s2) = asin(sqrt(s2))
res2d = profile_on(s, pri6, (θ₁₂ = (th12(0.284), th12(0.324)), Δm²₂₁ = (7.13e-5, 7.67e-5)),
                   (θ₁₂ = QUICK ? 5 : 13, Δm²₂₁ = QUICK ? 5 : 13), bf[:NO], "cache/th12dm21")
r_s12 = profile_on(s, pri6, (θ₁₂ = (th12(0.284), th12(0.324)),), (θ₁₂ = QUICK ? 9 : 21,), bf[:NO], "cache/th12")
r_m21 = profile_on(s, pri6, (Δm²₂₁ = (7.13e-5, 7.65e-5),), (Δm²₂₁ = QUICK ? 9 : 21,), bf[:NO], "cache/dm21")
FileIO.save("results/juno_solar_profiles.jld2", Dict("th12dm21" => res2d, "th12" => r_s12, "dm21" => r_m21))
s12 = sin.(collect(res2d.axes.θ₁₂)) .^ 2; m21 = collect(res2d.axes.Δm²₂₁)
s12_1d = sin.(collect(r_s12.axes.θ₁₂)) .^ 2; m21_1d = collect(r_m21.axes.Δm²₂₁)
# each profile w.r.t. its own minimum (the uniform prior of the other, non-scanned solar parameter differs between them)
χ²2d = -2 .* res2d.values.log_posterior; χ²2d .-= minimum(χ²2d)
χ²s12 = -2 .* vec(r_s12.values.log_posterior); χ²s12 .-= minimum(χ²s12)
χ²m21 = -2 .* vec(r_m21.values.log_posterior); χ²m21 .-= minimum(χ²m21)
ref = 0.0
CSV.write("results/juno_th12_dm21.csv", DataFrame(sin2_theta12 = vec(sin.(res2d.values.θ₁₂) .^ 2),
          dm2_21 = vec(res2d.values.Δm²₂₁), dchi2 = vec(χ²2d)))
CSV.write("results/juno_th12_1d.csv", DataFrame(sin2_theta12 = s12_1d, dchi2 = χ²s12))
CSV.write("results/juno_dm21_1d.csv", DataFrame(dm2_21 = m21_1d, dchi2 = χ²m21))
ms12 = minimum_and_interval(s12_1d, χ²s12); mm21 = minimum_and_interval(m21_1d .* 1e5, χ²m21)

# ── summary ───────────────────────────────────────────────────────────────────────────────────────────────────────
off4 = readdlm(joinpath(JDIR, "207_days", "fig_4_chi2.txt"), comments = true)
off7 = readdlm("data/fig7_chi2.txt", comments = true)
o7(o, c) = (r = (off7[:, 1] .== o) .& (off7[:, 2] .== c); (Float64.(off7[r, 3]), Float64.(off7[r, 4])))
j7min(c) = min(minimum(o7("NO", c)[2]), minimum(o7("IO", c)[2]))
Δ_io_no(c) = minimum(o7("IO", c)[2]) - minimum(o7("NO", c)[2])
mins = Dict(o => (juno = minimum(curves[o].juno), dyb = minimum_and_interval(curves[o].x, curves[o].dyb),
                  lbl = minimum_and_interval(curves[o].x, curves[o].lbl)) for o in (:NO, :IO))
open("results/summary.txt", "w") do io
    println(io, "JUNO 207.2 days (+ TAO 31 days, Daya Bay spectrum pulls), Newtrinos | JUNO paper")
    @printf(io, "sin2_theta12            %.4f +%.4f -%.4f | 0.3036 ± 0.0064   (NO, DYB pull; 1D profile)\n", ms12.x, ms12.plus, ms12.minus)
    @printf(io, "dm2_21 [1e-5 eV^2]      %.3f +%.3f -%.3f    | 7.388 ± 0.078     (NO, DYB pull; 1D profile)\n", mm21.x, mm21.plus, mm21.minus)
    for (o, ref) in ((:NO, "+2.509 +0.027 -0.025"), (:IO, "-2.482 +0.025 -0.026"))
        m = mins[o].dyb
        @printf(io, "dm2_31 %s [1e-3 eV^2]   %+.3f +%.3f -%.3f   | %s  (DYB pull; paper: Feldman-Cousins, here Δχ²=1)\n",
                o, m.x * 1e3, m.plus * 1e3, m.minus * 1e3, ref)
    end
    @printf(io, "Δχ²(IO−NO), JUNO only     %.2f | %.2f (Fig. 4: lowest IO minimum −1.919, NO 1.958)\n",
            mins[:IO].juno - mins[:NO].juno, minimum(Float64.(off4[off4[:, 1] .== "IO", 3])) - minimum(Float64.(off4[off4[:, 1] .== "NO", 3])))
    @printf(io, "Δχ²(IO−NO), DYB pull      %.2f | 0.05 (Fig. 7; extracted %.2f)\n", mins[:IO].dyb.y - mins[:NO].dyb.y, Δ_io_no("juno_dyb"))
    @printf(io, "Δχ²(IO−NO), DYB+LBL pulls %.2f | 4.86 (Fig. 7; extracted %.2f)\n", mins[:IO].lbl.y - mins[:NO].lbl.y, Δ_io_no("juno_dyb_lbl"))
    @printf(io, "dm2_31 with DYB+LBL [1e-3 eV^2]: NO %+.3f, IO %+.3f | NO %+.3f, IO %+.3f (Fig. 7 minima, extracted)\n",
            mins[:NO].lbl.x * 1e3, mins[:IO].lbl.x * 1e3,
            o7("NO", "juno_dyb_lbl")[1][argmin(o7("NO", "juno_dyb_lbl")[2])], o7("IO", "juno_dyb_lbl")[1][argmin(o7("IO", "juno_dyb_lbl")[2])])
    for o in (:NO, :IO)
        @printf(io, "check: coarse vs fine Δm²₃₁ grid, %s: max |Δχ²| difference %.3f at %d common points\n", o, M[o][3], M[o][4])
    end
    println(io, "\nLocal minima of the JUNO-only profile, Newtrinos (dm2_31 [1e-3 eV^2], Δχ²):")
    for o in (:IO, :NO)
        println(io, "  ", o, ": ", join([@sprintf("%+.3f (%.2f)", a * 1e3, b) for (a, b) in local_minima(curves[o].x, curves[o].juno) if b < 24], ", "))
    end
    println(io, "Paper (Fig. 4): IO -2.850 (11.29), -2.704 (10.01), -2.481 (5.61), -2.151 (2.44), -1.919 (1.57), -1.712 (8.47)")
    println(io, "                NO +1.741 (7.94), +1.958 (0.00), +2.189 (3.29), +2.506 (5.29), +2.749 (10.42), +2.880 (10.61)")
end
print(read("results/summary.txt", String))

# ── Fig. 4: JUNO-only Δχ²(Δm²₃₁) ───────────────────────────────────────────────────────────────────────────────────
function paper_curve(o)   # Fig. 4 extraction, with NaN breaks across clipped segments
    r = off4[off4[:, 1] .== o, :]
    xs = Float64[]; ys = Float64[]
    for i in axes(r, 1)
        push!(xs, r[i, 2]); push!(ys, r[i, 3])
        i < size(r, 1) && r[i, 4] == "c" && r[i+1, 4] == "c" && (push!(xs, NaN); push!(ys, NaN))
    end
    xs, ys
end
fig = Figure(size = (1100, 430))
for (k, o) in enumerate((:IO, :NO))
    ax = Axis(fig[1, k], xlabel = "Δm²₃₁ (10⁻³ eV²)", ylabel = k == 1 ? "Δχ²" : "", title = String(o))
    xx = range(extrema(curves[o].x)..., length = 400)
    lines!(ax, xx .* 1e3, pull.(xx, Ref(DYB[o])), color = :red, linestyle = :dash, label = "Daya Bay constraint")
    lines!(ax, paper_curve(String(o))..., color = (:dodgerblue, 0.9), linewidth = 3, label = "JUNO (paper)")
    lines!(ax, curves[o].x .* 1e3, curves[o].juno, color = :black, linewidth = 1.5, label = "Newtrinos")
    ylims!(ax, 0, 20); xlims!(ax, (o == :NO ? (1.7, 3.0) : (-3.0, -1.7))...)
    k == 2 && axislegend(ax, position = :rt, framevisible = false)
end
save("ours/fig4_dm31_juno_only.png", fig)

# ── Fig. 5: Δχ²(Δm²₃₁) with the Daya Bay pull, each ordering w.r.t. its own minimum ─────────────────────────────────
fig = Figure(size = (1000, 420))
for (k, o) in enumerate((:IO, :NO))
    m = mins[o].dyb
    ax = Axis(fig[1, k], xlabel = "Δm²₃₁ (10⁻³ eV²)", ylabel = k == 1 ? "Δχ²" : "", title = String(o))
    ox, oy = o7(String(o), "juno_dyb")
    lines!(ax, ox, oy .- minimum(oy), color = (:red, 0.45), linewidth = 4, label = "JUNO w/ DYB (paper, from Fig. 7)")
    lines!(ax, curves[o].x .* 1e3, curves[o].dyb .- m.y, color = :black, linewidth = 1.5, label = "Newtrinos w/ DYB")
    vspan!(ax, [(m.x - m.minus) * 1e3], [(m.x + m.plus) * 1e3], color = (:gray, 0.2))
    pr = o == :NO ? (2.509, 0.027, 0.025) : (-2.482, 0.025, 0.026)
    vspan!(ax, [pr[1] - pr[3]], [pr[1] + pr[2]], color = (:dodgerblue, 0.15))
    text!(ax, 0.5, 0.97, space = :relative, align = (:center, :top), fontsize = 13,
          text = @sprintf("Newtrinos %+.3f +%.3f −%.3f\nJUNO (FC)  %+.3f +%.3f −%.3f", m.x * 1e3, m.plus * 1e3, m.minus * 1e3, pr...))
    ylims!(ax, 0, 10); xlims!(ax, (o == :NO ? (2.44, 2.60) : (-2.56, -2.40))...)
    k == 2 && axislegend(ax, position = :rb, framevisible = false, labelsize = 11)
end
save("ours/fig5_dm31_dyb.png", fig)

# ── Fig. 7: χ²(Δm²₃₁) with the Daya Bay pull and with the Daya Bay + LBL pulls ─────────────────────────────────────
fig = Figure(size = (1100, 450))
jmin = j7min("juno_dyb")
dybmin = min(mins[:NO].dyb.y, mins[:IO].dyb.y)   # ours on the same scale: w.r.t. the best fit with the DYB pull
for (k, o) in enumerate((:IO, :NO))
    ax = Axis(fig[1, k], xlabel = "Δm²₃₁ (10⁻³ eV²)", ylabel = k == 1 ? "Δχ² (w.r.t. the best fit with the DYB pull)" : "", title = String(o))
    for (c, col, lab) in (("juno_dyb", :red, "DYB"), ("juno_dyb_lbl", :black, "DYB + LBL"))
        lines!(ax, o7(String(o), c)[1], o7(String(o), c)[2] .- jmin, color = (col, 0.45), linewidth = 4, label = "JUNO w/ $lab (paper)")
    end
    lines!(ax, curves[o].x .* 1e3, curves[o].dyb .- dybmin, color = :red, linewidth = 1.5, label = "Newtrinos w/ DYB")
    lines!(ax, curves[o].x .* 1e3, curves[o].lbl .- dybmin, color = :black, linewidth = 1.5, label = "Newtrinos w/ DYB + LBL")
    xx = range(extrema(curves[o].x)..., length = 400)
    lines!(ax, xx .* 1e3, pull.(xx, Ref(DYB[o])), color = :red, linestyle = :dash, linewidth = 1, label = "DYB pull")
    lines!(ax, xx .* 1e3, pull.(xx, Ref(LBL[o])), color = :black, linestyle = :dash, linewidth = 1, label = "LBL pull")
    ylims!(ax, 0, 20); xlims!(ax, (o == :NO ? (2.33, 2.72) : (-2.72, -2.33))...)
    if o == :IO
        text!(ax, 0.03, 0.97, space = :relative, align = (:left, :top), fontsize = 13,
              text = @sprintf("Δχ²(IO−NO): DYB %.2f (paper 0.05)\nDYB + LBL %.2f (paper 4.86)",
                              mins[:IO].dyb.y - mins[:NO].dyb.y, mins[:IO].lbl.y - mins[:NO].lbl.y))
    end
end
Legend(fig[1, 3], content(fig[1, 2]), framevisible = false)
save("ours/fig7_dm31_dyb_lbl.png", fig)

# ── Fig. 6: sin²θ₁₂ – Δm²₂₁ ─────────────────────────────────────────────────────────────────────────────────────────
reg = readdlm(joinpath(JDIR, "207_days", "fig_6_contour.txt"), comments = true)
fig = Figure(size = (760, 720))
axt = Axis(fig[1, 1], ylabel = "Δχ²"); axr = Axis(fig[2, 2], xlabel = "Δχ²")
ax = Axis(fig[2, 1], xlabel = "sin²θ₁₂", ylabel = "Δm²₂₁ (10⁻⁵ eV²)")
poly!(ax, Point2f.(reg[:, 1], reg[:, 2]), color = (:dodgerblue, 0.35), label = "JUNO 68.3% C.L. (paper)")
contour!(ax, s12, m21 .* 1e5, χ²2d .- ref, levels = [quantile(Chisq(2), 0.683)], color = :black, linewidth = 2)
lines!(ax, [NaN], [NaN], color = :black, linewidth = 2, label = "Newtrinos 68.3% C.L.")
scatter!(ax, [0.3036], [7.388], marker = :star5, color = :dodgerblue, markersize = 16, label = "JUNO best fit")
scatter!(ax, [ms12.x], [mm21.x], marker = :xcross, color = :black, markersize = 12, label = "Newtrinos best fit")
xlims!(ax, 0.284, 0.324); ylims!(ax, 7.13, 7.65); axislegend(ax, position = :rt, framevisible = false, labelsize = 11)
gauss(x, μ, σ) = ((x - μ) / σ)^2
xx = range(0.284, 0.324, length = 200); yy = range(7.13, 7.65, length = 200)
lines!(axt, xx, gauss.(xx, 0.3036, 0.0064), color = (:dodgerblue, 0.8), linewidth = 3)
lines!(axt, s12_1d, χ²s12 .- ref, color = :black)
lines!(axr, gauss.(yy, 7.388, 0.078), yy, color = (:dodgerblue, 0.8), linewidth = 3)
lines!(axr, χ²m21 .- ref, m21_1d .* 1e5, color = :black)
linkxaxes!(ax, axt); linkyaxes!(ax, axr); ylims!(axt, 0, 5); xlims!(axr, 0, 5)
hidexdecorations!(axt, grid = false); hideydecorations!(axr, grid = false)
rowsize!(fig.layout, 1, Relative(0.22)); colsize!(fig.layout, 2, Relative(0.22))
Label(fig[1, 2], "side panels:\nblue: paper value ± 1σ\n(parabola)\nblack: Newtrinos", fontsize = 11, tellwidth = false)
save("ours/fig6_th12_dm21.png", fig)

# ── Fig. 3: prompt-energy spectrum at the best fit (NO, DYB pull) ───────────────────────────────────────────────────
a = S[:NO].exps.juno.assets
fwd = Newtrinos.juno.get_forward_model(S[:NO].exps.juno.physics, a; debug = true)
sig, bg = fwd(bf[:NO])
sig0, _ = fwd(merge(bf[:NO], (θ₁₂ = 0.0, θ₁₃ = 0.0)))
btot = sum(values(bg))
d = readdlm(joinpath(JDIR, "207_days", "data_207_days.txt"), comments = true)
h = a.hist_to_count                                    # bin width / 40 keV
juno_total = vec(sum(Float64.(d[:, 7:12]), dims = 2))  # JUNO post-fit signal + backgrounds, events / 40 keV
N = a.observed; μ = sig .+ btot
CSV.write("results/spectrum.csv", DataFrame(E_lo = a.Ebins[1:end-1], E_hi = a.Ebins[2:end], observed = N,
          newtrinos_signal = sig, newtrinos_background = btot, newtrinos_no_osc_signal = sig0,
          juno_signal = Float64.(d[:, 7]) .* h, juno_total = juno_total .* h))
fig = Figure(size = (800, 820))
ax = Axis(fig[1, 1], ylabel = "Events / 40 keV", title = "JUNO 207.2 days: best fit (NO, Daya Bay pull)")
scatter!(ax, a.Ec, N ./ h, color = :black, markersize = 5, label = "JUNO data")
stairs!(ax, a.Ebins, vcat(juno_total, 0), step = :post, color = (:red, 0.6), linewidth = 3, label = "JUNO best fit (paper)")
stairs!(ax, a.Ebins, vcat(μ ./ h, 0), step = :post, color = :blue, linewidth = 1.2, label = "Newtrinos best fit")
stairs!(ax, a.Ebins, vcat(sig0 ./ h, 0), step = :post, color = :gray40, linewidth = 1.2, label = "Newtrinos no oscillation")
cols = Makie.wong_colors()
for (k, (name, lab)) in enumerate(((:lihe, "⁹Li/⁸He"), (:geo, "geo-ν"), (:world, "world reactors"), (:bipo, "²¹⁴Bi-²¹⁴Po"), (:other, "other")))
    stairs!(ax, a.Ebins, vcat(bg[name] ./ h, 0), step = :post, color = cols[k], linewidth = 1, label = lab)
end
xlims!(ax, 0.7, 12); ylims!(ax, 0, 260); axislegend(ax, position = :rt, framevisible = false, labelsize = 11)
hidexdecorations!(ax, grid = false)
ax2 = Axis(fig[2, 1], ylabel = "(data − pred.) / √pred.")
scatter!(ax2, a.Ec, (N .- μ) ./ sqrt.(μ), color = :blue, markersize = 4, label = "Newtrinos")
scatter!(ax2, a.Ec, (N .- juno_total .* h) ./ sqrt.(juno_total .* h), color = (:red, 0.6), markersize = 4, label = "JUNO")
hlines!(ax2, [0.0], color = :gray50); xlims!(ax2, 0.7, 12); ylims!(ax2, -4, 4); hidexdecorations!(ax2, grid = false)
axislegend(ax2, position = :rt, framevisible = false, orientation = :horizontal, labelsize = 11)
ax3 = Axis(fig[3, 1], xlabel = "Prompt energy (MeV)", ylabel = "(data − bkg.) / no osc.")
errorbars!(ax3, a.Ec, (N .- btot) ./ sig0, sqrt.(N) ./ sig0, color = :black)
stairs!(ax3, a.Ebins, vcat(sig ./ sig0, 1), step = :post, color = :blue)
hlines!(ax3, [1.0], color = :gray50); xlims!(ax3, 0.7, 12); ylims!(ax3, 0, 1.6)
rowsize!(fig.layout, 1, Relative(0.55)); linkxaxes!(ax, ax2, ax3)
save("ours/fig3_spectrum.png", fig)
