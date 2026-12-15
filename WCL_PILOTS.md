# What pilot history can separate

The [mobility experiment](WCL_MOBILITY.md) holds the pilot assignment and
waveforms fixed. At one AP, three users share one pilot. A history of that
pilot is useful for two different reasons. It can predict an aged channel,
and different temporal spectra can make the users' estimated directions
distinct. The second effect disappears when their normalized temporal
correlations agree at a single AP. The [finite-cluster extension](WCL_CLUSTERS.md)
shows when differences in relative path gains across sites can restore
separability and how the power law depends on cluster size.

[Linear prediction under channel aging](https://arxiv.org/abs/1305.6151),
[Doppler-domain pilot design](https://arxiv.org/abs/1607.07548) and the
role of [independent spatial covariances](https://arxiv.org/abs/1611.09152)
all have precedents. The following calculations concern a finite temporal
observation at a single AP with identical isotropic spatial statistics.
They do not require an asymptotic antenna array or a pilot waveform change.

## Geometry of a shared pilot

Consider $q$ users, $M$ antennas and $H$ consecutive despread noisy pilot
vectors. Assume independent zero-mean channels, independent antenna
coordinates with locally constant positive variances $\beta_j$ and positive
white pilot noise variance $\nu$. Write
$D=\nu+\sum_j\beta_j$, $\eta=\nu/D$ and $\alpha_j=\beta_j/D$.
The users have known Doppler bandwidths $f_j\geq 0$ in this calculation.
Use a lag spacing $T>0$ and positive prediction horizon $\delta$.

$$
 [T_j]_{uv}=J_0(2\pi f_j(u-v)T),\quad
 [r_j]_u=J_0(2\pi f_j(uT+\delta)),\quad
 C=\eta I+\sum_j\alpha_j T_j .
$$

Here $u,v=0,\ldots,H-1$. Let $R=[r_1,\ldots,r_q]$ and let
$Z\in\mathbb C^{H\times M}$ store the standardized observations with the
most recent row first. The jointly predicted columns are

$$
 \widehat F = Z^{\mathsf T} C^{-1} R
       \operatorname{diag}(\beta_1,\ldots,\beta_q)/\sqrt D .
$$

The filters are real. The transpose maps the pilot histories to complex
channel estimates. All columns share the same inverse covariance.

**Finite-history rank.** With independent nondegenerate Gaussian pilot noise
and fixed model parameters, $\operatorname{rank}\widehat F$ equals
$\min(M,\operatorname{rank} R)$ almost surely. Equal Doppler spectra yield
proportional estimates. If the common cross-correlation is nonzero their
rank is one. For $H\geq q$, almost every choice of distinct positive
bandwidths gives $\operatorname{rank}R=q$.

**Proof.** The common covariance is positive definite, and the variance
scalings are nonsingular. Left multiplication by $Z^{\mathsf T}$ preserves
the smaller of the column-space dimension and $M$ almost surely. Indeed
the noise gives $Z$ a density, and one can choose a projection onto a
maximal independent subset. A corresponding nonzero minor therefore
vanishes only on a set of measure zero.

For the second assertion consider the first $q$ rows and let
$t_u=uT+\delta$. Scale the bandwidths by a scalar $s$. From the Bessel
series,

$$
 J_0(2\pi s f_j t_u)=\sum_{m\geq0}
      \frac{(-\pi^2)^m s^{2m}}{(m!)^2}t_u^{2m}f_j^{2m}.
$$

Terms with repeated powers vanish from the determinant. Its first possible
nonzero power is $s^{q(q-1)}$. Its coefficient is

$$
 \left[\prod_{m=0}^{q-1}\frac{(-\pi^2)^m}{(m!)^2}\right]
 \det[t_u^{2m}]_{u,m}\,\det[f_j^{2m}]_{m,j}.
$$

Both Vandermonde factors are nonzero for distinct squared arguments.
The minor is thus a nonzero real analytic function of the bandwidths.
Its zero set has measure zero. This is a generic statement and makes no
promise at each quantized speed combination.

The whitened targets $C^{-1/2}R$ give a useful conditioning check.
Normalize each column to unit norm and take the smallest over the largest
singular value, assigning zero when $H<q$. At nearly equal bandwidths the
columns may be very poorly conditioned despite full algebraic rank. Rank
alone also does not distinguish a joint mixture filter from a bank of
different user-specific filters.

## Penalty for omitting co-pilot spectra

Let $C_k^{\mathrm{own}}=\eta I+(1-\eta)T_k$. This replaces every source's
correlation with the desired user's correlation, retaining the correct
pilot noise fraction. Set $w_k=C^{-1}r_k$ and
$b_k=(C_k^{\mathrm{own}})^{-1}r_k$. For any real coefficient vector $b$,
the normalized per-antenna error for user $k$ is

$$
 e_k(b)=1+\alpha_k(b^{\mathsf T}Cb-2b^{\mathsf T}r_k).
$$

Define $d_k=\sum_{j\ne k}\alpha_j(T_j-T_k)b_k$. Direct subtraction yields

$$
 C(b_k-w_k)=d_k,\qquad
 e_k(b_k)-e_k(w_k)=\alpha_k d_k^{\mathsf T} C^{-1}d_k\geq0 .
$$

The penalty is zero exactly when the weighted residual vanishes.
Pairwise spectral differences can cancel. The bound
$\alpha_k\|d_k\|^2/\eta$ follows from $C\succeq\eta I$.
This identity applies under the stated stationary model. The simulation
has moving gains, measured displacements, a finite set of propagation waves
and a small noise floor. Quantization, CSI exchange, precoding and queues
follow prediction. Hence a smaller analytic error alone does not imply
higher delivered throughput.

## Reproduce both checks

Run the development diagnostic in [WCL_RUN.md](WCL_RUN.md) first. Then run

```powershell
$py = ".venv/Scripts/python.exe"
$d = "analysis_outputs/wcl-v2"
& $py scripts/wcl_host.py wcl_geometry --measurements "$d/mechanisms" --output "$d/geometry"
```

Omit `--measurements` for the analytical grid alone. The script checks both
error formulas with equal and unequal received powers, four noise fractions
and four history lengths. The grid is a deterministic illustration.
The optional empirical component verifies the recorded per-window NMSE arrays
for twelve development layouts and excludes their first 200 ms. It reports
paired differences and marginal intervals from 50,000 layout resamples.
The samples compare predicted channels with channels at the midpoint before
the random transmitter phase error. They are separate from the registered
throughput comparisons.

## How much predicted signal survives interference nulling?

Rank alone does not answer this question. Consider a stationary AP with
$M$ antennas and a single group of $q$ users. Assume jointly proper complex
Gaussian channels with the correlations above. The experiment below has
no fronthaul, power control or scheduling. It uses only the co-pilots,
before quantization, and the exact model statistics.

Let $C=LL^{\mathsf T}$, $A=L^{-1}R\operatorname{diag}(\beta_j)/\sqrt D$
and $G=A^{\mathsf T}A$. Each row of the prediction matrix has covariance
$G$ and the rows are independent. Let $A_{-k}$ omit column $k$.
Write $P_{-k}$ for the projector onto the orthogonal complement of the
other predicted channel vectors at the AP. Define

$$
 J_k=\max_{\|u\|\le1,\ \widehat F_{-k}^H u=0}|\hat h_k^H u|^2
     =\|P_{-k}\hat h_k\|^2,\qquad
 s_k=\min_c\|A_k-A_{-k}c\|^2.
$$

Only the other estimated channels sharing the pilot are nulled. Their
true channels still contain individual estimation errors. The unnormalized
regularized leakage quotient, restricted to these interferers, has peak
$\hat h_k^H(\lambda I+\widehat F_{-k} W\widehat F_{-k}^H)^{-1}\hat h_k$ for a
positive definite weight matrix $W$. Multiplying that peak by $\lambda$
and letting $\lambda$ decrease to zero gives $J_k$ by spectral decomposition.

**Finite-array law.** The exact expected signal power is

$$
 \mathbb E[J_k]=(M-\operatorname{rank} A_{-k})_+\,s_k.
$$

Indeed, Gaussian regression represents the desired estimate as a linear
combination of the other estimates plus independent proper noise with
per-antenna variance $s_k$. The projection removes the combination.
The rank calculation above gives the residual dimension. When $s_k>0$
and the dimension $d$ is positive, $J_k/s_k$ has a unit-scale gamma law
of shape $d$. For a unit beam maximizing $J_k$ in this subspace, the
expected actual target power is $\mathbb E[J_k]+\beta_k-G_{kk}$. The
expected leakage at each other pilot user $j$ is $\beta_j-G_{jj}$,
since the Gaussian prediction errors are independent of all estimates.
If the projected estimate is zero, choose a unit beam in the null space
as a function of the estimates. When $d=0$ the only feasible beam is zero.

For full column rank $s_k=1/(G^{-1})_{kk}$. With more past pilots the
matrix $G$ increases in positive semidefinite order, since any scalar
combination of target channels can still be estimated from the old history.
Equivalently, its minimum prediction error cannot increase. The minimized
quadratic form defining $s_k$ therefore cannot decrease. If the other
columns already have full rank, $d$ stays fixed. This argument is for a
matched, stationary linear predictor. It does not apply to misspecified
filters or to the full downlink with all interferers.

### Nearby Doppler bandwidths

Fix $f_0>0$ and write $f_i=f_0(1+\epsilon t_i)$ for fixed distinct offsets
$t_i$. Assume $q\ge2$ and $M,H\ge q$. Put $r(f)=[J_0(2\pi f(uT+\delta))]_u$.
Define

$$
 a_j=L(0)^{-1}\frac{f_0^j}{j!}\frac{d^j r}{df^j}(f_0),\qquad
 \rho=\min_c\|a_{q-1}-[a_0,\ldots,a_{q-2}]c\|^2 .
$$

If $a_0,\ldots,a_{q-1}$ are independent, the leading term is

$$
 \frac{\mathbb E[J_k]}{\beta_k} =
 (M-q+1)\frac{\beta_k}{D}\rho
 \left[\prod_{i\ne k}(t_k-t_i)^2\right]\epsilon^{2(q-1)}
 +o(\epsilon^{2(q-1)}).
$$

**Proof.** Before applying the common whitening matrix, interpolate the
column $r(f_k)$ from the other $q-1$ columns using the Lagrange weights at
$t_k$. Taylor terms through order $q-2$ cancel. The first residual is
$\epsilon^{q-1}\prod_{i\ne k}(t_k-t_i)$ times the order-$q-1$ Taylor
coefficient. Multiplying by $L(\epsilon)^{-1}$ replaces this coefficient
by $a_{q-1}$ up to a vanishing error. This interpolant lies in the
competing span even when the powers differ, since their nonzero column
scalings can be absorbed into the coefficients. The competing span
converges to that of $a_0,\ldots,a_{q-2}$. To see this, form successive
divided differences on its $q-1$ distinct nodes and divide the $j$th
difference in the offset variable by $\epsilon^j$. These operations are
invertible for nonzero spread and the resulting columns approach the
stated independent limits. Orthogonal projection, squaring and the
finite-array law give the formula.

For three pilot users this gives **fourth-order decay** near a shared
bandwidth. The expansion is local. Its coefficient depends on history,
carrier frequency, noise and power imbalance. Full algebraic rank at every
small positive spread is compatible with negligible useful power. In
particular, equal speeds in the common-spectrum model provide prediction
gain but cannot separate the users through this effect.

### Numerical verification

Run the independent check from the repository root.

```powershell
.venv/Scripts/python.exe scripts/wcl_nulling.py --output analysis_outputs/wcl-v2/nulling
```

The script restricts its own Windows process to the P cores and uses one
numerical thread. It evaluates a deterministic grid and independently
generates Gaussian channel paths, pilot sums and additive noise for eight
settings. It projects the predicted channel at every draw and compares
the measured predicted, actual and residual leakage powers to their
analytical means. It uses relative SVD tolerances, so unresolved singular
values should be interpreted with care. The output records the seed,
source hashes and sampling errors. These calculations do not access
training, validation or evaluation layouts.

For example, with four antennas, three equal-power co-pilots, a 3% pilot
noise fraction and 64 taps, consider speeds $24(1-\epsilon),24,24(1+\epsilon)$
in m/s. The ratio $\mathbb E[J_2]/(M G_{22})$ is about 1.34% at
$\epsilon=0.01$ and 28.00% at $\epsilon=0.25$. This is a ratio of two
expected predicted signal powers. It is neither throughput nor a statement
that hard nulling is preferable to regularized interference suppression.

## Optional single-thread CPU replay

The mixture covariance is real, symmetric and Toeplitz. Its first column and
three shifted correlation vectors suffice. The optional C implementation
recursively borders the system using one reflection coefficient and one
innovation variance for all three right-hand sides. This reduces the
per-group solve from cubic to quadratic work in $H$, with linear scratch
space. The filter applies the three sets of weights to all four antennas
in one traversal. On speed updates and the shared-spectrum path, the
reference processor remains active.

With GCC available and the graph demo weights installed, run

```powershell
& $py scripts/wcl_host.py wcl_native_replay --output "$d/native-replay" --steps 500
```

This builds two local C files into a new output directory. Use the original
source to rebuild for a new host. The benchmark alternates backend order
on six mixed-speed development cases and saves all arrays and timings.
The reduced process time does not enter the radio model. This is an
engineering check on one CPU, and the registered throughput study uses
NumPy throughout. The replay reports every numerical difference and
stops if any action, satisfaction count or side traffic total changes,
or if the documented numerical checks in `scripts/wcl_native_replay.py` fail.
Other compilers or almost tied decisions can change this outcome.
