"""
This code is built on top of:
    Copyright : MengceZheng
    URL : https://github.com/MengceZheng/GCPRSA/blob/main/attack.py

Theoretical framework
─────────────────────────────────────────────────────────────────────────────
Key equation : e*d - v * psi_{a,b,c}(N) = w   <=>   v*psi + w = 0 (mod e),  w ANY integer constant



psi_{a,b,c}(N) = (ap^2+bp+c)(aq^2+bq+c) = A*(p+q)^2 + B*(p+q) + C   with
    A = a*c
    B = a*b*N + b*c
    C = a^2*N^2 + (b^2 - 2*a*c)*N + c^2
Unknowns : x = v ,  y = p+q .

─── CASE 1 : A != 0 and gcd(A, e) = 1  (A invertible mod e) ─────────────────
    x*y^2 + x*(A'*y + B') + gamma = 0 (mod e)
        A' = A^{-1}*B ,  B' = A^{-1}*C ,  gamma = A^{-1}*w      (mod e)
    Linearisation  z = x*y^2 :      P(x,y,z) = z + A'*x*y + B'*x + gamma
    Shifts  x^l * y^r * P^k * e^{s-k}   for
        E1 = {(k,l,r) | r in {0,1}, k=0..s, l=0..s-k}
        E2 = {(k,l,r) | r=2..floor(tau*s), k=0..s, l=0}
    eps1 = log_N(32*mu),  eps2 = log_N(sqrt(mu)+1)
    X = N^{alpha+delta-2+eps1},  Y = N^{1/2+eps2},  Z = N^{alpha+delta-1+eps1+2*eps2}
    Conditions :
        delta < min(1 - eps1 - 2*eps2 ,  2 - eps1 - sqrt(alpha*(1+2*eps2)))
        alpha < (2-eps1)^2 / (1+2*eps2)

─── CASE 2 : A = 0 (a = 0 or c = 0) and gcd(B, e) = 1  (B invertible mod e) ─
    x*y + x*B' + gamma' = 0 (mod e)
        B' = B^{-1}*C ,  gamma' = B^{-1}*w                       (mod e)
    Linearisation  z = x*y :        P(x,z) = z + B'*x + gamma'
    Shifts  x^l * y^r * P^k * e^{s-k}   for
        F1 = {(k,l,r) | r=0,        k=0..s, l=0..s-k}
        F2 = {(k,l,r) | r=1..floor(tau*s), k=0..s, l=0}
    eps1 = log_N(8*sqrt(mu)),  eps2 = log_N(sqrt(mu)+1)
    X = N^{alpha+delta-1+eps1},  Y = N^{1/2+eps2},  Z = N^{alpha+delta-1/2+eps1+eps2}
    Conditions :
        delta < min(1/2 - eps1 - eps2,
                    (7+2*eps2)/6 - (1/3)*sqrt((1+2*eps2)*(1+2*eps2+6*alpha)) - eps1)
        alpha < ((7+2*eps2-6*eps1)^2 - 4*(1+2*eps2)^2) / (24*(1+2*eps2))



Triangularity (independent of the size of A, B, C, A', B', gamma)
─────────────────────────────────────────────────────────────────────────────
  * P is monic in z, so the shift (k,l,r) has the monomial  x^l y^r z^k  with
    coefficient exactly  e^{s-k}  (it is the ONLY term of the expansion that
    produces this monomial after the reduction  x*y^u -> z).
  * Every other monomial of the shift is the leading monomial of a shift that
    comes EARLIER in the row order  (E1 sorted lexicographically by (k,l,r),
    then E2 sorted by (k,r)  /  F1 by (k,l), then F2 by (k,r)).
  * Case 2 : every monomial is the leading monomial of a shift -> square,
    lower-triangular lattice.
  * Case 1 : the constant term gamma creates monomials y^r' z^k' (r'>=2,
    k' < floor(r'/tau)) that are the leading monomial of NO shift. They are
    kept as extra columns placed AFTER the square triangular block
    (lattice = [ T | O ], T lower triangular, rows < columns).
create_lattice() checks all of this at run time and returns the diagonal.

Recovery:
    y0 = p+q found as root of the polynomials.
    Solve X^2 - y0*X + N = 0  =>  p, q = (y0 +/- sqrt(y0^2 - 4N)) / 2
─────────────────────────────────────────────────────────────────────────────
"""
import time


# ═══════════════════════════════════════════════════════════════════════════
#  PSI COEFFICIENTS
# ═══════════════════════════════════════════════════════════════════════════

def psi_coefficients(N, a_coef, b_coef, c_coef):
    """
    Return (A, B, C) for  psi_{a,b,c}(N) = A*(p+q)^2 + B*(p+q) + C.
    Computable from (N, a, b, c) alone — no p or q needed.
        A = a*c
        B = a*b*N + b*c
        C = a^2*N^2 + (b^2 - 2*a*c)*N + c^2
    """
    a, b, c = Integer(a_coef), Integer(b_coef), Integer(c_coef)
    A = a * c
    B = a * b * N + b * c
    C = a^2 * N^2 + (b^2 - 2*a*c) * N + c^2
    return A, B, C


# ═══════════════════════════════════════════════════════════════════════════
#  CASE SELECTION  (A invertible mod e  /  A = 0 and B invertible mod e)
# ═══════════════════════════════════════════════════════════════════════════

def select_case(A, B, e):
    """
    Return the case of the attack:
        1 : A != 0 and gcd(A, e) = 1      (A invertible mod e)
        2 : A  = 0 and gcd(B, e) = 1      (B invertible mod e)
    Raise ValueError when the required coefficient is not invertible mod e.
    """
    e = Integer(e)
    if A != 0:
        g = gcd(A, e)
        if g != 1:
            raise ValueError(f"A = {A} is not invertible mod e (gcd = {g}).")
        return 1
    if B == 0:
        raise ValueError("A = 0 and B = 0 : psi does not depend on p+q.")
    g = gcd(B, e)
    if g != 1:
        raise ValueError(f"B is not invertible mod e (gcd = {g}).")
    return 2


def normalised_coefficients(case, A, B, C, e, w=1):
    """
    Case 1 : (A', B', gamma)  = (A^{-1}B, A^{-1}C, A^{-1}w)  mod e
    Case 2 : (0 , B', gamma') = (0, B^{-1}C, B^{-1}w)        mod e
    """
    e = Integer(e)
    if case == 1:
        Ainv = inverse_mod(A, e)
        return (Ainv * B) % e, (Ainv * C) % e, (Ainv * w) % e
    Binv = inverse_mod(B, e)
    return Integer(0), (Binv * C) % e, (Binv * w) % e


# ═══════════════════════════════════════════════════════════════════════════
#  THEORETICAL CONDITIONS CHECK
# ═══════════════════════════════════════════════════════════════════════════

def attack_exponents(N, e, delta, mu, case):
    """
    Return (alpha, eps1, eps2, X_exp, Y_exp, Z_exp) so that
        X = N^X_exp ,  Y = N^Y_exp ,  Z = N^Z_exp .
    """
    RF  = RealField(200)
    lN  = RF(N).log()
    alpha = RF(e).log() / lN
    mu_ = RF(mu)
    eps2 = (mu_.sqrt() + 1).log() / lN
    d = RF(delta)
    if case == 1:
        eps1  = (32 * mu_).log() / lN
        X_exp = alpha + d - 2 + eps1
        Y_exp = RF(1) / 2 + eps2
        Z_exp = alpha + d - 1 + eps1 + 2*eps2
    else:
        eps1  = (8 * mu_.sqrt()).log() / lN
        X_exp = alpha + d - 1 + eps1
        Y_exp = RF(1) / 2 + eps2
        Z_exp = alpha + d - RF(1)/2 + eps1 + eps2
    return alpha, eps1, eps2, X_exp, Y_exp, Z_exp


def psi_lower_bound(N, A, B, C, mu):
    """
    Rigorous lower bound of psi(y) = A*y^2 + B*y + C on the admissible range
    of y = p+q :   2*sqrt(N) <= y <= (1+mu)*sqrt(N/mu)   (q < p < mu*q).
    Computable from (N, a, b, c, mu) only.  Min over the endpoints and over
    the vertex of the parabola when it lies inside the range.
    """
    RF = RealField(200)
    y_lo = Integer(floor(2 * RF(N).sqrt()))
    y_hi = Integer(ceil((1 + RF(mu)) * (RF(N) / RF(mu)).sqrt())) + 1
    cands = [y_lo, y_hi]
    if A > 0:
        yv = Integer(round(RF(-B) / (2 * RF(A))))
        if y_lo < yv < y_hi:
            cands.append(yv)
    return min(A * y^2 + B * y + C for y in cands)


def tight_X(N, e, delta, A, B, C, mu, w):
    """
    Rigorous bound on v = (e*d - w)/psi  with d < N^delta :
        v <= (e * N^delta + |w|) / min(psi).
    When A or B is large, psi ~ N^(2+kappa) and e ~ psi, so this is ~ N^delta,
    whereas the generic N^(alpha+delta-2+eps1) would be N^(kappa) too large.
    """
    RF = RealField(200)
    pmin = psi_lower_bound(N, A, B, C, mu)
    if pmin <= 0:
        return None
    dmax = Integer(ceil(N ^ RF(delta)))
    return (Integer(e) * dmax + abs(Integer(w))) // pmin + 1


def check_conditions(N, e, delta, mu, case):
    """
    Check the theoretical conditions for the attack to succeed.

    :param case : 1 (A invertible) or 2 (A = 0, B invertible)
    :return: (all_ok, alpha, eps1, eps2)
    """
    RF = RealField(200)
    alpha, eps1, eps2, _, _, _ = attack_exponents(N, e, delta, mu, case)
    d = RF(delta)

    if case == 1:
        C1 = 1 - eps1 - 2*eps2
        C2 = 2 - eps1 - (alpha * (1 + 2*eps2)).sqrt()
        Ca = (2 - eps1)^2 / (1 + 2*eps2)
        txt1 = "1 - eps1 - 2*eps2"
        txt2 = "2 - eps1 - sqrt(alpha*(1+2*eps2))"
        txta = "(2-eps1)^2 / (1+2*eps2)"
        epsname = "log_N(32*mu)"
    else:
        C1 = RF(1)/2 - eps1 - eps2
        C2 = ((7 + 2*eps2)/6
              - ((1 + 2*eps2) * (1 + 2*eps2 + 6*alpha)).sqrt() / 3 - eps1)
        Ca = ((7 + 2*eps2 - 6*eps1)^2 - 4*(1 + 2*eps2)^2) \
             / (24 * (1 + 2*eps2))
        txt1 = "1/2 - eps1 - eps2"
        txt2 = "(7+2eps2)/6 - sqrt((1+2eps2)(1+2eps2+6alpha))/3 - eps1"
        txta = "((7+2eps2-6eps1)^2 - 4(1+2eps2)^2) / (24(1+2eps2))"
        epsname = "log_N(8*sqrt(mu))"

    ok1, ok2, oka = bool(d < C1), bool(d < C2), bool(alpha < Ca)

    print("=" * 62)
    print(f"Theoretical conditions  (case {case} : "
          f"{'A invertible mod e' if case == 1 else 'A = 0, B invertible mod e'})")
    print(f"  alpha = log_N(e)          = {float(alpha):.4f}")
    print(f"  eps1  = {epsname:<17} = {float(eps1):.4f}")
    print(f"  eps2  = log_N(sqrt(mu)+1) = {float(eps2):.4f}")
    print(f"  delta                     = {float(d):.4f}")
    print()
    print(f"  (C1) delta < {txt1} = {float(C1):.4f}")
    print(f"       {float(d):.4f} < {float(C1):.4f}  ->  {'OK' if ok1 else 'VIOLATED'}")
    print(f"  (C2) delta < {txt2}")
    print(f"       {float(d):.4f} < {float(C2):.4f}  ->  {'OK' if ok2 else 'VIOLATED'}")
    print(f"  (C3) alpha < {txta}")
    print(f"       {float(alpha):.4f} < {float(Ca):.4f}  ->  {'OK' if oka else 'VIOLATED'}")
    print()
    all_ok = ok1 and ok2 and oka
    print("  All conditions satisfied." if all_ok
          else "  WARNING: condition(s) not satisfied — attack may fail.")
    print("=" * 62)
    return all_ok, alpha, eps1, eps2


# ═══════════════════════════════════════════════════════════════════════════
#  SHIFT POLYNOMIALS  (linearisation + ordered index sets)
# ═══════════════════════════════════════════════════════════════════════════

def _exps(poly):
    """{(i, j, l): coeff} of a polynomial in ZZ[x,y,z]  (x^i y^j z^l)."""
    return {(int(ex[0]), int(ex[1]), int(ex[2])): ZZ(c)
            for ex, c in poly.dict().items()}


def linearize(pr, poly, u):
    """
    Normal form of poly in ZZ[x,y,z] modulo the relation  z = x*y^u :
        x^i y^j z^l  ->  x^{i-q} y^{j-u*q} z^{l+q},   q = min(i, j // u).
    (u = 2 : case 1,  z = x*y^2 ;   u = 1 : case 2,  z = x*y.)
    The reduction is exact over ZZ because the relation is monic.
    """
    out = {}
    for (i, j, l), c in _exps(poly).items():
        q = min(i, j // u)
        key = (i - q, j - u*q, l + q)
        out[key] = out.get(key, 0) + c
    return pr({k: v for k, v in out.items() if v != 0})


def exact_tau(tau):
    """
    tau as an EXACT rational.  QQ(0.3) is the binary fraction
    5404319552844595/2^54 (< 3/10), which makes floor(3/tau) = 9 instead of 10.
    Floats are therefore converted with nearby_rational(1e-9) (0.3 -> 3/10).
    """
    try:
        tq = QQ(tau) if not isinstance(tau, float) else \
            RR(tau).nearby_rational(max_error=RR(10)^-9)
    except TypeError:
        tq = RR(tau).nearby_rational(max_error=RR(10)^-9)
    if tq <= 0:
        raise ValueError("tau must be > 0")
    return tq


def index_sets(case, s, tau):
    """
    Ordered index sets of the shifts (k, l, r)  <->  x^l * y^r * P^k * e^{s-k}.

    ORDER (guarantees triangularity) : first set 1, then set 2, each one in
    increasing lexicographic order of (k, l, r).

    Case 1 : E1 = {r in {0,1},           k=0..s,             l=0..s-k}
             E2 = {r=2..floor(tau*s),    k=floor(r/tau)..s,  l=0}
    Case 2 : F1 = {r=0,                  k=0..s,             l=0..s-k}
             F2 = {r=1..floor(tau*s),    k=0..s,             l=0}
    tau = 1 (default) : E2/F2 use r up to s, k >= r  (= the base code's
    floor(j/tau) with its fixed tau=1).  tau -> 0 : fewer, cheaper extra
    shifts, but more rows with no pivot (see create_lattice's docstring).

    k_min(r) = floor(r/tau) is the correct "x-shift" condition of the base
    code -- it, and NOT "floor(s/t)*r" with t = tau*s, is the one that must
    scale with tau : floor(s/t)*r = floor(1/tau)*r only equals floor(r/tau)
    when 1/tau is an integer, and otherwise under/over-counts the shifts.

    Square block is lower-triangular for EVERY tau > 0 (checked at run time
    by create_lattice).  E2/F2 is empty iff floor(tau*s) < 2 (case 1) / < 1
    (case 2) -- that degenerate case is trivially square, not a sign that
    the general construction is broken.
    """
    tq = exact_tau(tau)
    rmax = floor(tq * s)
    if case == 1:
        set1 = [(k, l, r) for k in range(s + 1)
                           for l in range(s - k + 1) for r in (0, 1)]
        set2 = [(k, 0, r) for r in range(2, rmax + 1)
                          for k in range(s + 1)]
        names = ("E1", "E2")
    else:
        set1 = [(k, l, 0) for k in range(s + 1) for l in range(s - k + 1)]
        set2 = [(k, 0, r) for r in range(1, rmax + 1) for k in range(s + 1)]
        names = ("F1", "F2")
    set1.sort()
    set2.sort()
    return [(names[0], idx) for idx in set1] + [(names[1], idx) for idx in set2]


def lattice_shape(case, s, tau):
    """
    (rows, cols, extra) for (s, tau) : extra = number of columns without
    diagonal value (0 <=> square triangular lattice).  Independent of A, B, C, e.
    """
    pr.<x, y, z> = ZZ[]
    sh = build_shifts(pr, case, Integer(1000003), s, tau,
                      12345, 54321, 99991, [3, 5, 7])
    _, _, info = create_lattice(pr, sh, [3, 5, 7], verbose=False)
    return info['nrows'], info['ncols'], info['ncols'] - info['nrows']


def build_shifts(pr, case, e, s, tau, Ap, Bp, gam, bounds):
    """
    Build the ordered list of shifts.  Each entry is a dict with
        'set'   : 'E1','E2' (case 1) / 'F1','F2' (case 2)
        'idx'   : (k, l, r)
        'poly'  : the linearised shift in ZZ[x,y,z]
        'lead'  : exponents (i,j,l) of its leading monomial  x^l y^r z^k
        'pivot' : expected diagonal value  e^{s-k} * X^l Y^r Z^k
    """
    x, y, z = pr.gens()
    X, Y, Z = bounds
    e = Integer(e)

    if case == 1:
        P = z + Ap*x*y + Bp*x + gam            # z = x*y^2
        u = 2
    else:
        P = z + Bp*x + gam                     # z = x*y
        u = 1

    Pk = [pr(1)]
    for _ in range(s):
        Pk.append(Pk[-1] * P)

    shifts = []
    for name, (k, l, r) in index_sets(case, s, tau):
        g = linearize(pr, e^(s - k) * x^l * y^r * Pk[k], u)
        shifts.append({
            'set'  : name,
            'idx'  : (k, l, r),
            'poly' : g,
            'lead' : (l, r, k),
            'pivot': e^(s - k) * X^l * Y^r * Z^k,
        })
    return shifts


# ═══════════════════════════════════════════════════════════════════════════
#  LATTICE HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def create_lattice(pr, shifts, bounds, verbose=True, show_matrix=True):
    """
    Creates the Coppersmith lattice from an ORDERED list of shifts
    (see build_shifts).  Rows keep the order of `shifts`.

    Columns : [ pivot monomials, in the row order | extra monomials ]
      - column i < nrows is the leading monomial of row i  -> L[i,i] is the
        diagonal value (= e^{s-k} X^l Y^r Z^k, checked);
      - extra columns = monomials that are the leading monomial of no shift
        (they exist only in case 1, because of the constant term gamma).

    The function CHECKS that the square block is lower triangular.

    :return: L, monomials, info
        info['diag_values']      diagonal values L[i,i]
        info['diag_monomials']   monomial of each diagonal entry
        info['diag_labels']      (set, (k,l,r)) of each row
        info['extra_monomials']  columns without diagonal value
        info['extra_cols']       their column indices
        info['triangular']       True if the check succeeded
        info['log2_diag_prod']   log2 of the product of diagonal values
    """
    gens = pr.gens()
    nrows = len(shifts)

    pivot_exps = [sh['lead'] for sh in shifts]
    assert len(set(pivot_exps)) == nrows, "Two shifts share a leading monomial."

    polys = [_exps(sh['poly']) for sh in shifts]
    all_exps = set()
    for d in polys:
        all_exps.update(d.keys())

    missing = [ex for ex in pivot_exps if ex not in all_exps]
    assert not missing, "A leading monomial does not appear in its shift."

    extra_exps = sorted(all_exps - set(pivot_exps),
                        key=lambda m: (m[2], m[1], m[0]))     # by z, y, x
    col_exps = pivot_exps + extra_exps
    colidx = {ex: j for j, ex in enumerate(col_exps)}
    ncols = len(col_exps)

    X, Y, Z = bounds
    L = matrix(ZZ, nrows, ncols)
    for row, d in enumerate(polys):
        for ex, c in d.items():
            L[row, colidx[ex]] = c * X^ex[0] * Y^ex[1] * Z^ex[2]

    monomials = [gens[0]^i * gens[1]^j * gens[2]^l for (i, j, l) in col_exps]

    # ── triangularity + diagonal checks ───────────────────────────────────
    triangular = True
    bad = []
    for row in range(nrows):
        if L[row, row] != shifts[row]['pivot']:
            raise AssertionError(
                f"Diagonal value of row {row} {shifts[row]['set']}"
                f"{shifts[row]['idx']} is not e^(s-k)*X^l*Y^r*Z^k.")
        for col in range(row + 1, nrows):
            if L[row, col] != 0:
                triangular = False
                bad.append((row, col))
    if not triangular:
        raise AssertionError(f"Matrix NOT triangular, offending entries: {bad[:10]}")

    diag_values   = [L[i, i] for i in range(nrows)]
    diag_monos    = monomials[:nrows]
    diag_labels   = [(sh['set'], sh['idx']) for sh in shifts]
    extra_cols    = list(range(nrows, ncols))
    extra_monos   = monomials[nrows:]
    log2_diag     = sum(RR(v).log2() for v in diag_values)

    info = dict(diag_values=diag_values, diag_monomials=diag_monos,
                diag_labels=diag_labels, extra_monomials=extra_monos,
                extra_cols=extra_cols, triangular=triangular,
                log2_diag_prod=log2_diag, nrows=nrows, ncols=ncols)

    if verbose:
        _display(L, monomials, info, show_matrix)

    return L, monomials, info


def _display(L, monomials, info, show_matrix=True):
    nrows, ncols = info['nrows'], info['ncols']
    print(f"\n  Lattice structure ({nrows} x {ncols}) : "
          f"{nrows} diagonal columns + {ncols - nrows} extra column(s)")
    print(f"  Square block lower-triangular : {info['triangular']}")

    if show_matrix:
        print("   D = diagonal (pivot), * = non-zero, . = zero, "
              "o = extra column (no diagonal)")
        print("       ", end="")
        for j in range(ncols):
            print(f"{j:>3}", end="")
        print()
        print("       ", end="")
        for j in range(ncols):
            print(f"{('o' if j >= nrows else '|'):>3}", end="")
        print()
        print("       " + "---" * ncols)
        for i in range(nrows):
            print(f"  {i:>3} | ", end="")
            for j in range(ncols):
                if i == j:
                    print(f"{'D':>3}", end="")
                elif L[i, j] != 0:
                    print(f"{'*':>3}", end="")
                else:
                    print(f"{'.':>3}", end="")
            print()

    print("\n  Column legend (monomial of every column) :")
    for j, mon in enumerate(monomials):
        tag = "diagonal" if j < nrows else "extra"
        print(f"    col {j:>3} : {str(mon):<14} ({tag})")

    print("\n  Diagonal table  "
          "(row : shift -> diagonal value x^l*y^r*z^k*e^(s-k)) :")
    s_val = max(idx[0] for _, idx in info['diag_labels'])   # k always reaches s
    for i in range(nrows):
        name, idx = info['diag_labels'][i]
        k, l, r = idx
        mono = str(info['diag_monomials'][i])
        exp_e = s_val - k
        if exp_e == 0:
            formula = mono
        elif mono == "1":
            formula = f"e^{exp_e}"
        else:
            formula = f"{mono}*e^{exp_e}"
        print(f"    row {i:>3} : {name}{idx}  ->  {formula}")


def reconstruct_polynomials(B, f, modulus, monomials, bounds,
                            preprocess_polynomial=lambda x: x,
                            divide_gcd=False):
    """
    Reconstructs polynomials from the LLL-reduced lattice basis.
    """
    divide_original = f is not None
    polynomials = []

    for row in range(B.nrows()):
        polynomial = 0
        for col, monomial in enumerate(monomials):
            if B[row, col] == 0:
                continue
            assert B[row, col] % monomial(*bounds) == 0, \
                f"Divisibility assertion failed at row={row}, col={col}"
            polynomial += B[row, col] * monomial // monomial(*bounds)

        polynomial = preprocess_polynomial(polynomial)

        if divide_original and polynomial % f == 0:
            polynomial //= f

        if divide_gcd:
            for i in range(len(polynomials)):
                g = gcd(polynomial, polynomials[i])
                if g != 1 and g.is_constant():
                    polynomial //= g
                    polynomials[i] //= g

        if polynomial.is_constant():
            continue

        polynomials.append(polynomial)

    return polynomials


# ───────────────────────────── root finders ─────────────────────────────────

def find_roots_univariate(x, polynomial):
    """Yields all non-zero integer roots of a univariate polynomial."""
    if polynomial.is_constant():
        return
    for root in polynomial.roots(multiplicities=False):
        if root != 0:
            yield {x: int(root)}


def find_roots_gcd(pr, polynomials):
    """
    Yields roots via pairwise GCDs (works for exactly 2 unknowns).
    """
    if pr.ngens() != 2:
        return
    x, y = pr.gens()
    for i in range(len(polynomials)):
        for j in range(i):
            g = gcd(polynomials[i], polynomials[j])
            if (g.degree() == 1
                    and g.nvariables() == 2
                    and g.constant_coefficient() == 0):
                a = int(g.monomial_coefficient(x))
                b = int(g.monomial_coefficient(y))
                yield {x:  b, y:  a}
                yield {x: -b, y:  a}


def find_roots_groebner(pr, polynomials):
    """Yields roots via Gröbner bases (lex order for elimination)."""
    gens = pr.gens()
    s = Sequence(polynomials, pr.change_ring(QQ, order="lex"))
    while len(s) > 0:
        G = s.groebner_basis()
        if len(G) == len(gens):
            roots = {}
            for polynomial in G:
                vars_ = polynomial.variables()
                if len(vars_) == 1:
                    for root in find_roots_univariate(
                            vars_[0],
                            polynomial.univariate_polynomial()):
                        roots |= root

            if len(roots) == pr.ngens():
                yield roots
                return

            G = Sequence(s, pr.change_ring(ZZ, order="lex")).groebner_basis()
            vars_ = tuple(var(str(g)) for g in gens)
            for sol in solve(
                    [poly(*vars_) for poly in G],
                    vars_, solution_dict=True):
                found = False
                roots = {}
                for i, v in enumerate(vars_):
                    sv = sol[v]
                    if sv.is_constant():
                        if not sv.is_zero():
                            found = True
                        roots[gens[i]] = (int(sv) if sv.is_integer()
                                          else int(sv) + 1)
                    else:
                        roots[gens[i]] = 0
                if found:
                    yield roots
                    return
            return
        else:
            s.pop()


def find_roots_resultants(gens, polynomials):
    """Yields roots by recursive resultant elimination."""
    if len(polynomials) == 0:
        return
    if len(gens) == 1:
        if polynomials[0].is_univariate():
            yield from find_roots_univariate(
                gens[0], polynomials[0].univariate_polynomial())
    else:
        resultants = [
            polynomials[0].resultant(polynomials[i], gens[0])
            for i in range(1, len(gens))
        ]
        for roots in find_roots_resultants(gens[1:], resultants):
            for poly in polynomials:
                poly = poly.subs(roots)
                if poly.is_univariate():
                    for root in find_roots_univariate(
                            gens[0], poly.univariate_polynomial()):
                        yield roots | root


def find_roots_variety(pr, polynomials):
    """Yields roots via the Sage variety (triangular decomposition)."""
    s = Sequence([], pr.change_ring(QQ))
    poly_number = int(len(polynomials) * 0.55)
    for i in range(poly_number):
        s.append(polynomials[i])
    I   = s.ideal()
    dim = I.dimension()
    if dim == 0:
        for roots in I.variety(ring=ZZ):
            yield {k: int(v) for k, v in roots.items()}
    elif dim == 1:
        yield I.groebner_basis()[0]


def find_roots(pr, polynomials, method="groebner"):
    """
    Dispatcher: yields all roots of the reconstructed polynomials.
    Always tries GCD first (catches roots the other methods may miss).
    """
    if pr.ngens() == 1:
        for poly in polynomials:
            yield from find_roots_univariate(pr.gen(), poly)
    else:
        yield from find_roots_gcd(pr, polynomials)
        if method == "groebner":
            yield from find_roots_groebner(pr, polynomials)
        elif method == "resultants":
            yield from find_roots_resultants(pr.gens(), polynomials)
        elif method == "variety":
            yield from find_roots_variety(pr, polynomials)


# ═══════════════════════════════════════════════════════════════════════════
#  CORE ATTACK
# ═══════════════════════════════════════════════════════════════════════════

def modular_bivariate(N, e, s, tau, delta, a_coef, b_coef, c_coef,
                      mu=2, w=1, roots_method="groebner",
                      verbose=True, show_matrix=True, bounds_mode="tight"):
    """
    Coppersmith lattice attack recovering y0 = p+q from (N, e) only.

    :param bounds_mode: "tight" (default) : X = (e*N^delta+|w|)/min(psi),
                        valid for ANY size of A, B, C ;
                        "paper" : X = N^(alpha+delta-2+eps1) (case 1) /
                        N^(alpha+delta-1+eps1) (case 2), only sharp for psi ~ N^2
                        (resp. psi ~ N).

    :param s, tau     : lattice parameters (tau > 0, rational/real)
    :param delta      : log_N(d),  d < N^delta
    :param a,b,c_coef : coefficients of psi_{a,b,c}
    :param mu         : imbalance  q < p < mu*q
    :param w          : constant of the key equation  v*psi + w = 0 (mod e)
    :return           : ((x0, y0) or None, info)  with x0 = v, y0 = p+q
    """
    # ── 1. Psi coefficients and case selection ────────────────────────────
    A, B, C = psi_coefficients(N, a_coef, b_coef, c_coef)
    case = select_case(A, B, e)
    print(f"  [psi]  A={A},  |B|={Integer(B).nbits()} bits,  "
          f"|C|={Integer(C).nbits()} bits")
    print(f"  [case] {case} : "
          + ("A != 0 invertible mod e   ->  z = x*y^2,  "
             "P = z + A'xy + B'x + gamma" if case == 1 else
             "A = 0, B invertible mod e   ->  z = x*y,  "
             "P = z + B'x + gamma'"))

    # ── 2. Theoretical conditions and bounds ──────────────────────────────
    alpha, eps1, eps2, X_exp, Y_exp, Z_exp = attack_exponents(
        N, e, delta, mu, case)
    Y = max(Integer(1), Integer(ceil(N ^ Y_exp)))
    X_t = tight_X(N, e, delta, A, B, C, mu, w) if bounds_mode == "tight" else None
    if X_t is not None:
        u = 2 if case == 1 else 1
        X = max(Integer(1), X_t)
        Z = max(Integer(1), X * Y^u)
        RF = RealField(200)
        lN = RF(N).log()
        X_exp = RF(X).log() / lN
        shift = 2 if case == 1 else 1
        # delta_eff such that X = N^(alpha + delta_eff - shift + eps1)
        delta_eff = X_exp - alpha + shift - eps1
        print(f"  [bounds] mode=tight : log_N(X) = {float(X_exp):.3f} "
              f"(paper formula would give "
              f"{float(attack_exponents(N, e, delta, mu, case)[3]):.3f}),"
              f"  delta_eff = {float(delta_eff):.3f}")
    else:
        X = max(Integer(1), Integer(ceil(N ^ X_exp)))
        Z = max(Integer(1), Integer(ceil(N ^ Z_exp)))
        delta_eff = delta
    all_ok, alpha, eps1, eps2 = check_conditions(N, e, delta_eff, mu, case)
    if not all_ok:
        print("  [WARNING] Proceeding despite violated condition(s).")
    print(f"  [bounds]  X = {X.nbits()} bits,  Y = {Y.nbits()} bits,  "
          f"Z = {Z.nbits()} bits   (v < X, p+q < Y)")

    # ── 3. Normalised equation modulo e ───────────────────────────────────
    Ap, Bp, gam = normalised_coefficients(case, A, B, C, e, w)
    if verbose:
        print(f"  [mod e]  A' = {'0' if case == 2 else str(Ap)[:18] + '...'},"
              f"  B' = {str(Bp)[:18]}...,  gamma = {str(gam)[:18]}...")

    # ── 4. Shifts, lattice, LLL ───────────────────────────────────────────
    pr.<x, y, z> = ZZ[]
    shifts = build_shifts(pr, case, e, s, tau, Ap, Bp, gam, [X, Y, Z])
    print(f"  [params]  s = {s}, tau = {tau} (= {exact_tau(tau)}),  "
          f"floor(tau*s) = {floor(exact_tau(tau) * s)}")
    print(f"  [lattice]  {len(shifts)} shifts "
          f"({sum(1 for sh in shifts if sh['set'][-1] == '1')} in set 1, "
          f"{sum(1 for sh in shifts if sh['set'][-1] == '2')} in set 2)")

    L, monomials, info = create_lattice(pr, shifts, [X, Y, Z],
                                        verbose=verbose,
                                        show_matrix=show_matrix)
    print(f"  [lattice]  {L.nrows()} x {L.ncols()}, running LLL...")
    L = L.LLL()

    # ── 5. Polynomial reconstruction ──────────────────────────────────────
    fr2.<x2, y2> = ZZ[]
    f2     = x2 * (A * y2^2 + B * y2 + C) + w          # true integer relation

    u = 2 if case == 1 else 1                           # z = x * y^u

    def back_substitute(p):
        if p in ZZ:
            return fr2(ZZ(p))
        return p(x2, y2, x2 * y2^u)

    polynomials = reconstruct_polynomials(
        L, f2, e^s, monomials, [X, Y, Z],
        preprocess_polynomial=back_substitute
    )

    print(f"  [roots]  {len(polynomials)} polynomials, "
          f"searching roots ({roots_method})...")

    if B == 0:
        print("  [INFO] B=0 detected : f is even in y. "
              "Both y0 and -y0 will be tested as roots.")

    # ── 6. Root finding ───────────────────────────────────────────────────
    for xy in find_roots(fr2, polynomials, method=roots_method):
        x0 = xy.get(x2, 0)
        y0 = xy.get(y2, 0)
        if x0 == 0 or y0 == 0:
            continue

        candidates = [y0, -y0] if B == 0 else [y0]

        for y_candidate in candidates:
            disc = Integer(y_candidate)^2 - 4*N
            if disc < 0:
                continue
            sq = isqrt(disc)
            if sq * sq == disc:
                p_test = (Integer(y_candidate) + sq) // 2
                q_test = (Integer(y_candidate) - sq) // 2
                if p_test * q_test == N and p_test > 1 and q_test > 1:
                    return (x0, y_candidate), info

    return None, info


# ═══════════════════════════════════════════════════════════════════════════
#  INSTANCE GENERATION
# ═══════════════════════════════════════════════════════════════════════════

def generate_instance(modulus_bit_length, delta, a_coef, b_coef, c_coef,
                      mu=2, w=1, max_attempts=500):
    """
    Generate (N, e) satisfying  e*u - v*psi_{a,b,c}(N) = 1
    with d = e^{-1} mod psi  of size ~ N^delta.

    Steps:
        1. Pick primes p, q with q < p < mu*q  ->  N = p*q
        2. Compute psi = (ap^2+bp+c)(aq^2+bq+c)
        3. Draw d uniformly in [N^{0.9*delta}, N^delta]
        4. Compute e = d^{-1} mod psi  (requires gcd(d, psi) = 1)
        5. Compute v = (e*d - 1) / psi  and check v < N^delta
        6. NEW : require A (if A != 0) or B (if A = 0) invertible mod e
        7. Return (N, e, p, q, v)
    """
    d_bit_length = ceil(modulus_bit_length * RR(delta))
    print(f"Generating {modulus_bit_length}-bit instance, "
          f"d ~ N^{float(delta):.3f} ({d_bit_length} bits), "
          f"mu={float(mu):.3f}, w={w}...")

    for attempt in range(max_attempts):
        set_random_seed(int(time.time()) + attempt)
        half = modulus_bit_length // 2

        q = random_prime(2^half - 1, lbound=2^(half - 1))
        p = random_prime(
            min(Integer(ceil(mu * q)) - 1, 2^half - 1),
            lbound=q + 1
        )
        if p <= q or p >= mu * q:
            continue

        N = p * q
        if N.nbits() != modulus_bit_length:
            continue

        psi = (Integer(a_coef)*p^2 + Integer(b_coef)*p + Integer(c_coef)) \
            * (Integer(a_coef)*q^2 + Integer(b_coef)*q + Integer(c_coef))

        if psi <= 0:
            continue

        d_min = Integer(floor(N ^ RR(delta * 0.9)))
        d_max = Integer(floor(N ^ RR(delta)))

        if d_min < 2 or d_min >= d_max:
            continue

        d_candidate = ZZ.random_element(d_min, d_max)

        if gcd(d_candidate, psi) != 1:
            continue

        # e*d = w + v*psi  <=>  e = w * d^{-1} mod psi   (w arbitrary)
        e_candidate = (Integer(w) * inverse_mod(d_candidate, psi)) % psi

        ed_minus_w = e_candidate * d_candidate - w
        if ed_minus_w <= 0 or ed_minus_w % psi != 0:
            continue

        v = ed_minus_w // psi

        v_max = Integer(floor(N ^ RR(delta)))
        if v <= 0 or v >= v_max:
            continue

        # NEW : A (case 1) or B (case 2) must be invertible mod e
        A_, B_, _ = psi_coefficients(N, a_coef, b_coef, c_coef)
        pivot_coef = A_ if A_ != 0 else B_
        if pivot_coef == 0 or gcd(pivot_coef, e_candidate) != 1:
            continue

        e_is_prime = is_prime(e_candidate)

        assert e_candidate * d_candidate % psi == w % psi, \
            "Key equation violated!"

        print(f"  Done after {attempt+1} attempt(s).  "
              f"|d|={d_candidate.nbits()} bits "
              f"(bound: {d_bit_length} = N^{float(delta):.3f}),  "
              f"|e|={e_candidate.nbits()} bits,  "
              f"|v|={v.nbits()} bits,  "
              f"e premier={'oui' if e_is_prime else 'non'}")

        return N, e_candidate, p, q, v

    raise RuntimeError(
        f"generate_instance: no valid instance found "
        f"after {max_attempts} attempts.\n"
        f"  Suggestions:\n"
        f"  1. Augmenter max_attempts (actuellement {max_attempts})\n"
        f"  2. Verifier que psi > 0 et que A (ou B si A=0) est inversible mod e\n"
        f"  3. Réduire delta (actuellement {float(delta):.3f})\n"
        f"  4. Augmenter mu (actuellement {float(mu):.2f})"
    )


# ═══════════════════════════════════════════════════════════════════════════
#  ATTACK WRAPPER
# ═══════════════════════════════════════════════════════════════════════════

def attack_instance(N, e, delta, s, tau, a_coef, b_coef, c_coef,
                    mu=2, w=1, method="groebner",
                    verbose=True, show_matrix=True, bounds_mode="tight"):
    """
    Factor N from the public key (N, e) only.

    1. Calls modular_bivariate to recover y0 = p+q.
    2. Solves X^2 - y0*X + N = 0  =>  p, q.
    3. Recovers d via phi = psi_{a,b,c}(N) at the true p+q.

    :return: ((p, q, d) or None, elapsed, info)
             info = diagonal values, diagonal monomials, extra monomials, ...
    """
    print("\nRunning lattice attack on (N, e)...")
    start = time.perf_counter()

    solution, info = modular_bivariate(
        N, e, s, tau, delta, a_coef, b_coef, c_coef,
        mu=mu, w=w, roots_method=method,
        verbose=verbose, show_matrix=show_matrix, bounds_mode=bounds_mode
    )
    elapsed = time.perf_counter() - start

    if solution is None:
        print("No solution found.")
        return None, elapsed, info

    x0, y0 = solution

    A_v, B_v, C_v = psi_coefficients(N, a_coef, b_coef, c_coef)
    candidates = [y0, -y0] if B_v == 0 else [y0]

    for y_candidate in candidates:
        disc = Integer(y_candidate)^2 - 4*N
        if disc < 0:
            continue
        sq = isqrt(disc)
        if sq * sq != disc:
            continue
        p = (y_candidate + sq) // 2
        q = (y_candidate - sq) // 2
        if p * q == N and p > 1 and q > 1:
            if p < q:
                p, q = q, p
            pq  = p + q
            phi = A_v * pq^2 + B_v * pq + C_v
            # e*d = w + v*phi  ->  d = (w + v*phi)/e   (valid for ANY w,
            # even when gcd(e, phi) != 1, unlike d = w * e^{-1} mod phi)
            num = Integer(w) + Integer(x0) * phi
            if num % e == 0:
                d = num // e
            else:
                d = (Integer(w) * inverse_mod(e, phi)) % phi
            return (p, q, d), elapsed, info

    print("Failed: p*q != N.")
    return None, elapsed, info


# ═══════════════════════════════════════════════════════════════════════════
#  PARAMETERS + MAIN
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    modulus_bit_length = 512
    delta  = RR(0.35)      # d < N^delta
    s      = 3             # lattice parameter
    tau    = 1             # lattice parameter: extra shifts r = 2..floor(tau*s)
    mu     = 10      # imbalance : q < p < mu*q
    w      = 3             # ANY integer (also <0 or large): e*d - v*psi = w
    method = "groebner"    # "groebner" | "resultants" | "variety"

    # Coefficients of psi_{a,b,c} = (ap^2+bp+c)(aq^2+bq+c)
    # ── Case 1 (A = a*c != 0, invertible mod e) :
    a_coef = Integer(10000)
    b_coef = Integer(-20000)
    c_coef = Integer(10000)
    # ── Case 2 (A = 0, B invertible mod e) : e.g.
    # a_coef = Integer(0); b_coef = Integer(3); c_coef = Integer(5)


    print("=" * 65)
    print(f"  N = {modulus_bit_length} bits | delta = {float(delta):.3f} "
          f"| s = {s} | tau = {tau}")
    print(f"  mu = {float(mu):.3f}  (q < p < mu*q) | w = {w}")
    print(f"  psi_{{a={a_coef}, b={b_coef}, c={c_coef}}} :  "
          f"A = a*c = {a_coef*c_coef} ")
    print(f"  Root-finding method : {method}")
    print("=" * 65)

    instance = generate_instance(
        modulus_bit_length, delta, a_coef, b_coef, c_coef,
        mu=mu, w=w
    )
    N, e, p_true, q_true, v_true = instance

    print(f"\nPublic key (used in attack):")
    print(f"  N = {N}")
    print(f"  e = {e}")
    print(f"\n[Verification only — not used in attack]")
    print(f"  p_true = {p_true}  ({p_true.nbits()} bits)")
    print(f"  q_true = {q_true}  ({q_true.nbits()} bits)")
    print(f"  v_true = {v_true}  ({v_true.nbits()} bits)")
    print(f"  p+q    = {p_true + q_true}\n")

    result, elapsed, info = attack_instance(
        N, e,
        delta=delta, s=s, tau=tau,
        a_coef=a_coef, b_coef=b_coef, c_coef=c_coef,
        mu=mu, w=w, method=method
    )

    print()
    if result is not None:
        p_found, q_found, d_found = result
        print(f"Attack SUCCEEDED in {elapsed:.3f}s")
        print(f"  p = {p_found}")
        print(f"  q = {q_found}")
        print(f"  d = {d_found}")
        if p_found * q_found == N:
            print("  [OK] p * q == N confirmed.")
        if {p_found, q_found} == {p_true, q_true}:
            print("  [OK] Matches true primes.")
        else:
            print("  [!!] Primes differ from true values — check psi formulas.")
    else:
        print(f"Attack FAILED after {elapsed:.3f}s")
        A_v, B_v, _ = psi_coefficients(N, a_coef, b_coef, c_coef)
        check_conditions(N, e, delta, mu, select_case(A_v, B_v, e))
        print("  -> Increase s (and tau), or verify the conditions above.")
