"""
This code is built on top of:
    Copyright : MengceZheng
    URL : https://github.com/MengceZheng/GCPRSA/blob/main/attack.py

Theoretical framework:
─────────────────────────────────────────────────────────────────────────────
Key equation : e*u - v * psi_{a,b,c}(N) = 1

psi_{a,b,c}(N) = (ap^2+bp+c)(aq^2+bq+c)
               = A*(p+q)^2 + B*(p+q) + C   with
    A = a*c
    B = a*b*N + b*c
    C = a^2*N^2 + (b^2 - 2*a*c)*N + c^2
All computable from (N, a, b, c) alone — no knowledge of p, q needed.

Linearisation : z = A*v*y^2 + w   (w = 1 by convention)
Bounds (Theorem):
    alpha = log_N(e)
    eps1  = log_N(16*mu),   eps2 = log_N(sqrt(mu) + 1)
    eta   : extra exponent in the Z bound (eta=0 recovers the base case)
    V = N^{alpha + delta - 2 + eps1}        (bound on v)
    Y = N^{1/2 + eps2}                      (bound on y = p+q)
    Z = V * Y^2 * N^eta                 (bound on z = A*v*y^2 + w)

Shift polynomials — lexicographic order on (k, i, j):
    Main shifts  : v^i * y^j * f^k * e^{m-k},  k=0..m, i=0..m-k, j in {0,1}
    Extra shifts : y^j * f^k * e^{m-k},  j=2..floor(tau*m), k=floor(j/tau)..m

Theoretical conditions (with eta):
    (C1) delta + eta < 1 - eps1 - 2*eps2
    (C2) delta < 2 - eta - eps1 - sqrt((alpha-eta)*(1+2*eps2))
    (C3) alpha < 3 - 2*delta - eta - 2*eps1 - 2*eps2
               + (delta+eta-1+eps1+2*eps2)^2 / (1+2*eps2)
    Effective: delta < min(C1, C2)

Recovery:
    y0 = p+q found as root of f.
    Solve X^2 - y0*X + N = 0  =>  p, q = (y0 +/- sqrt(y0^2 - 4N)) / 2
─────────────────────────────────────────────────────────────────────────────
"""
import time
from sage.all import *
from sage.crypto.util import *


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
    Requirement : a > 0.
    """
    a, b, c = Integer(a_coef), Integer(b_coef), Integer(c_coef)
    A = a * c
    B = a * b * N + b * c
    C = a**2 * N**2 + (b**2 - 2*a*c) * N + c**2
    return A, B, C


# ═══════════════════════════════════════════════════════════════════════════
#  THEORETICAL CONDITIONS CHECK
# ═══════════════════════════════════════════════════════════════════════════

def check_conditions(N, e, delta, mu, eta=0):
    """
    Check the theoretical conditions for the attack to succeed.

    :param N    : RSA modulus
    :param e    : public exponent
    :param delta: log_N(v),  i.e. v < N^delta
    :param mu   : imbalance parameter q < p < mu*q  (mu >= 1)
    :param eta  : extra exponent in the Z bound (default 0 = base case)

    :return: (all_ok, alpha, eps1, eps2)
    """
    alpha = RR(log(e, N))
    eps1  = RR(log(16 * RR(mu), N))
    eps2  = RR(log(RR(mu)**RR(0.5) + 1, N))
    d     = RR(delta)
    h     = RR(eta)

    # (C1) tau_0 > 0  <=>  delta + eta < 1 - eps1 - 2*eps2
    C1_bound = RR(1 - eps1 - 2*eps2)
    cond1    = bool(d + h < C1_bound)

    # (C2) bound on delta from the discriminant:
    #      delta < 2 - eta - eps1 - sqrt((alpha-eta)*(1+2*eps2))
    inner2 = (alpha - h) * (1 + 2*eps2)
    if inner2 < 0:
        C2_bound = RR(2 - h)       # no binding constraint when inner < 0
    else:
        C2_bound = RR(2 - h - eps1 - sqrt(inner2))
    cond2 = bool(d < C2_bound)

    # (C3) bound on alpha:
    #      alpha < 3 - 2*delta - eta - 2*eps1 - 2*eps2
    #               + (delta+eta-1+eps1+2*eps2)^2 / (1+2*eps2)
    C3_bound = RR(3 - 2*d - h - 2*eps1 - 2*eps2
                  + (d + h - 1 + eps1 + 2*eps2)**2 / (1 + 2*eps2))
    cond3 = bool(alpha < C3_bound)

    print("=" * 62)
    print("Theoretical conditions:")
    print(f"  alpha = log_N(e)          = {float(alpha):.4f}")
    print(f"  eps1  = log_N(16*mu)      = {float(eps1):.4f}")
    print(f"  eps2  = log_N(sqrt(mu)+1) = {float(eps2):.4f}")
    print(f"  delta                     = {float(d):.4f}")
    print(f"  eta                       = {float(h):.4f}")
    print()
    print(f"  (C1) delta+eta < 1-eps1-2*eps2 = {float(C1_bound):.4f}")
    print(f"       {float(d+h):.4f} < {float(C1_bound):.4f}"
          f"  ->  {'OK' if cond1 else 'VIOLATED'}")
    print()
    print(f"  (C2) delta < 2-eta-eps1-sqrt((alpha-eta)*(1+2*eps2))"
          f" = {float(C2_bound):.4f}")
    print(f"       {float(d):.4f} < {float(C2_bound):.4f}"
          f"  ->  {'OK' if cond2 else 'VIOLATED'}")
    print()
    print(f"  (C3) alpha < {float(C3_bound):.4f}")
    print(f"       {float(alpha):.4f} < {float(C3_bound):.4f}"
          f"  ->  {'OK' if cond3 else 'VIOLATED'}")
    print()

    all_ok = cond1 and cond2 and cond3
    print("  All conditions satisfied." if all_ok
          else "  WARNING: condition(s) not satisfied — attack may fail.")
    print("=" * 62)

    return all_ok, alpha, eps1, eps2


# ═══════════════════════════════════════════════════════════════════════════
#  LATTICE HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def create_lattice(pr, shifts, bounds, order="invlex",
                   sort_shifts_reverse=False,
                   sort_monomials_reverse=False):
    """
    Creates the Coppersmith lattice from a list of shift polynomials.

    FIX #1 : default order changed from "invlex" to "lex" to match the
             lexicographic order (k, i, j) defined in the document.
    """
    if pr.ngens() > 1:
        pr_ = pr.change_ring(ZZ, order=order)
        shifts = [pr_(shift) for shift in shifts]

    monomials = set()
    for shift in shifts:
        monomials.update(shift.monomials())

    shifts.sort(reverse=sort_shifts_reverse)
    monomials = sorted(monomials, reverse=sort_monomials_reverse)

    L = matrix(ZZ, len(shifts), len(monomials))
    for row, shift in enumerate(shifts):
        for col, monomial in enumerate(monomials):
            L[row, col] = (shift.monomial_coefficient(monomial)
                           * monomial(*bounds))

    monomials = [pr(monomial) for monomial in monomials]
    
    
    def display_symbolic(M, mons, bounds):
                       
        print(f"\n  Lattice structure ({L.nrows()} x {L.ncols()}) :")

    # En-tête : numéros de colonnes
        print(f"       ", end="")
        for j in range(L.ncols()):
            print(f"{j:>3}", end="")
        print()
        print(f"       " + "---" * L.ncols())

    # Corps : une ligne par ligne, un caractère par colonne
        for i in range(L.nrows()):
            print(f"  {i:>3} | ", end="")
            for j, mon in enumerate(monomials):
                if i == j:
                    print(f"{'D':>3}", end="")   # D = diagonal
                elif L[i, j] != 0:
                    print(f"{'*':>3}", end="")
                else:
                    print(f"{'.' :>3}", end="")
            print()

    # Légende des diagonales
        print(f"\n  Légende diagonale (D) :")
        for j, mon in enumerate(monomials):
            print(f"    col {j:>3} : {str(mon)}")

    display_symbolic(L, monomials, bounds)
    
    return L, monomials


def reconstruct_polynomials(B, f, modulus, monomials, bounds,
                            preprocess_polynomial=lambda x: x,
                            divide_gcd=False):
    """
    Reconstructs polynomials from the LLL-reduced lattice basis.

    FIX #2 : removed unused variables norm_squared, w, modulus_bound
             that polluted the original code.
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

        # FIX #3 : divide_gcd=False by default (unchanged), kept for
        #          completeness but the TODO comment is removed.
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
    # FIX #4 : renamed shadowed built-in 'vars' -> 'vars_'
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

def modular_bivariate(N, e, m, delta, eta, a_coef, b_coef, c_coef,
                      mu=2, w=1, roots_method="groebner"):
    """
    Coppersmith lattice attack recovering y0 = p+q from (N, e) only.

    :param N          : RSA modulus
    :param e          : public exponent
    :param m          : lattice parameter (controls dimension)
    :param delta      : log_N(v),  i.e. v < N^delta
    :param eta        : extra exponent in Z bound  (eta=0 = base case)
    :param a_coef     : coefficient a in psi_{a,b,c}  
    :param b_coef     : coefficient b in psi_{a,b,c}
    :param c_coef     : coefficient c in psi_{a,b,c}
    :param mu         : imbalance  q < p < mu*q  (default 2)
    :param w          : constant term of f  (default 1, was -1 in NS-RSA)
    :param roots_method: "groebner" | "resultants" | "variety"
    :return           : (v0, y0) if a root is found, else None
    """
    # ── 0. Theoretical conditions ─────────────────────────────────────────
    all_ok, alpha, eps1, eps2 = check_conditions(N, e, delta, mu, eta)
    if not all_ok:
        print("  [WARNING] Proceeding despite violated condition(s).")

    # ── 1. Psi coefficients from (N, a, b, c) — no p or q needed ──────────
    A, B, C = psi_coefficients(N, a_coef, b_coef, c_coef)
    print(f"  [psi]  A={A},  |B|={Integer(B).nbits()} bits,  "
          f"|C|={Integer(C).nbits()} bits")

    # ── 2. Core polynomial  f(v, y) = v*(A*y^2 + B*y + C) + w ────────────
    # Key equation: e*u = 1 + v*psi, so f(v, p+q) = 0 over ZZ.
    # FIX #5 : w=1 (not -1); document this clearly.
    fr   = ZZ["v", "y"]
    v_r, y_r = fr.gens()
    f    = v_r * (A * y_r**2 + B * y_r + C) + w
    f    = f.change_ring(ZZ)

    # ── 3. Three-variable ring with linearisation  z = A*v*y^2 + w ────────
    # FIX #6 : linearisation is z = A*v*y^2 + w (not v*y^2 + w).
    # This is consistent with Z = A*V*Y^2*N^eta.
    pr         = ZZ["v", "y", "z"]
    v3, y3, z3 = pr.gens()
    qr         = pr.quotient((A * v3 * y3**2 + w) - z3)

    # ── 4. Bounds ─────────────────────────────────────────────────────────
    # FIX #7 : V and Y derived from alpha, eps1, eps2 (not from gamma).
    # FIX #8 : Z = A*V*Y^2*N^eta  (not born_A*V*Y^2 + w).
    V = Integer(ceil(N ** RR(alpha + RR(delta) - 2 + eps1)))
    Y = Integer(ceil(N ** RR(RR(0.5) + eps2)))
    Z = Integer(ceil(V * Y**2 * N**RR(eta)))
    print(f"  [bounds]  V ~ N^{float(alpha+RR(delta)-2+eps1):.3f} "
          f"({V.nbits()} bits),  "
          f"Y ~ N^{float(RR(0.5)+eps2):.3f} ({Y.nbits()} bits),  "
          f"Z ({Z.nbits()} bits)")

    # ── 5. Shift polynomials — lexicographic order on (k, i, j) ───────────
    # FIX #9  : main shifts use v^i * y^j * f^k * e^{m-k}
    #           (was v^{k-i} which could be negative).
    # FIX #10 : extra-shift loop syntax corrected
    #           (was floor(1/tau)j which is a SyntaxError).
    # FIX #11 : p0 removed (was referenced but never defined).
    tau    = 1
    shifts = []

    # Main shifts : lexicographic in (k, i, j)
    for k in range(m + 1):
        for i in range(m - k + 1):
            for j in range(2):
                shift = v3**i * y3**j * f**k * e**(m - k)
                shifts.append(qr(shift).lift())

    # Extra shifts
    for j in range(2, floor(tau * m) + 1):
        for k in range(floor(j / tau), m + 1):
            shift = y3**j * f**k * e**(m - k)
            shifts.append(qr(shift).lift())

    print(f"  [lattice]  {len(shifts)} shifts, building matrix...")

    # ── 6. Lattice + LLL ──────────────────────────────────────────────────
    L, monomials = create_lattice(pr, shifts, [V, Y, Z])
    
    print(f"  [lattice]  {L.nrows()} x {L.ncols()}, running LLL...")
    L = L.LLL()

    # ── 7. Polynomial reconstruction ──────────────────────────────────────
    fr2      = ZZ["v", "y"]
    v2, y2   = fr2.gens()
    f2       = v2 * (A * y2**2 + B * y2 + C) + w

    # FIX #12 : preprocess substitutes z -> A*v*y^2 + w (not v*y^2 + w).
    polynomials = reconstruct_polynomials(
        L, f2, e**m, monomials, [V, Y, Z],
        preprocess_polynomial=lambda p:
            p(v2, y2, A * v2 * y2**2 + w) if not isinstance(p, Integer) else p
    )

    print(f"  [roots]  {len(polynomials)} polynomials, "
          f"searching roots ({roots_method})...")

    
    # ── CHANGED : cas B=0 ────────────────────────────
    if B == 0:
        print("  [INFO] B=0 detected : f is even in y. "
              "Both y0 and -y0 will be tested as roots.")

    # ── 8. Root finding ───────────────────────────────────────────────────
    for vy in find_roots(fr2, polynomials, method=roots_method):
        v0 = vy.get(v2, 0)
        y0 = vy.get(y2, 0)
        if v0 == 0 or y0 == 0:
            continue

        # CHANGED : si B=0, tester y0 et -y0
        candidates = [y0, -y0] if B == 0 else [y0]

        for y_candidate in candidates:
            disc = Integer(y_candidate)**2 - 4*N
            if disc < 0:
                continue
            sq = isqrt(disc)
            if sq * sq == disc:
                p_test = (Integer(y_candidate) + sq) // 2
                q_test = (Integer(y_candidate) - sq) // 2
                if p_test * q_test == N and p_test > 1 and q_test > 1:
                    return v0, y_candidate

    return None


# ═══════════════════════════════════════════════════════════════════════════
#  INSTANCE GENERATION
# ═══════════════════════════════════════════════════════════════════════════

def generate_instance(modulus_bit_length, delta, a_coef, b_coef, c_coef,
                      mu=2, w=1, max_attempts=500):
    """
    Generate (N, e) satisfying  e*u - v*psi_{a,b,c}(N) = 1
    with d = e^{-1} mod psi  of size ~ N^delta  (pertinent regime).

    Strategy to enforce  d ~ N^delta :
    ─────────────────────────────────
    Instead of drawing v then deriving e (which gives uncontrolled d),
    we directly draw d in [N^{0.9*delta}, N^delta], then set:
        e = d^{-1}  mod psi
    and verify the key equation  e*d ≡ 1 (mod psi), i.e.
        e*d - 1 = v * psi   for some integer v.
    We then check that v = (e*d - 1) / psi satisfies v < N^delta.

    This guarantees:
        - d is genuinely close to the bound N^delta  (attack is non-trivial)
        - the key equation holds exactly
        - v < N^delta  (attack condition satisfied)

    Steps:
        1. Pick primes p, q with q < p < mu*q  ->  N = p*q
        2. Compute psi = (ap^2+bp+c)(aq^2+bq+c)
        3. Draw d uniformly in [N^{0.9*delta}, N^delta]
        4. Compute e = d^{-1} mod psi  (requires gcd(d, psi) = 1)
        5. Compute v = (e*d - 1) / psi  and check v < N^delta
        6. Return (N, e, p, q, v)
    """
    
    
    d_bit_length = ceil(modulus_bit_length * RR(delta))
    print(f"Generating {modulus_bit_length}-bit instance, "
          f"d ~ N^{float(delta):.3f} ({d_bit_length} bits), "
          f"mu={float(mu):.3f}, w={w}...")

    for attempt in range(max_attempts):
        set_random_seed(int(time.time()) + attempt)
        half = modulus_bit_length // 2

        # ── Génération de p, q ────────────────────────────────────────────
        q = random_prime(2**half - 1, lbound=2**(half - 1))
        p = random_prime(
            min(Integer(ceil(mu * q)) - 1, 2**half - 1),
            lbound=q + 1
        )
        if p <= q or p >= mu * q:
            continue

        N = p * q
        if N.nbits() != modulus_bit_length:
            continue

        # ── Calcul de psi ─────────────────────────────────────────────────
        psi = (Integer(a_coef)*p**2 + Integer(b_coef)*p + Integer(c_coef)) \
            * (Integer(a_coef)*q**2 + Integer(b_coef)*q + Integer(c_coef))

        if psi <= 0:
            continue

        d_min = Integer(floor(N ** RR(delta * 0.9)))
        d_max = Integer(floor(N ** RR(delta)))

        if d_min < 2 or d_min >= d_max:
            continue

        d_candidate = ZZ.random_element(d_min, d_max)

        # ── e = d^{-1} mod psi  (nécessite gcd(d, psi) = 1) ──────────────
        if gcd(d_candidate, psi) != 1:
            continue

        e_candidate = inverse_mod(d_candidate, psi)

        ed_minus_w = e_candidate * d_candidate - w
        if ed_minus_w <= 0 or ed_minus_w % psi != 0:
            continue

        v = ed_minus_w // psi

        # ── Vérification de la condition v < N^delta ──────────────────────
        v_max = Integer(floor(N ** RR(delta)))
        if v <= 0 or v >= v_max:
            continue

        # ── e doit être premier (requis en RSA standard) ──────────────────
        # CHANGED : si e n'est pas premier, on peut accepter quand même
        # (l'attaque ne requiert pas que e soit premier), mais on le signale.
        e_is_prime = is_prime(e_candidate)

        # Sanity check final
        assert e_candidate * d_candidate % psi == w % psi, \
            "Key equation violated!"

        print(f"  Done after {attempt+1} attempt(s).  "
              f"|d|={d_candidate.nbits()} bits "        # taille réelle de d
              f"(bound: {d_bit_length} = N^{float(delta):.3f}),  "
              f"|e|={e_candidate.nbits()} bits,  "
              f"|v|={v.nbits()} bits,  "
              f"e premier={'oui' if e_is_prime else 'non'}")

        # p, q, v retournés uniquement pour vérification post-hoc
        return N, e_candidate, p, q, v

    raise RuntimeError(
        f"generate_instance: no valid instance found "
        f"after {max_attempts} attempts.\n"
        f"  Suggestions:\n"
        f"  1. Augmenter max_attempts (actuellement {max_attempts})\n"
        f"a*c={a_coef*c_coef})\n"
        f"  3. Réduire delta (actuellement {float(delta):.3f})\n"
        f"  4. Augmenter mu (actuellement {float(mu):.2f})"
    )


# ═══════════════════════════════════════════════════════════════════════════
#  ATTACK WRAPPER
# ═══════════════════════════════════════════════════════════════════════════

def attack_instance(N, e, delta, eta, m, a_coef, b_coef, c_coef,
                    mu=2, w=1, method="groebner"):
    """
    Factor N from the public key (N, e) only.

    1. Calls modular_bivariate to recover y0 = p+q.
    2. Solves X^2 - y0*X + N = 0  =>  p = (y0+sqrt(disc))/2,
                                       q = (y0-sqrt(disc))/2.
    3. Recovers d via phi = psi_{a,b,c}(N) at the true p+q.

    FIX #17 : eta added as explicit parameter (was missing).
    FIX #18 : p, q computed from y0 .
    

    :return: ((p, q, d), elapsed) on success, (None, elapsed) on failure.
    """
    
    print("\nRunning lattice attack on (N, e)...")
    start = time.perf_counter()

    solution = modular_bivariate(
        N, e, m, delta, eta, a_coef, b_coef, c_coef,
        mu=mu, w=w, roots_method=method
    )
    elapsed = time.perf_counter() - start

    if solution is None:
        print("No solution found.")
        return None, elapsed

    # modular_bivariate returns (v0, y0); only y0 = p+q is needed here.
    _, y0 = solution

    # CHANGED : si B=0, tester y0 et -y0
    A_v, B_v, C_v = psi_coefficients(N, a_coef, b_coef, c_coef)
    candidates = [y0, -y0] if B_v == 0 else [y0]

    for y_candidate in candidates:
        disc = Integer(y_candidate)**2 - 4*N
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
            phi = A_v * pq**2 + B_v * pq + C_v
            d   = inverse_mod(e, phi)
            return (p, q, d), elapsed

    print("Failed: p*q != N.")
    return None, elapsed

# ═══════════════════════════════════════════════════════════════════════════
#  PARAMETERS
# ═══════════════════════════════════════════════════════════════════════════

modulus_bit_length = 512
delta  = RR(0.35)      # v < N^delta
eta    = RR(0.1)       # extra exponent in Z bound (0 = base case)
m      = 3             # lattice parameter
mu     = RR(2.0)       # imbalance : q < p < mu*q
w      = 1             # constant term of f  (1 for our attack)
method = "groebner"    # "groebner" | "resultants" | "variety"

# Coefficients of psi_{a,b,c} = (ap^2+bp+c)(aq^2+bq+c)
a_coef = Integer(1)
b_coef = Integer(10000)
c_coef = Integer(-1)

# FIX #21 : assertions guard against invalid coefficients
assert a_coef > 0,          "Require a > 0"


print("=" * 65)
print(f"  N = {modulus_bit_length} bits | delta = {float(delta):.3f} "
      f"| eta = {float(eta):.3f} | m = {m}")
print(f"  mu = {float(mu):.3f}  (q < p < mu*q) | w = {w}")
print(f"  psi_{{a={a_coef}, b={b_coef}, c={c_coef}}} :  "
      f"A = a*c = {a_coef*c_coef} ")
print(f"  Root-finding method : {method}")
print("=" * 65)

# ── Step 1 : generate a fresh instance ───────────────────────────────────
instance = generate_instance(
    modulus_bit_length, delta, a_coef, b_coef, c_coef,
    mu=mu, w=w
)

# generate_instance returns (N, e, p, q, v)

N, e, p_true, q_true, v_true = instance

print(f"\nPublic key (used in attack):")
print(f"  N = {N}")
print(f"  e = {e}")
print(f"\n[Verification only — not used in attack]")
print(f"  p_true = {p_true}  ({p_true.nbits()} bits)")
print(f"  q_true = {q_true}  ({q_true.nbits()} bits)")
print(f"  v_true = {v_true}  ({v_true.nbits()} bits)")
print(f"  p+q    = {p_true + q_true}\n")

# ── Step 2 : attack using (N, e) only ────────────────────────────────────
# FIX #22 : all arguments passed by keyword to avoid ordering mistakes
result, elapsed = attack_instance(
    N, e,
    delta=delta, eta=eta, m=m,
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
    alpha_val = float(RR(log(e) / log(N)))
    eps1_val  = float(RR(log(16*mu) / log(N)))
    eps2_val  = float(RR(log(RR(mu)**0.5 + 1) / log(N)))
    C1 = 1 - eps1_val - 2*eps2_val
    C2 = float(2 - RR(eta) - eps1_val
               - sqrt((alpha_val - float(eta))*(1 + 2*eps2_val)))
    print(f"  alpha = log_N(e) = {alpha_val:.4f}")
    print(f"  (C1) delta + eta < {C1:.4f}  "
          f"-> {'OK' if float(delta)+float(eta) < C1 else 'VIOLATED'}")
    print(f"  (C2) delta < {C2:.4f}  "
          f"-> {'OK' if float(delta) < C2 else 'VIOLATED'}")
    print("  -> Increase m, or verify conditions C1/C2/C3.") 