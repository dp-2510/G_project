"""potential_vgeneral_phi_v2.py -- the potential V(phi) of N scalar fields, its vacua, and the
primed field space frame of a false vacuum.

V is a polynomial of degree <= 4,
    V(phi) = sum_m c_m phi_1^a_1 ... phi_N^a_N,    a_1 + ... + a_N <= 4,
with one coupling c_m for every monomial m, named by its fields and their powers: 'x2' = x^2,
'xy2' = x y^2, 'c' = the constant term.
"""
import itertools
import numpy as np


# --------------------------------------------------------------------------- #
#  The potential and its derivatives                                          #
# --------------------------------------------------------------------------- #
def monomials(fields):
    """The monomials of degree <= 4 with their powers, {name: (a_1, ..., a_N)}.  For x, y:
    c;  x, y;  x2, xy, y2;  x3, x2y, xy2, y3;  x4, x3y, x2y2, xy3, y4."""
    powers = {'c': len(fields) * (0,)}
    for degree in (1, 2, 3, 4):
        for factors in itertools.combinations_with_replacement(fields, degree):    # e.g. x, y, y
            a = tuple(factors.count(field) for field in fields)                    # (1, 2)
            name = ''.join(f'{field}{a_i}' for field, a_i in zip(fields, a) if a_i > 0)
            powers[name.replace('1', '')] = a                                      # x1y2 = xy2
    return powers


class Potential:
    """V and its derivatives at one point phi, shape (N,), or at many, shape (..., N)."""

    def __init__(self, fields, params):
        """params: the couplings c_m in the order of monomials(fields)."""
        self.fields, self.N = tuple(fields), len(fields)
        self.params = np.asarray(params, float)
        a = np.array(list(monomials(fields).values()))                # a[m, i]: the power of phi_i
        used = (self.params != 0.0) & (a.sum(axis=1) > 0)             # without the constant term
        self.c, self.a = self.params[used], a[used]

    def derivative(self, phi, *indices):
        """d/dphi_i d/dphi_j ... V(phi) for the field indices i, j, ...; without an index V(phi)."""
        c, a = self.c, self.a.copy()
        for i in indices:                          # d/dphi_i:  c phi_i^a_i -> (c a_i) phi_i^(a_i-1)
            c = c * a[:, i]
            a[:, i] = np.maximum(a[:, i] - 1, 0)
        phi = np.asarray(phi, float)[..., None, :]
        return np.sum(c * np.prod(phi**a, axis=-1), axis=-1)          # the sum over the terms m

    def V(self, phi):
        """V(phi), without its constant term."""
        return self.derivative(phi)

    def dV(self, phi):
        """dV/dphi_i, shape (..., N)."""
        return np.stack([self.derivative(phi, i) for i in range(self.N)], axis=-1)

    def H_matrix(self, phi):
        """The Hessian [H]_ij = d^2V/dphi_i dphi_j, shape (..., N, N)."""
        H_matrix = np.empty(np.shape(phi) + (self.N,))
        for i, j in np.ndindex(self.N, self.N):
            H_matrix[..., i, j] = self.derivative(phi, i, j)
        return H_matrix


# --------------------------------------------------------------------------- #
#  The vacua                                                                  #
# --------------------------------------------------------------------------- #
def random_vectors(random, N):
    """500 random vectors in field space, shape (500, N).  Their components have sizes from 1e-4
    to 1, because the fields can have very different scales."""
    return random.choice((-1.0, 1.0), (500, N)) * 10.0**random.uniform(-4.0, 0.0, (500, N))


def points_on_rays(potential, random):
    """The first start points: phi = 0, and points on 500 random rays phi = t u.  On a ray V is a
    polynomial in t, and the zeros t of dV/dt show at which distances V changes: phi = |t| u."""
    degree = potential.a.sum(axis=1)
    points = [np.zeros(potential.N)]
    for u in random_vectors(random, potential.N):
        terms = potential.c * np.prod(u**potential.a, axis=1)    # V(t u) = sum_m terms_m t^degree_m
        t = np.roots([d * terms[degree == d].sum() for d in (4, 3, 2, 1)])
        points += [t_k * u for t_k in np.abs(t)]
    return np.array(points)


def downhill(potential, phi):
    """The vacua that the start points phi, shape (points, N), reach with Newton's method.  Its
    step along the eigenvector i of the Hessian is -dV_i/m_i^2; with |m_i^2| in place of m_i^2
    every step points downhill."""
    for _ in range(100):
        m2, L_matrix = np.linalg.eigh(potential.H_matrix(phi))           # H = L diag(m_i^2) L^T
        regular = np.abs(m2).min(axis=1) > 1e-12 * np.abs(m2).max(axis=1)        # no m_i^2 = 0
        phi, m2, L_matrix = phi[regular], m2[regular], L_matrix[regular]
        dV = np.einsum('pai,pa->pi', L_matrix, potential.dV(phi))        # the slopes L^T dV
        step = -np.einsum('pai,pi->pa', L_matrix, dV / np.abs(m2))
        phi = phi + step
    arrived = np.abs(step).max(axis=1) <= 1e-10 * np.abs(phi).max(axis=1)
    phi, m2 = phi[arrived], m2[arrived]
    return phi[m2.min(axis=1) > 1e-7 * m2.max(initial=0.0)]              # every field has a mass


def find_vacua(potential):
    """The vacua of V (its local minima) from the deepest to the highest: their labels TV (the
    true vacuum), M0, M1, ..., FV (the false vacuum), their positions phi, shape (vacua, N), and
    their V(phi).  The start points go downhill, first from random rays, then from around the
    vacua found so far, until a round finds no new vacuum."""
    random = np.random.default_rng(0)                      # the same start points in every run
    start = points_on_rays(potential, random)
    size = np.median(np.abs(start).max(axis=1)) or 1.0     # a typical field value
    vacua, number_before = [], -1
    while len(vacua) > number_before:
        number_before = len(vacua)
        for phi in downhill(potential, start):             # every vacuum only once
            if all(np.abs(phi - vacuum).max() > 1e-6 * size for vacuum in vacua):
                vacua.append(phi)
        if vacua:
            start = random.choice(vacua, 500) + size * random_vectors(random, potential.N)
    vacua = np.array(vacua).reshape(-1, potential.N)
    # sorted by V, vacua of equal V by their position; V is rounded to 1e-12 of the size of its
    # terms, because round-off must not decide the order
    terms = Potential(potential.fields, np.abs(potential.params)).V(np.abs(vacua))
    V_size = terms.max(initial=0.0) or 1.0
    V_vacua = V_size * np.round(potential.V(vacua) / V_size, 12)
    order = sorted(range(len(vacua)), key=lambda k: (V_vacua[k], *np.round(vacua[k] / size, 9)))
    labels = ['TV'] + [f'M{i}' for i in range(len(order) - 2)] + ['FV']
    return labels[:len(order)], vacua[order], V_vacua[order]


# --------------------------------------------------------------------------- #
#  The primed field space frame                                               #
# --------------------------------------------------------------------------- #
class PrimedPotential:
    """The potential in the primed field space frame of the false vacuum phi_fv,
        phi = phi_fv + L phi',    H(phi_fv) = L diag(m_i^2) L^T,    V'(phi') = V(phi) - V(phi_fv).
    The false vacuum is phi' = 0, and the Hessian there is diagonal, with the squared masses
    m_i^2, the heaviest first.  The points phi' are rows: L phi' is written phi' @ L^T."""

    def __init__(self, potential, false_vac):
        self.potential, self.N = potential, potential.N
        self.false_vac = false_vac
        m2, L_matrix = np.linalg.eigh(potential.H_matrix(false_vac))           # m2 ascending
        self.m2, self.L_matrix = m2[::-1], L_matrix[:, ::-1]                   # the heaviest first

    def to_original(self, phi_prime):
        """phi = phi_fv + L phi'."""
        return self.false_vac + phi_prime @ self.L_matrix.T

    def to_prime(self, phi):
        """phi' = L^T (phi - phi_fv)."""
        return (phi - self.false_vac) @ self.L_matrix

    def V(self, phi_prime):
        """V'(phi') = V(phi) - V(phi_fv)."""
        return self.potential.V(self.to_original(phi_prime)) - self.potential.V(self.false_vac)

    def dV(self, phi_prime):
        """dV'/dphi'_i = sum_a dV/dphi_a L_ai."""
        return self.potential.dV(self.to_original(phi_prime)) @ self.L_matrix

    def H_matrix(self, phi_prime):
        """The Hessian H' = L^T H L."""
        H_matrix = self.potential.H_matrix(self.to_original(phi_prime))
        return self.L_matrix.T @ H_matrix @ self.L_matrix
