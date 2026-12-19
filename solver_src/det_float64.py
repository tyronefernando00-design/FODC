"""V2.0.0: double-precision linear algebra that gives identical results on every computer.

FODC's double-precision checks (transfer and impulse errors of the float64 observer) used numpy's
solve, matrix products and scipy's expm.  Those call the processor's BLAS/LAPACK routines, whose
summation order (and so whose last digits) differ between processors.  Near the acceptance
threshold this could make an observer pass on one computer and fail on another.

The routines below are still genuine float64 computations, but every sum is formed in a fixed
order from elementwise numpy operations (each correctly rounded, never fused), so the results are
bit-for-bit the same on any processor.  The matrices are small (order <= ~60), so speed is not an
issue.
"""
import math

import numpy as np


def matmul(A, B):
    """A @ B with a fixed summation order (k = 0, 1, ...)."""
    A = np.asarray(A, dtype=np.float64); B = np.asarray(B, dtype=np.float64)
    m, n = A.shape; n2, p = B.shape
    if n != n2:
        raise ValueError('matmul: shapes do not match')
    C = np.zeros((m, p), dtype=np.float64)
    for k in range(n):
        C = C + np.multiply(A[:, k:k + 1], B[k:k + 1, :])
    return C


def solve(M, B):
    """Solve M X = B (Gaussian elimination with partial pivoting, fixed operation order)."""
    M = np.array(M, dtype=np.float64); B = np.array(B, dtype=np.float64)
    vec = B.ndim == 1
    if vec:
        B = B[:, None]
    n = M.shape[0]
    for k in range(n):
        col = [abs(float(M[i, k])) for i in range(k, n)]
        piv = k + max(range(len(col)), key=lambda i: (col[i], -i))      # first largest
        if M[piv, k] == 0.0:
            raise np.linalg.LinAlgError('singular matrix')
        if piv != k:
            M[[k, piv]] = M[[piv, k]]; B[[k, piv]] = B[[piv, k]]
        for i in range(k + 1, n):
            f = M[i, k]/M[k, k]
            if f != 0.0:
                M[i, k:] = M[i, k:] - np.multiply(f, M[k, k:])
                B[i, :] = B[i, :] - np.multiply(f, B[k, :])
    X = np.zeros_like(B)
    for i in range(n - 1, -1, -1):
        acc = B[i, :].copy()
        for j in range(i + 1, n):
            acc = acc - np.multiply(M[i, j], X[j, :])
        X[i, :] = acc/M[i, i]
    return X[:, 0] if vec else X


def solve_shifted_imag(N, B, omega):
    """X = (i*omega*I - N)^{-1} B for real N, B, as a complex array, via the real 2n x 2n system."""
    N = np.asarray(N, dtype=np.float64); B = np.asarray(B, dtype=np.float64)
    n = N.shape[0]
    I = np.eye(n)
    M = np.block([[-N, -omega*I], [omega*I, -N]])
    rhs = np.vstack([B, np.zeros_like(B)])
    Y = solve(M, rhs)
    return Y[:n] + 1j*Y[n:]


def _norm1(A):
    best = 0.0
    for j in range(A.shape[1]):
        s = 0.0
        for i in range(A.shape[0]):
            s += abs(float(A[i, j]))
        best = max(best, s)
    return best


_PADE13 = (64764752532480000., 32382376266240000., 7771770303897600., 1187353796428800.,
           129060195264000., 10559470521600., 670442572800., 33522128640., 1323241920.,
           40840800., 960960., 16380., 182., 1.)
_THETA13 = 5.371920351148152


def expm(A):
    """exp(A) by scaling and squaring with the degree-13 Pade approximant.

    The number of squarings s follows Al-Mohy and Higham (2009), as in scipy: it is chosen from
    ||A^8||^(1/8) and ||A^10||^(1/10) instead of ||A||, which for strongly non-normal matrices needs
    far fewer squarings and so avoids overflow in intermediate powers."""
    A = np.asarray(A, dtype=np.float64)
    n = A.shape[0]
    nrm = _norm1(A)
    if not math.isfinite(nrm):
        return np.full((n, n), np.nan)
    with np.errstate(over='ignore', invalid='ignore'):
        A2 = matmul(A, A); A4 = matmul(A2, A2); A6 = matmul(A4, A2)
        A8 = matmul(A4, A4); A10 = matmul(A4, A6)
    n8, n10 = _norm1(A8), _norm1(A10)
    if math.isfinite(n8) and math.isfinite(n10):
        eta = max(n8**(1/8), n10**(1/10))
    else:
        eta = nrm                                     # powers overflow: fall back to the norm itself
    s = max(0, int(math.ceil(math.log2(eta/_THETA13)))) if eta > _THETA13 else 0
    if s:
        A = A/(2.0**s)
        A2 = A2/(4.0**s); A4 = A4/(16.0**s); A6 = A6/(64.0**s)
        if not (np.isfinite(A2).all() and np.isfinite(A4).all() and np.isfinite(A6).all()):
            A2 = matmul(A, A); A4 = matmul(A2, A2); A6 = matmul(A4, A2)
    b = _PADE13
    I = np.eye(n)
    U = matmul(A, matmul(A6, b[13]*A6 + b[11]*A4 + b[9]*A2) + b[7]*A6 + b[5]*A4 + b[3]*A2 + b[1]*I)
    V = matmul(A6, b[12]*A6 + b[10]*A4 + b[8]*A2) + b[6]*A6 + b[4]*A4 + b[2]*A2 + b[0]*I
    R = solve(V - U, V + U)
    for _ in range(s):
        R = matmul(R, R)
    return R
