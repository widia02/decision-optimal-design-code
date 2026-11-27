"""CS3: seeded batch cooling crystallization with a missing nucleation
mechanism and an active quality constraint (manuscript Section 3.4).

Modules
    physics   true process and engineer's model (method of moments), Eqs. (30)-(32)
    measure   laboratory-style measurements, weighted least-squares fit,
              Fisher information, pseudo-true parameters (Eq. 12)
    decision  the constrained decision (Eq. 33), exact-penalty loss (Eq. 20),
              regret (Eq. 21)
    regret    sandwich covariance (Eq. 13), bias floor (Eq. 14), constrained
              regret constant (Eqs. 24-25) and its Monte Carlo checks
    arms      the four budget-matched workflows of the evaluation
    store     writing and reading the result files in data/
"""
__version__ = "1.0.0"
