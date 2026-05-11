"""A/B testing primitives — pure functions over numpy/scipy.

Public surface:
    sample_size.required_sample_size(...)
    sample_size.power(...)
    frequentist.two_proportion_z_test(...)
    bayesian.beta_binomial_posterior(...)
    sequential.pocock_boundary(...)
    sequential.obf_boundaries(...)
    sequential.simulate_inflated_alpha(...)

All functions are stateless. Identical numerical conventions to the
TypeScript client in nicoavril1231-dev/SiteWeb, so the live API and
the portfolio page return the same numbers byte-for-byte (modulo
floating-point rounding to 4 decimals).
"""

__version__ = "0.1.0"
