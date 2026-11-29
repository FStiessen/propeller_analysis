import numpy as np
from scipy.integrate import cumulative_trapezoid


class dynamics:
    def __init__(self, propeller, analysis, rho_m):
        self.p_n = analysis.p_n
        self.p_t = analysis.p_t
        self.r = propeller.r
        self.Omega = analysis.Omega
        self.areas = propeller.areas*propeller.c**2
        self.m = self.areas*rho_m
        f = self.m*self.Omega**2*self.r

        # flap moment and shear
        load_per_blade = analysis.dTdr/propeller.N_b  # N/m
        self.shear_flap = -cumulative_trapezoid(
            load_per_blade[::-1], propeller.r[::-1], initial=0
        )[::-1]  # N
        self.moment_flap = -cumulative_trapezoid(
            self.shear_flap[::-1], propeller.r[::-1], initial=0
        )[::-1]  # Nm
        # lag moment and shear
        load_per_blade = analysis.dDdr/propeller.N_b  # N/m
        self.shear_lag = -cumulative_trapezoid(
            load_per_blade[::-1], propeller.r[::-1], initial=0
        )[::-1]  # N
        self.moment_lag = -cumulative_trapezoid(
            self.shear_lag[::-1], propeller.r[::-1], initial=0
        )[::-1]  # Nm
        # axial force
        self.tension = -cumulative_trapezoid(f[::-1], self.r[::-1],
                                             initial=0)[::-1]
