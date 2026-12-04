# Import standard modules.
import numpy as np
from matplotlib import pyplot as plt
from ambiance import Atmosphere

# Import own modules.
from src.propeller import (
    propeller
)
from src.bemt import (
    bemt
)
from src.dynamics import (
    dynamics
)

""" GENERAL PROPERTIES """
N_spanwise = 30                         # number of spanwise stations
N_chordwise = 40                        # number of chordwise elements in XFoil
# chordwise_interpolation = 'cubic_spline'
chordwise_interpolation = 'linear'      # type of chordwise airfoil profile interpolation
simple_polars = True                    # switch to use simple polars instead of XFoil
C_l_alpha = 6.3
C_l_0 = 0
C_d_0 = 0.025
alpha_min = -8
alpha_max = 8
viscous = True                          # switch to use viscous or inviscid polars in XFoil

""" GEOMETRICAL PROPERTIES """
filename = "ATRT.csv"                   # propeller geometry filename
R = 0.342                               # (m) propeller radius
N_b = 4                                 # number of blades
r_R_0 = 0.04/0.342                      # dimensionless radius where aerodynamic analysis starts (r/R)
turbine_airfoil = False                 # switch to use turbine airfoil profiles
enforce_te_thickness = False            # switch to enforce minimum trailing edge thickness
min_te_thickness = 1e-3                 # (m) minimum trailing edge thickness

""" FLUID PROPERTIES """
altitude = 0                            # (m) altitude for atmosphere properties
atmo_data = Atmosphere(altitude)
rho = atmo_data.density[0]              # (kg/m^3) density of air
c_sound = atmo_data.speed_of_sound[0]   # (m/s) speed of sound in air
mu = atmo_data.dynamic_viscosity[0]     # (Pas) dynamic viscosity of air

""" XFOIL PROPERTIES """
N_crit = 9
# Tu = 0.10
# N_crit = -8.43 - 2.4*np.log(Tu)
# print(f"N_crit: {N_crit:.3f}")
dalpha = 0.5

""" MATERIAL PROPERTIES """
rho_m = 600                             # (kg/m^3) density of material

""" OPERATIONAL PROPERTIES """
Omega = 70*2*np.pi                      # (rad/s) angular velocity
V = 0.0                                 # (m/s) inflow velocity at infinity
feather = 10                             # (degrees) feathering angle

""" CALCULATION """
n = Omega/(2*np.pi)
prop = propeller(R, N_b, f"input/{filename}")
prop.discretise(
    r_R_0,
    N_spanwise, 'cosine', 'linear',
    N_chordwise, chordwise_interpolation,
    enforce_te_thickness, min_te_thickness
    )
aero_analysis = bemt(prop, V, Omega, feather, mu, rho, c_sound)
if simple_polars:
    # aero_analysis.generate_polars_simple(dalpha)
    aero_analysis.generate_polars_simple(
        alpha_min, alpha_max, C_l_alpha, C_l_0, C_d_0, dalpha, turbine_airfoil
        )
else:
    aero_analysis.generate_polars(
        alpha_min, alpha_max, dalpha, N_crit, turbine_airfoil, viscous
        )

# airfoil plots
fig = plt.figure(figsize=(16, 9))
for idx in range(N_spanwise):
    data = prop.af_r[idx]
    plt.plot(data[0, :], data[1, :], linestyle='-')
plt.xlabel(r"$x$")
plt.ylabel(r"$y$")
plt.grid(True)
plt.axis('equal')
fig.savefig("output/airfoils.svg", format="svg",
            transparent=True, bbox_inches='tight')

# lift coefficient plot
fig = plt.figure(figsize=(16, 9))
for idx in range(N_spanwise):
    data = aero_analysis.af_polars_extrap[idx]
    plt.plot(data[:, 0], data[:, 1], linestyle='-')
plt.xlabel(r"$alpha (deg)$")
plt.ylabel(r"$Cl$")
plt.grid(True)
plt.xlim(-90, 90)
fig.savefig("output/Cl.svg", format="svg",
            transparent=True, bbox_inches='tight')

# drag coefficient plot
fig = plt.figure(figsize=(16, 9))
for idx in range(N_spanwise):
    data = aero_analysis.af_polars_extrap[idx]
    plt.plot(data[:, 0], data[:, 2], linestyle='-')
plt.xlabel(r"$alpha (deg)$")
plt.ylabel(r"$Cd$")
plt.grid(True)
plt.xlim(-90, 90)
fig.savefig("output/Cd.svg", format="svg",
            transparent=True, bbox_inches='tight')

aero_analysis.chord = prop.c
aero_analysis.pitch = prop.pitch + np.radians(feather)
aero_analysis.method_ning()

dyn_analysis = dynamics(prop, aero_analysis, rho_m)

sigma = np.trapezoid(prop.c, prop.r)*prop.N_b/(np.pi*prop.R**2)
thrust = np.trapezoid(aero_analysis.dTdr, prop.r)
torque = np.trapezoid(aero_analysis.dDdr*prop.r, prop.r)
power = torque*Omega
C_T = thrust/(rho*np.pi*prop.R**4*Omega**2)
C_P = power/(rho*np.pi*prop.R**5*Omega**3)
if V == 0:
    FoM = C_T**(1.5)/(C_P*2**0.5)
    efficiency_line = f"Figure of Merit: {FoM:.3f}"
else:
    eta = thrust*V/power
    efficiency_line = f"Propulsive Efficiency: {eta*100:.3f} %"
performance_lines = [
    f"RPM: {n*60:.1f}",
    f"V: {V:.3f} m/s",
    f"Solidity: {sigma*100:.3f} %",
    f"Thrust: {thrust:.3f} N",
    f"Torque: {torque:.3f} Nm",
    f"Power: {power:.3f} W",
    f"Thrust Coefficient: {C_T:.3e}",
    f"Power Coefficient: {C_P:.3e}",
    efficiency_line,
    f"Root Axial Force: {dyn_analysis.tension[0]:.3f} N",
    f"Root Shear Force in Flap Direction: {dyn_analysis.shear_flap[0]:.3f} N",
    f"Root Shear Force in Lag Direction: {dyn_analysis.shear_lag[0]:.3f} N",
    f"Root Bending Moment in Flap Direction: {dyn_analysis.moment_flap[0]:.3f} Nm",
    f"Root Bending Moment in Lag Direction: {dyn_analysis.moment_lag[0]:.3f} Nm"
]
performance_text = "\n".join(performance_lines) + "\n"
print(performance_text, end="")
with open("output/performance.txt", "w", encoding="utf-8") as performance_file:
    performance_file.write(performance_text)

# chord plot
fig = plt.figure(figsize=(16, 9))
plt.plot(prop.r, prop.c, linestyle='-', marker='x')
plt.xlabel(r"$r (m)$")
plt.ylabel(r"$chord (m)$")
plt.grid(True)
fig.savefig("output/chord_distribution.svg", format="svg",
            transparent=True, bbox_inches='tight')

# pitch plot
fig = plt.figure(figsize=(16, 9))
plt.plot(prop.r, np.rad2deg(prop.pitch), linestyle='-', marker='x')
plt.xlabel(r"$r (m)$")
plt.ylabel(r"$pitch (deg)$")
plt.grid(True)
fig.savefig("output/pitch_distribution.svg", format="svg",
            transparent=True, bbox_inches='tight')

# thrust plot
fig = plt.figure(figsize=(16, 9))
plt.plot(prop.r, aero_analysis.dTdr, linestyle='-', marker='x')
plt.xlabel(r"$r (m)$")
plt.ylabel(r"$dT/dr (N/m)$")
plt.grid(True)
plt.title('Thrust Distribution')
fig.savefig("output/thrust_distribution.svg", format="svg",
            transparent=True, bbox_inches='tight')

# drag plot
fig = plt.figure(figsize=(16, 9))
plt.plot(prop.r, aero_analysis.dDdr, linestyle='-', marker='x')
plt.xlabel(r"$r$ (m)")
plt.ylabel(r"$dD/dr (N/m)$")
plt.grid(True)
plt.title('Drag Distribution')
fig.savefig("output/drag_distribution.svg", format="svg",
            transparent=True, bbox_inches='tight')

# angle of attack plot
fig = plt.figure(figsize=(16, 9))
plt.plot(prop.r, np.rad2deg(aero_analysis.alpha_sol), linestyle='-', marker='x')
plt.xlabel(r"$r$ (m)")
plt.ylabel(r"$alpha$ (deg)")
plt.grid(True)
fig.savefig("output/alpha_distribution.svg", format="svg",
            transparent=True, bbox_inches='tight')

# tension plot
fig = plt.figure(figsize=(16, 9))
plt.plot(prop.r, dyn_analysis.tension, linestyle='-', marker='x')
plt.xlabel(r"$r$ (m)")
plt.ylabel(r"$tension$ (N)")
plt.grid(True)
fig.savefig("output/tension.svg", format="svg",
            transparent=True, bbox_inches='tight')

# flap shear force plot
fig = plt.figure(figsize=(16, 9))
plt.plot(prop.r, dyn_analysis.shear_flap, linestyle='-', marker='x')
plt.xlabel(r"$r$ (m)")
plt.ylabel(r"$flap shear force$ (N)")
plt.grid(True)
fig.savefig("output/shear_flap.svg", format="svg",
            transparent=True, bbox_inches='tight')

# lag shear force plot
fig = plt.figure(figsize=(16, 9))
plt.plot(prop.r, dyn_analysis.shear_lag, linestyle='-', marker='x')
plt.xlabel(r"$r$ (m)")
plt.ylabel(r"$lag shear force$ (N)")
plt.grid(True)
fig.savefig("output/shear_lag.svg", format="svg",
            transparent=True, bbox_inches='tight')

# flap moment plot
fig = plt.figure(figsize=(16, 9))
plt.plot(prop.r, dyn_analysis.moment_flap, linestyle='-', marker='x')
plt.xlabel(r"$r$ (m)")
plt.ylabel(r"$blade bending moment in flap direction$ (Nm)")
plt.grid(True)
fig.savefig("output/moment_flap.svg", format="svg",
            transparent=True, bbox_inches='tight')

# lag moment plot
fig = plt.figure(figsize=(16, 9))
plt.plot(prop.r, dyn_analysis.moment_lag, linestyle='-', marker='x')
plt.xlabel(r"$r$ (m)")
plt.ylabel(r"$blade bending moment in lag direction$ (Nm)")
plt.grid(True)
fig.savefig("output/moment_lag.svg", format="svg",
            transparent=True, bbox_inches='tight')
