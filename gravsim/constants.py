"""
Physical constants and unit conversions used everywhere in the package.

Keeping them in one place means the solver, the analytic solutions, and the
inversion all use exactly the same numbers.
"""

# Newtonian gravitational constant in SI units (m^3 kg^-1 s^-2).
G = 6.674e-11

# 1 Gal = 1 cm/s^2 = 0.01 m/s^2.
# 1 mGal = 1e-5 m/s^2 and 1 microGal (uGal) = 1e-8 m/s^2.
# Multiply an acceleration in m/s^2 by this number to get microGal.
MS2_TO_UGAL = 1.0e8

# Common fill materials for a cave, as densities in kg/m^3.
FILL_DENSITY = {
    "air": 0.0,       # dry, air-filled passage
    "water": 1000.0,  # flooded passage
    "sediment": 1900.0,  # passage partly packed with loose fill
}
