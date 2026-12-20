import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.interpolate import RegularGridInterpolator
from tqdm import tqdm

### ALL Plotting and pdf data extraction is AI (Mistral)
DATA_FILE = "data/xv15_hub_loads_dimensionless.csv"
# Atmosphere (standard day)
rho = 1.225          # kg/m^3
g = 9.81             # m/s^2 (standard gravity, if needed)

# Geometry
b      = 9.8         # wing span [m]
S      = 15.7        # wing reference area [m^2]
c = S / b       # chord [m]
St     = 4.67        # tail area [m^2]
bt     = 3.91        # tail span [m]
Sn     = 1.5         # nacelle reference area, each nacelle [m^2]
D      = 7.6         # propeller diameter [m]
R = D / 2       # rotor radius [m]
PA = np.pi * R**2 # propeller disk area [m^2]

ARwb     = b**2 / S    # wing aspect ratio
ARt    = bt**2 / St  # tail aspect ratio

# Longitudinal positions (from datum)
lwb   = 0.16         # datum to wing-body neutral point [m]
lt    = 6.83         # datum to tail [m]
lnac  = 0.24         # datum to nacelle tilt shaft [m]
lcg   = 0.16         # datum to CG (aircraft without nacelles) [m] (Part 1)
zc    = -0.4         # CG height above reference axis [m]
lhub  = 2.4          # tilt articulation to rotor hub [m]
l2    = 0.8          # tilt articulation to nacelle CG [m]

# Masses and inertia
Mtot  = 6800.0       # max take-off mass [kg]
Mnac  = 650.0        # mass of each nacelle [kg]
Mfus = Mtot - 2 * Mnac
Iyya  = 17900.0      # pitch inertia, airplane mode [kg m^2]
Iyyh  = 19400.0      # pitch inertia, helicopter mode [kg m^2]

# Rotor
sigma = 0.089        # rotor solidity [-]
Omega = 550.0        # rotor speed [RPM]
OMEGA = Omega * 2 * np.pi / 60   # rotor speed [rad/s]
gamma = 3.83         # blade Lock number [-]
Pmax  = 1160.0       # max power per engine [kW]

# Aerodynamic coefficients
ewb    = 0.96        # wing-body Oswald efficiency
CDwb0  = 0.05         # wing-body parasitic drag
Cm00   = -0.04        # wing-body zero-lift moment coefficient
et     = 0.6          # tail Oswald efficiency
CDt0   = 0.01         # tail parasitic drag
CDn0   = 0.05         # nacelle drag coefficient 0
CDn1   = 1.5          # nacelle drag coefficient 1
CDmax  = 1.3          # post-stall max drag (at alpha = 90 deg)

kwb = 1 / (np.pi * ewb * ARwb)    # induced drag factor, wing-body
kt  = 1 / (np.pi * et * ARt)    # induced drag factor, tail

# Downwash
eps0     = np.radians(2.0)      # downwash at alpha_wb = 0 [rad]
deps_dal = 0.2                  # downwash sensitivity d(eps)/d(alpha) [-]

# Lift polar parameters (Eq. 1), in radians
# wing-body: CL_wb0, alpha_1, alpha_2, alpha_s, alpha_3
CLwb0 = 0.1
a1_wb, a2_wb, as_wb, a3_wb = np.radians([8.0, 36.0, 18.0, 24.0])

# tail (symmetric profile: CL_t(-a_t) = -CL_t(a_t))
CLt0 = 0.0
a1_t, a2_t, as_t, a3_t = np.radians([8.0, 40.0, 16.0, 20.0])

# Lift slopes from aspect ratio: CL_alpha = 2*pi / (1 + 2/AR)
CLa_wb = 2 * np.pi / (1 + 2 / ARwb)
CLa_t  = 2 * np.pi / (1 + 2 / ARt)

# Elevator / cyclic mixing law (Eq. 5)
kc = -2.5
Vc = 50.0            # m/s
de_min = np.radians(-20.0)   # stabilator deflection limits
de_max = np.radians(10.0)

# Nacelle schedule (Part 2)
Vin  = 35.0          # m/s
Vout = 90.0          # m/s

# Trim sweep ranges (Part 1)
mu_min, mu_max = 0.0, 0.5
thnac_min, thnac_max = 0.0, np.pi / 2

def rotate_2d(vectors: np.ndarray, angle: float, degrees: bool = False) -> np.ndarray:
    """Rotate 2D vector(s) counter-clockwise around the origin."""
    v = np.asarray(vectors, dtype=float)
    theta = np.deg2rad(angle) if degrees else angle
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s],
                  [s,  c]])
    return v @ R.T

def theta_1s(delta_e, speed):
    return kc * max(0, 1 - speed/Vc) * delta_e

def cross2(a, b): # Use this because 2D cross is deprecated in numpy (Thank you for not displaying any errors)
    return a[0]*b[1] - a[1]*b[0]

def p2_theta_nac(speed):
    if speed < Vin:
        return np.pi/2
    elif speed > Vout:
        return 0
    else:
        return (np.pi * (Vout - speed))/(2 * (Vout - Vin))

## QUESTION 2
def lift_coefficient(alpha, part="wing"):
    if part == "wing":
        Cl_0 = CLwb0
        lift_slope = CLa_wb
        alpha_1 = a1_wb
        alpha_2 = a2_wb
        alpha_s = as_wb
        alpha_3 = a3_wb
        invert = 1

    elif part == "tail":
        Cl_0 = CLt0
        lift_slope = CLa_t
        alpha_1 = a1_t
        alpha_2 = a2_t
        alpha_s = as_t
        alpha_3 = a3_t
        invert = 1

        if alpha < 0:
            alpha = -alpha
            invert = -1

    else:
        raise ValueError(f"Check part: {part} isn't \"tail\" or \"wing\". ")

    alpha_b = (alpha - alpha_3)/(np.pi/2 - alpha_3)

    if abs(alpha) <= alpha_1: 
        cl = Cl_0 + lift_slope * alpha
        cl *= invert 

    elif abs(alpha) <= alpha_3:
        cl = Cl_0 + (lift_slope * alpha_1) / np.sin(alpha_2) * np.sin((np.pi/2 * (alpha - alpha_1) - alpha_2 * (alpha - alpha_s))/(alpha_s - alpha_1))
        cl *= invert 

    else:
        cl_a3 = Cl_0 + (lift_slope * alpha_1) / np.sin(alpha_2) * np.sin((np.pi/2 * (alpha_3 - alpha_1) - alpha_2 * (alpha_3 - alpha_s))/(alpha_s - alpha_1))
        cl = cl_a3 * ( (1 - alpha_b)**(3/2) - 1/6 * np.sin(2*np.pi*alpha_b))
        cl *= invert 

    return cl

def drag_coeff(alpha, part="wing"):
    if part == "wing":
        Cd_0 = CDwb0
        k = kwb
        lift_slope = CLa_wb
    elif part == "tail":
        Cd_0 = CDt0
        k = kt
        lift_slope = CLa_t
    elif part == "nacelle":
        return CDn0 + CDn1 * (1 - np.cos(alpha)) ** 2 
    else:
        raise ValueError(f"Check part: {part} isn't \"tail\", \"wing\" or \"nacelle\". ")

    cd = Cd_0 + k * (lift_slope * alpha) ** 2 * np.cos(alpha) + (CDmax - Cd_0) * (1 - np.cos(alpha)) ** 2

    return cd

def dxt_nac_to_cg(pitch):
    theta_nac = np.pi/2 - pitch
    total_cg_pos_x = (lcg * Mfus + (lnac - np.cos(theta_nac) * l2) * (2 * Mnac)) / Mtot
    total_cg_pos_y = (zc * Mfus + np.sin(theta_nac) * l2 * (2 * Mnac)) / Mtot

    return (lnac - total_cg_pos_x) * np.cos(pitch) - total_cg_pos_y * np.sin(pitch)

def find_trim():
    # Forces acting when hover are
    # Gravity
    # Thrust
    # We must align them along y

    return scipy.optimize.root_scalar(dxt_nac_to_cg, bracket=(-np.pi/2, np.pi/2))
    

## QUESTION 5
def dynamics_eq(inputs, loads):
    """
        inputs: [delta_e, theta_0, theta_nac, alpha, mu]
                 0      , 1      , 2        , 3    , 4
    """
    # X IS FWD Z IS DOWN
    CT = loads["CT"]
    CHx = loads["CHx"]
    speed = inputs[4] * R * OMEGA
    air_force = 1/2 * rho * speed ** 2 * S
    air_force_n = 1/2 * rho * speed ** 2 * Sn
    air_force_t = 1/2 * rho * speed ** 2 * St
    air_force_p = rho * PA * (OMEGA * R) ** 2
    theta_s = theta_1s(inputs[0], speed)
    alpha_tail = inputs[3] - (eps0 + deps_dal * inputs[3]) + inputs[0]

    datum_pos_x = (lcg * Mfus + (lnac - np.cos(inputs[2]) * l2) * (2 * Mnac)) / Mtot # datum in front of cg (Should be positive)
    datum_pos_y = - (-zc * Mfus - np.sin(inputs[2]) * l2 * (2 * Mnac)) / Mtot # datum above cg (Should be negative)
    # vector from the cg to datum, x forward, z down
    datum_pos = rotate_2d(np.array([datum_pos_x, datum_pos_y]), -inputs[3]) # Rotate nose CW

    aligned_ref_vec = rotate_2d(np.array([1, 0]), -inputs[3]) # FWD UP
    aligned_hub_vec = rotate_2d(np.array([1, 0]), -inputs[3] - inputs[2]) # FWD UP
    perpendicular_ref_vec = rotate_2d(aligned_ref_vec, -np.pi/2) #BWD UP
    perpendicular_hub_vec = rotate_2d(aligned_hub_vec, -np.pi/2) #BWD UP

    wing_pos = datum_pos - aligned_ref_vec * lwb
    tail_pos = datum_pos - aligned_ref_vec * lt
    hub_pos = datum_pos - aligned_ref_vec * lnac + aligned_hub_vec * lhub
    nac_pos = datum_pos - aligned_ref_vec * lnac + aligned_hub_vec * l2

    Gravity = np.array([0, 1]) * Mtot * 9.81
    
    Thrust = 2 * aligned_hub_vec * air_force_p * CT([np.rad2deg(inputs[1]), speed, np.rad2deg(inputs[3] + inputs[2])])
    H_x = 2 * perpendicular_hub_vec  * air_force_p * ( CHx([np.rad2deg(inputs[1]), speed, np.rad2deg(inputs[3] + inputs[2])]) + theta_s * CT([np.rad2deg(inputs[1]), speed, np.rad2deg(inputs[3] + inputs[2])]))
    D_nac = 2 * np.array([-1,0]) * air_force_n * drag_coeff(inputs[3] + inputs[2], "nacelle")

    L_wing = perpendicular_ref_vec * air_force * lift_coefficient(inputs[3], "wing")
    D_wing = np.array([-1,0]) * air_force * drag_coeff(inputs[3], "wing")

    L_tail = perpendicular_ref_vec * air_force_t * lift_coefficient(alpha_tail, "tail")
    D_tail = np.array([-1,0]) * air_force_t * drag_coeff(alpha_tail, "tail")

    forces_sum = Thrust + H_x + D_nac + L_wing + D_wing + L_tail + D_tail + Gravity
    # POSITIVE MOMENT => NOSE UP
    # print(f"MOMENT {-cross2(tail_pos, L_tail)}, FOR {tail_pos} CROSS {L_tail} ALPHA {inputs[3]}")
    moments_sum = -(cross2(hub_pos, Thrust) + cross2(hub_pos, H_x) + cross2(nac_pos, D_nac) + cross2(wing_pos, L_wing) + cross2(wing_pos, D_wing) + cross2(tail_pos, L_tail) + cross2( tail_pos, D_tail)) + air_force * Cm00 * c

    return forces_sum / air_force_p, moments_sum / (air_force_p * c)

## -- trim sweep, solve and plot

# failure classes
TRIMMED, DE_LIMIT, TH0_EDGE, NO_SOL, OUTSIDE = 0, 1, 2, 3, 4
STATUS_LABELS = ("trimmed", "delta_e limit", "collective at table edge",
                 "no solution", "outside table (V)")


def trim_residual(x, loads, theta_nac, mu):
    """Residual [Fx, Fz, M] (non-dimensional) at fixed (mu, theta_nac).
    x = [delta_e, theta_0, alpha], all in radians."""
    F, M = dynamics_eq([x[0], x[1], theta_nac, x[2], mu], loads)
    return np.array([F[0], F[1], M])


def solve_trim_point(loads, grids, mu, theta_nac, x0, tol=1e-6):
    """Trim one (mu, theta_nac) cell.

    delta_e is left unbounded so that saturation is detected cleanly
    (a converged solution needing |delta_e| beyond the limits is a
    physical failure, recorded as DE_LIMIT). theta_0 is bounded to the
    table range so the interpolator never sees an invalid collective.
    """
    theta0_g, V_g, shaft_g = grids
    speed = mu * R * OMEGA

    #Normally useless code
    if speed > np.max(V_g) + 1e-9 or speed < np.min(V_g) - 1e-9:
        return {"status": OUTSIDE, "x": None, "res": np.inf}

    lo = np.array([-np.inf, np.deg2rad(np.min(theta0_g)), -np.pi/2])
    hi = np.array([np.inf, np.deg2rad(np.max(theta0_g)), np.pi / 2])

    start = np.clip(np.asarray(x0, float), lo, hi)

    try:
        sol = scipy.optimize.least_squares(
            trim_residual, start, bounds=(lo, hi),
            args=(loads, theta_nac, mu),
            xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=2000)
    except Exception:
        return {"status": NO_SOL, "x": None, "res": np.inf}
    r = np.linalg.norm(sol.fun)
    if r < tol:
        status = TRIMMED if de_min <= sol.x[0] <= de_max else DE_LIMIT
        return {"status": status, "x": sol.x, "res": r}
    else:
        x = sol.x
        at_edge = (x[1] <= lo[1] + 1e-6) or (x[1] >= hi[1] - 1e-6)
        return {"status": TH0_EDGE if at_edge else NO_SOL, "x": sol.x, "res": r}



def trim_power_ratio(loads, x, theta_nac, mu):
    """P_req / P_avail at a trim point. P_req = 2 * Q * Omega per rotor pair,
    P_avail = 2 engines at Pmax."""
    speed = mu * R * OMEGA
    query = [np.rad2deg(x[1]), speed, np.rad2deg(x[2] + theta_nac)]
    CQ = loads["CQ"](query)[0]
    P_req = 2 * CQ * rho * PA * (OMEGA * R) ** 2 * R * OMEGA
    return P_req / (2 * Pmax * 1e3)


def solve_general_trim(n_mu=26, n_nac=19):
    """Sweep mu in [0, 0.5] and theta_nac in [0, 90 deg] with continuation."""
    theta0_g, V_g, shaft_g, loads = load_hub_loads()
    grids = (theta0_g, V_g, shaft_g)
    mu_grid = np.linspace(mu_min, mu_max, n_mu)
    thnac_grid = np.linspace(thnac_min, thnac_max, n_nac) #rads

    keys = ("delta_e", "theta_0", "alpha", "theta_1s", "power_ratio")
    res = {k: np.full((n_mu, n_nac), np.nan) for k in keys}
    status = np.full((n_mu, n_nac), -1, dtype=int)

    for i, mu in enumerate(tqdm(mu_grid)):
        # continuation: walk nacelle 90 deg -> 0 within each mu row
        for j in range(n_nac - 1, -1, -1):
            tnac = thnac_grid[j]
            guess = None

            # Find good intial guess
            for ii, jj in ((i, j + 1), (i - 1, j), (i - 1, j + 1)):
                if 0 <= ii < n_mu and 0 <= jj < n_nac \
                        and np.isfinite(res["theta_0"][ii, jj]):
                    guess = np.array([res["delta_e"][ii, jj],
                                      res["theta_0"][ii, jj],
                                      res["alpha"][ii, jj]])
                    break
            if guess is None:
                guess = (np.array([-0.01, 0.08, -0.02]) if tnac > np.pi / 4
                         else np.array([-0.05, 0.40, 0.10]))

            sol = solve_trim_point(loads, grids, mu, tnac, guess)
            status[i, j] = sol["status"]
            if sol["x"] is not None and sol["status"] in (TRIMMED, DE_LIMIT):
                x = sol["x"]
                res["delta_e"][i, j] = x[0]
                res["theta_0"][i, j] = x[1]
                res["alpha"][i, j] = x[2]
                res["theta_1s"][i, j] = theta_1s(x[0], mu * R * OMEGA)
                if sol["status"] == TRIMMED:
                    res["power_ratio"][i, j] = trim_power_ratio(loads, x, tnac, mu)
    return mu_grid, thnac_grid, res, status


def solve_trim_p2(speed):
    theta0_g, V_g, shaft_g, loads = load_hub_loads()
    grids = (theta0_g, V_g, shaft_g)

    theta_nac = p2_theta_nac(speed)
    mu = speed / (R * OMEGA)
    guess = (np.array([-0.01, 0.08, -0.02]) if theta_nac > np.pi / 4
                 else np.array([-0.05, 0.40, 0.10]))

    sol = solve_trim_point(loads, grids, mu, theta_nac, guess)
    sol["speed"] = speed
    sol["mu"] = mu
    sol["theta_nac"] = theta_nac
    return sol

def airframe_loads(alpha, speed, delta_e, theta_nac):
    # X IS FWD Z IS DOWN !!! AIRCRAFT FRAME !!!
    qbar = 0.5 * rho * speed ** 2
    air_force = 1/2 * rho * speed ** 2 * S
    air_force_n = 1/2 * rho * speed ** 2 * Sn
    air_force_t = 1/2 * rho * speed ** 2 * St
    alpha_tail = alpha - (eps0 + deps_dal * alpha) + delta_e

    datum_pos_x = (lcg * Mfus + (lnac - np.cos(theta_nac) * l2) * (2 * Mnac)) / Mtot # datum in front of cg (Should be positive)
    datum_pos_y = - (-zc * Mfus - np.sin(theta_nac) * l2 * (2 * Mnac)) / Mtot # datum above cg (Should be negative)
    # vector from the cg to datum, x forward, z down AIRCRAFT FRAME
    datum_pos = np.array([datum_pos_x, datum_pos_y])

    aligned_ref_vec = np.array([1, 0]) # FWD 
    aligned_hub_vec = rotate_2d(np.array([1, 0]), -theta_nac) # FWD UP
    perpendicular_ref_vec = rotate_2d(aligned_ref_vec, -np.pi/2) #UP
    along_drag_vec = rotate_2d(np.array([-1, 0]), alpha)

    wing_pos = datum_pos - aligned_ref_vec * lwb
    tail_pos = datum_pos - aligned_ref_vec * lt
    nac_pos = datum_pos - aligned_ref_vec * lnac + aligned_hub_vec * l2

    D_nac = 2 * along_drag_vec * air_force_n * drag_coeff(alpha + theta_nac, "nacelle")

    L_wing = perpendicular_ref_vec * air_force * lift_coefficient(alpha, "wing")
    D_wing = along_drag_vec * air_force * drag_coeff(alpha, "wing")

    L_tail = perpendicular_ref_vec * air_force_t * lift_coefficient(alpha_tail, "tail")
    D_tail = along_drag_vec * air_force_t * drag_coeff(alpha_tail, "tail")

    X = D_nac[0] + L_wing[0] + D_wing[0] + L_tail[0] + D_tail[0]
    Z = D_nac[1] + L_wing[1] + D_wing[1] + L_tail[1] + D_tail[1]
    # POSITIVE MOMENT => NOSE UP
    # print(f"MOMENT {-cross2(tail_pos, L_tail)}, FOR {tail_pos} CROSS {L_tail} ALPHA {inputs[3]}")
    M = -(cross2(nac_pos, D_nac) + cross2(wing_pos, L_wing) + cross2(wing_pos, D_wing) + cross2(tail_pos, L_tail) + cross2( tail_pos, D_tail)) + air_force * Cm00 * c

    return np.array([X, Z, M]) / (qbar * S * np.array([1.0, 1.0, c]))

def airframe_derivatives(sol, h=1e-4):
    """Stability derivatives at trim, BODY (nose) frame.
    FD channels are d/du at fixed w and d/dw at fixed u: exactly the
    perturbations the (du, w) states of build_A describe."""
    assert sol["x"] is not None, "trim point not converged"
    de0, alpha0 = sol["x"][0], sol["x"][2]
    tnac, V0    = sol["theta_nac"], sol["speed"]
    u0, w0 = V0*np.cos(alpha0), V0*np.sin(alpha0)

    # dimensional body-frame load as a function of the body-frame velocity
    def L(u, w):
        a, V = np.arctan2(w, u), np.hypot(u, w)
        CX, CZ, Cm = airframe_loads(a, V, de0, tnac)
        qb = 0.5*rho*V*V
        return np.array([qb*S*CX, qb*S*CZ, qb*S*c*Cm])

    L_u = (L(u0 + h, w0) - L(u0 - h, w0)) / (2*h)   # d/du at fixed w
    L_w = (L(u0, w0 + h) - L(u0, w0 - h)) / (2*h)   # d/dw at fixed u

    # --- q and alphadot rows: tail terms, CG-referenced arm ---
    dpx  = (lcg * Mfus + (lnac - np.cos(tnac) * l2) * (2 * Mnac)) / Mtot
    l_tc = lt - dpx
    a_t  = (lift_coefficient(alpha0 + h, "tail") - lift_coefficient(alpha0 - h, "tail")) / (2*h)
    V_H  = l_tc * St / (S * c)
    q0S  = 0.5 * rho * V0**2 * S
    Z_q  = q0S * (-2.0 * a_t * V_H)                  * (c / (2*V0))
    M_q  = q0S * c * (-2.0 * a_t * V_H * (l_tc / c)) * (c / (2*V0))
    Z_wd = q0S * (-2.0 * a_t * V_H * deps_dal)       * (c / (2*V0**2))
    M_wd = q0S * c * (-2.0 * a_t * V_H * (l_tc / c) * deps_dal) * (c / (2*V0**2))

    return {
        "X_u": L_u[0], "Z_u": L_u[1], "M_u": L_u[2],   # body frame, dimensional
        "X_w": L_w[0], "Z_w": L_w[1], "M_w": L_w[2],
        "X_q": 0.0, "Z_q": Z_q, "M_q": M_q,
        "X_wd": 0.0, "Z_wd": Z_wd, "M_wd": M_wd,
    }

def build_A(Xu, Xw, Xq, Zu, Zw, Zq, Zwd, Mu, Mw, Mq, Mwd,
            m, Iyy, u0, w0, th0, g=9.81):
    """Longitudinal state-space matrix, all body (nose) frame.
    States (du, w, q, dtheta). Xu..Mwd are true body-frame partials.
    u0, w0: trim velocity in body axes, th0: trim pitch attitude."""
    d   = m - Zwd
    zq  = Zq + m*u0
    gth = m*g*np.sin(th0)
    A = np.array([
        [Xu/m,          Xw/m,          Xq/m - w0,           -g*np.cos(th0)],
        [Zu/d,          Zw/d,          zq/d,                -gth/d],
        [(Mu + Zu*Mwd/d)/Iyy,
         (Mw + Zw*Mwd/d)/Iyy,
         (Mq + zq*Mwd/d)/Iyy,
         -gth*Mwd/(d*Iyy)],
        [0.0,           0.0,           1.0,                 0.0]
    ])
    return A

def rotorless_A(speed):
    sol = solve_trim_p2(speed)
    der = airframe_derivatives(sol)
    theta_nac = p2_theta_nac(speed)
    Iyy = Iyya + (Iyyh - Iyya) * 2 * theta_nac / np.pi
    a0 = sol["x"][2]
    u0, w0 = speed*np.cos(a0), speed*np.sin(a0)
    return build_A(der["X_u"], der["X_w"], 0.0,
           der["Z_u"], der["Z_w"], der["Z_q"], der["Z_wd"],
           der["M_u"], der["M_w"], der["M_q"], der["M_wd"],
            Mtot, Iyy, u0, w0, a0)

def find_rotorless_eigen_values(speeds):
    #Forward flight => Alpha == Theta
    eig = []
    for speed in speeds:
        A = rotorless_A(speed)
        eig.append(np.linalg.eigvals(A))
    return np.array(eig)

def aircraft_loads(alpha, speed, delta_e, theta_nac, theta_0, theta_s, CT, CHx):

    # X IS FWD Z IS DOWN !!! AIRCRAFT FRAME !!!
    qbar = 0.5 * rho * speed ** 2
    air_force = 1/2 * rho * speed ** 2 * S
    air_force_n = 1/2 * rho * speed ** 2 * Sn
    air_force_t = 1/2 * rho * speed ** 2 * St
    air_force_p = rho * PA * (OMEGA * R) ** 2
    alpha_tail = alpha - (eps0 + deps_dal * alpha) + delta_e

    datum_pos_x = (lcg * Mfus + (lnac - np.cos(theta_nac) * l2) * (2 * Mnac)) / Mtot # datum in front of cg (Should be positive)
    datum_pos_y = - (-zc * Mfus - np.sin(theta_nac) * l2 * (2 * Mnac)) / Mtot # datum above cg (Should be negative)
    # vector from the cg to datum, x forward, z down AIRCRAFT FRAME
    datum_pos = np.array([datum_pos_x, datum_pos_y])

    aligned_ref_vec = np.array([1, 0]) # FWD 
    aligned_hub_vec = rotate_2d(np.array([1, 0]), -theta_nac) # FWD UP
    perpendicular_ref_vec = rotate_2d(aligned_ref_vec, -np.pi/2) #UP
    perpendicular_hub_vec = rotate_2d(aligned_hub_vec, -np.pi/2)
    along_drag_vec = rotate_2d(np.array([-1, 0]), alpha)

    wing_pos = datum_pos - aligned_ref_vec * lwb
    tail_pos = datum_pos - aligned_ref_vec * lt
    hub_pos = datum_pos - aligned_ref_vec * lnac + aligned_hub_vec * lhub
    nac_pos = datum_pos - aligned_ref_vec * lnac + aligned_hub_vec * l2

    Thrust = 2 * aligned_hub_vec * air_force_p * CT([np.rad2deg(theta_0), speed, np.rad2deg(alpha + theta_nac)])
    H_x = 2 * perpendicular_hub_vec  * air_force_p * ( CHx([np.rad2deg(theta_0), speed, np.rad2deg(alpha + theta_nac)]) + theta_s * CT([np.rad2deg(theta_0), speed, np.rad2deg(alpha + theta_nac)]))
    D_nac = 2 * along_drag_vec * air_force_n * drag_coeff(alpha + theta_nac, "nacelle")

    L_wing = perpendicular_ref_vec * air_force * lift_coefficient(alpha, "wing")
    D_wing = along_drag_vec * air_force * drag_coeff(alpha, "wing")

    L_tail = perpendicular_ref_vec * air_force_t * lift_coefficient(alpha_tail, "tail")
    D_tail = along_drag_vec * air_force_t * drag_coeff(alpha_tail, "tail")

    X = D_nac[0] + L_wing[0] + D_wing[0] + L_tail[0] + D_tail[0] + Thrust[0] + H_x[0]
    Z = D_nac[1] + L_wing[1] + D_wing[1] + L_tail[1] + D_tail[1] + Thrust[1] + H_x[1]
    # POSITIVE MOMENT => NOSE UP
    # print(f"MOMENT {-cross2(tail_pos, L_tail)}, FOR {tail_pos} CROSS {L_tail} ALPHA {inputs[3]}")
    M = -(cross2(nac_pos, D_nac) + cross2(wing_pos, L_wing) + cross2(wing_pos, D_wing) + cross2(tail_pos, L_tail) + cross2( tail_pos, D_tail) + cross2(hub_pos, Thrust) + cross2(hub_pos, H_x)) + air_force * Cm00 * c

    return np.array([X, Z, M]) / (qbar * S * np.array([1.0, 1.0, c]))

def aircraft_derivatives(sol, h=1e-4):
    """Stability derivatives at trim, BODY (nose) frame.
    FD channels are d/du at fixed w and d/dw at fixed u: exactly the
    perturbations the (du, w) states of build_A describe."""
    assert sol["x"] is not None, "trim point not converged"
    de0, th0, alpha0 = sol["x"][0], sol["x"][1], sol["x"][2]
    tnac, V0    = sol["theta_nac"], sol["speed"]
    u0, w0 = V0*np.cos(alpha0), V0*np.sin(alpha0)
    _ , _, _, loads = load_hub_loads()
    CT = loads["CT"]
    CHx = loads["CHx"]
    datum_pos_x = (lcg * Mfus + (lnac - np.cos(tnac) * l2) * (2 * Mnac)) / Mtot # datum in front of cg (Should be positive)
    datum_pos_y = - (-zc * Mfus - np.sin(tnac) * l2 * (2 * Mnac)) / Mtot # datum above cg (Should be negative)
    # vector from the cg to datum, x forward, z down AIRCRAFT FRAME
    datum_pos = np.array([datum_pos_x, datum_pos_y])

    aligned_ref_vec = np.array([1, 0]) # FWD 
    aligned_hub_vec = rotate_2d(np.array([1, 0]), -tnac) # FWD UP
    perpendicular_hub_vec = rotate_2d(aligned_hub_vec, -np.pi/2)

    hub_pos = datum_pos - aligned_ref_vec * lnac + aligned_hub_vec * lhub

    # dimensional body-frame load as a function of the body-frame velocity
    def L(u, w):
        a, V = np.arctan2(w, u), np.hypot(u, w)
        CX, CZ, Cm = aircraft_loads(a, V, de0, tnac, th0, theta_1s(de0, V0), CT, CHx)
        qb = 0.5*rho*V*V
        return np.array([qb*S*CX, qb*S*CZ, qb*S*c*Cm])

    L_u = (L(u0 + h, w0) - L(u0 - h, w0)) / (2*h)   # d/du at fixed w
    L_w = (L(u0, w0 + h) - L(u0, w0 - h)) / (2*h)   # d/dw at fixed u

    # --- q and alphadot rows: tail terms, CG-referenced arm ---
    dpx  = (lcg * Mfus + (lnac - np.cos(tnac) * l2) * (2 * Mnac)) / Mtot
    Thrust = 2 * rho * PA * (OMEGA * R) ** 2 * CT([np.rad2deg(th0), V0, np.rad2deg(alpha0 + tnac)])[0]
    l_tc = lt - dpx
    a_t  = (lift_coefficient(alpha0 + h, "tail") - lift_coefficient(alpha0 - h, "tail")) / (2*h)
    V_H  = l_tc * St / (S * c)
    q0S  = 0.5 * rho * V0**2 * S
    X_q = Thrust * (16)/(gamma * OMEGA) * np.sin(tnac)
    Z_q  = q0S * (-2.0 * a_t * V_H)                  * (c / (2*V0)) + Thrust * (16)/(gamma * OMEGA) * np.cos(tnac)
    M_q  = q0S * c * (-2.0 * a_t * V_H * (l_tc / c)) * (c / (2*V0)) + cross2(hub_pos, perpendicular_hub_vec) * (Thrust) * (-16 / (gamma * OMEGA))
    Z_wd = q0S * (-2.0 * a_t * V_H * deps_dal)       * (c / (2*V0**2))
    M_wd = q0S * c * (-2.0 * a_t * V_H * (l_tc / c) * deps_dal) * (c / (2*V0**2))

    return {
        "X_u": L_u[0], "Z_u": L_u[1], "M_u": L_u[2],   # body frame, dimensional
        "X_w": L_w[0], "Z_w": L_w[1], "M_w": L_w[2],
        "X_q": X_q, "Z_q": Z_q, "M_q": M_q,
        "X_wd": 0.0, "Z_wd": Z_wd, "M_wd": M_wd,
    }

def full_A(speed):
    sol = solve_trim_p2(speed)
    der = aircraft_derivatives(sol)
    theta_nac = p2_theta_nac(speed)
    Iyy = Iyya + (Iyyh - Iyya) * 2 * theta_nac / np.pi
    a0 = sol["x"][2]
    u0, w0 = speed*np.cos(a0), speed*np.sin(a0)
    return build_A(der["X_u"], der["X_w"], der["X_q"],
                   der["Z_u"], der["Z_w"], der["Z_q"], der["Z_wd"],
                   der["M_u"], der["M_w"], der["M_q"], der["M_wd"],
                    Mtot, Iyy, u0, w0, a0)

def find_full_eigen_values(speeds):
    #Forward flight => Alpha == Theta
    eig = []
    for speed in speeds:
        A = full_A(speed)
        eig.append(np.linalg.eigvals(A))
    return np.array(eig)


## CONTROL DERIVATIVES, B MATRIX AND STEP RESPONSES
## States (du, w, q, dtheta), controls (delta_e, theta_0, theta_nac), all radians.

def control_derivatives(sol, h_de=1e-4, h_t0=1e-4, h_tn=1e-5):
    """Dimensional control derivatives of the FULL aircraft at trim, body
    frame, FD on the same load model as the trim (aircraft_loads).

    delta_e   -> tail lift AND rotor cyclic (theta_1s mixing law),
    theta_0   -> rotor thrust (hub-load tables),
    theta_nac -> thrust tilt + nacelle drag + hub/nacelle arms + CG shift."""
    de0, th00, a0 = sol["x"][0], sol["x"][1], sol["x"][2]
    tnac, V0 = sol["theta_nac"], sol["speed"]
    theta0_g, _, _, loads = load_hub_loads()
    CT, CHx = loads["CT"], loads["CHx"]
    qb = 0.5 * rho * V0**2

    def dim(de, th0, tn):
        # states frozen at trim; controls passed explicitly
        CX, CZ, Cm = aircraft_loads(a0, V0, de, tn, th0,
                                    theta_1s(de, V0), CT, CHx)
        return np.array([qb*S*CX, qb*S*CZ, qb*S*c*Cm])

    # delta_e (no table constraints)
    Lde = (dim(de0 + h_de, th00, tnac) - dim(de0 - h_de, th00, tnac)) / (2*h_de)

    # theta_0: keep FD inside the hub-load table (one-sided at an edge)
    t0_min, t0_max = np.deg2rad(np.min(theta0_g)), np.deg2rad(np.max(theta0_g))
    if t0_min < th00 - h_t0 and th00 + h_t0 < t0_max:
        Lt0 = (dim(de0, th00 + h_t0, tnac) - dim(de0, th00 - h_t0, tnac)) / (2*h_t0)
    elif th00 + 2*h_t0 < t0_max:
        Lt0 = (dim(de0, th00 + 2*h_t0, tnac) - dim(de0, th00, tnac)) / (2*h_t0)
    else:
        Lt0 = (dim(de0, th00, tnac) - dim(de0, th00 - 2*h_t0, tnac)) / (2*h_t0)

    # theta_nac (pure geometry/tables, no bounds)
    Ltn = (dim(de0, th00, tnac + h_tn) - dim(de0, th00, tnac - h_tn)) / (2*h_tn)

    return {
        "X_de": Lde[0], "Z_de": Lde[1], "M_de": Lde[2],
        "X_t0": Lt0[0], "Z_t0": Lt0[1], "M_t0": Lt0[2],
        "X_tn": Ltn[0], "Z_tn": Ltn[1], "M_tn": Ltn[2],
    }


def build_B(Xde, Zde, Mde, Xt0, Zt0, Mt0, Xtn, Ztn, Mtn,
            Zwd, Mwd, m, Iyy):
    """Control matrix consistent with build_A's state equations.
    Rows: (du_dot, w_dot, q_dot, dtheta_dot), cols: (delta_e, theta_0, theta_nac)."""
    d = m - Zwd
    return np.array([
        [Xde/m,                Xt0/m,                Xtn/m],
        [Zde/d,                Zt0/d,                Ztn/d],
        [(Mde + Mwd*Zde/d)/Iyy, (Mt0 + Mwd*Zt0/d)/Iyy, (Mtn + Mwd*Ztn/d)/Iyy],
        [0.0,                  0.0,                  0.0],
    ])


def state_matrices(speed, sol=None):
    """Trim + (A, B) at one flight speed. A is identical to full_A(speed)."""
    sol = solve_trim_p2(speed) if sol is None else sol
    der = aircraft_derivatives(sol)
    cder = control_derivatives(sol)
    tnac = sol["theta_nac"]
    Iyy = Iyya + (Iyyh - Iyya) * 2 * tnac / np.pi
    a0 = sol["x"][2]
    u0, w0 = sol["speed"]*np.cos(a0), sol["speed"]*np.sin(a0)
    A = build_A(der["X_u"], der["X_w"], der["X_q"],
                der["Z_u"], der["Z_w"], der["Z_q"], der["Z_wd"],
                der["M_u"], der["M_w"], der["M_q"], der["M_wd"],
                Mtot, Iyy, u0, w0, a0)
    B = build_B(cder["X_de"], cder["Z_de"], cder["M_de"],
                cder["X_t0"], cder["Z_t0"], cder["M_t0"],
                cder["X_tn"], cder["Z_tn"], cder["M_tn"],
                der["Z_wd"], der["M_wd"], Mtot, Iyy)
    return sol, A, B


def full_B(speed, sol=None):
    """Just the B matrix (matches full_A's states)."""
    return state_matrices(speed, sol)[2]


def output_matrix(sol):
    """C: states (du, w, q, dtheta) -> outputs (du, alpha, q, theta, gamma).
    dalpha = (u0*dw - w0*du)/V0^2 from alpha = atan2(w, u); gamma = theta - alpha."""
    a0 = sol["x"][2]
    V0 = sol["speed"]
    u0, w0 = V0*np.cos(a0), V0*np.sin(a0)
    dalpha_du, dalpha_dw = -w0/V0**2, u0/V0**2
    return np.array([
        [1.0,         0.0,        0.0, 0.0],
        [dalpha_du, dalpha_dw,    0.0, 0.0],
        [0.0,         0.0,        1.0, 0.0],
        [0.0,         0.0,        0.0, 1.0],
        [-dalpha_du, -dalpha_dw,  0.0, 1.0],
    ])

def step_response(speed, control, amplitude, T=60.0, n=3000, sol=None):
    """Linear response to a step of `amplitude` [rad] in `control`
    ('delta_e' | 'theta_0' | 'theta_nac') applied at t = 0.
    Returns (t, Y): Y columns (du [m/s], alpha [rad], q [rad/s],
    theta [rad], gamma [rad])."""
    import scipy.signal
    sol, A, B = state_matrices(speed, sol)
    col = {"delta_e": 0, "theta_0": 1, "theta_nac": 2}[control]
    b = (B[:, col] * amplitude).reshape(4, 1)
    C = output_matrix(sol)
    D = np.zeros((C.shape[0], 1))
    t = np.linspace(0.0, T, n)
    _, Y, _ = scipy.signal.lsim((A, b, C, D), np.ones((n, 1)), t)
    return t, Y


def plot_step(speed, control, amplitude=np.radians(1.0), T=60.0, n=3000, sol=None):
    """Step response in all five outputs (du, alpha, q, theta, gamma)."""
    t, Y = step_response(speed, control, amplitude, T, n, sol)
    panels = ((0, r"$\Delta u$ [m/s]", 1.0),
              (1, r"$\alpha$ [deg]", 180/np.pi),
              (2, r"$q$ [deg/s]", 180/np.pi),
              (3, r"$\theta$ [deg]", 180/np.pi),
              (4, r"$\gamma$ [deg]", 180/np.pi))
    fig, axes = plt.subplots(5, 1, figsize=(8, 9), sharex=True)
    for ax, (i, label, scale) in zip(axes, panels):
        ax.plot(t, Y[:, i]*scale)
        ax.axhline(0.0, color="0.6", lw=0.8)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("t [s]")
    ctrl = {"delta_e": r"$\delta_e$", "theta_0": r"$\theta_0$",
            "theta_nac": r"$\theta_{\mathrm{nac}}$"}[control]
    fig.suptitle(f"step in {ctrl} = {np.degrees(amplitude):.1f} deg, V = {speed:.0f} m/s")
    fig.tight_layout()
    return fig


def plot_all_steps(speed, amplitude=np.radians(1.0), T=60.0, n=3000):
    """The three required step plots at one flight condition."""
    sol = solve_trim_p2(speed)
    return {c: plot_step(speed, c, amplitude, T, n, sol=sol)
            for c in ("delta_e", "theta_0", "theta_nac")}

def print_trim_summary(status):
    print("trim sweep summary (cells per failure class):")
    for code, name in enumerate(STATUS_LABELS):
        n = int(np.sum(status == code))
        if n:
            print(f"  {name}: {n}")


def plot_trim(mu_grid, nac_grid, res, status):
    """Trim variables vs (mu, theta_nac). White cells: not trimmable."""
    nac_deg = np.rad2deg(nac_grid)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    panels = (("delta_e", r"$\delta_e$ [deg]"), ("theta_0", r"$\theta_0$ [deg]"),
              ("alpha", r"$\alpha$ [deg]"), ("theta_1s", r"$\theta_{1s}$ [deg]"))
    for ax, (key, label) in zip(axes.flat, panels):
        Z = np.rad2deg(res[key])
        Z = np.where(status == TRIMMED, Z, np.nan)
        pcm = ax.pcolormesh(mu_grid, nac_deg, Z.T, shading="nearest", cmap="viridis")
        fig.colorbar(pcm, ax=ax, label=label)
        ax.set_xlabel(r"$\mu$")
        ax.set_ylabel(r"$\theta_{\mathrm{nac}}$ [deg]")
        ax.set_title(label)
    fig.tight_layout()
    return fig


def plot_status(mu_grid, nac_grid, status):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    nac_deg = np.rad2deg(nac_grid)
    fig, ax = plt.subplots(figsize=(7, 5))
    cmap = ListedColormap(["#2ca02c", "#ff7f0e", "#d62728", "#9467bd", "#7f7f7f"])
    norm = BoundaryNorm(np.arange(-0.5, 5.5), cmap.N)
    pcm = ax.pcolormesh(mu_grid, nac_deg, status.T, shading="nearest",
                        cmap=cmap, norm=norm)
    cbar = fig.colorbar(pcm, ax=ax, ticks=np.arange(5))
    cbar.ax.set_yticklabels(STATUS_LABELS)
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"$\theta_{\mathrm{nac}}$ [deg]")
    ax.set_title("trim feasibility map")
    fig.tight_layout()
    return fig


def min_power_transition(mu_grid, nac_grid, res, status):
    """For each mu, the nacelle angle minimising required power."""
    mus, nacs, ratio = [], [], []
    for i in range(len(mu_grid)):
        jj_ok = np.where(status[i] == TRIMMED)[0]
        if jj_ok.size == 0:
            continue
        p = res["power_ratio"][i, jj_ok]
        j = jj_ok[np.nanargmin(np.where(np.isfinite(p), p, np.inf))]
        mus.append(mu_grid[i])
        nacs.append(np.rad2deg(nac_grid[j]))
        ratio.append(res["power_ratio"][i, j])
    return np.array(mus), np.array(nacs), np.array(ratio)


def plot_power(mu_grid, nac_grid, res, status):
    """Q6: power ratio over the sweep + along the min-power transition."""
    nac_deg = np.rad2deg(nac_grid)
    mus, nacs, ratio = min_power_transition(mu_grid, nac_grid, res, status)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    Z = np.where(status == TRIMMED, res["power_ratio"], np.nan)
    pcm = ax1.pcolormesh(mu_grid, nac_deg, Z.T, shading="nearest", cmap="magma")
    fig.colorbar(pcm, ax=ax1, label=r"$P_{req}/P_{avail}$")
    ax1.plot(mus, nacs, "o-", color="cyan", ms=4, label="min-power transition")
    ax1.set_xlabel(r"$\mu$")
    ax1.set_ylabel(r"$\theta_{\mathrm{nac}}$ [deg]")
    ax1.set_title("required / available power")
    ax1.legend()

    ax2.plot(mus * R * OMEGA, ratio, "o-", ms=4)
    ax2.axhline(1.0, color="r", ls="--", label="available power")
    ax2.set_xlabel("V [m/s]")
    ax2.set_ylabel(r"$P_{req}/P_{avail}$")
    ax2.set_title("along the min-power transition")
    ax2.legend()
    fig.tight_layout()
    return fig

#To find where the ripples come from
def plot_hub_load(col, fixed="theta0", at=10.0):
    """Plot one hub-load table as a 2D map over the two remaining axes.

    col: "CHx", "CT" or "CQ"
    fixed: which axis to hold constant: "theta0", "V" or "shaft"
    at: value of the fixed axis (nearest grid point is used)
    """
    data = np.loadtxt(DATA_FILE, delimiter=",", skiprows=1)
    theta0 = np.unique(data[:, 0])
    V = np.unique(data[:, 1])
    shaft = np.unique(data[:, 2])
    order = np.lexsort((data[:, 2], data[:, 1], data[:, 0]))
    grid = data[order, {"CHx": 3, "CT": 4, "CQ": 5}[col]].reshape(len(theta0), len(V), len(shaft))

    if fixed == "theta0":
        i = int(np.argmin(np.abs(theta0 - at)))
        Z, x, y = grid[i], V, shaft
        xl, yl, title = "V [m/s]", "shaft [deg]", f"theta0 = {theta0[i]:.0f} deg"
    elif fixed == "V":
        j = int(np.argmin(np.abs(V - at)))
        Z, x, y = grid[:, j], theta0, shaft
        xl, yl, title = "theta0 [deg]", "shaft [deg]", f"V = {V[j]:.0f} m/s"
    else:
        k = int(np.argmin(np.abs(shaft - at)))
        Z, x, y = grid[:, :, k], theta0, V
        xl, yl, title = "theta0 [deg]", "V [m/s]", f"shaft = {shaft[k]:.0f} deg"

    fig, ax = plt.subplots(figsize=(7, 5))
    pcm = ax.pcolormesh(x, y, Z.T, shading="nearest", cmap="magma")
    fig.colorbar(pcm, ax=ax, label=col)
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title(f"{col} ({title})")
    fig.tight_layout()
    return fig

def plot_trim_hub_load(loads, mu_grid, nac_grid, res, status, which="CQ"):
    """Hub load (CHx, CT or CQ) evaluated at each trimmed cell."""
    nac_deg = np.rad2deg(nac_grid)
    Z = np.full((len(mu_grid), len(nac_grid)), np.nan)
    for i, mu in enumerate(mu_grid):
        for j, tnac in enumerate(nac_grid):
            if status[i, j] != TRIMMED:
                continue
            x = [res["delta_e"][i, j], res["theta_0"][i, j], res["alpha"][i, j]]
            speed = mu * R * OMEGA
            query = [np.rad2deg(x[1]), speed, np.rad2deg(x[2] + tnac)]
            Z[i, j] = loads[which](query)[0]
    fig, ax = plt.subplots(figsize=(7, 5))
    pcm = ax.pcolormesh(mu_grid, nac_deg, Z.T, shading="nearest", cmap="magma")
    fig.colorbar(pcm, ax=ax, label=which + " at trim")
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel(r"$\theta_{\mathrm{nac}}$ [deg]")
    ax.set_title(which + " along the trim solutions")
    fig.tight_layout()
    return fig

def load_hub_loads(path=DATA_FILE):
    """Load tabulated hub loads and return per-load interpolators.

    Query points are (theta0 [deg], V [m/s], shaft_pitch [deg]).
    """
    data = np.loadtxt(path, delimiter=",", skiprows=1)

    theta0 = np.unique(data[:, 0])   # slowest-varying axis
    V      = np.unique(data[:, 1])
    shaft  = np.unique(data[:, 2])   # fastest-varying axis
    n0, n1, n2 = len(theta0), len(V), len(shaft)
    assert data.shape[0] == n0 * n1 * n2, "grid is not complete"

    # sort into C order (theta0, V, shaft) then reshape to the grid
    order = np.lexsort((data[:, 2], data[:, 1], data[:, 0]))
    points = (theta0, V, shaft)

    loads = {}
    for name, col in (("CHx", 3), ("CT", 4), ("CQ", 5)):
        values = data[order, col].reshape(n0, n1, n2)
        loads[name] = RegularGridInterpolator(points, values,
                                              bounds_error=True,
                                              fill_value=None)
    return theta0, V, shaft, loads


def sweep(func, alpha_deg, part):
    """Evaluate a scalar coefficient function over a range of angles in degrees."""
    return np.array([func(np.radians(a), part) for a in alpha_deg])

def plot_lift():
    fig, ax = plt.subplots(figsize=(8, 5))
    a_wb = np.linspace(-30, 90, 241)    # wing-body: linear to deep stall
    a_t  = np.linspace(-90, 90, 361)    # tail: full range to show odd symmetry
    ax.plot(a_wb, sweep(lift_coefficient, a_wb, "wing"), label="wing-body")
    ax.plot(a_t,  sweep(lift_coefficient, a_t, "tail"), label="tail")
    for a in (a1_wb, a3_wb):
        ax.axvline(np.degrees(a), ls="--", c="blue", lw=0.8)
    for a in (a1_t, a3_t):
        ax.axvline(np.degrees(a), ls="--", c="red", lw=0.8)
    ax.set_xlabel("angle of attack [deg]")
    ax.set_ylabel(r"$C_L$")
    ax.legend()
    ax.grid(True)
    return fig

def plot_drag():
    fig, ax = plt.subplots(figsize=(8, 5))
    a_wb = np.arange(-30, 91, 0.5)
    a_t  = np.arange(-90, 91, 0.5)
    a_n  = np.arange(-90, 91, 0.5)
    ax.plot(a_wb, sweep(drag_coeff, a_wb, "wing"),    label="wing-body")
    ax.plot(a_t,  sweep(drag_coeff, a_t, "tail"),     label="tail")
    ax.plot(a_n,  sweep(drag_coeff, a_n, "nacelle"),  label="nacelle")
    ax.axhline(CDmax, ls="--", c="gray", lw=0.8, label=r"$C_{D,max}$")
    ax.set_xlabel("angle of attack [deg]")
    ax.set_ylabel(r"$C_D$")
    ax.legend()
    ax.grid(True)
    return fig
#### DRAW A PLANE

ARTIC  = np.array([lnac, 0.0])
FUS_CG = np.array([lcg, zc])
def shaft_dir(tnac):
    """Unit vector along the shaft, body axes (x aft, z up)."""
    return np.array([-np.cos(tnac), np.sin(tnac)])

def nacelle_cg(tnac):
    return ARTIC + l2 * shaft_dir(tnac)

def total_cg(tnac):
    return (Mfus * FUS_CG + 2 * Mnac * nacelle_cg(tnac)) / Mtot


FUSELAGE = np.array([
    [-2.9,  0.1],   # nose tip
    [-1.0,  1.0],
    [ 1.8,  1.0],
    [ 5.0,  0.4],
    [ 7.0,  0.9],   # tail tip
    [ 7.0,  0.2],
    [ 5.0, -0.4],
    [ 1.0, -1.1],
    [-1.5, -1.1],
    [-2.6, -0.5],
])

def draw(angles_deg=(0, 45, 90)):
    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.fill(FUSELAGE[:, 0], FUSELAGE[:, 1], color="0.85", zorder=1)
    ax.plot([0.0, 1.0], [-0.3, -0.3], lw=8, color="0.6", zorder=2)  # wing
    ax.plot([lt, lt], [0.2, 1.0], lw=8, color="0.6", zorder=2)      # tail

    for i, a in enumerate(np.radians(angles_deg)):
        c = plt.cm.viridis(i / max(len(angles_deg) - 1, 1))
        hub = ARTIC + lhub * shaft_dir(a)
        ax.plot([ARTIC[0], hub[0]], [ARTIC[1], hub[1]], color=c, lw=3,
                label=f"nacelle {np.degrees(a):.0f} deg")
        ax.plot(*nacelle_cg(a), "o", color=c, ms=6)
        ax.plot(*total_cg(a), "*", color=c, ms=15)

    # total CG locus over all nacelle angles (it comes out as a circular arc)
    th = np.radians(np.linspace(0, 180, 200))
    loc = np.array([total_cg(t) for t in th])
    ax.plot(loc[:, 0], loc[:, 1], "k--", lw=1, label="total CG locus")

    # the only shaft direction whose line passes through the total CG:
    # the articulation -> fuselage CG direction, extended both ways
    d = FUS_CG - ARTIC
    line = np.array([ARTIC - 1.5 * d, ARTIC + 3 * d])
    ax.plot(line[:, 0], line[:, 1], color="crimson", lw=1.5,
            label="shaft direction for CG on thrust line")

    ax.plot(*FUS_CG, "k+", ms=14, mew=2)
    ax.annotate("CG without nacelles", FUS_CG, (FUS_CG[0] + 0.2, FUS_CG[1] - 0.0))
    ax.plot(*ARTIC, "ks", ms=8)
    ax.annotate("tilt articulation", ARTIC, (ARTIC[0] + 0.2, ARTIC[1] + 0.0))

    ax.set_aspect("equal")
    ax.set_xlabel("x [m] aft of datum")
    ax.set_ylabel("z [m] up")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    return fig

def split_modes(lams):
    """Split eigenvalues into oscillatory pairs (sigma, omega) and real roots.
    Pairs sorted by ascending frequency: first = phugoid-like, second = short-period-like."""
    lams = np.asarray(lams, dtype=complex)
    lams = lams[np.isfinite(lams.real)]
    used = np.zeros(lams.size, dtype=bool)
    pairs, reals = [], []
    for i, lam in enumerate(lams):
        if used[i]:
            continue
        used[i] = True
        if abs(lam.imag) > 1e-9:
            cand = np.where(~used)[0]
            j = int(cand[np.argmin(np.abs(lams[cand] - np.conj(lam)))])
            used[j] = True
            pairs.append((lam.real, abs(lam.imag)))
        else:
            reals.append(lam.real)
    pairs.sort(key=lambda p: p[1])   # ascending frequency
    reals.sort()
    return pairs, reals

def mode_eigs(speeds):
    """Eigenvalues of full A over speeds. Rows are NaN where trim fails."""
    eigs = np.full((len(speeds), 4), np.nan, dtype=complex)
    for i, s in enumerate(speeds):
        try:
            eigs[i] = np.linalg.eigvals(full_A(s))
        except Exception:
            pass
    return eigs

def plot_modes(speeds):
    """Q5 P2: eigenvalue locus + (T, T_1/2) vs mu."""
    speeds = np.asarray(speeds, dtype=float)
    mu = speeds / (R * OMEGA)
    eigs = mode_eigs(speeds)
    n = len(speeds)

    T     = np.full((n, 2), np.nan)   # oscillatory periods
    Thalf = np.full((n, 2), np.nan)   # oscillatory half-lives
    Thalfr = np.full((n, 2), np.nan)  # real-root half-lives
    for i, lams in enumerate(eigs):
        pairs, reals = split_modes(lams)
        for k, (sig, w) in enumerate(pairs[:2]):
            T[i, k]     = 2 * np.pi / w
            Thalf[i, k] = np.log(2) / abs(sig)
        for k, lam in enumerate(reals[:2]):
            if lam < 0:
                Thalfr[i, k] = np.log(2) / abs(lam)

    fig = plt.figure(figsize=(12, 5))
    gs = fig.add_gridspec(2, 2, width_ratios=(1.2, 1))

    # root locus, colored by mu
    ax = fig.add_subplot(gs[:, 0])
    flat = eigs.ravel()
    mu_flat = np.repeat(mu, eigs.shape[1])
    sc = ax.scatter(flat.real, flat.imag, c=mu_flat, cmap="viridis", s=12)
    fig.colorbar(sc, ax=ax, label=r"$\mu$")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel(r"$\mathrm{Re}(\lambda)$ [1/s]")
    ax.set_ylabel(r"$\mathrm{Im}(\lambda)$ [1/s]")
    ax.set_title("root locus along the transition")
    ax.grid(True, alpha=0.3)

    labels = ("low-frequency mode", "high-frequency mode")
    ax = fig.add_subplot(gs[0, 1])
    for k in range(2):
        ax.plot(mu, T[:, k], label=labels[k])
    ax.set_ylabel(r"$T = 2\pi/|\omega|$ [s]")
    ax.set_title("period")
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = fig.add_subplot(gs[1, 1])
    for k in range(2):
        ax.plot(mu, Thalf[:, k], label=labels[k])
        ax.plot(mu, Thalfr[:, k], "--", color=f"C{k}", alpha=0.6)
    ax.set_ylabel(r"$T_{1/2} = \ln 2 / |\sigma|$ [s]")
    ax.set_xlabel(r"$\mu$")
    ax.set_title("half-life (dashed = real roots)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig

def main() -> None:
    print("Hello from aero!")
    # calls
    # fig1 = plot_lift()
    # fig1.savefig("cl_polars.png", dpi=150)
    # fig2 = plot_drag()
    # fig2.savefig("cd_polars.png", dpi=150)

    # usage
    # theta0_grid, V_grid, shaft_grid, loads = load_hub_loads()
    # CT = loads["CT"]
    # print(CT([10.0, 40.0, 60.0]))   # theta0 = 10 deg, V = 40 m/s, shaft = 60 deg

    # sol_angle = find_trim().root * 180 / np.pi
    # print(sol_angle)
    # fig = draw((0, 45, 90, 90 - sol_angle))
    # mu_grid, nac_grid, res, status = solve_general_trim(n_mu=180, n_nac=180)
    # print_trim_summary(status)
    # fig_trim = plot_trim(mu_grid, nac_grid, res, status)
    # fig_status = plot_status(mu_grid, nac_grid, status)
    # fig_power = plot_power(mu_grid, nac_grid, res, status)
    # fig_cq = plot_trim_hub_load(loads, mu_grid, nac_grid, res, status, "CQ")
    # speeds = [95]
    # print(find_rotorless_eigen_values(speeds))
    # print(np.linalg.eigvals([
    #     [-2.18618276e-02, 4.53202362e-02, 0.00000000e+0, -9.81000000e+00],
    #     [-1.84855632e-0, -7.69788897e-01, 9.37295740e+01, 0.00000000e+00],
    #     [-1.11472048e-0, -3.51281950e-0, -3.28550618e+00, 0.00000000e+00],
    #     [0.00000000e+00, 0.00000000e+00, 1.00000000e+00, 0.00000000e+00]]
    # ))
    # 
    # speeds = np.linspace(5, 95, 100)
    # fig = plot_modes(speeds)    
    figs = plot_all_steps(speed=95.0, amplitude=np.radians(1.0), T=60.0)
    figs["delta_e"].savefig("step_de_95.png", dpi=150)
    figs["theta_0"].savefig("step_t0_95.png", dpi=150)
    figs["theta_nac"].savefig("step_tnac_95.png", dpi=150)
    figs = plot_all_steps(speed=60.0, amplitude=np.radians(1.0), T=60.0)
    figs["delta_e"].savefig("step_de_60.png", dpi=150)
    figs["theta_0"].savefig("step_t0_60.png", dpi=150)
    figs["theta_nac"].savefig("step_tnac_60.png", dpi=150)
    figs = plot_all_steps(speed=5.0, amplitude=np.radians(1.0), T=10.0)
    figs["delta_e"].savefig("step_de_5.png", dpi=150)
    figs["theta_0"].savefig("step_t0_5.png", dpi=150)
    figs["theta_nac"].savefig("step_tnac_5.png", dpi=150)
    plt.show()
