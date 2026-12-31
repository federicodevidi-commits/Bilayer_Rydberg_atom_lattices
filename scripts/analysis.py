# %%
import os
os.chdir(r"C:\Users\feded\ThesisCode")
print(os.getcwd())
from qtealeaves.tensors import TensorBackend
from my_simulations import my_functions
from my_simulations.wrapper import SimManager
from my_simulations.simulationBilayer import VdWBilayer 

import numpy as np
from my_simulations import phase_transitions as pt
import matplotlib.pyplot as plt
from qtealeaves import operators, observables
from qtealeaves.tooling.mapping import GeneralizedHilbertCurveMap, HilbertCurveMap, SnakeMap
# %%

#phase transition to observe
ph_t=pt.Z2p_shift
folder0=ph_t["transition_name"]
var=ph_t["var"]
cls=ph_t["cls"]
#specific simulation

p={
    "L":[8,8],
    "detuning": 4.00,
    "Rb":1.15,
    "shift" : [0.5,0.5,0.2]
} 

if p["L"]==[8,8]: curve = "HilbertCurveMap"
else : curve = "GeneralizedHilbertCurveMap"
sim_p = {
    "map_type" : curve,
    "Ansatz" : 5,
    "has_obc" : [False,False],
    "MR" : 3.20,
    "chi" : 170
    }

 # %%
density_u, density_d = my_functions.pr_density(cls, p, sim_p, folder0)

#%%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
im1 = ax1.imshow(
    density_u,
    origin="lower",
    cmap="viridis",
    vmin=0,
    vmax=1
)
ax1.set_title("Upper plane density")

im2 = ax2.imshow(
    density_d,
    origin="lower",
    cmap="viridis",
    vmin=0,
    vmax=1
)

ax2.set_title("Lower plane density")
    # One common colorbar
sh=p["shift"][2]
det=p["detuning"]
chi=sim_p["chi"]
MR=sim_p["MR"]
#fig.suptitle(rf"$\Delta/\Omega={det:.2f}$", fontsize=16)

ax1.tick_params(axis="both", labelsize=14)
ax2.tick_params(axis="both", labelsize=14)

cbar = fig.colorbar(im1, ax=[ax1, ax2], label="Density")

# Increase tick label size
cbar.ax.tick_params(labelsize=14)

# Increase colorbar label size
cbar.set_label(r"$\langle n\rangle$", fontsize=18)
cbar.ax.tick_params(
    labelsize=14,
    width=1.5,
    length=5
)

#%%
plt.imshow(density_u-density_d)
plt.colorbar(im1, ax=[ax1, ax2], label="Density")

# %%

my_functions.energy_convergence(sim_p, p,var, folder0)


# %%
condition = lambda p, sim_p, tt1, tt2: (
    tt2["has_obc"] == sim_p["has_obc"]
    and tt1["L"] == p["L"]
    and (tt2["chi"] == 110 or tt2["chi"] == 200 or tt2["chi"] == 70 or tt2["chi"] == 90)
    
    #and tt1["shift"][1] > 0.18
    and tt2["MR"] == 2.83
    and tt2["map_type"] != "SnakeMap"
)
#%%
# Energy data
s = np.array([
    0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34,
    0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50
])

single_stripe = np.array([
    -108.04610236963,
    -108.14312924179,
    -108.2426378132,
    -108.34314537784,
    -108.36970939053,
    -108.46389519225,
    -108.55453384967,
    -108.64029217629,
    -108.71992891168,
    -108.7923118654,
    -108.85643306616,
    -108.91142186429,
    -108.95655597265,
    -108.99127045738,
    -109.01516470511,
    -109.02800739872
])

double_stripe = np.array([
    -107.6142777395,
    -107.66279117558,
    -107.71254546129,
    -107.76279924361,
    -107.77608124995,
    -107.82317415081,
    -107.86849347952,
    -107.91137264283,
    -107.95119101053,
    -107.98738248739,
    -108.01944308777,
    -108.04693748683,
    -108.06950454101,
    -108.08686178338,
    -108.09880890724,
    -108.10523025405
])

fig, ax = plt.subplots(figsize=(9, 6))

# Single and double stripe
ax.plot(s, single_stripe, "-o", linewidth=2,
        label="Single stripe")

ax.plot(s, double_stripe, "-s", linewidth=2,
        label="Double stripe")

# Additional curves from prototype2
x_en, y_en, Length = my_functions.prototype2(
    cls, sim_p, p, var, folder0,
    my_functions.Energy, condition
)

order = sorted(
    range(len(Length)),
    key=lambda i: Length[i][1],
    reverse=True
)

for i in order:
    L = Length[i]
    ax.plot(
        x_en[i], y_en[i], "-o",
        label=rf"Simulation, $\chi$={L[1]}"
    )

ax.set_xlabel(r"$s$", fontsize=18)
ax.set_ylabel("Energy", fontsize=18)
ax.tick_params(axis="both", labelsize=14)
ax.legend(fontsize=12)

plt.tight_layout()
plt.show()
#%%
x_en, y_en, Length = my_functions.prototype2(cls,sim_p,p,var,folder0,my_functions.entropy,condition)
order = sorted(range(len(Length)), key=lambda i: Length[i][1], reverse=True)
print(x_en)
print(y_en)
for i in order:
    L = Length[i]
    plt.plot(
        x_en[i], y_en[i], "-o",
        label=rf"L={L[0][0]}, chi={L[1]}"
    )

plt.legend(fontsize=14)
plt.xlabel(r"$\Delta$",fontsize=18)
plt.ylabel("Entropy",fontsize=18)
plt.tick_params(axis='both', labelsize=14)
#plt.xlim(0.55, 2.05)
plt.show()
#%%
for i in order:
    L = Length[i]

    max_idx = np.argmax(y_en[i])

    print(f"L={L[0][0]}, chi={L[1]}")
    print(f"Maximum entropy = {y_en[i][max_idx]}")
    print(f"Position (dz/a) = {x_en[i][max_idx]}")
    print("----------------------")

# %%
# Extract the position of the maximum entropy for each L
L_values = []
x_max_values = []

for i in order:
    x = np.asarray(x_en[i],)
    y = np.asarray(y_en[i])

    # Index of the maximum entropy
    idx_max = np.argmax(y)

    L = Length[i][0][0]

    L_values.append(L)
    x_max_values.append(x[idx_max])

L_values = np.asarray(L_values, dtype=float)
x_max_values = np.asarray(x_max_values, dtype=float)

# Sort by increasing system size
idx_sort = np.argsort(L_values)
L_values = L_values[idx_sort]
x_max_values = x_max_values[idx_sort]

# Plot the maximum position against 1/L
plt.figure()
y_Binder=np.array([1.347761, 1.205528, 1.090885])
plt.plot(1 / L_values, x_max_values, "o-", markersize=7, label=r"$\Delta_{max}$ from entropy peak")
plt.plot(1 / L_values, y_Binder, "o-", markersize=7, label=r"$\Delta_{max}$ from Binder cumulant")


plt.xlabel(r"$1/L$", fontsize=18)
plt.ylabel(r"$\Delta$", fontsize=18)
plt.tick_params(axis="both", labelsize=14)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=14)
plt.show()

#%%
x_U4, y_U4, Length = my_functions.prototype2(cls,sim_p,p,var,folder0,my_functions.Binder,condition)

order = sorted(range(len(Length)), key=lambda i: Length[i][1], reverse=True)

for i in order:
    L = Length[i]
    plt.plot(
        x_U4[i], y_U4[i], "-o",
        label=rf"L={L[0][0]}, $\chi$={L[1]}"
    )

plt.legend(fontsize=14)
plt.xlabel(r"$\Delta$",fontsize=18)
plt.ylabel("U4",fontsize=18)
plt.tick_params(axis='both', labelsize=14)
#plt.xlim(0.55, 2.05)
plt.show()
#%%
x_crr, y_crr, Length = my_functions.prototype2(cls,sim_p,p,var,folder0,my_functions.corr_obs,condition)
#%%
order = sorted(range(len(Length)), key=lambda i: Length[i][1], reverse=True)

for i in order:
    L = Length[i]
    plt.plot(
        x_crr[i], y_crr[i], "-o",
        label=rf"L={L[0][0]}, $\chi$={L[1]}"
    )
plt.legend(fontsize=14)
plt.xlabel(r"$dz$",fontsize=18)
plt.ylabel(r"$\Sigma$",fontsize=18)
plt.tick_params(axis='both', labelsize=14)
#plt.xlim(0.5, 2.0)
plt.show()
#%%
#Fourier transform of the correlator density_up-density_d
sim_p["K"]=[np.pi,np.pi]
x_val1, y_val1, Length = my_functions.prototype2(cls,sim_p,p,var,folder0,my_functions.Fourier_n1_n2,condition)

#%%

order = sorted(range(len(Length)), key=lambda i: Length[i][1], reverse=True)

for i in order:
    L = Length[i]
    plt.plot(
        x_val1[i], y_val1[i], "-o",
        label=rf"L={L[0][0]}, $\chi$={L[1]}"
    )
plt.legend(fontsize=14)
plt.xlabel(r"$\Delta$",fontsize=18)
plt.ylabel(r"$S(\pi,\pi$)", fontsize=18)
plt.tick_params(axis='both', labelsize=14)
#plt.xlim(0.52, 2.05)
#plt.ylim(0, 0.4)
plt.show()
#%%
fig, ax1 = plt.subplots(figsize=(8, 6))

# Second vertical axis
ax2 = ax1.twinx()

# Sort according to chi
order = sorted(range(len(Length)), key=lambda i: Length[i][1], reverse=True)

# Plot Sigma on the left axis
for i in order:
    L = Length[i]
    ax1.plot(
        x_crr[i], y_crr[i], "-o",
        label=rf"$\Sigma$, $L$={L[0][0]}"
    )

# Plot S(pi,pi) on the right axis
for i in order:
    L = Length[i]
    ax2.plot(
        x_val1[i], y_val1[i], "--s",
        label=rf"$S(\pi,\pi)$, $L$={L[0][0]}"
    )

# Axis labels
ax1.set_xlabel(r"$\Delta$", fontsize=22)
ax1.set_ylabel(r"$\Sigma$", fontsize=22)
ax2.set_ylabel(r"$S(\pi,\pi)$", fontsize=22)

# Tick parameters
ax1.tick_params(axis='both', labelsize=18)
ax2.tick_params(axis='y', labelsize=18)

# Combine legends from both axes
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(
    lines1 + lines2,
    labels1 + labels2,
    fontsize=18,
    loc="best"
)
# Vertical line
ax1.axvline(0.53, color='black', linestyle=':', linewidth=1.5)
ax1.legend(
    lines1 + lines2,
    labels1 + labels2,
    fontsize=14,
    loc="center left"
)
plt.tight_layout()
plt.show()
#plt.xlim(0.03,0.26)
#%%
condition1 = lambda p, sim_p, tt1, tt2: (
    tt2["has_obc"] == sim_p["has_obc"]
    and tt1["L"] == p["L"]
    and tt2["chi"] == sim_p["chi"]
    and tt1["shift"] == p["shift"]
    and tt2["map_type"] != "SnakeMap"
    and tt1["detuning"]==p["detuning"]
)

K_1=2*np.pi/p["L"][0]*np.arange(0,p["L"][0])
op=np.zeros([len(K_1),len(K_1)])
for ii,kx in enumerate(K_1):
    for jj,ky in enumerate(K_1):
        sim_p["K"]=[kx,ky]
        x_val1, y_val1 = my_functions.prototype1(cls,sim_p,p,var,folder0,my_functions.Fourier_n1_n2,condition1)
        op[ii,jj]=y_val1[0]
#%%
L = 8

fig, ax = plt.subplots()

im = ax.imshow(
    4*op,
    origin="lower",
    extent=[
        -np.pi/L, (2*L-1)*np.pi/L,
        -np.pi/L, (2*L-1)*np.pi/L,

    ],
    aspect="equal",
    vmin=0,
    vmax=1,
    cmap='viridis'
)

ticks = np.arange(0, 11, 2) * np.pi/5

ticks = [0, np.pi/2, np.pi, 3*np.pi/2]

tick_labels = [
    r"$0$",
    r"$\frac{\pi}{2}$",
    r"$\pi$",
    r"$\frac{3\pi}{2}$"
]

ax.set_xticks(ticks)
ax.set_yticks(ticks)

ax.set_xticklabels(tick_labels, fontsize=18)
ax.set_yticklabels(tick_labels, fontsize=18)

ax.set_xlabel(r"$k_x$", fontsize=20)
ax.set_ylabel(r"$k_y$", fontsize=20)

cbar = fig.colorbar(im, ax=ax)
cbar.set_label(r"$4\times S(\mathbf{k})$", fontsize=18)
cbar.ax.tick_params(labelsize=12)

plt.show()

plt.show()
#%%
x_M2, y_M2 = my_functions.prototype1(cls,sim_p,p,var,folder0,my_functions.M2_test,condition)



# %%
#fourier transfor along x,y,z directions
sim_p["K"]=[0,0,0]
x_ff, y_ff, Length = my_functions.prototype2(cls,sim_p,p,var,folder0,my_functions.fourier_n1_,condition)


order = sorted(range(len(Length)), key=lambda i: Length[i][1], reverse=True)

for i in order:
    L = Length[i]
    plt.plot(
        x_ff[i], y_ff[i], "-o",
        label=rf"L={L[0][0]}, $\chi$={L[1]}"
    )
plt.legend(fontsize=14)
plt.xlabel(r"$dz$",fontsize=18)
plt.ylabel("Average density",fontsize=18)
plt.tick_params(axis='both', labelsize=14)
#plt.xlim(0.5, 2.0)
plt.show()
# %%
#Test for the Binder cumulant
plt.scatter(x_val1,y_val1)
plt.scatter(x_val1,y_M2)
#print(y_M2[5 :]/y_val1[5 :])

# %%
x_Z4_sz, y_Z4_sz, Length = my_functions.prototype2(cls,sim_p,p,var,folder0,my_functions.Z4_sz_crr,condition)
#x_Z4_spm, y_Z4_spm, Length = my_functions.prototype2(cls,sim_p,p,var,folder0,my_functions.Z4_sz_crr,condition)

order = sorted(range(len(Length)), key=lambda i: Length[i][1], reverse=True)
#%%
for i in order:
    L = Length[i]
    plt.plot(
        x_Z4_sz[i], y_Z4_sz[i], "-o",
        label=rf"L={L[0][0]}, $\chi$={L[1]}"
    )
plt.legend(fontsize=14)
plt.xlabel(r"$s$",fontsize=18)
plt.ylabel(r"$\langle n n\rangle_{\perp}$",fontsize=18)
plt.tick_params(axis='both', labelsize=14)
#plt.xlim(0.5, 2.0)
plt.show()

# %%

crr_dct=my_functions.correlations(cls,p,sim_p,folder0)
nd = crr_dct["nd"]
nu_nd = crr_dct["nu_nd"]
sx_u = crr_dct["sx_u"]
spu_smd = crr_dct["spu_smd"]
print(((nd[2,1])),"density")
print(spu_smd[2,1,2,1],"spsm")
print(sx_u[2,1])
print("nu_nd",np.sqrt(nu_nd[2,1,2,1]))
a=np.sqrt(2*spu_smd[2,1,2,1])
b=np.sqrt(1-2*nd[2,1])
g=0
print(a,b,g)
print(-(a*(b+g))*np.sqrt(2))
# %%
#sim_p["K"]=[np.pi,np.pi]
sim_p["K"]=[0,0,0]
x_f, y_f, Length = my_functions.prototype2(cls,sim_p,p,var,folder0,my_functions.fourier_n1_,condition)
# %%
for i, L in enumerate(Length):
    # Pass the i-th array for both x and y
    plt.scatter(x_f[i], abs(y_f[i]), label=f"L={L}")
plt.legend()
plt.xlabel("dz")
plt.ylabel("Average density",fontsize=14)
#plt.xlim(0.5,1.8)
#plt.ylim(0,0.50)
plt.show()

# %%
#finite size scaling
#(Delta-Delta_0)*L**(0*1/0.632), abs(op)*L**(0*0.29/0.632)
for i, L in enumerate(Length):
    # Pass the i-th array for both x and y
    plt.scatter((x_f[i]-1.0)*L[0]**(0*1/0.632), abs(y_f[i])*L[0]**(0*0.29/0.632), "-o", label=f"L={L}")
plt.legend()
plt.title("Binder cumulant")
plt.xlabel("X Variable")
plt.ylabel("U4")
#plt.xlim(-0.5,0.5)
#plt.ylim(0,0.30)
plt.show()

# %%

def Vdip(r):
    return 1.15**6/r**6

def E2O(p):
    Delta=p["detuning"]
    dz=p["shift"][2]
    L=p["L"]
    E01=Delta-4*Vdip(1)-Vdip(dz)-4*Vdip(np.sqrt(2+dz**2))-8*Vdip(np.sqrt(5))-4*Vdip(np.sqrt(4+dz**2))
    E02=4*Vdip(np.sqrt(1+dz**2))+4*Vdip(np.sqrt(2))+4*Vdip(2)+4*Vdip(2*np.sqrt(2))+8*Vdip(np.sqrt(5+dz**2))-Delta
    E=-174.03-L[0]*L[1]*(4-Delta)+0.5**2*(1/E01+1/E02)*L[0]*L[1]
    return E
    
# %%

height, E1, E2, E_base=my_functions.energy_approx(cls,sim_p,p,var,folder0=folder0)
plt.scatter(height,E1,label="TTN")
plt.scatter(height,E2,label=r"$2^{nd}$ Order perturbation theory")
plt.scatter(height,E_base,label="Non corrected energy")
plt.xlim(2.5,4.5)
plt.ylim(-220,-90)
plt.ylabel("Energy",fontsize=14)
plt.xlabel("$\Delta/\Omega$",fontsize=14)
plt.tick_params(axis='both', labelsize=14)
plt.legend(loc="lower left")
# %%
print(np.arange(10))
# %%
print(0.5+2.5*3.5/9-3.5/9*np.arange(9))
# %%
print(np.linspace(0.5,4,10))

# %%
import numpy as np
from scipy.special import comb

m = np.zeros((5, 5))

for i in range(5):
    for j in range(i):
        m[i, j] = comb(i, j)

print(m)

# %%
for i in range(1,9):
    if np.mod(i,2):print(-1)
        
    else:
        print(1)
# %%

from qtealeaves.tooling.mapping import GeneralizedHilbertCurveMap, HilbertCurveMap, SnakeMap
H1=GeneralizedHilbertCurveMap(2,[6,6])
H1.show_map()
# %%
import numpy as np
print(np.linspace(0.5,4,10))
# %%
def V(Rb,r):
    return Rb**6/r**6

print(V(1.4,np.sqrt(1+0.4**2)-V(1.4,1)))


#%%

x_crr, y_crr, Length = my_functions.prototype2(cls,sim_p,p,var,folder0,my_functions.corr_obs_light,condition)

# %%
for i, L in enumerate(Length):
    # Pass the i-th array for both x and y
    plt.scatter(x_crr[i], 2*y_crr[i], label=f"L={L[0]},chi={L[1]:}")
plt.legend()
#plt.title("Entropy")
plt.xlabel("dz/a",fontsize=14)
plt.ylabel(r"$\frac{2}{N}\sum\langle\sigma^+_u\sigma^-_{d}\rangle$",fontsize=14)
#plt.xlim(1.12,1.52)
plt.tick_params(axis='both', labelsize=14)
plt.show()

# %%

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.interpolate import PchipInterpolator

# Store the pseudocritical points
Dmax_values = []
critical_points = []
max_slopes = []

# Loop over the three Binder cumulant curves
for i in range(len(Length)):

    # Extract and sort data
    x = np.asarray(x_U4[i], dtype=float)
    y = np.asarray(y_U4[i], dtype=float)

    idx = np.argsort(x)
    x = x[idx]
    y = y[idx]

    # Maximum bond dimension
    Dmax = float(Length[i][1])

    # Cubic spline interpolation
    spline = PchipInterpolator(x, y)


    # Derivative of the interpolated curve
    derivative = spline.derivative()

    # Find maximum absolute slope
    x_grid = np.linspace(x.min(), x.max(), 5000)
    slopes = np.abs(derivative(x_grid))

    j = np.argmax(slopes)

    # Refine maximum around the best grid point
    left = x_grid[max(0, j-1)]
    right = x_grid[min(len(x_grid)-1, j+1)]

    result = minimize_scalar(
        lambda z: -abs(derivative(z)),
        bounds=(left, right),
        method='bounded'
    )

    xc = result.x
    max_slope = abs(derivative(xc))

    Dmax_values.append(Dmax)
    critical_points.append(xc)
    max_slopes.append(max_slope)

    print(f"Dmax = {Dmax:.0f}, "
          f"xc = {xc:.6f}, "
          f"maximum slope = {max_slope:.6f}")


# Convert to numpy arrays
Dmax_values = np.array(Dmax_values)
critical_points = np.array(critical_points)

# Plot pseudocritical points against 1/Dmax
inv_Dmax = 1.0 / Dmax_values

# Sort points by inverse bond dimension
idx = np.argsort(inv_Dmax)
inv_Dmax = inv_Dmax[idx]
critical_points = critical_points[idx]

# Linear extrapolation to infinite bond dimension
coefficients = np.polyfit(inv_Dmax, critical_points, 1)

# Critical point at 1/Dmax = 0
xc_infinite = np.polyval(coefficients, 0)

# Fit line
x_fit = np.linspace(0, inv_Dmax.max()*1.1, 200)
y_fit = np.polyval(coefficients, x_fit)

# Plot
plt.figure(figsize=(7, 5))

plt.scatter(inv_Dmax, critical_points,
            color='red', s=80, label='Pseudocritical points')

plt.plot(x_fit, y_fit, '--', color='black',
         label='Linear extrapolation')

plt.scatter(0, xc_infinite, color='blue',
            s=100, zorder=5,
            label=rf'$\Delta_c/\Omega={xc_infinite:.6f}$')

plt.xlabel(r'$1/D_{\max}$', fontsize=18)
plt.ylabel(r'$\Delta_c/\Omega$', fontsize=18)
plt.tick_params(axis='both', labelsize=14)

plt.legend(fontsize=12)
plt.tight_layout()
plt.show()

print("\nExtrapolated critical point:")
print(f"Delta_c/Omega = {xc_infinite:.8f}")

plt.figure(figsize=(8, 5))

for i in range(len(Length)):
    x = np.asarray(x_U4[i], dtype=float)
    y = np.asarray(y_U4[i], dtype=float)

    plt.plot(x, y, '-o', label=rf'$\chi={Length[i][1]}$')

    # Mark the corresponding pseudocritical point
    plt.axvline(critical_points[i], linestyle=':',
                alpha=0.6)

plt.xlabel(r'$\Delta/\Omega$', fontsize=18)
plt.ylabel(r'$U_4$', fontsize=18)
plt.legend(fontsize=13)
plt.show()
# %%
plt.figure(figsize=(8, 5))

for i in range(len(Length)):

    x = np.asarray(x_U4[i], dtype=float)
    y = np.asarray(y_U4[i], dtype=float)

    idx = np.argsort(x)
    x, y = x[idx], y[idx]

    # Cubic spline
    spline = CubicSpline(x, y)

    x_smooth = np.linspace(x.min(), x.max(), 1000)
    y_smooth = spline(x_smooth)

    # Original data
    plt.plot(x, y, 'o', markersize=5)

    # Spline fit
    plt.plot(x_smooth, y_smooth, '-',
             label=rf'$\chi={Length[i][1]}$')

    # Maximum slope point
    plt.plot(critical_points[i],
             spline(critical_points[i]),
             'r*', markersize=13)

plt.xlabel(r'$\Delta/\Omega$', fontsize=18)
plt.ylabel(r'$U_4$', fontsize=18)
plt.tick_params(axis='both', labelsize=14)
handles, labels = plt.gca().get_legend_handles_labels()

plt.legend(handles[::-1], labels[::-1], fontsize=13)

plt.xlim(0.8, 1.4)
plt.tight_layout()
plt.show()
# %%
results = []

for i in range(len(Length)):

    x = np.asarray(x_U4[i], dtype=float)
    y = np.asarray(y_U4[i], dtype=float)

    idx = np.argsort(x)
    x, y = x[idx], y[idx]

    Dmax = float(Length[i][1])
    L = Length[i][0][0]

    interp = PchipInterpolator(x, y)
    derivative = interp.derivative()

    x_grid = np.linspace(x.min(), x.max(), 10000)
    slopes = np.abs(derivative(x_grid))

    j = np.argmax(slopes)

    result = minimize_scalar(
        lambda z: -abs(derivative(z)),
        bounds=(x_grid[j-1], x_grid[j+1]),
        method='bounded'
    )

    xc = result.x

    results.append((Dmax, L, xc))

# Sort by bond dimension
results.sort(key=lambda z: z[0])

Dmax_values = np.array([r[0] for r in results])
L_values = np.array([r[1] for r in results])
critical_points = np.array([r[2] for r in results])

inv_Dmax = 1/Dmax_values

for D, L, xc in results:
    print(f"L={L}, chi={D}, critical point={xc:.6f}")
# %%

# %%
print(np.linspace(1.5,2.0,26))
# %%
