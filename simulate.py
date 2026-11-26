import os
import shutil
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def model(path: str):
    # Load data and prepare interpolation helper
    if subprocess.run(["whoami"], capture_output=True, text=True).stdout.strip() == "ianic":
        df = pd.read_csv(f"/home/ianic/Documents/EE/IP1/Speaker measurement data 2021 2022V2.1/Impedance measurement data processed/{path}", names=["f", "Z"])
        # Most likely will not execute on windows idk bro
        LTSPICE_EXE = "/home/ianic/Documents/EE/LTspice/prefix/drive_c/Program Files/ADI/LTspice/LTspice.exe"
        WINEPREFIX = "/home/ianic/Documents/EE/LTspice/prefix"
    
    
        def run_ltspice(asc):
            env = dict(os.environ, WINEPREFIX=WINEPREFIX, WINEARCH="win64",
                   WINEDEBUG="-all")
            subprocess.run([LTSPICE_EXE, "-b", "Z:" + os.path.abspath(asc)],
                       env=env, check=True, capture_output=True, timeout=300)
            return asc.removesuffix(".asc") + ".raw"
    else:
        df = pd.read_csv(path, names=["f", "Z"], sep=r"\s*;\s*", decimal=",", engine="python")
        LTSPICE_EXE = "/usr/share/ltspice/LTspice.exe"
        WINEPREFIX = os.path.expanduser("~/.local/share/wineprefixes/ltspice")

        def run_ltspice(asc):
            env = dict(os.environ, WINEPREFIX=WINEPREFIX, WINEARCH="win64",
                       WINEDEBUG="-all")
            raw = asc.removesuffix(".asc") + ".raw"
            res = subprocess.run(["wine", LTSPICE_EXE, "-b", "Z:" + os.path.abspath(asc)],
                                 env=env, capture_output=True, text=True, timeout=300)
            return raw
    
    def Z(f):
        return np.interp(f, df["f"], df["Z"])
    
    
    # using RLC model Z_L = R_e + jwL_e + ( R_p || 1/(jwC_p) || jwL_p )
    
    # Read impedance value for Re as close to 0Hz as possible, where Ls are short circuits
    Re = Z(df["f"].min())
    print(f"Re ≈ |Z({df['f'].min()} Hz)| = {Re:.4f} Ω")
    
    # Read f0 value when admittance of Lp in parallel with Cp is zero
    f = df["f"].to_numpy()
    z = df["Z"].to_numpy()
    peaks, props = find_peaks(z, prominence=0)
    i0 = peaks[np.argmax(props["prominences"])]
    f0 = f[i0]
    Zmax = z[i0]
    w0 = 2 * np.pi * f0
    print(f"f0 = {f0:.2f} Hz, |Z(f0)| = Zmax = {Zmax:.4f} Ω")
    
    # Rp: at f0 the impedance is just Rp in series with Re
    Rp = Zmax - Re
    print(f"Rp = Zmax - Re = {Rp:.4f} Ω")
    
    # Calculate the frequencies at parallel RLC impedance = Rp/√2
    #
    # 1) From admittance of the parallel RLC:
    #      Yp = 1/Rp + 1/(jωLp) + jωCp
    #         = 1/Rp + j(ωCp - 1/(ωLp))
    #         = (1/Rp)·(1 + jX),   X(ω) = Rp·(ωCp - 1/(ωLp))
    #      Zp = 1/Yp = Rp / (1 + jX)
    #
    # 2) Magnitude:
    #      |Zp| = Rp / √(1 + X²)
    #      at ω0 (X = 0): |Zp| = Rp
    #
    # 3) |Zp| = Rp/√2:
    #      Rp/√(1 + X²) = Rp/√2  →  1 + X² = 2  →  X = ±1
    #      (X = -1 below f0 → ω1,  X = +1 above f0 → ω2)
    #
    # 4) Zp at those frequencies:
    #      Zp = Rp/(1 ± j) = Rp·(1 ∓ j)/((1 ± j)(1 ∓ j)) = Rp·(1 ∓ j)/2
    #         = Rp/2 ∓ j·Rp/2          (|Zp| = Rp/√2, phase ∓45°)
    #
    # 5) Only the total Z is measured. Near f0 we neglect jωLe:
    #      Z = Re + jωLe + Zp ≈ Re + Zp = (Re + Rp/2) ∓ j·Rp/2
    #
    # 6) We get the final magnitude:
    #      Z1 = |Z(f1)| = |Z(f2)| = √((Re + Rp/2)² + (Rp/2)²)
    Z1 = np.sqrt((Re + Rp / 2) ** 2 + (Rp / 2) ** 2)
    #Z1 = Re + Rp/np.sqrt(2)
    
    def crossing(j_below, j_above):
        # frequency where the line between points j_below, j_above crosses Z1
        return np.interp(Z1, [z[j_below], z[j_above]], [f[j_below], f[j_above]])
    
    
    # f1, f2: where |Zp| crosses Z1
    j1 = np.flatnonzero(z[:i0] < Z1)[-1]          # last point below Z1 left of f0
    j2 = i0 + np.flatnonzero(z[i0:] < Z1)[0]      # first point below Z1 right of f0
    f1 = crossing(j1, j1 + 1)
    f2 = crossing(j2, j2 - 1)
    B_w = 2 * np.pi * (f2 - f1)
    print(f"|Zp| = Rp/√2 = {Rp / np.sqrt(2):.4f} Ω  ↔  |Z| = Z1 = {Z1:.4f} Ω: "
          f"f1 = {f1:.2f} Hz, f2 = {f2:.2f} Hz, Bω = {B_w:.3f} rad/s")
    
    # Cp from the resonance peak width equation
    # Bω = ω2 - ω1 = 2π(f2 - f1) = 1/(Rp·Cp)  →  Cp = 1 / (2π(f2 - f1)·Rp)
    Cp = 1 / (B_w * Rp)
    # Lp from f0 since we know Cp now
    Lp = 1 / (w0 ** 2 * Cp)
    print(f"Cp = 1/(Bω·Rp) = {Cp * 1e6:.2f} µF, Lp = 1/(ω0²·Cp) = {Lp * 1e3:.4f} mH")
    
    # Le = |Z|
    # Slope is a line fitted to intersect at 10 kilohertz
    i_Le = np.argwhere(np.abs(f-10000)<100)[0][0]
    f_Le = f[i_Le]
    Le = np.sqrt(z[i_Le]**2 - Re**2)/(2*np.pi*f_Le)
    print(f"Le = d|Z|/dω on {f_Le:.0f} Hz = {Le * 1e3:.4f} mH")

    Rz = Re
    Cz = Le / Re ** 2
    print(f"Zobel: Rz = Re = {Rz:.4f} Ω, Cz = {Cz * 1e6:.3f} µF")
    
    # Evil ltspice generation code
    
    
   #   Z ──Re──Le──┬────┬────┐
    #   │           Rp   Lp   Cp
    #   V1          │    │    │
    #   ⏚          ⏚   ⏚    ⏚

    asc_path = path.removesuffix(".csv") + "_model.asc"
    f_start, f_stop = df["f"].min(), df["f"].max()
    asc = f"""Version 4.1
    SHEET 1 920 480
    WIRE 128 96 64 96
    WIRE 272 96 208 96
    WIRE 416 96 352 96
    WIRE 592 96 416 96
    WIRE 768 96 592 96
    WIRE 64 176 64 96
    WIRE 416 176 416 96
    WIRE 592 176 592 96
    WIRE 768 192 768 96
    WIRE 64 336 64 256
    WIRE 416 336 416 256
    WIRE 592 336 592 256
    WIRE 768 336 768 256
    FLAG 64 96 Z
    FLAG 64 336 0
    FLAG 416 336 0
    FLAG 592 336 0
    FLAG 768 336 0
    SYMBOL voltage 64 160 R0
    WINDOW 123 0 0 Left 0
    WINDOW 39 0 0 Left 0
    SYMATTR InstName V1
    SYMATTR Value AC 1
    SYMBOL res 224 80 R90
    WINDOW 0 0 56 VBottom 2
    WINDOW 3 32 56 VTop 2
    SYMATTR InstName Re
    SYMATTR Value {Re:.6g}
    SYMBOL ind 368 80 R90
    WINDOW 0 5 56 VBottom 2
    WINDOW 3 32 56 VTop 2
    SYMATTR InstName Le
    SYMATTR Value {Le:.6g}
    SYMATTR SpiceLine Rser=0
    SYMBOL res 400 160 R0
    SYMATTR InstName Rp
    SYMATTR Value {Rp:.6g}
    SYMBOL ind 576 160 R0
    SYMATTR InstName Lp
    SYMATTR Value {Lp:.6g}
    SYMATTR SpiceLine Rser=0
    SYMBOL cap 752 192 R0
    SYMATTR InstName Cp
    SYMATTR Value {Cp:.6g}
    TEXT 64 376 Left 2 !.ac dec 1000 {f_start:g} {f_stop:g}
    TEXT 64 408 Left 2 ;f0 = {f0:.2f} Hz, Zmax = {Zmax:.4f} Ohm
    TEXT 64 440 Left 2 ;Le from |Z| at {f_Le:.0f} Hz.
    """
    asc = "\n".join(line.strip() for line in asc.splitlines()) + "\n"
    with open(asc_path, "w") as fh:
        fh.write(asc)
    print(f"Saved {asc_path}")

    # Zobel network: Rz + Cz
    #
    #   Z ──┬──Re──Le──┬────┬────┐
    #   │   Rz         Rp   Lp   Cp
    #   V1  Cz         │    │    │
    #   ⏚  ⏚         ⏚   ⏚    ⏚
    zobel_path = path.removesuffix(".csv") + "_model_zobel.asc"
    zobel = f"""WIRE 64 96 -112 96
    WIRE -112 144 -112 96
    WIRE -112 336 -112 288
    FLAG -112 336 0
    SYMBOL res -128 128 R0
    SYMATTR InstName Rz
    SYMATTR Value {Req:.6g}
    SYMBOL cap -128 224 R0
    SYMATTR InstName Cz
    SYMATTR Value {Cz:.6g}
    TEXT 64 472 Left 2 ;Zobel: Rz = Re = {Req:.4f} Ohm, Cz = {Cz * 1e6:.3f} uF
    """
    zobel = "\n".join(line.strip() for line in zobel.splitlines()) + "\n"
    zobel_asc = asc.replace("SHEET 1 920 480", "SHEET 1 920 512") + zobel
    with open(zobel_path, "w") as fh:
        fh.write(zobel_asc)
    print(f"Saved {zobel_path}")
    
    def read_ltspice_raw(raw_path):
        data = open(raw_path, "rb").read()
        marker = "Binary:\n".encode("utf-16le")
        split = data.index(marker)
        header = data[:split].decode("utf-16le").splitlines()
        n_points = int(next(h for h in header if h.startswith("No. Points:"))
                       .split(":")[1])
        i_vars = header.index("Variables:")
        names = [h.split("\t")[2] for h in header[i_vars + 1:]]
        values = np.frombuffer(data[split + len(marker):], dtype=np.complex128)
        values = values.reshape(n_points, len(names))
        return {name: values[:, k] for k, name in enumerate(names)}
    
    
     # Simulate model
    raw_path = run_ltspice(asc_path)
    sim = read_ltspice_raw(raw_path)
    f_sim = sim["frequency"].real
    Z_sim = np.abs(-sim["V(z)"] / sim["I(V1)"])
    print(f"Simulated {raw_path}: |Z(f0)| = {np.interp(f0, f_sim, Z_sim):.4f} Ω, "
          f"|Z({f_stop:g} Hz)| = {np.interp(f_stop, f_sim, Z_sim):.4f} Ω "
          f"(measured {Z(f_stop):.4f} Ω)")

    # Simulate model with zoebel network
    raw_path_zobel = run_ltspice(zobel_path)
    sim_zobel = read_ltspice_raw(raw_path_zobel)
    f_sim_zobel = sim_zobel["frequency"].real
    Z_sim_zobel = np.abs(-sim_zobel["V(z)"] / sim_zobel["I(V1)"])
    print(f"Simulated {raw_path_zobel}: |Z(f0)| = {np.interp(f0, f_sim_zobel, Z_sim_zobel):.4f} Ω, "
          f"|Z({f_stop:g} Hz)| = {np.interp(f_stop, f_sim_zobel, Z_sim_zobel):.4f} Ω "
          f"(measured {Z(f_stop):.4f} Ω)")

    return (df, f_sim, Z_sim, f0, Zmax, f1, f2, Z1, f_sim_zobel, Z_sim_zobel)
    
fig, ax = plt.subplots(figsize=(10, 5))
for path in sys.argv[1:]:
    df, f_sim, Z_sim, f0, Zmax, f1, f2, Z1, f_sim_zobel, Z_sim_zobel = model(path)
    # Plotting
    ax.semilogx(df["f"], df["Z"], linewidth=1, label=f"|Z| measured {path}")
    ax.semilogx(f_sim, Z_sim, "--", linewidth=1.2, label=f"|Z| LTspice model {path}")
    ax.semilogx(f_sim_zobel, Z_sim_zobel, "--", linewidth=1.2, label=f"|Z| LTspice model + Zobel {path}")
    #ax.plot(f0, Zmax, "o", ms=4, color="C3", label=f"f0 = {f0:.1f} Hz")
    #ax.plot([f1, f2], [Z1, Z1], "o-", ms=3, linewidth=0.8, color="C2",
    #        label=f"f1, f2: |Zp| = Rp/√2 (|Z| = {Z1:.2f} Ω)")
ax.set_xlabel("Frequency [Hz]")
ax.set_ylabel("|Z| [Ω]")
ax.set_title("combined")#path.removesuffix(".csv").replace("_", " "))
ax.grid(True, which="both", linestyle=":", linewidth=0.6)
ax.set_xlim(df["f"].min(), df["f"].max())
ax.legend()
fig.tight_layout()
    
out = path.removesuffix(".csv") + "_plot.png"
fig.savefig(out, dpi=150)
print(f"Saved {out}")
plt.show()
