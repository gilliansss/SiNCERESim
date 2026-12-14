import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import pandas as pd
import scipy.stats

class NeuronGeneratorWidget:
    def __init__(self, root):
        self.root = root
        self.root.title("Multi-Population Neuron Generator")
        self.root.geometry("650x700")
        
        
        # --- Global Variables ---
        self.num_pops_var = tk.IntVar(value=1)
        self.amp_var = tk.DoubleVar(value=1.0)
        
        self.correlate_var = tk.BooleanVar(value=False)
        self.cluster_var = tk.BooleanVar(value=False)
        
        self._updating_link = False
        self.amp_vel_ratio = 40.0 #Current relatinoship is V= 40A placeholder
        
        self.populations = [] 
        
        # --- UI Setup ---
        top_frame = tk.LabelFrame(root, text="Global Settings", padx=10, pady=10)
        top_frame.pack(padx=20, pady=10, fill="x")
        
        tk.Label(top_frame, text="Number of Populations:").grid(row=0, column=0, sticky="w")
        tk.Spinbox(top_frame, textvariable=self.num_pops_var, from_=1, to=6, width=5, command=self._rebuild_population_ui).grid(row=0, column=1, padx=10, sticky="w")

        tk.Label(top_frame, text="Base Amplitude:").grid(row=0, column=2, sticky="w", padx=(20, 0))
        tk.Spinbox(top_frame, textvariable=self.amp_var, from_=0.1, to=10, increment=0.1, width=8).grid(row=0, column=3, padx=10, sticky="w")

        self.pop_frame = tk.LabelFrame(root, text="Population Parameters", padx=10, pady=10)
        self.pop_frame.pack(padx=20, pady=10, fill="x")
        
        bottom_frame = tk.Frame(root)
        bottom_frame.pack(padx=20, pady=10, fill="x")
        
        tk.Checkbutton(
            bottom_frame, text="Correlate Amplitude to Velocity", 
            variable=self.correlate_var, font=("Arial", 9)
        ).pack(anchor="w", pady=5)
        
        tk.Checkbutton(
            bottom_frame, text="Cluster spatially by Velocity", 
            variable=self.cluster_var, font=("Arial", 9)
        ).pack(anchor="w", pady=5)
        
        tk.Button(
            root, text="Generate & Save CSV", command=self.generate_csv
        ).pack(pady=20)
        
        self._rebuild_population_ui()

    def _rebuild_population_ui(self):
        for widget in self.pop_frame.winfo_children():
            widget.destroy()
            
        self.populations.clear()
        num_pops = self.num_pops_var.get()
        
        
        # Headers
        tk.Label(self.pop_frame, text="Pop", font=("Arial", 9, "bold")).grid(row=0, column=0)
        tk.Label(self.pop_frame, text="Count", font=("Arial", 9, "bold")).grid(row=0, column=1)
        tk.Label(self.pop_frame, text="Mean Vel (m/s)", font=("Arial", 9, "bold")).grid(row=0, column=2)
        tk.Label(self.pop_frame, text="SD Vel (m/s)", font=("Arial", 9, "bold")).grid(row=0, column=3)
        tk.Label(self.pop_frame, text="Rate (Hz)", font=("Arial", 9, "bold")).grid(row=0, column=4)
        
        for i in range(num_pops):
            count_var = tk.IntVar(value=100)
            mean_var = tk.DoubleVar(value=40.0 - (i * 10)) # Default decreasing mean
            sd_var = tk.DoubleVar(value=5.0)
            rate_var = tk.DoubleVar(value=100.0)
            
            self.populations.append({
    "count": count_var, "mean": mean_var, "sd": sd_var, "rate": rate_var
})

            
            tk.Label(self.pop_frame, text=f"#{i+1}").grid(row=i+1, column=0, pady=5)
            tk.Spinbox(self.pop_frame, textvariable=count_var, from_=0, to=5000, width=8).grid(row=i+1, column=1, padx=5)
            tk.Spinbox(self.pop_frame, textvariable=mean_var, from_=-120, to=120, width=8).grid(row=i+1, column=2, padx=5)
            tk.Spinbox(self.pop_frame, textvariable=sd_var, from_=0.1, to=50, width=8).grid(row=i+1, column=3, padx=5)
            tk.Spinbox(self.pop_frame, textvariable=rate_var, from_=1, to=500, width=8).grid(row=i+1, column=4, padx=5)
    
    

    def generate_csv(self):
        try:
            # 1. Grid constraints
            grid_size = 801
            half_grid = 400
            grid_spacing_mm = 0.001
            nerve_radius_mm = 0.4
            
            valid_positions = []
            for r in range(grid_size):
                for c in range(grid_size):
                    x = (c - half_grid) * grid_spacing_mm
                    y = (r - half_grid) * grid_spacing_mm
                    if np.hypot(x, y) <= nerve_radius_mm:
                        valid_positions.append((r, c))
            
            base_amp = self.amp_var.get()
            # 2. Generate Neurons from all populations
            all_neurons = []
            
            for pop in self.populations:
                n = pop["count"].get()
                if n <= 0: continue
                
                mean_v = pop["mean"].get()
                sd_v = pop["sd"].get()
                rate = pop["rate"].get()
                
                v_axis = np.arange(-120, 120.01, 0.01) 
                pdf = scipy.stats.norm.pdf(v_axis, loc=mean_v, scale=sd_v)
                probs = pdf / pdf.sum()
                sampled_v = np.random.choice(v_axis, size=n, replace=True, p=probs)
                
                for v in sampled_v:
                    if self.correlate_var.get():
                        amp = np.clip(np.abs(v) / self.amp_vel_ratio, 0.1, 3.0)
                    else:
                        amp = base_amp  # <-- uses the global Base Amplitude when unchecked
                        
                    all_neurons.append({"velocity": v, "amp": amp, "rate": rate})
                    
            total_neurons = len(all_neurons)
            if total_neurons == 0:
                messagebox.showwarning("Empty", "No neurons generated.")
                return
                
            if total_neurons > len(valid_positions):
                messagebox.showerror("Error", f"Cannot fit {total_neurons} neurons.\nOnly {len(valid_positions)} valid grid spots exist.")
                return
                
            # 3. Assign Positions (Clustered vs Random)
            if self.cluster_var.get():
                # --- NEW: Organic Random Blob Clustering ---
                available = valid_positions.copy()
                np.random.shuffle(available)
                
                # Sort neurons by velocity (group similar speeds together)
                all_neurons.sort(key=lambda x: x["velocity"])
                
                neuron_idx = 0
                for pop in self.populations:
                    n = pop["count"].get()
                    if n <= 0: continue
                    n = min(n, total_neurons - neuron_idx)
                    
                    # 1. Pick ONE random center point from remaining available grid
                    center_r, center_c = available[0]
                    
                    # 2. Calculate base distance to that center
                    # Add a random noise factor to the distance so the blob edges are jagged/organic
                    # instead of a perfect uniform circle
                    noisy_distances = []
                    for pos in available:
                        base_dist = (pos[0] - center_r)**2 + (pos[1] - center_c)**2
                        # Multiply by a random factor (0.5 to 1.5) to scramble the fill order
                        random_weight = np.random.uniform(0.1, 5.0)
                        noisy_distances.append(base_dist * random_weight)
                        
                    # 3. Sort available spots by this noisy distance
                    sorted_indices = np.argsort(noisy_distances)
                    
                    # 4. Take the 'n' closest (but scrambled) spots
                    chosen_indices = sorted_indices[:n]
                    chosen_pos = [available[i] for i in chosen_indices]
                    
                    # 5. Remove these chosen spots from the available pool (highest index first so list doesn't shift)
                    for idx in sorted(chosen_indices, reverse=True):
                        del available[idx]
                    
                    # 6. Assign to neurons
                    cluster_neurons = all_neurons[neuron_idx : neuron_idx + n]
                    for j, pos in enumerate(chosen_pos):
                        cluster_neurons[j]["row"], cluster_neurons[j]["col"] = pos
                        
                    neuron_idx += n
            else:
                # Random assignment across whole nerve
                np.random.shuffle(valid_positions)
                for i in range(total_neurons):
                    all_neurons[i]["row"], all_neurons[i]["col"] = valid_positions[i]
            # 4. Save
            df = pd.DataFrame(all_neurons)
            df["velocity"] = df["velocity"].round(2)
            df["amp"] = df["amp"].round(2)
            
            filepath = filedialog.asksaveasfilename(
                defaultextension=".csv",
                filetypes=[("CSV Files", "*.csv")],
                title="Save Neuron Parameters",
                initialfile=f"neurons_{total_neurons}.csv"
            )
            
            if filepath:
                df = df[["row", "col", "amp", "velocity", "rate"]]
                df.to_csv(filepath, index=False)
                messagebox.showinfo("Success", f"Generated {total_neurons} neurons and saved to:\n{filepath}")
                
        except Exception as e:
            messagebox.showerror("Error", str(e))

if __name__ == "__main__":
    root = tk.Tk()
    app = NeuronGeneratorWidget(root)
    root.mainloop()